#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable


FINAL_STEP_VAL_RE = re.compile(
    r"step:(?P<step>\d+)/(?P<iters>\d+)\s+val_loss:(?P<val_loss>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
)
FINAL_INT8_VAL_RE = re.compile(
    r"final_int8_zlib_roundtrip_exact\s+val_loss:(?P<val_loss>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Sweep NCA_MIX/NCA_STEPS by repeatedly launching train_gpt.py (single-process)."
    )
    root = Path(__file__).resolve().parent
    p.add_argument("--python", default=sys.executable, help="Python executable.")
    p.add_argument("--train-script", default=str(root / "train_gpt.py"), help="Path to train_gpt.py.")
    p.add_argument("--output-csv", default=str(root / "logs" / "nca_sweep_results.csv"), help="CSV output path.")
    p.add_argument("--logs-dir", default=str(root / "logs" / "nca_sweep"), help="Per-run logs directory.")
    p.add_argument("--iterations", type=int, default=100, help="Training iterations per run.")
    p.add_argument("--warmup-steps", type=int, default=0, help="Warmup steps per run.")
    p.add_argument(
        "--val-loss-every",
        type=int,
        default=0,
        help="Validation cadence override. 0 keeps only final-step validation.",
    )
    p.add_argument("--seed", type=int, default=1337, help="Seed for each run.")
    p.add_argument("--timeout-sec", type=float, default=0.0, help="Per-run timeout; <=0 disables.")
    p.add_argument("--resume", action="store_true", default=True, help="Skip already successful combos in CSV.")
    p.add_argument("--no-resume", dest="resume", action="store_false", help="Do not skip existing rows.")
    p.add_argument(
        "--extra-env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Extra env var(s) passed to train process.",
    )
    p.add_argument("--dry-run", action="store_true", help="Print planned runs only.")
    return p.parse_args()


def iter_mix_values() -> Iterable[float]:
    for i in range(1, 10):
        yield round(i / 10.0, 1)


def ensure_csv_header(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "timestamp_utc",
                "nca_mix",
                "nca_steps",
                "iterations",
                "seed",
                "returncode",
                "status",
                "val_loss",
                "val_loss_source",
                "run_id",
                "log_path",
                "error",
            ]
        )
        f.flush()
        os.fsync(f.fileno())


def load_completed(path: Path) -> set[tuple[float, int]]:
    done: set[tuple[float, int]] = set()
    if not path.exists() or path.stat().st_size == 0:
        return done
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                if row.get("status") == "ok" and row.get("val_loss"):
                    done.add((round(float(row["nca_mix"]), 1), int(row["nca_steps"])))
            except Exception:
                continue
    return done


def append_row(path: Path, row: dict[str, object]) -> None:
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                row["timestamp_utc"],
                row["nca_mix"],
                row["nca_steps"],
                row["iterations"],
                row["seed"],
                row["returncode"],
                row["status"],
                row["val_loss"],
                row["val_loss_source"],
                row["run_id"],
                row["log_path"],
                row["error"],
            ]
        )
        f.flush()
        os.fsync(f.fileno())


def apply_extra_env(env: dict[str, str], extra_env_items: list[str]) -> None:
    for item in extra_env_items:
        if "=" not in item:
            raise ValueError(f"Invalid --extra-env value {item!r}; expected KEY=VALUE.")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"Invalid --extra-env value {item!r}; empty key.")
        env[k] = v


def run_one(
    python_exe: str,
    train_script: str,
    logs_dir: Path,
    iterations: int,
    warmup_steps: int,
    val_loss_every: int,
    seed: int,
    timeout_sec: float,
    nca_mix: float,
    nca_steps: int,
    extra_env: list[str],
) -> dict[str, object]:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"nca_sweep_mix{nca_mix:.1f}_steps{nca_steps}_{ts}"
    log_path = logs_dir / f"{run_id}.log"

    env = os.environ.copy()
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(key, None)
    env.update(
        {
            "RUN_ID": run_id,
            "SEED": str(seed),
            "ITERATIONS": str(iterations),
            "WARMUP_STEPS": str(warmup_steps),
            "VAL_LOSS_EVERY": str(val_loss_every),
            "MAX_WALLCLOCK_SECONDS": "0",
            "NCA_MIX": f"{nca_mix:.1f}",
            "NCA_STEPS": str(nca_steps),
        }
    )
    apply_extra_env(env, extra_env)

    cmd = [python_exe, train_script]
    print(f"[run] mix={nca_mix:.1f} steps={nca_steps} run_id={run_id}")
    last_step_val: float | None = None
    last_step_idx: int = -1
    final_int8_val: float | None = None
    err = ""
    rc = -1

    logs_dir.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                m = FINAL_STEP_VAL_RE.search(line)
                if m:
                    step_i = int(m.group("step"))
                    iters_i = int(m.group("iters"))
                    if iters_i == iterations and step_i >= last_step_idx:
                        last_step_idx = step_i
                        last_step_val = float(m.group("val_loss"))
                m2 = FINAL_INT8_VAL_RE.search(line)
                if m2:
                    final_int8_val = float(m2.group("val_loss"))

            rc = proc.wait(timeout=timeout_sec if timeout_sec > 0 else None)
        except subprocess.TimeoutExpired:
            err = f"timeout>{timeout_sec}s"
            proc.kill()
            rc = proc.wait()
        except Exception as e:
            err = str(e)

    val_loss = None
    source = ""
    if last_step_val is not None and last_step_idx == iterations:
        val_loss = last_step_val
        source = "step_val_loss"
    elif final_int8_val is not None:
        val_loss = final_int8_val
        source = "final_int8_zlib_roundtrip_exact"

    status = "ok" if rc == 0 and val_loss is not None else "failed"
    if status != "ok" and not err and val_loss is None:
        err = "no_final_val_loss_found"

    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "nca_mix": f"{nca_mix:.1f}",
        "nca_steps": nca_steps,
        "iterations": iterations,
        "seed": seed,
        "returncode": rc,
        "status": status,
        "val_loss": f"{val_loss:.8f}" if val_loss is not None else "",
        "val_loss_source": source,
        "run_id": run_id,
        "log_path": str(log_path),
        "error": err,
    }


def main() -> int:
    args = parse_args()
    output_csv = Path(args.output_csv).resolve()
    logs_dir = Path(args.logs_dir).resolve()
    ensure_csv_header(output_csv)
    completed = load_completed(output_csv) if args.resume else set()

    total = 0
    queued = 0
    for mix in iter_mix_values():
        for steps in range(2, 9):
            total += 1
            if (mix, steps) in completed:
                continue
            queued += 1
            if args.dry_run:
                print(f"[plan] mix={mix:.1f} steps={steps}")
                continue
            row = run_one(
                python_exe=args.python,
                train_script=args.train_script,
                logs_dir=logs_dir,
                iterations=args.iterations,
                warmup_steps=args.warmup_steps,
                val_loss_every=args.val_loss_every,
                seed=args.seed,
                timeout_sec=args.timeout_sec,
                nca_mix=mix,
                nca_steps=steps,
                extra_env=args.extra_env,
            )
            append_row(output_csv, row)
            print(
                f"[{row['status']}] mix={row['nca_mix']} steps={row['nca_steps']} "
                f"val_loss={row['val_loss'] or 'NA'} rc={row['returncode']}"
            )

    print(f"[done] total={total} queued={queued} csv={output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
