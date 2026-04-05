#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

try:
    import sentencepiece as spm
except ImportError as exc:
    raise RuntimeError("sentencepiece is required to run this converter") from exc


DATAFILE_MAGIC = 20240520
DATAFILE_VERSION = 1
HEADER_INTS = 256
BYTE_OFFSET = 4
SP_BOS_ID = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download 1 train+val sp1024 shard and convert them into byte260 "
            "shards for local BLT frontend testing."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to repository root (defaults to this script's repo root).",
    )
    return parser.parse_args()


def load_datafile(path: Path) -> np.ndarray:
    header = np.fromfile(path, dtype="<i4", count=HEADER_INTS)
    if header.size != HEADER_INTS or int(header[0]) != DATAFILE_MAGIC or int(header[1]) != DATAFILE_VERSION:
        raise ValueError(f"Unexpected shard header in {path}")
    num_tokens = int(header[2])
    tokens = np.fromfile(path, dtype="<u2", count=num_tokens, offset=HEADER_INTS * np.dtype("<i4").itemsize)
    if tokens.size != num_tokens:
        raise ValueError(f"Short read in {path}: expected {num_tokens}, got {tokens.size}")
    return tokens


def write_datafile(path: Path, toks: np.ndarray) -> None:
    header = np.zeros(HEADER_INTS, dtype="<i4")
    header[0] = DATAFILE_MAGIC
    header[1] = DATAFILE_VERSION
    header[2] = int(toks.size)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(header.tobytes())
        f.write(toks.astype("<u2", copy=False).tobytes())


def iter_docs_from_sp_tokens(tokens: np.ndarray, bos_id: int) -> list[np.ndarray]:
    bos_positions = np.flatnonzero(tokens == bos_id)
    if bos_positions.size == 0:
        raise ValueError("No BOS delimiters found in shard; cannot recover document boundaries")
    docs: list[np.ndarray] = []
    for i, start in enumerate(bos_positions):
        end = int(bos_positions[i + 1]) if i + 1 < bos_positions.size else int(tokens.size)
        if end <= start:
            continue
        docs.append(tokens[start:end])
    return docs


def convert_shard(input_path: Path, output_path: Path, sp: spm.SentencePieceProcessor) -> tuple[int, int]:
    src = load_datafile(input_path)
    docs = iter_docs_from_sp_tokens(src, SP_BOS_ID)
    out: list[np.ndarray] = []
    doc_count = 0
    for doc in docs:
        # Each exported doc is BOS + payload (APPEND_EOS=False in published shards).
        payload_ids = doc[1:].astype(np.int32, copy=False)
        text = sp.decode_ids(payload_ids.tolist()) if payload_ids.size else ""
        byte_tokens = np.frombuffer(text.encode("utf-8", errors="replace"), dtype=np.uint8).astype(np.uint16) + BYTE_OFFSET
        converted = np.empty((1 + byte_tokens.size,), dtype=np.uint16)
        converted[0] = SP_BOS_ID
        if byte_tokens.size:
            converted[1:] = byte_tokens
        out.append(converted)
        doc_count += 1
    dst = np.concatenate(out) if out else np.array([], dtype=np.uint16)
    write_datafile(output_path, dst)
    return doc_count, int(dst.size)


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    downloader = repo_root / "data" / "cached_challenge_fineweb.py"
    source_dir = repo_root / "data" / "datasets" / "fineweb10B_sp1024"
    target_dir = repo_root / "data" / "datasets" / "fineweb10B_byte260"
    sp_model = repo_root / "data" / "tokenizers" / "fineweb_1024_bpe.model"

    # Reuse existing downloader logic exactly; this fetches full val + 1 train shard.
    subprocess.run(
        [sys.executable, str(downloader), "--variant", "sp1024", "--train-shards", "1"],
        cwd=repo_root,
        check=True,
    )

    if not sp_model.is_file():
        raise FileNotFoundError(f"SentencePiece model not found: {sp_model}")
    sp = spm.SentencePieceProcessor(model_file=str(sp_model))

    train_in = source_dir / "fineweb_train_000000.bin"
    val_in = source_dir / "fineweb_val_000000.bin"
    if not train_in.is_file() or not val_in.is_file():
        raise FileNotFoundError("Expected downloaded shards fineweb_train_000000.bin and fineweb_val_000000.bin")

    train_out = target_dir / "fineweb_train_000000.bin"
    val_out = target_dir / "fineweb_val_000000.bin"

    train_docs, train_tokens = convert_shard(train_in, train_out, sp)
    val_docs, val_tokens = convert_shard(val_in, val_out, sp)

    print(f"wrote {train_out} docs={train_docs} tokens={train_tokens}")
    print(f"wrote {val_out} docs={val_docs} tokens={val_tokens}")


if __name__ == "__main__":
    main()
