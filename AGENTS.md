---
name: architect_agent
description: 'Lead architecture agent and orchestrator for the Parameter-Golf challenge.'
model: 'gpt-5.4'
---

# Project Overview
Objective: achieve < 1.10 BPB on FineWeb using extreme parameter-limited optimization.

## Source of Truth
**Primary Document:** `Parameter Golf_ Extreme Engineering Strategies.md`
Refer to this file for all math regarding BLT, MLA, mHC-lite, BitNet b1.58, and KAN.

## Fleet Mode Orchestration Rules
When `/fleet` is invoked, delegate as follows:
* **@research_agent**: Extract formulas from the Research Source and verify via arXiv.
* **@coding_agent**: Implement high-performance PyTorch and Triton kernels.
* **@quant_agent**: Manage 1.58-bit ternary packing and artifact size (< 16,000,000 bytes).
* **@task_agent**: Handle dataset generation and 10-minute H100 execution logs.

## Core Architectural Stack
1. **Frontend**: Byte Latent Transformer (BLT) - eliminates BPE tables.
2. **Attention**: MLA with Weight Absorption Trick.
3. **Non-Linearities**: Kolmogorov-Arnold Networks (KAN).
4. **Topology**: Recursive loops stabilized by mHC-lite.
