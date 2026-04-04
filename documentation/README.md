# Architecture Diagrams

This directory contains publication-ready architecture figures for the recursive GPT model in `train_gpt.py`.

## Figures

- `diagrams/gpt_recursive_architecture.dot` / `.png`  
  High-level recursive system view of `GPT`.
- `diagrams/block_internal_architecture.dot` / `.png`  
  Internal structure of one `Block`, including carry mixing, attention, KAN FFN, and routed loop LoRA.
- `diagrams/mla_attention_submodule.dot` / `.png`  
  Expanded view of the absorbed low-rank causal attention module.

## Regeneration

From the repository root:

- `dot -Tpng documentation/diagrams/gpt_recursive_architecture.dot -o documentation/diagrams/gpt_recursive_architecture.png`
- `dot -Tpng documentation/diagrams/block_internal_architecture.dot -o documentation/diagrams/block_internal_architecture.png`
- `dot -Tpng documentation/diagrams/mla_attention_submodule.dot -o documentation/diagrams/mla_attention_submodule.png`

Graphviz (`dot`) was used for both the editable source and PNG rendering.
