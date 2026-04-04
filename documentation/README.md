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

## RunPod and Grant Notes

- `runpod/next_cluster_run_plan.txt`
  Operational plan for the next 8xH100 RunPod session, including persistent storage, dataset staging, compile-cache reuse, and private-repo sync.
- `grants/development_grant_brief_description.txt`
  Paste-ready draft for the "Brief description of your approach" field.
- `grants/development_grant_what_tried_so_far.txt`
  Paste-ready draft for the "What have you tried so far?" field.
- `grants/development_grant_links.txt`
  Comma-separated repo and commit links to use as the current project references until a dedicated PR URL exists.
