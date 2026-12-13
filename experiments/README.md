# `experiments/` — validation harnesses & archive

This directory holds **non-runtime** material: validation harnesses and archived scratch.
Nothing here is imported by the product (`mcp-server/`), the workflows, or the Director Studio.

## Live (kept for reference / future work)

| Path | What it is |
| :--- | :--- |
| `ltx23-phase0/` | Isolated LTX-2.3 + Best-Face-ID validation container, LoRA-training and E2E runners. Referenced by the `nairobiwood-ltx23` GH build. |
| `higgsfield/main.py` | Higgsfield Seedance 2.5 SDK smoke test (alternative managed backend probe). Kept for Track B. |

## Archived (scratch — not part of the system)

| Path | What it is | Why archived |
| :--- | :--- | :--- |
| `archive/studio_generation/` | One-off debug scripts that drove `FactoryService` for the `digital_architects` / `D_Leston` experiments. | Ad-hoc; superseded by the MCP tools. Several were print-only. See `system_overview.md §9`. |
| `archive/root_scratch/` | Early hand-rolled FLUX keyframe/portrait attempts and `check_*` probes at the repo root. | Superseded by `generate_character_portrait` / `generate_shot_keyframes` + `list_local_assets`. |
| `archive/other_project/` | Vertex AI / Gemini quota diagnostics (`full_model_test.sh`, `quota_and_stream_test.sh`). | Belong to a different project entirely. |

**Canonical interfaces** are the MCP tools and `nairobiwood-cli` — never a script in this folder.
