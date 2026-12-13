# Nairobiwood — Migration Plan (Track A → B → C)

> **Status:** Track A in progress. Track B revised per owner observations (§0). Track C deferred.
> **Author's note:** This supersedes the ad-hoc recommendations in `system_overview.md §11`.

---

## 0. Owner observations (authoritative)

### 0.1 Track B — simplified to a top-level either/or decision

The integration is a **backend choice at the top level**, not a mixed pipeline:

```
1) higgsfield  vs  proprietary pod
   ├─ higgsfield      → run ENTIRELY inside the StudioMode project, with NO Nairobiwood dependency.
   └─ nairobiwood pod → bridge at the TOP LEVEL only. No mixed higgsfield + pod workflows.
```

- **No mixed workflows** (Higgsfield keyframes + pod video, or vice-versa). One backend per run.
- `schema.json` in StudioMode is the **master bible**. When `execution_backend == "nairobiwood"`,
  the run's `project.json` accommodates the Nairobiwood parameters.
- `execution_backend` enum (from StudioMode `schema.json`):
  ```json
  { "type": "string", "enum": ["higgsfield", "nairobiwood", "higgsfield | nairobiwood"] }
  ```
  (The `"higgsfield | nairobiwood"` value is the template default placeholder; a real run must resolve
  to exactly one backend.)

### 0.2 Track C — deferred

LTX-2.5 migration is planned (see §C) but **not started**; it runs after Track A + B.

---

## Track A — Recommendations 1–5 (baseline hygiene)

| # | Rec | Work |
|:-:|:--|:--|
| A1 | Commit working tree | Tests green; commit the ~3.6k-line diff in logical commits |
| A2 | Archive scratch | `studio_generation/` + root `check_*/generate_*/create_*` → `experiments/archive/` |
| A3 | Promote assertions to tests | VRAM-free-between-stages, LoRA session-cache reuse |
| A4 | Reconcile defaults & docs | Docs/plugin aligned to the real default engine (`ltx23`) |
| A5 | Harden `factory_up` | Tunnel before bootstrap; `factory_attach`/resume recovery |

**Exit criteria:** clean `git status`, tests green, no root scratch, `factory_up` interruption-safe.

---

## Track B — Re-integrate with the new StudioMode (revised)

### B0. The seam already exists

StudioMode `project.json` is **schema 1.2.0** with:
- `project.execution_backend` (`higgsfield | nairobiwood`) — declared, **unimplemented** (`User_Manual §12`).
- `project.executor` (`sdk | mcp`) — the Higgsfield wallet lock (GEMINI rule 8).
- `casting.nairobiwood = { mode, lora_name, trigger_word, lora_strength }`.

Nairobiwood already ingests it: `import_or_init_story_bible` accepts any payload with `assets` + `scenes`,
and `studio_bible.stage_bible_into_comfy_project` reads `casting.nairobiwood.{lora_name, video_engine, ltx_lora, mode, trigger_word, lora_strength}`.

### B1. The decision tree (per §0.1)

1. **`execution_backend == "higgsfield"`** → StudioMode runs the whole run on the Higgsfield wallet
   (`sdk` or `mcp` executor). **Nairobiwood is not involved.**
2. **`execution_backend == "nairobiwood"`** → StudioMode hands the resolved `project.json` to
   Nairobiwood; Nairobiwood renders on its own pod; results are written back. **Top-level bridge only.**

### B2. Shared contract (Production Bible, Nairobiwood extension)

When `execution_backend == "nairobiwood"`, the run's `project.json` carries the Nairobiwood parameters:
- `casting.nairobiwood` superset: `{ mode, video_engine, lora_name, ltx_lora, trigger_word, lora_strength, master_portrait_path }`.
- New `casting.nairobiwood_results`: `{ master_mkv, preview_mp4, contact_strip, branches[], engine, rendered_at }`.
- Shot mapping: `video.mode → I2V`, `video.generate_audio → joint AV`, `video.quality → resolution`,
  `start_frame.approved ↔ keyframes.approved`, `review.approved`.
- Nairobiwood `CANONICAL_BIBLE_TEMPLATE` → v1.3.0; ingest accepts 1.1–1.3.

### B3. Bridge (top-level only)

- **Nairobiwood:** new `studiomode_bridge.py` + tools `import_studiomode_run` (ingest + copy
  `references/characters/<id>/` → datasets) and `export_studiomode_results` (write back status/paths/
  approvals + copy keyframes→`renders/keyframes/`, preview→`renders/shots/`, cut→`final_cut.mp4`).
- **StudioMode:** a **shipped** `scripts/render_nairobiwood.py` + `next.py` support for
  `executor == "nairobiwood"` (respects its "no ad-hoc code" rule; never agent-authored).

**Dropped vs the earlier draft:** the `HiggsfieldBackend` inside Nairobiwood and any mixed
Higgsfield+pod workflow (per §0.1).

**Exit criteria:** a StudioMode run with `execution_backend:"nairobiwood"` round-trips ingest → render
→ write-back → `next.py` advances → `assemble_cut.py` produces `final_cut.mp4`.

---

## Track C — Migrate to LTX-2.5 (deferred)

LTX-2.5 is available: gated HF repo `Lightricks/LTX-2.5` (22B joint AV, native multishot),
ComfyUI **0.32.0+** native nodes, Runpod path documented. Facts pinned:

- **Weights layout:** `diffusion_models/ltx-2.5-22b-*-transformer-*.safetensors`
  (`*-comfy-int8-convrot` are ComfyUI-only); `text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors`
  (LTX-specific Gemma-4 — stock Gemma-4 is not a substitute); `vae/ltx-2.5-video-vae-bf16.safetensors`,
  `vae/ltx-2.5-audio-vae-bf16.safetensors`; `latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors`
  + temporal upsampler; IC-LoRA `Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler` (DFR, strength 0.5).
- **Native nodes:** LTXV Spatio-Temporal Guidance, LTXV Modality Guidance, LTXV Dual CFG Guider,
  LTXV Duration Predictor, LTX 2.5 Partner Nodes (hosted T2V/I2V/A2V), templates (T2V/I2V/FLF2V).
- **Constraints:** `num_frames % 8 == 1`, W/H divisible by 32 → **`8k+1` math unchanged**.
- **Compatibility:** most LTX-2.3 LoRAs run on 2.5 unchanged (validate exceptions).
- **Runpod:** official ComfyUI template, **≥48 GB** (L40S / RTX PRO 6000 / H100).

Workstreams: version-isolated container+manifest (`nairobiwood-ltx25`) → engine enum → `ltx25_*`
workflows (incl. native multishot ← StudioMode scene scripts) → ShotDirector routing → training →
Director Studio → objectives/validation.

---

## Execution sequence

| Phase | Content | Gate |
|:--|:--|:--|
| **0** | Track A (recs 1–5) | clean `git status`, tests green, `factory_up` interruption-safe |
| **1** | B1–B3 (contract + top-level bridge) | StudioMode `nairobiwood` run round-trips to `final_cut.mp4` |
| **2** | C (LTX-2.5) | LTX-2.5 shot renders E2E; 2.3 still works |

---

## Appendix — StudioMode master bible (`schema.json`)

StudioMode's `schema.json` (draft 2020-12) is the **master bible contract**. Key invariants:
- Root requires `schema_version`, `project`, `alignment_board`, `style_guide`, `assets`, `scenes`;
  `additionalProperties: false` throughout.
- `project.execution_backend` enum: `["higgsfield", "nairobiwood", "higgsfield | nairobiwood"]`.
- `project.executor` enum: `["", "sdk", "mcp"]` (wallet lock).
- `casting.nairobiwood` required keys: `mode`, `lora_name`, `trigger_word`, `lora_strength`.
- Shot `start_frame`/`video` carry `executor` + `promoted_from`; `start_frame.approved`,
  `video.status`, `review.approved` are the gates.

Any Nairobiwood write-back must remain **schema-valid** against this file (additive fields must be
declared in `casting.nairobiwood`/`casting.nairobiwood_results`, or the schema updated in StudioMode).
