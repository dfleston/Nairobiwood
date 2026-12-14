# Nairobiwood — System Overview

> **Scope of this document:** A ground-truth map of the Nairobiwood repository as it stands today
> (working tree, 2026-12-13): what the system is, how its modules fit together, the models it runs,
> the end-to-end production pipeline, how it interacts with sibling projects, and an audit of the
> `studio_generation/` (and root-level) ad-hoc scripts.
>
> It is written from direct reading of the source, workflows, infra, and configuration — not from the
> marketing docs alone. Where the docs and code disagree, the code is treated as authoritative and the
> discrepancy is called out.

---

## 1. Executive Summary

**Nairobiwood** is a *local-first, zero-trust, MCP-native AI film studio*. It is the **compute &
rendering control plane** of a larger creative pipeline:

- **Creative ownership stays local** — story bibles, character reference datasets, trained LoRAs,
  ComfyUI node blueprints, and lossless video masters all live on the macOS workstation under
  `~/ComfyFactory/`.
- **Heavy compute is ephemeral and remote** — diffusion inference (FLUX keyframes + LTX-2.3 / Wan 2.2
  video) and LoRA training run on short-lived GPUs rented from **Runpod Secure Cloud** or **Vast.ai**,
  reached **only** over an SSH tunnel (`22/tcp`); ComfyUI is never exposed publicly.
- **Everything is driven through MCP** — a local Python `FastMCP`/`MCPServer` process
  (`comfy_factory_mcp`) exposes ~20 tools plus an embedded MCP App ("Director Studio") to the
  Antigravity agent, and the same service layer backs a localhost-only web UI on `:8190`.

Two interchangeable **video engines** are supported behind one interface:

| Engine | Container image | Output | Role |
| :--- | :--- | :--- | :--- |
| **LTX-2.3 22B** (default) | `ghcr.io/dfleston/nairobiwood-ltx23:latest` | `1280×720` @ 24 fps **joint video + 48 kHz stereo audio** | Unified video + dialogue + foley; the studio default |
| **Wan 2.2 14B MoE** | `ghcr.io/dfleston/nairobiwood-wan22:latest` | `720p` silent video (audio via LatentSync/MMAudio post) | Legacy/proven baseline; dual High+Low-Noise experts |

Keyframe images are always produced by **FLUX.1-dev / FLUX.1-Kontext-dev / FLUX.1-Fill** on the same
pod, so the pipeline is a **FLUX → video-engine** hybrid.

---

## 2. Repository Layout

```
Nairobiwood/
├── mcp-server/            # THE PRODUCT: local MCP control plane (Python, FastMCP + Starlette)
│   ├── src/comfy_factory_mcp/   # 17 modules, ~8.5k LOC
│   ├── tests/             # 10 pytest suites, ~1.8k LOC
│   └── pyproject.toml     # package "comfy-factory-mcp"; scripts: nairobiwood-mcp/-cli/-studio
├── mcp-app/               # Director Studio front-end (React/TS, Vite, single-file bundle)
│   ├── src/main.ts        # ~78k-char app (tabs, storyboard, cast, mask painter, boot wizard)
│   ├── src/bridge.ts      # MCP App <-> host bridge
│   └── dist/director.html # built artifact served as the MCP App resource + web UI
├── workflows/             # 7 ComfyUI API-format DAGs + 7 companion *_node_map.json
├── infra/                 # Dockerfiles, bootstrap/entrypoint scripts, model manifests
├── experiments/ltx23-phase0/   # Isolated LTX-2.3 + Best-Face-ID validation harness
├── studio_generation/     # AD-HOC scratch scripts (see §7) — not part of the product
├── References/            # Sample story JSON + character reference photo sets
├── data/outputs/          # Sample story.json for the digital_architects demo
├── FLT/                   # Flat rendered sample outputs (frame0 PNG + LTX-2.3 MP4)
├── session_defaults.json  # Boot-wizard topologies/objectives/guardrails
├── .env / .env.example    # Provider keys, container images, SSH key, data dir
├── *.md                   # README, QUICKSTART, USER_MANUAL, ROADMAP, factory_up, WORKFLOW_AUDIT…
└── *.py, *.sh             # ROOT-LEVEL AD-HOC scratch scripts (see §8)
```

### 2.1 The two runtime surfaces (one service layer)

Both the MCP tools and the browser studio are thin adapters over **`FactoryService`**
(`service.py`):

```
Antigravity agent ──(MCP stdio)──► server.py ─┐
                                              ├──► FactoryService ──► ShotDirector / LoRATrainer /
Browser @127.0.0.1:8190 ──(HTTP)──► web_studio.py ┘                    CloudProviders / SSH tunnel /
                                                                        StudioBible / SessionWizard
```

- `server.py` registers tools and the MCP App resource (`ui://comfy-factory/director.html`).
- `web_studio.py` re-exposes the **same** service methods over `POST /api/tool/{tool_name}` plus
  media proxying (`/api/media`), uploads (`/api/upload_media`), and cast config (`/api/cast_config`).

---

## 3. Components / Modules

All product code lives in `mcp-server/src/comfy_factory_mcp/` (17 modules, ~8.5k LOC). Each module
has a single clear responsibility:

| Module | LOC | Responsibility |
| :--- | ---: | :--- |
| **`server.py`** | 723 | MCP entrypoint. Declares all tools, the `factory_init` prompt, and the Director Studio MCP App resource; wires in `FactoryService`. App-only tools (`app_*`) are hidden from the LLM to keep large media payloads out of model context. |
| **`service.py`** | 907 | `FactoryService` — the shared controller. Provider lifecycle, LoRA jobs, keyframe/render delegation to `ShotDirector`, story-bible ingestion, studio state assembly, media data-URL helpers, mask persistence. |
| **`shot_director.py`** | 1435 | `ShotDirector` — the creative core. Start/End keyframe generation, FLUX-Kontext anchoring, video render, Pause-and-Pivot (repair + branch), export/compose, frame math (`4k+1` Wan, `8k+1` LTX), workflow patching/bypass logic. |
| **`studio_bible.py`** | 961 | StudioMode **Production Bible** (`project.json`) compiler + continuity resolver. Parses raw story JSON → canonical bible, resolves scene-to-scene wardrobe/prop continuity, stages per-shot manifests. |
| **`studio_init.py`** | 891 | Deterministic **Session Boot Wizard** (`factory_init`) + 4 pre-flight gates, shorthand parsing, frame snapping, idle-shutdown watchdog, `.active_session.json` persistence. |
| **`cloud_providers.py`** | 611 | `CloudProvider` protocol + `RunPodProvider` (GraphQL) and `VastAIProvider` (REST). GPU selection, provisioning (SSH-only), SSH-endpoint wait, termination, active-factory state persistence. |
| **`lora_trainer.py`** | 597 | Async detached LoRA training: dataset validation, remote script generation, detached `tmux` launch, status polling, Pull-and-Purge artifact collection. Trains FLUX, Wan 2.2, LTX-2.3. |
| **`video_prep.py`** | 592 | Native-FPS `8n+1` training-clip slicing, scene-cut detection, unfilled Disentangled Caption template, ai-toolkit YAML generation. |
| **`ssh_tunnel.py`** | 335 | `SSHTunnelManager` — remote bootstrap, port-forward to `127.0.0.1:8188`, `run_remote`, `rsync` up/down, secure `purge_remote` (shred). |
| **`qa_metrics.py`** | 331 | ffmpeg/ffprobe helpers: probe, frame extract, lossless prefix/tail slicing, concat, seam-continuity score, contact strip. |
| **`web_studio.py`** | 263 | Starlette localhost app (`:8190`) serving the Director Studio HTML + JSON/media API; background-thread server launcher. |
| **`config.py`** | 228 | `FactorySettings` (pydantic-settings), data-dir creation with `0700` perms, path-traversal guards (`resolve_safe_path`, `resolve_safe_user_media_dir`). |
| **`models.py`** | 173 | Pydantic models: `ActiveFactoryState`, `CharacterSpec`, `KeyframeState`, `ShotManifest`, `BranchRecord`, `BranchCheckpoint`, `StoryManifest`, `AsyncJobRecord`. |
| **`comfy_client.py`** | 182 | Async ComfyUI client: workflow load + node-map, deterministic patcher, `/prompt` + WebSocket completion, VRAM free, live-workflow pull. |
| **`cli.py`** | 140 | `nairobiwood-cli` — `up / down / status / init / prep-videos / studio`. |
| **`lora_compat.py`** | 111 | `.safetensors` header inspector (no tensor load) + Engine↔LoRA compatibility guard. |
| **`__init__.py`** | 0 | Package marker. |

### 3.1 Data model & on-disk state

Local vault (`FACTORY_DATA_DIR`, default `~/ComfyFactory/`):

```
~/ComfyFactory/
├── .active_factory.json         # 0600 — active pod: provider, pod_id, ssh, tunnel_pid, engine
├── .active_session.json         # 0600 — boot-wizard config + last_activity (idle watchdog)
├── datasets/<character>/        # reference images + clips/ (+ caption manifest)
├── loras/<character>/*.safetensors   # FLUX / Wan 2.2 / LTX-2.3 adapters (per-character folders)
├── voices/                      # (reserved for TTS — see TODO.md)
├── jobs/<job_id>.json           # detached LoRA-training job records
└── outputs/<project>/
    ├── project.json             # Production Bible (schema_version 1.1.0)
    ├── story_manifest.json      # project-level continuity ledger + master_cut_path
    ├── characters/<char_id>/master_portrait.png
    └── shots/<shot_id>/
        ├── shot.manifest.json   # lineage: prompts, seeds, LoRAs, keyframes, checkpoints
        ├── keyframes/start_frame.png, end_frame.png
        ├── <shot_id>_master.mkv # lossless FFV1 + pcm_s16le audio
        ├── <shot_id>_preview.mp4# H.264 + AAC
        ├── <shot_id>_contact_strip.png, _last_frame.png
        └── masks/, branches/<checkpoint>/
```

### 3.2 Director Studio UI (`mcp-app/`)

A single-file React/TS app built by Vite into `dist/director.html` (548 KB). It is served two ways:
as the **MCP App resource** in the Antigravity side pane, and as the **localhost web UI** on `:8190`.
Features (from `main.ts`): two tabs (**Start/End Keyframes**, **Pause-and-Pivot Timeline**),
character cast strip with engine/LoRA selectors and compatibility badges, storyboard grid, boot-wizard
modal with pre-flight gates, video scrub-to-frame, a canvas **MaskPainter**, and local file loaders.
It talks to the backend via `/api/tool/{tool_name}` and the MCP bridge (`bridge.ts`).

---

## 4. MCP Tool Surface

Registered in `server.py` (LLM-visible unless marked *app-only*):

| Tool | Purpose |
| :--- | :--- |
| `open_director_studio` | Open the Director Studio UI (side pane + `:8190`) |
| `factory_init` | 4-step Boot Wizard + pre-flight gates; optionally launches `factory_up` |
| `factory_status` | Active pod, hourly rate, tunnel health, ComfyUI reachability |
| `factory_up` | Provision GPU (≥48 GB, SSH-only), bootstrap, open tunnel |
| `factory_down` | Terminate pod + close tunnels |
| `list_local_assets` | Datasets, LoRAs (+arch), workflows, projects |
| `prepare_training_videos` | Slice raw `.mp4` → `8n+1` clips + caption template |
| `start_lora_training` | Upload refs, launch detached FLUX / Wan 2.2 / LTX-2.3 training |
| `get_job_status` | Poll training; Pull-and-Purge artifacts when done |
| `import_or_init_story_bible` | Ingest Story JSON / StudioMode `project.json` → stage storyboard |
| `generate_character_portrait` | Master Portrait via FLUX.1-dev (+ optional LoRA) — legacy; superseded by `build_character_sheet` |
| `build_character_sheet` | FLUX.3 multi-reference character sheet; `dry_run=True` compiles the plan with no pod |
| `generate_scene_keyframes` | First frames for all shots in a scene/story |
| `generate_shot_keyframes` | FLUX Start (and Kontext End) keyframes for review |
| `regenerate_shot_keyframe` | Re-roll / Kontext edit / mask inpaint a keyframe |
| `approve_and_render_video` | Render LTX-2.3 (joint AV, FLF2V guides) or Wan 2.2 MoE |
| `render_shot` | Keyframes + (optionally gated) render in one call |
| `extract_and_repair_frame` | Lock `0..K-1`, repair Frame K (Kontext/Fill + SAM2) |
| `continue_from_repaired_frame` | Branch forward: `carry` / `pivot` / `lipsync` |
| `export_or_compose_story` | Concat shot masters (+ optional RIFE VFI / MMAudio foley) |
| `inspect_or_patch_node` | Patch one node input in a workflow JSON |
| `pull_live_workflow` | Pull active ComfyUI graph from `:8188` into `workflows/` |
| `app_get_studio_state`, `app_get_media_data_url`, `app_extract_video_frame`, `app_save_painted_mask` | *app-only* — feed the UI without polluting model context |

CLI (`nairobiwood-cli`) mirrors the ops subset: `up`, `down`, `status`, `init`, `prep-videos`,
`studio`. Console scripts: `nairobiwood-mcp`, `nairobiwood-cli`, `nairobiwood-studio`.

---

## 5. Key Workflows

### 5.1 Session bootstrap (`factory_init` → `factory_up`)

1. **`factory_init` (wizard)** — resolves 4 steps: **Topology** (`mixed_hybrid` / `pure_cloud` /
   `offline_prep`), **Mode** (`inference` / `training` / `hybrid_train_test`), **Objective**
   (`A1…A5`, `B1…B3`), and project/character/duration. Accepts free params or a shorthand string
   (e.g. `"1, A, A1, project=pilot, char=D_Leston, 5s"`).
2. **Pre-flight gates** — (1) LoRA↔Engine header compatibility; (2) dataset/disentangled schema;
   (3) `8k+1`/`4k+1` + 32× spatial snap; (4) 30-min idle billing safeguard. Returns
   `needs_input | preflight_ready | blocked | launched`.
3. **`factory_up`** — picks cheapest matching Secure Cloud GPU, provisions with `22/tcp` only,
   bootstraps the container over SSH, opens the tunnel, waits for ComfyUI. Persists
   `.active_factory.json` immediately so a failed boot can still be torn down.
4. An **idle watchdog** (`service._ensure_idle_monitor`) auto-runs `factory_down` after
   `idle_shutdown_minutes` of inactivity.

### 5.2 Character casting (two-stage identity)

Characters carry a `casting.nairobiwood` block: `video_engine` (`ltx23`/`wan22`), `ltx_lora`,
`mode` (`lora` / `kontext_portrait` / `description_only`), `master_portrait_path`, `trigger_word`.
Three identity strategies:

- **LoRA** — trained adapter (`<Name>_flux`, `<Name>_wan22`, `<Name>_ltx23`) applied per engine.
- **Kontext portrait** — `master_portrait.png` anchors FLUX.1-Kontext via `ReferenceLatent`.
- **Description only** — prompt-only (zero-shot), optionally via the Character Board pipeline.

The `/api/cast_config` endpoint and UI run `lora_compat.py` and return **HTTP 400** on a mismatch,
so an incompatible LoRA can never reach the GPU.

### 5.3 Keyframe gate (FLUX)

`generate_shot_keyframes` builds a FLUX Start Frame (+ optional End Frame). When a character has a
`master_portrait.png` and **no** FLUX LoRA, the workflow is rewired to **FLUX.1-Kontext-dev**
(`ReferenceLatent`) to preserve identity. `regenerate_shot_keyframe` supports re-roll, Kontext edit
suggestion, and Brush/SAM2 mask inpaint (`kontext` or `fill`, fill capped at 0.45). Keyframes are
saved as `awaiting_approval` — video render is gated on director approval.

### 5.4 Video render

`approve_and_render_video` (engine auto-resolved from the character unless overridden):

- **LTX-2.3** — `LTXVImgToVideoConditionOnly` from the approved start frame, `8k+1` frames @ 24 fps,
  joint `48 kHz` stereo audio; optional **FLF2V** Start/End guides and optional **IC-LoRA Union
  Control**. Fast Distill (8-step, cfg 1.0) vs full dev (25-step, cfg 3.0). Decodes via
  `LTXVTiledVAEDecode` at `float32` to protect the FFV1 master.
- **Wan 2.2 MoE** — dual High/Low-Noise experts, `4k+1` frames; LightX2V 4-step distill LoRAs
  (cfg 1.0) or 24-step full (cfg 3.5); optional Start+End / DWPose / Fun-Control / WAV.

Outputs land in `shots/<shot_id>/` as lossless `.mkv` master + H.264 preview + contact strip +
last frame.

### 5.5 Pause-and-Pivot (the signature feature)

1. **`extract_and_repair_frame`** — slices a lossless `0..K-1` prefix (`slice_lossless_prefix`),
   extracts raw Frame K, optionally repairs it (Kontext/Fill + Florence-2/SAM2), computes a
   **seam-continuity score**, and writes a `BranchCheckpoint` under `shots/<id>/branches/`.
2. **`continue_from_repaired_frame`** — three modes:
   - **`carry`** — propagate the fix, continue the original action.
   - **`pivot`** — change prompt / end frame from K onward (Wan `4k+1` math via
     `compute_wan_continuation_frames`).
   - **`lipsync`** — LatentSync the tail against a dialogue `.wav`.

   The regenerated tail is trimmed to drop the duplicate seam frame and concatenated
   (`concat_prefix_and_tail`) with the locked prefix (audio preserved).

### 5.6 Export / compose

`export_or_compose_story` concatenates shot masters into `<project>_master_cut.mp4`, optionally
applying **RIFE VFI** frame interpolation (default 48 fps) and **MMAudio** foley from a text prompt.

### 5.7 LoRA training (detached, ephemeral)

`prepare_training_videos` slices raw footage into native-FPS `8n+1` clips and emits a Disentangled
Caption template. `start_lora_training` validates 15–150 references, uploads to `/dev/shm` scratch,
and launches a **detached `tmux`** run via `ai-toolkit` (FLUX rank 16 / Wan 2.2 low-noise rank 32 /
LTX-2.3 joint AV rank 32, `do_audio:true`, `layer_offloading:true`). `get_job_status` polls and, on
completion, **Pull-and-Purges** the `.safetensors` back to `~/ComfyFactory/loras/` and shreds the
remote scratch.

### 5.8 Story ingestion (StudioMode bible)

`import_or_init_story_bible` accepts a raw Story JSON (title/logline/characters/scenes) **or** a
StudioMode `project.json` (with `scenes` + `assets`). `studio_bible.py` compiles it to a canonical
bible, resolves wardrobe/prop continuity, and stages `project.json` + `story_manifest.json` +
per-shot `shot.manifest.json` under `outputs/<project>/` so the storyboard appears in the UI.

---

## 6. Available Models

Models are referenced by filename inside the ComfyUI workflows; the remote container downloads them
from `infra/models_manifest.json` / `infra/wan22_models_manifest.json` /
`experiments/ltx23-phase0/ltx23_models_manifest.json` and stages them under `/workspace/models/`.

### 6.1 Image / keyframe (FLUX)

| Model | File | Used by |
| :--- | :--- | :--- |
| **FLUX.1-dev** (fp8) | `flux1-dev-fp8.safetensors` | Master Portraits, Start/End keyframes (with FLUX LoRA) |
| **FLUX.1-Kontext-dev** (fp8) | `flux1-kontext-dev-fp8.safetensors` | Identity-anchored keyframes/repair (`ReferenceLatent`) |
| **FLUX.1-Fill-dev** (fp8) | `flux1-fill-dev-fp8.safetensors` | Masked frame repair (LoRA capped at 0.45) |
| CLIP-L + T5-XXL + `ae` | `clip_l`, `t5xxl_fp8_e4m3fn`, `ae.safetensors` | FLUX text encoders / VAE |

### 6.2 Video (LTX-2.3 22B — default)

| Model | File | Notes |
| :--- | :--- | :--- |
| LTX-2.3 22B transformer | `ltx-2.3-22b-dev_transformer_only_fp8_scaled.safetensors` | Joint video+audio backbone |
| LTX-2.3 distilled LoRA | `ltx-2.3-22b-distilled-1.1_lora-dynamic_…bf16.safetensors` | 8-step fast mode |
| IC-LoRA Union Control | `ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors` | Optional structural guidance |
| Spatial upscaler x2 | `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` | Stage-2 2× refinement |
| Text projection + Gemma-3 12B | `ltx-2.3_text_projection_bf16`, `gemma_3_12B_it_fp8_scaled` | Text conditioning |
| Video/audio VAEs | `LTX23_video_vae_bf16`, `LTX23_audio_vae_bf16` | Tiled `float32` decode |

### 6.3 Video (Wan 2.2 14B MoE — legacy)

| Model | File |
| :--- | :--- |
| High-Noise expert | `wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors` |
| Low-Noise expert | `wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors` |
| LightX2V 4-step LoRAs | `wan2.2_i2v_lightx2v_4step_lora{,_high_noise}.safetensors` |
| Fun-Control (DWPose) | `wan2.2_fun_control_14B_fp8.safetensors` |
| Text encoder / VAE | `umt5_xxl_fp8_e4m3fn_scaled`, `wan_2.1_vae` |

### 6.4 Post & auxiliary

| Model | File | Role |
| :--- | :--- | :--- |
| **RIFE 4.26** | `rife426.pth` | Frame interpolation (48 fps export) |
| **MMAudio Large** | (MMAudio loader) | Foley synthesis from text |
| **LatentSync 1.6** | (LatentSync node) | Lip-sync in `lipsync` branch mode |
| **SAM2** | `DownloadAndLoadSAM2Model` | Segmentation masks |
| **Florence-2** | `DownloadAndLoadFlorence2Model` | Text-prompted masking |
| **DepthAnythingV2** | `depth_anything_v2_vitl.pth` | Depth conditioning |
| **Best-Face-ID Character Sheet** | `Best_FaceID_CharacterSheet_v1.0_LoRA.safetensors` | Zero-shot character turnarounds (Objective A4) |

### 6.5 LoRA training bases

FLUX.1-dev (`unsloth/FLUX.1-dev`), Wan 2.2 I2V A14B (`ai-toolkit/Wan2.2-I2V-A14B-Diffusers-bf16`),
LTX-2.3 (`Lightricks/LTX-2.3`) — all trained via `ostris/ai-toolkit`.

---

## 7. Production Pipeline (end-to-end)

```
                  ┌─────────────────────── LOCAL (macOS, ~/ComfyFactory) ────────────────────────┐
 Story JSON ─► import_or_init_story_bible ─► project.json (Bible) + shot.manifest.json (staged)
 (StudioMode)                                   │
                                                ▼
 factory_init (wizard + 4 pre-flight gates) ──► factory_up ──────────────────────────────┐
                                                │                                        │
                                                ▼                                   (SSH 22/tcp only)
                          ┌──────────────── REMOTE GPU POD (≥48 GB, ephemeral) ─────────┴──────────────┐
                          │  bootstrap: /dev/shm scratch, models, ComfyUI @127.0.0.1:8188, ai-toolkit    │
                          │                                                                              │
   (A) TRAIN (optional)   │  start_lora_training ─► detached tmux ai-toolkit ─► <Name>_{flux,wan22,ltx23}│
                          │        └─ get_job_status ─► Pull-and-Purge .safetensors ─► ~/ComfyFactory/loras
                          │                                                                              │
   (B) KEYFRAMES          │  generate_shot_keyframes ─► FLUX.1-dev / Kontext ─► start_frame.png (+end)   │
                          │        └─ regenerate (re-roll / Kontext / Brush+SAM2)                          │
                          │                                                                              │
   (C) REVIEW GATE        │  ── director approves in Director Studio (:8190 / side pane) ──               │
                          │                                                                              │
   (D) VIDEO RENDER       │  approve_and_render_video ─► LTX-2.3 joint AV (8k+1) OR Wan 2.2 MoE (4k+1)    │
                          │        └─ master.mkv (FFV1) + preview.mp4 + contact_strip + last_frame         │
                          │                                                                              │
   (E) PAUSE-AND-PIVOT    │  extract_and_repair_frame(K) ─► continue_from_repaired_frame(carry/pivot/lipsync)
                          └──────────────────────────────────────────────────────────────────────────────┘
                                                │
                                                ▼
   (F) EXPORT             export_or_compose_story ─► <project>_master_cut.mp4 (+RIFE 48fps, +MMAudio)
                                                │
   (G) SHUTDOWN           factory_down  (or auto via 30-min idle watchdog)
```

### 7.1 Objective presets (`session_defaults.json`)

| ID | Name | Engine / pipeline | LoRA stages |
| :--- | :--- | :--- | :--- |
| **A1** | Hero Dialogue & Joint AV (default) | LTX-2.3, 25-step dev, cfg 3.0 | flux, ltx23 |
| **A2_LTX** | Precision Blocking (FLF2V) | LTX-2.3 + Start/End guides | flux, ltx23 |
| **A2_WAN** | Dual-keyframe & DWPose | Wan 2.2 MoE, 24-step cfg 3.5 | flux, wan22_low_noise |
| **A3** | Fast Animatic (8-step distill) | LTX-2.3, 8-step cfg 1.0 | flux |
| **A4** | Zero-LoRA Secondary Cast | LTX-2.3 + Best-Face-ID board | (none) |
| **A5** | Pause-and-Pivot / Lip-Sync / Post | repair + continue + post-export | flux |
| **B1/B2/B3** | Training: FLUX rank 16 / LTX-2.3 AV / Wan 2.2 low-noise rank 32 | ai-toolkit | — |

### 7.2 Guardrails (enforced in code)

`1280×720` @ 24 fps, 5 s default; FLUX LoRA strength 0.85; FLUX-Fill cap **0.45**;
`LTXVTiledVAEDecode working_dtype="float32"`; auto `/free` VRAM between stages; **30-min idle
shutdown**; dataset 15–30 samples; Wan character LoRA restricted to the Low-Noise expert
(steps 12→24); frames snapped to `8k+1`/`4k+1`.

### 7.3 ComfyUI workflow DAGs (`workflows/`)

Each `*_pipeline.json` is API-format and paired with a `*_node_map.json` mapping semantic parameter
names → `(node_id, input_key)`.

| Pipeline | Purpose |
| :--- | :--- |
| `flux_keyframes_pipeline.json` | FLUX.1-dev/Kontext Start (+End) keyframes & Master Portrait |
| `ltx23_video_from_keyframes_pipeline.json` | LTX-2.3 joint AV, 2-stage, FLF2V guides, IC-LoRA |
| `ltx23_character_board_pipeline.json` | 4-panel turnaround board → LTX-2.3 AV |
| `wan22_video_from_keyframes_pipeline.json` | Wan 2.2 MoE I2V (dual expert, LightX2V, Fun-Control) |
| `flux_frame_repair_pipeline.json` | SAM2/Florence mask + Kontext/Fill frame repair |
| `wan22_frame_continue_pipeline.json` | Pause-and-Pivot continuation (carry/pivot/lipsync) |
| `post_export_pipeline.json` | RIFE VFI + MMAudio foley + final export |

### 7.4 Remote container lifecycle (`infra/`)

`bootstrap_*` scripts run on the pod: ensure `/dev/shm/factory_scratch` (RAM tmpfs, `0700`, gocryptfs
fallback), symlink scratch into ComfyUI `models/loras/scratch` + `input/output/scratch`, download
weights (parallel), and launch ComfyUI bound to `127.0.0.1:8188`. Images are published to GHCR by
`.github/workflows/docker-publish*.yml`. `entrypoint.sh` configures `sshd` from the RunPod
`PUBLIC_KEY`.

---

## 8. Interaction With Other Projects

Nairobiwood is not standalone — it plugs into a broader ecosystem on the same workstation.

### 8.1 StudioMode (`../StudioMode`) — the upstream creative studio

`/Users/leston/code/StudioMode` is a **separate, Higgsfield-SDK/MCP-driven multi-agent short-film
studio**. It runs a story → Scripter↔DoP alignment → cast → storyboard → shot → `final_cut.mp4`
process on **Higgsfield managed models** (Seedream v5, Soul v2, etc.) and tracks everything in a
**Production Bible** at `runs/<slug>/project.json`.

**The contract between them is the Production Bible / Story JSON.** Nairobiwood:
- `config.py` explicitly whitelists `../StudioMode` as an allowed root for path resolution
  (`nairobiwood_root.parent / "StudioMode"`).
- `import_or_init_story_bible` ingests either a **StudioMode `project.json`** (with `scenes` +
  `assets`) or a **raw Story JSON** and compiles it into Nairobiwood's own canonical bible
  (`studio_bible.py`, `schema_version 1.1.0`).
- The bible template embeds a `project.higgsfield_config` block (MCP URL, model routing) and per-shot
  `higgsfield_model` hints, i.e. the schema is deliberately Higgsfield-aware — **Nairobiwood is the
  "render locally/on-your-own-GPU" backend for bibles that StudioMode can author**.

Direction of flow: **StudioMode authors the bible → Nairobiwood renders it.** (Nairobiwood can also
be driven entirely on its own from a raw story JSON, e.g. `References/midnight_signal_story.json` or
`data/outputs/digital_architects/story.json`.)

### 8.2 Higgsfield (managed generation) — an alternative backend

The root `main.py` is a tiny **Higgsfield Seedance 2.5 verification** entrypoint
(`higgsfield_client.subscribe("bytedance/seedance-2.5/text-to-video", …)` using `HF_KEY`). The bible
schema references `https://mcp.higgsfield.ai/mcp`. So the project treats **Higgsfield** as a managed
alternative to its own Runpod/Vast.ai GPU pipeline — "point directly to Higgsfield … and/or deploy
ephemeral … ComfyUI factories" (README).

### 8.3 Antigravity (the host agent) & its plugin

Nairobiwood is consumed by **Antigravity** as an MCP server. A global plugin registers it:

```
~/.gemini/config/plugins/nairobiwood/
├── mcp_config.json     # runs mcp-server/.venv/bin/python -m comfy_factory_mcp.server
├── plugin.json         # display name, suggested prompts
└── skills/nairobiwood-director/{SKILL.md, references/runpod-integration.md}
```

The plugin passes `FACTORY_DATA_DIR`, `NAIROBIWOOD_ROOT`, `CONTAINER_IMAGE`, and `DIRECTOR_APP_HTML`
as env vars. This is the operational integration surface: **the agent calls MCP tools; the skills
document how.**

### 8.4 Cloud providers (Runpod / Vast.ai)

`cloud_providers.py` implements both as pluggable backends behind one protocol. Runpod uses GraphQL
(`api.runpod.io/graphql`); Vast.ai uses REST (`console.vast.ai/api/v0` and `/api/v1`, the latter for
instance listing after the v0 deprecation noted in `WORKFLOW_AUDIT.md`). Both are **SSH-only**;
Nairobiwood never opens `8188` publicly.

### 8.5 Sibling repos observed but *not* wired in

Other directories exist alongside Nairobiwood (e.g. `LTX_Trainer/`, `Ostris/`, `CinemaGen/`,
`CreativeStudio/`, `hig/`). There is **no code reference** from Nairobiwood to these; the only
explicit cross-repo coupling is **StudioMode** (path whitelist + bible ingestion) and the external
**Higgsfield** SDK/MCP.

### 8.6 External service endpoints

| Service | Endpoint | Used for |
| :--- | :--- | :--- |
| Runpod | `https://api.runpod.io/graphql` | GPU provisioning |
| Vast.ai | `https://console.vast.ai/api/v0` / `/v1` | GPU provisioning |
| Hugging Face | via `HF_TOKEN` | Model weight downloads |
| GHCR | `ghcr.io/dfleston/nairobiwood-{ltx23,wan22}` | Pre-baked container images |
| Higgsfield | `https://api.higgsfield.ai`, `mcp.higgsfield.ai/mcp` | Managed generation (alt backend) |

---

## 9. `studio_generation/` Audit — Confirmed Ad-Hoc

> **Status update (Track A):** executed — this folder is now archived at
> `experiments/archive/studio_generation/` (see `migration.md`).

**Verdict: confirmed.** The `studio_generation/` folder is a **scratch/debugging workspace**, not part
of the system. Evidence:

1. **No references from the product.** Nothing in `mcp-server/`, `workflows/`, `infra/`, or `mcp-app/`
   imports from or points at `studio_generation/`. It is a leaf.
2. **It reaches *into* the product via `sys.path` hacks** — every runnable script does
   `sys.path.insert(0, str(Path(__file__).parent / "../mcp-server/src"))` and then instantiates
   `FactoryService()` directly. That is the signature of a debug harness driving the real API, not a
   component of it.
3. **It is one-off and hard-coded** — scripts are tied to a specific experiment
   (`digital_architects`, `D_Leston`, `dl_leinad`), with absolute output paths and print-based
   narration ("🎬 …", "MISSION ACCOMPLISHED!").
4. **Several are pure prose, not code.** `cached_lora_success.py`, `final_summary.py`,
   `mcp_success_verification.py`, `analyze_first_vs_subsequent.py`, `compare_image_consistency.py`,
   `diagnose_lora_consistency.py` mostly **`print()` status text** and inspect file sizes — they
   perform no real operation (three of them never even import `FactoryService`).
5. **The repo itself says so.** `MCP_LTX23_LESSONS.md` explicitly lists as a mistake:
   *"❌ Create ad-hoc rendering scripts … ✅ Use FactoryService API properly"* — this folder is exactly
   the artifact that lesson warns against. `.vscode/AGENT_INSTRUCTIONS.md` also declares script
   creation prohibited.

### 9.1 Inventory & classification

| Script | Calls `FactoryService` | Real op? | Classification |
| :--- | :---: | :---: | :--- |
| `add_new_characters.py` | ✅ | ✅ | One-off: add chars to `digital_architects` |
| `consistent_d_leston_test.py` | ✅ | ✅ | One-off consistency experiment |
| `generate_d_leston_images.py` | ✅ | ✅ | One-off image batch |
| `generate_dl_leinad.py` | ✅ | ✅ | One-off character batch |
| `generate_existing_characters.py` | ✅ | ✅ | One-off |
| `generate_portraits.py` | ✅ | ✅ | One-off portrait batch |
| `process_complete_story.py` | ✅ | ✅ | One-off story run |
| `process_full_story.py` | ✅ | ✅ | One-off story run |
| `proper_ltx23_render_via_mcp.py` | ✅ | ✅ | One-off render (the "do it right" demo) |
| `simple_mcp_test.py` | ✅ | ✅ | One-off smoke test |
| `use_cached_lora_test.py` | ✅ | ✅ | One-off cache test |
| `cached_lora_success.py` | ✅* | ❌ | Print-only "summary" |
| `final_summary.py` | ✅* | ❌ | Print-only "summary" |
| `mcp_success_verification.py` | ✅* | ❌ | Print-only "verification" |
| `analyze_first_vs_subsequent.py` | ❌ | ❌ | Print-only analysis prose |
| `compare_image_consistency.py` | ❌ | ❌ | Print-only file-size comparison |
| `diagnose_lora_consistency.py` | ❌ | ❌ | Print-only diagnosis prose |
| `dl_leinad_story.json` | — | — | Sample story input (dup of root `dl_leinad_project.json`) |

\* imports `FactoryService` but the `main()` body only prints.

### 9.2 Which (if any) should become part of the workflow?

**Recommendation: none should be promoted as-is; extract the *lessons*, not the scripts.** The
behaviors worth keeping already exist in the product (or belong in `tests/`):

| Behavior in the ad-hoc scripts | Where it already lives / should live |
| :--- | :--- |
| End-to-end "render a shot via the public API" | **`tests/`** — should become a pytest that drives `FactoryService` against a mock/local ComfyUI (the suites already cover `shot_director`, `workflows`, `web_studio`) |
| VRAM-clearing between successive generations (the "first image is good, later ones aren't" finding) | **Product concern** — `comfy_client.free_vram()` + `auto_free_vram_between_stages`. Worth a **regression test** asserting `/free` is called between FLUX and video stages |
| Cached-LoRA reuse from `/dev/shm/session_cache/<char>` | **Product feature** — `ShotDirector._upload_character_lora` already caches by size check; the ad-hoc scripts were validating it. Keep as a **unit test** |
| Multi-shot consistency / likeness check | **Product gap** — no automated likeness/consistency QA exists. If wanted, add a real `qa_metrics` helper (e.g. face-embedding distance) + a `verify_shot_likeness` tool, not a print script |
| Story → characters → portraits → video drive-through | **Product** — already covered by `import_or_init_story_bible` → `generate_character_portrait` → `generate_shot_keyframes` → `approve_and_render_video` |

**Suggested action:** delete or archive `studio_generation/` (e.g. to `experiments/`), and fold any
genuinely useful assertions into `mcp-server/tests/`. Keep `dl_leinad_story.json` only if a sample
story fixture is wanted (there are already `References/midnight_signal_story.json` and
`data/outputs/digital_architects/story.json`).

---

## 10. Root-Level Ad-Hoc Scripts Audit

> **Status update (Track A):** executed — the root scratch scripts are now archived at
> `experiments/archive/root_scratch/` (and `experiments/archive/other_project/`); `main.py` moved to
> `experiments/higgsfield/`.

The repository **root** also contains scratch artifacts that are not part of the product:

| File | Verdict |
| :--- | :--- |
| `check_assets.py`, `check_comfyui_models.py`, `check_comfyui_objects.py`, `check_vastai_pods.py` | Debug probes (drive `FactoryService` / `VastAIProvider` directly). Superseded by `list_local_assets` / `factory_status`. Ad-hoc. |
| `create_flux_character_workflow.py`, `generate_characters_flux.py`, `simple_flux_character_gen.py`, `use_existing_flux_workflow.py`, `generate_dl_leinad_characters.py`, `generate_new_characters.py`, `import_project_and_generate.py`, `test_character_generation.py` | Early hand-rolled FLUX keyframe/portrait attempts — **all superseded** by `generate_character_portrait` / `generate_shot_keyframes` + the `flux_keyframes` pipeline. Ad-hoc. |
| `dl_leinad_project.json` | Sample project input (dup of `studio_generation/dl_leinad_story.json`). |
| `full_model_test.sh`, `quota_and_stream_test.sh` | **Unrelated** to Nairobiwood: Vertex AI / Gemini quota diagnostics for `gen-lang-client-0911525967`. Ad-hoc; belongs to a different project. |
| `main.py` | Higgsfield Seedance 2.5 SDK smoke test (alternative-backend probe). |

**Confirmed:** these are all exploratory leftovers; none is imported by the product. The canonical
ways to do what they did are the MCP tools / `nairobiwood-cli`.

**Genuine inputs/docs to keep:** `session_defaults.json` (used by `studio_init.py`), the workflow
JSONs, `infra/`, `mcp-app/`, `mcp-server/`, `References/`, `data/`, and the design docs
(`README.md`, `QUICKSTART.md`, `USER_MANUAL.md`, `ROADMAP.md`, `factory_up.md`, `TODO.md`,
`WORKFLOW_AUDIT.md`, `MCP_LTX23_LESSONS.md`, the two `*_spec.md` files, and the brief/build-plan
docs). `FLT/` and `experiments/ltx23-phase0/` are sample-output / validation artifacts — keep, but
they are not runtime.

---

## 11. Observations, Risks & Recommendations

### 11.1 Strengths

- **Clean separation**: creative state local, compute ephemeral; one `FactoryService` behind both MCP
  and HTTP.
- **Deterministic guardrails**: frame math, LoRA↔engine compatibility, VRAM caps, idle shutdown, and
  path-traversal guards are all in Python, not left to the model.
- **Cost safety**: SSH-only pods, immediate state persistence for teardown, duplicate-instance
  refusal (Vast.ai), 30-min idle watchdog.
- **Testable**: 10 pytest suites (~1.8k LOC) cover providers, workflows, bible/continuity, shot &
  branch director, video prep, security/SSH, and the web studio.

### 11.2 Risks / friction (cross-referenced to `WORKFLOW_AUDIT.md`)

1. **Many uncommitted changes** — the working tree has large diffs vs `origin/main` (~3.6k insertions)
   plus a long list of untracked files. Much of the system is not yet committed.
2. **Doc/code drift** — `README` / `plugin.json` still describe the product as "Wan 2.2 + FLUX" while
   the code default is `ltx23`; the Antigravity plugin `mcp_config.json` even pins
   `CONTAINER_IMAGE=nairobiwood-wan22`.
3. **Ad-hoc sprawl** — `studio_generation/` + root scratch scripts (this document) muddy the repo and
   contradict `.vscode/AGENT_INSTRUCTIONS.md`.
4. **Bootstrap latency & orphan pods** — documented in `WORKFLOW_AUDIT.md`: `factory_up` can time out
   mid-weight-download leaving a billable pod without a tunnel; the LTX-2.3 image historically omitted
   FLUX weights (hybrid two-stage bootstrap).
5. **Vast.ai API churn** — the `/api/v0` deprecation required moving instance listing to `/api/v1`.
6. **Idle-watchdog dependency** — auto-shutdown only runs while the MCP server process is alive; if
   the host agent exits, only manual `factory_down` protects billing.

### 11.3 Recommendations

1. **Archive the scratch** — move `studio_generation/` and the root `check_*.py` / `generate_*.py` /
   `create_*.py` / `*_test.sh` into `experiments/archive/` (or delete), and note in `README` that the
   canonical interfaces are the MCP tools + `nairobiwood-cli`.
2. **Promote the useful assertions to `tests/`** — VRAM-free-between-stages, cached-LoRA reuse, and an
   optional likeness/consistency check (see §9.2).
3. **Reconcile defaults & docs** — align `plugin.json` / `README` / plugin `mcp_config.json` to
   `ltx23` as the default engine.
4. **Harden `factory_up`** — make bootstrap non-blocking (or open the tunnel first) and add a
   `factory_attach` / `resume_tunnel` tool, as `WORKFLOW_AUDIT.md` already recommends.
5. **Commit the working tree** (or split it into a feature branch) so the current feature set is
   reproducible.
6. **Implement the pending TTS/LatentSync path** in `TODO.md` (`voices/` is already reserved) if
   dialogue-driven shots are in scope.

---

*Generated from direct source inspection of the Nairobiwood working tree on 2026-12-13.*
