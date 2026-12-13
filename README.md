# Nairobiwood — Portable AI Video Factory & Director Studio

A privacy-hardened, local-first AI video production factory controlled from macOS via Antigravity (`comfy-factory-mcp`). You can **point directly to Higgsfield** for managed image/video generation and cloud GPU workflows, **and/or deploy ephemeral zero-trust ComfyUI + LTX-2.3 / Wan 2.2 + FLUX factories on Runpod or Vast.ai** (`>= 48 GB` VRAM), paired with an optional CPU-only local `ai-toolkit` + Director UX setup.

> **New here?** See **[QUICKSTART.md](file:///Users/leston/code/Nairobiwood/QUICKSTART.md)** for the concise step-by-step startup, rendering, and shutdown checklist, **[USER_MANUAL.md](file:///Users/leston/code/Nairobiwood/USER_MANUAL.md)** for the creative walkthrough, and **[ROADMAP.md](file:///Users/leston/code/Nairobiwood/ROADMAP.md)** for our LTX-2.3 / IC-LoRA milestones.

## Compute & Generation Targets
- **Higgsfield (Managed Studio & GPU API):** Point directly to **Higgsfield** via the Antigravity `higgsfield` MCP server (`generate_image`, `generate_video`, `gpu_generate`, `gpu_rent`) for zero-infra keyframes, motion tests, or hosted GPU runs.
- **Vast.ai (Verified On-Demand GPUs):** Deploy **`LTX-2.3 22B` Joint Audio-Video + FLUX** (`ghcr.io/dfleston/nairobiwood-ltx23:latest`, 14 cached models: 9 LTX-2.3 + 5 FLUX.1-dev/Kontext weights) or **`Wan 2.2 14B MoE`** (`ghcr.io/dfleston/nairobiwood-wan22:latest`) onto verified `NVIDIA L40S` / `RTX 6000Ada` (`>= 48 GB`) instances (`CLOUD_PROVIDER=vastai` or `--provider vastai`, strictly SSH-tunneled to `127.0.0.1:8188`).
- **Runpod (Secure Cloud GPUs):** Deploy the same containers onto **Runpod** Secure Cloud (`CLOUD_PROVIDER=runpod` or `--provider runpod`, using `RUNPOD_API_KEY` + `RUNPOD_REGISTRY_AUTH_ID`, with optional `RUNPOD_NETWORK_VOLUME_ID` for ~1.5–2 min warm boots).
- **Lightweight Local CPU UX (`experiments/ltx23-phase0/Dockerfile.ux-local`):** Prepare datasets, captions, storyboards, and browse collected LoRAs/renders in `~/ComfyFactory` with zero idle GPU spend, dispatching bursty training or interactive renders on demand.

## Architecture Split
- **Code & Workflows (`/Users/leston/code/Nairobiwood`):**
  - `infra/` — Pre-baked Wan 2.2 CUDA 12.4 container (`infra/Dockerfile.wan22`, `ghcr.io/dfleston/nairobiwood-wan22:latest`) and LTX-2.3 companion container (`ghcr.io/dfleston/nairobiwood-ltx23:latest`), RAM `/dev/shm` scratch + ComfyUI 0.46+-safe physical `input/scratch` & `output/scratch` directories (`infra/bootstrap_wan22.sh`, `infra/entrypoint-wan22.sh`), model manifests (`infra/wan22_models_manifest.json`, `infra/models_manifest.json`), and CLI wrappers (`factory_up.sh`, `factory_down.sh`).
  - `workflows/` — Seven deterministic, annotated ComfyUI API-format DAGs (`wan22_keyframes_pipeline.json`, `wan22_video_from_keyframes_pipeline.json`, `ltx23_video_from_keyframes_pipeline.json`, `ltx23_character_board_pipeline.json`, `wan22_frame_repair_pipeline.json`, `wan22_frame_continue_pipeline.json`, `wan22_post_export_pipeline.json`) with companion `*_node_map.json` files. `ltx23_video_from_keyframes_pipeline.json` renders joint video + 48 kHz stereo audio with `LTXVTiledVAEDecode` (`working_dtype="float32"` so 16-bit FFV1 `.mkv` masters never overflow `float16`), while `wan22_video_from_keyframes_pipeline.json` pairs dual High-Noise & Low-Noise 4-step LightX2V LoRAs (`cfg=1.0`).
  - `mcp-server/` — Local Python `FastMCP` server, multi-cloud **Runpod** & **Vast.ai** provisioner (`22/tcp` SSH-only, zero public `8188` exposure), SSH tunnel + `rsync` + `shred` Pull-and-Purge lifecycle, async LoRA training (`ai-toolkit` FLUX, Wan 2.2 MoE, and LTX-2.3 audio-video with `do_audio: true` + `layer_offloading: true`), `.safetensors` header Engine ↔ LoRA compatibility validator (`lora_compat.py`), Start/End Keyframe gate (`FLUX.1-dev` -> `FLUX.1-Kontext` `ReferenceLatent` anchored via `outputs/<project>/characters/<char_id>/master_portrait.png`), Pause-and-Pivot branch manager (FFV1 lossless prefixes + 48 kHz audio splicing for both `4k + 1` Wan 2.2 and `8k + 1` LTX-2.3), StudioMode `project.json` casting persistence + `spoken_text`/`audio_cue` backfill (`/api/cast_config`), and offline/local asset uploads (`/api/upload_media`).
  - `mcp-app/` — Single-file bundled **Director Studio** UI (`mcp-app/dist/director.html`) supporting both the Antigravity side pane (`ui://comfy-factory/director.html`) and Safari/Chrome (`http://127.0.0.1:8190`), with Engine-filtered `LoRA` selectors, dynamic Section 4 Render Gate (`LTX-2.3 Joint Audio-Video` / `Wan 2.2 MoE` + separate Dialogue & Audio Cue inputs + dual-engine `Fast Distill` toggle), offline file picker fallbacks, and live Branch timeline switching.
- **Biometric & Media Assets (`~/ComfyFactory`, via `FACTORY_DATA_DIR`):**
  - `datasets/`, `loras/`, `voices/`, `outputs/`, `jobs/`, `.active_factory.json`

## Quick Start (Higgsfield / Vast.ai / Runpod)
1. *(Skip to step 4 if pointing directly to **Higgsfield** via the `higgsfield` MCP server without provisioning a container.)* Copy `.env.example` to `.env`, set `CLOUD_PROVIDER=vastai` (or `runpod`) and `HF_TOKEN`. The default engine is **LTX-2.3** (`LTX23_CONTAINER_IMAGE=ghcr.io/dfleston/nairobiwood-ltx23:latest`); set `CONTAINER_IMAGE=ghcr.io/dfleston/nairobiwood-wan22:latest` only if you switch to the Wan 2.2 MoE engine.
   - **For Vast.ai:** Set `VAST_API_KEY` (or `VAT_AI_API`) and `GHCR_TOKEN` (GitHub PAT with `read:packages`).
   - **For Runpod:** Set `RUNPOD_API_KEY`, `RUNPOD_REGISTRY_AUTH_ID=cmwxbl94d00nndc57dnkgk025`, and optionally `RUNPOD_NETWORK_VOLUME_ID` + `RUNPOD_DATACENTER_ID`.
   - The container is pre-baked with PyTorch 2.6.0+cu124, ComfyUI v0.46+, `ComfyUI-WanVideoWrapper`, and `ComfyUI-VideoHelperSuite` (skipping slow container pip builds). `infra/bootstrap_wan22.sh` mounts `/dev/shm/factory_scratch` for ephemeral character LoRAs, keeps `input/scratch` and `output/scratch` as physical directories for ComfyUI path containment, and pulls public Wan 2.2 base + LightX2V weights if not cached on `/workspace/models`.
2. Generate an SSH key if needed (`ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_factory -N ""`).
3. Start the factory via Antigravity (`factory_up(provider="vastai" | "runpod", ...)`) or CLI (prefer Ada Lovelace `L40S`/`RTX 6000 Ada` for native FP8 speed, with `A40` as budget fallback):
   ```bash
   # Vast.ai (verified on-demand L40S / RTX 6000Ada)
   ./infra/factory_up.sh --provider vastai --gpu-filter "L40S|RTX 6000Ada|RTX 6000 Ada|L40" --max-price-hr 1.29

   # Runpod Secure Cloud
   ./infra/factory_up.sh --provider runpod --gpu-filter "L40S|RTX 6000 Ada|H100|A100|RTX PRO 6000|A40" --max-price-hr 1.69
   ```
4. Launch the **Director Studio** in the Antigravity side pane (`open_director_studio`) or open `http://127.0.0.1:8190` in Safari/Chrome (`uv --directory mcp-server run nairobiwood-studio`).
5. Review **Start / End Keyframes** in Tab 1 before approving rendering (`LTX-2.3` for joint `1280×720` video + `48 kHz` audio in ~45–100s, or `Wan 2.2` 4-step LightX2V `cfg=1.0`), or scrub & branch from any frame in Tab 2 (**Pause-and-Pivot**: `carry`, `pivot`, `lipsync`, with optional **Step 1** mask repair or **Direct Step 2** continuation).
6. Terminate the active Runpod pod or Vast.ai instance and close tunnels immediately when finished (`factory_down` or `./infra/factory_down.sh`).

## Config Reference

### LTX-2.3 Joint Audio-Video (`1280×720` @ `24 fps` + `48 kHz` Stereo Audio on `L40S 48 GB`)

| LTX-2.3 Mode | Sampling Schedule | Measured Time (`4–5s` Clip) | Est. Cost (`L40S` `$0.63–$0.86/hr`) | Best Used For |
| :--- | :--- | :--- | :--- | :--- |
| **Fast Distilled** (`use_fast_distill_lora=True`) | `8` Stage-1 + `3` Stage-2 (2× upscale), `cfg=1.0` | ~45 – 65 sec | ~$0.010 – $0.015 / shot | Scene blocking, secondary characters, rapid iteration |
| **Full Cinema Dev** (`use_fast_distill_lora=False`) | `25` Stage-1 + `3` Stage-2 (2× upscale), `cfg=3.0` | ~94 – 120 sec *(verified Frame-26 Pivot: `94.47s`)* | ~$0.017 – $0.025 / shot | Hero actor close-ups (`Leinad` audio-video LoRA), Pause-and-Pivot branches |

### Wan 2.2 14B MoE Reference (**10 seconds of `720p` video**, two 5-sec / 121-frame segments)

| Configuration | A40 (48 GB Ampere — $0.59/hr) | L40S / RTX 6000 Ada (48 GB Ada Native FP8 — ~$0.86/hr) | H100 (80 GB Hopper Native FP8 + FlashAttn3 — ~$2.39/hr) |
| :--- | :--- | :--- | :--- |
| **Fast Mode** (`use_fast_distill_lora=True`, 4 steps, `cfg=1.0`, LightX2V + Character LoRA) | ~6 – 8 min *(~3–4 min per 5s clip)* | ~2.5 – 3.5 min *(~90 sec per 5s clip)* | ~60 – 90 sec *(~35–45 sec per 5s clip)* |
| **Full Cinema Mode** (`use_fast_distill_lora=False`, 24 steps, `cfg=3.5`) | ~160 – 170 min *(~85 min per 5s clip)* | ~22 – 30 min *(~11–15 min per 5s clip)* | ~8 – 12 min *(~4–6 min per 5s clip)* |

> **Note:** On our actual 121-frame A40 benchmark (`s01_sh01`), **Fast Mode** measured **`13.5 min` GPU time** (`15.8 min` wall clock) per 5s shot vs. **`113.5 min` GPU time** in **Full Cinema Mode**.

- **Fast Mode (Default):** Runs `4` MoE steps (`2` High-Noise + `2` Low-Noise) with dual LightX2V distillation LoRAs and `cfg=1.0` (**4 forward passes** total), keeping models warm in VRAM across shots.
- **Full Cinema Mode:** Runs `24` undistilled MoE steps (`12+12`) with classifier-free guidance `cfg=3.5` (**48 forward passes** total), multiplying compute time by ~8–12×.
- **Comparative Assessment:** Side-by-side testing on `s01_sh01` showed virtually identical `D_Leston` facial likeness, hand/prop detail, and 35mm lighting in Fast Mode at **8.38× faster GPU speed** and **~88% lower cost** (`~$0.04` and `~3 min` per 10s video on native-FP8 `L40S`, vs. Ampere `A40` which lacks hardware FP8 Tensor Cores and emulates FP8 in software).
