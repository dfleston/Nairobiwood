# LTX-2.3 + `Alissonerdx/LTX-Best-Face-ID` Phase 0 Validation

Isolated test harness to benchmark **LTX-2.3 (22B FP8)** + **`Best_FaceID_v1.0_LoRA`** (`Alissonerdx/LTX-Best-Face-ID` + `ComfyUI-BFSNodes`) and **LTX-2.3 LoRA training via `ostris/ai-toolkit`** against the locked-in **Wan 2.2 (4-step LightX2V) + `edge-tts` + `LatentSync 1.6`** *Midnight Signal* baseline (`329.3s + 63.1s = 6.54 min` GPU, `~$0.087`/shot on Vast.ai L40S).

Zero changes are made to production `infra/`, `mcp-server/`, or `workflows/`.

## Contents

- [Dockerfile](./Dockerfile) — Dual-venv isolated container (`EXPOSE 22` only):
  - `/opt/venv`: Python 3.11 + PyTorch 2.6.0 (`cu124`) + latest ComfyUI + `ComfyUI-LTXVideo` + `ComfyUI-BFSNodes` + `ComfyUI-KJNodes` + `ComfyUI-VideoHelperSuite`.
  - `/opt/ai-toolkit`: Isolated `ostris/ai-toolkit` (`cu126` Python 3.12 `.venv`, `.ffmpeg`, `.node`) + pre-built Next.js Training UI bound strictly to `127.0.0.1:8675` + automatic ComfyUI VRAM flush hook in `run.py`.
  - Published via [.github/workflows/docker-publish-ltx23.yml](../../.github/workflows/docker-publish-ltx23.yml) as `ghcr.io/dfleston/nairobiwood-ltx23:latest`.
- [start_ltx23_services.sh](./start_ltx23_services.sh) & [entrypoint.sh](./entrypoint.sh) — Shared idempotent supervisor setting `/dev/shm/factory_scratch`, symlinking `ai-toolkit/{datasets,output}` into RAM scratch, seeding `aitk_db.db`, starting Training UI on `127.0.0.1:8675`, and starting ComfyUI on `127.0.0.1:8188 --reserve-vram 14` (unless `SKIP_COMFY_BOOTSTRAP=1`).
- [ltx23_models_manifest.json](./ltx23_models_manifest.json) & [bootstrap_ltx23.sh](./bootstrap_ltx23.sh) — Un-gated HF inference weights (`~47.03 GB` total) pulled on boot when ComfyUI is enabled.
- [train_ltx23_lora.py](./train_ltx23_lora.py) — Trains LTX-2.3 character LoRAs on 48 GB+ GPUs (`L40S` default) via `ostris/ai-toolkit` (`arch: "ltx2.3"`, `float8` quantization, `low_vram: true`, `layer_offloading: true`, `do_audio: true`), supporting both headless YAML runs and `--ui-only` browser sessions over SSH (`http://127.0.0.1:8675`).
- [Dockerfile.ux-local](./Dockerfile.ux-local) & [init_studio.py](./init_studio.py) — CPU-only `~400 MB` local `ai-toolkit` UX container (`http://127.0.0.1:8676`) backed by `~/ComfyFactory` so dataset curation, captioning, and LoRA/storyboard browsing cost zero GPU hours.
- [run_phase0.py](./run_phase0.py), [validate_leinad_v2.py](./validate_leinad_v2.py), & [run_e2e_studiomode_hybrid.py](./run_e2e_studiomode_hybrid.py) — Downstream ComfyUI inference validation (`1280x720`, `24 fps`, joint audio-video), including the hybrid StudioMode E2E test combining FLUX-built characters (`Elena Vance`) with the trained audio-video LoRA (`Leinad`).

## 1. Headless LTX-2.3 LoRA Training (48 GB `L40S` via `ai-toolkit`)

```bash
/Users/leston/code/Nairobiwood/mcp-server/.venv/bin/python \
  experiments/ltx23-phase0/train_ltx23_lora.py \
  --provider runpod \
  --dataset-dir ~/ComfyFactory/datasets/Leinad_v2_curated \
  --trigger-word leinad \
  --steps 1500 \
  --checkpoints-dir ~/ComfyFactory/loras/Leinad/checkpoints_aitk
```

## 2. Interactive `ai-toolkit` Training UI Mode (`:8675`)

Stages your local dataset into remote RAM scratch, forwards `http://127.0.0.1:8675` over encrypted SSH, waits while you run/tune jobs in the browser, and collects `.safetensors` + shreds scratch when you press `Ctrl+C`:

```bash
/Users/leston/code/Nairobiwood/mcp-server/.venv/bin/python \
  experiments/ltx23-phase0/train_ltx23_lora.py \
  --provider runpod \
  --dataset-dir ~/ComfyFactory/datasets/Leinad_v2_curated \
  --trigger-word leinad \
  --ui-only
```

Pass `--with-comfy` to also bootstrap ComfyUI and forward `http://127.0.0.1:8188` on the same pod.

## 3. Downstream ComfyUI Inference Validation

```bash
/Users/leston/code/Nairobiwood/mcp-server/.venv/bin/python \
  experiments/ltx23-phase0/run_phase0.py
```

Or validate a newly trained `.safetensors` LoRA + character board in a single L40S session:

```bash
/Users/leston/code/Nairobiwood/mcp-server/.venv/bin/python \
  experiments/ltx23-phase0/validate_leinad_v2.py
```

## Roadmap

- [x] **Test Mixed Mode (`Dockerfile.ux-local` + `init_studio.py`):**
  - Built and verified the lightweight CPU-only UX container (`Dockerfile.ux-local` / `nairobiwood-ux` on `http://127.0.0.1:8676`) with `~/ComfyFactory` bind-mounted to `/data/comfyfactory`.
  - Verified dataset preparation, Prisma DB initialization, portable caption export (`leinad_with_sound_captions.json`), and GPU LTX-2.3 audio-video LoRA training (`leinad_with_sound_ltx23_1000_offload.safetensors`).
- [x] **Hybrid FLUX + LTX-2.3 StudioMode E2E & Frame-K Pause-and-Pivot (`run_e2e_studiomode_hybrid.py`):**
  - Verified `leinad_vortices_e2e` combining FLUX-built characters (`Elena Vance`) and LTX-2.3 audio-video LoRA (`Leinad`), `LTXVTiledVAEDecode` (`working_dtype="float32"`), unified `master_cut.mp4` audio concatenation, and **Direct Step 2** Frame-26 butterfly `pivot` (`branch_pivot_91d780` in `94.47s`).

## Director Board: Coherencia StudioMode (FLUX + LTX-2.3)

En **1. StudioMode** (`http://127.0.0.1:8190`) se definen a nivel de proyecto (`Target Project Folder` en `~/ComfyFactory/outputs/<proyecto>`):
- **Engine:** `Wan 2.2 MoE` o `LTX-2.3 (22B FP8 + Audio)`.
- **Character LoRA:** `(None / Master Portrait)` o cualquier `.safetensors` en `~/ComfyFactory/loras/` (persistido en `project.json` vía `/api/cast_config`).

Flujo híbrido con **FLUX**:
1. **Start / End Keyframe:** FLUX genera o edita los keyframes usando tu **FLUX LoRA** o anclando `master_portrait.png` con **FLUX.1-Kontext** (`ReferenceLatent`), o carga un archivo local con **Load Media**.
2. **Render Gate:** Toma esos keyframes de FLUX como ancla I2V (`0.95` Stage 1 / `0.85` Stage 2) y ejecuta **LTX-2.3** con el **Character LoRA** de LTX seleccionado + audio conjunto `48 kHz` (`working_dtype="float32"`).
3. **Timeline Scrub, Direct Pivot & Repair:** Usa **Direct Step 2 (`Pivot`)** para ramificar desde cualquier `Frame K` limpio sin inpainting previo (ej. Frame 26 en `leinad_vortices_e2e`), o ejecuta **Step 1 (`FLUX Kontext / Fill`)** antes de **Step 2** cuando necesites reparar `Frame K` — conservando siempre `Engine`, `LoRA` y audio sincronizado.
