# Nairobiwood Quick-Start Guide

Fast startup and operating checklist for the **Nairobiwood** Runpod / Vast.ai video factory supporting both **LTX-2.3 22B Joint Audio-Video + FLUX** (`ghcr.io/dfleston/nairobiwood-ltx23:latest`) and **Wan 2.2 14B MoE** (`ghcr.io/dfleston/nairobiwood-wan22:latest`).

---

## Prerequisites & `.env` Checklist

Ensure `/Users/leston/code/Nairobiwood/.env` (see [.env.example](file:///Users/leston/code/Nairobiwood/.env.example)) contains:

```dotenv
FACTORY_DATA_DIR=~/ComfyFactory
CLOUD_PROVIDER=runpod  # or vastai
RUNPOD_API_KEY=<your-runpod-api-key>
VAST_API_KEY=<your-vast-api-key>
HF_TOKEN=<your-huggingface-token>
GHCR_USERNAME=dfleston
GHCR_TOKEN=<github-pat-read-packages>
SSH_KEY_PATH=~/.ssh/id_ed25519_factory

# Pre-baked ComfyUI containers (LTX-2.3 Joint AV default engine, Wan 2.2 MoE legacy)
CONTAINER_IMAGE=ghcr.io/dfleston/nairobiwood-wan22:latest
LTX23_CONTAINER_IMAGE=ghcr.io/dfleston/nairobiwood-ltx23:latest
RUNPOD_REGISTRY_AUTH_ID=cmwxbl94d00nndc57dnkgk025

# Optional (recommended on Runpod): Attach a persistent Runpod Network Volume pre-seeded
# with base weights so boots take ~1.5-2 min instead of ~15-25 min cold HF pulls.
RUNPOD_NETWORK_VOLUME_ID=
RUNPOD_DATACENTER_ID=
```

* **GHCR Pulls:** Private `ghcr.io` images require a classic GitHub PAT (`read:packages`) registered on Runpod (`RUNPOD_REGISTRY_AUTH_ID`) or configured via `GHCR_TOKEN` (or `GPToken`) for Vast.ai.
* **Biometric Zero-Trust:** Private character LoRAs (`~/ComfyFactory/loras/<character>/`) are never baked into container images; they are uploaded ephemerally to remote RAM (`/dev/shm/factory_scratch/active_loras/`) per session and shredded after completion.

---

## 1. Start the Factory (`factory_up`)

Start a GPU pod/instance (`>= 48 GB` VRAM, SSH `22/tcp` only, port `8188` bound strictly over SSH tunnel):

* **In Antigravity (LTX-2.3 Joint AV):** Call `factory_up(provider="vastai", engine="ltx23", gpu_filter="L40S|RTX 6000Ada|RTX 6000 Ada|L40", max_price_hr=1.69)`
* **In Antigravity (Wan 2.2 MoE):** Call `factory_up(provider="vastai", engine="wan22", gpu_filter="L40S|RTX 6000Ada|RTX 6000 Ada|L40", max_price_hr=1.69)`
* **From CLI (Runpod):**
  ```bash
  ./infra/factory_up.sh --gpu-filter "L40S|RTX 6000 Ada|A40" --max-price-hr 1.29
  ```
* **From CLI (Vast.ai):**
  ```bash
  ./infra/factory_up.sh --provider vastai --gpu-filter "L40S|RTX 6000Ada|RTX 6000 Ada|L40" --max-price-hr 1.29
  ```

> **GPU Performance Note:** Prefer **Ada Lovelace (`L40S`, `RTX 6000 Ada`)** or **Hopper (`H100`)** GPUs when available—they execute native hardware FP8 (~45–95s per 4–5s LTX-2.3 shot or ~90s per 5s Wan 2.2 4-step shot). **Ampere (`A40`)** works reliably as a budget fallback (`$0.59/hr`) but dequantizes FP8 in software.

---

## 2. Open Director Studio & Configure Character Casting

* **Antigravity UI:** Call `open_director_studio` (opens the interactive side pane and starts localhost studio on `http://127.0.0.1:8190`).
* **Standalone Browser UI:**
  ```bash
  /Users/leston/code/Nairobiwood/mcp-server/.venv/bin/python -m comfy_factory_mcp.web_studio
  ```
* **Stage Story Bible:** Call `import_or_init_story_bible(project_name="...", story_or_bible_path="...")` (or use **1. StudioMode Production Bible** in the UI) to build per-shot manifests under `~/ComfyFactory/outputs/<project_name>/`.
* **Per-Character Casting & Compatibility Check (`Engine` & `LoRA`):** In each character card, pick **`LTX-2.3 (Audio)`** or **`Wan 2.2 MoE`** and assign a `.safetensors` LoRA or `(None / Master Portrait)` — header inspection (`lora_compat.py`) tags every LoRA (`[LTX-2.3]`, `[Wan 2.2]`, `[FLUX Keyframe]`), disables incompatible choices, and blocks mismatched saves (`HTTP 400` on `/api/cast_config`) and renders before hitting the GPU.
* **Where Master Portraits Are Stored:** Generated and manually uploaded portraits save per-project to `~/ComfyFactory/outputs/<project_name>/characters/<char_id>/master_portrait.png` and persist into `project.json` (`casting.master_portrait_path`) and `shot.manifest.json` (`keyframes.reference_anchor_path`). When offline (`factory_down`), **Update Master Portrait** and **Load Media** open a local file picker so you can still bind `.safetensors` LoRAs, portraits, or media locally.

---

## 2b. Cast Reference Sheets (FLUX.3 `character_sheet`)

One canonical image per character — three full-height views plus a head inset — that the keyframe stage is then held against. Runs on the `flux3` role, and is the *pre-production* step: it replaces `generate_character_portrait`.

```bash
CLI=./mcp-server/.venv/bin/nairobiwood-cli

# after staging a story: create characters/<char_id>/{face,body,outfits,props} + character.json
$CLI character-sync --project <project>

# after dropping photos into a character's face/ and body/: write them into each sidecar
$CLI character-scan --project <project>

# preview the compiled prompt and panel plan (no pod), then render
$CLI character-sheet --project <project> --char-id <char_id> --dry-run
$CLI character-sheet --project <project> --char-id <char_id>
```

* `character-sync` **never** rewrites an existing `references` list, so re-running the setup step cannot lose a hand-made one. `character-scan` is the pass that does — it reports `references_added` / `references_removed` per character, which answers *"did my new photos land?"*. Both take `--char-id` to work on one character.
* Identity text (`name` / `appearance` / `wardrobe`) is filled into each `character.json` from `project.json → assets.characters` and then **overrides** the bible for that character — so one sidecar can pin an age for a character the bible describes as "child then adult".
* iPhone `.heic` photos need no pre-conversion: the workflow converts them to PNG in place (macOS `sips` or `pillow-heif`). **Not ffmpeg** — it decodes HEIC's tile grid wrongly and silently, emitting 512×512 for a 3088×2316 photo.
* The sheet lands at `characters/<char_id>/character_sheet.png` (1536×864 `standard`; `--layout headshot` gives 1024×1024).

---

## 3. Generate & Approve Keyframes (FLUX.1-dev + FLUX.1-Kontext)

1. Generate character portraits (`generate_character_portrait` via `FLUX.1-dev`) for LoRA-free characters and scene/shot keyframes (`generate_scene_keyframes`, `generate_shot_keyframes`). When a character has a `master_portrait.png` and no FLUX LoRA, `generate_shot_keyframes` automatically routes through `FLUX.1-Kontext` (`ReferenceLatent`) to preserve identity.
2. Iterate on any start/end frame in Studio (`regenerate_shot_keyframe`), use **Rebuild with Suggestion** (Kontext-anchored), or upload local frames via **Load Media**.

> **Base Weights Cache Note:** For the full hybrid workflow (`engine="ltx23"` + FLUX keyframes), stage all 14 foundation weights (9 LTX-2.3 + 5 FLUX.1-dev / FLUX.1-Kontext / CLIP-L / T5XXL / `ae.safetensors`) onto `/opt/ComfyUI/models/` once per warm session pod. (`ghcr.io/dfleston/nairobiwood-wan22:latest` auto-downloads only Wan 2.2 weights by default.)

---

## 4. Render Video Shots (`LTX-2.3 Joint AV` or `Wan 2.2 4-Step MoE`)

Once a shot's `start_frame.png` is approved, render it with:

```text
approve_and_render_video(project_name="leinad_vortices_e2e", shot_id="s01_sh01", engine="ltx23")
```

Engine behaviors & Section 4 **Render Gate** (heading/badge adapts dynamically to **`LTX-2.3 Joint Audio-Video`** vs **`Wan 2.2 MoE`**, and syncs `spoken_text` + `audio_cue` separately from `project.json`):
* **`engine="ltx23"` (Recommended for Joint Audio-Video):** Animates your approved FLUX `start_frame.png` via `LTXVImgToVideoConditionOnly` + `8k + 1` frames (`24 fps`) + synchronized `48 kHz` stereo audio, automatically injecting character `<trigger>`, `spoken_text`, and `audio_cue`. **Fast Distill Mode** checked (`use_fast_distill_lora=True`) runs Distilled `1.1` LoRA (`8` steps, `cfg=1.0`, ~45–65s); unchecked (`False`) bypasses it for **full `25`-step `dev` (`cfg=3.0`, ~94–120s)** hero likeness & voice. Decodes via `LTXVTiledVAEDecode` (`working_dtype="float32"`) so both `.mp4` preview and lossless FFV1 `.mkv` master stay corruption-free.
* **`engine="wan22"`:** Uses dual **LightX2V 4-step LoRAs** when Fast Distill is checked (`steps=4`, `cfg=1.0`; uncheck for `24`-step `cfg=3.5` full MoE) with `unload_models=False` warm VRAM retention and optional `Start + End` / `DWPose` / `WAV` conditioning.

Outputs saved locally under `~/ComfyFactory/outputs/<project>/shots/<shot_id>/`:
* `<shot_id>_master.mkv` (lossless FFV1 archival master + `pcm_s16le` 48 kHz audio when present)
* `<shot_id>_preview.mp4` (H.264 web preview + AAC 48 kHz audio)
* `<shot_id>_contact_strip.png` & `<shot_id>_last_frame.png`

---

## 5. Pause-and-Pivot Branching & Final Master Cut

* **Direct Step 2 Frame-K Pivot (No Step 1 Required):** Scrub to `Frame K` in Tab 2, pick **`Pivot`** (or `Carry`), enter a **Continuation Prompt** describing what changes from `Frame K` onward (e.g., *"a monarch butterfly flies into the scene and Leinad follows it"*), and click **Continue From Frame K** (`continue_from_repaired_frame` creates a lossless `0..K-1` prefix + audio checkpoint and renders forward).
* **Step 1 + Step 2 Surgical Frame Repair:** Only run **Step 1 — Repair Frame K** (`extract_and_repair_frame` via `FLUX Kontext` or `FLUX Fill` with a brush/SAM2 mask) when `Frame K` itself has an artifact or needs an edit baked onto Frame `K` before continuing forward.
* **Compose Final Cut:** `export_or_compose_story(project_name="...")` stitches shot masters into `<project>_master_cut.mp4` while preserving synchronized audio streams.

---

## 6. Mandatory Shutdown (`factory_down`)

Stop billing as soon as your batch finishes:

* **In Antigravity:** Call `factory_down()`
* **From CLI:**
  ```bash
  ./infra/factory_down.sh
  ```

Always confirm via `factory_status` (or Runpod dashboard) that zero pods remain active.
