# Nairobiwood Session Initialization (`factory_init` -> `factory_up`) & Dataset Prep Specification

> **Purpose:** Blueprint for turning Nairobiwood's multi-backbone AI film studio (`FLUX.1-dev` / `FLUX.1-Kontext-dev` / `FLUX.1-Fill` + `LTX-2.3 22B` Joint AV + `Wan 2.2 14B` MoE) into a deterministic, zero-waste session launch sequence (`factory_init` -> `factory_up`), backed by [`session_defaults.json`](file:///Users/leston/code/Nairobiwood/session_defaults.json), native-FPS `8n + 1` video dataset preparation (`prepare_training_videos`), and First-Last Frame (`FLF2V`) guide anchoring in LTX-2.3.

---

## 1. Purpose & Low-Cost Agent Design Philosophy

Nairobiwood prevents OOM crashes, incompatible LoRA bindings, and runaway cloud billing by resolving compute topology, workload mode, objective-specific model-LoRA pairings, and architectural guardrails **before** provisioning any Runpod or Vast.ai GPU pod.

### Why This Works Reliably With a Low-Cost / Fast Agent or Model

A lightweight or low-cost model operating Nairobiwood via MCP must **never** be trusted to perform mental frame math (`8k + 1` / `4k + 1`), parse `.safetensors` headers, remember `<= 0.45` `FLUX Fill` caps, or hand-wire ComfyUI node IDs. Instead, **100% of branching logic, shorthand parsing, default population, and validation lives in deterministic Python** (`mcp-server/src/comfy_factory_mcp/studio_init.py`) driven by [`session_defaults.json`](file:///Users/leston/code/Nairobiwood/session_defaults.json) and [`lora_compat.py`](file:///Users/leston/code/Nairobiwood/mcp-server/src/comfy_factory_mcp/lora_compat.py):

1. **Prompt Window Offloads Reasoning:** The MCP server exposes a structured `@mcp.prompt("factory_init")` prompt window and a stateful `factory_init` tool that returns a compact, pre-formatted 4-step wizard + `status` enum (`"needs_input" | "preflight_ready" | "blocked" | "launched"`).
2. **One-Line Shorthand Parsing in Python:** Whether the user selects options in a UI modal or types `"1, A, A1, project=pilot, char=D_Leston, 5s"` in chat, Python parses and validates every field deterministically.
3. **Hard Guardrails Enforced in Code:** `studio_init.py` and `ShotDirector` lock `LTXVTiledVAEDecode` to `working_dtype="float32"`, cap `FLUX Fill` LoRA strength at `0.45`, restrict Wan 2.2 character LoRAs to the Low-Noise Expert (`steps 12->24`), snap frame counts to `8k + 1` / `4k + 1`, and arm the `30 min` idle auto-shutdown watchdog.

```mermaid
flowchart TD
    U["User or Low-Cost Agent"] --> PW["MCP Prompt Window: '@mcp.prompt(factory_init)' or Studio Boot Modal ('ui://comfy-factory/director.html')"]
    PW --> SM["Deterministic Wizard State Machine ('studio_init.py' + 'session_defaults.json')"]
    SM -->|"Missing required slots"| Ask["Return compact 4-step prompt + shorthand hint ('status=needs_input')"]
    Ask --> U
    SM -->|"All 4 steps resolved"| Gate["4 Automated Pre-Flight Validation Hooks"]
    Gate -->|"1. LoRA <-> Engine check ('lora_compat.py')\n2. Dataset & Disentangled Schema Gate (Modes B/C)\n3. 8k+1 / 4k+1 & 32x Spatial Snap\n4. 30m Idle Billing Safeguard"| Check{"All Gates Pass?"}
    Check -->|"No"| Block["Return 'status=blocked' + exact fix instructions (Zero GPU billing)"]
    Check -->|"Yes + Topology [3] Offline Prep"| Off["Open local Director Studio ':8190' ($0/hr, 'factory_down' state)"]
    Check -->|"Yes + Confirm Launch"| Up["Persist '.active_session.json' (0600) -> Call 'factory_up(engine=...)'"]
    Up --> Pod["SSH-only >=48 GB GPU ('127.0.0.1:8188' tunnel) + 30m Idle Watchdog"]
```

---

## 2. MCP Prompt Window & 4-Step Session Initialization Wizard

### Three Synchronized MCP Entry Surfaces

To ensure both chat-first low-cost agents and visual directors get the exact same guardrails, `factory_init` is exposed across three synchronized surfaces backed by one Python `SessionWizard` service:

1. **Native MCP Prompt Window (`@mcp.prompt("factory_init")` in `server.py`):**
   - Exposes typed prompt arguments (`topology`, `mode`, `objective`, `project_name`, `character_id`, `duration_sec`, `overrides_json`).
   - Dynamically populates available projects, characters, dataset counts, and detected `.safetensors` architectures from `FactoryService.list_local_assets()` so the client prompt window renders live choices without extra LLM tool calls.
2. **Two-Phase Deterministic MCP Tool (`factory_init` in `server.py` & `service.py`):**
   - **Phase 1 (`confirm=False` or incomplete inputs):** Accepts either structured parameters (`topology`, `mode`, `objective`, `project_name`, `character_id`, `duration_sec`, `overrides`) or a raw `shorthand` string (e.g., `"1, A, A1, project=pilot, char=D_Leston, 5s"`). Returns compact JSON containing `status`, `wizard_prompt_markdown`, `resolved_config`, and `preflight_report`.
   - **Phase 2 (`confirm=True`):** Re-runs all 4 pre-flight hooks; if valid, persists `~/ComfyFactory/.active_session.json` (mode `0600`), arms the idle shutdown timer, and either starts offline studio (`[3] offline_prep`) or invokes `factory_up(...)` with the resolved `engine` (`"ltx23"` or `"wan22"`).
3. **Director Studio Boot Modal (`ui://comfy-factory/director.html` & `http://127.0.0.1:8190`):**
   - Adds a pre-flight Boot Wizard modal inside the existing `PANE_META` MCP App UI calling `/api/tool/factory_init`.
   - Displays live green/red pre-flight badges (`LoRA Header Match`, `Dataset Gate`, `8k+1 Frame Snap`, `30m Idle Cap`) and keeps the `Launch GPU Session` button disabled until every gate passes.

---

### Interactive 4-Step Boot Wizard Flow

#### Step 1: Compute Topology (`topologies` in [`session_defaults.json`](file:///Users/leston/code/Nairobiwood/session_defaults.json))

> **Prompt:** *"Select execution topology for this session:"*

| Option | Key | Vault & Scratch | GPU & Sync Behavior |
| :--- | :--- | :--- | :--- |
| **`[1]` Mixed Hybrid (Default)** | `mixed_hybrid` | Local Mac vault (`~/ComfyFactory/`) + local Director Studio (`:8190`) | Ephemeral Runpod / Vast.ai GPU (`>= 48 GB` VRAM, SSH `22/tcp` only), `/dev/shm/factory_scratch` RAM-disk, `/workspace` model cache, automatic `Pull-and-Purge` shred. |
| **`[2]` Pure Cloud (Remote-First)** | `pure_cloud` | Remote persistent `/workspace/ComfyFactory` + `/workspace/scratch` | `pull_and_purge: false`; datasets, LoRAs, and renders remain on persistent cloud storage for headless batch runs or cloud-to-cloud ingestion. |
| **`[3]` Offline / Zero-GPU Prep** | `offline_prep` | Local Mac vault (`~/ComfyFactory/`) + Director Studio (`:8190`) | \$0/hr (`factory_down` state, `min_vram_gb: 0`); dataset slicing/tagging, JSON manifest validation, offline Master Portrait / LoRA assignment, and shot blocking. |

#### Step 2: Primary Workload Mode

> **Prompt:** *"What is the primary workload for this session?"*

- **`[A]` Production Inference (Keyframes, Video Renders, Repair & Export)** -> Boots `tmux: nw_comfy` (`127.0.0.1:8188`) with `/free` VRAM purge hooks active between `FLUX` and video backbones (`auto_free_vram_between_stages: true`).
- **`[B]` Character LoRA Training (`ai-toolkit` / `musubi-tuner`)** -> Boots detached background `tmux: nw_lora_*` telemetry pipeline; skips loading heavy video inference graphs to dedicate full VRAM (`>= 48 GB`) to training.
- **`[C]` Hybrid Training -> Immediate Test Render** -> Runs detached training first, auto-collects checkpoints (`500 / 1000 / 1500`), and warms up ComfyUI for immediate validation shots.

#### Step 3: Session Objective & Model-LoRA Architecture Binding

Based on Step 2, the wizard maps the user's creative goal directly to verified entries under `objectives` in [`session_defaults.json`](file:///Users/leston/code/Nairobiwood/session_defaults.json) and runs `lora_compat.py` header checks immediately:

**If Inference (`[A]`):**
- **`[A1]` Hero Dialogue & Joint Audio-Video (Default)**
  - *Stack:* `FLUX.1-dev` + `FLUX.1-Kontext-dev` (`<Name>_flux.safetensors` @ `0.85`) -> `LTX-2.3 22B` (`<Name>_ltx23_*.safetensors`, `use_fast_distill_lora=False`, `25` steps, `CFG=3.0`).
- **`[A2_LTX]` Precision Blocking / Start-End Keyframe Lock (`FLF2V` LTX-2.3)**
  - *Stack:* `FLUX.1-dev` + `Kontext` -> `LTX-2.3 22B` (`25` steps, `CFG=3.0`) + dual `LTXVAddGuide` (`frame_idx=0` @ `1.0` & `frame_idx=-1` @ `0.80`) + `LTXVCropGuides` + optional `ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors`.
- **`[A2_WAN]` Precision Blocking / Dual Keyframe & DWPose (`Wan 2.2 MoE`)**
  - *Stack:* `FLUX.1-dev` + `Kontext` -> `Wan 2.2 14B MoE` (`24` steps, `CFG=3.5`, `<Name>_wan22_low_noise.safetensors` bound strictly to Pass 2 `steps 12->24`).
- **`[A3]` Fast Animatic / Camera Blocking**
  - *Stack:* `FLUX.1-dev` (`<Name>_flux.safetensors`) -> `LTX-2.3 22B` (`use_fast_distill_lora=True`, `8`-step Distilled `1.1`, `CFG=1.0`).
- **`[A4]` Zero-LoRA Secondary Cast / Turnaround Board**
  - *Stack:* `FLUX.1-dev` (`master_portrait.png`) + `FLUX.1-Kontext` (`ReferenceLatent`) or `ltx23_character_board_pipeline` (`Best_FaceID_CharacterSheet_v1.0_LoRA.safetensors` solo, `25` steps, `CFG=3.0`).
- **`[A5]` Pause-and-Pivot Repair / Lip-Sync / Final Post-Export**
  - *Stack:* `Florence-2` + `SAM 2.1` + `FLUX Kontext` (`0.85`) / `FLUX Fill` (`<= 0.45` cap) + `LatentSync 1.6` + `RIFE 4.26` (`48 fps`) + `MMAudio Large 44.1kHz v2`.

**If Training (`[B]`):**
- **`[B1]` Stage 1: Spatial Identity LoRA** (`FLUX.1-dev`, `ai-toolkit`, Rank `16`, resolution `[512, 1024]`, `layer_offloading: true`).
- **`[B2]` Stage 3: Joint Audio-Video LoRA** (`LTX-2.3 22B`, `ai-toolkit`, `do_audio: true`, crop `[768, 1024]`, `layer_offloading: true`).
- **`[B3]` Stage 2: Temporal Detail LoRA** (`Wan 2.2 14B I2V Low-Noise Expert Only`, `ai-toolkit`, Rank `32`, `expert_target: "low_noise_only"`, `layer_offloading: true`).

#### Step 4: Pre-Populated Optimal Parameters (Confirm or Override Globals)

> **Prompt:** *"Review pre-populated studio guardrails for `[Selected Objective]`. Press `Enter` to accept or specify overrides:"*

```yaml
# === AUTO-POPULATED SESSION CONFIG (NAIROBIWOOD DEFAULTS) ===
session:
  topology: "mixed_hybrid"          # mixed_hybrid | pure_cloud | offline_prep
  min_vram_gb: 48                   # Target: NVIDIA L40S / RTX 6000 Ada
  auto_free_vram_between_stages: true
  idle_shutdown_minutes: 30

project_globals:
  project_name: "<prompt_user>"     # e.g., "pilot"
  character_id: "<prompt_user>"     # Triggers lora_compat.py check
  trigger_word: "<auto_from_manifest>"
  aspect_ratio: "16:9"
  resolution: "1280x720"            # Spatial multiple of 32/16 enforced
  fps: 24                           # Post-export upscales to 48 fps via RIFE 4.26

stage1_flux_keyframes:
  flux_lora_strength: 0.85          # Optimal skin pore & bone structure lock
  kontext_repair_strength: 0.85     # Face / gaze / posture fixes
  fill_repair_lora_cap: 0.45        # HARD CAP: prevents hand/prop anatomy distortion

stage2_video_engine:
  engine: "ltx23"                   # ltx23 (default) | wan22
  target_duration_sec: 5.0          # Auto-quantized to 8k+1 = 121 frames (5.04s)
  quantized_frames: 121             # Formula: 8k + 1 (LTX-2.3) or 4k + 1 (Wan 2.2)
  quality_tier: "hero_dev"          # hero_dev (25 steps, CFG 3.0) | fast_block (8 steps, CFG 1.0)
  vae_decode_dtype: "float32"       # HARD LOCK: prevents FFV1 .mkv float16 overflow
  flf2v_end_guide_strength: 0.80    # Active only when End Keyframe / LTXVAddGuide is enabled
```

#### Sample Chat Initiation UX (What the User & Low-Cost Agent See)

> **Nairobiwood Studio Boot**
> 1. **Topology:** `[1] Mixed Hybrid (Mac Vault + 48GB L40S)` | `[2] Pure Cloud` | `[3] Offline Prep`
> 2. **Mode:** `[A] Inference` | `[B] Train LoRA` | `[C] Train + Test`
> 3. **Objective:** `[A1] LTX-2.3 Hero Dialogue (25-step Dev)` | `[A2_LTX] LTX-2.3 Start+End Frame Lock` | `[A2_WAN] Wan 2.2 Start+End Frame Lock` | `[A3] LTX-2.3 Fast Blocking (8-step)` | `[A4] Zero-LoRA Cast` | `[A5] Repair / Post-Export`
> 4. **Globals:** Project = `___` | Character = `___` | Duration = `5s (121f)` | Defaults = `Locked (FLUX 0.85, Fill <=0.45, VAE float32)`
>
> *Reply in shorthand (e.g., `"1, A, A1, project=pilot, char=D_Leston, 5s"`) to launch immediately.*

---

## 3. Automated Pre-Flight Validation Hooks (Before GPU Billing Starts)

Once Step 4 is confirmed, `studio_init.py` executes four silent validation checks **before** calling `factory_up`:

1. **Architecture <-> LoRA Cross-Check (`lora_compat.py`):**
   - Calls `inspect_lora_architecture()` and `validate_engine_lora_compatibility()` on every `.safetensors` file under `~/ComfyFactory/loras/<character_id>/` against `objective.required_lora_stages` (`flux`, `ltx23`, `wan22_low_noise`).
   - Blocks accidental cross-wiring (e.g., passing a Wan 2.2 or FLUX LoRA to `ltx23`, or loading `Best_FaceID_CharacterSheet` alongside a trained character LoRA) before pod allocation.
   - *Implementation note:* When resolving `objective.pipeline` (such as `A4`'s `"ltx23_character_board_pipeline"`), strip any trailing `_pipeline` suffix so `ComfyUIClient.load_workflow_and_map()` resolves `workflows/<stem>_pipeline.json` cleanly.
2. **Dataset & Disentangled Caption Schema Gate (Modes `[B]` & `[C]`):**
   - Verifies `~/ComfyFactory/datasets/<character_id>/` contains `15–30` clean image crops (`768×768` to `1024×1024`) and/or valid `8n + 1` prepared video clips in `clips/`.
   - Validates `dataset_manifest.json` (if present) or `.txt` captions: requires non-empty `compiled_caption` / caption text containing `<trigger_word>`, flags unfilled template slots, and warns on forbidden permanent facial descriptors (eye color, nose shape, beard, jawline, sunglasses).
3. **Temporal & Spatial Quantization Snap:**
   - Converts `target_duration_sec` into exact `8k + 1` (`LTX-2.3`) or `4k + 1` (`Wan 2.2`) frame counts (`valid_frames = 8 * max(1, round((raw_frames - 1) / 8)) + 1`; e.g., `5.0s @ 24 fps -> 121` frames = `5.04s`).
   - Verifies Stage-1 and output spatial dimensions are divisible by `32` (or `16` at minimum; standard HD uses `640×352` Stage 1 -> `1280×704` latent -> `1280×720` Lanczos output).
4. **Idle Billing Safeguard (`idle_shutdown_minutes: 30`):**
   - Persists `last_activity_at` and `idle_shutdown_minutes` in `.active_session.json` and monitors inactivity so forgotten GPU sessions trigger `factory_down()` automatically instead of incurring runaway cloud charges.

---

## 4. Core Architectural Reference: Spatial-Temporal Decoupling, Pairings Matrix & Hard Guardrails

### Spatial-Temporal Decoupling Principle

Nairobiwood prevents both character drift and motion stiffness by separating **2D photographic composition** from **3D spatio-temporal video synthesis**:

- **Conditioning (Boundary Anchoring):** `FLUX.1-dev` and `FLUX.1-Kontext-dev` establish photorealistic start and end keyframes, lighting, wardrobe, and scene geometry.
- **Video Character LoRA (Temporal Identity Persistence):** A video-native LoRA (`LTX-2.3` or `Wan 2.2 Low-Noise`) adapts the video backbone so cross-frame attention preserves facial bone structure and vocal identity across every intermediate frame.

### Optimal LoRA-Model Pairings Matrix

| Rank | Architecture Pair | Models & LoRAs | Best Use Case | Key Settings & Trade-offs | Time / 5s Clip (121f @ 24fps) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **#1 (Default Hero)** | `FLUX + LTX-2.3 Joint AV` (Full Dev) | **Stage 1:** `FLUX.1-dev` + `Kontext` + `<Name>_flux.safetensors` (`0.85`)<br>**Stage 2:** `LTX-2.3 22B` + `<Name>_ltx23_*.safetensors` | Hero close-ups, dialogue scenes, single-pass audio-video generation. | `use_fast_distill_lora=False` (`25` steps, `CFG=3.0`). Locks face + `48 kHz` voice/room acoustics in one pass. | `~94–120s` (+ `~10–15s` keyframes) |
| **#2 (Complex Blocking)** | `FLUX + Wan 2.2 MoE` (Full 24-Step) | **Stage 1:** `FLUX.1-dev` + `Kontext` + `<Name>_flux.safetensors` (`0.85`)<br>**Stage 2:** `Wan 2.2 14B` + `<Name>_wan22_low_noise.safetensors` | Strict Start+End interpolation, `DWPose` control, and mid-shot `Carry`/`Pivot` branches. | Attach LoRA **only** to Low-Noise Expert (`steps 12->24`, `CFG=3.5`). Silent output; requires `MMAudio`/`LatentSync`. | `~180–240s` video (`~392s` w/ audio/sync) |
| **#3 (Rapid Blocking)** | `FLUX + LTX-2.3 Fast Distill` | **Stage 1:** `FLUX.1-dev` + `<Name>_flux.safetensors`<br>**Stage 2:** `LTX-2.3 22B` (`Distilled 1.1` @ `0.6`) | Animatics, pacing checks, camera blocking, and wide/medium shots. | `use_fast_distill_lora=True` (`8` steps, `CFG=1.0`). Ultra-fast iteration, lower fine pore/vocal likeness. | `~45–65s` |
| **#4 (Zero-LoRA Cast)** | `FLUX Master Portrait + Kontext Reference` | **Stage 1:** `FLUX.1-dev` (`master_portrait.png`) -> `FLUX.1-Kontext` (`ReferenceLatent`)<br>**Stage 2:** `LTX-2.3` or `Wan 2.2` | Secondary cast, extras, and newly invented characters without training data. | Zero dataset prep; maintains single-scene continuity but has higher drift across extreme head turns. | `~45–120s` |

### Critical Failure Modes & Prevention Guardrails

- **A. Motion Freezing in Wan 2.2 ("Statue Effect"):**
  - *Cause:* Wan 2.2 splits denoising into a High-Noise Expert (`steps 0->12`, global motion/camera trajectory) and a Low-Noise Expert (`steps 12->24`, skin/facial detail). Applying a portrait-trained LoRA to the High-Noise pass overrides natural movement priors.
  - *Fix:* Strictly isolate `<Name>_wan22_low_noise.safetensors` to Node `10` (MoE Pass 2, `steps 12->24`).
- **B. Anatomy Distortion in Frame Repair (`FLUX Fill`):**
  - *Cause:* Character `FLUX` LoRAs are trained on head-and-shoulders portraits; high weights bleed facial priors into masked hand/prop regions.
  - *Fix:* Cap Character `FLUX` LoRA strength at **`<= 0.45`** on `FLUX Fill` (Node `13`), reserving `FLUX Kontext` (`0.85`) strictly for face, eyes, and posture. Scale denoise between `0.55–0.65` (subtle tweaks) and `0.75–0.85` (full hand rebuild).
- **C. Duration Quantization (`8k + 1`), Spatial Divisibility & `float32` VAE Decode:**
  - *Temporal Quantization:* LTX-2.3's 3D causal VAE requires strictly `8k + 1` frames (`25, 49, 73, 97, 121` for `5s @ 24 fps`). Enforce programmatically via `valid_frames = 8 * max(1, round((raw_frames - 1) / 8)) + 1`.
  - *Spatial Divisibility:* Keep custom latent resolutions divisible by `32` (e.g., `640×352` -> `1280×704` -> `1280×720` output).
  - *VAE Precision:* Lock `LTXVTiledVAEDecode` (`2×2` tiling, Node `35`) to `working_dtype="float32"` to prevent `float16` numerical overflow on lossless `FFV1 .mkv` masters.
- **D. Hardware & VRAM Floor (`LTX-2.3` Default):**
  - *Studio Standard:* `48 GB` VRAM (`NVIDIA L40S` or `RTX 6000 Ada`) for full `25`-step dev inference, `float32` VAE decode, `FLUX` keyframe switching (via `/free` VRAM purges), and `ai-toolkit` LoRA training (`layer_offloading: true`).
  - *Local Inference Floors:* `32 GB` VRAM (`RTX 5090`) for solo inference; `24 GB` VRAM (`RTX 4090`) minimum using FP8 weights + CPU offloading (inference only).

---

## 5. Dataset Preparation (`prepare_training_videos`) & Selectable Disentangled Caption JSON Template

### Part A: Native-FPS `8n + 1` Video Slicing MCP Tool (`video_prep.py`)

To prepare raw `.mp4` (and optional `.mov`) footage for LTX-2.3 character LoRA training in `ai-toolkit` without downsampling native frame rates or breaking `8n + 1` boundaries, `comfy-factory-mcp` provides a dedicated `prepare_training_videos` tool reusing `FFMPEG_BIN` and `FFPROBE_BIN` from [`qa_metrics.py`](file:///Users/leston/code/Nairobiwood/mcp-server/src/comfy_factory_mcp/qa_metrics.py):

1. **Safe Local Input & Destination Routing:**
   - Accepts any user-owned video directory inside `$HOME` (e.g., `~/Downloads/raw_clips`, `~/Movies/actor_takes`) while blocking traversal (`..`), system paths, and sensitive dotfiles (`~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.runpod`).
   - Saves output clips into `<source_dir>/clips` by default, or `~/ComfyFactory/datasets/<character_name>/clips` when `character_name` (or explicit `output_dir`) is specified.
2. **Native FPS Probing & VFR / HDR Normalization:**
   - Probes `avg_frame_rate` first (falling back to `r_frame_rate`) so VFR iPhone/camera containers reporting `600/1` timebases do not miscalculate segment durations.
   - Locks Constant Frame Rate (`-fps_mode cfr`) at the video's native FPS, normalizes 10-bit HDR to `-pix_fmt yuv420p`, encodes with `-c:v libx264 -crf 17 -preset fast` (configurable `crf`), and preserves audio (`-c:a aac -b:a 192k -ar 48000` when an audio stream exists).
3. **Adaptive `8n + 1` Segment Length (`3.2s–4.0s` Window):**
   - **Standard FPS (`<= 45.0 fps`, e.g., `24–30 fps`):** Cuts into exact **`97`-frame** segments (`min_usable_frames = 97`).
   - **High FPS (`> 45.0 fps`, e.g., `60 fps`):** Cuts into exact **`217`-frame** segments (`min_usable_frames = 193`, ensuring `ai-toolkit` `num_frames: 97, frame_step: 2` always spans `(97 - 1) * 2 + 1 = 193` source frames, while allowing `num_frames: 217, frame_step: 1` on high-VRAM GPUs).
   - Forces exact IDR keyframes and frame-accurate segment split points (`-x264-params keyint={target}:min-keyint={target}:scenecut=0` + `-segment_frames`) instead of floating-point `-segment_time` drift, with optional `split_on_scene_cuts: bool = False` pre-pass via FFmpeg `scdet`.
4. **Pass-2 Verification, Tail Cleanup & AI-Toolkit Sampling Metadata:**
   - Re-probes every generated clip with `ffprobe` (`nb_read_packets` / `nb_read_frames`).
   - Deletes unusable tail fragments `< min_usable_frames` (`< 97` for standard FPS, `< 193` for high FPS).
   - Trims any surviving intermediate tail (`min_usable_frames <= actual < target`) down to the nearest valid `8n + 1` frame count (`((actual - 1) // 8) * 8 + 1`) so **every** clip on disk strictly obeys `(frames - 1) % 8 == 0`.
   - Bakes exact verified counts into filenames: `{stem}_{actual_frames}f_{fps_round}fps_{idx:03d}.mp4`.
   - Optionally emits an `ai_toolkit_ltx23.yaml` template alongside `clips/` configured with `num_frames: 97, frame_step: 2` (for `>45 fps`) or `frame_step: 1`.

---

### Part B: Selectable Unfilled Disentangled Caption JSON Template

> **Design Rule:** The Disentangled Dataset Manifest JSON is **strictly a selectable, unfilled template** emitted during dataset preparation (`caption_template` parameter) so the captioning workflow has a standardized schema ready to populate—it is **never** auto-filled with guessed descriptions or permanent facial traits.

#### Training Curation & Disentangled Captioning Rules
- **Samples:** Curate `15–30` clean head-and-shoulders samples (`768×768` to `1024×1024` images or `8n + 1` video clips) with zero motion blur and **zero sunglasses** (sunglasses occlude orbital landmarks critical to LTX-2.3's `32×` spatial VAE and permanently bake into `<trigger_word>`). Add accessories on-demand via Stage 1 `FLUX` keyframe prompting or inpainting.
- **Disentangled Captioning Rule:** Captions must describe **only** transient attributes (`pose_and_gaze`, `wardrobe`, `lighting_and_env`, `vocal_and_audio_action`)—never permanent facial features—so identity binds exclusively to `<trigger_word>`.

#### Selectable Template Behavior (`caption_template`)
`prepare_training_videos` accepts `caption_template: Literal["none", "ltx23_av", "flux_dev", "wan22_low_noise"] = "none"`:
- `"none"`: Splits clips only; writes no caption template file.
- `"ltx23_av"` | `"flux_dev"` | `"wan22_low_noise"`: Writes `dataset_manifest.template.json` in the dataset root with:
  - `character_id`, `trigger_word` (empty `""` if omitted), `target_architecture` set to the selected template, and a `samples` array pre-populated with each prepared clip's `file` and `resolution`.
  - Every caption field (`framing`, `disentangled_tags.pose_and_gaze`, `wardrobe`, `lighting_and_env`, `vocal_and_audio_action` for `ltx23_av`, and `compiled_caption`) intentionally left as empty strings `""` for the user/captioning step to complete.

#### Nairobiwood Disentangled Dataset Manifest JSON Schema

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Nairobiwood Disentangled Dataset Manifest",
  "type": "object",
  "required": ["character_id", "trigger_word", "target_architecture", "samples"],
  "properties": {
    "character_id": { "type": "string", "pattern": "^[a-zA-Z0-9_-]+$" },
    "trigger_word": { "type": "string" },
    "target_architecture": { "type": "string", "enum": ["ltx23_av", "flux_dev", "wan22_low_noise"] },
    "samples": {
      "type": "array",
      "minItems": 15,
      "maxItems": 30,
      "items": {
        "type": "object",
        "required": ["file", "resolution", "framing", "disentangled_tags", "compiled_caption"],
        "properties": {
          "file": { "type": "string" },
          "resolution": { "type": "string", "pattern": "^(768|1024)x(768|1024)$" },
          "framing": { "type": "string", "enum": ["tight_head_and_shoulders", "close_up", "medium_close_up"] },
          "disentangled_tags": {
            "type": "object",
            "required": ["pose_and_gaze", "wardrobe", "lighting_and_env"],
            "properties": {
              "pose_and_gaze": { "type": "string" },
              "wardrobe": { "type": "string" },
              "lighting_and_env": { "type": "string" },
              "vocal_and_audio_action": { "type": "string" }
            }
          },
          "compiled_caption": { "type": "string" }
        }
      }
    }
  }
}
```

---

## 6. LTX-2.3 Upgrade Blueprint: First-Last Frame (`FLF2V`) Guide Anchoring & `IC-LoRA`

Because Nairobiwood decouples declarative ComfyUI graphs (`workflows/*_pipeline.json`) from semantic contracts (`*_node_map.json`), we can add Wan 2.2's strict Start+End endpoint control into [`ltx23_video_from_keyframes_pipeline.json`](file:///Users/leston/code/Nairobiwood/workflows/ltx23_video_from_keyframes_pipeline.json) for Objective `A2_LTX` (`enable_flf2v_guides: true`) **without rebuilding the GPU container**.

### Node-Wiring Specification in LTX-2.3 (`A2_LTX`)

1. **Generate Matching Start & End Keyframes (`FLUX.1-dev` + `FLUX.1-Kontext-dev`):**
   - Generate the Start Frame (`FLUX.1-dev` with `<Name>_flux.safetensors` or `master_portrait.png`), then pass it via `VAEEncode` into `FLUX.1-Kontext-dev` (`ReferenceLatent`) at identical resolution (`1280×720`), prompting only the target end pose or camera arrival.
2. **Chain Dual `LTXVAddGuide` Nodes:**
   - Replace or augment single-frame `LTXVImgToVideoConditionOnly` (Nodes `17` / `26`) when `end_frame_path` / `enable_flf2v_guides` is active:
   - **Guide 1 (Start):** `frame_idx = 0`, `strength = 1.0` wired onto `EmptyLTXVLatentVideo` (`8k + 1` frames, Node `14`).
   - **Guide 2 (End):** `frame_idx = -1` (targets the final frame regardless of clip length), `strength = 0.70–0.85` (`0.80` default in [`session_defaults.json`](file:///Users/leston/code/Nairobiwood/session_defaults.json); `1.0` only for strict pixel-exact landing) using `LoadImage` for the Kontext End Frame.
   - *Clean Fallback:* When no End Keyframe is supplied (`A1` / `A3`), bypass Guide 2 and keep standard `LTXVImgToVideoConditionOnly`.
3. **Crop Appended Guide Latents (`LTXVCropGuides`):**
   - Because `LTXVAddGuide` appends guide frames onto the latent sequence, insert **`LTXVCropGuides`** after sampling (`SamplerCustomAdvanced` / `LTXVSeparateAVLatent`) and **before** `LTXVTiledVAEDecode` (Node `35`, `working_dtype="float32"`) so injected guide frames never bleed into the tail or distort clip duration.
4. **Prompt Motion & Layer Optional `IC-LoRA`:**
   - Prompt LTX-2.3 (`Node 11`) with the continuous physical transition connecting Frame `0` to Frame `-1`.
   - For large pose transitions where intermediate limbs risk morphing, layer `ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors` alongside `<Name>_ltx23_*.safetensors`.

### Comparison: Two-Stage Conditioning + Character LoRA vs. `LTXVAddGuide` (`FLF2V`) + `IC-LoRA`

| Dimension | Two-Stage Conditioning + Character LoRA (`FLUX` Keyframes + `LTX-2.3` / `Wan 2.2` LoRA) | `LTXVAddGuide` (`FLF2V` Start + End Frame) + Optional `IC-LoRA` |
| :--- | :--- | :--- |
| **Primary Problem Solved** | Prevents **temporal identity drift** across head turns, expressions, and speech by training/conditioning the video model's temporal layers on the character. | Prevents **pose/composition drift over time** by pinning both Frame `0` and Frame `-1` (and optionally depth/pose via `IC-LoRA`) across the shot. |
| **Where Identity Is Enforced** | Across **every frame** via trained `<Name>_ltx23_*.safetensors` or `<Name>_wan22_low_noise.safetensors` weights plus start-frame conditioning. | Primarily at **boundary keyframes (`0` and `-1`)** via `FLUX.1-Kontext-dev` + `LTXVAddGuide` (plus `IC-LoRA` structural guides); relies on base/character weights in between. |
| **Mid-Shot Freedom vs. Endpoint Control** | High freedom to improvise natural motion from a single start anchor (or `Carry`/`Pivot` from Frame `K`), but the ending pose is open-ended. | High **endpoint predictability**—guarantees the shot lands on a specific pose, framing, or prop state at Frame `-1`. |
| **Dataset & Training Overhead** | Requires curating `15–30` clean samples and training a dedicated LoRA per character/architecture. | **Zero character LoRA training required** for the end-frame lock itself (works with `master_portrait.png` + `FLUX.1-Kontext-dev`), though pairing with a character LoRA still yields the strongest likeness. |
| **Graph Complexity & Failure Modes** | Requires strict engine/LoRA compatibility (`lora_compat.py`), Low-Noise-only restriction on Wan 2.2, and `25`-step `dev` (`CFG=3.0`) for hero likeness. | Adds `LTXVAddGuide` + `LTXVCropGuides` wiring (must match `8k + 1` frames and crop guide latents before decode to avoid tail bleed); high end-frame strength (`1.0`) can cause mid-shot morphing if motion is complex. |

> **Complementary Architecture Takeaway:** Treat these approaches as **complementary rather than mutually exclusive**—**Character LoRA + Conditioning** is the **identity foundation** (facial geometry + voice across motion), while **`LTXVAddGuide` (`FLF2V`) + `IC-LoRA`** is the **choreography & endpoint lock** (exact start-to-end framing and pose arrival).

---

## 7. Concrete Codebase Implementation Roadmap (File-by-File Checklist)

When moving from specification to implementation, execute in this order:

1. **`mcp-server/src/comfy_factory_mcp/studio_init.py` (New Module):**
   - `SessionWizard` loading [`session_defaults.json`](file:///Users/leston/code/Nairobiwood/session_defaults.json), deterministic shorthand parser (`"1, A, A1, project=..., char=..., 5s"`), 4 pre-flight validators (`lora_compat`, dataset/disentangled schema check, `8k + 1`/`4k + 1` & `32×` snap, idle watchdog config), and `~/ComfyFactory/.active_session.json` (`0600`) persistence.
2. **`mcp-server/src/comfy_factory_mcp/video_prep.py` (New Module):**
   - `prepare_training_videos()` using `FFMPEG_BIN` / `FFPROBE_BIN`: native-FPS CFR slicing (`97f` `<=45 fps`, `217f` `>45 fps`), Pass-2 `ffprobe` verification + `8n + 1` tail enforcement, optional `scdet` scene-cut split, optional `ai_toolkit_ltx23.yaml` output, and selectable unfilled `dataset_manifest.template.json` generator (`caption_template`).
3. **[`mcp-server/src/comfy_factory_mcp/config.py`](file:///Users/leston/code/Nairobiwood/mcp-server/src/comfy_factory_mcp/config.py):**
   - Add `session_defaults_path` helper and `resolve_safe_user_media_dir()` allowing local `$HOME` media folders as read inputs for `prepare_training_videos` while blocking traversal and sensitive dotfiles.
4. **[`mcp-server/src/comfy_factory_mcp/service.py`](file:///Users/leston/code/Nairobiwood/mcp-server/src/comfy_factory_mcp/service.py) & [`server.py`](file:///Users/leston/code/Nairobiwood/mcp-server/src/comfy_factory_mcp/server.py):**
   - Expose `@mcp.prompt("factory_init")`, `@mcp.tool("factory_init")`, and `@mcp.tool("prepare_training_videos")`.
   - Normalize `objective.pipeline` `_pipeline` suffix (`A4`), wire idle-activity timestamp tracking, align wizard default engine to `ltx23`, and extend `list_local_assets()` to report `clip_count` when `datasets/<name>/clips/*.mp4` exists.
5. **[`workflows/ltx23_video_from_keyframes_pipeline.json`](file:///Users/leston/code/Nairobiwood/workflows/ltx23_video_from_keyframes_pipeline.json), [`ltx23_video_from_keyframes_node_map.json`](file:///Users/leston/code/Nairobiwood/workflows/ltx23_video_from_keyframes_node_map.json) & [`shot_director.py`](file:///Users/leston/code/Nairobiwood/mcp-server/src/comfy_factory_mcp/shot_director.py):**
   - Add dual `LTXVAddGuide` (`frame_idx=0` & `frame_idx=-1`) + `LTXVCropGuides` support for `A2_LTX` (`enable_flf2v_guides=True` / `has_end_frame`), clean bypass when no End Frame exists, and enforce `validate_engine_lora_compatibility()` inside `_upload_character_lora()`.
6. **[`mcp-server/src/comfy_factory_mcp/web_studio.py`](file:///Users/leston/code/Nairobiwood/mcp-server/src/comfy_factory_mcp/web_studio.py), [`cli.py`](file:///Users/leston/code/Nairobiwood/mcp-server/src/comfy_factory_mcp/cli.py) & `mcp-app/`:**
   - Wire `/api/tool/factory_init` and `/api/tool/prepare_training_videos`, CLI `init` / `prep-videos` subcommands, and the Director Studio Boot Wizard modal (`director.html` + `main.ts`).
7. **`mcp-server/tests/`:**
   - Add `test_studio_init.py` (shorthand parsing, `lora_compat` pre-flight blocking, `8k + 1` snap, offline \$0/hr branch), `test_video_prep.py` (real `FFMPEG_BIN` synthetic `24 fps` & `60 fps` clips, `8n + 1` tail enforcement, unfilled `dataset_manifest.template.json`), and update `test_workflows.py` / `test_mcp_and_web_studio.py` for `LTXVAddGuide` + `LTXVCropGuides` + new MCP tools.

---

## 8. Daily Production Execution Checklist

1. **Pre-Production:** Curate `15–30` clean `768–1024px` crops (or run `prepare_training_videos` + select `ltx23_av` unfilled JSON template) -> fill disentangled captions -> train `FLUX` + `LTX-2.3` AV LoRAs (`[B1]` / `[B2]`).
2. **Session Init:** Run `factory_init` (e.g., `"1, A, A1, project=pilot, char=D_Leston, 5s"`) -> verify all 4 pre-flight gates pass -> provision `48 GB` GPU via `factory_up`.
3. **Keyframing:** Generate Start Frame (`FLUX.1-dev` @ `0.85`) and End Frame (`FLUX.1-Kontext-dev` `ReferenceLatent`).
4. **Blocking & Hero Pass:** Block fast in `[A3]` (`use_fast_distill_lora=True`, `8` steps, `~50s`), then switch to `[A1]` / `[A2_LTX]` (`use_fast_distill_lora=False`, `25` steps, `CFG=3.0` + `LTXVAddGuide` `FLF2V` where endpoint landing is critical).
5. **Surgical Repair & Post:** Fix mid-shot artifacts on `Frame K` (`Kontext 0.85` for face; `Fill <= 0.45` for hands), then run `wan22_post_export` (`RIFE 4.26` `24->48 fps` + `MMAudio` foley) and terminate billing with `factory_down`.
