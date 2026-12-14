# Nairobiwood LTX Exploitation & Likeness Roadmap

## 1. Introduction

Nairobiwood is a private, zero-trust, MCP-native AI film studio designed around a strict separation between creative ownership and ephemeral cloud compute. All story bibles, character datasets, trained LoRAs, ComfyUI node blueprints, and lossless video masters remain permanently on local macOS storage under `~/ComfyFactory/`, while heavy diffusion inference and adapter training run on encrypted, SSH-tunneled cloud GPUs on Runpod or Vast.ai with zero public web ports. For day-to-day production—from keyframe blocking and brush/SAM2 mask repair in Director Studio to dual-expert video rendering, sound design, and live ComfyUI graph editing—see the [Nairobiwood User Manual](USER_MANUAL.md).

Because Nairobiwood is operated directly through the Model Context Protocol (MCP) alongside a multimodal AI agent, its architecture deliberately follows a **Lean MCP Principle**. Earlier pipelines attempted to offload every perceptual task onto isolated GPU containers—running local Vision-Language Models such as `Qwen2.5-VL` for captioning, automated landmark detectors for cropping, and separate face-recognition models for checkpoint scoring. In an MCP-enabled studio, that extra infrastructure is unnecessary overhead. The multimodal assistant already sees reference photographs directly in chat and collaborates with the director to curate clean 25–30 image sets, frame tight `1024×1024` portraits, write disentangled pose-and-lighting captions, and visually inspect saved checkpoints alongside rendered shots.

This roadmap captures two tightly linked tracks: (1) locking **LTX-2.3** (and later **LTX-2.5**) as Nairobiwood's unified, fast audio-video generation, IC-LoRA direction, and post-production backbone inside the Director Board workflow and MCP toolset—cutting per-shot render latency roughly fourfold while unifying video, speech, and foley; and (2) standardizing a lean, high-likeness character training protocol that fixes `32×` VAE token starvation, trigger-word drops, and multi-LoRA dilution so synthetic actors hold rock-solid static-photo likeness in motion without brittle pipeline bloat or wasted GPU hours.

---

## 2. Current Development Point (Locked Baseline)

- **Production Core (`wan22_*`):** `StudioMode` Continuity Bible (`project.json`), Director Studio (`http://127.0.0.1:8190`), and the 5 annotated ComfyUI workflows (`flux_keyframes`, `wan22_video_from_keyframes`, `flux_frame_repair`, `wan22_frame_continue`, `post_export`) deliver proven character continuity via `FLUX.1-dev` + `Wan 2.2 14B` MoE + `LatentSync` + `RIFE` + `MMAudio` (`~392s` GPU per 5s voiced shot).
- **Validated LTX-2.3 Container & Runtime (`ghcr.io/dfleston/nairobiwood-ltx23:latest`):** Renders `1280×720` `24 fps` video with synchronized `48 kHz` stereo audio (including multilingual dialogue and foley) in **`~95–122s`** (`~$0.035`) per 5s clip on a single `48 GB L40S` using a double VRAM flush between `FLUX.1-Kontext-dev` and `LTX-2.3 22B`.
- **Standardized Character Board Workflow:** Generates `1536×1024` 4-panel turnarounds (`Face close-up | Front | Side | Back`) with `FLUX.1-Kontext-dev` and routes zero-shot characters through `Best_FaceID_CharacterSheet_v1.0_LoRA.safetensors` solo (validated across all 8 *Midnight Signal* scenes).
- **LTX-2.3 LoRA Diagnostic Lessons (`task-5664` & `task-5760`/`5765`):** Our first `ltx-trainer` run (`1,500` steps in `22.3 min`, `43.29 GB` peak VRAM on `A100 80GB`) exposed five concrete causes of low static-photo likeness:
  1. LTX's `32×` spatial VAE compresses uncropped medium shots so a face occupies only `~25` latent tokens (vs `4,096` tokens in FLUX's `8×` VAE).
  2. Omitting the trained trigger token at inference leaves cross-attention (`attn2`) un-triggered.
  3. Identical boilerplate captions with permanent facial descriptors entangle identity into generic words instead of the trigger token, while sunglasses/blurry grabs dilute geometry.
  4. Stacking three LoRAs (`distilled` + `CharacterSheet` + character LoRA) at 8 steps (`CFG=1.0`) dilutes likeness.
  5. `VAEDecodeTiled` (`temporal_size=4096`) can OOM on `48 GB L40S` unless replaced with `LTXVTiledVAEDecode` (`2×2` tiles, `working_dtype="float32"`). Note: `working_dtype="float16"` must **not** be paired with 16-bit FFV1 (`rgba64le`) export in `VHS_VideoCombine` because multiplying `float16` pixels by `65535` overflows max `float16` (`65504`) into `NaN`/pure-black `.mkv` masters — `"float32"` prevents both 48 GB VRAM OOM and 16-bit cast overflow.

---

## 3. How We Are Evolving the System (Phased Roadmap)

### Phase 1 — Lock Lean LTX-2.3 Studio Engine & 4-Step LoRA Standard *(Completed & Verified E2E — `leinad_vortices_e2e`)*
- **Workflow & MCP Integration:** Promoted `ltx23_video_from_keyframes` and `ltx23_character_board` into annotated `workflows/` pairs (`MarkdownNote` + `_meta`), added `.safetensors` header Engine ↔ LoRA compatibility validation (`lora_compat.py` across UI casting, `/api/cast_config`, and `ShotDirector`), persisted per-character `video_engine` / `ltx_lora` / `outputs/<project>/characters/<char_id>/master_portrait.png` links in `project.json`, synced separate `spoken_text` + `audio_cue` + dynamic `Fast Distill` Section 4 controls from `project.json`, set `LTXVTiledVAEDecode` `working_dtype="float32"`, and shipped offline media/LoRA pickers (`/api/upload_media`, `/api/cast_config`) in Director Studio (`:8190`).
- **Audio-Video Character LoRA Training on 48 GB `L40S` (`ostris/ai-toolkit`):** Verified joint video + `48 kHz` audio LoRA training (`do_audio: true`, `num_frames: 41`, `768px`, `layer_offloading: true`, `low_vram: true`, `qtype: float8`) with `14` curated acoustic clips (`leinad_with_sound_ltx23_1000_offload.safetensors`).
- **Hybrid Casting + Dual CPU/GPU Architecture:** Verified `leinad_vortices_e2e` combining a trained LTX-2.3 voice+identity LoRA (`Leinad`) alongside a brand-new secondary character (`Elena Vance`) built from scratch via `FLUX.1-dev` Master Portrait -> `FLUX.1-Kontext` `ReferenceLatent` -> `LTX-2.3` Joint AV (`1280×720`, `24 fps`, `48 kHz` stereo audio) over an SSH-tunneled 14-model (`9 LTX-2.3 + 5 FLUX`) `L40S` pod paired with the lightweight CPU-only `Dockerfile.ux-local` UX container (`:8676`).
- **LTX-2.3 Pause-and-Pivot (`Direct Step 2` Verified):** Verified Frame-26 creative `pivot` branching (`branch_pivot_91d780` in `94.47s` via `create_raw_frame_checkpoint` + `continue_from_repaired_frame` with `LTXVImgToVideoConditionOnly` at `0.95`/`0.85` strength), splicing `Frames 0..25` + `48 kHz` stereo audio losslessly with `Frames 26..122` where a butterfly flies into the scene and Leinad tracks it.
- **Lean 4-Step High-Likeness Standard (Zero Qwen/ArcFace Bloat):**
  1. **Curate 15–30 clean clips/photos** (removing sunglasses and blurry frames, tight `768–1024px` framing for LTX's `32×` VAE).
  2. **Simple disentangled `.txt` captions** (`<trigger>, looking left, blue shirt, warm studio light` — zero permanent facial traits).
  3. **Audio-video or I2V `ai-toolkit` / `ltx-trainer` LoRA** (`layer_offloading: true` on `48 GB L40S`, portable caption manifests).
  4. **Clean inference routing:** Anchor Frame 0 via `FLUX.1-dev / FLUX.1-Kontext -> Start Frame -> LTXVImgToVideoConditionOnly`, omit `Best_FaceID_CharacterSheet` whenever a Character LoRA is active, and offer `25-step full dev` (`use_fast_distill_lora=False`, `CFG=3.0`) for hero close-ups alongside `8-step` fast blocking.

### Phase 2 — LTX-2.3 IC-LoRA Direction & Timeline Suite *(Next Active Focus)*
- **Multilingual ADR (`Dub-It` IC-LoRA):** `LTX-2.3-22b-IC-LoRA-DubIt` + `LTXVSetAudioRefTokens` to replace dialogue while preserving vocal timbre and native lip-sync across scenes.
- **Mask-Aware Video Repair & Reframe (`In-Outpainting` IC-LoRA):** `LTXAddVideoICLoRAGuideAdvanced` + `LTXVLaplacianPyramidBlend` wired into Director Studio brush/SAM2 masks for temporal inpainting and `16:9 ↔ 9:16` outpainting.
- **Structural & Motion Control:** `Union-Control` (depth/canny/pose with spatial `attention_mask`), `Motion-Track-Control` (`LTX Draw Tracks` / `LTX Sparse Track Editor`), `LTX-2.3-22b-LoRA-Foley-V2A` (`MultimodalGuider` SFX synthesis), `Relight` (`SphereLightNode`), and official `Ingredients` reference sheets.

### Phase 3 — LTX-2.5 Cinema, Multishot & EXR/HDR Mastering
- Maintain a **strictly version-isolated LTX-2.5 manifest** (`Gemma 4 12B`, `INT8 ConvRot` low-VRAM stack, new Diffusion Video Decoder) per LTX compatibility rules.
- Unlock **Native Multishot** multi-cut scene synthesis from `StudioMode` scene scripts, **4K `LTXVTiledFusionSampler`** + `Refine-Details` enhancement, **Layout-to-Render** playblast finishing, **Alpha Gen** mattes, and **ACEScct EXR / BT.2020 HLG** grading exports (`LTXVLoadEXRSequence`, `LTXVHDRDecodePostprocess`, `LTXVSaveHLG`).

### Phase 4 — Multi-Pod Fleet, FLUX.3 Image Klein & Prompt Enhancement *(fleet landed; FLUX.3 next)*
- **Prompt enhancement (built, OFF by default):** `prompt_expander.py` + `prompt_templates.json` (FLUX.3 Klein `t2i`/`t2i_bbox`/`i2i`/`i2i_bbox`; LTX-2.5 `t2v`/`i2v`), wired into **both** stages (keyframes + video). Backends: `openrouter` (control plane; multimodal for the image-aware modes) or `pod` (the role's own upsampler workflow). Enabled per `factory_up(prompt_enhance=True, prompt_enhance_backend=...)`; every failure degrades to the bible prompt with the reason recorded in `prompt_expansion`. A comparative run (off vs on, same seed) is the next validation.
- **Multi-pod fleet — DONE.** One role per model family, and the stage registry is the routing table:

  | Role | Family | Stages | Engines | Image env |
  |---|---|---|---|---|
  | `keyframes` | flux / flux3 | keyframes, repair | — | `KEYFRAMES_CONTAINER_IMAGE` |
  | `video-ltx25` | ltx25 | video | ltx25 | `LTX25_CONTAINER_IMAGE` |
  | `video-ltx23` | ltx23 | video | ltx23 | `LTX23_CONTAINER_IMAGE` |
  | `video-wan22` | wan22 | video, continue | wan22 | `CONTAINER_IMAGE` |
  | `post` | aux | post | — | `POST_CONTAINER_IMAGE` |

  - `workflows/_stages.json` joins each pipeline to its owning role; `resolve_stage(stage, engine)` resolves it and `ShotDirector` routes each stage's pod-bound calls to that role's pod (`comfy_for`/`tunnel_for`), including uploading a character LoRA to the pod that *consumes* it.
  - `ActiveFleet` state (`.active_fleet.json`, 0600) with legacy single-pod migration, per-role tunnels/clients and port allocation; `factory_up`/`down`/`pause`/`resume`/`attach` are role-aware.
  - `fleet_status` + the Director Studio **Fleet & Stage Routing** strip show what renders where and which role still needs a `factory_up`.
  - Verified by `test_workflow_dependencies.py` (per stage), `test_capability_matrix.py` (per architecture chain) and the opt-in `test_live_e2e.py` (one live render per architecture).
  - **Artifacts stay control-plane-mediated** (rule #3): the shared volume holds *models only*; a shared artifact volume is explicitly not used.
- **FLUX.3 Image Klein — landed as a non-default alternate.** Weights confirmed against the real release (`black-forest-labs/flux-3-image-klein-comfy`): `flux3-image-klein-int8-convrot` + `qwen3vl_4b_int8_convrot` + `flux2-vae`; both local prompt upsamplers omitted (~28 GB saved). FLUX.3 replaces FLUX.1's dual CLIP-L + T5-XXL with **one Qwen3-VL-4B encoder** (a single `CLIPLoader` of type `flux3`) and uses the Flux.2 VAE. The `flux3` role, `flux3_keyframes` / `flux3_frame_repair` graphs, `FLUX3_CONTAINER_IMAGE` and the CI workflow are in; `ShotDirector.generate_shot_keyframes(keyframe_impl="flux3")` drives the graph. The registry entries stay `default: false` until the live test validates them, then flip `default` onto them and off the FLUX.1 pair.
- **IC-LoRA union control — complete.** The contract is confirmed against the real pack: the node is **`LTXAddVideoICLoRAGuide`** (there is no `Advanced` variant), it takes a 5D video latent plus a control **IMAGE**, and the control signal is a depth/canny/pose annotation from a separate preprocessor. `ShotDirector._apply_ltx_ic_lora_guide()` injects the branch between the last keyframe guide and its consumers and rewires them, but **only when control is requested** — pre-wiring it would put the preprocessor class in every `/prompt`, which is exactly the failure the removed LatentSync subgraph caused.
- **Tiered model cache (2e) — done.** Shared read-only `/workspace/models` plus per-role local NVMe staging (`model_staging` / `staging_mode`), promoted on boot and wired through `extra_model_paths.yaml` with the shared tier as fallback, no symlinks. It degrades to the shared tier alone when there is no local NVMe.
- **Node-class contract — done.** `node_contract_status` diffs every registry workflow's `class_type`s against the owning pod's `/object_info`, because BFL and Lightricks rename these wrappers between releases and a wrong name fails the whole `/prompt`. This is the pre-flight the architecture brief asked for, and it guards both branches above.
- **Character-consistency note:** the LTX-2.5 caption discipline (fixed character anchor block + motion-only clauses, never contradict frame 0) is enforced by the enhancer templates — the same conclusion an independent architecture review reached.

### Phase 5 — Deferred / A-B candidates *(from the character-consistency review)*
- **C1 — Scene-continuity chaining:** the `continuity_mode` flag exists on `ShotManifest` (`independent` | `chain_from_previous_last_frame`), decided at **bible level during story production**. Consumption uses the existing `generate_shot_keyframes(last_frame_handoff_shot_id=...)` handoff.
- **C2 — Automated VLM QC gate** between the keyframe and video stages (validate `start_frame.png` against the character sheet + beat before spending video GPU time). Human inspection stays the gate for now; the multimodal OpenRouter client is the intended mechanism.
- **C3 — Dedicated identity conditioning** (LTX-2.5 Reference Conditioning / MSR LoRA) for occlusion and extreme head-turn shots: roadmap item + A/B on quality / time / cost.
- **B4 — Stage-2 `dev_refine` branch** (longer refine from 0.85, no distilled LoRA) retained as a future A/B arm alongside the shipped 3-step distilled schedule.
- **B2 — Stage-1/target alignment test:** Stage 1 is 640×352 (divisible by 32), so a 2× upscale yields 1280×**704**, yet the pipeline declares a 1280×**720** output — a 16-row reconciliation whose nature (pad / crop / stretch) is unverified. **Run this test at the next `factory_up`.**
- **D — Shot-length buffer vs clip length:** the +2 s buffer can push a 5 s shot to 7 s (169 frames), against the "keep clips 4–5 s; drift compounds" guidance. Capping the *rendered* length is undecided.
