# Nairobiwood Workflow Complexity & Friction Audit

### [2026-12-13] - LTX Two-Stage: Stage-2 Under-Convergence + Stage-2 Distributed Refine *(Resolved)*
- **Context:** The `metro-encounter_LTX25` `s01_sh02` hero render (25-step dev, no character LoRA) came
  out with "bits trying to land" texture and time-growing mush. The executed graph
  (`shots/s01_sh02/workflow_executed.json`) showed both guiders on the raw dev UNET
  (`21.model=[1,0]`, `31.model=[1,0]`) with Stage 2 running a **3-step** `ManualSigmas`
  (`0.85, 0.7250, 0.4219, 0.0`) at CFG 1.0.
- **Root cause:** Hero mode bypasses node `2` (the distilled LoRA) so Stage 1 can be a true 25-step dev
  pass — but node `2` was the *only* distilled source, and it fed a shared chain consumed by **both**
  guiders. Bypassing it therefore stripped the distilled LoRA from Stage 2 too, leaving a 3-step
  schedule that only exists to be valid *with* distilled. The full dev model cannot resolve a latent
  re-noised to 0.85 in 3 unguided Euler steps. **Identical bug in the LTX-2.3 pipeline.**
- **Resolved (workflow-level, both engines):** Added node `42` (`LoraLoaderModelOnly`, distilled LoRA
  0.6) on top of the character/IC chain, wired **only** into the Stage-2 guider (`31.model -> ["42",0]`).
  New `ShotDirector._apply_ltx_lora_routing` is the single source of truth for the LoRA bypasses and
  avoids double-applying distilled in fast mode. Stage 2 is now selectable at runtime via
  `stage2_mode`: `distilled` (3-step + node 42), `dev_refine` (node 42 bypassed; ~10 steps from 0.85 at
  CFG 2 via `compute_stage2_sigmas`), or `baseline` (pre-fix, for A/B). Nodes `30`/`31` are now
  parameterised (`sigmas_stage2`, `cfg_stage2`), and `distilled_stage2_strength` (node 42) is a knob.
- **Diagnostic:** Added a default-off Stage-1 decode branch (`50/51/52`, list `[24,2]` + `[23,1]`) behind
  `diagnostic_stage1_decode`; when off, node `52` (an *output* node) is removed along with 50/51 so the
  branch never executes. When on, it downloads `<shot>_stage1_preview.mp4` beside the final.
- **Prompt/negative (data):** `s01_sh02`'s prompt told the model the man "rides the same car" against a
  start frame that already seats him in a sedan; rewritten to describe only what frame 0 shows, with a
  car-correct audio cue. The negative dropped `static` and gained `motion blur, smeared, ghosting,
  warped`; `ShotManifest.negative_prompt`'s code default was updated to match (it seeded every shot).
- **Tests:** `tests/test_ltx25_workflow.py` (loaders, VRAM unload/ordering, float32 tiled decode by node
  id, Stage-2 distilled wiring, hero/fast/dev-refine routing traces via the real helpers, diagnostic
  toggle, schedule modes). Full suite 88 passed. Offline traces: Hero S1 `301->3->1`, S2 `42->301->3->1`;
  Fast both `2->1`.
- **Suggested Simplification:** Keep the two-stage LoRA routing in `_apply_ltx_lora_routing` (never
  inline bypass chains again); keep a Stage-1 diagnostic render available so a Stage-2 A/B is never run
  against an already-incoherent base. If Stage 1 is incoherent, raise Stage-1 to 768x448 and calm the
  camera motion before touching Stage 2.

### [2026-12-13] - LTX-2.3 45 GiB L40S OOM: Workflow-Level Gemma-3 Unload (Lever 1b) *(Resolved)*
- **Context:** Re-running the metro-encounter `s01_sh01` LTX-2.3 joint-AV render on a RunPod `L40S`
  (`46068 MiB` = 45.0 GiB ECC) OOM'd inside `SamplerCustomAdvanced`:
  `ERROR lora diffusion_model.transformer_blocks.N.audio_attn1.to_q.weight Allocation on device`.
- **Root cause:** The 2026-11-28 fix (`--reserve-vram 14` baked into the image) was **lost when
  `ghcr.io/dfleston/nairobiwood-ltx23` was rebuilt on 2026-11-29 to add FLUX weights**. Verified live:
  the container now launches `main.py --listen 127.0.0.1 --port 8188 --disable-metadata` with **no
  VRAM reservation**, so the ~14.8 GB Gemma-3 encoder stays resident while the 22B transformer
  (~23.5 GB + ~5.2 GB LoRAs) loads.
- **Resolved (durable, workflow-level):** Added node `950` (`KJNodes/VRAM_Debug`) to
  `workflows/ltx23_video_from_keyframes_pipeline.json` with `empty_cache` / `gc_collect` /
  `unload_all_models = true`, wired into the Stage-1 conditioning path
  (`LTXVAddGuide(40).positive -> 950.any_input -> CFGGuider(21).positive`) so ComfyUI unloads *after*
  text encoding and *before* the sampler loads the 22B. Measured on the pod: free VRAM
  `30.13 GB -> 47.09 GB` (**16.96 GB freed**); render completed with no OOM
  (`Prompt executed in 80.24 seconds`), producing a 49-frame 1280x720 FFV1 master + FLAC 48 kHz stereo.
- **Why this beats the entrypoint flag:** it travels with the workflow, so it survives container
  rebuilds, image swaps and provider changes, and needs no image rebuild.
- **Tests:** `tests/test_ltx23_oom_unload_node.py` (node presence, unload flags, trigger wiring,
  ordering, node-map entry, UI-strip survival, graph sanity).
- **Suggested Simplification:** Re-add `--reserve-vram 14` to `entrypoint.sh` in image CI as defence in
  depth, and pin entrypoint launch flags with a build-time assertion so they cannot be silently dropped.


### [2026-12-13] - Track A Hardening: Tunnel-Before-Bootstrap & `factory_attach` Recovery *(Resolved)*
- **Context:** Executing Track A recommendation 5 (harden `factory_up`) from `migration.md`.
- **Resolved:** `FactoryService.factory_up` now opens the SSH tunnel **before** the long remote model
  bootstrap and persists the `tunnel_pid` immediately, so an interrupted/timed-out MCP call leaves an
  *attachable* pod instead of an orphaned billable one with no tunnel. A new `factory_attach` MCP tool
  (and `nairobiwood-cli attach`) re-opens the tunnel if it dropped and reports ComfyUI reachability.
- **Tests:** `tests/test_factory_attach.py` (state branches) + updated tunnel-first ordering in
  `test_runpod_provider.py` / `test_vastai_provider.py`.

### [2026-11-26] - Antigravity Global Skills Path Split & Multi-Cloud Vast.ai Bootstrap
- **Context:** Installing `vast-ai/vast-cli` skills globally (`npx skills add vast-ai/vast-cli -g`) and adding Vast.ai `L40S` provisioning to Nairobiwood's `factory_up` / `factory_down` zero-trust SSH lifecycle.
- **Friction Points:**
  1. **Skill Discovery Path Split & Non-Interactive Installer Prompt:** `npx skills add -g` writes canonical skill copies to `~/.agents/skills/` (requiring explicit `-a antigravity` or symlinks into `~/.gemini/config/skills/` for Antigravity global discovery), and `curl -fsSL https://vast.ai/install.sh | bash` pauses on a hidden interactive API-key prompt unless stdin receives an explicit newline.
  2. **Vast.ai Container Entrypoint Override & ECC VRAM Reporting:** Vast.ai's `ssh_direc ssh_proxy` runtype overrides the Docker `ENTRYPOINT ["/entrypoint.sh"]`, requiring an inline `onstart` script to launch `/opt/bootstrap_wan22.sh` and bind ComfyUI to `127.0.0.1:8188` (`pgrep` must match `main.py --listen` rather than `ComfyUI/main.py` since ComfyUI starts after `cd /opt/ComfyUI`). Additionally, ECC-enabled `NVIDIA L40S` GPUs report `~46068 MiB` (`45.0 GiB`) instead of `48 GB`, causing naive `>= 48 GB` filters to skip `L40S` offers.
  3. **Container Port Exposure Metadata:** Because `infra/Dockerfile.wan22` declares `EXPOSE 22 8188`, Vast.ai still maps a public host port to `8188/tcp` even when only SSH tunneling is desired (mitigated only by binding ComfyUI strictly to `127.0.0.1`).
- **Impact:** Increases setup friction, causes false-negative GPU offer filtering on ECC-enabled `L40S` hosts, and risks accidental public exposure or silent bootstrap stalls if container `onstart` / `ENTRYPOINT` behavior is not explicitly handled.
- **Suggested Simplification:** Remove `8188` from `EXPOSE` in `infra/Dockerfile.wan22` (expose `22` only), keep `VastAIProvider`'s ECC-aware VRAM threshold (`min_vram_gb - 3.5 GiB`), and standardize `infra/bootstrap_wan22.sh` + ComfyUI startup via a single idempotent supervisor script invoked by both `/entrypoint.sh` and Vast.ai `onstart`.


### [2026-11-28] - LTX-2.3 + Best-Face-ID Multi-Cloud Container & L40S VRAM Bootstrap
- **Context:** Standing up an isolated `LTX-2.3 (22B FP8) + Gemma-3 12B + Alissonerdx/LTX-Best-Face-ID` Phase 0 validation container across GitHub Actions (GHCR), Vast.ai, and Runpod `L40S` (`48 GB`) pods.
- **Friction Points:**
  1. **Runpod `startSsh` Port-22 Collision Under `set -euo pipefail`:** On Runpod pods with `startSsh: true`, Runpod binds port `22` before or alongside container entrypoint execution; invoking bare `/usr/sbin/sshd` under `set -euo pipefail` exits `255` (`Address already in use`) and terminates PID 1 immediately unless guarded (`pgrep -x sshd || /usr/sbin/sshd || true`).
  2. **Vast.ai `/api/v0/instances/` Deprecation & GHCR Pull Latency:** Pulling the `LTX-2.3` CUDA container on Vast.ai stalled in `loading` beyond `600s` (while Runpod pulled it in ~5 min), and `/api/v0/instances/?owner=me` now returns `deprecated_endpoint` (use `/api/v1/instances/`).
  3. **PyTorch 2.6 `infer_schema` & ComfyUI `PromptServer` Initialization Changes:** ComfyUI custom ops using PEP 585/604 annotations (`list[int]`, `torch.Tensor | None`) still fail on PyTorch `2.6.0` even under Python `3.11` without patching `torch._library.infer_schema.SUPPORTED_PARAM_TYPES`, and headless node checks must now pass `default_asset_manager()` to `server.PromptServer(loop, asset_manager)`.
  4. **ComfyUI Linux `400 MB` Default `EXTRA_RESERVED_VRAM` OOM on 48 GB `L40S`:** After `CLIPTextEncode`, ComfyUI left `~15.5 GB` of `Gemma-3 12B` resident on `cuda:0`, causing `SamplerCustomAdvanced` (`23.47 GB` DiT + `5.21 GB` LoRAs) to OOM even at `256x256` (`9` frames). Raising `EXTRA_RESERVED_VRAM` to `14 * 1024^3` (`--reserve-vram 14`) forced clean eviction to CPU RAM before sampling, cutting peak VRAM to fit `48 GB L40S` smoothly.
- **Impact:** Required multiple container rebuilds and manual overrides across SSH startup, `infer_schema` patching, `PromptServer` signatures, and `14 GiB` VRAM reservation before a `48 GB` GPU could run LTX-2.3 cleanly.
- **Suggested Simplification:** Standardize all Nairobiwood `entrypoint.sh` scripts on a guarded `sshd` + non-fatal diagnostic wait loop, keep `--reserve-vram 14` (and `patch_torch_schema.py --verify-nodes`) baked into image CI builds, and migrate `VastAIProvider` instance status queries from `/api/v0/instances/` to `/api/v1/instances/`.

### [2026-11-29] - Hybrid StudioMode FLUX + LTX-2.3 Joint AV E2E Execution
- **Context:** Running a multi-character StudioMode Bible end-to-end workflow combining character creation in `FLUX.1-dev` / `FLUX.1-Kontext` with `LTX-2.3` (`leinad_with_sound` LoRA + 48 kHz joint audio) on a single 48 GB L40S pod.
- **Friction Points:**
  1. `VHS_VideoCombine` with audio writes two matching files per prefix (`*.mkv` silent and `*-audio.mkv` muxed), causing `rsync_download` wildcards (`shot_master*.mkv`) targeted at a single destination filename to fail.
  2. `ghcr.io/dfleston/nairobiwood-ltx23:latest` shipped only LTX-2.3 weights in `/opt/ltx23_models_manifest.json` without `FLUX.1-dev` / `FLUX.1-Kontext` (and required symlinking `flux1-dev-kontext_fp8_scaled.safetensors` -> `flux1-kontext-dev-fp8.safetensors`), forcing a two-stage bootstrap for hybrid FLUX+LTX-2.3 workflows.
- **Impact:** Slowed initial pod provisioning by requiring an extra 29 GB FLUX bootstrap pass and manual filename resolution for muxed audio outputs before Director Studio could handle both engines seamlessly.
- **Suggested Simplification:** Bake the `flux1-kontext-dev-fp8.safetensors` alias and an optional `--with-flux` manifest profile directly into `bootstrap_ltx23.sh`, and keep explicit `-audio` resolution in `ShotDirector` (now implemented in `shot_director.py`).

### [2026-11-30] - Vast.ai /api/v0 Deprecation Instance Leak & Default Engine Alignment
- **Context:** Provisioning a Vast.ai L40S pod for LTX-2.3 LoRA continuation while running Director Studio locally and launching a zero-GPU local `ai-toolkit` captioning UX (`nairobiwood-ux`).
- **Friction Points:**
  1. `VastAIProvider.wait_for_ssh_endpoint()` polled deprecated `GET /api/v0/instances/{id}/` (`HTTP 410`), and `/api/v1/instances/{id}/` returned `HTTP 404` while `GET /api/v1/instances/?owner=me` returned `HTTP 200` and `DELETE /api/v0/instances/{id}/` worked (`HTTP 200`, rate-limited with `HTTP 429` on bursts).
  2. `FactoryService.factory_up()` only called `terminate_pod()` for non-final candidates and never terminated on post-SSH bootstrap failures or checked existing Vast.ai instances via `list_instances()`, leaking 6 duplicate `nairobiwood-factory` pods and draining Vast.ai balance to `-\$0.23`.
  3. Unparameterized `factory_up`, `CharacterSpec`, `ShotManifest`, and UI defaults still pointed to `wan22` instead of `ltx23`.
- **Impact:** Spawned 7 stopped/created instances accruing `~$1.00/hr` in disk storage fees and forced emergency manual cleanup before continuing training.
- **Suggested Simplification:** Centralize Vast.ai instance queries on `GET /api/v1/instances/` with `429` backoff, enforce pre-provision duplicate checks + unconditional failure teardown in `FactoryService.factory_up()`, and keep `ltx23` as the single studio default.

### 2026-11-30 - Vast.ai `factory_up` Stale State & Synchronous Bootstrap Timeout
- **Context:** Provisioning a Vast.ai L40S pod (`63359599`) for the FLUX -> LTX-2.3 video workflow via `nairobiwood_comfy_factory:factory_up`.
- **Friction Points:**
  1. `factory_up` failed when `.active_factory.json` still tracked a destroyed pod (`63295982`), requiring a separate manual `factory_down` call before provisioning.
  2. `factory_up` synchronously polls remote ComfyUI for up to 30 minutes while `/opt/bootstrap_ltx23.sh` downloads ~47 GB of weights; when the MCP tool call timed out / was canceled mid-download, the pod remained running and billable without an SSH tunnel or `tunnel_pid`, requiring manual Python recovery to attach `SSHTunnelManager` and update `.active_factory.json`.
  3. `/opt/bootstrap_ltx23.sh` in `ghcr.io/dfleston/nairobiwood-ltx23:latest` only downloads LTX-2.3 weights and omits the FLUX keyframe base models (`flux1-dev-fp8`, `clip_l`, `t5xxl_fp8_e4m3fn`, `ae`, `flux1-kontext-dev-fp8`) required for the FLUX -> LTX-2.3 hybrid pipeline.
- **Impact:** Increases setup latency, risks orphaned billable GPUs on MCP tool timeouts, and requires manual tunnel attachment and an extra FLUX model download step before running FLUX -> LTX-2.3 shots.
- **Suggested Simplification:** Auto-reconcile dead/destroyed pods in `factory_up` (or add a `factory_attach` / `resume_tunnel` tool), open the SSH tunnel before waiting on weight downloads (or make bootstrap non-blocking with a status poll), and add an optional `--include-flux` flag to `/opt/bootstrap_ltx23.sh` for hybrid FLUX -> LTX-2.3 sessions.
