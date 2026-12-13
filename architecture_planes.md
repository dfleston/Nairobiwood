# Nairobiwood — Control Plane vs Execution Plane

**Status:** authoritative as of 2026-12-13 · verified live against pod `lgwwx7uwo32zjr`
**Companion docs:** `system_overview.md` (components) · `migration.md` (Track A/B/C) · `WORKFLOW_AUDIT.md` (workflow wiring)

---

## 0. TL;DR — the five rules

1. **ComfyUI runs on a GPU pod.** It is the only place models execute. Never on the laptop, never in the CPU UX container.
2. **The laptop is the control plane** — MCP server (`comfy_factory_mcp`), Director Studio, staging, HF vault, SSH tunnels.
3. **Pods never talk to each other.** The control plane mediates every artifact handoff.
4. **`nairobiwood-ux-local` is not a ComfyUI host.** It is the CPU-only dataset / captioning / ai-toolkit Training UI surface.
5. **One pod role per model family** (keyframes / video / legacy video), each with its own container image.

---

## 1. Live verification (2026-12-13)

| Check | Command | Result |
|---|---|---|
| ComfyUI host | `ps -eo args \| grep main.py` (on pod) | `/opt/venv/bin/python3 /opt/ComfyUI/main.py --listen 127.0.0.1 --port 8188 --disable-metadata` |
| Launcher | `grep -n main.py /entrypoint.sh` | line 32 — `exec … main.py --listen 127.0.0.1 --port 8188 --disable-metadata` |
| VRAM | `nvidia-smi --query-gpu=memory.total,memory.used` | `46068 MiB total, 573 MiB used` (idle) → ComfyUI gets the **full 45 GiB** |
| UX image | `docker image inspect sha256:afe137ce…` | `nairobiwood-ux-local:latest` — `python:3.11-slim` + Node 20, Cmd `npm run start -- -p 8675`, Vol `/data/comfyfactory`; **no torch, no ComfyUI, no weights** |

- `--reserve-vram 14` appears in `experiments/ltx23-phase0/README.md` but is **not** in the deployed image — treat that line as stale.
- `127.0.0.1:8188` on the laptop is the **local end of an SSH tunnel** (`ssh_tunnel.py`), not a local server.

---

## 2. The two planes

```
+- CONTROL PLANE (CPU, always-on, cheap) ----------------------------+
|  MCP server   comfy_factory_mcp        (stdio, on the laptop)      |
|  Director Studio web UI                (:8190)                     |
|  ai-toolkit Training UI                (:8676 host -> 8675 contnr) |
|  Staging root                          ~/ComfyFactory              |
|  Durable store                         HF vault (dfleston/nw-*)    |
|  Provider adapters                     RunPod / Vast.ai            |
|  SSH tunnels                           1 local port per pod        |
+-------------+------------------------------------------------------+
              |  ssh -N -L 127.0.0.1:<port>:127.0.0.1:8188
              v
+- EXECUTION PLANE (GPU pods, ephemeral, billed by the second) ------+
|  pod: keyframes    ghcr.io/dfleston/nairobiwood-<flux> : ComfyUI   |
|  pod: video        ghcr.io/dfleston/nairobiwood-ltx23  : ComfyUI   |
|  pod: video-legacy ghcr.io/dfleston/nairobiwood-wan22  : ComfyUI   |
+--------------------------------------------------------------------+
```

---

## 3. Component inventory — who runs what, where

| Component | Runs on | Speaks to | Notes |
|---|---|---|---|
| `comfy_factory_mcp` (MCP server) | **Laptop** | ComfyUI over tunnel, RunPod/Vast APIs, HF | Control only; never loads a model |
| Director Studio (`web_studio.py`) | **Laptop** (`:8190`) | MCP server | Human review surface |
| `ShotDirector` | **Laptop** | Both pods' ComfyUI | Owns the keyframe→video handoff |
| ai-toolkit Training UI | **Laptop container** (`:8676`) | Laptop filesystem | Dataset / caption / LoRA browse |
| ComfyUI | **GPU pod** (`:8188`) | Control plane only | The only model executor |
| Models (FLUX / LTX / Wan) | **GPU pod** `/opt/ComfyUI/models` | — | Pulled from HF on boot |
| HF vault (`hf_vault.py`) | **Laptop** → HF Hub | Hub | Durable LoRA / character store |
| Staging (`~/ComfyFactory`) | **Laptop** | All | Single source of truth for artifacts |

---

## 4. How pods communicate — they don't (the control plane mediates)

Three handoff channels, in order of preference:

1. **Control-plane file handoff (default, implemented).** Pod A writes a file → control plane downloads it → control plane uploads it to Pod B. This is exactly what `ShotDirector` does with `start_frame.png`.
2. **HF vault (durable).** Any artifact can be pushed/pulled through `dfleston/nw-*` repos; useful when a pod is replaced or for LoRA distribution.
3. **Shared network volume (optional).** If two pods mount the same RunPod network volume they can share a path directly — **not implemented**; adds coupling and a single point of failure.

> Pods never open sockets to each other. Every cross-pod edge in the graph passes through the control plane.

---

## 5. Pod roles & model placement

| Role | Image | Models resident | Min VRAM | Provider |
|---|---|---|---|---|
| `keyframes` | `nairobiwood-flux` (to build) | FLUX.1-dev + Kontext + clip_l/t5xxl/ae | 24 GB | RunPod / Vast |
| `video` | `nairobiwood-ltx23` | LTX-2.3 22B + Gemma-3 12B + 2 VAEs + upscaler | 48 GB (46 GB tight) | RunPod |
| `video-legacy` | `nairobiwood-wan22` | Wan 2.2 MoE | 48 GB | RunPod |

**Rule:** a pod's ComfyUI loads *only* its own role's models. The `video` pod never loads FLUX; the `keyframes` pod never loads LTX.

---

## 6. CPU-orchestration options

| Option | Control plane on | Cost | When |
|---|---|---|---|
| **A (today)** | Laptop | $0 | Interactive direction; laptop must be awake |
| **B** | Laptop container (`nairobiwood-ux-local`, digest `afe137ce…`) | $0 | Isolated dataset/UX; still laptop-bound |
| **C** | **CPU pod** running that same image | ~$0.05–0.15/hr | 24/7 headless control plane; laptop becomes a thin client |

Option C is viable because the control plane needs **no GPU** — it only stages files, tunnels, and calls APIs. It does **not** change rule #1: ComfyUI still runs on a GPU pod. The `EXPOSE 8188` on the UX image is vestigial and does not make it a ComfyUI host.

---

## 7. Target architecture

- Control plane on the laptop (option A) for now; promote to a CPU pod (option C) when 24/7 operation is needed.
- Execution plane split by **model-level containers** (`keyframes` / `video` / `video-legacy`), one pod at a time as needed.
- All handoffs stay **control-plane-mediated**; HF is the durable store.
- ComfyUI is always the *execution* surface, always on a GPU pod.

---

## 8. Where Lever 1b fits

Lever 1b (the `VRAM_Debug` unload node, node `950` in `ltx23_video_from_keyframes_pipeline.json`) is an **execution-plane** fix — it makes the single 45 GiB L40S viable for the `video` role. It is orthogonal to pod topology, and its result decides whether the `video` role needs 48 GB or 80 GB.

### Lever 1b mechanism
`VRAM_Debug` (KJNodes) returns its inputs unchanged and only uses them as **triggers**, while running `model_management.unload_all_models()`. Node `950` sits in the Stage-1 conditioning path:

```
CLIPTextEncode(11) → LTXVConditioning(13) → LTXVAddGuide(17) → LTXVAddGuide(40)
                                                                    │
                                                    positive ───────┴──────► VRAM_Debug(950)
                                                                                  │ any_output
                                                                                  ▼
                                                                            CFGGuider(21) → SamplerCustomAdvanced(22)
```

Because node `21` now depends on `950`, ComfyUI runs the unload **after** Gemma-3 has encoded the prompts and **before** node `22` loads the 22B transformer. Set `vram_unload_before_sampler=false` in the node map to disable.

### Budget
| Phase | Resident | VRAM |
|---|---|---|
| Text encode | Gemma-3 12B | ~14.8 GB |
| **after node 950** | — | **~0 GB** |
| Stage-1 sampler | LTX-2.3 22B + LoRAs | ~26 GB |
| Upscale / decode | + video VAE (reload) | ~28 GB |

Fits the 46,068 MiB L40S with headroom. Cost of the test: $0 extra (pod already warm).

---

## 9. Pod lifecycle rules (mandatory)

These govern every control-plane action against the execution plane.

1. **Never terminate a pod/instance without explicit user approval.** `factory_down`
   **terminates** (destroys the pod and its `/workspace` state) and therefore requires
   `confirm=True`; calling it without confirmation returns a refusal, not a teardown.
2. **Pause instead of terminating.** `factory_pause` stops the pod
   (RunPod `podStop` / Vast `state: stopped`): **billing stops, the pod and its volume are
   kept**. `factory_resume` brings it back. Use pause for cost control / between sessions.
3. **Terminate only on an explicit user instruction** to tear down / delete.
4. **No automatic teardown** as run cleanup — leave the pod paused (or running) and report it.

`ActiveFactoryState.paused` records whether the tracked pod is currently paused.



