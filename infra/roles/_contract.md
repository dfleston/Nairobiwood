# Nairobiwood — Headless GPU Worker Role Contract

**Status:** Phase 1 (2026-12-13). Companion to `architecture_planes.md` (control vs execution plane)
and `migration.md` (Track A/B/C).

Every execution-plane container is a **"modelized" headless worker**: one container image per model
family, self-describing, independently runnable, and reached *only* through an SSH tunnel by the
laptop control plane (`comfy_factory_mcp`). This document is the contract every role must satisfy.

---

## 1. Hard rules (non-negotiable)

1. **Headless ComfyUI, loopback only.** The container starts ComfyUI bound to
   `127.0.0.1:8188` (never `0.0.0.0`). The only exposed port is `22/tcp` (SSH).
2. **No baked weights.** Images ship code and node packs only. Base weights are pulled from
   Hugging Face at boot from a pinned manifest, honouring `HF_TOKEN`.
3. **No private LoRAs in the image.** Character LoRAs arrive per-session into
   `/dev/shm/factory_scratch/active_loras` and are shredded after the render.
4. **Ephemeral scratch.** `/dev/shm/factory_scratch` when `/dev/shm` ≥ 4 GB, else
   `/tmp/factory_scratch`. Physical `input/scratch` and `output/scratch` dirs are required by
   ComfyUI ≥ 0.46 path validation (never symlinks).
5. **Pods never talk to each other.** Cross-pod handoffs are control-plane mediated
   (download → upload). See `architecture_planes.md` §4.
6. **One role = one model family.** A worker loads only its own role's models.

---

## 2. `role.json` (the role manifest)

Every role directory `infra/roles/<role>/` contains a `role.json`:

```json
{
  "role": "video-ltx23",
  "label": "Video — LTX-2.3 22B Joint AV",
  "model_family": "ltx23",
  "serves_stages": ["video"],
  "serves_engines": ["ltx23"],
  "capabilities": ["infer", "train"],
  "min_vram_gb": 48,
  "comfy_port": 8188,
  "comfy_bind": "127.0.0.1",
  "models_manifest": "experiments/ltx23-phase0/ltx23_models_manifest.json",
  "model_cache": "/workspace/models",
  "model_staging": "/mnt/nvme/models",
  "staging_mode": "copy",
  "workflows": ["ltx23_video_from_keyframes", "ltx23_character_board"],
  "launch_flags": ["--disable-metadata", "--reserve-vram", "14"],
  "healthcheck": "healthcheck.sh",
  "container_image_env": "LTX23_CONTAINER_IMAGE",
  "dockerfile": "experiments/ltx23-phase0/Dockerfile"
}
```

| Field | Meaning |
|---|---|
| `role` | Unique role id; must equal the directory name. |
| `label` | Human-readable name for the Director Studio / status output. |
| `model_family` | `flux` \| `wan22` \| `ltx23` \| `ltx25`. |
| `serves_stages` | `keyframes` and/or `video` — which pipeline stage this worker runs. |
| `serves_engines` | Video-engine enum values this worker can render (`wan22`/`ltx23`/`ltx25`); empty for the keyframes worker. |
| `capabilities` | `infer` and/or `train`. |
| `min_vram_gb` | Minimum VRAM the provider filter must honour for this role. |
| `comfy_port` / `comfy_bind` | ComfyUI listen port and bind address (loopback). |
| `models_manifest` | Repo-root-relative path to the pinned HF weight manifest. |
| `model_cache` | Container path where weights are staged (`/workspace/models` when a volume is attached). |
| `model_staging` | Fast local tier (local NVMe, `/mnt/nvme/models`) this role's own weights are promoted into. |
| `staging_mode` | `copy` (default) \| `symlink` \| `off`. `copy` uses reflink when the filesystem allows it. |
| `workflows` | Workflow stems (`workflows/<stem>_pipeline.json`) this worker executes. |
| `node_packs` | Custom-node packs the role's image must contain for its declared workflows (see `VALID_NODE_PACKS`). Each name is the directory the role's Dockerfile clones, so it tracks the upstream repo. |
| `launch_flags` | Extra ComfyUI `main.py` flags (e.g. `--reserve-vram 14`). |
| `healthcheck` | Healthcheck script name inside the role directory. |
| `container_image_env` | `.env` key that overrides the container image for this role. |
| `dockerfile` | Repo-root-relative Dockerfile path (may live outside the role dir). |

The control plane loads and validates these in
`mcp-server/src/comfy_factory_mcp/worker_roles.py`; `ROLE_BY_ENGINE` routes a requested video
engine to the worker that serves it, and the `keyframes` role serves the keyframe stage.

A pack's clone URL can rot without anyone noticing. `kijai/ComfyUI-SAM2` was deleted upstream, and
three files went on cloning it — the two live role images (`flux3`, `keyframes`) and an orphaned
`infra/Dockerfile` that nothing builds, since the wan22 image is `infra/Dockerfile.wan22`. It stayed
invisible because the publish workflows run with `cache-from: type=gha` and a clone layer that was
cached from an earlier build never re-executes; it only surfaced when an unrelated edit invalidated
the layer above it. `infra/audit_clone_urls.py` now resolves every clone URL in every Dockerfile in
the repo as a pre-flight step in each publish workflow, so a dead repo fails the job in seconds
instead of 20 minutes in. It is also why a pack's label is its cloned directory name: the two drift
apart the moment a repo is renamed.

---

## 3. Role inventory (Phase 1)

| Role | Model family | Stages | Engines | Image env |
|---|---|---|---|---|
| `keyframes` | flux | keyframes, **repair** | — | `KEYFRAMES_CONTAINER_IMAGE` |
| `flux3` | flux3 | keyframes, repair, **character_sheet** | — | `FLUX3_CONTAINER_IMAGE` |
| `video-ltx23` | ltx23 | video | ltx23 | `LTX23_CONTAINER_IMAGE` |
| `video-wan22` | wan22 | video, continue | wan22 | `CONTAINER_IMAGE` |
| `video-ltx25` | ltx25 | video | ltx25 | `LTX25_CONTAINER_IMAGE` |
| `post` | **aux** | post | — | `POST_CONTAINER_IMAGE` |

`VALID_STAGES` is `keyframes \| video \| repair \| continue \| post \| character_sheet`;
`VALID_MODEL_FAMILIES` adds `flux3` (the FLUX.3 role) and `aux` (model-agnostic stages). `post` needs
only ~16 GB VRAM, so the finishing stage runs on a cheap pod.

`character_sheet` is a *pre-production* stage rather than part of the render chain: it builds one
canonical reference sheet per character, which the keyframe stage is then held against. It is the only
stage the `flux3` role owns alone, so it is also why `flux3` shows up as a required role for a project
even when the FLUX.1 keyframe implementation is the default.

The **stage registry** (`workflows/_stages.json`) joins each runnable pipeline to its owning role and
is checked by `mcp-server/tests/test_workflow_dependencies.py`, which asserts that every model a
pipeline names is staged by that role's manifest (or explicitly optional) and that the role's image
declares the custom-node packs the workflow needs.

---

## 4. Shared scripts

- `infra/roles/_bootstrap.sh <role> <manifest> [comfy_root]` — manifest-driven HF download +
  scratch/symlink setup. Generalized from `experiments/ltx23-phase0/bootstrap_ltx23.sh`.
- `infra/roles/_healthcheck.sh <manifest> [comfy_root] [port]` — asserts ComfyUI `/system_stats`
  is reachable and every manifest weight resolves on disk.

New roles build from the shared context: `docker build -f infra/roles/<role>/Dockerfile -c .`
(via CI: `context: ./infra`, `file: infra/roles/<role>/Dockerfile`).

---

## 5. Independently operable

A role is "independently operable" when, with only `HF_TOKEN` supplied:

```bash
docker run --gpus all -e HF_TOKEN=... -p 2222:22 nairobiwood-<role>:latest
ssh -N -L 127.0.0.1:8188:127.0.0.1:8188 -p 2222 root@127.0.0.1   # tunnel
curl -s http://127.0.0.1:8188/system_stats                        # reachable
docker exec <id> /opt/nairobiwood/roles/<role>/healthcheck.sh     # PASS
```

`infra/docker-compose.workers.yml` provides the same for a local smoke test.

---

## 6. The orchestrator contract (how the control plane drives a fleet)

A role is only useful if the orchestrator sends each stage to the right pod. That contract is:

```
stage kind  +  engine   ──(workflows/_stages.json)──▶  workflow stem  +  owning role
                                                              │
                                       role ──(role.json)──▶  pod  ──▶  ComfyUI client + SSH tunnel
```

**The registry is the routing table.** `workflows/_stages.json` joins every runnable pipeline to the
role that owns it. `worker_roles.resolve_stage(stage, engine)` resolves a *stage kind* (plus an engine
for the `video` kind) to exactly one entry:

- `default: true` on exactly one entry per stage kind, so a bare kind resolves (the `keyframes` kind
  has two entries — the keyframe and the character-board pipelines — so the flag is not optional).
- `engine` disambiguates the three `video` entries; an unknown engine is an error, never a guess.
- An ambiguous or missing resolution raises, naming the candidates.

**The director routes by role.** `ShotDirector` takes an optional `fleet` of
`{role: (ComfyUIClient, SSHTunnelManager)}` and exposes:

| Call | Returns |
|---|---|
| `stage_workflow(stage, engine=None)` | the workflow stem for a stage (+ engine) |
| `role_for_workflow(workflow)` | the role that owns a stem |
| `comfy_for(workflow)` / `tunnel_for(workflow)` | that role's pod |
| `comfy_for_role(role)` / `tunnel_for_role(role)` | a role's pod directly |
| `role_for_lora_kind(kind, engine=None)` | the role that *consumes* a character LoRA |

With **no fleet** every one of these resolves to `self.comfy`/`self.tunnel`, so the constructor is
backward compatible and engine-only callers are unchanged. `FactoryService._director()` builds the
fleet map from the tracked pods, which is what makes routing live in production.

**Only pod-bound calls move.** `load_workflow_and_map` and `patch_workflow` are local (they read the
repo's `workflows/`); the calls that must reach the stage's own pod are `upload_image`, `free_vram`,
`queue_and_wait` and `recent_log_text`. A character LoRA is uploaded to the pod that will *consume*
it — the keyframes role for a FLUX LoRA, the video role for a Wan/LTX one — because a LoRA sent to
the wrong pod makes the render silently proceed without it.

**What the user sees.** `fleet_status` (MCP tool and `/api/tool/fleet_status`) returns one row per
registry stage with its owning role and whether that pod is up, one row per role, and the
`missing_roles` a default render still needs. The Director Studio renders it as the **Fleet & Stage
Routing** strip, so "what will render where" is answerable before a render fails.

---

## 7. Tiered model cache (2e)

Two tiers, per the architecture brief's boot contract:

```
/workspace/models     shared, read-only, downloaded ONCE      (source of truth)
        │  promote only THIS role's weights
        ▼
/mnt/nvme/models      fast local tier, per pod                 (what ComfyUI reads)
```

On boot `_bootstrap.sh` pulls the role's manifest into the shared tier, then promotes those weights
into `model_staging` and writes `extra_model_paths.yaml` with the fast tier first and the shared tier
as a fallback:

```yaml
nairobiwood_staged:
    base_path: /mnt/nvme/models
    diffusion_models: diffusion_models
    ...
nairobiwood_shared:
    base_path: /workspace/models
    diffusion_models: diffusion_models
    ...
```

Three properties matter:

- **No symlinks for the staged set.** A stale link would mask a missing weight, which is the exact
  failure the tiering exists to avoid. `staging_mode: symlink` exists for a constrained host but is
  not the default.
- **It degrades, never breaks.** No local NVMe, a staging dir on the same filesystem as the shared
  volume, or `STAGING_MODE=off` all fall back to the shared tier alone — the pre-2e behaviour.
- **A weight that was never promoted is still found**, via the shared tier in the same config, so the
  render gets slower rather than failing.

`model_staging.py` computes the plan (and is unit-tested without a pod); `_bootstrap.sh` executes it.
`test_model_staging.py` holds the drift guard between the two, because the subdir list is the one
thing they could silently disagree about. Container disk: **80–100 GB** to hold the staged set plus
temporary latents.

