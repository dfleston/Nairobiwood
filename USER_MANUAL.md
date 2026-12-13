# Nairobiwood User Manual & Creative Tutorial

Welcome to **Nairobiwood** — your private AI film studio. Once the app is running, you never need to touch cloud consoles, terminals, or manual file transfers. Everything you create lives locally in `~/ComfyFactory/`, while heavy GPU rendering happens invisibly in the background.

This guide walks you through **how the three creative interfaces fit together** and **how to direct a complete multi-shot scene** from character casting to final sound-designed export. For the studio's technical evolution plan (`LTX-2.3` -> `IC-LoRA` -> `LTX-2.5`) and high-likeness LoRA standards, see [ROADMAP.md](ROADMAP.md).

---

## 1. Your Three Creative Interfaces (And When to Use Each)

Nairobiwood gives you three synchronized views into the exact same project. You can stay in Chat + Director Studio 95% of the time, and open ComfyUI whenever you want to look "under the hood" or tweak advanced sampling wires.

```mermaid
flowchart LR
    Chat["1. Chat / MCP Assistant<br/>(High-Level Direction & Automation)"]
    Studio["2. Director Studio UI<br/>(Visual Gate, Frame Scrub & Mask Brush)"]
    Comfy["3. ComfyUI Node Canvas<br/>(http://127.0.0.1:8188 — Deep Node Control)"]

    Chat <-->|"Generates & updates"| Studio
    Studio <-->|"Approves keyframes & sends masks"| Chat
    Chat <-->|"Patches & runs annotated graphs"| Comfy
    Comfy -->|"pull_live_workflow saves edits"| Chat
```

| Interface | Where to Open It | Best Used For |
| :--- | :--- | :--- |
| **1. Chat / MCP** | Right here in your Antigravity chat | Starting/stopping your GPU session, training a new character LoRA, describing shots in plain English, chaining multi-shot handoffs, and exporting final stories. |
| **2. Director Studio** | Antigravity Side Pane (`open_director_studio`) **or** Browser at [http://127.0.0.1:8190](http://127.0.0.1:8190) | **Visual quality control:** reviewing Start/End keyframes before spending video render time, frame-by-frame scrubbing (`-10 / -1 / +1 / +10`), painting inpaint masks directly on frames, comparing `K-1 | K Raw | K Repaired` seams, and branching stories. |
| **3. ComfyUI Canvas** | Browser at [http://127.0.0.1:8188](http://127.0.0.1:8188) *(when GPU is active)* | Inspecting the annotated node graphs (complete with yellow **Markdown Note** guide cards on every pipeline), experimenting with custom samplers/LoRA weights, and pulling custom tweaks back into your studio. |

---

## 2. End-to-End Tutorial: Directing Your First Scene

### Step 1 — Wake Up the Studio & Open Director Studio
In Chat, simply say:
> *"Turn the factory on and open Director Studio."*

* Your assistant runs `factory_up` (connecting your encrypted GPU session) and `open_director_studio`.
* Check the top-left badge in **Director Studio** ([http://127.0.0.1:8190](http://127.0.0.1:8190)): it turns green when the studio GPU is live.
* *(Tip: When you finish for the day, say **"factory_down"** in Chat so your cloud GPU stops billing immediately.)*

---

### Step 2 — Cast a Character (Understanding the Two-Stage LoRA System)
Why can't a single LoRA file work everywhere? Because **still-image photography models (`FLUX`)** and **temporal 3D video models (`Wan 2.2`)** have completely different neural architectures. If you only train an image LoRA, your character looks right on Frame 0, but as soon as they turn their head or speak in the video, their facial bone structure slowly drifts toward a generic actor. Conversely, if you apply a LoRA indiscriminately across all video denoising steps, your character's body and camera movement become frozen and "statue-like."

To solve both problems simultaneously (or add synchronized voice + motion in one LTX-2.3 adapter), Nairobiwood supports specialized LoRAs saved to `~/ComfyFactory/loras/<CharacterName>/` **plus** a zero-LoRA FLUX Master Portrait workflow for new characters:

| Stage & Output File | Base Architecture Trained | Where It Plugs Into Your Workflows | Creative Role & Outcome |
| :--- | :--- | :--- | :--- |
| **Stage 1: Spatial Identity LoRA**<br/>`<Name>_flux.safetensors` | **FLUX.1-dev** (`12B` image transformer, rank 16, multi-res `512–1024px`) | • **Pipeline 1 (`wan22_keyframes`):** Start Frame (`FLUX.1-dev`) & Anchored End Frame (`FLUX.1-Kontext-dev`)<br/>• **Pipeline 3 (`wan22_frame_repair`):** Face/pose fixes (`Kontext` @ `0.85`) & hand/prop fixes (`Fill` capped `<= 0.45`) | **Photographic Likeness & Still Composition:** Locks exact bone structure, eyes, skin pores, hair, and likeness in 1280×720 still keyframes and surgical single-frame inpainting. *(If a character has no FLUX LoRA, `generate_character_portrait` creates `master_portrait.png` with `FLUX.1-dev` and `generate_shot_keyframes` automatically anchors via `FLUX.1-Kontext` `ReferenceLatent`.)* |
| **Stage 2: Temporal Detail LoRA (Wan 2.2)**<br/>`<Name>_wan22_low_noise.safetensors` | **Wan 2.2 14B I2V — Low-Noise Expert Only** (rank 32, flow-match fine-detail stage) | • **Pipeline 2 (`wan22_video_from_keyframes`):** Node `10` (MoE Pass 2, steps `12 -> 24`)<br/>• **Pipeline 4 (`wan22_frame_continue`):** Node `9` (`carry` & `pivot` tails) | **Identity Persistence in Wan 2.2 Motion:** Attaching Stage 2 *only* to the Low-Noise Expert keeps your actor recognizable through head turns and lighting shifts without stiffening motion. |
| **Stage 3: Joint Audio-Video LoRA (LTX-2.3)**<br/>`<Name>_ltx23_*.safetensors` | **LTX-2.3 22B Audio-Video** (`ai-toolkit`, `do_audio: true`, `layer_offloading: true` on `48 GB L40S`) | • **`ltx23_video_from_keyframes`:** Node `3` (`LoraLoaderModelOnly`, wired cleanly to both Stage 1 & Stage 2 guiders) | **Likeness + Synchronized Voice & Acoustics:** Locks facial likeness *and* vocal timbre/room acoustics in `~45–95s` (`1280×720`, `24 fps`, `48 kHz` stereo). |

**Casting, Engine ↔ LoRA Compatibility & Master Portrait Storage (`1. StudioMode`):**
* **Engine ↔ LoRA Compatibility Check (`lora_compat.py`):** Nairobiwood inspects `.safetensors` headers (`__metadata__` and tensor key prefixes) to classify every LoRA as `[LTX-2.3]`, `[Wan 2.2]`, or `[FLUX Keyframe]`. In **1. StudioMode**, incompatible LoRAs for the chosen `Engine` are disabled in the dropdown and flagged if pre-bound, `POST /api/cast_config` rejects mismatches (`HTTP 400`), and `ShotDirector._upload_character_lora` + Section 4's pre-render check block mismatched LoRAs before anything touches the GPU. *(FLUX LoRAs apply automatically during **Keyframes / Repair** and are never selected as the video backbone LoRA.)*
* **Where Master Portrait Kontext Files Are Saved:** Whether generated via `FLUX.1-dev` (`generate_character_portrait`), copied during Bible import, or uploaded offline via **Update Master Portrait**, portraits save per-project at `~/ComfyFactory/outputs/<project_name>/characters/<char_id>/master_portrait.png` and are linked in `project.json` (`casting.master_portrait_path`) and `shot.manifest.json` (`keyframes.reference_anchor_path` for `FLUX.1-Kontext` `ReferenceLatent`).
* **Offline Picker:** Even when no cloud GPU is active (`factory_down`), clicking **Update Master Portrait** or **Load Media** opens a local file picker so you can assign `.safetensors` LoRAs, master portraits, images, or preview videos locally.

> [!TIP]
> **Can you start blocking shots without waiting for every LoRA?** Yes! Secondary or newly invented characters (`Elena Vance` style) need **no LoRA at all**: generate their `master_portrait.png` with `FLUX.1-dev`, generate scene-lit `start_frame.png` via `FLUX.1-Kontext`, and animate directly with `LTX-2.3` or `Wan 2.2`.

**How to train a new LoRA (Lean 4-Step Flow):**
1. Drop **15–30 clean clips or photos** into `~/ComfyFactory/datasets/<CharacterName>/` — remove sunglasses, motion blur, and low-res video grabs, and keep framing as **tight head-and-shoulders (`768×768` to `1024×1024`)** so LTX-2.3's `32×` spatial VAE preserves facial geometry.
2. Add short **disentangled `.txt` captions** (`<trigger>, looking left, charcoal shirt, warm studio light` — describe pose/wardrobe/lighting/voice action only, *never* permanent facial structure). *(Use `Dockerfile.ux-local` to prepare/tag datasets at zero GPU cost, and keep portable `{ "file": "caption" }` JSON manifests.)*
3. Tell Chat:
   > *"Train private LTX-2.3 audio-video (or FLUX + Wan 2.2) LoRA for `Leinad` with trigger word `leinad` using `~/ComfyFactory/datasets/leinad_with_sound`."*
4. Visually inspect checkpoints (`500 / 1000 / 1500`) when collected into `~/ComfyFactory/loras/`.

> [!NOTE]
> **Choosing Your Video Engine (`engine="wan22"` vs `engine="ltx23"`):**
> - **LTX-2.3 (`engine="ltx23"`):** Fast **`~45–95s`** (`~$0.01–$0.025`) `1280×720` `24 fps` **joint audio-video** engine generating synchronized dialogue and foley in one pass. Anchor your approved `FLUX` Start Frame (`LTXVImgToVideoConditionOnly`, `0.95`/`0.85`), always include your character's `<trigger>` token (auto-injected by Shot Director along with `spoken_text` and `audio_cue`), set **`use_fast_distill_lora=False`** (`25 steps, CFG=3.0`) for hero close-up likeness or `True` (`8 steps, CFG=1.0`) for fast blocking, and keep `LTXVTiledVAEDecode` on **`working_dtype="float32"`** so lossless FFV1 `.mkv` masters never overflow `float16`.
> - **Wan 2.2 (`engine="wan22"`):** Best when pairing dual `Start + End` keyframe lock or `DWPose` Fun-Control (`~90s` video in 4-step LightX2V mode on `L40S`; `~392s` when adding LatentSync/MMAudio).

---

### Step 3 — Compose & Approve Start / End Keyframes (The Pre-Render Gate)
Video generation takes minutes per shot; keyframe images take seconds. Nairobiwood separates **composition** from **motion** so you never waste time animating a bad frame.

#### Option A: From Director Studio (`Start / End Keyframes` Tab)
1. Set **Project Name** (e.g., `pilot`), **Shot ID** (e.g., `shot_01`), and **Character Name** (e.g., `D_Leston`).
2. **LoRA Strength:** Keep around **`0.85`** (`0.80–0.90` gives natural skin pores and likeness).
3. **Start Keyframe Prompt:** Always include your character's trigger word + framing + lighting:
   > *"Cinematic medium close-up of dleston man standing by a rain-streaked window at dusk, warm tungsten practical lamp, 35mm film grain"*
4. **Optional — Lock End Keyframe (Kontext-Anchored):**
   Check **Lock End Keyframe** and write where the shot should land:
   > *"Same room and warm dusk lighting, dleston man turns toward the doorway with a quiet, knowing smile"*
   *(Behind the scenes, FLUX Kontext locks the room, clothes, and face from your Start Frame so the End Frame never drifts!)*
5. Click **Generate Keyframes**.

#### Option B: From Chat
> *"Generate keyframes for project `pilot`, `shot_01` with character `D_Leston`. Start: standing by a rain-streaked window at dusk. End: turning toward the doorway with a subtle smile."*

#### Refining Before You Animate
Inspect the **Start Frame** and **End Frame** side by side in Director Studio:
* **Don't like the overall pose?** Click **Re-roll Start** or **Re-roll End** to try a new seed independently.
* **Love 90% of the frame, but want to fix a hand, prop, or collar?** Click **Paint Mask & Inpaint** on either card:
  * Brush over the area you want to change.
  * Choose **FLUX Kontext** (best for face, gaze, posture) or **FLUX Fill** (best for hands, props, background objects).
  * Type a short prompt (e.g., *"relaxed left hand resting on wooden windowsill"*) and click **Apply Mask Inpaint**.

---

### Step 4 — Render the Video Shot (`LTX-2.3 Joint AV` or `Wan 2.2 MoE`)
Once your keyframes look like still frames from a real movie:
1. In Section **4. Frame-to-Video Scene Direction & Render Gate** (its heading, badge, and controls automatically adapt to the active shot's engine — **`LTX-2.3 Joint Audio-Video`** vs **`Wan 2.2 MoE`**):
   * **Scene & Video Motion Direction Prompt (`#render-motion-prompt`):** Camera choreography and motion direction (kept clean without mixing spoken quotes).
   * **Spoken Dialogue Line (`#render-spoken-text`) & Audio / Foley Direction Cue (`#render-audio-cue`):** Both load and backfill automatically from `project.json` (`beats[].spoken_text` + `video.audio_cue`) and feed cleanly into LTX-2.3's joint audio-video prompt.
   * **Duration (sec):** Quantized automatically to `8k + 1` frames for `LTX-2.3` or `4k + 1` for `Wan 2.2`.
   * **Fast Distill Mode (`use_fast_distill_lora`):**
     * **On `LTX-2.3`:** Checked (`True`) runs Distilled LoRA `1.1` @ `0.6` (`8` Stage-1 steps, `CFG = 1.0`, `~45–65s`) for fast blocking/LoRA-free shots. Unchecked (`False`) bypasses the Distilled LoRA and runs **full `25`-step `dev` (`CFG = 3.0`, `~94–120s`)** for maximum facial & vocal LoRA likeness.
     * **On `Wan 2.2 MoE`:** Checked (`True`) activates dual **LightX2V 4-Step LoRAs** (`4` steps, `CFG = 1.0`, `~90s`). Unchecked (`False`) runs **full `24`-step MoE** (`12+12`, `CFG = 3.5`).
   * *(Wan 2.2 Only — dimmed when LTX-2.3 is active)* Optional **Driving Video Path** (`DWPose`) and **Dialogue Audio WAV** (`LatentSync`).
2. Click **Approve First Frame & Render Video Shot** (or tell Chat: *"Approve keyframes and render `leinad_vortices_e2e/s01_sh01` for 4 seconds with LTX-2.3."*). Before execution, the Render Gate verifies Engine ↔ LoRA compatibility automatically.

When rendering finishes, Director Studio automatically switches you to the **`Timeline Scrub, Repair & Branch`** tab with your new 24 fps clip loaded!

> **Multi-Shot Continuity Tip:** When starting `shot_02` in the exact same location, ask Chat to generate keyframes with `last_frame_handoff_shot_id="shot_01"`. Nairobiwood will extract the exact final frame of `shot_01` as the starting anchor for `shot_02`.

---

### Step 5 — Pause-and-Pivot: Scrub, Repair Frame K, and Branch
Suppose `shot_01` looks gorgeous from Frame `0` to Frame `44`, but at **Frame `45`** the character's hand warps while picking up a glass — or you decide halfway through the shot that the character should look startled instead of smiling. **You do not need to re-render Frames `0–44`!**

#### Phase 1: Scrub to the Exact Frame (`Frame K`)
1. Open the **`Timeline Scrub, Repair & Branch`** tab in Director Studio.
2. Use the video slider or the frame-exact steppers (**`-10`**, **`-1`**, **`Play / Pause`**, **`+1`**, **`+10`**) to land on the exact first frame where the issue begins (say, **Frame `45`**).

#### Choosing Between Direct Step 2 vs. Step 1 + Step 2
* **Direct Step 2 (Skip Step 1 — Creative Pivot From Clean Frame `K`):** If `Frame K` is visually clean and you want something new to happen *after* Frame `K` (for example, at Frame `26`: *"a monarch butterfly enters flying into the scene and Leinad follows it"*), scrub to Frame `26` and go straight to **Phase 3 (`Step 2 — Continue Forward From Frame K`)**. Nairobiwood automatically slices `Frames 0..K-1` plus synchronized `48 kHz` audio into a lossless checkpoint (`create_raw_frame_checkpoint`, `seam_continuity_score ≈ 1.0`) and generates the new LTX-2.3 or Wan 2.2 tail from Frame `K` onward.
* **Step 1 + Step 2 (Surgical Inpaint First):** Use **Phase 2 (`Step 1 — Repair Frame K`)** only when `Frame K` itself contains a deformed hand, gaze drift, or wrong prop, *or* when you want to paint an object directly onto Frame `K` before animating forward.

#### Phase 2: Mask & Repair Frame K (`Step 1 — Repair Frame K`) — *Optional*
You have two ways to tell Nairobiwood *where* on Frame `K` to operate:
* **Method A — Visual Brush Mask (Fastest & Most Precise):**
  1. Check **Paint Mask Overlay** under the video player.
  2. Adjust brush **Size** and paint red over the deformed hand or face area.
* **Method B — Automatic Text Masking (Hands-Free):**
  1. Leave the brush canvas blank and type what to isolate in **SAM2 Target Text** — e.g., `right hand holding glass`. *(Florence-2 locates it and SAM 2.1 cuts a pixel-accurate silhouette automatically.)*

Next, configure the repair:
1. **Repair Engine:**
   * Pick **FLUX Kontext** for facial identity, eyes, mouth, or head angle fixes.
   * Pick **FLUX Fill** for hands, fingers, props, or clothing artifacts.
2. **Denoise:** `0.55–0.65` for subtle fixes; `0.75–0.85` to completely rebuild a badly warped hand.
3. **Repair Prompt:** Describe the corrected region (e.g., *"natural five-fingered right hand gripping a whiskey glass, warm tungsten rim light"*).
4. Click **Extract & Repair Frame K**.

**Check the 3-Up Seam Strip:**
Director Studio displays three images side by side along with a **Seam Score** (`0.00` to `1.00`):
* **Frame `(K-1)` Seam Ref** | **Frame `K` Raw** | **Frame `K` Repaired**
* Because Nairobiwood composites *only* your feathered mask back onto raw Frame `K`, every background pixel outside your brush stays 100% identical to Frame `K-1` (typically scoring **`> 0.92`** seam continuity, meaning zero visible pop or cut!).

#### Phase 3: Continue Forward (`Step 2 — Continue Forward From Frame K`)
Once `Frame K Repaired` looks right, choose one of the three **Continuation Modes** and click **Continue From Frame K**:

| Mode | What It Does | When to Use It |
| :--- | :--- | :--- |
| **1. Carry** | Propagates your `Frame K` fix forward along the shot's original motion and prompt, then losslessly stitches `Frames 0..K-1` + `Frame K` + the new tail. | Fixing a mid-shot hand/face glitch while keeping the original acting beat. |
| **2. Pivot** | Redirects the story from `Frame K` onward using a brand-new **Continuation Prompt** (e.g., *"suddenly freezes and turns sharply toward the window"*). | Exploring alternate acting choices or story branches from the exact same opening half-shot. |
| **3. Lip-Sync** | **Fast Audio Bypass:** Keeps existing body & head motion untouched and uses **LatentSync 1.6** to synchronize the character's mouth to a `.wav` file in `~/ComfyFactory/voices/`. | Making your character speak recorded or TTS dialogue lines without re-running 14B video generation. |

Use the **Branch** dropdown at the top-right of the Timeline card anytime to switch non-destructively between the `Original Master` and every `carry`, `pivot`, or `lipsync` branch you've created!

---

### Step 6 — Assemble & Polish Your Final Story (48 fps + Foley Audio)
Once your shots (`shot_01`, `shot_02`, `shot_03`, ...) are approved, tell Chat:
> *"Compose and export the final story for project `pilot` at 48 fps with MMAudio foley: 'soft rain against glass, distant city thunder, footsteps on hardwood floor'."*

Nairobiwood runs **Pipeline 5 (`wan22_post_export`)**:
1. Concatenates your lossless 24 fps shot masters cleanly.
2. Applies **RIFE 4.26 optical-flow interpolation** (`24 -> 48 fps`) for cinema-fluid motion.
3. Runs **MMAudio Large 44.1kHz v2**, watching the video frames to synthesize frame-accurate footsteps, cloth rustle, and room ambience.
4. Saves your finished H.264 master `.mp4` locally in `~/ComfyFactory/outputs/<project>/exports/`.

---

## 3. Exploring & Customizing Workflows in the ComfyUI UX

Whenever your GPU session is active, you can open the live ComfyUI node editor in your browser at:
* **[http://127.0.0.1:8188](http://127.0.0.1:8188)**

### Built-In Visual Tour (Annotated Nodes & Yellow Guide Cards)
Every file in your local [workflows/](file:///Users/leston/code/Nairobiwood/workflows) folder has been annotated specifically for human readability inside the ComfyUI canvas:
* **Yellow `MarkdownNote` Guide Cards (`📖 READ FIRST`):** Drag and drop any `*_pipeline.json` file from [workflows/](file:///Users/leston/code/Nairobiwood/workflows) onto the ComfyUI browser window. ComfyUI automatically arranges the graph and displays formatted yellow sticky notes explaining how that pipeline works, why specific models are paired, and which sliders are safe to adjust.
* **Numbered, Self-Documenting Node Titles:** Every functional node carries a numbered title like `[19] MoE Pass 1: High-Noise Sampler (Steps 0 -> 12, Keep Noise)` or `[13] Character FLUX LoRA on Fill (Capped <= 0.45 for Anatomy)` plus a `_meta.description` field in the JSON.
* **Safe Dual Compatibility:** Those yellow `MarkdownNote` cards are visual-only UI helpers — Nairobiwood automatically strips them at submission time when running headless jobs from Chat or Director Studio.

### The Annotated Studio Pipelines
1. **[wan22_keyframes_pipeline.json](file:///Users/leston/code/Nairobiwood/workflows/wan22_keyframes_pipeline.json)** — FLUX.1-dev Start Frame + FLUX.1-Kontext-dev Reference-Anchored End Frame.
2. **[wan22_video_from_keyframes_pipeline.json](file:///Users/leston/code/Nairobiwood/workflows/wan22_video_from_keyframes_pipeline.json)** — Wan 2.2 14B High-Noise -> Low-Noise MoE video render + optional DWPose/Depth Fun-Control + Dual Lossless/Preview output.
3. **[ltx23_video_from_keyframes_pipeline.json](file:///Users/leston/code/Nairobiwood/workflows/ltx23_video_from_keyframes_pipeline.json)** — LTX-2.3 22B joint audio-video pipeline (`LTXVImgToVideoConditionOnly` Start Keyframe lock + Character LoRA without `CharacterSheet` collision + 8-step fast / 25-step dev + 2×2 `LTXVTiledVAEDecode`).
4. **[ltx23_character_board_pipeline.json](file:///Users/leston/code/Nairobiwood/workflows/ltx23_character_board_pipeline.json)** — Zero-shot `1536×1024` 4-panel `character_board.jpg` turnaround injection (`Best_FaceID_CharacterSheet_v1.0_LoRA` solo) for non-LoRA cast members.
5. **[wan22_frame_repair_pipeline.json](file:///Users/leston/code/Nairobiwood/workflows/wan22_frame_repair_pipeline.json)** — Brush mask or Florence-2 + SAM 2.1 text auto-masking + Kontext/Fill repair + pixel-exact unmasked composite.
6. **[wan22_frame_continue_pipeline.json](file:///Users/leston/code/Nairobiwood/workflows/wan22_frame_continue_pipeline.json)** — `4k + 1` Wan 2.2 continuation + MKL color-grade matching + duplicate Frame-0 trim + LatentSync 1.6 dialogue lip-sync subgraph.
7. **[wan22_post_export_pipeline.json](file:///Users/leston/code/Nairobiwood/workflows/wan22_post_export_pipeline.json)** — RIFE 4.26 (`24 -> 48 fps`) frame interpolation + MMAudio 44.1kHz synchronized foley export.

### Round-Tripping Custom Node Edits Back to Chat
If you tweak a node inside ComfyUI (or want Chat to tweak a single parameter without opening the browser):
* **From ComfyUI -> Local Project:** Queue or test your tweak on the ComfyUI canvas, then tell Chat:
  > *"Pull my live ComfyUI workflow and save it as `wan22_keyframes_custom`."* (`pull_live_workflow`)
* **From Chat -> Specific Node:** Tell Chat:
  > *"Patch node `17` `denoise` to `0.75` in `wan22_frame_repair`."* (`inspect_or_patch_node`)

---

## 4. Quick Cheat Sheet: Common Prompts & Controls

| Goal | Fastest Way (Chat or Director Studio) |
| :--- | :--- |
| **Open the visual UI** | Ask Chat: *"Open Director Studio"* or visit [http://127.0.0.1:8190](http://127.0.0.1:8190) |
| **Start / stop cloud GPU** | Ask Chat: *"factory_up"* when starting; *"factory_down"* when finished |
| **See your characters & shots** | Ask Chat: *"List my local assets"* (`list_local_assets`) |
| **Fix a face / gaze / expression** | Director Studio -> **FLUX Kontext** engine, Denoise `0.55–0.65` |
| **Fix a deformed hand or prop** | Director Studio -> **FLUX Fill** engine, Denoise `0.70–0.85` |
| **Add spoken dialogue to a shot** | Place `.wav` in `~/ComfyFactory/voices/`, then use **Lip-Sync** continuation mode |
| **Inspect visual node wiring** | Drag any file from `workflows/*_pipeline.json` onto [http://127.0.0.1:8188](http://127.0.0.1:8188) |

---

## Appendix A — System Architecture & Containerized GPU Services

Even though Nairobiwood feels like a single local creative studio, it splits **creative ownership & orchestration** (on your Mac) cleanly from **ephemeral heavy compute** (inside a hardened cloud GPU container). Your private datasets, character LoRAs, workflow designs, and master renders always live on your Mac; the cloud GPU acts purely as a stateless, zero-trust compute engine.

```mermaid
flowchart TB
    subgraph Mac["Local macOS Studio (Permanent State & Control)"]
        ChatUI["1. Agent Chat + Nairobiwood Skill<br/>(Architectural Context & Natural Language)"]
        StudioUI["2. Director Studio UI<br/>(Side Pane & http://127.0.0.1:8190)"]
        BrowserComfy["3. ComfyUI Browser View<br/>(http://127.0.0.1:8188)"]
        MCP["Local MCP Control Plane<br/>(Shot Director, LoRA Orchestrator, QA Metrics)"]
        Vault["~/ComfyFactory/ Vault<br/>(Datasets, Private LoRAs, Lossless Masters)"]
        Graphs["workflows/ Blueprints<br/>(*_pipeline.json + *_node_map.json)"]

        ChatUI <--> MCP
        StudioUI <--> MCP
        MCP <--> Vault
        MCP <--> Graphs
    end

    subgraph Cloud["RunPod Secure Cloud GPU Container (>= 48 GB VRAM)"]
        SSH["Encrypted SSH Boundary (Port 22/tcp Only — Zero Public Web Ports)"]
        ComfySvc["Service 1: Headless ComfyUI Engine<br/>(tmux: nw_comfy on 127.0.0.1:8188)"]
        TrainSvc["Service 2: Detached LoRA Trainers<br/>(tmux: ai-toolkit FLUX + Wan 2.2 MoE)"]
        RAMDisk["Service 3: Ephemeral RAM Scratch (/dev/shm/factory_scratch)<br/>(Active LoRAs, Temp Renders, Shredded on Collection)"]
        ModelCache["Persistent Base Model Cache (/workspace)<br/>(Public Foundation Weights Only: Wan 2.2, FLUX, SAM2, RIFE, MMAudio)"]

        SSH <--> ComfySvc
        SSH <--> TrainSvc
        ComfySvc <--> RAMDisk
        TrainSvc <--> RAMDisk
        ComfySvc --- ModelCache
        TrainSvc --- ModelCache
    end

    MCP <==>|"Encrypted SSH Tunnel & Rsync"| SSH
    BrowserComfy -.->|"Forwarded via SSH Tunnel"| ComfySvc
```

### What Runs Inside the GPU Container?
When `factory_up` brings a GPU pod online, four isolated layers work together inside the container:

1. **Zero-Trust SSH Boundary (`22/tcp` Only):**
   The container never exposes ComfyUI (`8188`) or any HTTP port to the public internet. Every API prompt, WebSocket progress event, ComfyUI browser view, and file transfer travels exclusively through your encrypted local SSH key tunnel.
2. **Headless ComfyUI Execution Engine (`tmux: nw_comfy`):**
   Runs strictly bound to `127.0.0.1:8188` inside the container, pre-loaded with the custom node suite required for hybrid filmmaking (`WanVideoWrapper`, `VideoHelperSuite`, `Florence-2`, `SAM 2.1`, `DWPose / ControlNet-Aux`, `LatentSync 1.6`, `MMAudio`, `RIFE VFI`, and `KJNodes`). Between heavy stages (for example, switching from FLUX keyframe generation to 28B total Wan 2.2 MoE video rendering), your local MCP controller explicitly calls `/free` so 48 GB VRAM stays clean without Out-Of-Memory crashes.
3. **Detached Asynchronous LoRA Training Service (`tmux: nw_lora_*`):**
   Runs `ai-toolkit` (and `musubi-tuner` utilities) in an independent background `tmux` session. Because it is decoupled from your chat connection, long multi-stage training jobs (FLUX identity + Wan 2.2 `low_noise` expert) continue uninterrupted even if your laptop sleeps, writing live stage telemetry to `status.json`.
4. **Two-Tier Storage Separation (Public Cache vs. Ephemeral Private RAM):**
   * **Public Foundation Weights (`/workspace`):** Large public base models (FLUX, Wan 2.2, UMT5, SAM 2.1, RIFE, MMAudio) live on fast persistent container/volume storage so they don't need re-downloading.
   * **Private Creative Assets (`/dev/shm/factory_scratch`):** Your character reference photos, private `.safetensors` LoRAs, painted masks, and in-progress shot renders are staged exclusively into **RAM-backed `tmpfs` memory** (`chmod 700`) and linked into ComfyUI via `scratch/` symlinks. Under the **Pull-and-Purge** lifecycle, the moment a shot or LoRA downloads to your Mac, the remote scratch files are overwritten (`shred`) and unlinked.

---

## Appendix B — Agent-Oriented Extensibility (Evolving Pipelines Without Touching the GPU Service)

Traditional AI video tools hardcode a fixed pipeline into backend server code: changing how a shot is lit, adding a second ControlNet, or swapping an upscaler normally requires rebuilding Docker images, redeploying cloud servers, and rewriting UI forms.

Nairobiwood is intentionally inverted. **The GPU container is treated as a universal, stable box of LEGO bricks** (models + ComfyUI node classes), while **all pipeline intelligence lives locally in declarative JSON blueprints and agent skills** that your AI assistant understands natively.

### Why You Can Reshape the Pipeline Directly From Chat
Three design choices give your chat agent complete architectural visibility and safe editing power:

1. **Declarative Graph + Semantic Node Map Separation (`workflows/`):**
   Every pipeline is split into two human- and agent-readable files:
   * **`*_pipeline.json` (The Wiring):** The exact ComfyUI node graph (annotated with `_meta.title`, `_meta.description`, and `MarkdownNote` cards).
   * **`*_node_map.json` (The Contract):** A lightweight dictionary mapping high-level studio concepts (like `"positive_prompt"`, `"lora_strength"`, `"wan_frames"`) to specific `[node_id, input_key]` coordinates.
   * **Why this matters:** You or the agent can completely rewire internal nodes inside `*_pipeline.json` — insert a `ColorMatch` node, add a second style LoRA loader, swap schedulers, or insert an upscaler — and as long as `*_node_map.json` points to the right entry/exit slots, **Director Studio and every MCP tool keep working with zero backend or GPU service changes.**

2. **Full Agent Architectural Awareness (Skills + Introspection):**
   Because the agent is equipped with the **Nairobiwood Director skill**, direct access to your local `workflows/` and `infra/models_manifest.json`, and live access to ComfyUI's `/object_info` catalog (all 360+ installed node schemas and their exact input/output types over `localhost:8188`), the agent doesn't guess. You can ask in plain English:
   * *"Add a film-grain and subtle vignette post-processing node right before `VHS_VideoCombine` in `wan22_video_from_keyframes`."*
   * *"Create a variant of the keyframes workflow that loads both my character LoRA and a 1970s anamorphic lens style LoRA at 0.45 strength."*
   * *"Switch the Wan 2.2 Low-Noise sampler from `euler/simple` to `uni_pc` and run a 3-second A/B test shot."*

3. **Three Tiers of Zero-Downtime Customization:**

| What You Want to Change | How You Do It (Via Chat or ComfyUI) | Impact on Running GPU Container |
| :--- | :--- | :--- |
| **Tier 1: Tweak Sampler / Strength / Logic on a Shot** | Ask Chat to use `inspect_or_patch_node` (e.g., adjust MoE handoff step `12 -> 10`, shift `6.0 -> 5.0`, or LatentSync expression `1.5 -> 1.2`). | **Zero restart.** Applied dynamically on the very next prompt submission. |
| **Tier 2: Rewire Nodes or Build New Workflows** | Either ask Chat to edit/clone `workflows/*_pipeline.json` + `*_node_map.json`, **or** wire nodes visually on [http://127.0.0.1:8188](http://127.0.0.1:8188) and ask Chat to run `pull_live_workflow`. | **Zero restart.** The existing ComfyUI service executes the new graph topology immediately. |
| **Tier 3: Add a Brand-New Foundation Model or Custom Node Pack** | Ask Chat to append an entry to `infra/models_manifest.json` or install a custom node repo into `/workspace/nairobiwood/ComfyUI/custom_nodes`. | **Lightweight hot-reload** (or automatic inclusion on next `factory_up`) — no container image rebuild required. |

In short: **your GPU container stays boring, private, and rock-solid**, while your **creative workflows remain fluid** — co-designed between you, the ComfyUI visual canvas, and an agent that understands every wire in the studio.


## Director Board: Coherencia StudioMode (FLUX + LTX-2.3)

En **1. StudioMode** (`http://127.0.0.1:8190`) se definen y validan a nivel de proyecto (`Target Project Folder` en `~/ComfyFactory/outputs/<proyecto>`):
- **Engine & Video LoRA compatibles (`lora_compat.py`):** El sistema inspecciona la cabecera `.safetensors` (`LTX-2.3`, `Wan 2.2`, `FLUX`) para deshabilitar combinaciones incompatibles en UI, rechazar cruces (`HTTP 400` en `/api/cast_config`) y bloquear renders erróneos antes de enviarlos a GPU.
- **Ubicación de Master Portraits (`Master Portrait Kontext`):** Cada retrato maestro (generado con `FLUX.1-dev` o subido localmente) se guarda en `~/ComfyFactory/outputs/<proyecto>/characters/<char_id>/master_portrait.png`, quedando enlazado en `project.json` y en `shot.manifest.json` (`keyframes.reference_anchor_path`).

Flujo híbrido con **FLUX**:
1. **Start / End Keyframe:** FLUX genera o edita los keyframes usando tu **FLUX LoRA** o anclando `master_portrait.png` mediante **FLUX.1-Kontext** (`ReferenceLatent`), o puedes cargar un archivo local offline con **Load Media** / **Update Master Portrait**.
2. **4. Render Gate dinámico (`LTX-2.3 Joint Audio-Video` vs `Wan 2.2 MoE`):** Carga automáticamente por separado **Motion Direction**, **Spoken Dialogue Line** (`spoken_text`) y **Audio / Foley Direction Cue** (`audio_cue`) desde `project.json`. El checkbox **Fast Distill Mode** activa `8` pasos `Distilled 1.1` (`CFG 1.0`) en `LTX-2.3` (desmarcado = `25` pasos `dev` `CFG 3.0`) o `4` pasos `LightX2V` (`CFG 1.0`) en `Wan 2.2` (desmarcado = `24` pasos MoE `CFG 3.5`), decodificando en `float32` para evitar overflow en `.mkv` FFV1.
3. **Timeline Scrub, Direct Pivot & Repair:** Si `Frame K` está limpio y quieres un giro narrativo desde ese punto (ej. entra una mariposa en el frame 26), salta directo a **Step 2 (`Pivot`)** sin pasar por inpaint; si necesitas corregir rostro/manos en `Frame K`, ejecuta **Step 1 (`FLUX Kontext / Fill`)** y luego **Step 2** — el nuevo tramo hereda el mismo `Engine`, `LoRA` y conserva el audio `0..K-1` + `K..N`.
