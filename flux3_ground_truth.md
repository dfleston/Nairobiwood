# FLUX.3 Image Klein — verified node contract (ground truth)

**Status: verified against BFL's own workflows, 2026-12-14.** This supersedes the FLUX.3 graph in the
`character_const` architecture brief, which was wrong (see §5). Anything marked ✅ was read out of a
real file; anything marked ⚠️ still needs a pod's `/object_info`.

## 1. How this was obtained (and how to re-obtain it)

The weights repo is **gated**, so the model card and its 12 official ComfyUI workflows need an HF token
with the FLUX Kommunity License accepted:

```bash
# .env already carries HF_TOKEN (user dfleston) with the gate accepted
mcp-server/.venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download
REPO = "black-forest-labs/flux-3-image-klein-comfy"
print(hf_hub_download(REPO, "workflows/flux3_klein_int8_mi2i.json", local_dir="/tmp/flux3_ref"))
PY
```

BFL also publish the reference inference code, the prompt upsampler and the bounding-box schema in an
**open Apache-2.0** repo: `github.com/black-forest-labs/flux-3-image-klein`. **The workflows themselves
are under the FLUX Kommunity License, so they are deliberately not vendored into this repo** — fetch
them into a scratch dir as above and read them.

## 2. The confirmed node vocabulary ✅

Read out of every node in all 12 official workflows (top level **and** inside their subgraphs):

```
UNETLoader  CLIPLoader  VAELoader  CLIPTextEncode  ReferenceMultiLatent
ModelSamplingFlux  EmptyFlux2LatentImage  RepeatLatentBatch  KSampler  VAEDecode
CreateBoundingBoxes  Flux3LayoutPrompt  TextGenerate
LoadImage  SaveImage  MarkdownNote  PreviewAny
ComfySwitchNode  ComfyMathExpression  StringTrim  StringContains
StringConcatenate  StringFormat  BatchImagesNode  PrimitiveFloat
PrimitiveStringMultiline  GetImageSize  ImageScaleToTotalPixels  ResolutionSelector
```

Notably **absent**: `Flux3KleinEncode`, `EmptySD3LatentImage`, any `*Encode` node of FLUX.3's own.

## 3. The multi-image graph (the one the character sheet needs) ✅

The official `flux3_klein_int8_mi2i.json` is only 12 top-level nodes; the work is in a subgraph named
**"Multiple image to image (FLUX 3 Klein)"**. Its internal topology, read from the link table:

```
101 UNETLoader          flux3-image-klein-int8-convrot.safetensors, weight_dtype="default"
102 CLIPLoader          qwen3vl_4b_int8_convrot.safetensors, type="flux3", device="default"
103 VAELoader           flux2-vae.safetensors
104 CLIPTextEncode      <- clip(102), text = prompt       title "Positive Prompt"
105 CLIPTextEncode      <- clip(102), text = ""           title "Negative Prompt (unused at cfg 1)"
136 ReferenceMultiLatent <- positive(104), negative(105), vae(103),
                           images.image0..image3           title "Reference images (each resized to 1 MP)"
130 PrimitiveFloat      alpha = 16.0
131 ComfyMathExpression mu = log(alpha)      -> 2.77259 (= ln 16)
132 ModelSamplingFlux   <- model(101), max_shift(mu), base_shift(mu)  title "Timestep shift (from alpha)"
139 EmptyFlux2LatentImage <- width, height, batch_size=1
137 RepeatLatentBatch   <- samples(139), amount(batch_size)
107 KSampler            <- model(132), positive(136.0), negative(136.1), latent_image(137.0),
                           seed, steps=16, cfg=1.0, euler, simple, denoise=1.0
108 VAEDecode           <- samples(107), vae(103)
```

Four things here that no amount of reading the brief would have produced:

1. **`ReferenceMultiLatent` is the multi-reference mechanism.** It takes the conditioning, the VAE and
   `images.image0..image3` and *rewrites* positive/negative. References are **not** encoder inputs and
   **not** `ReferenceLatent` — the brief's `ref_image_0..N` inputs on an encode node do not exist.
2. **`ModelSamplingFlux` is required, driven by `alpha`.** `mu = ln(alpha)` (default 16.0 → 2.77259)
   feeds both `max_shift` and `base_shift`. Without it the sampler runs at the wrong timestep shift.
3. **`EmptyFlux2LatentImage`** is the latent node — the Flux 2/3 latent is **128-channel**
   (`[batch, 128, h//16, w//16]` in `comfy_extras/nodes_flux.py`), so a 16-channel SD3 latent is wrong.
4. The **`KSampler` is ordinary**: 16 steps, `cfg=1.0`, euler, simple, denoise 1.0 — the distilled
   model's "guidance none" setting, with the negative prompt wired but unused.

The top level supplies a `LoadImage` per reference (titled "Image 1 (shown in the box canvas)",
"Image 2", "Image 3 (muted…)", "Image 4 (muted…)"), an optional `CreateBoundingBoxes`, a prompt
`PrimitiveStringMultiline`, the `Prompt Upsampler` subgraph, and `SaveImage`.

## 4. Bounding boxes — the schema, and the trap ✅

From BFL's own README, `boxes.json` is a list of:

```json
[{"id": "obj_1", "desc": "a red hot-air balloon", "bbox": [0.08, 0.10, 0.45, 0.42]},
 {"id": "obj_2", "desc": "a lighthouse on a cliff", "bbox": [0.30, 0.60, 0.95, 0.90]}]
```

**`bbox` is `[y_min, x_min, y_max, x_max]`, normalised 0–1, top-left origin.** ⚠️ **This is not
`[x1, y1, x2, y2]`** — getting the order wrong silently transposes every box. The keys are `id`,
`desc`, `bbox`; `Flux3LayoutPrompt` renames the id to `obj_{i+1}` on the way through.

For **edits** a box is `{"id", "desc", "from": "ref_image_0" | "target", "src_bbox", "tgt_bbox"}` —
where the thing is in a reference, where it goes in the output, or both. That is the mechanism behind
"take the garment from reference 3 and put it on the character", i.e. the `worn_by_other` case.

The graph wires boxes as: `CreateBoundingBoxes` (widgets `width, height, boxes_json, …`, titled
"Bounding boxes (optional)") → its **ARRAY output** → `Flux3LayoutPrompt.element`, alongside the prompt
→ a single prompt STRING. In the prompt, **boxes are cited as `<obj_N>`** (a different namespace from
reference images). Every official template ships `boxes_json` **empty** — it is genuinely optional.

## 5. What the architecture brief got wrong ⚠️

| `character_const` brief | Verified reality |
|---|---|
| `Flux3KleinEncode(clip, vae, prompt, bounding_boxes, ref_image_0..N)` | **no such node**; plain `CLIPTextEncode` on a `CLIPLoader(type="flux3")` |
| refs as `ref_image_N` encoder inputs | `ReferenceMultiLatent` with `images.image0..N` |
| `EmptySD3LatentImage` | `EmptyFlux2LatentImage` (128-channel) |
| — | `ModelSamplingFlux` + `alpha` timestep shift was **missing entirely** |
| `CreateBoundingBoxes` `{"id","ref_idx","bbox","label"}` | `{"id","desc","bbox"}`, bbox `[y_min,x_min,y_max,x_max]` normalised |
| "both local prompt upsamplers omitted (~28 GB saved)" | **BFL: "Do not use either model without the prompt upsampler"** — see §6 |

This is why the two originally committed pipelines referenced a class that does not exist and could not
run. Both have since been **rewritten against §3** (see §9). They stay registered `default: false`
until a live render validates them.

## 6. The prompt upsampler is not optional ✅

BFL, twice and in bold: *"It ships with a prompt upsampler; **do not use the model without it**"* and
*"The model is trained on the captions it writes; a prompt sent as typed gives noticeably weaker
results."* The upsampler is a real model — `black-forest-labs/flux-3-image-klein-pup`, Apache 2.0 —
run in-graph by `TextGenerate` on a `CLIPLoader` of
`qwen3.5_9b_flux3_prompt_upsampler_{bf16,int8_convrot,w4a8}.safetensors`, with BFL-authored system
prompts for `i2i` and `i2i_bbox` and the reference images batched in as attachments.

So the brief's "omit the upsamplers" decision trades ~9 GB of disk for measurably weaker prompts, and
our generic `prompt_expander` (OpenRouter) is **not** the distribution the model was trained on. The
upsampler weights live in the repo we already declare, so this is a manifest entry, not a new
dependency. Decision needed: run PUP on the pod (faithful) vs the orchestrator upsampler (cheap) —
recorded as an open item rather than assumed.

## 7. Verification status ⚠️

§3 and §4 were established by **cloning ComfyUI and reading its source**, which is stronger evidence
than documentation and settled the questions that previously needed a pod:

| Question | Answer | Source of truth |
|---|---|---|
| `ReferenceMultiLatent` input names | `positive`, `negative`, `vae`, `resolution` (+ `resolution.megapixels`), `images.image0..N` | `finalize_prefix` joins a DynamicCombo's sub-inputs with `.` (`comfy_api/latest/_io.py`) |
| How many references the node exposes | `images` is an Autogrow with `_MaxNames = 100`; the **model** cap of 10 is the binding constraint | `comfy_api/latest/_io.py` |
| `ModelSamplingFlux` inputs | `model`, `max_shift`, `base_shift`, `width`, `height` | `comfy_extras/nodes_model_advanced.py` |
| `ComfyMathExpression` | an `expression` widget plus `values.a` (an Autogrow child) | `comfy_extras/nodes_math.py` |
| `PrimitiveFloat` | `value` | `comfy_extras/nodes_primitive.py` |

Still genuinely open, and only a pod can close them:

1. **The pod's ComfyUI version.** If it predates the FLUX.3 nodes, the graph fails at submit. This is
   exactly what `node_contract_status` is for: `node_contract_dump(["ReferenceMultiLatent", …])` on a
   booted flux3 pod checks the classes *and their input names* against the pod's own `/object_info`.
2. **The bbox coordinate convention** (§4): ComfyUI's own chain divides by 1000, BFL's README says
   0–1. That is a 1000× silent error. Only a render settles it — which is why boxes are opt-in, not
   the default.
3. **The experimental flags.** `CreateBoundingBoxes` and `Flux3LayoutPrompt` are `is_experimental` and
   the former is canvas-first; enabling them on a headless pod is untested.
4. **Whether the graph actually renders.** Contract correctness is not output correctness.

## 8. Character-sheet implications

The sheet is a **multi-reference generation**: the character's face/body/outfit references go on
`ReferenceMultiLatent.images.image0..N` (up to 10 — the *model's* cap; the node allows 99), and layout
is carried in prose.

Decisions taken, superseding the box-based sketch in the earlier draft:

- **Layout is prose by default; boxes are opt-in.** That sidesteps both the unconfirmed 0–1000 unit
  convention (§7.2) and the experimental node pair (§7.3), and matches every official template, which
  ships `boxes_json` empty.
- The sheet is **1536×864**: three full-body panels at 512×864 plus a head inset in the upper right.
  The layout is a **parameter**, not hard-coded geometry.
- References live at `outputs/<project>/characters/<char_id>/{face,body,outfits/}`, described by
  **JSON sidecars** (not YAML) and read through the control plane rather than a shared input root.
- The FLUX.3 sheet **replaces** `generate_character_portrait`; `ltx23_character_board` is retired
  rather than migrated.

If boxes are ever switched on, note that `<obj_N>` cites a box and that is a *different namespace*
from reference images. Reference images are addressed positionally through the PUP's request text;
`<ref_image_N>` is not a thing in the graph — that was the brief.

**As built** (§9 covers the graph): `character_sheet.py` compiles the prompt and the layout,
`character_folder.py` finds the references, and `ShotDirector.build_character_sheet` wires and renders
it. Two implementation notes that follow from the decisions above:

- The graph ships **one** reference slot. `ReferenceMultiLatent.images` is an Autogrow, so the
  orchestrator appends a `LoadImage` node and the matching `images.imageN` link per extra reference.
  A fixed block in the template would mean dropping nodes *and* their links on every run, and a
  dangling link fails the whole prompt.
- References are ordered **face, body, outfit, prop** by the compiler, whatever order the folder or
  the sidecar lists them in, so the identity anchor is always the reference the graph wires first.

## 9. The rewritten graphs

Both pipelines are now authored against §3. They validate structurally: every node-map pointer
resolves to a real node and a real input key, both are covered by `test_workflows.py`, and
`test_flux3_keyframes.py` pins the contract details below so the fabricated spec cannot creep back in.

**`flux3_keyframes_pipeline.json`** — 21 nodes, and **no custom node packs at all**:

| Nodes | Role |
|---|---|
| 1–3 | `UNETLoader` (Klein int8 ConvRot) / `CLIPLoader(type="flux3")` (Qwen3-VL-4B) / `VAELoader` (Flux.2 VAE) |
| 10, 13 | character reference → `ReferenceMultiLatent`, wired to the VAE (without it, references are silently ignored) |
| 11–12 | positive / negative `CLIPTextEncode` |
| 14–16 | `PrimitiveFloat` 16.0 → `ComfyMathExpression` `log(a)` → `ModelSamplingFlux` |
| 17–19 | `EmptyFlux2LatentImage` → `RepeatLatentBatch` → `KSampler` (16 steps, cfg 1.0, euler/simple) |
| 20–21 | `VAEDecode` → `SaveImage` (Start Frame) |
| 30–34 | the End Frame branch, whose `images.image0` is the **generated** Start Frame (node 20) — the FLUX.3 equivalent of the Kontext anchor. Dropped entirely when a shot has no End Frame. |

**`flux3_frame_repair_pipeline.json`** — 23 nodes. The Florence-2/SAM 2.1 mask front-end (1–7) is
unchanged from the FLUX.1 repair; the diffusion core (8–20) is the same FLUX.3 chain with the raw frame
as its reference. `ImageCompositeMasked` (21) scopes the change spatially — **not** the denoise value,
because FLUX.3 Klein is an edit model at cfg 1.0 rather than a denoiser.

**`flux3_character_sheet_pipeline.json`** — 16 nodes, also **no custom node packs**. The same loaders
(1–3) and the same shift chain (23–25), with node 22's `ReferenceMultiLatent` fed by a reference block
the orchestrator grows per run (10, then 11+). It is the only graph in the portfolio whose reference
count varies, which is why it is the only one that adds nodes at runtime.

Three deliberate omissions, recorded as open items rather than silent gaps: **PUP** (§6) and **layout
boxes** (§7.2–7.3), plus the character sheet's **box payload** — `character_sheet.compile_sheet_boxes`
computes it correctly and tests it, but no node consumes it.

Two silent-failure modes the graphs are shaped around, and which the tests pin: `ReferenceMultiLatent`
ignores references when no VAE is connected, and omitting `ModelSamplingFlux` produces a wrong timestep
shift with no error at all.

