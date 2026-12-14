"""Character sheet: the compiler, the folder scanner, and the executor's patch path (P2-P7).

Three layers, tested separately because they fail differently:

* ``character_sheet.py`` is pure - a bad prompt or a transposed box is a *compiler* bug.
* ``character_folder.py`` reads a folder that may be incomplete, hand-written, or hostile, so it must
  warn rather than raise.
* ``ShotDirector.build_character_sheet`` wires the graph; the graph itself is pinned by
  ``test_flux3_keyframes.py``-style contract assertions, because the architecture brief's FLUX.3 spec
  was fabricated and must not creep back in.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from comfy_factory_mcp.character_folder import (
    DEFAULT_ROLE_QUOTA,
    SIDECAR_NAME,
    scan_character_folder,
)
from comfy_factory_mcp.character_sheet import (
    HEADSHOT_LAYOUT,
    MAX_REFERENCES,
    STANDARD_LAYOUT,
    SheetReference,
    compile_sheet_boxes,
    compile_sheet_prompt,
    plan_character_sheet,
    resolve_layout,
)
from comfy_factory_mcp.comfy_client import ComfyUIClient
from comfy_factory_mcp.config import FactorySettings, ensure_data_dirs
from comfy_factory_mcp.shot_director import ShotDirector

WORKFLOWS = Path(__file__).resolve().parents[2] / "workflows"


class _FakeComfy(ComfyUIClient):
    """Real workflow loading and patching, but no network: uploads and submits are recorded."""

    def __init__(self, workflows_dir: Path) -> None:
        super().__init__(workflows_dir)
        self.uploaded: list[str] = []
        self.queued: list[dict] = []

    async def upload_image(self, image_path: Path, subfolder: str = "", overwrite: bool = True) -> str:
        self.uploaded.append(str(image_path))
        return f"{subfolder}/{image_path.name}" if subfolder else image_path.name

    async def queue_and_wait(self, workflow: dict) -> dict:
        self.queued.append(workflow)
        return {"prompt_id": "fake"}

    async def free_vram(self, unload_models: bool = True, free_memory: bool = True) -> None:
        return None


class _FakeTunnel:
    """Records the download/purge calls and writes a placeholder so the path exists."""

    def __init__(self) -> None:
        self.downloads: list[tuple[str, str]] = []
        self.purged: list[str] = []

    async def rsync_download(self, remote_glob: str, local_path: Path | str) -> str:
        self.downloads.append((remote_glob, str(local_path)))
        Path(local_path).write_bytes(b"png")
        return str(local_path)

    async def purge_remote(self, remote_path: str) -> None:
        self.purged.append(remote_path)


def _settings(tmp_path: Path) -> FactorySettings:
    settings = FactorySettings(factory_data_dir=tmp_path / "factory")
    ensure_data_dirs(settings)
    return settings


def _director(tmp_path: Path, *, wired: bool = False) -> tuple[ShotDirector, _FakeComfy, _FakeTunnel]:
    """A director over a fake ComfyUI. ``wired`` attaches the flux3 fleet entry the render path needs."""
    settings = _settings(tmp_path)
    comfy = _FakeComfy(WORKFLOWS)
    tunnel = _FakeTunnel()
    if wired:
        return (
            ShotDirector(settings, comfy, tunnel, fleet={"flux3": (comfy, tunnel)}),
            comfy,
            tunnel,
        )
    return ShotDirector(settings, comfy), comfy, tunnel


def _char_dir(tmp_path: Path, char_id: str = "char_elena") -> Path:
    return _settings(tmp_path).outputs_dir / "proj" / "characters" / char_id


def _png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"png")
    return path


def _ref(role: str, name: str = "img.png") -> SheetReference:
    return SheetReference(role=role, path=Path("/refs") / name)


# --- The compiler: layouts, prompt, boxes ---------------------------------------------------


def test_standard_layout_is_three_full_panels_plus_a_head_inset() -> None:
    layout = STANDARD_LAYOUT
    assert (layout.width, layout.height) == (1536, 864)
    bodies = [p for p in layout.panels if p.name != "head"]
    assert len(bodies) == 3
    # 3 * 512 == 1536, so the panels tile the canvas with no gutter and no scaling.
    assert sum(p.width for p in bodies) == layout.width
    assert {p.height for p in bodies} == {layout.height}
    assert [p.x for p in bodies] == [0, 512, 1024]

    head = next(p for p in layout.panels if p.name == "head")
    # The inset sits in the upper right corner, flush to the right edge.
    assert (head.x, head.y) == (1152, 0)
    assert head.x + head.width == layout.width


def test_every_layout_validates_and_bad_geometry_is_rejected() -> None:
    for layout in (STANDARD_LAYOUT, HEADSHOT_LAYOUT):
        layout.validate()
    assert HEADSHOT_LAYOUT.width % 32 == 0 and HEADSHOT_LAYOUT.height % 32 == 0


def test_layout_rejects_a_canvas_that_is_not_divisible_by_32() -> None:
    from comfy_factory_mcp.character_sheet import SheetLayout

    broken = SheetLayout(name="broken", width=1000, height=864, panels=(), prose="")
    with pytest.raises(ValueError, match="divisible by 32"):
        broken.validate()


def test_layout_rejects_a_panel_that_overflows_the_canvas() -> None:
    from comfy_factory_mcp.character_sheet import SheetLayout, SheetPanel

    broken = SheetLayout(
        name="broken",
        width=1024,
        height=1024,
        panels=(SheetPanel("wide", 900, 0, 512, 512, "too wide"),),
        prose="",
    )
    with pytest.raises(ValueError, match="overflows"):
        broken.validate()


def test_resolve_layout_rejects_an_unknown_name() -> None:
    assert resolve_layout("standard") is STANDARD_LAYOUT
    with pytest.raises(ValueError, match="Unknown sheet layout"):
        resolve_layout("panorama")


def test_prompt_lists_every_panel_and_every_reference_role() -> None:
    prompt = compile_sheet_prompt(
        character_name="Elena Vance",
        layout=STANDARD_LAYOUT,
        references=[_ref("face", "a.png"), _ref("body", "b.png")],
    )
    assert "Elena Vance" in prompt
    for panel in STANDARD_LAYOUT.panels:
        assert panel.instruction in prompt
    assert "Reference 1 (face)" in prompt
    assert "Reference 2 (body)" in prompt
    # The role discipline is the load-bearing part of a multi-reference sheet.
    assert "identity anchor" in prompt


def test_prompt_orders_the_face_reference_first_whatever_the_input_order() -> None:
    prompt = compile_sheet_prompt(
        character_name="Elena",
        layout=STANDARD_LAYOUT,
        references=[_ref("outfit", "o.png"), _ref("face", "f.png"), _ref("body", "b.png")],
    )
    assert prompt.index("Reference 1 (face)") < prompt.index("Reference 2 (body)")
    assert prompt.index("Reference 2 (body)") < prompt.index("Reference 3 (outfit)")


def test_prompt_carries_the_identity_and_wardrobe_blocks() -> None:
    prompt = compile_sheet_prompt(
        character_name="Elena",
        layout=STANDARD_LAYOUT,
        references=[_ref("face")],
        appearance="Late 30s, sharp grey eyes.",
        wardrobe="Charcoal tailored coat.",
    )
    assert "Identity: Late 30s, sharp grey eyes." in prompt
    assert "Wardrobe: Charcoal tailored coat." in prompt


def test_prompt_says_so_when_there_are_no_references() -> None:
    prompt = compile_sheet_prompt(character_name="Elena", layout=HEADSHOT_LAYOUT)
    assert "No reference images are supplied" in prompt


def test_prompt_is_deterministic() -> None:
    kwargs = {
        "character_name": "Elena",
        "layout": STANDARD_LAYOUT,
        "references": [_ref("face"), _ref("outfit")],
        "appearance": "x",
    }
    assert compile_sheet_prompt(**kwargs) == compile_sheet_prompt(**kwargs)


def test_sheet_boxes_are_normalised_and_in_bfl_key_order() -> None:
    """`bbox` is [y_min, x_min, y_max, x_max] - getting the order wrong transposes every box."""
    boxes = compile_sheet_boxes(STANDARD_LAYOUT)
    assert [b["id"] for b in boxes] == ["obj_1", "obj_2", "obj_3", "obj_4"]
    assert all(set(b) == {"id", "desc", "bbox"} for b in boxes)

    front = boxes[0]["bbox"]
    assert front == pytest.approx([0.0, 0.0, 1.0, 1 / 3])
    head = boxes[3]["bbox"]
    # Upper right: y_min 0, x_min 0.75, y_max 0.444, x_max 1.0. A transposed box would read
    # [0.75, 0.0, 1.0, 0.444], which is a different rectangle entirely.
    assert head == pytest.approx([0.0, 0.75, 384 / 864, 1.0])
    assert all(0.0 <= value <= 1.0 for box in boxes for value in box["bbox"])


def test_sheet_reference_rejects_an_unknown_role() -> None:
    with pytest.raises(ValueError, match="not one of"):
        _ref("hand")


def test_plan_rejects_more_references_than_the_model_takes() -> None:
    too_many = [_ref("face", f"{i}.png") for i in range(MAX_REFERENCES + 1)]
    with pytest.raises(ValueError, match=f"at most {MAX_REFERENCES}"):
        plan_character_sheet(project_name="p", char_id="c", references=too_many)


def test_plan_warns_when_there_is_no_face_reference() -> None:
    plan = plan_character_sheet(
        project_name="p", char_id="c", references=[_ref("body", "b.png")]
    )
    assert any("No 'face' reference" in w for w in plan.warnings)
    # The sheet still compiles: a body-only sheet is legitimate, just a weaker anchor.
    assert "Reference 1 (body)" in plan.prompt


def test_plan_warns_when_there_are_no_references_at_all() -> None:
    plan = plan_character_sheet(project_name="p", char_id="c")
    assert any("text-only" in w for w in plan.warnings)
    assert plan.to_dict()["reference_count"] == 0


def test_plan_dict_is_json_serialisable_and_carries_the_canvas() -> None:
    plan = plan_character_sheet(
        project_name="p",
        char_id="char_elena",
        character_name="Elena",
        references=[_ref("face", "f.png")],
    )
    payload = json.loads(json.dumps(plan.to_dict()))
    assert payload["width"] == 1536 and payload["height"] == 864
    assert payload["layout"]["name"] == "standard"
    assert payload["references"][0]["role"] == "face"
    assert plan.negative_prompt


def test_plan_accepts_a_layout_object_as_well_as_a_name() -> None:
    plan = plan_character_sheet(project_name="p", char_id="c", layout=HEADSHOT_LAYOUT)
    assert (plan.width, plan.height) == (1024, 1024)


# --- The folder scanner ---------------------------------------------------------------------


def test_scanner_discovers_references_by_convention(tmp_path: Path) -> None:
    char_dir = _char_dir(tmp_path)
    _png(char_dir / "face" / "a.png")
    _png(char_dir / "face" / "b.png")
    _png(char_dir / "body" / "c.png")
    _png(char_dir / "outfits" / "d.png")

    folder = scan_character_folder(char_dir, char_id="char_elena")
    assert [r.role for r in folder.references] == ["face", "face", "body", "outfit"]
    assert {r.path.name for r in folder.references} == {"a.png", "b.png", "c.png", "d.png"}
    assert not folder.warnings


def test_scanner_uses_the_master_portrait_as_a_face_reference(tmp_path: Path) -> None:
    """The legacy FLUX.1 anchor still works as the identity reference for a FLUX.3 sheet."""
    char_dir = _char_dir(tmp_path)
    _png(char_dir / "master_portrait.png")
    _png(char_dir / "body" / "c.png")

    folder = scan_character_folder(char_dir)
    assert folder.references[0].role == "face"
    assert folder.references[0].path.name == "master_portrait.png"
    assert folder.references[0].caption == "master portrait"


def test_scanner_caps_each_role_and_warns(tmp_path: Path) -> None:
    char_dir = _char_dir(tmp_path)
    for index in range(5):
        _png(char_dir / "face" / f"{index}.png")

    folder = scan_character_folder(char_dir)
    assert len(folder.references) == DEFAULT_ROLE_QUOTA["face"]
    assert any("using the first" in w for w in folder.warnings)


def test_scanner_truncates_to_the_model_cap(tmp_path: Path) -> None:
    char_dir = _char_dir(tmp_path)
    _png(char_dir / "face" / "a.png")
    _png(char_dir / "face" / "b.png")
    _png(char_dir / "body" / "c.png")

    folder = scan_character_folder(char_dir, max_references=2)
    assert len(folder.references) == 2
    assert any("at most that many" in w for w in folder.warnings)


def test_scanner_ignores_non_image_files(tmp_path: Path) -> None:
    char_dir = _char_dir(tmp_path)
    _png(char_dir / "face" / "a.png")
    (char_dir / "face" / "notes.txt").write_text("not an image", encoding="utf-8")

    folder = scan_character_folder(char_dir)
    assert [r.path.name for r in folder.references] == ["a.png"]


def test_scanner_prefers_an_explicit_sidecar_reference_list(tmp_path: Path) -> None:
    char_dir = _char_dir(tmp_path)
    _png(char_dir / "face" / "ignored.png")
    _png(char_dir / "hero.png")
    (char_dir / SIDECAR_NAME).write_text(
        json.dumps(
            {
                "char_id": "char_elena",
                "name": "Elena Vance",
                "appearance": "Late 30s.",
                "wardrobe": "Charcoal coat.",
                "references": [{"role": "face", "file": "hero.png", "caption": "chosen"}],
            }
        ),
        encoding="utf-8",
    )

    folder = scan_character_folder(char_dir)
    assert [r.path.name for r in folder.references] == ["hero.png"]
    assert folder.references[0].caption == "chosen"
    assert folder.name == "Elena Vance"
    assert folder.appearance == "Late 30s."
    assert folder.wardrobe == "Charcoal coat."


def test_scanner_refuses_a_sidecar_path_that_escapes_the_folder(tmp_path: Path) -> None:
    """The sidecar is data that may have been written by something else, so it is not trusted."""
    char_dir = _char_dir(tmp_path)
    char_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "secret.png").write_bytes(b"png")
    (char_dir / SIDECAR_NAME).write_text(
        json.dumps({"references": [{"role": "face", "file": "../../../../secret.png"}]}),
        encoding="utf-8",
    )

    folder = scan_character_folder(char_dir)
    assert folder.references == ()
    assert any("escapes the character folder" in w for w in folder.warnings)


def test_scanner_warns_on_a_malformed_sidecar_and_falls_back(tmp_path: Path) -> None:
    char_dir = _char_dir(tmp_path)
    _png(char_dir / "face" / "a.png")
    (char_dir / SIDECAR_NAME).write_text("{not json", encoding="utf-8")

    folder = scan_character_folder(char_dir)
    assert [r.path.name for r in folder.references] == ["a.png"]
    assert any("could not be read" in w for w in folder.warnings)


def test_scanner_warns_on_a_sidecar_entry_that_does_not_exist(tmp_path: Path) -> None:
    char_dir = _char_dir(tmp_path)
    char_dir.mkdir(parents=True, exist_ok=True)
    (char_dir / SIDECAR_NAME).write_text(
        json.dumps({"references": [{"role": "face", "file": "missing.png"}]}), encoding="utf-8"
    )
    folder = scan_character_folder(char_dir)
    assert any("does not exist" in w for w in folder.warnings)


def test_scanner_reports_a_missing_folder_rather_than_raising(tmp_path: Path) -> None:
    folder = scan_character_folder(_char_dir(tmp_path, "char_nobody"))
    assert folder.references == ()
    assert folder.char_id == "char_nobody"
    assert any("No character folder" in w for w in folder.warnings)


# --- The executor: dry_run, the reference wiring, and the graph ------------------------------


def _sheet_graph() -> dict:
    return json.loads(
        (WORKFLOWS / "flux3_character_sheet_pipeline.json").read_text(encoding="utf-8")
    )


def test_sheet_graph_uses_the_verified_contract() -> None:
    graph = _sheet_graph()
    classes = {node["class_type"] for node in graph.values()}

    assert graph["2"]["inputs"]["type"] == "flux3"
    # The fabricated encoder from the architecture brief must never reappear.
    assert "Flux3KleinEncode" not in classes
    assert "EmptyFlux2LatentImage" in classes and "EmptySD3LatentImage" not in classes
    # The alpha-derived timestep shift is required, and both shifts come from mu.
    assert graph["24"]["inputs"]["expression"] == "log(a)"
    assert graph["25"]["inputs"]["max_shift"] == ["24", 0]
    assert graph["25"]["inputs"]["base_shift"] == ["24", 0]
    # References are silently ignored when no VAE is connected.
    assert graph["22"]["inputs"]["vae"] == ["3", 0]
    # No LoRA: identity is reference-based.
    assert not any(str(c).startswith("LoraLoader") for c in classes)


def test_sheet_graph_defaults_to_prose_layout_with_no_boxes() -> None:
    graph = _sheet_graph()
    classes = {node["class_type"] for node in graph.values()}
    assert "CreateBoundingBoxes" not in classes
    assert "Flux3LayoutPrompt" not in classes
    for nid, node in graph.items():
        assert "boxes_json" not in node["inputs"], f"node {nid} has a boxes_json input"


def test_sheet_graph_ships_exactly_one_reference_slot() -> None:
    """The rest are appended per run, so the template cannot leave a dangling images.imageN link."""
    graph = _sheet_graph()
    ref_inputs = [k for k in graph["22"]["inputs"] if k.startswith("images.")]
    assert ref_inputs == ["images.image0"]
    assert graph["22"]["inputs"]["images.image0"] == ["10", 0]


def test_wire_sheet_references_appends_a_node_per_extra_reference() -> None:
    graph = _sheet_graph()
    ShotDirector._wire_sheet_references(graph, ["a.png", "b.png", "c.png"])  # type: ignore[attr-defined]

    assert graph["10"]["inputs"]["image"] == "a.png"
    assert graph["11"]["class_type"] == "LoadImage"
    assert graph["11"]["inputs"]["image"] == "b.png"
    assert graph["12"]["inputs"]["image"] == "c.png"
    # Every reference must be linked, or the model silently sees fewer than were uploaded.
    assert graph["22"]["inputs"]["images.image0"] == ["10", 0]
    assert graph["22"]["inputs"]["images.image1"] == ["11", 0]
    assert graph["22"]["inputs"]["images.image2"] == ["12", 0]


def test_wire_sheet_references_rejects_a_graph_without_the_reference_node() -> None:
    with pytest.raises(KeyError, match="ReferenceMultiLatent"):
        ShotDirector._wire_sheet_references({"1": {"class_type": "UNETLoader"}}, ["a.png"])  # type: ignore[attr-defined]


def test_wire_sheet_references_bypasses_the_block_for_a_text_only_sheet() -> None:
    """No references: the sampler reads the CLIP encodes directly and the reference nodes go.

    `ReferenceMultiLatent` appends latents to *both* conditionings, so leaving it image-less would
    make ComfyUI reject the prompt. Dropping it is what turns the same graph into a plain
    text-to-image render.
    """
    graph = _sheet_graph()
    ShotDirector._wire_sheet_references(graph, [])  # type: ignore[attr-defined]

    assert "22" not in graph, "the reference block must be dropped"
    assert "10" not in graph, "its LoadImage must go with it"
    assert graph["28"]["inputs"]["positive"] == ["20", 0]
    assert graph["28"]["inputs"]["negative"] == ["21", 0]
    # The prompt nodes survive - they are the whole sheet now.
    assert graph["20"]["class_type"] == "CLIPTextEncode"
    assert graph["21"]["class_type"] == "CLIPTextEncode"


async def test_dry_run_compiles_without_a_pod(tmp_path: Path) -> None:
    """The whole point of dry_run: inspect the compiled plan with no fleet and no GPU time."""
    director, comfy, _ = _director(tmp_path)  # deliberately no fleet entry
    _png(_char_dir(tmp_path) / "face" / "a.png")

    res = await director.build_character_sheet(
        project_name="proj", char_id="char_elena", dry_run=True
    )

    assert res["status"] == "character_sheet_planned"
    assert (res["width"], res["height"]) == (1536, 864)
    assert res["layout"]["name"] == "standard"
    assert res["reference_count"] == 1
    assert "Reference 1 (face)" in res["prompt"]
    assert not comfy.uploaded, "a dry run must not upload anything"
    assert not comfy.queued, "a dry run must not submit anything"


async def test_dry_run_reports_a_missing_folder_rather_than_failing(tmp_path: Path) -> None:
    director, _, _ = _director(tmp_path)
    res = await director.build_character_sheet(
        project_name="proj", char_id="char_nobody", dry_run=True
    )
    assert res["reference_count"] == 0
    assert any("No character folder" in w for w in res["warnings"])


async def test_render_builds_a_text_only_sheet_from_the_sidecar_description(
    tmp_path: Path,
) -> None:
    """No photos is a legitimate state (a generated cast); the sidecar's description anchors it."""
    director, comfy, tunnel = _director(tmp_path, wired=True)
    char_dir = _char_dir(tmp_path)
    char_dir.mkdir(parents=True, exist_ok=True)
    (char_dir / "character.json").write_text(
        json.dumps(
            {
                "char_id": "char_elena",
                "name": "Elena Vance",
                "appearance": "Late 30s, sharp grey eyes, dark auburn hair worn short.",
                "wardrobe": "Charcoal tailored coat over a cream blouse.",
                "references": [],
            }
        ),
        encoding="utf-8",
    )

    res = await director.build_character_sheet(project_name="proj", char_id="char_elena")

    assert res["status"] == "character_sheet_ready"
    assert res["reference_count"] == 0
    assert "Elena Vance" in res["prompt"]
    assert "Charcoal tailored coat over a cream blouse." in res["prompt"]
    assert not comfy.uploaded, "a text-only sheet has nothing to upload"

    graph = comfy.queued[0]
    assert "22" not in graph and "10" not in graph
    assert graph["28"]["inputs"]["positive"] == ["20", 0]
    assert graph["28"]["inputs"]["negative"] == ["21", 0]
    assert graph["20"]["inputs"]["text"] == res["prompt"]
    # The quality drop is reported, not hidden.
    assert any("anchored by the written description" in w for w in res["warnings"])
    assert tunnel.downloads and tunnel.purged


async def test_render_wires_the_graph_and_downloads_the_sheet(tmp_path: Path) -> None:
    director, comfy, tunnel = _director(tmp_path, wired=True)
    char_dir = _char_dir(tmp_path)
    _png(char_dir / "face" / "a.png")
    _png(char_dir / "body" / "b.png")

    res = await director.build_character_sheet(project_name="proj", char_id="char_elena")

    assert res["status"] == "character_sheet_ready"
    assert len(comfy.uploaded) == 2
    graph = comfy.queued[0]
    # The compiled prompt, canvas, seed and prefix land on the right nodes.
    assert graph["20"]["inputs"]["text"] == res["prompt"]
    assert graph["26"]["inputs"]["width"] == 1536
    assert graph["26"]["inputs"]["height"] == 864
    # The shift node's canvas is a raw override, so it must track the latent node.
    assert graph["25"]["inputs"]["width"] == 1536
    assert graph["25"]["inputs"]["height"] == 864
    assert graph["28"]["inputs"]["seed"] == 42
    assert graph["30"]["inputs"]["filename_prefix"].endswith("/character_sheet")
    # Both references are wired, in the anchoring order the compiler chose.
    assert graph["10"]["inputs"]["image"].endswith("a.png")
    assert graph["11"]["inputs"]["image"].endswith("b.png")
    assert graph["22"]["inputs"]["images.image1"] == ["11", 0]
    # The sheet is downloaded to the character folder and the remote scratch is purged.
    assert res["character_sheet_path"].endswith("character_sheet.png")
    assert Path(res["character_sheet_path"]).is_file()
    assert tunnel.downloads and tunnel.purged


async def test_render_accepts_the_headshot_layout(tmp_path: Path) -> None:
    director, comfy, _ = _director(tmp_path, wired=True)
    _png(_char_dir(tmp_path) / "face" / "a.png")

    res = await director.build_character_sheet(
        project_name="proj", char_id="char_elena", layout="headshot"
    )
    assert (res["width"], res["height"]) == (1024, 1024)
    graph = comfy.queued[0]
    assert graph["26"]["inputs"]["width"] == 1024
    assert graph["25"]["inputs"]["width"] == 1024
