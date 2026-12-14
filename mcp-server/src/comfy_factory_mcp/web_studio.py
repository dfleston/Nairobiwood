"""Localhost-only Starlette backend serving the unified Director Studio in Safari/Chrome."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.routing import Route

from comfy_factory_mcp.config import FactorySettings, resolve_safe_path
from comfy_factory_mcp.lora_compat import validate_engine_lora_compatibility
from comfy_factory_mcp.service import FactoryService

_STUDIO_THREAD: threading.Thread | None = None


def load_director_html(settings: FactorySettings) -> str:
    html_path = settings.resolved_director_html()
    if html_path.exists():
        return html_path.read_text(encoding="utf-8")
    return (
        "<!doctype html><html><body><h1>Director Studio Not Built Yet</h1>"
        "<p>Run <code>pnpm --dir mcp-app build</code> to generate dist/director.html.</p>"
        "</body></html>"
    )


def create_web_studio_app(
    service: FactoryService | None = None,
    settings: FactorySettings | None = None,
) -> Starlette:
    """Create a localhost-only Starlette app exposing the Director Studio UI and JSON/media API."""
    svc = service or FactoryService(settings=settings)
    cfg = svc.settings

    async def index(_: Request) -> HTMLResponse:
        return HTMLResponse(load_director_html(cfg))

    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"ok": True, "port": cfg.studio_http_port})

    async def media_proxy(request: Request) -> Response:
        raw_path = request.query_params.get("path", "")
        if not raw_path:
            return JSONResponse({"error": "Missing 'path' query parameter"}, status_code=400)
        try:
            safe = resolve_safe_path(
                raw_path,
                cfg,
                allowed_roots=[cfg.resolved_data_dir()],
                must_exist=True,
            )
        except (ValueError, FileNotFoundError) as exc:
            status = 404 if isinstance(exc, FileNotFoundError) else 403
            return JSONResponse({"error": str(exc)}, status_code=status)

        # FileResponse in Starlette natively supports HTTP Range requests for video scrubbing
        return FileResponse(safe)

    async def call_tool_api(request: Request) -> JSONResponse:
        tool_name = request.path_params["tool_name"]
        try:
            body: dict[str, Any] = await request.json() if await request.body() else {}
        except Exception:  # noqa: BLE001
            body = {}

        async def _with_studio_state(
            action_coro: Any,
            project_name: str | None = None,
            shot_id: str | None = None,
            tab: str | None = None,
        ) -> dict[str, Any]:
            res = await action_coro
            resolved_shot = shot_id
            if not resolved_shot and isinstance(res, dict) and isinstance(res.get("shot_ids"), list) and res["shot_ids"]:
                resolved_shot = res["shot_ids"][0]
            state = await svc.get_studio_state(project_name=project_name, shot_id=resolved_shot)
            if tab:
                state["requested_tab"] = tab
            state["last_action"] = res
            return state

        dispatch: dict[str, Any] = {
            "factory_init": lambda p: _with_studio_state(
                svc.factory_init(**p),
                p.get("project_name"),
                None,
                None,
            ),
            "prepare_training_videos": lambda p: svc.prepare_training_videos(**p),
            "factory_status": lambda p: svc.factory_status(),
            "fleet_status": lambda p: svc.fleet_status(),
            "node_contract_status": lambda p: svc.node_contract_status(),
            "node_contract_dump": lambda p: svc.node_contract_dump(
                list(p.get("class_names") or []), p.get("role")
            ),
            "factory_up": lambda p: svc.factory_up(**p),
            "factory_down": lambda p: svc.factory_down(confirm=bool(p.get("confirm"))),
            "factory_attach": lambda p: svc.factory_attach(),
            "list_local_assets": lambda p: svc.list_local_assets(),
            "start_lora_training": lambda p: svc.start_lora_training(**p),
            "get_job_status": lambda p: svc.get_job_status(**p),
            "import_or_init_story_bible": lambda p: _with_studio_state(
                svc.import_or_init_story_bible(**p), p.get("project_name"), None, "keyframes"
            ),
            "generate_character_portrait": lambda p: _with_studio_state(
                svc.generate_character_portrait(**p), p.get("project_name"), None, "keyframes"
            ),
            "build_character_sheet": lambda p: _with_studio_state(
                svc.build_character_sheet(**p), p.get("project_name"), None, "keyframes"
            ),
            "generate_scene_keyframes": lambda p: _with_studio_state(
                svc.generate_scene_keyframes(**p), p.get("project_name"), None, "keyframes"
            ),
            "generate_shot_keyframes": lambda p: _with_studio_state(
                svc.generate_shot_keyframes(**p), p.get("project_name"), p.get("shot_id"), "keyframes"
            ),
            "regenerate_shot_keyframe": lambda p: _with_studio_state(
                svc.regenerate_shot_keyframe(**p), p.get("project_name"), p.get("shot_id"), "keyframes"
            ),
            "approve_and_render_video": lambda p: _with_studio_state(
                svc.approve_and_render_video(**p), p.get("project_name"), p.get("shot_id"), "timeline"
            ),
            "render_shot": lambda p: _with_studio_state(
                svc.render_shot(**p), p.get("project_name"), p.get("shot_id"), None
            ),
            "extract_and_repair_frame": lambda p: _with_studio_state(
                svc.extract_and_repair_frame(**p), p.get("project_name"), p.get("shot_id"), "timeline"
            ),
            "continue_from_repaired_frame": lambda p: _with_studio_state(
                svc.continue_from_repaired_frame(**p), p.get("project_name"), p.get("shot_id"), "timeline"
            ),
            "export_or_compose_story": lambda p: svc.export_or_compose_story(**p),
            "app_get_studio_state": lambda p: svc.get_studio_state(**p),
            "app_get_media_data_url": lambda p: _sync_wrap(svc.get_media_data_url(**p)),
            "app_extract_video_frame": lambda p: _sync_wrap(svc.extract_video_frame_data_url(**p)),
            "app_save_painted_mask": lambda p: _sync_wrap(svc.save_painted_mask(**p)),
        }
        handler = dispatch.get(tool_name)
        if handler is None:
            return JSONResponse({"error": f"Unknown tool: {tool_name}"}, status_code=404)
        try:
            result = await handler(body)
            return JSONResponse({"structuredContent": result})
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def upload_media(request: Request) -> JSONResponse:
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse({"error": "Missing 'file' upload"}, status_code=400)
        project_name = str(form.get("project_name") or "local_uploads").strip() or "local_uploads"
        target = str(form.get("target") or "start_frame").strip()
        filename = Path(getattr(upload, "filename", None) or "upload.bin").name
        safe_proj = "".join(c for c in project_name if c.isalnum() or c in ("-", "_")) or "local_uploads"
        if target == "master_portrait":
            raw_cid = str(form.get("char_id") or "char_custom").strip() or "char_custom"
            safe_cid = "".join(c for c in raw_cid if c.isalnum() or c in ("-", "_")) or "char_custom"
            dest_dir = cfg.resolved_data_dir() / "outputs" / safe_proj / "characters" / safe_cid
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / "master_portrait.png"
        elif target == "ltx_lora":
            dest_dir = cfg.loras_dir / safe_proj
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / filename
        else:
            dest_dir = cfg.resolved_data_dir() / "outputs" / safe_proj / "uploads"
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / filename
        dest_path.write_bytes(await upload.read())
        return JSONResponse({"ok": True, "path": str(dest_path), "target": target})

    async def save_cast_config(request: Request) -> JSONResponse:
        body: dict[str, Any] = await request.json() if await request.body() else {}
        project_name = str(body.get("project_name") or "").strip()
        character = str(body.get("character") or "default").strip()
        video_engine = str(body.get("video_engine") or "ltx23").strip()
        if video_engine not in ("wan22", "ltx23", "ltx25"):
            return JSONResponse({"error": f"Unsupported video_engine: {video_engine}"}, status_code=400)
        ltx_lora = str(body.get("ltx_lora") or body.get("video_lora") or body.get("wan_lora") or "").strip()
        if not project_name:
            return JSONResponse({"error": "Missing project_name"}, status_code=400)
        if ltx_lora:
            try:
                resolved_lora = resolve_safe_path(ltx_lora, cfg, must_exist=True)
            except (ValueError, FileNotFoundError) as exc:
                return JSONResponse({"error": f"LoRA file not found: {exc}"}, status_code=400)
            ok_compat, arch, reason = validate_engine_lora_compatibility(video_engine, resolved_lora)  # type: ignore[arg-type]
            if not ok_compat:
                return JSONResponse({"error": reason, "detected_arch": arch}, status_code=400)
        proj_json = cfg.resolved_data_dir() / "outputs" / project_name / "project.json"
        if not proj_json.exists():
            return JSONResponse({"error": f"project.json not found for {project_name}"}, status_code=404)
        import json as _json
        data = _json.loads(proj_json.read_text(encoding="utf-8"))
        cast_cfg = data.setdefault("ltx_casting", {})
        cast_cfg[character] = {"video_engine": video_engine, "ltx_lora": ltx_lora}
        for ch in data.get("assets", {}).get("characters", []):
            cname = str(ch.get("name") or "")
            cid = str(ch.get("id") or "")
            if character.lower() in (cname.lower(), cid.lower(), "default"):
                casting = ch.setdefault("casting", {})
                nw = casting.setdefault("nairobiwood", {})
                nw["video_engine"] = video_engine
                nw["ltx_lora"] = ltx_lora or None
                if ltx_lora:
                    nw["mode"] = "lora"
                elif casting.get("master_portrait_path"):
                    nw["mode"] = "kontext_portrait"
                else:
                    nw["mode"] = "description_only"
                mp = str(body.get("master_portrait_path") or "").strip()
                if mp:
                    casting["master_portrait_path"] = mp
        from comfy_factory_mcp.studio_bible import stage_bible_into_comfy_project

        stage_bible_into_comfy_project(data, project_name, cfg)
        return JSONResponse({"ok": True, "project_name": project_name, "character": character, "video_engine": video_engine, "ltx_lora": ltx_lora})

    routes = [
        Route("/", index, methods=["GET"]),
        Route("/api/health", health, methods=["GET"]),
        Route("/api/media", media_proxy, methods=["GET"]),
        Route("/api/upload_media", upload_media, methods=["POST"]),
        Route("/api/cast_config", save_cast_config, methods=["POST"]),
        Route("/api/tool/{tool_name}", call_tool_api, methods=["POST"]),
    ]
    return Starlette(routes=routes)


async def _sync_wrap(val: Any) -> Any:
    return val


def ensure_background_studio_server(service: FactoryService) -> str:
    """Start the localhost browser Director Studio on 127.0.0.1:8190 in a daemon thread if idle."""
    global _STUDIO_THREAD
    port = service.settings.studio_http_port
    url = f"http://127.0.0.1:{port}"
    if _STUDIO_THREAD is not None and _STUDIO_THREAD.is_alive():
        return url

    app = create_web_studio_app(service=service)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, name="nairobiwood-studio", daemon=True)
    thread.start()
    _STUDIO_THREAD = thread
    time.sleep(0.15)
    return url


def main() -> None:
    settings = FactorySettings()
    uvicorn.run(
        create_web_studio_app(settings=settings),
        host="127.0.0.1",
        port=settings.studio_http_port,
    )


if __name__ == "__main__":
    main()
