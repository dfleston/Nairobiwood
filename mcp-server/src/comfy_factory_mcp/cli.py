"""CLI entrypoints for RunPod lifecycle and launching the browser Director Studio."""

from __future__ import annotations

import argparse
import asyncio
import json

import uvicorn

from comfy_factory_mcp.character_sync import sync_characters
from comfy_factory_mcp.cloud_providers import load_active_factory_state
from comfy_factory_mcp.config import FactorySettings
from comfy_factory_mcp.service import FactoryService
from comfy_factory_mcp.web_studio import create_web_studio_app


async def _cmd_up(args: argparse.Namespace) -> None:
    svc = FactoryService(FactorySettings())
    result = await svc.factory_up(
        gpu_filter=args.gpu_filter,
        max_price_hr=args.max_price_hr,
        bootstrap_models=not args.no_bootstrap_models,
        provider=args.provider,
        engine=args.engine,
        role=args.role,
    )
    print(json.dumps(result, indent=2))


async def _cmd_down(args: argparse.Namespace) -> None:
    svc = FactoryService(FactorySettings())
    result = await svc.factory_down(confirm=args.confirm)
    print(json.dumps(result, indent=2))


async def _cmd_pause() -> None:
    svc = FactoryService(FactorySettings())
    print(json.dumps(await svc.factory_pause(), indent=2))


async def _cmd_resume() -> None:
    svc = FactoryService(FactorySettings())
    print(json.dumps(await svc.factory_resume(), indent=2))


async def _cmd_attach() -> None:
    svc = FactoryService(FactorySettings())
    result = await svc.factory_attach()
    print(json.dumps(result, indent=2))


async def _cmd_init(args: argparse.Namespace) -> None:
    svc = FactoryService(FactorySettings())
    result = await svc.factory_init(
        shorthand=args.shorthand,
        topology=args.topology,
        mode=args.mode,
        objective=args.objective,
        project_name=args.project,
        character_id=args.character,
        trigger_word=args.trigger,
        duration_sec=args.duration,
        confirm=args.confirm,
        provider=args.provider,
    )
    print(json.dumps(result, indent=2))


async def _cmd_character_sheet(args: argparse.Namespace) -> None:
    svc = FactoryService(FactorySettings())
    result = await svc.build_character_sheet(
        project_name=args.project,
        char_id=args.char_id,
        layout=args.layout,
        seed=args.seed,
        dry_run=args.dry_run,
        extra_notes=args.notes or "",
    )
    print(json.dumps(result, indent=2))


def _cmd_sync_characters(args: argparse.Namespace) -> None:
    """`character-sync` sets the cast up; `character-scan` also sweeps the folders for photos."""
    result = sync_characters(
        FactorySettings(),
        args.project,
        char_id=args.char_id,
        scan=args.command == "character-scan",
    )
    print(json.dumps(result.to_dict(), indent=2))


async def _cmd_prep_videos(args: argparse.Namespace) -> None:
    svc = FactoryService(FactorySettings())
    result = await svc.prepare_training_videos(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        character_name=args.character,
        trigger_word=args.trigger,
        split_on_scene_cuts=args.split_on_scene_cuts,
        caption_template=args.caption_template,
        write_aitoolkit_config=args.write_aitoolkit_config,
    )
    print(json.dumps(result, indent=2))


def _cmd_status() -> None:
    settings = FactorySettings()
    state = load_active_factory_state(settings)
    if state is None:
        print(json.dumps({"active": False}))
    else:
        print(state.model_dump_json(indent=2))


def build_parser() -> argparse.ArgumentParser:
    """Build the operator CLI parser.

    Kept separate from main() so tests can assert the surface - notably which roles and engines
    `up` accepts - without provisioning anything.
    """
    parser = argparse.ArgumentParser(prog="nairobiwood-cli")
    sub = parser.add_subparsers(dest="command", required=True)

    p_up = sub.add_parser("up", help="Provision RunPod or Vast.ai GPU instance, bootstrap over SSH, and open tunnel")
    p_up.add_argument("--provider", choices=["runpod", "vastai"], default=None)
    p_up.add_argument("--engine", choices=["ltx23", "ltx25", "wan22"], default="ltx23", help="Video engine container to boot (default: ltx23)")
    p_up.add_argument(
        "--role",
        default=None,
        help="Provision this worker role by name (flux3, keyframes, post, video-ltx23, "
        "video-ltx25, video-wan22); overrides --engine. Without it the role is derived "
        "from --engine, which only covers the video roles.",
    )
    p_up.add_argument("--gpu-filter", default="L40S|RTX 6000Ada|RTX 6000 Ada|L40|A100")
    p_up.add_argument("--max-price-hr", type=float, default=1.69)
    p_up.add_argument(
        "--no-bootstrap-models",
        action="store_true",
        help="Skip background model download during pod boot",
    )

    p_down = sub.add_parser("down", help="TERMINATE the active GPU pod/instance (destructive; needs --confirm)")
    p_down.add_argument("--confirm", action="store_true", help="Required: acknowledge the pod will be destroyed")
    sub.add_parser("pause", help="Stop the pod (billing stops; pod + volume kept)")
    sub.add_parser("resume", help="Resume a paused pod and reopen the SSH tunnel")
    sub.add_parser("attach", help="Re-attach to an active pod (reopen SSH tunnel, report ComfyUI)")
    sub.add_parser("status", help="Show active factory status")
    sub.add_parser("studio", help="Launch Director Studio web server on 127.0.0.1:8190")

    p_init = sub.add_parser("init", help="Run the 4-step Session Boot Wizard and pre-flight validation")
    p_init.add_argument("--shorthand", default=None)
    p_init.add_argument("--topology", default=None)
    p_init.add_argument("--mode", default=None)
    p_init.add_argument("--objective", default=None)
    p_init.add_argument("--project", default=None)
    p_init.add_argument("--character", default=None)
    p_init.add_argument("--trigger", default=None)
    p_init.add_argument("--duration", type=float, default=None)
    p_init.add_argument("--provider", choices=["runpod", "vastai"], default=None)
    p_init.add_argument("--confirm", action="store_true")

    p_prep = sub.add_parser("prep-videos", help="Slice raw .mp4 videos into native-FPS 8n+1 training clips")
    p_prep.add_argument("source_dir")
    p_prep.add_argument("--output-dir", default=None)
    p_prep.add_argument("--character", default=None)
    p_prep.add_argument("--trigger", default=None)
    p_prep.add_argument("--split-on-scene-cuts", action="store_true")
    p_prep.add_argument(
        "--caption-template",
        choices=["none", "ltx23_av", "flux_dev", "wan22_low_noise"],
        default="none",
    )
    p_prep.add_argument("--write-aitoolkit-config", action="store_true")

    p_sheet = sub.add_parser(
        "character-sheet",
        help="Compile and render a character's reference sheet (FLUX.3 Image Klein, multi-reference)",
    )
    p_sheet.add_argument("--project", required=True, help="Project name (outputs/<project>/)")
    p_sheet.add_argument("--char-id", required=True, help="Character id (characters/<char_id>/)")
    p_sheet.add_argument("--layout", default="standard", choices=["standard", "headshot"])
    p_sheet.add_argument("--seed", type=int, default=42)
    p_sheet.add_argument("--notes", default=None, help="Extra prompt guidance appended to the sheet caption")
    p_sheet.add_argument(
        "--dry-run",
        action="store_true",
        help="Compile the prompt and plan and print it, without touching a pod",
    )

    # Two commands rather than one flag: setting the cast up must never rewrite a reference list, and
    # re-scanning after new photos is a different, deliberate act.
    for command_name, command_help in (
        (
            "character-sync",
            "Create the cast's reference folders + character.json sidecars from the project bible",
        ),
        (
            "character-scan",
            "Sweep the cast folders for photos and write them into each character.json",
        ),
    ):
        p_sync = sub.add_parser(command_name, help=command_help)
        p_sync.add_argument("--project", required=True, help="Project name (outputs/<project>/)")
        p_sync.add_argument(
            "--char-id", default=None, help="Only this character (default: the whole cast)"
        )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "up":
        asyncio.run(_cmd_up(args))
    elif args.command == "down":
        asyncio.run(_cmd_down(args))
    elif args.command == "pause":
        asyncio.run(_cmd_pause())
    elif args.command == "resume":
        asyncio.run(_cmd_resume())
    elif args.command == "attach":
        asyncio.run(_cmd_attach())
    elif args.command == "status":
        _cmd_status()
    elif args.command == "init":
        asyncio.run(_cmd_init(args))
    elif args.command == "prep-videos":
        asyncio.run(_cmd_prep_videos(args))
    elif args.command == "character-sheet":
        asyncio.run(_cmd_character_sheet(args))
    elif args.command in {"character-sync", "character-scan"}:
        _cmd_sync_characters(args)
    elif args.command == "studio":
        settings = FactorySettings()
        uvicorn.run(
            create_web_studio_app(settings=settings),
            host="127.0.0.1",
            port=settings.studio_http_port,
        )


if __name__ == "__main__":
    main()
