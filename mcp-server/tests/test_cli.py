"""Guard the operator CLI surface.

The CLI is the documented way to drive the factory by hand; the MCP tools are not always
available. `up` accepted only `--engine`, which covers the video roles, so a worker role like
`flux3` could not be provisioned from the CLI at all - and its engine list had drifted from what
the service accepts (`ltx25` was missing). Both are pinned here.
"""

from __future__ import annotations

import pytest

from comfy_factory_mcp import cli
from comfy_factory_mcp import worker_roles as wr


def test_up_can_provision_a_worker_role_by_name() -> None:
    """`up --role` must exist: without it the CLI cannot boot flux3, keyframes or post."""
    args = cli.build_parser().parse_args(["up", "--role", "flux3"])
    assert args.command == "up"
    assert args.role == "flux3"


def test_up_role_flag_is_optional() -> None:
    args = cli.build_parser().parse_args(["up"])
    assert args.role is None


def test_up_accepts_every_role_the_registry_defines() -> None:
    """Adding a role must not require touching the CLI, or the new role is CLI-unreachable."""
    parser = cli.build_parser()
    for role in sorted(wr.load_all_roles()):
        assert parser.parse_args(["up", "--role", role]).role == role


def test_up_engine_choices_match_what_the_service_accepts() -> None:
    """The engine list had drifted from the service's own; keep them in step."""
    parser = cli.build_parser()
    for engine in sorted(wr.VALID_ENGINES):
        assert parser.parse_args(["up", "--engine", engine]).engine == engine
    with pytest.raises(SystemExit):
        parser.parse_args(["up", "--engine", "not-an-engine"])


def test_character_sync_and_scan_are_separate_commands() -> None:
    """Setup and re-scanning are separate acts, so setup can never rewrite a reference list."""
    parser = cli.build_parser()

    setup = parser.parse_args(["character-sync", "--project", "proj"])
    assert setup.command == "character-sync"
    assert setup.char_id is None

    scan = parser.parse_args(["character-scan", "--project", "proj", "--char-id", "char_a"])
    assert scan.command == "character-scan"
    assert scan.char_id == "char_a"

    for name in ("character-sync", "character-scan"):
        with pytest.raises(SystemExit):
            parser.parse_args([name])  # --project is required
