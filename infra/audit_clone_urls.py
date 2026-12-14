#!/usr/bin/env python3
"""Pre-flight: every `git clone` URL in every Dockerfile in the repo must still resolve.

Why this exists
---------------
Nothing local builds the role images, so a broken Dockerfile is only visible in CI - and the
container build spends 20+ minutes before it reaches the clone step. Worse, the builds run with
`cache-from: type=gha`, so a clone layer that was cached from a previous build never executes:
`kijai/ComfyUI-SAM2` was deleted upstream and stayed undetected for days, because three Dockerfiles
kept cloning it from cache. The failure only surfaced when an unrelated edit invalidated the layer
above it. The main wan22 image is still passing that way today - on borrowed time.

This turns a dead URL into a few-second failure at the start of the job instead of a 20-minute one
at the end. It runs as a step in every docker-publish workflow, and locally:

    python3 infra/audit_clone_urls.py            # every Dockerfile in the repo
    python3 infra/audit_clone_urls.py sam2       # only URLs containing 'sam2'

It scans the whole repo, not just `infra/`: `experiments/ltx23-phase0/Dockerfile` is built by its
own publish workflow, and a guard that skipped it would be blind exactly where it is needed.

Exits non-zero if any URL is unreachable.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

INFRA_DIR = Path(__file__).resolve().parent
REPO_ROOT = INFRA_DIR.parent
CLONE_RE = re.compile(r"git clone[^\n]*?(https://[^\s'\"]+?\.git)")
TIMEOUT_SECONDS = 45
SKIP_DIRS = {".git", "venv", ".venv", "node_modules", "__pycache__"}


def dockerfiles() -> list[Path]:
    """Every Dockerfile in the repo, not just under infra/.

    `experiments/ltx23-phase0/Dockerfile` and `infra/Dockerfile.wan22*` are built by publish
    workflows too, so scanning only `infra/Dockerfile` would leave the guard half blind.
    """
    found = []
    for path in REPO_ROOT.rglob("Dockerfile*"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_file():
            found.append(path)
    return sorted(found)


def main(argv: list[str]) -> int:
    needle = argv[1].lower() if len(argv) > 1 else ""
    all_dockerfiles = dockerfiles()
    if not all_dockerfiles:
        print(f"no Dockerfiles found under {REPO_ROOT}", file=sys.stderr)
        return 2

    # url -> the Dockerfiles that clone it
    users: dict[str, list[str]] = {}
    for dockerfile in all_dockerfiles:
        for url in CLONE_RE.findall(dockerfile.read_text(encoding="utf-8")):
            users.setdefault(url, []).append(str(dockerfile.relative_to(REPO_ROOT)))

    targets = {u: f for u, f in users.items() if needle in u.lower()}
    print(f"=== {len(all_dockerfiles)} Dockerfile(s), {len(targets)} clone URL(s) to check ===")
    print()

    dead: list[str] = []
    for url, used_by in sorted(targets.items()):
        try:
            proc = subprocess.run(
                ["git", "ls-remote", url, "HEAD"],
                capture_output=True,
                text=True,
                timeout=TIMEOUT_SECONDS,
            )
            ok = proc.returncode == 0 and "HEAD" in proc.stdout
            detail = proc.stderr.strip().splitlines()[0] if proc.stderr.strip() else "no output"
        except subprocess.TimeoutExpired:
            ok, detail = False, f"timed out after {TIMEOUT_SECONDS}s"
        except FileNotFoundError:
            print("git is not installed; cannot audit clone URLs", file=sys.stderr)
            return 2

        print(f"  {'OK  ' if ok else 'DEAD'} {url}")
        print(f"       cloned by: {', '.join(used_by)}")
        if not ok:
            dead.append(url)
            print(f"       reason   : {detail}")

    print()
    if dead:
        print(f"=== {len(dead)} unreachable clone URL(s) ===")
        for url in dead:
            print(f"  {url}")
        print("\nUpdate the URL (and the node-pack label, which is the cloned directory name).")
        return 1

    print("=== all clone URLs resolve ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
