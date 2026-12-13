#!/usr/bin/env python3
"""Interactive initiator for Nairobiwood Dual-Mode Studio (Director UX + AI-Toolkit Training)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PHASE0_DIR = Path(__file__).resolve().parent
VENV_PY = PHASE0_DIR.parents[1] / "mcp-server" / ".venv" / "bin" / "python"
TRAIN_SCRIPT = PHASE0_DIR / "train_ltx23_lora.py"


def _ask(prompt: str, options: list[tuple[str, str]], default: int = 1) -> str:
    print(f"\n{prompt}")
    for idx, (key, desc) in enumerate(options, start=1):
        marker = " (default)" if idx == default else ""
        print(f"  [{idx}] {key:<12} - {desc}{marker}")
    while True:
        raw = input(f"Select [1-{len(options)}] (Enter={default}): ").strip()
        if not raw:
            return options[default - 1][0]
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1][0]
        print("Invalid selection, try again.")


def main() -> int:
    print("=== Nairobiwood Studio Initiator ===")

    arch_mode = _ask(
        "1. Select Architecture Mode:",
        [
            ("mixed", "Local lightweight container (Web UIs + Python dispatcher) + remote GPU"),
            ("cloud", "Fully cloud-based (Web UIs + GPU on remote Pod via SSH tunnel)"),
        ],
        default=1,
    )

    provider = _ask(
        "2. Select Cloud Provider:",
        [
            ("vastai", "Vast.ai (lowest $/hr for L40S / RTX 6000 Ada)"),
            ("runpod", "Runpod (Pods & Serverless endpoints)"),
        ],
        default=1,
    )

    cloud_mode = _ask(
        "3. Select Cloud Execution Mode:",
        [
            ("pod", "Interactive GPU Pod session (keep warm while directing/training)"),
            ("batch", "Ephemeral batch (compress & upload -> train -> collect & stop)"),
            ("serverless", "Serverless API (bursty Director UX keyframes/renders, Runpod)"),
        ],
        default=1 if arch_mode == "cloud" else 2,
    )

    py_bin = str(VENV_PY) if VENV_PY.exists() else sys.executable

    print("\n--- Configuration Summary ---")
    print(f"  Architecture : {arch_mode}")
    print(f"  Provider     : {provider}")
    print(f"  Cloud Mode   : {cloud_mode}")

    if arch_mode == "cloud" and cloud_mode == "pod":
        cmd = [
            py_bin,
            str(TRAIN_SCRIPT),
            "--provider",
            provider,
            "--ui-only",
            "--image",
            "ostris/aitoolkit:latest",
        ]
    elif cloud_mode == "batch":
        cmd = [
            py_bin,
            str(TRAIN_SCRIPT),
            "--provider",
            provider,
        ]
    elif cloud_mode == "serverless":
        print("\nServerless mode is designed for bursty Director UX calls (Runpod Serverless).")
        print("Use `factory_up` / Runpod Serverless endpoint in Nairobiwood Director Studio.")
        return 0
    else:
        print("\nMixed + Pod mode:")
        print("  1. Start local lightweight UX container (AI-Toolkit UI :8675 + Director UX).")
        print("  2. When ready to train/render, dispatch compressed bundle to remote GPU:")
        cmd = [py_bin, str(TRAIN_SCRIPT), "--provider", provider, "--stage-dataset"]

    print(f"\nCommand:\n  {' '.join(cmd)}")
    confirm = input("\nLaunch now? [y/N]: ").strip().lower()
    if confirm in {"y", "yes"}:
        return subprocess.call(cmd)
    print("Aborted. Run the command above when ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
