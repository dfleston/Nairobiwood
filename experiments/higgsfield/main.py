"""Higgsfield API (Seedance 2.5) verification entrypoint."""

from __future__ import annotations

import os
from pathlib import Path

import higgsfield_client
from dotenv import load_dotenv


def main() -> None:
    root = Path(__file__).resolve().parent
    load_dotenv(root / ".env.local")
    load_dotenv(root / ".env")

    if not os.getenv("HF_KEY"):
        raise SystemExit(
            "HF_KEY is missing. Add HF_KEY=<key-id>:<key-secret> to .env.local and re-run."
        )

    result = higgsfield_client.subscribe(
        "bytedance/seedance-2.5/text-to-video",
        arguments={
            "prompt": "A cinematic scene at sunset",
            "duration": 5,
            "resolution": "720p",
            "aspect_ratio": "16:9",
        },
    )

    video = result.get("video") or {}
    video_url = video.get("url") or result.get("url")
    if not video_url:
        raise RuntimeError(f"Generation did not return a video URL: {result}")

    print("Generated video URL:", video_url)


if __name__ == "__main__":
    main()
