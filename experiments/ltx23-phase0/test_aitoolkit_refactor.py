#!/usr/bin/env python3
"""Unit tests for the ostris/ai-toolkit LTX-2.3 Phase 0 refactor."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

PHASE0_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE0_DIR.parents[1]
MCP_SRC = REPO_ROOT / "mcp-server" / "src"
for p in (str(PHASE0_DIR), str(MCP_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from comfy_factory_mcp.ssh_tunnel import validate_remote_scratch_path  # noqa: E402
from run_phase0 import LTX23VastProvider  # noqa: E402
from train_ltx23_lora import (  # noqa: E402
    LTX23TrainRunPodProvider,
    LTX23TrainVastProvider,
    _clear_session_state,
    _load_session_state,
    _save_session_state,
    build_aitoolkit_ltx23_yaml,
    inspect_safetensors_header,
    parse_args,
    parse_resolutions,
    prepare_dataset_stage,
    validate_ltx_num_frames,
)


class TestAIToolkitRefactor(unittest.TestCase):
    def test_build_yaml_ltx23_defaults_and_te_injection(self) -> None:
        yaml_text = build_aitoolkit_ltx23_yaml(
            job_name="leinad_ltx23",
            dataset_path="/dev/shm/factory_scratch/aitoolkit_datasets/run1",
            output_dir="/dev/shm/factory_scratch/active_loras/run1",
            trigger_word="leinad",
            te_name_or_path="/workspace/models/text_encoders/gemma_3_12B_it_fp8_scaled.safetensors",
            steps=1200,
            rank=32,
            alpha=32,
            resolutions=[768, 1024],
            num_frames=1,
            quantize=True,
            low_vram=True,
            do_i2v=False,
            do_audio=False,
        )
        self.assertIn('arch: "ltx2.3"', yaml_text)
        self.assertIn('name_or_path: "Lightricks/LTX-2.3/ltx-2.3-22b-dev.safetensors"', yaml_text)
        self.assertIn('te_name_or_path: "/workspace/models/text_encoders/gemma_3_12B_it_fp8_scaled.safetensors"', yaml_text)
        self.assertIn("quantize: true", yaml_text)
        self.assertIn('qtype: "float8"', yaml_text)
        self.assertIn("low_vram: true", yaml_text)
        self.assertIn("resolution: [768, 1024]", yaml_text)
        self.assertNotIn("audio_loss_multiplier", yaml_text)

    def test_build_yaml_validates_buckets_and_frames(self) -> None:
        with self.assertRaises(ValueError):
            parse_resolutions("768,1000")
        with self.assertRaises(ValueError):
            validate_ltx_num_frames(10)
        self.assertEqual(validate_ltx_num_frames(1), 1)
        self.assertEqual(validate_ltx_num_frames(49), 49)
        self.assertEqual(parse_resolutions("512, 768, 1024"), [512, 768, 1024])

    def test_prepare_dataset_stage_excludes_character_board_and_generates_fallback_txt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "ds"
            stage = root / "stage"
            ds.mkdir()
            (ds / "character_board_leinad.jpg").write_bytes(b"fake-board")
            (ds / "IMG_01.jpg").write_bytes(b"img1")
            (ds / "IMG_01.txt").write_text("leinad, warm window light\n", encoding="utf-8")
            (ds / "IMG_02.png").write_bytes(b"img2")

            info = prepare_dataset_stage(ds, stage, "leinad")
            self.assertEqual(info["count"], 2)
            self.assertEqual(info["image_count"], 2)
            self.assertEqual(info["video_count"], 0)
            self.assertFalse((stage / "character_board_leinad.jpg").exists())
            self.assertEqual((stage / "IMG_01.txt").read_text(encoding="utf-8").strip(), "leinad, warm window light")
            self.assertTrue((stage / "IMG_02.txt").read_text(encoding="utf-8").startswith("leinad,"))

    def test_provider_payloads_bundle_query_and_onstart(self) -> None:
        onstart = LTX23VastProvider._build_onstart_script()
        self.assertIn("/opt/start_ltx23_services.sh", onstart)
        self.assertIn("SKIP_COMFY_BOOTSTRAP", onstart)

        query = LTX23TrainVastProvider.build_bundle_query(min_vram_gb=48, disk_gb=180)
        self.assertEqual(query["cpu_ram"], {"gte": 90000})
        self.assertEqual(query["cuda_max_good"], {"gte": 12.6})
        self.assertEqual(query["inet_down"], {"gte": 500})
        self.assertEqual(query["duration"], {"gte": 21600})

        vast = LTX23TrainVastProvider("dummy-vast-key", disk_gb=180, with_comfy=False, ai_toolkit_auth="secret")
        self.assertEqual(vast.extra_env["SKIP_COMFY_BOOTSTRAP"], "1")
        self.assertEqual(vast.extra_env["AI_TOOLKIT_AUTH"], "secret")

        rp = LTX23TrainRunPodProvider("dummy-rp-key", disk_gb=180, with_comfy=False)
        pod_input = rp.build_pod_input(
            gpu_id="NVIDIA L40S",
            image_name="ghcr.io/dfleston/nairobiwood-ltx23:latest",
            ssh_public_key="ssh-ed25519 AAAA test",
            hf_token="hf_test",
        )
        self.assertEqual(pod_input["ports"], "22/tcp")
        self.assertTrue(pod_input["startSsh"])
        self.assertIn("12.8", pod_input["allowedCudaVersions"])
        env_dict = {e["key"]: e["value"] for e in pod_input["env"]}
        self.assertEqual(env_dict["SKIP_COMFY_BOOTSTRAP"], "1")
        self.assertEqual(env_dict["HF_TOKEN"], "hf_test")

    def test_scratch_paths_satisfy_ssh_tunnel_guard(self) -> None:
        for base in ("/dev/shm/factory_scratch", "/tmp/factory_scratch"):
            for sub in (
                f"{base}/aitoolkit_datasets/",
                f"{base}/aitoolkit_datasets/run_1",
                f"{base}/aitoolkit_jobs/run_1",
                f"{base}/active_loras/run_1",
                f"{base}/active_loras/",
            ):
                normalized = validate_remote_scratch_path(sub)
                self.assertTrue(normalized.startswith(base))

    def test_session_state_roundtrip_and_cli_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "session.json"
            _save_session_state({"pod_id": "12345", "ui_port": 8675}, state_path)
            loaded = _load_session_state(state_path)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["pod_id"], "12345")
            _clear_session_state(state_path)
            self.assertIsNone(_load_session_state(state_path))

        args = parse_args(["--ui-only", "--with-comfy", "--stage-dataset", "--status", "--collect-and-stop"])
        self.assertEqual(args.min_vram, 48)
        self.assertTrue(args.quantize)
        self.assertTrue(args.low_vram)
        self.assertTrue(args.ui_only)
        self.assertTrue(args.with_comfy)
        self.assertTrue(args.stage_dataset)
        self.assertTrue(args.status)
        self.assertTrue(args.collect_and_stop)
        self.assertEqual(args.ui_port, 8675)

        with tempfile.TemporaryDirectory() as tmp:
            sf_path = Path(tmp) / "test.safetensors"
            header_bytes = json.dumps(
                {"diffusion_model.blocks.0.attn1.to_q.lora_A.weight": {"dtype": "BF16", "shape": [32, 32], "data_offsets": [0, 0]}}
            ).encode("utf-8")
            sf_path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes)
            info = inspect_safetensors_header(sf_path)
            self.assertEqual(info["tensor_count"], 1)
            self.assertTrue(info["has_diffusion_model_prefix"])


if __name__ == "__main__":
    unittest.main()
