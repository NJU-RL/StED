from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import yaml

from sted_robotwin.data_types import Observation
from sted_robotwin.policies.websocket_policy import WebsocketVLAProposalGenerator


ROOT = Path(__file__).resolve().parents[1]


class RecordingClient:
    def __init__(self) -> None:
        self.requests: list[dict] = []

    def predict_action(self, payload: dict) -> dict:
        self.requests.append(payload)
        return {"actions": np.zeros((1, 50, 14), dtype=np.float32)}


class EvaluationSeedTests(unittest.TestCase):
    def setUp(self) -> None:
        self.observation = Observation(
            images={"head_camera": np.zeros((8, 8, 3), dtype=np.uint8)},
            language="pick up the object",
            proprio=np.zeros(14, dtype=np.float32),
            step_index=0,
        )

    def request(self, inference_seed: int) -> dict:
        generator = object.__new__(WebsocketVLAProposalGenerator)
        generator.request_kwargs = {
            "sampling_mode": "sequential",
            "sampling_seed_from_observation": True,
            "inference_seed": inference_seed,
        }
        generator.batch_size = 1
        generator.deduplicate_candidates = False
        generator._request_count = 0
        generator.client = RecordingClient()
        candidates = generator.propose(self.observation, num_samples=1)
        self.assertEqual(candidates[0].actions.shape, (50, 14))
        self.assertEqual(generator.request_kwargs["inference_seed"], inference_seed)
        return generator.client.requests[0]

    def test_repeat_is_deterministic(self) -> None:
        self.assertEqual(self.request(42)["sampling_seed"], self.request(42)["sampling_seed"])

    def test_inference_repeat_changes_sampling_seed(self) -> None:
        first, second = self.request(0), self.request(42)
        self.assertNotEqual(first["sampling_seed"], second["sampling_seed"])
        self.assertNotIn("inference_seed", second)

    def test_zero_preserves_existing_sampling_seed(self) -> None:
        digest = hashlib.sha256(self.observation.language.encode())
        digest.update(str(self.observation.step_index).encode())
        digest.update(self.observation.proprio.tobytes())
        for image in self.observation.image_list():
            digest.update(image.tobytes())
        expected = int.from_bytes(digest.digest()[:4], "little")
        self.assertEqual(self.request(0)["sampling_seed"], expected)

    def test_configuration_keeps_scenes_fixed_across_repeats(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            configs = []
            for inference_seed in (0, 42):
                directory = Path(temporary) / str(inference_seed)
                subprocess.run(
                    [sys.executable, str(ROOT / "pi05_lerobot/scripts/make_act_config.py"),
                     "--task", "handover_mic", "--output-dir", str(directory),
                     "--summary-dir", str(directory / "results"),
                     "--seed-offset", "0", "--inference-seed", str(inference_seed)],
                    check=True, capture_output=True, text=True,
                )
                config = yaml.safe_load((directory / "pi05_lerobot_handover_mic.yaml").read_text())
                self.assertEqual(config["env"]["seed"], 0)
                self.assertEqual(config["eval"]["seed_offset"], 0)
                self.assertEqual(config["proposal"]["request_kwargs"]["inference_seed"], inference_seed)
                self.assertEqual(config["candidate"]["num_candidates"], 1)
                configs.append(config)
            self.assertEqual(configs[0]["env"], configs[1]["env"])


if __name__ == "__main__":
    unittest.main()
