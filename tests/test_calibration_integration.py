"""Exercise calibration propagation through the real benchmark and auto layers."""
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from gil_replay.analysis import StreamFrameAnalyzer
from gil_replay.calibration import load_calibration_profiles
from gil_replay.cli import main
from gil_replay.detail_panels import PanelAnchor, PanelSpec
from gil_replay.ledger import LedgerWriter
from gil_replay.observation_profile import ObservationProfile


class CalibrationIntegrationTests(unittest.TestCase):
    def test_benchmark_forwards_all_profiles_to_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pixels = np.random.default_rng(7).integers(0, 256, (21, 21, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(root / "crop.png")
            configs = {
                "item": {"schema_version": 1, "zones": [{"side": "player", "slot": 0,
                    "required_active_slot": 0, "kind": "status", "key": "shield",
                    "box": [10, 10, 21, 21], "occupied": "crop.png"}]},
                "observation": {"schema": "gil.observation-calibration.v1", "panels": [], "zones": []},
                "aura": {"schema": "gil.aura-calibration.v1", "strips": [{"side": "player",
                    "slot": 0, "active": True, "complete": True, "expected_positions": 1,
                    "positions": [{"center": [100, 100], "empty": ["crop.png"]}]}]},
                "combat": {"schema": "gil.combat-calibration.v1", "cues": [{"id": "hit",
                    "kind": "damage_number", "value": 2, "box": [200, 100, 21, 21],
                    "image": "crop.png"}]},
            }
            paths = {}
            for name, data in configs.items():
                paths[name] = root / f"{name}.json"
                paths[name].write_text(json.dumps(data), encoding="utf8")
            source = root / "source.mkv"
            source.write_bytes(b"synthetic")
            annotations = root / "annotations.json"
            annotations.write_text(json.dumps({"schema_version": 1, "fixtures": [{"id": "one",
                "source": {"file": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()},
                "expected": {"round_count": 0, "scored_observation_kinds": ["field"]}}]}), encoding="utf8")
            catalog = Path(__file__).resolve().parents[1] / "catalog" / "example.catalog.json"
            writer = LedgerWriter({"schema_version": 4, "match_id": "test", "players": [{"id": "player"}]})

            def stream(source, output, **kwargs):
                self.assertEqual(kwargs["item_zones"][0].key, "shield")
                self.assertIsInstance(kwargs["observation_profile"], ObservationProfile)
                self.assertIn(("player", 0, True), kwargs["aura_profiles"])
                self.assertEqual(kwargs["combat_cues"][0].id, "hit")
                bundle = output / "match.gil.json"
                bundle.write_text(json.dumps(writer.bundle()), encoding="utf8")
                return {"matches": [str(bundle)]}

            args = ["benchmark", str(annotations), "--sources", str(root), "--catalog", str(catalog),
                    "--out", str(root / "run")]
            for name, path in paths.items():
                args.extend([f"--{name}-profile", str(path)])
            with (patch("gil_replay.auto.run_stream_logger", side_effect=stream) as logger,
                  contextlib.redirect_stdout(io.StringIO())):
                self.assertEqual(main(args), 0)
            logger.assert_called_once()
            report = json.loads((root / "run" / "report.json").read_text(encoding="utf8"))
            profiles = load_calibration_profiles(**paths)
            self.assertIsNotNone(profiles)
            self.assertEqual(report["inputs"]["calibration_sha256"], profiles.fingerprint())
            Image.fromarray(255 - pixels).save(root / "crop.png")
            self.assertNotEqual(report["inputs"]["calibration_sha256"],
                                load_calibration_profiles(**paths).fingerprint())

    def test_obscured_panel_keeps_catalog_matcher(self):
        frame = np.zeros((360, 772, 3), dtype=np.uint8)
        rng = np.random.default_rng(11)
        anchors = []
        for x in (10, 40):
            crop = rng.integers(0, 256, (20, 20, 3), dtype=np.uint8)
            frame[10:30, x:x+20] = crop
            anchors.append(PanelAnchor((x, 10, 20, 20), crop))
        spec = PanelSpec("support", tuple(anchors), art_box=(100, 100, 40, 60))
        analyzer = StreamFrameAnalyzer(observation_profile=ObservationProfile((spec,), {}))
        matcher = Mock()
        matcher.match.return_value = SimpleNamespace(entity_id="100")
        analyzer.visual_matcher = matcher
        # The synthetic image is already in reference coordinates.
        with patch("gil_replay.analysis.normalize_viewport", return_value=frame):
            analysis = analyzer.analyze(0, frame)
        self.assertIsNotNone(analysis.extended.panel)
        self.assertEqual(analysis.extended.panel.card_id, "100")
        matcher.match.assert_called_once()
