import io
import json
import unittest
from unittest.mock import patch

import numpy as np

from gil_replay.ollama_probe import MODEL, TOOLS, analyze, validate


def proposal():
    return {
        "phase": "board",
        "event": "stable",
        "frames": dict.fromkeys(TOOLS),
    }


class OllamaProbeTests(unittest.TestCase):
    def test_unknown_is_preserved(self):
        value = proposal()
        self.assertEqual(validate(value, 2), value)

    def test_invalid_indices_rejected(self):
        for index in (-1, 2, True, "1", 1.5):
            with self.subTest(index=index):
                value = proposal()
                value["frames"]["read_hp"] = index
                with self.assertRaises(ValueError):
                    validate(value, 2)

    def test_unknown_tool_rejected(self):
        value = proposal()
        value["frames"]["arbitrary_tool"] = 0
        with self.assertRaises(ValueError):
            validate(value, 2)

    @patch("gil_replay.ollama_probe.urlopen")
    def test_requests_are_mapped_to_original_timestamps(self, urlopen):
        value = proposal()
        value["frames"]["read_hp"] = 1
        urlopen.return_value = io.BytesIO(json.dumps({
            "message": {"content": json.dumps(value)},
            "done_reason": "stop",
        }).encode())
        frame = np.zeros((16, 32, 3), dtype=np.uint8)
        result = analyze([(250, frame), (750, frame)])
        self.assertEqual(result["model"], MODEL)
        self.assertEqual(result["tool_requests"], [{"tool": "read_hp", "at_ms": 750}])
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(len(payload["messages"][0]["images"]), 2)
        self.assertEqual(payload["options"]["num_ctx"], 4096)


if __name__ == "__main__":
    unittest.main()
