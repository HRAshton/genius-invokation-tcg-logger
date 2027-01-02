import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import numpy as np

from gil_replay.ollama_probe import MODEL, TOOLS, analyze, route_requests, validate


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

    def test_phase_guard_preserves_raw_proposal(self):
        value = proposal()
        value["phase"] = "starting_hand"
        value["frames"] = dict.fromkeys(TOOLS, 0)
        self.assertEqual(route_requests(value, [100]), [{"tool": "identify_card", "at_ms": 100}])
        self.assertEqual(value["frames"]["read_hp"], 0)
        value["phase"] = "menu"
        self.assertEqual(route_requests(value, [100]), [])
        value["phase"] = "board"
        self.assertEqual(len(route_requests(value, [100])), len(TOOLS) - 1)
        value["event"] = "card_presentation"
        self.assertEqual(len(route_requests(value, [100])), len(TOOLS))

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

    @patch("gil_replay.ollama_probe.urlopen")
    def test_retries_server_error_once(self, urlopen):
        response = io.BytesIO(json.dumps({"message": {"content": json.dumps(proposal())}}).encode())
        urlopen.side_effect = [HTTPError("http://localhost", 500, "error", {}, None), response]
        frame = np.zeros((16, 32, 3), dtype=np.uint8)
        self.assertEqual(analyze([(0, frame)])["proposal"], proposal())
        self.assertEqual(urlopen.call_count, 2)


if __name__ == "__main__":
    unittest.main()
