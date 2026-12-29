import io
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from gil_replay.capture import _windows_desktop_capture_source, iter_stream_frames


class CaptureTests(unittest.TestCase):
    def test_windows_desktop_capture_aliases_are_explicit(self) -> None:
        with patch("gil_replay.capture.os.name", "nt"):
            self.assertEqual(_windows_desktop_capture_source("desktop"), "desktop")
            self.assertEqual(_windows_desktop_capture_source("SCREEN:1"), "desktop")
            self.assertIsNone(_windows_desktop_capture_source("recording.mp4"))
        with patch("gil_replay.capture.os.name", "posix"):
            self.assertIsNone(_windows_desktop_capture_source("desktop"))

    def test_decoder_reports_nonzero_exit_on_eof(self) -> None:
        process = Mock(stdout=io.BytesIO())
        process.wait.return_value = 1
        with (
            patch("gil_replay.capture.subprocess.Popen", return_value=process),
            self.assertRaisesRegex(RuntimeError, "status 1"),
        ):
            list(iter_stream_frames("fixture.mkv", width=1, height=1))
        process.wait.assert_called_once_with(timeout=5)
        process.terminate.assert_not_called()

    def test_decoder_close_terminates_and_escalates(self) -> None:
        process = Mock(stdout=io.BytesIO(b"abc"))
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("ffmpeg", 5), -9]
        with patch("gil_replay.capture.subprocess.Popen", return_value=process):
            frames = iter_stream_frames("fixture.mkv", width=1, height=1)
            next(frames)
            frames.close()
        self.assertTrue(process.stdout.closed)
        process.terminate.assert_called_once()
        process.kill.assert_called_once()

    def test_incomplete_frame_preserves_original_error(self) -> None:
        process = Mock(stdout=io.BytesIO(b"ab"))
        process.poll.return_value = 1
        process.wait.return_value = 1
        with (
            patch("gil_replay.capture.subprocess.Popen", return_value=process),
            self.assertRaisesRegex(RuntimeError, "Incomplete frame"),
        ):
            list(iter_stream_frames("fixture.mkv", width=1, height=1))

    def test_stalled_decoder_is_terminated_without_sealing_a_match(self) -> None:
        # Real blocked pipe on Windows and Linux, without network or FFmpeg.
        process = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"], stdout=subprocess.PIPE
        )
        try:
            with (
                patch("gil_replay.capture.subprocess.Popen", return_value=process),
                self.assertRaisesRegex(TimeoutError, "inactivity timeout"),
            ):
                list(iter_stream_frames("fixture.mkv", width=1, height=1, inactivity_timeout=0.2))
            self.assertIsNotNone(process.poll())
            self.assertTrue(process.stdout.closed)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
            process.stdout.close()

    def test_watchdog_accepts_normal_eof(self) -> None:
        process = Mock(stdout=io.BytesIO(b"abc"))
        process.wait.return_value = 0
        with patch("gil_replay.capture.subprocess.Popen", return_value=process):
            frames = list(iter_stream_frames("fixture.mkv", width=1, height=1, inactivity_timeout=1))
        self.assertEqual(len(frames), 1)
        self.assertTrue(process.stdout.closed)

    def test_invalid_decoder_arguments_do_not_start_process(self) -> None:
        with patch("gil_replay.capture.subprocess.Popen") as popen:
            for fps in (0, -1, float("nan"), float("inf")):
                with self.subTest(fps=fps), self.assertRaises(ValueError):
                    list(iter_stream_frames("fixture.mkv", fps=fps))
            popen.assert_not_called()

    def test_legacy_stream_exports_still_point_to_capture_functions(self) -> None:
        from gil_replay import stream

        self.assertIs(stream.iter_stream_frames, iter_stream_frames)
        self.assertIs(stream._windows_desktop_capture_source, _windows_desktop_capture_source)
