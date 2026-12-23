"""Exercise the media check on CPU without installing the generation packages."""
import io
import subprocess
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from environment import check


class PreflightTest(unittest.TestCase):
    def run_media(self, encoders):
        def fake_run(args, **kwargs):
            if args[0] == "ffprobe":
                self.assertEqual(args[1:], ["-version"])
                return subprocess.CompletedProcess(args, 0, "ffprobe version 6", "")
            self.assertEqual(args, ["ffmpeg", "-hide_banner", "-encoders"])
            return subprocess.CompletedProcess(args, 0, encoders, "")

        output = io.StringIO()
        with patch.object(check.sys, "argv", ["check.py", "--media-only"]), \
                patch.object(check.shutil, "which", side_effect=lambda name: name), \
                patch.object(check.subprocess, "run", side_effect=fake_run), \
                redirect_stdout(output):
            check.main()
        return output.getvalue()

    def test_media_only(self):
        output = self.run_media("Encoders:\n V....D libx264  H.264\n A..... aac  AAC\n")
        self.assertIn("libx264 and aac", output)

    def test_similar_encoders_do_not_count(self):
        with self.assertRaisesRegex(SystemExit, "libx264, aac"):
            self.run_media(" V....D libx264rgb  libx264 RGB\n A..... libfdk_aac  aac audio\n")

    def test_missing_executable(self):
        with patch.object(check.shutil, "which", return_value=None), \
                self.assertRaisesRegex(SystemExit, "Missing ffprobe"):
            check.media()

    def test_broken_installation(self):
        failure = subprocess.CompletedProcess([], 1, "", "Missing shared library")
        with patch.object(check.shutil, "which", return_value="ffprobe"), \
                patch.object(check.subprocess, "run", return_value=failure), \
                self.assertRaisesRegex(SystemExit, "Missing shared library"):
            check.media()


if __name__ == "__main__":
    unittest.main()
