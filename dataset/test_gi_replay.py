"""File-only checks for the Genshin burst manifest's native-size comparisons."""

import tempfile
import unittest
from pathlib import Path

from gi_replay import native_checks


class NativeChecksTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)

    def files(self, frame, ui_bytes):
        (self.work / f"f{frame:010d}.raw").write_bytes(b"present!")
        (self.work / f"f{frame:010d}_replay_u_a0_1x2.raw").write_bytes(ui_bytes)
        return {
            f"f{frame:010d}_replay_T_a0_1x1.raw": {"bytes": 4, "sha256": "aa"},
            f"f{frame:010d}_replay_t_a0_1x1.raw": {"bytes": 4, "sha256": "aa"},
            f"f{frame:010d}_replay_u_a0_1x2.raw": {"bytes": 8, "sha256": "bb"},
            f"f{frame:010d}_replay_u_a0_2x2.raw": {"bytes": 16, "sha256": "cc"},
        }

    def test_present_sized_ui_and_tone_check(self):
        files = self.files(7, b"present!")
        checked = native_checks(str(self.work), {"frame": 7, "passes": {"tone_check": True}}, files)
        self.assertEqual(checked, {"tone_identical": True, "ui_present_identical": True})

    def test_differences_and_frames_without_tone_check(self):
        files = self.files(8, b"present?")
        files["f0000000008_replay_t_a0_1x1.raw"]["sha256"] = "ab"
        self.assertEqual(native_checks(str(self.work), {"frame": 8, "passes": {"tone_check": True}}, files),
                         {"tone_identical": False, "ui_present_identical": False})
        self.assertEqual(native_checks(str(self.work), {"frame": 8, "passes": {}}, files), {"ui_present_identical": False})


if __name__ == "__main__":
    unittest.main()
