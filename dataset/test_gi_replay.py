"""File-only checks for gi_replay: the burst manifest's native-size comparisons and the batch frame check."""

import tempfile
import unittest
from pathlib import Path

from gi_replay import batch_frame_means, native_checks, revive_page, segment_frame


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


class BatchFrameMeansTests(unittest.TestCase):
    def test_tone_check_segment_has_the_game_sized_tier_too(self):
        with tempfile.TemporaryDirectory() as work:
            sizes = {"0000000001": [(16, 8), (24, 12), (32, 16)], "0000000002": [(16, 8), (32, 16)]}
            for frame, tiers in sizes.items():
                for w, h in tiers:
                    for key in ("t_a0", "l_a0", "g_a1", "g_a3"):
                        Path(work, f"f{frame}_replay_{key}_{w}x{h}.raw").write_bytes(bytes([90, 90, 90, 255]) * w * h)
            Path(work, "f0000000001_replay_T_a0_24x12.raw").write_bytes(bytes(24 * 12 * 4))
            records = [{"label": "b0", "frame": "0000000001", "tone_check": True},
                       {"label": "b1", "frame": "0000000002"}]
            steps = []
            self.assertTrue(batch_frame_means(records, {"b0", "b1"}, work, [8, 16], steps.append), steps)
            self.assertEqual(records[1]["rgb_mean"], {"16x8": 90.0, "32x16": 90.0})
            self.assertNotIn("rgb_mean", records[0])
            Path(work, "f0000000002_replay_t_a0_24x12.raw").write_bytes(bytes(24 * 12 * 4))   # a data frame with a stray tier
            self.assertFalse(batch_frame_means(records, {"b0", "b1"}, work, [8, 16], steps.append))


class SegmentFrameTests(unittest.TestCase):
    def test_single_frame_segment(self):
        names = ["session.json", "f0000000040_replay_t_a0_32x16.raw", "f0000000040.raw", "replay.json", "summary.json",
                 "index.csv"]
        self.assertEqual(segment_frame(names), ("0000000040", "replay.json", ["f0000000040_replay_t_a0_32x16.raw"],
                                                ["0000000040"]))

    def test_two_frame_segment_keeps_the_second(self):
        names = ["summary.json", "index.csv", "f0000000040.replay.json", "f0000000041.replay.json"] + [
            f"f00000000{n}_replay_{k}_32x16.raw" for n in (40, 41) for k in ("t_a0", "g_a3")]
        self.assertEqual(segment_frame(names), ("0000000041", "f0000000041.replay.json",
                                                ["f0000000041_replay_g_a3_32x16.raw", "f0000000041_replay_t_a0_32x16.raw"],
                                                ["0000000040", "0000000041"]))

    def test_unfinished_or_empty_segment(self):
        self.assertIsNone(segment_frame(["f0000000040_replay_t_a0_32x16.raw", "f0000000040.replay.json"]))
        self.assertIsNone(segment_frame(["summary.json", "replay.json"]))


class RevivePageTests(unittest.TestCase):
    def shot(self, revive):
        w, h = 200, 100
        data = bytearray(bytes([40, 120, 50, 255]) * (w * h))   # grass
        for y in range(h):
            for x in range(w):
                red = 0.28 <= x / w <= 0.72 and 0.25 <= y / h <= 0.70
                button = 0.40 <= x / w <= 0.60 and 0.86 <= y / h <= 0.93
                if revive and (red or button):
                    data[(y * w + x) * 4:(y * w + x) * 4 + 3] = bytes([90, 20, 25] if red else [236, 229, 216])
        return w, h, memoryview(bytes(data))

    def test_revive_page_is_recognised_and_the_world_is_not(self):
        self.assertTrue(revive_page(self.shot(True)))
        self.assertFalse(revive_page(self.shot(False)))
