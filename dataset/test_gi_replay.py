"""File-only checks for gi_replay: the burst manifest's native-size comparisons and the batch frame check."""

import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import gi_replay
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


class RoamTests(unittest.TestCase):
    def roam(self, state, in_world):
        taps = []
        rng = __import__("random").Random(3)
        with patch.object(gi_replay, "Mover"), patch.object(gi_replay, "cam_turn"), patch.object(gi_replay, "cam_pitch"), \
                patch.object(gi_replay.time, "sleep"), patch.object(gi_replay.gi_enter, "raw_shot", return_value=(1, 1, b"")), \
                patch.object(gi_replay, "climbing", return_value=state == "climbing"), patch.object(gi_replay, "revive_page", return_value=False), \
                patch.object(gi_replay, "swimming", return_value=state == "swimming"), \
                patch.object(gi_replay, "lenient_in_world", return_value=(in_world, 3, 40.0)), \
                patch.object(gi_replay.subprocess, "run", side_effect=lambda cmd, **kw: taps.append(cmd[-1])):
            done = gi_replay.navigate_roam("serial", (2688, 1216), rng)
        return done, taps

    def test_climbing_drops_off_the_wall_and_other_screens_are_not_touched(self):
        done, taps = self.roam("climbing", True)   # after every leg, and once more before the frame is captured
        self.assertEqual(done["drops"], done["legs"] + 1)
        self.assertEqual(taps, [f"input tap {int(gi_replay.ATTACK[0] * 2688)} {int(gi_replay.ATTACK[1] * 1216)}"] * (done["legs"] + 1))
        done, taps = self.roam("climbing", False)   # HUD gone: a dialog or a page, never tapped
        self.assertEqual((done["drops"], [t for t in taps if "ATTACK" in t or str(int(gi_replay.ATTACK[0] * 2688)) in t]), (0, []))
        done, _ = self.roam("normal", True)
        self.assertEqual((done["drops"], done["swims"]), (0, 0))

    def test_swimming_heads_back_to_shore(self):
        done, taps = self.roam("swimming", True)   # after every leg, and once more before the frame is captured
        self.assertEqual((done["swims"], done["drops"], taps), (done["legs"] + 1, 0, []))


class ClimbingTests(unittest.TestCase):
    def shot(self, template):
        """A landscape screen whose attack-button box shows the template's cells as a light icon on a dark background."""
        w, h = 1344, 608
        data = bytearray(bytes([60, 80, 100, 255]) * (w * h))
        x0, y0, x1, y1 = (int(v * s) for v, s in zip(gi_replay.ICON_BOX, (w, h, w, h)))
        for y in range(y0, y1):
            for x in range(x0, x1):
                cell = (y - y0) * 24 // (y1 - y0) * 24 + (x - x0) * 24 // (x1 - x0)
                if template >> (575 - cell) & 1:
                    data[(y * w + x) * 4:(y * w + x) * 4 + 3] = bytes([235, 235, 235])
        return w, h, memoryview(bytes(data))

    def test_the_drop_button_is_climbing_and_the_sword_is_not(self):
        self.assertTrue(gi_replay.climbing(self.shot(gi_replay.TPL_DROP)))
        self.assertFalse(gi_replay.climbing(self.shot(gi_replay.TPL_SWORD)))
        self.assertFalse(gi_replay.climbing(self.shot(0)))


class BurstClimbTests(unittest.TestCase):
    def test_burst_climb_cycles_record_stats_and_clamp_swipes(self):
        import types

        cmds = []

        class StopAfterTwoCycles:
            def __init__(self, bur):
                self.bur = bur

            def is_set(self):
                return self.bur.get("climb", {}).get("cycles", 0) >= 2 and self.bur.get("climb", {}).get("drops", 0) >= 1 and len(cmds) >= 6

            def wait(self, _s):
                return self.is_set()

        a = types.SimpleNamespace(
            serial="TESTSERIAL",
            nav_seed=7,
            burst_pan=0.28,
            burst_pitch=0.22,
            burst_pan_s=1.8,
        )
        bur = {}
        stop = StopAfterTwoCycles(bur)
        with patch.object(gi_replay, "Mover") as mock_mover, \
                patch.object(gi_replay.subprocess, "run", side_effect=lambda cmd, **kw: cmds.append(cmd[-1])):
            mock_mover.return_value.__enter__.return_value = None
            mock_mover.return_value.__exit__.return_value = False
            gi_replay.burst_climb(a, None, bur, stop, "burst", "/tmp")

        clb = bur["climb"]
        self.assertEqual(clb["cycles"], 2)
        self.assertGreaterEqual(clb["jumps"], 1)
        self.assertGreaterEqual(clb["drops"], 1)
        self.assertGreaterEqual(clb["sweeps"], 4)
        self.assertGreater(clb["climb_up_s"], 0.0)
        w_, h_ = gi_replay.LAND
        x_lo, x_hi = int(gi_replay.CAM_X[0] * w_), int(gi_replay.CAM_X[1] * w_)
        y_lo, y_hi = int(0.14 * h_), int(0.86 * h_)
        swipes = [c for c in cmds if c.startswith("input swipe ")]
        self.assertEqual(len(swipes), clb["sweeps"])
        for sw in swipes:
            _, _, x0, y0, x1, y1, ms = sw.split()
            x0, y0, x1, y1, ms = int(x0), int(y0), int(x1), int(y1), int(ms)
            self.assertTrue(x_lo <= x0 <= x_hi and x_lo <= x1 <= x_hi, sw)
            self.assertTrue(y_lo <= y0 <= y_hi and y_lo <= y1 <= y_hi, sw)
            self.assertNotEqual(y0, y1, "must include vertical pitch sweep")
            self.assertGreaterEqual(ms, 800)

    def test_burst_climb_cli_validation_and_help(self):
        import subprocess
        import sys

        script = str(Path(gi_replay.__file__).resolve())
        r_help = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True)
        self.assertEqual(r_help.returncode, 0, r_help.stderr)
        self.assertIn("--burst-climb", r_help.stdout)
        self.assertIn("--burst-pitch", r_help.stdout)

        # --burst-climb requires --burst
        r1 = subprocess.run([sys.executable, script, "SERIAL", "--burst-climb"], capture_output=True, text=True)
        self.assertNotEqual(r1.returncode, 0)
        # mutually exclusive with --burst-roam and --burst-combat
        r2 = subprocess.run(
            [sys.executable, script, "SERIAL", "--beauty", "--burst", "5", "--burst-climb", "--burst-roam"],
            capture_output=True, text=True,
        )
        self.assertNotEqual(r2.returncode, 0)
        r3 = subprocess.run(
            [sys.executable, script, "SERIAL", "--beauty", "--burst", "5", "--burst-climb", "--burst-combat"],
            capture_output=True, text=True,
        )
        self.assertNotEqual(r3.returncode, 0)
        # out-of-range --burst-pitch rejected
        r4 = subprocess.run(
            [sys.executable, script, "SERIAL", "--beauty", "--burst", "5", "--burst-climb", "--burst-pitch", "0.9"],
            capture_output=True, text=True,
        )
        self.assertNotEqual(r4.returncode, 0)
