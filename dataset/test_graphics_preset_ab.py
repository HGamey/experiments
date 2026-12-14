"""Unit tests for dataset/graphics_preset_ab.py (pure host, no device)."""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import graphics_preset_ab as gp  # noqa: E402


class TestGraphicsPresetAb(unittest.TestCase):
    def test_detect_dropdown_and_pick_highest_row(self):
        w, h = 1000, 500
        img = np.full((h, w, 4), 210, dtype=np.uint8)
        # 在 x=850 附近画一个 5 行深蓝灰下拉框 (y=190..330, 140px ≈ 5 * 28px)
        img[190:330, 790:910] = [68, 76, 94, 255]
        y_click, info = gp.pick_highest_quality_y((w, h, img.tobytes()))
        self.assertTrue(info["detected"])
        self.assertEqual(info["est_rows"], 5)
        self.assertGreater(y_click, 300)
        self.assertLess(y_click, 330)

    def test_diff_graphics_prefs(self):
        before = {"current_grade": -1, "custom_grades": {"1": 3, "2": 5, "3": 2, "6": 2, "7": 0}}
        after = {"current_grade": 5, "custom_grades": {"1": 3, "2": 5, "3": 3, "6": 3, "7": 1}}
        d = gp.diff_graphics_prefs(before, after)
        self.assertEqual(d["current_grade"], {"before": -1, "after": 5})
        self.assertEqual(set(d["custom_grades_changed"].keys()), {"3", "6", "7"})

    def test_analyze_capture_outputs_metrics_and_crops(self):
        w, h = 640, 360
        y, x = np.mgrid[0:h, 0:w]
        base = np.zeros((h, w, 4), dtype=np.uint8)
        base[..., :3] = ((x + y) % 32 * 8).astype(np.uint8)[..., None]
        base[..., 3] = 255
        hi = base.copy()
        hi[..., :3] = np.clip(base[..., :3].astype(np.int32) + ((((x + y) % 2) * 2 - 1) * 10)[..., None], 0, 255).astype(np.uint8)
        with tempfile.TemporaryDirectory() as d:
            for arm, arr in (("baseline", base), ("max_preset", hi)):
                ad = os.path.join(d, arm)
                os.makedirs(ad)
                with open(os.path.join(ad, f"f100_replay_g_a1_{w}x{h}.raw"), "wb") as f:
                    f.write(arr[::-1].tobytes())
            with open(os.path.join(d, "report.json"), "w", encoding="utf-8") as f:
                json.dump({"prefs_diff": {}, "arms": {"baseline": {}, "max_preset": {}}}, f)
            res = gp.analyze_capture(d)
            self.assertGreater(res["metrics"][f"{w}x{h}/albedo"]["full"]["lap_ratio"], 1.3)
            self.assertTrue(os.path.isfile(res["crops"][f"{w}x{h}/char/albedo"]))


if __name__ == "__main__":
    unittest.main()
