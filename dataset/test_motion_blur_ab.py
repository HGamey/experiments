#!/usr/bin/env python3
"""Unit tests for dataset/motion_blur_ab.py."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import motion_blur_ab as mba  # noqa: E402


class TestMotionBlurAB(unittest.TestCase):
    def _make_prefs_xml(self, mb_bool, entry11_idx, custom11_val):
        gd = {
            "motionBlur": mb_bool,
            "globalPerfSettingVersion": 2,
            "graphicsData": json.dumps({
                "currentVolatielGrade": -1,
                "volatileVersion": "CNRELAndroid7.3.0",
                "customVolatileGrades": [{"key": 1, "value": 3}, {"key": 11, "value": custom11_val}],
            }),
            "globalPerfData": json.dumps({
                "saveItems": [{"entryType": 18, "index": 4}, {"entryType": 11, "index": entry11_idx}],
            }),
        }
        return f'<map><string name="GENERAL_DATA">{urllib.parse.quote(json.dumps(gd))}</string></map>'

    def test_parse_and_diff_motion_blur_prefs(self):
        before = mba.parse_motion_blur_prefs(self._make_prefs_xml(True, 3, 4))
        after = mba.parse_motion_blur_prefs(self._make_prefs_xml(True, 0, 1))
        self.assertEqual(before["custom_grades"][11], 4)
        self.assertEqual(after["custom_grades"][11], 1)
        diff = mba.diff_motion_blur_prefs(before, after)
        self.assertEqual(diff["motionBlur"], {"before": True, "after": True})
        self.assertEqual(diff["global_perf_items_changed"], {"11": {"before": 3, "after": 0}})
        self.assertEqual(diff["custom_grades_changed"], {"11": {"before": 4, "after": 1}})

    def test_analyze_run_detects_blur_and_halfres_bindings(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "run"
            dst = Path(tmp) / "out"
            w, h = 64, 540
            # Build sharp checkerboard pattern (stored bottom-first RGBA8)
            yy, xx = np.indices((h, w))
            sharp_gray = (((xx // 2 + yy // 2) % 2) * 200 + 20).astype(np.uint8)
            sharp_rgba = np.dstack([sharp_gray, sharp_gray, sharp_gray, np.full((h, w), 255, np.uint8)])
            # Blurry tonemapped: uniform gray (lap var == 0)
            blur_rgba = np.full((h, w, 4), 120, dtype=np.uint8)
            # Zero MV A2R10G10B10_UNORM (gi_mv_check zero point = 509)
            mv_words = np.full((h, w), (509 << 20) | (509 << 10), dtype="<u4")

            for arm, tm_img, has_mb in (("blur_on", blur_rgba, True), ("blur_off", sharp_rgba, False)):
                bdir = src / arm / "burst"
                bdir.mkdir(parents=True)
                f_alb = f"f0000000100_replay_g_a1_{w}x{h}.raw"
                f_tm = f"f0000000100_replay_t_a0_{w}x{h}.raw"
                f_mv = f"f0000000100_replay_v_a0_{w}x{h}.raw"
                (bdir / f_alb).write_bytes(sharp_rgba[::-1].tobytes())
                (bdir / f_tm).write_bytes(tm_img[::-1].tobytes())
                (bdir / f_mv).write_bytes(mv_words[::-1].tobytes())
                tm_reads = [{"binding": 0, "w": w, "h": h, "kind": "tier", "fmt": 122}]
                post_ops = ["01933370ebd5d55a:535x242"]
                if has_mb:
                    tm_reads.append({"binding": 1, "w": 1070, "h": 484, "kind": "other", "fmt": 122})
                    tm_reads.append({"binding": 2, "w": 1070, "h": 484, "kind": "other", "fmt": 9})
                    post_ops.insert(0, "fd73b99ccf776147:1070x484")
                rj = {
                    "frame": 100,
                    "engine_dt_s": 0.016,
                    "files": [f_alb, f_tm, f_mv],
                    "passes": {"post": {"ops": post_ops}},
                    "reads": [{"height": 540, "tonemap": [{"draw": 0, "reads": tm_reads}]}],
                }
                (bdir / "f0000000100.replay.json").write_text(json.dumps(rj), encoding="utf-8")

            res = mba.analyze_run(str(src), str(dst))
            self.assertEqual(res["blur_on"]["frames_with_halfres_mb_binding"], 1)
            self.assertEqual(res["blur_off"]["frames_with_halfres_mb_binding"], 0)
            self.assertLess(res["blur_on"]["tier_summary"]["540"]["tm_over_alb_roi_min"], 0.05)
            self.assertGreater(res["blur_off"]["tier_summary"]["540"]["tm_over_alb_roi_min"], 0.95)
            self.assertEqual(res["blur_off"]["tier_summary"]["540"]["mv_p90_px_max"], 0.0)
            self.assertTrue((dst / "ab_analysis.json").is_file())

    def test_cli_help(self):
        script = str(HERE / "motion_blur_ab.py")
        res = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--audit-job", res.stdout)


if __name__ == "__main__":
    unittest.main()
