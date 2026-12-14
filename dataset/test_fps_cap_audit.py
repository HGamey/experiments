"""Unit tests for dataset/fps_cap_audit.py (pure host, no device required)."""
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.parse
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fps_cap_audit as fca  # noqa: E402


class TestFpsCapAudit(unittest.TestCase):
    def test_redact_and_save_shot_masks_uid_region(self):
        w, h = 100, 50
        # Bright red image
        px = bytearray([255, 10, 20, 255] * (w * h))
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "redacted.png")
            ow, oh = fca.redact_and_save_shot((w, h, memoryview(px)), out)
            self.assertEqual((ow, oh), (w, h))
            im = Image.open(out)
            self.assertEqual(im.size, (w, h))
            # Top-left intact
            self.assertEqual(im.getpixel((5, 5)), (255, 10, 20))
            # Bottom-right UID region masked to black
            self.assertEqual(im.getpixel((90, 48)), (0, 0, 0))

    def test_sflatency_parse_and_summary_60fps(self):
        # 120 Hz refresh period, presenting every 2 vsyncs (~16.667 ms -> 60 fps)
        lines = ["8333333"]
        base = 1_000_000_000_000
        for i in range(61):
            t = base + i * 16_666_667
            lines.append(f"{t - 4_000_000}\t{t}\t{t - 2_000_000}")
        refresh, pts = fca.parse_sflatency_dump("\n".join(lines))
        self.assertEqual(refresh, 8333333)
        self.assertEqual(len(pts), 61)
        st = fca.summarize_intervals_ns(pts, refresh)
        self.assertAlmostEqual(st["mean_fps"], 60.0, delta=0.1)
        self.assertAlmostEqual(st["median_ms"], 16.667, delta=0.01)
        self.assertAlmostEqual(st["refresh_period_ms"], 8.333, delta=0.01)

    def test_parse_frameaudit_intervals(self):
        period = 50.0  # 50 ns per tick
        t0 = 1_000_000
        dt_ticks = int(16.667e6 / period)
        active_ticks = int(8.0e6 / period)
        fa = {
            "swapchain": {"w": 2141, "h": 969, "fmt": 37},
            "ts_enabled": True,
            "ts_period_ns": period,
            "ts": [[0, t0], [1, t0 + active_ticks], [2, t0 + dt_ticks], [3, t0 + dt_ticks + active_ticks]],
            "frames": [
                {"frame": 100, "submits": [{"cbs": [{"ev": [{"t0": 0, "t1": 1}]}]}]},
                {"frame": 101, "submits": [{"cbs": [{"ev": [{"t0": 2, "t1": 3}]}]}]},
            ],
        }
        res = fca.parse_frameaudit_intervals(fa)
        self.assertEqual(len(res["frames"]), 2)
        self.assertAlmostEqual(res["frames"][0]["gpu_active_ms"], 8.0, delta=0.01)
        self.assertEqual(len(res["consecutive_intervals"]), 1)
        self.assertAlmostEqual(res["consecutive_intervals"][0]["start_to_start_ms"], 16.667, delta=0.01)
        self.assertAlmostEqual(res["consecutive_intervals"][0]["start_to_start_fps"], 60.0, delta=0.1)

    def test_parse_graphics_prefs_strips_non_graphics_fields(self):
        gd = {
            "graphicsData": json.dumps({
                "currentVolatielGrade": -1,
                "volatileVersion": "CNRELAndroid7.2.0",
                "customVolatileGrades": [{"key": 1, "value": 3}, {"key": 2, "value": 5}],
            }),
            "secretToken": "should-not-appear",
        }
        xml = f'<map><string name="GENERAL_DATA">{urllib.parse.quote(json.dumps(gd))}</string></map>'
        parsed = fca.parse_graphics_prefs(xml)
        self.assertEqual(parsed["current_grade"], -1)
        self.assertEqual(parsed["custom_grades"], {1: 3, 2: 5})
        self.assertNotIn("secretToken", json.dumps(parsed))

    def test_parse_display_state(self):
        sample = (
            "mBaseDisplayInfo=DisplayInfo{\"built-in\", displayId 0, mode 3, renderFrameRate 120.00001, "
            "supportedModes [{id=1, width=1216, height=2688, fps=60.000004}, "
            "{id=3, width=1216, height=2688, fps=120.00001}]}"
        )
        d = fca.parse_display_state(sample)
        self.assertEqual(d["active_mode_id"], 3)
        self.assertAlmostEqual(d["render_frame_rate_hz"], 120.0, delta=0.05)
        self.assertEqual([m["fps"] for m in d["supported_modes"]], [60.0, 120.0])


if __name__ == "__main__":
    unittest.main()
