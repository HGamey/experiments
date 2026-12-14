"""Unit tests for dataset/mv_dt_qc.py and engine_dt_s manifest propagation."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import mv_dt_qc as qc  # noqa: E402
import release_manifest as rm  # noqa: E402

try:
    import OpenEXR
except ImportError:
    OpenEXR = None


def _write_exr(path, channels):
    stored = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in channels.items()}
    with OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, stored) as f:
        f.write(str(path))


class TestMvDtQc(unittest.TestCase):
    @unittest.skipIf(OpenEXR is None, "OpenEXR required for compact EXR test")
    def test_synthetic_pan_with_dt_jitter_and_dynamic_object(self):
        # 构造一段水平匀速平移的静态纹理背景 + 一个独立运动的前景动态方块 (B=1.0)，叠加显著帧间隔抖动
        h, w = 96, 160
        speed_bg = 120.0  # 背景相机平移速度 px/s
        speed_dyn_y = 90.0  # 动态物体竖直额外运动速度 px/s
        dts = [0.016, 0.016, 0.036, 0.016, 0.048, 0.018, 0.040, 0.016, 0.032, 0.016, 0.045, 0.017]

        # 平滑高频背景场函数 f(x, y)
        def bg_img(shift_x):
            gy, gx = np.mgrid[0:h, 0:w].astype(np.float64)
            u = gx - shift_x
            v = gy
            r = 128 + 55 * np.sin(u * 0.23) * np.cos(v * 0.19) + 35 * np.sin((u + v) * 0.11)
            g = 128 + 55 * np.cos(u * 0.17 + 0.7) * np.sin(v * 0.21)
            b = 128 + 55 * np.sin(u * 0.13 - v * 0.15)
            return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cum_x = 0.0
            cum_dy = 0.0
            t_ns = 1_000_000_000
            for idx, dt in enumerate(dts):
                dx = speed_bg * dt
                dy_dyn = speed_dyn_y * dt
                if idx > 0:
                    cum_x += dx
                    cum_dy += dy_dyn
                    t_ns += int(round(dt * 1e9))
                rgb = bg_img(cum_x)
                depth = np.full((h, w), 0.25, dtype=np.float32)
                mv_x = np.full((h, w), dx, dtype=np.float32)
                mv_y = np.zeros((h, w), dtype=np.float32)
                mask_b = np.zeros((h, w), dtype=np.float32)

                # 在中心放置一个 20x20 动态物体，位置随 cum_dy 移动
                x0, x1 = 70, 90
                y0 = int(round(20 + cum_dy))
                y1 = y0 + 20
                if y1 < h:
                    rgb[y0:y1, x0:x1] = [230, 40, 40]
                    depth[y0:y1, x0:x1] = 0.70
                    mv_x[y0:y1, x0:x1] = 0.0
                    mv_y[y0:y1, x0:x1] = dy_dyn
                    mask_b[y0:y1, x0:x1] = 1.0

                fdir = root / f"f{100 + idx:04d}"
                tdir = fdir / f"{w}x{h}"
                tdir.mkdir(parents=True)
                Image.fromarray(rgb).save(tdir / "tonemapped.png")
                _write_exr(tdir / "depth.exr", {"Y": depth})
                _write_exr(tdir / "motion_vectors.exr", {"R": mv_x, "G": mv_y, "B": mask_b})
                frame_meta = {
                    "frame": 100 + idx,
                    "present_ns": t_ns,
                    "interval_ns": int(round(dt * 1e9)),
                    "engine_dt_s": dt,
                    "engine_time_s": sum(dts[: idx + 1]),
                    "wall_ns": 1_700_000_000_000_000_000 + t_ns,
                    "tiers": {
                        f"{w}x{h}": {
                            "tonemapped": {"file": f"{w}x{h}/tonemapped.png", "size": [w, h]},
                            "depth": {"file": f"{w}x{h}/depth.exr", "size": [w, h]},
                            "motion_vectors": {"file": f"{w}x{h}/motion_vectors.exr", "size": [w, h]},
                        }
                    },
                }
                (fdir / "frame.json").write_text(json.dumps(frame_meta), encoding="utf-8")

            records, meta = qc.discover_from_frame_dir(root)
            res = qc.run_qc(records, meta, tier=f"{w}x{h}")

            self.assertTrue(res["verdict"]["overall_pass"])
            self.assertTrue(res["verdict"]["static_warp_pass"])
            self.assertTrue(res["verdict"]["dt_tracking_pass"])
            self.assertTrue(res["has_engine_dt"])
            self.assertEqual(res["primary_dt_key"], "engine_dt_s")
            self.assertLess(res["static_summary"]["residual_ratio_median"], 0.15)
            self.assertGreater(res["dynamic_summary"]["dyn_pixel_frac_median"], 0.02)
            self.assertGreater(res["dynamic_summary"]["rel_vs_static_px_median"], 1.0)
            js = res["dt_analysis"]["engine_dt_s"]["jitter"]
            self.assertGreaterEqual(js["count"], 6)
            self.assertEqual(js["same_direction_frac"], 1.0)
            self.assertAlmostEqual(js["tracking_ratio_median"], 1.0, places=2)
            self.assertGreater(js["log_ratio_corr"], 0.99)
            sw = res["dt_analysis"]["engine_dt_s"]["steady_windows"]
            self.assertGreaterEqual(sw["count"], 1)
            self.assertGreater(sw["median_cv_reduction"], 0.80)

    def test_release_manifest_propagates_engine_dt_and_wall_ns(self):
        # 直接检查 capture_frame 对 replay 中 engine_dt_s 与 wall_ns 的透传
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "abcdef012345"
            bdir = root / "run" / "burst"
            bdir.mkdir(parents=True)
            w, h = 16, 8
            raw = np.full((h, w, 4), 120, dtype=np.uint8).tobytes()
            for name in (f"f0000000010_replay_t_a0_{w}x{h}.raw", f"f0000000010_replay_g_a3_{w}x{h}.raw"):
                (bdir / name).write_bytes(raw)
            rpath = bdir / "f0000000010.replay.json"
            replay = {
                "frame": 10,
                "fence_ok": True,
                "present_ns": 1000,
                "interval_ns": 16666667,
                "engine_dt_s": 0.01667,
                "engine_smooth_dt_s": 0.01665,
                "engine_time_s": 12.345,
                "wall_ns": 1797223000000000000,
                "files": [f"f0000000010_replay_t_a0_{w}x{h}.raw", f"f0000000010_replay_g_a3_{w}x{h}.raw"],
            }
            rpath.write_text(json.dumps(replay), encoding="utf-8")
            frame, _ = rm.capture_frame(
                root, rpath, replay,
                {"frame": 10, "present_ns": 1000, "interval_ns": 16666667},
                ("tonemapped", "depth"), [h], True, True, "test_scene",
                {10: (1000, 16666667)}, 1000,
            )
            self.assertAlmostEqual(frame["engine_dt_s"], 0.01667, places=5)
            self.assertAlmostEqual(frame["engine_smooth_dt_s"], 0.01665, places=5)
            self.assertAlmostEqual(frame["engine_time_s"], 12.345, places=3)
            self.assertEqual(frame["wall_ns"], 1797223000000000000)


if __name__ == "__main__":
    unittest.main()
