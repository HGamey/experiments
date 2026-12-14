"""Unit tests for dataset/mip_bias_audit.py (pure host, no device required)."""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mip_bias_audit as mba  # noqa: E402


class TestMipBiasAudit(unittest.TestCase):
    def test_sharpness_metrics_rank_sharper_higher(self):
        # Smooth low-freq vs high-freq checkerboard
        y, x = np.mgrid[0:64, 0:64]
        smooth = np.repeat((128 + 30 * np.sin(x / 8.0)).astype(np.uint8)[..., None], 3, axis=2)
        sharp = np.repeat((128 + 30 * (((x + y) % 2) * 2 - 1)).astype(np.uint8)[..., None], 3, axis=2)
        ms = mba.compute_sharpness_metrics(smooth)
        mh = mba.compute_sharpness_metrics(sharp)
        self.assertGreater(mh["lap_var"], ms["lap_var"] * 10)
        self.assertGreater(mh["grad_energy"], ms["grad_energy"] * 10)

    def test_analyze_capture_produces_metrics_and_compare_png(self):
        w, h = 640, 360
        y, x = np.mgrid[0:h, 0:w]
        base = np.zeros((h, w, 4), dtype=np.uint8)
        base[..., :3] = ((x + y) % 64 * 4).astype(np.uint8)[..., None]
        base[..., 3] = 255
        sharper = base.copy()
        sharper[..., :3] = np.clip(
            base[..., :3].astype(np.int32) + ((((x + y) % 2) * 2 - 1) * 12)[..., None], 0, 255
        ).astype(np.uint8)
        with tempfile.TemporaryDirectory() as d:
            for tag, bias, arr in (("b0_0", "0", base), ("b1_m1_0", "-1.0", sharper)):
                ad = os.path.join(d, tag)
                os.makedirs(ad)
                # Raw format is bottom-first RGBA8 (decode_rgba8 flips vertically)
                open(os.path.join(ad, f"f100_replay_g_a1_{w}x{h}.raw"), "wb").write(arr[::-1].tobytes())
            json.dump({
                "arms": {
                    "b0_0": {"bias": "0", "ok": True},
                    "b1_m1_0": {"bias": "-1.0", "ok": True},
                }
            }, open(os.path.join(d, "report.json"), "w"))
            res = mba.analyze_capture(d)
            m = res["metrics"][f"{w}x{h}/albedo"]
            self.assertGreater(m["b1_m1_0"]["full"]["lap_ratio_vs_base"], 1.5)
            self.assertGreater(m["b1_m1_0"]["full"]["mae_vs_base"], 5.0)
            self.assertTrue(os.path.isfile(res["crops"][f"{w}x{h}/albedo"]))


if __name__ == "__main__":
    unittest.main()
