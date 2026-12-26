"""Targeted unit tests for Android YH 1.6.0 3-phone launch prep (PR A):
- Unidirectional smooth motion modes in yh_replay.py (pan_right, pan_left, orbit)
- Multi-depth format safe decoding & fail-closed checks (D24_UNORM_S8_UINT, D32_SFLOAT, D32_SFLOAT_S8_UINT)
- UE5 YH frameaudit analyzer yh_fa_probe.py (TBDR sp=3 split/single tonemap, 3-pass explicit deferred, depth VkFormat)
"""
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_compact  # noqa: E402
import read_frame  # noqa: E402
import release_images  # noqa: E402
import yh_fa_probe  # noqa: E402
import yh_replay  # noqa: E402


def _parse_swipe(cmd):
    m = re.fullmatch(r"input swipe (\d+) (\d+) (\d+) (\d+) (\d+)", cmd)
    assert m, f"unexpected swipe command: {cmd!r}"
    return tuple(int(g) for g in m.groups())


class UnidirectionalMotionTests(unittest.TestCase):
    def test_pan_right_and_pan_left_never_reverse_yaw(self):
        right_cmds = [yh_replay._burst_motion_cmd("pan_right", k, 2400, 1080) for k in range(8)]
        for cmd in right_cmds:
            x0, y0, x1, y1, _ = _parse_swipe(cmd)
            self.assertGreater(x0, x1, "pan_right drags right-to-left continuously (zero reversal)")
            self.assertEqual(y0, y1)

        left_cmds = [yh_replay._burst_motion_cmd("pan_left", k, 2400, 1080) for k in range(8)]
        for cmd in left_cmds:
            x0, y0, x1, y1, _ = _parse_swipe(cmd)
            self.assertLess(x0, x1, "pan_left drags left-to-right continuously (zero reversal)")
            self.assertEqual(y0, y1)

    def test_orbit_interleaves_unidirectional_sweep_and_forward_walk(self):
        cmds = [yh_replay._burst_motion_cmd("orbit", k, 2400, 1080) for k in range(6)]
        for k, cmd in enumerate(cmds):
            x0, y0, x1, y1, _ = _parse_swipe(cmd)
            if k % 2 == 0:
                self.assertGreater(x0, x1, "camera orbit sweep must stay unidirectional")
                self.assertEqual(y0, y1)
            else:
                self.assertLess(y1, y0, "walk step pushes joystick forward")

    def test_legacy_pan_still_alternates_and_unknown_fails_closed(self):
        x0_a, _, x1_a, _, _ = _parse_swipe(yh_replay._burst_motion_cmd("pan", 0, 2400, 1080))
        x0_b, _, x1_b, _, _ = _parse_swipe(yh_replay._burst_motion_cmd("pan", 1, 2400, 1080))
        self.assertLess(x0_a, x1_a)
        self.assertGreater(x0_b, x1_b)
        with self.assertRaises(ValueError):
            yh_replay._burst_motion_cmd("zig_zag_unknown", 0, 2400, 1080)


class MultiDepthFormatTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _d32f_bytes(self, w, h):
        vals = np.linspace(0.0, 0.95, w * h, dtype="<f4").reshape(h, w)
        return vals, vals.tobytes()

    def test_depth_format_kind_accepts_supported_and_rejects_unknown(self):
        self.assertEqual(read_frame.depth_format_kind("D24_UNORM_S8_UINT(129) depth aspect"), "d24s8")
        self.assertEqual(read_frame.depth_format_kind("D24_UNORM_S8_UINT"), "d24s8")
        self.assertEqual(read_frame.depth_format_kind("D32_SFLOAT(126) depth aspect"), "d32f")
        self.assertEqual(read_frame.depth_format_kind("D32_SFLOAT"), "d32f")
        self.assertEqual(read_frame.depth_format_kind("D32_SFLOAT_S8_UINT(130) depth aspect"), "d32f")
        self.assertEqual(read_frame.depth_format_kind("D32_SFLOAT_S8_UINT"), "d32f")
        for bad in ("", "D16_UNORM(124)", "X8_D24_UNORM_PACK32(128)", "D32_SFLOAT_BOGUS", "R32_SFLOAT"):
            with self.assertRaises(ValueError, msg=f"must fail-closed for {bad!r}"):
                read_frame.depth_format_kind(bad)
            if bad:
                with self.assertRaises(ValueError, msg=f"yh_replay must fail-closed for {bad!r}"):
                    yh_replay._depth_kind(bad)
                self.assertIsNone(yh_replay.DEPTH_FORMAT_RE.fullmatch(bad))

    def test_d32_sfloat_and_d32_sfloat_s8_decode_and_check_raw(self):
        w, h = 16, 12
        vals, raw = self._d32f_bytes(w, h)
        p = self.tmp / "depth_d32.raw"
        p.write_bytes(raw)
        for fmt in ("D32_SFLOAT(126) depth aspect", "D32_SFLOAT_S8_UINT(130) depth aspect"):
            yh_replay.check_raw(p, w, h, channel="depth", fmt=fmt)
            grid = yh_replay.preview_grid(p, w, h, channel="depth", fmt=fmt)
            self.assertEqual(len(grid), 128 * 58)
            self.assertTrue(all(math.isfinite(v) for v in grid))
            self.assertGreater(max(grid), min(grid))
            decoded = read_frame.decode("depth", {"size": [w, h], "format": fmt, "row_order": "top_first"}, raw)
            self.assertEqual(decoded.dtype, np.float32)
            self.assertEqual(decoded.tobytes(), vals.tobytes())
            # bottom_first flips rows accurately
            decoded_bf = read_frame.decode("depth", {"size": [w, h], "format": fmt, "row_order": "bottom_first"}, raw)
            self.assertEqual(decoded_bf.tobytes(), vals[::-1].copy().tobytes())

    def test_d32_sfloat_rejects_nonfinite_and_constant(self):
        w, h = 8, 6
        const_p = self.tmp / "const_d32.raw"
        const_p.write_bytes(np.full((h, w), 0.5, dtype="<f4").tobytes())
        with self.assertRaisesRegex(ValueError, "constant D32_SFLOAT"):
            yh_replay.check_raw(const_p, w, h, channel="depth", fmt="D32_SFLOAT(126)")

        nan_arr = np.linspace(0.1, 0.9, w * h, dtype="<f4").reshape(h, w)
        nan_arr[1, 2] = np.nan
        nan_p = self.tmp / "nan_d32.raw"
        nan_p.write_bytes(nan_arr.tobytes())
        with self.assertRaisesRegex(ValueError, "nonfinite D32_SFLOAT"):
            yh_replay.check_raw(nan_p, w, h, channel="depth", fmt="D32_SFLOAT_S8_UINT(130)")
        with self.assertRaisesRegex(ValueError, "非有限"):
            read_frame.decode("depth", {"size": [w, h], "format": "D32_SFLOAT(126)", "row_order": "top_first"}, nan_arr.tobytes())

    def test_export_compact_d32_sfloat_has_no_fake_stencil_and_roundtrips_bit_exact(self):
        w, h = 16, 12
        vals, raw = self._d32f_bytes(w, h)
        # Verify high byte of IEEE-754 float32 is non-zero (e.g. 0.5f -> 0x3F000000 -> high byte 0x3F),
        # ensuring D32_SFLOAT path does NOT misinterpret float exponent bits as D24S8 stencil.
        self.assertTrue((np.frombuffer(raw, "<u4") >> 24).any())
        item = {
            "file": f"{w}x{h}/depth.raw",
            "size": [w, h],
            "format": "D32_SFLOAT_S8_UINT(130) depth aspect",
            "row_order": "top_first",
        }
        channels, dtype, (fmt_desc, meaning) = export_compact.depth(item, raw)
        self.assertEqual(sorted(channels.keys()), ["Y"])
        self.assertNotIn("S", channels)
        self.assertEqual(dtype, np.float32)
        self.assertEqual(fmt_desc, "OpenEXR ZIP, Y float32")
        self.assertIn("D32_SFLOAT_S8_UINT", meaning)
        self.assertEqual(channels["Y"].tobytes(), vals.tobytes())

        if export_compact.OpenEXR is not None:
            out_dir = self.tmp / "exr_out"
            out_dir.mkdir()
            res = export_compact.export_file("depth", item, raw, out_dir)
            self.assertEqual(res["file"], f"{w}x{h}/depth.exr")
            back = read_frame.read_file("depth", res, out_dir / res["file"])
            self.assertEqual(back.tobytes(), vals.tobytes())

        # Unknown format must fail-closed in export_compact.depth
        bad_item = dict(item, format="D16_UNORM(124)")
        with self.assertRaises(export_compact.ExportError):
            export_compact.depth(bad_item, raw)

    def test_release_images_display_supports_d32f_and_rejects_unknown(self):
        w, h = 16, 12
        _, raw = self._d32f_bytes(w, h)
        tiers = {
            f"{w}x{h}": {
                "depth": {
                    "size": [w, h],
                    "format": "D32_SFLOAT_S8_UINT(130) depth aspect",
                    "row_order": "top_first",
                }
            }
        }
        imgs = release_images.display(tiers, lambda _t, _c: raw)
        im = imgs[f"{w}x{h}"]["depth"]
        self.assertEqual(im.size, (w, h))

        bad_tiers = {f"{w}x{h}": {"depth": {"size": [w, h], "format": "D16_UNORM(124)", "row_order": "top_first"}}}
        with self.assertRaises(ValueError):
            release_images.display(bad_tiers, lambda _t, _c: raw)


class YhFaProbeAnalyzerTests(unittest.TestCase):
    def _make_pass(self, sig, w, h, sp, dr, dri, atts):
        return {
            "k": "pass",
            "sig": sig,
            "w": w,
            "h": h,
            "sp": sp,
            "dr": dr,
            "dri": dri,
            "drn": 0,
            "prims": 1000 * (dr + dri),
            "att": [
                {"f": f, "lo": lo, "st": st, "in": is_in}
                for (f, lo, st, is_in) in atts
            ],
        }

    def test_tbdr_split_tonemap_like_plc110_immortalis(self):
        doc = {
            "swapchain": {"w": 720, "h": 1584, "fmt": 37},
            "submit2": 0,
            "frames": [{
                "submits": [
                    {"cbs": [{"ev": [
                        self._make_pass("232cbc52570220d8", 3072, 1024, 1, 0, 13, [(124, 1, 0, False)]),
                        self._make_pass("3c1aa2d4cfdfbccc", 1584, 720, 3, 0, 80, [
                            (122, 1, 0, False),
                            (64, 1, 1, True),
                            (37, 1, 1, True),
                            (43, 1, 1, True),
                            (129, 1, 0, True),
                        ]),
                    ]}]},
                    {"cbs": [{"ev": [
                        self._make_pass("013c2ea7786386f2", 1584, 720, 1, 0, 13, [(77, 1, 0, False), (129, 0, 0, False)]),
                        self._make_pass("be844f30d02e9311", 1584, 720, 1, 0, 1, [(97, 1, 0, False)]),
                        self._make_pass("a830d7dac82069e4", 1584, 720, 1, 0, 1, [(23, 2, 0, False)]),
                        self._make_pass("58dd0f151fff8456", 1584, 720, 1, 0, 1, [(37, 2, 0, False)]),
                        self._make_pass("6634766f21652e54", 1584, 720, 1, 0, 8, [(37, 0, 0, False)]),
                        self._make_pass("58dd0f151fff8456", 720, 1584, 1, 1, 0, [(37, 2, 0, False)]),
                    ]}]},
                ]
            }],
        }
        res = yh_fa_probe.analyze_frameaudit(doc)
        self.assertEqual(res["architecture"], "tbdr_single_pass_deferred")
        self.assertFalse(res["gbuffer_direct_readback_ready"])
        self.assertEqual(res["gbuffer_non_store_atts"], [1, 2, 3])
        self.assertEqual(res["recommended_atts"], "0,4")
        self.assertEqual(res["tonemap_mode"], "split_pretone")
        self.assertEqual(res["passes"]["main"], "3c1aa2d4cfdfbccc")
        self.assertEqual(res["passes"]["mv"], "013c2ea7")
        self.assertEqual(res["passes"]["taa"], "be844f30")
        self.assertEqual(res["passes"]["pretone"], "a830d7da")
        self.assertEqual(res["passes"]["tone"], "58dd0f15")
        self.assertEqual(res["passes"]["ui"], "6634766f")
        self.assertEqual(res["depth"]["vk_format"], 129)
        self.assertTrue(res["depth"]["supported_by_pipeline"])
        self.assertIsNone(res["depth"]["depth_format_arg"])
        self.assertIn("--chain-pretone", res["recommended_yh_replay_args"])
        self.assertIn("a830d7da", res["recommended_yh_replay_args"])

    def test_tbdr_single_tonemap_with_d32_sfloat_s8_depth(self):
        doc = {
            "swapchain": {"w": 792, "h": 1736, "fmt": 37},
            "frames": [{
                "submits": [{"cbs": [{"ev": [
                    self._make_pass("3c1aa2d4cfdfbccc", 1736, 792, 3, 0, 200, [
                        (122, 1, 0, False),
                        (64, 1, 1, True),
                        (37, 1, 1, True),
                        (43, 1, 1, True),
                        (130, 1, 0, True),
                    ]),
                    self._make_pass("013c2ea7786386f2", 1736, 792, 1, 0, 20, [(77, 1, 0, False), (130, 0, 0, False)]),
                    self._make_pass("be844f30d02e9311", 1736, 792, 1, 0, 1, [(97, 1, 0, False)]),
                    self._make_pass("2a13d4741997b555", 1736, 792, 1, 0, 1, [(37, 1, 0, False)]),
                    self._make_pass("6634766f21652e54", 1736, 792, 1, 0, 12, [(37, 0, 0, False)]),
                ]}]}]
            }],
        }
        res = yh_fa_probe.analyze_frameaudit(doc)
        self.assertEqual(res["tonemap_mode"], "single")
        self.assertIsNone(res["passes"]["pretone"])
        self.assertEqual(res["passes"]["tone"], "2a13d474")
        self.assertEqual(res["depth"]["vk_format"], 130)
        self.assertTrue(res["depth"]["supported_by_pipeline"])
        self.assertEqual(res["depth"]["depth_format_arg"], "D32_SFLOAT_S8_UINT(130) depth aspect")
        self.assertIn("--depth-format", res["recommended_yh_replay_args"])

    def test_explicit_multipass_deferred_and_unsupported_depth_warning(self):
        doc = {
            "swapchain": {"w": 720, "h": 1608, "fmt": 37},
            "frames": [{
                "submits": [{"cbs": [{"ev": [
                    self._make_pass("d300b13411111111", 1608, 720, 1, 0, 150, [
                        (122, 1, 0, False),
                        (64, 1, 0, False),
                        (37, 1, 0, False),
                        (43, 1, 0, False),
                        (124, 1, 0, False),  # D16_UNORM -> unsupported!
                    ]),
                    self._make_pass("ff229b6022222222", 1608, 720, 1, 0, 10, [
                        (64, 0, 0, False),
                        (37, 0, 0, False),
                        (43, 0, 0, False),
                        (124, 0, 0, False),
                    ]),
                    self._make_pass("0bf22f9033333333", 1608, 720, 1, 0, 15, [
                        (122, 0, 0, False),
                        (124, 0, 0, False),
                    ]),
                    self._make_pass("013c2ea7786386f2", 1608, 720, 1, 0, 8, [(77, 1, 0, False), (124, 0, 0, False)]),
                    self._make_pass("2a13d4741997b555", 1608, 720, 1, 0, 1, [(37, 1, 0, False)]),
                ]}]}]
            }],
        }
        res = yh_fa_probe.analyze_frameaudit(doc)
        self.assertEqual(res["architecture"], "explicit_multipass_deferred")
        self.assertTrue(res["gbuffer_direct_readback_ready"])
        self.assertEqual(res["recommended_atts"], "0,1,2,3,4")
        self.assertEqual(res["passes"]["decal"], "ff229b60")
        self.assertEqual(res["passes"]["light"], "0bf22f90")
        self.assertFalse(res["depth"]["supported_by_pipeline"])
        self.assertTrue(any("Unsupported depth VkFormat" in w for w in res["warnings"]))

        # Verify offline CLI --analyze works without touching adb
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fa.json"
            p.write_text(json.dumps(doc), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(HERE / "yh_fa_probe.py"), "--analyze", str(p)],
                capture_output=True, text=True, check=True,
            )
            parsed = json.loads(proc.stdout)
            self.assertEqual(parsed["passes"]["main"], "d300b13411111111")


if __name__ == "__main__":
    unittest.main()
