"""Targeted unit tests for Android YH 1.6.0 3-phone launch prep (PR A R2):
- Unidirectional smooth motion modes in yh_replay.py (pan_right, pan_left, orbit)
- Multi-depth format safe decoding, strict name<->ID cross-check, & fail-closed NaN/Inf across
  yh_replay, read_frame, release_manifest, export_compact (incl. repack), and release_images
- UE5 YH frameaudit analyzer yh_fa_probe.py (TBDR sp=3 split/single tonemap, 3-pass explicit deferred,
  dynamic attachment role validation, diag.submit2, VkFormat 125/128, STORE_OP_NONE=1000301000,
  candidate ranking, malformed JSON handling, and torn-write guard)
"""
import hashlib
import json
import math
from pathlib import Path
import re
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
import release_manifest  # noqa: E402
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

    def test_depth_format_cross_checks_name_id_and_suffix(self):
        self.assertEqual(read_frame.parse_depth_format("D24_UNORM_S8_UINT(129) depth aspect"), ("d24s8", "D24_UNORM_S8_UINT", 129))
        self.assertEqual(read_frame.parse_depth_format("D24_UNORM_S8_UINT(129) depth aspect, sample 0"), ("d24s8", "D24_UNORM_S8_UINT", 129))
        self.assertEqual(read_frame.parse_depth_format("D24_UNORM_S8_UINT"), ("d24s8", "D24_UNORM_S8_UINT", 129))
        self.assertEqual(read_frame.parse_depth_format("D32_SFLOAT(126) depth aspect"), ("d32f", "D32_SFLOAT", 126))
        self.assertEqual(read_frame.parse_depth_format("D32_SFLOAT"), ("d32f", "D32_SFLOAT", 126))
        self.assertEqual(read_frame.parse_depth_format("D32_SFLOAT_S8_UINT(130) depth aspect"), ("d32f", "D32_SFLOAT_S8_UINT", 130))
        self.assertEqual(read_frame.parse_depth_format("D32_SFLOAT_S8_UINT"), ("d32f", "D32_SFLOAT_S8_UINT", 130))

        # Strict name<->ID conflict & malformed syntax rejection (Codex P1 #1)
        bad_formats = (
            "",
            "D24_UNORM_S8_UINT(130)",
            "D24_UNORM_S8_UINT(126) depth aspect",
            "D32_SFLOAT(999)",
            "D32_SFLOAT(130)",
            "D32_SFLOAT_S8_UINT(126)",
            "D32_SFLOAT(",
            "D32_SFLOAT_BOGUS",
            "D16_UNORM(124)",
            "X8_D24_UNORM_PACK32(125)",
            "D16_UNORM_S8_UINT(128)",
            "D32_SFLOAT(126) bogus suffix",
            "R32_SFLOAT",
        )
        for bad in bad_formats:
            with self.assertRaises(ValueError, msg=f"read_frame must fail-closed for {bad!r}"):
                read_frame.parse_depth_format(bad)
            if bad:
                with self.assertRaises(ValueError, msg=f"yh_replay._depth_kind must fail-closed for {bad!r}"):
                    yh_replay._depth_kind(bad)
                with self.assertRaises(ValueError, msg=f"yh_replay._validate_depth_format must fail-closed for {bad!r}"):
                    yh_replay._validate_depth_format(bad)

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
            decoded_bf = read_frame.decode("depth", {"size": [w, h], "format": fmt, "row_order": "bottom_first"}, raw)
            self.assertEqual(decoded_bf.tobytes(), vals[::-1].copy().tobytes())

    def test_nonfinite_rejected_across_raw_exr_manifest_and_preview(self):
        w, h = 8, 6
        const_p = self.tmp / "const_d32.raw"
        const_p.write_bytes(np.full((h, w), 0.5, dtype="<f4").tobytes())
        with self.assertRaisesRegex(ValueError, "constant D32_SFLOAT"):
            yh_replay.check_raw(const_p, w, h, channel="depth", fmt="D32_SFLOAT(126)")

        nan_arr = np.linspace(0.1, 0.9, w * h, dtype="<f4").reshape(h, w)
        nan_arr[1, 2] = np.nan
        inf_arr = np.linspace(0.1, 0.9, w * h, dtype="<f4").reshape(h, w)
        inf_arr[0, 1] = np.inf
        nan_p = self.tmp / "nan_d32.raw"
        nan_p.write_bytes(nan_arr.tobytes())
        with self.assertRaisesRegex(ValueError, "nonfinite D32_SFLOAT"):
            yh_replay.check_raw(nan_p, w, h, channel="depth", fmt="D32_SFLOAT_S8_UINT(130)")
        with self.assertRaisesRegex(ValueError, "非有限"):
            read_frame.decode("depth", {"size": [w, h], "format": "D32_SFLOAT(126)", "row_order": "top_first"}, nan_arr.tobytes())

        # release_images.display must reject non-finite depth arrays (array=True) AND raw bytes
        tiers = {f"{w}x{h}": {"depth": {"size": [w, h], "format": "D32_SFLOAT(126)", "row_order": "top_first"}}}
        with self.assertRaisesRegex(ValueError, "non-finite"):
            release_images.display(tiers, lambda _t, _c: inf_arr)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            release_images.display(tiers, lambda _t, _c: nan_arr.tobytes())

        # read_frame.read_file on bad EXR Y containing Inf must reject (Codex P1 #2)
        if export_compact.OpenEXR is not None:
            bad_exr = self.tmp / "bad_inf.exr"
            with export_compact.OpenEXR.File(
                {"compression": export_compact.OpenEXR.ZIP_COMPRESSION, "type": export_compact.OpenEXR.scanlineimage},
                {"Y": np.ascontiguousarray(inf_arr, dtype=np.float32)},
            ) as f:
                f.write(str(bad_exr))
            with self.assertRaisesRegex(ValueError, "非有限"):
                read_frame.read_file("depth", {"file": "bad_inf.exr", "size": [w, h]}, bad_exr)

        # release_manifest._frame_artifacts must reject NaN / +Inf in D32_SFLOAT raw even if digest matches (Codex P1 #2)
        job_dir = self.tmp / "job_nonfinite" / "seg_1"
        job_dir.mkdir(parents=True)
        fname = f"f0000000010_replay_a4_{w}x{h}.raw"
        raw_p = job_dir / fname
        raw_p.write_bytes(inf_arr.tobytes())
        sha = hashlib.sha256(inf_arr.tobytes()).hexdigest()
        replay_doc = {"frame": 10, "fence_ok": True, "files": [fname]}
        replay_path = job_dir / "replay.json"
        replay_path.write_text(json.dumps(replay_doc), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            release_manifest.inventory(
                job_dir.parent,
                replay_path,
                replay_doc,
                {"depth"},
                [h],
                False,
                {fname: {"bytes": raw_p.stat().st_size, "sha256": sha}},
                job_id="job_nonfinite",
                roles={"4": "depth"},
                top_first=True,
                samples=1,
                require_evidence=True,
                channel_formats={"depth": "D32_SFLOAT_S8_UINT(130) depth aspect"},
            )

    def test_export_compact_d32_sfloat_roundtrip_and_repack_metadata(self):
        w, h = 16, 12
        vals, raw = self._d32f_bytes(w, h)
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

        # Standard-Z flip on D32 must note float32 subtraction rounding (not claim lossless D24 flip)
        std_item = dict(item, depth_convention="standard_z_gles")
        _, _, (_, std_meaning) = export_compact.depth(std_item, raw, unify_reverse_z=True)
        self.assertIn("float32 减法舍入", std_meaning)
        self.assertNotIn("无损翻转", std_meaning)

        if export_compact.OpenEXR is not None:
            out_dir = self.tmp / "exr_out"
            out_dir.mkdir()
            res = export_compact.export_file("depth", item, raw, out_dir)
            self.assertEqual(res["file"], f"{w}x{h}/depth.exr")
            back = read_frame.read_file("depth", res, out_dir / res["file"])
            self.assertEqual(back.tobytes(), vals.tobytes())

            # Repack standard-Z D32 compact frame must preserve D32 meaning (not overwrite with D24/stencil text, Codex P2 #6)
            src_frame = self.tmp / "repack_src" / "f0001"
            src_frame.mkdir(parents=True)
            std_res = export_compact.export_file("depth", std_item, raw, src_frame, unify_depth_reverse_z=False)
            frame_meta = {
                "name": "f0001",
                "tiers": {f"{w}x{h}": {"depth": std_res}},
                "depth_convention": "standard_z_gles",
            }
            (src_frame / "frame.json").write_text(json.dumps(frame_meta, ensure_ascii=False), encoding="utf-8")
            dst_root = self.tmp / "repack_dst"
            dst_root.mkdir()
            export_compact.repack_compact_frame(
                ("f0001", frame_meta, ("dir", src_frame)), dst_root, unify_depth_reverse_z=True
            )
            repacked = json.loads((dst_root / "f0001" / "frame.json").read_text(encoding="utf-8"))
            d_meta = repacked["tiers"][f"{w}x{h}"]["depth"]
            self.assertIn("D32_SFLOAT_S8_UINT", d_meta["meaning"])
            self.assertIn("float32 减法舍入", d_meta["meaning"])
            self.assertNotIn("D24", d_meta["meaning"])
            self.assertNotIn("stencil 全是 0", d_meta["meaning"])

        # Unknown or conflicting format must fail-closed in export_compact.depth
        for bad_fmt in ("D16_UNORM(124)", "D24_UNORM_S8_UINT(130)"):
            with self.assertRaises(export_compact.ExportError):
                export_compact.depth(dict(item, format=bad_fmt), raw)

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
        self.assertEqual(imgs[f"{w}x{h}"]["depth"].size, (w, h))

        for bad_fmt in ("D16_UNORM(124)", "D24_UNORM_S8_UINT(130)"):
            bad_tiers = {f"{w}x{h}": {"depth": {"size": [w, h], "format": bad_fmt, "row_order": "top_first"}}}
            with self.assertRaises(ValueError):
                release_images.display(bad_tiers, lambda _t, _c: raw)


class YhFaProbeAnalyzerTests(unittest.TestCase):
    def _make_pass(self, sig, w, h, sp, dr, dri, atts):
        att_list = []
        for entry in atts:
            f, lo, st, is_in = entry
            d = {"f": f, "lo": lo, "in": is_in}
            if st is not None:
                d["st"] = st
            att_list.append(d)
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
            "att": att_list,
        }

    def test_tbdr_split_tonemap_diag_submit2_and_store_op_none(self):
        doc = {
            "swapchain": {"w": 720, "h": 1584, "fmt": 37},
            "diag": {"submit2": 0},
            "frames": [{
                "submits": [
                    {"cbs": [{"ev": [
                        self._make_pass("232cbc52570220d8", 3072, 1024, 1, 0, 13, [(124, 1, 0, False)]),
                        self._make_pass("3c1aa2d4cfdfbccc", 1584, 720, 3, 0, 80, [
                            (122, 1, 0, False),
                            (64, 1, 1, True),
                            (37, 1, 1000301000, True),  # VK_ATTACHMENT_STORE_OP_NONE
                            (43, 1, 1, True),
                            (129, 1, 0, True),
                        ]),
                    ]}]},
                    {"cbs": [{"ev": [
                        self._make_pass("013c2ea7786386f2", 1584, 720, 1, 0, 13, [(77, 1, 0, False), (129, 0, 0, False)]),
                        self._make_pass("be844f30d02e9311", 1584, 720, 1, 0, 1, [(97, 1, 0, False)]),
                        # Preceding single-draw 37 pass MUST NOT hide the subsequent 23->37 split tonemap (Codex P2 #4)
                        self._make_pass("11111111aaaaaaaa", 1584, 720, 1, 0, 1, [(37, 2, 0, False)]),
                        self._make_pass("a830d7dac82069e4", 1584, 720, 1, 0, 1, [(23, 2, 0, False)]),
                        self._make_pass("58dd0f151fff8456", 1584, 720, 1, 0, 1, [(37, 2, 0, False)]),
                        self._make_pass("6634766f21652e54", 1584, 720, 1, 0, 8, [(37, 0, 0, False)]),
                        self._make_pass("58dd0f151fff8456", 720, 1584, 1, 1, 0, [(37, 2, 0, False)]),
                    ]}]},
                ]
            }],
        }
        res = yh_fa_probe.analyze_frameaudit(doc)
        self.assertEqual(res["submit2"], 0)
        self.assertEqual(res["architecture"], "tbdr_single_pass_deferred")
        self.assertEqual(res["main_pass"]["attachments"][2]["store_op"], "NONE")
        self.assertFalse(res["gbuffer_direct_readback_ready"])
        self.assertEqual(res["gbuffer_non_store_atts"], [1, 2, 3])
        self.assertEqual(res["recommended_atts"], "0,4")
        self.assertTrue(res["recommended_cli_ready"])
        self.assertEqual(res["tonemap_mode"], "split_pretone")
        self.assertEqual(res["passes"]["pretone"], "a830d7da")
        self.assertEqual(res["passes"]["tone"], "58dd0f15")
        self.assertEqual(res["passes"]["ui"], "6634766f")
        self.assertIn("--chain-pretone", res["recommended_yh_replay_args"])

    def test_nonstandard_layout_and_unreadable_or_missing_storeop_fail_safe(self):
        # 5-att pass with depth at a3 instead of a4 (Codex P1 #3): must NOT emit bogus --atts 0,1,2,3,4
        doc_swapped = {
            "frames": [{
                "submits": [{"cbs": [{"ev": [
                    self._make_pass("3c1aa2d4cfdfbccc", 1736, 792, 3, 0, 200, [
                        (122, 1, 0, False),
                        (64, 1, 0, True),
                        (37, 1, 0, True),
                        (130, 1, 0, True),
                        (43, 1, 0, True),
                    ]),
                    self._make_pass("2a13d4741997b555", 1736, 792, 1, 0, 1, [(37, 1, 0, False)]),
                ]}]}]
            }],
        }
        res = yh_fa_probe.analyze_frameaudit(doc_swapped)
        self.assertEqual(res["depth"]["attachment_index"], 3)
        self.assertFalse(res["layout_matches_yh_replay"])
        self.assertFalse(res["recommended_cli_ready"])
        self.assertEqual(res["recommended_yh_replay_args"], [])

        # 4-att pass [122, 64, 43, 130]: must NOT recommend out-of-bounds a4 (Claude P1 #2)
        doc_4att = {
            "frames": [{
                "submits": [{"cbs": [{"ev": [
                    self._make_pass("3c1aa2d4cfdfbccc", 1736, 792, 3, 0, 200, [
                        (122, 1, 0, False),
                        (64, 1, 1, True),
                        (43, 1, 1, True),
                        (130, 1, 0, True),
                    ]),
                ]}]}]
            }],
        }
        res4 = yh_fa_probe.analyze_frameaudit(doc_4att)
        self.assertEqual(res4["recommended_atts"], "0,3")
        self.assertNotIn("4", res4["recommended_atts"].split(","))
        self.assertFalse(res4["recommended_cli_ready"])

        # Missing st on a1 must NOT default to STORE; DONT_CARE on depth a4 must NOT recommend a4
        doc_missing_st = {
            "frames": [{
                "submits": [{"cbs": [{"ev": [
                    self._make_pass("3c1aa2d4cfdfbccc", 1736, 792, 3, 0, 200, [
                        (122, 1, 0, False),
                        (64, 1, None, True),
                        (37, 1, 0, True),
                        (43, 1, 0, True),
                        (129, 1, 1, True),  # depth DONT_CARE!
                    ]),
                ]}]}]
            }],
        }
        res_ms = yh_fa_probe.analyze_frameaudit(doc_missing_st)
        self.assertEqual(res_ms["main_pass"]["attachments"][1]["store_op"], "UNKNOWN")
        self.assertIn(1, res_ms["gbuffer_non_store_atts"])
        self.assertFalse(res_ms["gbuffer_direct_readback_ready"])
        self.assertFalse(res_ms["depth"]["readable"])
        self.assertEqual(res_ms["recommended_atts"], "0")
        self.assertFalse(res_ms["recommended_cli_ready"])

    def test_vkformat_125_128_and_small_sp3_vs_fullres_explicit_and_orphan_pretone(self):
        # Tiny 320x200 1-draw sp=3 helper BEFORE full-res 1280x720 100-draw explicit pass with X8_D24(125)
        doc = {
            "frames": [{
                "submits": [{"cbs": [{"ev": [
                    self._make_pass("aaaa000011112222", 320, 200, 3, 0, 1, [
                        (122, 1, 0, False), (64, 1, 1, True), (37, 1, 1, True), (129, 1, 0, True),
                    ]),
                    self._make_pass("d300b13411111111", 1280, 720, 1, 0, 100, [
                        (122, 1, 0, False), (64, 1, 0, False), (37, 1, 0, False), (43, 1, 0, False), (125, 1, 0, False),
                    ]),
                    self._make_pass("a830d7dac82069e4", 1280, 720, 1, 0, 1, [(23, 2, 0, False)]),  # orphan pretone!
                ]}]}]
            }],
        }
        res = yh_fa_probe.analyze_frameaudit(doc)
        self.assertEqual(res["passes"]["main"], "d300b13411111111")
        self.assertEqual(res["architecture"], "explicit_multipass_deferred")
        self.assertEqual(res["depth"]["vk_format"], 125)
        self.assertEqual(res["depth"]["format_name"], "X8_D24_UNORM_PACK32(125)")
        self.assertFalse(res["depth"]["supported_by_pipeline"])
        self.assertEqual(res["tonemap_mode"], "unknown")
        # Must NOT emit orphan --chain-pretone or unsupported depth a4
        self.assertEqual(res["recommended_atts"], "0,1,2,3")
        self.assertNotIn("--chain-pretone", res["recommended_yh_replay_args"])
        self.assertEqual(yh_fa_probe.VK_FORMAT_NAMES[128], "D16_UNORM_S8_UINT")

    def test_malformed_json_and_missing_sig_fail_cleanly_without_traceback(self):
        bad_docs = [
            [],
            None,
            {},
            {"frames": [None]},
            {"frames": [{"submits": [None]}]},
            {"frames": [{"submits": [{"cbs": [{"ev": [{"k": "pass", "att": [None]}]}]}]}]},
            {"frames": [{"submits": [{"cbs": [{"ev": [
                self._make_pass("", 1280, 720, 3, 0, 50, [(122, 1, 0, False), (64, 1, 0, True), (37, 1, 0, True), (129, 1, 0, True)])
            ]}]}]}]},
        ]
        with tempfile.TemporaryDirectory() as td:
            for idx, bad in enumerate(bad_docs):
                with self.assertRaises(ValueError, msg=f"bad_docs[{idx}] must raise ValueError"):
                    yh_fa_probe.analyze_frameaudit(bad)
                p = Path(td) / f"bad_{idx}.json"
                p.write_text(json.dumps(bad), encoding="utf-8")
                proc = subprocess.run(
                    [sys.executable, str(HERE / "yh_fa_probe.py"), "--analyze", str(p)],
                    capture_output=True, text=True,
                )
                self.assertEqual(proc.returncode, 1)
                self.assertNotIn("Traceback", proc.stderr)
                self.assertIn("yh_fa_probe:", proc.stderr)

            # Truncated JSON rejected by _load_complete_frameaudit (torn-write guard)
            trunc = Path(td) / "trunc.json"
            trunc.write_text('{"frames": [{"submits": [', encoding="utf-8")
            self.assertIsNone(yh_fa_probe._load_complete_frameaudit(trunc))


class TestExportCompactRepackDepthAdmissionR3(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def _make_compact_depth_frame(self, name, channel, channels_dict, *, depth_conv="reverse_z", raw_fmt="D32_SFLOAT_S8_UINT(130) depth aspect"):
        fdir = self.tmp / name
        tdir = fdir / "2x1"
        tdir.mkdir(parents=True, exist_ok=True)
        exr_path = tdir / f"{channel}.exr"
        with export_compact.OpenEXR.File(
            {"compression": export_compact.OpenEXR.ZIP_COMPRESSION, "type": export_compact.OpenEXR.scanlineimage},
            {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in channels_dict.items()},
        ) as f:
            f.write(str(exr_path))
        blob = exr_path.read_bytes()
        meta = {
            "name": name,
            "depth_convention": depth_conv,
            "tiers": {
                "2x1": {
                    channel: {
                        "file": f"2x1/{channel}.exr",
                        "size": [2, 1],
                        "format": "OpenEXR ZIP, Y S float32" if "S" in channels_dict else "OpenEXR ZIP, Y float32",
                        "meaning": "depth",
                        "row_order": "top_first",
                        "depth_convention": depth_conv,
                        "bytes": len(blob),
                        "sha256": hashlib.sha256(blob).hexdigest(),
                        "raw": {"format": raw_fmt, "bytes": 8, "sha256": "a" * 64, "row_order": "top_first"},
                    }
                }
            },
        }
        (fdir / "frame.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return fdir, meta

    def test_repack_rejects_nonfinite_depth_in_all_48_reuse_and_flip_paths(self):
        if export_compact.OpenEXR is None:
            self.skipTest("OpenEXR unavailable")
        bad_vals = [
            ("nan", np.array([[np.nan, 0.5]], dtype=np.float32)),
            ("pinf", np.array([[np.inf, 0.5]], dtype=np.float32)),
            ("ninf", np.array([[-np.inf, 0.5]], dtype=np.float32)),
        ]
        idx = 0
        for ch in ("depth", "right_depth"):
            for label, arr in bad_vals:
                for conv in ("reverse_z", "standard_z_gles"):
                    fdir, meta = self._make_compact_depth_frame(
                        f"bad_{idx}_{ch}_{label}_{conv}", ch, {"Y": arr}, depth_conv=conv
                    )
                    idx += 1
                    for unify in (False, True):
                        for hardlink in (True, False):
                            out_root = self.tmp / f"out_{idx}_{unify}_{hardlink}"
                            out_root.mkdir(parents=True, exist_ok=True)
                            with self.assertRaisesRegex(export_compact.ExportError, "非有限"):
                                export_compact.repack_compact_frame(
                                    (fdir.name, meta, ("dir", fdir)),
                                    out_root,
                                    unify_depth_reverse_z=unify,
                                    hardlink_unchanged=hardlink,
                                )

    def test_repack_default_cli_rejects_nonfinite_and_conflicting_raw_format(self):
        if export_compact.OpenEXR is None:
            self.skipTest("OpenEXR unavailable")
        # 1. Default --repack-compact CLI rejects NaN reverse_z depth.exr
        f_nan, _ = self._make_compact_depth_frame(
            "cli_nan", "depth", {"Y": np.array([[np.nan, 0.5]], dtype=np.float32)}, depth_conv="reverse_z"
        )
        with self.assertRaisesRegex(export_compact.ExportError, "非有限"):
            export_compact.main([str(f_nan), "--out", str(self.tmp / "out_nan"), "--repack-compact", "--workers", "1"])

        # 2. Default --repack-compact CLI rejects conflicting raw.format even when Y is finite
        finite_y = np.array([[0.25, 0.5]], dtype=np.float32)
        for bad_idx, bad_fmt in enumerate(("D24_UNORM_S8_UINT(130)", "D32_SFLOAT(999)", "D16_UNORM(124)")):
            f_bad, _ = self._make_compact_depth_frame(
                f"cli_badfmt_{bad_idx}", "depth", {"Y": finite_y}, depth_conv="reverse_z", raw_fmt=bad_fmt
            )
            with self.assertRaises(export_compact.ExportError):
                export_compact.main(
                    [str(f_bad), "--out", str(self.tmp / f"out_badfmt_{bad_idx}"), "--repack-compact", "--workers", "1"]
                )

    def test_repack_rejects_contradictory_d32_with_s_channel_before_write(self):
        if export_compact.OpenEXR is None:
            self.skipTest("OpenEXR unavailable")
        f_d32s, meta = self._make_compact_depth_frame(
            "d32_with_s",
            "depth",
            {"Y": np.array([[0.25, 0.5]], dtype=np.float32), "S": np.array([[63.0, 63.0]], dtype=np.float32)},
            depth_conv="standard_z_gles",
            raw_fmt="D32_SFLOAT_S8_UINT(130) depth aspect",
        )
        for unify in (False, True):
            out_root = self.tmp / f"out_d32s_{unify}"
            out_root.mkdir(parents=True, exist_ok=True)
            with self.assertRaisesRegex(export_compact.ExportError, "stencil 通道 S"):
                export_compact.repack_compact_frame(
                    (f_d32s.name, meta, ("dir", f_d32s)), out_root, unify_depth_reverse_z=unify
                )
            self.assertFalse((out_root / f_d32s.name).exists())

    def test_readme_and_cli_help_do_not_claim_unconditional_lossless_flip_for_d32(self):
        rm = export_compact.readme({"tonemapped", "depth"}, depth_converted_from="standard_z_gles")
        self.assertIn("float32 减法舍入", rm)
        self.assertNotIn("无损翻转", rm)
        self.assertNotIn("精确可逆", rm)
        proc = subprocess.run(
            [sys.executable, str(HERE / "export_compact.py"), "--help"],
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        help_text = " ".join(proc.stdout.split())
        self.assertIn("float32 减法舍入", help_text)
        self.assertNotIn("无损翻转", help_text)
        self.assertNotIn("精确可逆", help_text)
        # D24 standard-Z raw flip meaning also honestly notes float32 rounding (no "无损翻转"/"精确可逆")
        d24_item = {
            "file": "2x1/depth.raw",
            "size": [2, 1],
            "format": "D24_UNORM_S8_UINT(129) depth aspect",
            "row_order": "top_first",
            "depth_convention": "standard_z_gles",
        }
        d24_raw = np.array([0x400001, 0x400002], dtype="<u4").tobytes()
        _, _, (_, d24_meaning) = export_compact.depth(d24_item, d24_raw, unify_reverse_z=True)
        self.assertIn("float32 减法舍入", d24_meaning)
        self.assertNotIn("无损翻转", d24_meaning)
        self.assertNotIn("精确可逆", d24_meaning)

    def test_capture_clis_work_in_stdlib_only_isolated_mode(self):
        for script in ("yh_replay.py", "yh_fa_probe.py"):
            proc = subprocess.run(
                [sys.executable, "-IS", str(HERE / script), "--help"],
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, f"{script} -IS --help failed: {proc.stderr}")


if __name__ == "__main__":
    unittest.main()
