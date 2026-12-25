"""Unit tests for dataset/repack_compact.py (lossless file-level RGBA(A=0)->RGB repackaging)."""

import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import export_compact  # noqa: E402
import repack_compact  # noqa: E402


def _save_png_bytes(arr, mode):
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, format="PNG")
    return buf.getvalue()


class TestRepackCompact(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.work = Path(td.name)
        self.rng = np.random.default_rng(42)

    def _build_fixture(self, *, alpha_value=0, already_rgb=False, mutate_pixel=None):
        w, h = 16, 8
        job = "aba1d7c8f67e"
        frame_no = 926
        fname = f"{job[:8]}-{frame_no}"
        tier = f"{w}x{h}"

        src_stage = self.work / "stage"
        tm_file = src_stage / fname / tier / "tonemapped.png"
        tm_file.parent.mkdir(parents=True, exist_ok=True)

        if already_rgb:
            arr = self.rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            png_bytes = _save_png_bytes(arr, "RGB")
            fmt = "PNG 8 位 RGB"
        else:
            arr = self.rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
            arr[..., 3] = alpha_value
            if mutate_pixel is not None:
                y, x, val = mutate_pixel
                arr[y, x, 3] = val
            png_bytes = _save_png_bytes(arr, "RGBA")
            fmt = "PNG 8 位 RGBA"
        tm_file.write_bytes(png_bytes)
        lit_bytes = b"L" * 1000
        depth_bytes = b"D" * 2000
        (src_stage / fname / tier / "lit_hdr.exr").write_bytes(lit_bytes)
        (src_stage / fname / tier / "depth.exr").write_bytes(depth_bytes)

        old_manifest = {
            "schema": "phonefarm/dataset-manifest@1",
            "dataset": "roco-test",
            "version": "20261215",
            "channels": {
                "tonemapped": fmt,
                "lit_hdr": "OpenEXR ZIP, R G B half",
                "depth": "OpenEXR ZIP, Y float32",
            },
            "size_bytes": len(png_bytes) + 1000 + 2000,
            "compact": {
                "by": "HGamey/experiments dataset/export_compact.py",
                "raw_size_bytes": w * h * 4 * 3,
                "compact_size_bytes": len(png_bytes) + 1000 + 2000,
            },
            "frames": [
                {
                    "job": job,
                    "frame": frame_no,
                    "scene": "test",
                    "segment": "seg_1",
                    "tiers": {
                        tier: {
                            "tonemapped": {
                                "path": f"archive:frames/{fname}/{tier}/tonemapped.png",
                                "bytes": len(png_bytes),
                                "sha256": hashlib.sha256(png_bytes).hexdigest(),
                                "format": fmt,
                                "size": [w, h],
                                "row_order": "top_first",
                                "meaning": "成品画面 (tonemap 之后); 值是 raw 的 R G B A 字节原样",
                                "raw": {
                                    "format": "R8G8B8A8_SRGB(43)",
                                    "bytes": w * h * 4,
                                    "sha256": "a" * 64,
                                    "row_order": "top_first",
                                    "path": f"job:{job}:roco_replay/seg_1/f{frame_no:010d}_replay_t_a0_{tier}.raw",
                                },
                            },
                            "lit_hdr": {
                                "path": f"archive:frames/{fname}/{tier}/lit_hdr.exr",
                                "bytes": 1000,
                                "sha256": hashlib.sha256(lit_bytes).hexdigest(),
                                "format": "OpenEXR ZIP, R G B half",
                                "size": [w, h],
                                "row_order": "top_first",
                                "meaning": "lit_hdr",
                                "raw": {"format": "B10G11R11", "bytes": w * h * 4, "sha256": "c" * 64},
                            },
                            "depth": {
                                "path": f"archive:frames/{fname}/{tier}/depth.exr",
                                "bytes": 2000,
                                "sha256": hashlib.sha256(depth_bytes).hexdigest(),
                                "format": "OpenEXR ZIP, Y float32",
                                "size": [w, h],
                                "row_order": "top_first",
                                "meaning": "depth",
                                "raw": {"format": "D24", "bytes": w * h * 4, "sha256": "e" * 64},
                            },
                        }
                    },
                }
            ],
        }
        old_manifest_path = self.work / "old-manifest.json"
        old_manifest_path.write_text(json.dumps(old_manifest, ensure_ascii=False), encoding="utf-8")
        return old_manifest_path, src_stage, arr, fname, tier

    def test_repack_alpha0_rgba_to_rgb_preserves_exr_paths_and_updates_manifest(self):
        old_manifest_path, src_stage, arr, fname, tier = self._build_fixture(alpha_value=0)
        out_dir = self.work / "repacked_pngs"
        out_manifest = self.work / "out" / "dataset-manifest.json"
        out_readme = self.work / "out" / "README.md"
        out_report = self.work / "out" / "repack-report.json"
        prefix = "repack/roco-test-compact-v2/frames"

        buf = io.StringIO()
        # Works even when OpenEXR is unavailable
        with patch.object(export_compact, "OpenEXR", None), redirect_stdout(buf):
            rc = repack_compact.main(
                [
                    "--old-manifest",
                    str(old_manifest_path),
                    "--src-stage",
                    str(src_stage),
                    "--out-dir",
                    str(out_dir),
                    "--archive-prefix",
                    prefix,
                    "--out-manifest",
                    str(out_manifest),
                    "--out-readme",
                    str(out_readme),
                    "--out-report",
                    str(out_report),
                    "--workers",
                    "2",
                ]
            )
        self.assertEqual(rc, 0, buf.getvalue())

        new_png = out_dir / fname / tier / "tonemapped.png"
        self.assertTrue(new_png.is_file())
        with Image.open(new_png) as im:
            self.assertEqual(im.mode, "RGB")
            np.testing.assert_array_equal(np.asarray(im), arr[..., :3])

        doc = json.loads(out_manifest.read_text(encoding="utf-8"))
        self.assertEqual(doc["channels"]["tonemapped"], "PNG 8 位 RGB")
        t_entry = doc["frames"][0]["tiers"][tier]
        tm = t_entry["tonemapped"]
        self.assertEqual(tm["path"], f"archive:{prefix}/{fname}/{tier}/tonemapped.png")
        self.assertEqual(tm["format"], "PNG 8 位 RGB")
        self.assertEqual(tm["alpha_omitted_constant"], 0)
        self.assertIn("alpha 全是 0", tm["meaning"])
        self.assertEqual(tm["bytes"], new_png.stat().st_size)
        self.assertEqual(tm["sha256"], hashlib.sha256(new_png.read_bytes()).hexdigest())
        # Raw metadata and non-tonemapped EXR archive paths remain untouched
        self.assertEqual(tm["raw"]["sha256"], "a" * 64)
        self.assertEqual(t_entry["lit_hdr"]["path"], f"archive:frames/{fname}/{tier}/lit_hdr.exr")
        self.assertEqual(t_entry["depth"]["path"], f"archive:frames/{fname}/{tier}/depth.exr")
        self.assertEqual(doc["size_bytes"], new_png.stat().st_size + 1000 + 2000)

        report = json.loads(out_report.read_text(encoding="utf-8"))
        self.assertTrue(report["bit_exact"])
        self.assertEqual(report["alpha_constant"], 0)
        self.assertEqual(report["verified_files"], 3)
        self.assertEqual(report["rewritten_files"], 1)
        self.assertEqual(report["reused_files"], 2)
        self.assertEqual(report["reused_verified_files"], 2)
        self.assertEqual(report["reused_unverified_files"], 0)
        self.assertEqual(report["new_bytes"], doc["size_bytes"])

        readme = out_readme.read_text(encoding="utf-8")
        self.assertIn("P[1, 1] < 0", readme)
        self.assertIn("2.0 * (v + 0.5) / H - 1.0", readme)
        self.assertIn("1.0 - 2.0 * (v + 0.5) / H", readme)
        self.assertIn("alpha_omitted_constant", readme)

    def test_repack_rejects_nonzero_alpha_already_rgb_bad_sha_and_inplace(self):
        # 1. Non-zero alpha pixel -> fail-closed
        old_m, stage, _, _, _ = self._build_fixture(alpha_value=0, mutate_pixel=(2, 3, 1))
        with self.assertRaisesRegex(repack_compact.RepackError, "非零 alpha"):
            repack_compact.repack_manifest(
                old_manifest_path=old_m,
                src_stage=stage,
                out_dir=self.work / "out1",
                archive_prefix="repack/test/frames",
                out_manifest_path=self.work / "m1.json",
                out_readme_path=self.work / "r1.md",
                out_report_path=self.work / "rep1.json",
                workers=1,
            )

        # 2. Already RGB -> fail-closed
        old_m2, stage2, _, _, _ = self._build_fixture(already_rgb=True)
        with self.assertRaisesRegex(repack_compact.RepackError, "预期 8-bit RGBA"):
            repack_compact.repack_manifest(
                old_manifest_path=old_m2,
                src_stage=stage2,
                out_dir=self.work / "out2",
                archive_prefix="repack/test/frames",
                out_manifest_path=self.work / "m2.json",
                out_readme_path=self.work / "r2.md",
                out_report_path=self.work / "rep2.json",
                workers=1,
            )

        # 3. In-place out_dir == src_stage -> fail-closed
        old_m3, stage3, _, fname, tier = self._build_fixture(alpha_value=0)
        with self.assertRaisesRegex(repack_compact.RepackError, "禁止原地覆写"):
            repack_compact.repack_manifest(
                old_manifest_path=old_m3,
                src_stage=stage3,
                out_dir=stage3,
                archive_prefix="repack/test/frames",
                out_manifest_path=self.work / "m3.json",
                out_readme_path=self.work / "r3.md",
                out_report_path=self.work / "rep3.json",
                workers=1,
            )

        # 4. Tampered sha256 -> fail-closed
        tm_file = stage3 / fname / tier / "tonemapped.png"
        orig = tm_file.read_bytes()
        tm_file.write_bytes(orig[:-1] + bytes([orig[-1] ^ 0xFF]))
        with self.assertRaisesRegex(repack_compact.RepackError, "sha256"):
            repack_compact.repack_manifest(
                old_manifest_path=old_m3,
                src_stage=stage3,
                out_dir=self.work / "out4",
                archive_prefix="repack/test/frames",
                out_manifest_path=self.work / "m4.json",
                out_readme_path=self.work / "r4.md",
                out_report_path=self.work / "rep4.json",
                workers=1,
            )

    def test_split_rgba_channels_and_unify_depth_reverse_z(self):
        import camera_pose_qc

        w, h = 24, 12
        job = "b4d4b5f4d3a2"
        fname = f"{job[:8]}-3311"
        tier = f"{w}x{h}"
        src_stage = self.work / "stage_full"
        tdir = src_stage / fname / tier
        tdir.mkdir(parents=True, exist_ok=True)

        alb = self.rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
        alb[..., 3] = self.rng.choice([0, 1, 57], (h, w))
        norm = self.rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
        mat = self.rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
        mat[..., 3] = self.rng.choice([0, 2, 4, 5], (h, w))
        ui_layer = self.rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
        tm_rgb = self.rng.integers(0, 256, (h, w, 3), dtype=np.uint8)

        items = {}
        for ch, arr, mode in [
            ("tonemapped", tm_rgb, "RGB"),
            ("albedo", alb, "RGBA"),
            ("normal", norm, "RGBA"),
            ("material", mat, "RGBA"),
            ("ui_layer", ui_layer, "RGBA"),
        ]:
            b = _save_png_bytes(arr, mode)
            (tdir / f"{ch}.png").write_bytes(b)
            items[ch] = {
                "path": f"archive:frames/{fname}/{tier}/{ch}.png",
                "file": f"{tier}/{ch}.png",
                "bytes": len(b),
                "sha256": hashlib.sha256(b).hexdigest(),
                "format": f"PNG 8 位 {mode}",
                "size": [w, h],
                "row_order": "top_first",
                "meaning": ch,
                "raw": {"format": "R8G8B8A8_UNORM(37)", "bytes": w * h * 4, "sha256": "a" * 64, "row_order": "top_first"},
            }

        n_near, f_far = 0.25, 6000.0
        P_std = np.array([
            [2.41 / (w / float(h)), 0.0, 0.0, 0.0],
            [0.0, 2.41, 0.0, 0.0],
            [0.0, 0.0, -f_far / (f_far - n_near), -f_far * n_near / (f_far - n_near)],
            [0.0, 0.0, -1.0, 0.0],
        ], dtype=np.float64)
        V = np.eye(4, dtype=np.float64)

        has_exr = export_compact.OpenEXR is not None
        d_std = np.linspace(0.85, 0.998, w * h, dtype=np.float32).reshape(h, w)
        if has_exr:
            export_compact.write_exr(tdir / "depth.exr", {"Y": d_std}, np.float32)
            db = (tdir / "depth.exr").read_bytes()
            items["depth"] = {
                "path": f"archive:frames/{fname}/{tier}/depth.exr",
                "file": f"{tier}/depth.exr",
                "bytes": len(db),
                "sha256": hashlib.sha256(db).hexdigest(),
                "format": "OpenEXR ZIP, Y float32",
                "size": [w, h],
                "row_order": "top_first",
                "depth_convention": "standard_z_gles",
                "meaning": "standard-Z",
                "raw": {"format": "D24_UNORM_S8_UINT(129)", "bytes": w * h * 4, "sha256": "d" * 64, "row_order": "top_first"},
            }

        old_manifest = {
            "schema": "phonefarm/dataset-manifest@1",
            "dataset": "hm71-test",
            "version": "20261224",
            "render": {"depth_convention": "standard_z_gles"},
            "limitations": [
                "深度通道采用 OpenGL ES Standard-Z 约定（depth_convention=standard_z_gles）：0.0 为近平面。",
                "其他保留说明",
            ],
            "channels": {ch: it["format"] for ch, it in items.items()},
            "size_bytes": sum(it["bytes"] for it in items.values()),
            "compact": {"by": "HGamey/experiments dataset/export_compact.py", "raw_size_bytes": w * h * 4 * len(items)},
            "frames": [{
                "job": job,
                "frame": 3311,
                "scene": "chinju-forest",
                "segment": "burst-01",
                "camera_view": [float(x) for x in V.reshape(16)],
                "camera_proj": [float(x) for x in P_std.reshape(16)],
                "camera_vp": [float(x) for x in (P_std @ V).reshape(16)],
                "camera_zbuffer_params": [1.0 - f_far / n_near, f_far / n_near, (1.0 - f_far / n_near) / f_far, 1.0 / n_near],
                "camera_meta": {"reverse_z": False},
                "tiers": {tier: items},
            }],
        }
        old_m = self.work / "old_hm71.json"
        old_m.write_text(json.dumps(old_manifest, ensure_ascii=False), encoding="utf-8")

        out_dir = self.work / "repacked_full"
        out_m = self.work / "out_full" / "dataset-manifest.json"
        out_r = self.work / "out_full" / "README.md"
        out_rep = self.work / "out_full" / "repack-report.json"
        prefix = "repack/hm71-v3/frames"

        report = repack_compact.repack_manifest(
            old_manifest_path=old_m,
            src_stage=src_stage,
            out_dir=out_dir,
            archive_prefix=prefix,
            out_manifest_path=out_m,
            out_readme_path=out_r,
            out_report_path=out_rep,
            workers=2,
            split_rgba_channels=True,
            unify_depth_reverse_z=has_exr,
            png_compress_level=3,
        )
        self.assertTrue(report["bit_exact"])
        self.assertEqual(report["png_compress_level"], 3)
        self.assertEqual(report["sidecar_files"], 3)
        doc = json.loads(out_m.read_text(encoding="utf-8"))
        fr = doc["frames"][0]
        t_out = fr["tiers"][tier]
        # tonemapped (already RGB) and ui_layer (genuine RGBA) untouched
        self.assertEqual(t_out["tonemapped"]["path"], f"archive:frames/{fname}/{tier}/tonemapped.png")
        self.assertEqual(t_out["ui_layer"]["path"], f"archive:frames/{fname}/{tier}/ui_layer.png")
        for ch, orig in [("albedo", alb), ("normal", norm), ("material", mat)]:
            self.assertEqual(t_out[ch]["format"], "PNG 8 位 RGB")
            self.assertEqual(t_out[ch]["path"], f"archive:{prefix}/{fname}/{tier}/{ch}.png")
            self.assertEqual(t_out[ch]["alpha_sidecar"], f"{tier}/{ch}_alpha.png")
            sc = t_out[f"{ch}_alpha"]
            self.assertEqual(sc["format"], "PNG 8 位灰度")
            self.assertEqual(sc["raw_channel"], ch)
            self.assertEqual(sc["path"], f"archive:{prefix}/{fname}/{tier}/{ch}_alpha.png")
            with Image.open(out_dir / fname / tier / f"{ch}.png") as im_rgb:
                self.assertEqual(im_rgb.mode, "RGB")
                rgb_arr = np.asarray(im_rgb)
            with Image.open(out_dir / fname / tier / f"{ch}_alpha.png") as im_a:
                self.assertEqual(im_a.mode, "L")
                a_arr = np.asarray(im_a)
            np.testing.assert_array_equal(np.dstack([rgb_arr, a_arr]), orig)
        if has_exr:
            self.assertEqual(report["depth_converted_files"], 1)
            self.assertEqual(doc["render"]["depth_convention"], "reverse_z")
            self.assertEqual(doc["render"]["depth_converted_from"], "standard_z_gles")
            self.assertEqual(doc["limitations"], ["其他保留说明"])
            self.assertEqual(fr["depth_convention"], "reverse_z")
            self.assertEqual(fr["depth_converted_from"], "standard_z_gles")
            self.assertTrue(fr["camera_meta"]["reverse_z"])
            self.assertEqual(t_out["depth"]["depth_convention"], "reverse_z")
            self.assertIn("standard_z_gles", out_r.read_text(encoding="utf-8"))
            self.assertTrue(camera_pose_qc.check_pose_algebra(fr, width=w, height=h)["ok"])
            with export_compact.OpenEXR.File(str(out_dir / fname / tier / "depth.exr"), separate_channels=True) as exr:
                np.testing.assert_array_equal(exr.channels()["Y"].pixels, (np.float32(1.0) - d_std).astype(np.float32))

    def test_ue5_10bit_normal_exr_and_skin_mask_and_exclude_frames_pair_cascade(self):
        """P0 #1 & #4: UE5 10-bit normal.exr must NEVER enter PNG split; material GBufferB.a skin/hair/eye IDs
        (22/16/18/6/34) preserved losslessly; Reverse-Z depth (Y+S) untouched; --exclude-frames cleanly drops
        target + paired previous/previous_of frames and updates manifest totals & scene_frame_counts."""
        has_exr = export_compact.OpenEXR is not None
        rng = np.random.default_rng(77)
        w, h = 16, 8
        tier = f"{w}x{h}"
        job = "deadbeef1234"
        src_stage = self.work / "src_ue5"

        def make_frame(fnum, scene, extra=None):
            fname = f"{job[:8]}-{fnum}"
            tdir = src_stage / fname / tier
            tdir.mkdir(parents=True, exist_ok=True)
            alb = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
            alb[..., 3] = rng.choice([128, 200, 255], size=(h, w)).astype(np.uint8)
            mat = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
            # UE5 GBufferB.a ShadingModelID: face skin 22, body skin 16, neck 18, eye 6, hair 34
            skin_ids = np.array([0, 1, 6, 16, 18, 22, 34, 38], dtype=np.uint8)
            mat[..., 3] = skin_ids[np.arange(h * w) % len(skin_ids)].reshape(h, w)
            ui = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
            ui[..., 3] = 0
            ui[0, 0, 3] = 255
            uil = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
            items = {}
            for ch, arr in (("albedo", alb), ("material", mat), ("ui", ui), ("ui_layer", uil)):
                p = tdir / f"{ch}.png"
                Image.fromarray(arr).save(p, format="PNG")
                b = p.read_bytes()
                items[ch] = {
                    "path": f"archive:frames/{fname}/{tier}/{ch}.png",
                    "file": f"{tier}/{ch}.png",
                    "bytes": len(b),
                    "sha256": hashlib.sha256(b).hexdigest(),
                    "format": "PNG 8 位 RGBA",
                    "size": [w, h],
                    "row_order": "top_first",
                    "meaning": f"old {ch}",
                    "raw": {"format": "R8G8B8A8_UNORM(37)", "bytes": w * h * 4, "sha256": "a" * 64, "row_order": "top_first"},
                }
            # UE5 10-bit normal.exr (format is OpenEXR, MUST NOT enter _repack_one_png!)
            norm_path = tdir / "normal.exr"
            if has_exr:
                export_compact.write_exr(
                    norm_path,
                    {c: rng.uniform(0.0, 1.0, (h, w)).astype(np.float32) for c in "RGBA"},
                    np.float32,
                )
            else:
                norm_path.write_bytes(b"FAKE_EXR_NORMAL_10BIT")
            nb = norm_path.read_bytes()
            items["normal"] = {
                "path": f"archive:frames/{fname}/{tier}/normal.exr",
                "file": f"{tier}/normal.exr",
                "bytes": len(nb),
                "sha256": hashlib.sha256(nb).hexdigest(),
                "format": "OpenEXR ZIP, R G B A float32",
                "size": [w, h],
                "row_order": "top_first",
                "meaning": "UE5 10-bit GBufferA normal",
                "raw": {"format": "A2B10G10R10_UNORM_PACK32(64)", "bytes": w * h * 4, "sha256": "b" * 64, "row_order": "top_first"},
            }
            # UE5 Reverse-Z depth.exr with stencil S (MUST stay untouched even with unify_depth_reverse_z=True)
            depth_path = tdir / "depth.exr"
            if has_exr:
                export_compact.write_exr(
                    depth_path,
                    {
                        "Y": np.full((h, w), 0.05, dtype=np.float32),
                        "S": np.full((h, w), 7.0, dtype=np.float32),
                    },
                    np.float32,
                )
            else:
                depth_path.write_bytes(b"FAKE_EXR_REVZ_DEPTH")
            db = depth_path.read_bytes()
            items["depth"] = {
                "path": f"archive:frames/{fname}/{tier}/depth.exr",
                "file": f"{tier}/depth.exr",
                "bytes": len(db),
                "sha256": hashlib.sha256(db).hexdigest(),
                "format": "OpenEXR ZIP, Y S float32",
                "size": [w, h],
                "row_order": "top_first",
                "meaning": "reverse-Z",
                "raw": {"format": "D24_UNORM_S8_UINT(129)", "bytes": w * h * 4, "sha256": "c" * 64, "row_order": "top_first"},
            }
            entry = {
                "job": job,
                "frame": fnum,
                "scene": scene,
                "segment": "burst",
                "tiers": {tier: items},
            }
            if extra:
                entry.update(extra)
            return entry, mat

        f10, mat10 = make_frame(10, "street")
        f20, _ = make_frame(20, "alley", {"previous_of": 21})
        f21, _ = make_frame(21, "alley", {"previous": 20})
        old_manifest = {
            "schema": "phonefarm/dataset-manifest@1",
            "dataset": "yh-ue5-test",
            "version": "20261224",
            "jobs": [job],
            "scenes": ["street", "alley"],
            "scene_frame_counts": {"street": 1, "alley": 2},
            "previous_frames": {"pairs": 1},
            "channels": {ch: it["format"] for ch, it in f10["tiers"][tier].items()},
            "size_bytes": sum(it["bytes"] for fr in (f10, f20, f21) for it in fr["tiers"][tier].values()),
            "compact": {"by": "HGamey/experiments dataset/export_compact.py", "raw_size_bytes": 999999},
            "frames": [f10, f20, f21],
        }
        old_m = self.work / "old_ue5.json"
        old_m.write_text(json.dumps(old_manifest, ensure_ascii=False), encoding="utf-8")
        # Exclude frame 21 only -> frame 20 (previous_of=21) must cascade-exclude cleanly!
        excl_file = self.work / "exclude.txt"
        excl_file.write_text(f"# bad frame from RT1\n{job[:8]}-21  native_history\n", encoding="utf-8")

        out_dir = self.work / "repacked_ue5"
        out_m = self.work / "out_ue5" / "dataset-manifest.json"
        out_r = self.work / "out_ue5" / "README.md"
        out_rep = self.work / "out_ue5" / "repack-report.json"
        report = repack_compact.repack_manifest(
            old_manifest_path=old_m,
            src_stage=src_stage,
            out_dir=out_dir,
            archive_prefix="repack/ue5-v2/frames",
            out_manifest_path=out_m,
            out_readme_path=out_r,
            out_report_path=out_rep,
            workers=1,
            split_rgba_channels=True,
            unify_depth_reverse_z=has_exr,
            exclude_frames=excl_file,
        )
        self.assertEqual(report["frames"], 1)
        self.assertEqual(report["excluded_frames"], 2)
        self.assertEqual(report["excluded_frame_names"], [f"{job[:8]}-20", f"{job[:8]}-21"])
        self.assertEqual(report["excluded_pair_cascaded"], [f"{job[:8]}-20"])
        self.assertEqual(report["depth_converted_files"], 0)

        doc = json.loads(out_m.read_text(encoding="utf-8"))
        self.assertEqual(len(doc["frames"]), 1)
        self.assertEqual(doc["frames"][0]["frame"], 10)
        self.assertEqual(doc["scene_frame_counts"], {"street": 1})
        self.assertEqual(doc["scenes"], ["street"])
        self.assertEqual(doc["previous_frames"]["pairs"], 0)
        self.assertEqual(doc["compact"]["raw_size_bytes"], w * h * 4 * 6)
        t_out = doc["frames"][0]["tiers"][tier]
        # normal.exr and Reverse-Z depth.exr were NOT touched (still original archive paths)
        self.assertEqual(t_out["normal"]["path"], f"archive:frames/{job[:8]}-10/{tier}/normal.exr")
        self.assertEqual(t_out["depth"]["path"], f"archive:frames/{job[:8]}-10/{tier}/depth.exr")
        # ui_layer kept RGBA; albedo/material/ui split to pure RGB + grayscale sidecar
        self.assertEqual(t_out["ui_layer"]["format"], "PNG 8 位 RGBA")
        for ch in ("albedo", "material", "ui"):
            self.assertEqual(t_out[ch]["format"], "PNG 8 位 RGB")
            self.assertEqual(t_out[f"{ch}_alpha"]["format"], "PNG 8 位灰度")
        with Image.open(out_dir / f"{job[:8]}-10" / tier / "material_alpha.png") as sc_im:
            self.assertEqual(sc_im.mode, "L")
            np.testing.assert_array_equal(np.asarray(sc_im), mat10[..., 3])

    def test_repack_real_ihdr_mislabeled_rgba_depth_conflict_and_unverified_reuse(self):
        # 1. Real PNG IHDR is RGBA even though old manifest falsely says format="PNG 8 位 RGB" -> MUST still split!
        w, h = 16, 8
        job = "cafebabe0001"
        fname = f"{job[:8]}-42"
        tier = f"{w}x{h}"
        stage = self.work / "stage_ihdr"
        tdir = stage / fname / tier
        tdir.mkdir(parents=True)
        rgba = self.rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
        rgba[..., 3] = self.rng.choice([0, 128, 255], (h, w))
        b = _save_png_bytes(rgba, "RGBA")
        (tdir / "albedo.png").write_bytes(b)
        m_path = self.work / "m_ihdr.json"
        m_path.write_text(json.dumps({
            "frames": [{
                "job": job, "frame": 42, "tiers": {tier: {
                    "albedo": {
                        "path": f"archive:frames/{fname}/{tier}/albedo.png",
                        "file": f"{tier}/albedo.png",
                        "format": "PNG 8 位 RGB",  # LIE! Real disk IHDR is colorType=6 (RGBA)
                        "size": [w, h], "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(),
                        "raw": {"format": "R8G8B8A8_UNORM", "bytes": w * h * 4, "sha256": "a" * 64},
                    }
                }}
            }]
        }), encoding="utf-8")
        rep = repack_compact.repack_manifest(
            old_manifest_path=m_path, src_stage=stage, out_dir=self.work / "out_ihdr",
            archive_prefix="repack/ihdr/frames",
            out_manifest_path=self.work / "out_ihdr_m.json",
            out_readme_path=self.work / "out_ihdr_r.md",
            out_report_path=self.work / "out_ihdr_rep.json",
            workers=1, split_rgba_channels=True,
        )
        self.assertEqual(rep["rewritten_files"], 1)
        self.assertEqual(rep["sidecar_files"], 1)
        self.assertTrue(rep["bit_exact"])
        with Image.open(self.work / "out_ihdr" / fname / tier / "albedo.png") as im:
            self.assertEqual(im.mode, "RGB")

        # 2. Default backward-compatible mode (partial staging of tonemapped only):
        #    keeps bit_exact=True for rewritten/staged files while explicitly reporting all_reused_verified=False;
        #    strict --require-reused-verified raises RepackError fail-closed, and corrupted staged reused file ALWAYS raises!
        empty_stage = self.work / "empty_stage"
        empty_stage.mkdir()
        old_missing = self.work / "old_missing.json"
        old_missing.write_text(json.dumps({
            "frames": [{
                "job": "fixture", "frame": 1, "tiers": {"2x1": {
                    "depth": {
                        "path": "archive:frames/nonexistent/2x1/depth.exr",
                        "format": "OpenEXR ZIP, Y float32",
                        "depth_convention": "reverse_z",
                        "size": [2, 1], "bytes": 37, "sha256": "0" * 64,
                    }
                }}
            }]
        }), encoding="utf-8")
        rep_unv = repack_compact.repack_manifest(
            old_manifest_path=old_missing, src_stage=empty_stage, out_dir=self.work / "out_unv",
            archive_prefix="repack/unv/frames",
            out_manifest_path=self.work / "out_unv_m.json",
            out_readme_path=self.work / "out_unv_r.md",
            out_report_path=self.work / "out_unv_rep.json",
            workers=1, split_rgba_channels=True, unify_depth_reverse_z=(export_compact.OpenEXR is not None),
        )
        self.assertTrue(rep_unv["bit_exact"])
        self.assertFalse(rep_unv["all_reused_verified"])
        self.assertEqual(rep_unv["reused_unverified_files"], 1)
        self.assertEqual(rep_unv["verified_files"], 0)

        with self.assertRaisesRegex(repack_compact.RepackError, "require-reused-verified"):
            repack_compact.repack_manifest(
                old_manifest_path=old_missing, src_stage=empty_stage, out_dir=self.work / "out_unv_strict",
                archive_prefix="repack/unv/frames",
                out_manifest_path=self.work / "out_unv_s_m.json",
                out_readme_path=self.work / "out_unv_s_r.md",
                out_report_path=self.work / "out_unv_s_rep.json",
                workers=1, split_rgba_channels=True, require_reused_verified=True,
            )

        # Staged reused file with tampered sha256 ALWAYS raises RepackError even in default mode!
        corrupt_stage = self.work / "corrupt_stage"
        (corrupt_stage / "fixture-1" / "2x1").mkdir(parents=True)
        (corrupt_stage / "fixture-1" / "2x1" / "depth.exr").write_bytes(b"X" * 37)
        with self.assertRaisesRegex(repack_compact.RepackError, "sha256"):
            repack_compact.repack_manifest(
                old_manifest_path=old_missing, src_stage=corrupt_stage, out_dir=self.work / "out_corrupt",
                archive_prefix="repack/unv/frames",
                out_manifest_path=self.work / "out_c_m.json",
                out_readme_path=self.work / "out_c_r.md",
                out_report_path=self.work / "out_c_rep.json",
                workers=1, split_rgba_channels=True,
            )

        # 4. Reused file missing sha256 in manifest (replaced with arbitrary 37 bytes)
        # MUST be marked unverified (all_reused_verified=False) and rejected under require_reused_verified=True!
        old_nosha = self.work / "old_nosha.json"
        old_nosha.write_text(json.dumps({
            "frames": [{
                "job": "fixture", "frame": 1, "tiers": {"2x1": {
                    "depth": {
                        "path": "archive:frames/fixture-1/2x1/depth.exr",
                        "format": "OpenEXR ZIP, Y float32",
                        "depth_convention": "reverse_z",
                        "size": [2, 1], "bytes": 37,
                    }
                }}
            }]
        }), encoding="utf-8")
        rep_nosha = repack_compact.repack_manifest(
            old_manifest_path=old_nosha, src_stage=corrupt_stage, out_dir=self.work / "out_nosha",
            archive_prefix="repack/nosha/frames",
            out_manifest_path=self.work / "out_ns_m.json",
            out_readme_path=self.work / "out_ns_r.md",
            out_report_path=self.work / "out_ns_rep.json",
            workers=1, split_rgba_channels=True,
        )
        self.assertTrue(rep_nosha["bit_exact"])
        self.assertFalse(rep_nosha["all_reused_verified"])
        self.assertEqual(rep_nosha["reused_unverified_files"], 1)
        self.assertEqual(rep_nosha["reused_verified_files"], 0)
        with self.assertRaisesRegex(repack_compact.RepackError, "require-reused-verified"):
            repack_compact.repack_manifest(
                old_manifest_path=old_nosha, src_stage=corrupt_stage, out_dir=self.work / "out_nosha_strict",
                archive_prefix="repack/nosha/frames",
                out_manifest_path=self.work / "out_nss_m.json",
                out_readme_path=self.work / "out_nss_r.md",
                out_report_path=self.work / "out_nss_rep.json",
                workers=1, split_rgba_channels=True, require_reused_verified=True,
            )

        # 5. RGB PNG with tRNS transparency chunk and missing sha256 in manifest
        # enters _repack_one_png reuse path -> MUST be marked unverified in default mode and rejected in strict mode!
        trns_stage = self.work / "trns_stage"
        trns_dir = trns_stage / "fixture-1" / "2x1"
        trns_dir.mkdir(parents=True)
        rgb_arr = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
        trns_path = trns_dir / "albedo.png"
        Image.fromarray(rgb_arr, mode="RGB").save(trns_path, format="PNG", transparency=(1, 2, 3))
        trns_bytes = trns_path.read_bytes()
        old_trns = self.work / "old_trns.json"
        old_trns.write_text(json.dumps({
            "frames": [{
                "job": "fixture", "frame": 1, "tiers": {"2x1": {
                    "albedo": {
                        "path": "archive:frames/fixture-1/2x1/albedo.png",
                        "file": "2x1/albedo.png",
                        "format": "PNG 8 位 RGB",
                        "size": [2, 1], "bytes": len(trns_bytes),
                        "raw": {"format": "R8G8B8A8_UNORM", "bytes": 8, "sha256": "a" * 64},
                    }
                }}
            }]
        }), encoding="utf-8")
        rep_trns = repack_compact.repack_manifest(
            old_manifest_path=old_trns, src_stage=trns_stage, out_dir=self.work / "out_trns",
            archive_prefix="repack/trns/frames",
            out_manifest_path=self.work / "out_trns_m.json",
            out_readme_path=self.work / "out_trns_r.md",
            out_report_path=self.work / "out_trns_rep.json",
            workers=1, split_rgba_channels=True,
        )
        self.assertTrue(rep_trns["bit_exact"])
        self.assertFalse(rep_trns["all_reused_verified"])
        self.assertEqual(rep_trns["reused_verified_files"], 0)
        self.assertEqual(rep_trns["reused_unverified_files"], 1)
        with self.assertRaisesRegex(repack_compact.RepackError, "require-reused-verified"):
            repack_compact.repack_manifest(
                old_manifest_path=old_trns, src_stage=trns_stage, out_dir=self.work / "out_trns_strict",
                archive_prefix="repack/trns/frames",
                out_manifest_path=self.work / "out_trns_s_m.json",
                out_readme_path=self.work / "out_trns_s_r.md",
                out_report_path=self.work / "out_trns_s_rep.json",
                workers=1, split_rgba_channels=True, require_reused_verified=True,
            )

    def test_repack_strict_failure_preserves_prior_outputs_and_rejects_invalid_explicit_sha(self):
        """(1) Failing a strict rerun into an existing out_dir MUST NOT overwrite previously committed files
        (both for missing staged reuse and for missing-SHA RGB+tRNS reuse, workers=1 and workers=2);
        (2) Explicitly provided invalid/empty sha256 (e.g. 123 or "") on a rewritten RGBA PNG MUST fail-closed."""
        w, h = 16, 8
        job = "feedface1234"
        fname = f"{job[:8]}-77"
        tier = f"{w}x{h}"

        # Initial clean repack into out_dir (tonemapped RGBA + reused albedo RGB)
        stage1 = self.work / "atomic_stage1"
        tdir1 = stage1 / fname / tier
        tdir1.mkdir(parents=True)
        tm1 = self.rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
        tm1[..., 3] = 0
        alb1 = self.rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        tm1_b = _save_png_bytes(tm1, "RGBA")
        alb1_b = _save_png_bytes(alb1, "RGB")
        (tdir1 / "tonemapped.png").write_bytes(tm1_b)
        (tdir1 / "albedo.png").write_bytes(alb1_b)

        m1 = self.work / "atomic_m1.json"
        m1.write_text(json.dumps({
            "frames": [{
                "job": job, "frame": 77, "tiers": {tier: {
                    "tonemapped": {
                        "path": f"archive:frames/{fname}/{tier}/tonemapped.png", "file": f"{tier}/tonemapped.png",
                        "format": "PNG 8 位 RGBA", "size": [w, h], "bytes": len(tm1_b),
                        "sha256": hashlib.sha256(tm1_b).hexdigest(),
                        "raw": {"format": "R8G8B8A8_UNORM", "bytes": w * h * 4, "sha256": "a" * 64},
                    },
                    "albedo": {
                        "path": f"archive:frames/{fname}/{tier}/albedo.png", "file": f"{tier}/albedo.png",
                        "format": "PNG 8 位 RGB", "size": [w, h], "bytes": len(alb1_b),
                        "sha256": hashlib.sha256(alb1_b).hexdigest(),
                        "raw": {"format": "R8G8B8A8_UNORM", "bytes": w * h * 4, "sha256": "b" * 64},
                    },
                }}
            }]
        }), encoding="utf-8")

        out_dir = self.work / "atomic_out"
        out_m = self.work / "atomic_out_m.json"
        out_r = self.work / "atomic_out_r.md"
        out_rep = self.work / "atomic_out_rep.json"

        rep1 = repack_compact.repack_manifest(
            old_manifest_path=m1, src_stage=stage1, out_dir=out_dir,
            archive_prefix="repack/atomic/frames",
            out_manifest_path=out_m, out_readme_path=out_r, out_report_path=out_rep,
            workers=1, split_rgba_channels=True, require_reused_verified=True,
        )
        self.assertTrue(rep1["bit_exact"] and rep1["all_reused_verified"])
        committed_tm_bytes = (out_dir / fname / tier / "tonemapped.png").read_bytes()
        committed_manifest_text = out_m.read_text(encoding="utf-8")

        # Rerun into SAME out_dir with DIFFERENT tonemapped.png (valid SHA) + (a) missing albedo or (b) RGB+tRNS albedo without SHA
        tm2 = self.rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
        tm2[..., 3] = 0
        tm2_b = _save_png_bytes(tm2, "RGBA")

        for mode_label, workers in (("missing_reuse", 1), ("missing_reuse", 2), ("trns_nosha", 1), ("trns_nosha", 2)):
            stage2 = self.work / f"atomic_stage2_{mode_label}_{workers}"
            tdir2 = stage2 / fname / tier
            tdir2.mkdir(parents=True)
            (tdir2 / "tonemapped.png").write_bytes(tm2_b)
            alb_entry = {
                "path": f"archive:frames/{fname}/{tier}/albedo.png", "file": f"{tier}/albedo.png",
                "format": "PNG 8 位 RGB", "size": [w, h], "bytes": len(alb1_b),
                "raw": {"format": "R8G8B8A8_UNORM", "bytes": w * h * 4, "sha256": "b" * 64},
            }
            if mode_label == "trns_nosha":
                Image.fromarray(alb1, mode="RGB").save(tdir2 / "albedo.png", format="PNG", transparency=(1, 2, 3))
                alb_entry["bytes"] = (tdir2 / "albedo.png").stat().st_size
            else:
                alb_entry["sha256"] = hashlib.sha256(alb1_b).hexdigest()
            m2 = self.work / f"atomic_m2_{mode_label}_{workers}.json"
            m2.write_text(json.dumps({
                "frames": [{
                    "job": job, "frame": 77, "tiers": {tier: {
                        "tonemapped": {
                            "path": f"archive:frames/{fname}/{tier}/tonemapped.png", "file": f"{tier}/tonemapped.png",
                            "format": "PNG 8 位 RGBA", "size": [w, h], "bytes": len(tm2_b),
                            "sha256": hashlib.sha256(tm2_b).hexdigest(),
                            "raw": {"format": "R8G8B8A8_UNORM", "bytes": w * h * 4, "sha256": "a" * 64},
                        },
                        "albedo": alb_entry,
                    }}
                }]
            }), encoding="utf-8")
            with self.assertRaisesRegex(repack_compact.RepackError, "require-reused-verified"):
                repack_compact.repack_manifest(
                    old_manifest_path=m2, src_stage=stage2, out_dir=out_dir,
                    archive_prefix="repack/atomic/frames",
                    out_manifest_path=out_m, out_readme_path=out_r, out_report_path=out_rep,
                    workers=workers, split_rgba_channels=True, require_reused_verified=True,
                )
            # Prior committed tonemapped.png and manifest MUST remain byte-for-byte untouched!
            self.assertEqual((out_dir / fname / tier / "tonemapped.png").read_bytes(), committed_tm_bytes)
            self.assertEqual(out_m.read_text(encoding="utf-8"), committed_manifest_text)

        # Explicitly invalid/empty/whitespace-padded sha256 (123, "", "   ", "123", valid+trailing space) MUST raise RepackError
        # on BOTH rewritten RGBA PNGs AND reused RGB PNGs (ensuring exact parity with downstream delivery_audit)!
        valid_tm1_sha = hashlib.sha256(tm1_b).hexdigest()
        valid_alb1_sha = hashlib.sha256(alb1_b).hexdigest()
        for bad_sha in (123, "", "   ", "123", valid_tm1_sha + " ", " " + valid_tm1_sha):
            m_bad = self.work / f"bad_sha_{abs(hash(bad_sha))}.json"
            m_bad.write_text(json.dumps({
                "frames": [{
                    "job": job, "frame": 77, "tiers": {tier: {
                        "tonemapped": {
                            "path": f"archive:frames/{fname}/{tier}/tonemapped.png", "file": f"{tier}/tonemapped.png",
                            "format": "PNG 8 位 RGBA", "size": [w, h], "bytes": len(tm1_b),
                            "sha256": bad_sha,
                            "raw": {"format": "R8G8B8A8_UNORM", "bytes": w * h * 4, "sha256": "a" * 64},
                        }
                    }}
                }]
            }), encoding="utf-8")
            with self.assertRaisesRegex(repack_compact.RepackError, "sha256"):
                repack_compact.repack_manifest(
                    old_manifest_path=m_bad, src_stage=stage1, out_dir=self.work / f"out_badsha_{abs(hash(bad_sha))}",
                    archive_prefix="repack/badsha/frames",
                    out_manifest_path=self.work / "bs_m.json", out_readme_path=self.work / "bs_r.md",
                    out_report_path=self.work / "bs_rep.json",
                    workers=1, split_rgba_channels=True,
                )

        # Reused RGB PNG with 65-char trailing-space sha256 MUST also raise RepackError!
        m_pad_reuse = self.work / "bad_sha_reuse_pad.json"
        m_pad_reuse.write_text(json.dumps({
            "frames": [{
                "job": job, "frame": 77, "tiers": {tier: {
                    "albedo": {
                        "path": f"archive:frames/{fname}/{tier}/albedo.png", "file": f"{tier}/albedo.png",
                        "format": "PNG 8 位 RGB", "size": [w, h], "bytes": len(alb1_b),
                        "sha256": valid_alb1_sha + " ",
                        "raw": {"format": "R8G8B8A8_UNORM", "bytes": w * h * 4, "sha256": "b" * 64},
                    }
                }}
            }]
        }), encoding="utf-8")
        with self.assertRaisesRegex(repack_compact.RepackError, "sha256"):
            repack_compact.repack_manifest(
                old_manifest_path=m_pad_reuse, src_stage=stage1, out_dir=self.work / "out_pad_reuse",
                archive_prefix="repack/pad/frames",
                out_manifest_path=self.work / "pr_m.json", out_readme_path=self.work / "pr_r.md",
                out_report_path=self.work / "pr_rep.json",
                workers=1, split_rgba_channels=True, require_reused_verified=True,
            )

        # 3. Channel reverse_z vs frame standard_z_gles conflict -> fail-closed RepackError!
        old_conflict = self.work / "old_conflict.json"
        old_conflict.write_text(json.dumps({
            "frames": [{
                "job": "fixture", "frame": 1, "depth_convention": "standard_z_gles",
                "tiers": {"2x1": {
                    "depth": {
                        "path": "archive:frames/fixture-1/2x1/depth.exr",
                        "format": "OpenEXR ZIP, Y float32",
                        "depth_convention": "reverse_z",
                        "size": [2, 1], "bytes": 37, "sha256": "0" * 64,
                    }
                }}
            }]
        }), encoding="utf-8")
        with self.assertRaisesRegex(repack_compact.RepackError, "深度约定冲突"):
            repack_compact.repack_manifest(
                old_manifest_path=old_conflict, src_stage=stage1, out_dir=self.work / "out_conf",
                archive_prefix="repack/conf/frames",
                out_manifest_path=self.work / "out_conf_m.json",
                out_readme_path=self.work / "out_conf_r.md",
                out_report_path=self.work / "out_conf_rep.json",
                workers=1, split_rgba_channels=True,
            )


if __name__ == "__main__":
    unittest.main()
