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
                                "sha256": "b" * 64,
                                "format": "OpenEXR ZIP, R G B half",
                                "size": [w, h],
                                "row_order": "top_first",
                                "meaning": "lit_hdr",
                                "raw": {"format": "B10G11R11", "bytes": w * h * 4, "sha256": "c" * 64},
                            },
                            "depth": {
                                "path": f"archive:frames/{fname}/{tier}/depth.exr",
                                "bytes": 2000,
                                "sha256": "d" * 64,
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
        self.assertEqual(report["verified_files"], 1)
        self.assertEqual(report["rewritten_files"], 1)
        self.assertEqual(report["reused_files"], 2)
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


if __name__ == "__main__":
    unittest.main()
