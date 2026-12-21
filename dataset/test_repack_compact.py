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


if __name__ == "__main__":
    unittest.main()
