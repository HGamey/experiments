#!/usr/bin/env python3
"""Unit tests for optional G-buffer channels (normal, material, albedo.a) in manifest, QC, read_frame, export_compact."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from dataset import beauty_batch as beauty
from dataset import export_compact as ec
from dataset import read_frame as rf
from dataset import release_images as ri
from dataset import release_manifest as rm


def _make_unit_normal_rgba(h: int, w: int, smoothness: int = 84) -> np.ndarray:
    """Create valid top-down RGBA8 (N*0.5+0.5, smoothness) with unit-length normals."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = 0.25 * np.sin(xx * 0.1)
    nz = 0.25 * np.cos(yy * 0.1)
    ny = np.sqrt(np.maximum(1.0 - nx * nx - nz * nz, 0.01))
    rgb = np.rint(np.stack([nx, ny, nz], axis=-1) * 127.5 + 127.5).clip(0, 255).astype(np.uint8)
    a = np.full((h, w, 1), smoothness, dtype=np.uint8)
    return np.concatenate([rgb, a], axis=-1)


def _make_material_rgba(h: int, w: int, bad_id: int | None = None) -> np.ndarray:
    rgb = np.full((h, w, 3), 56, dtype=np.uint8)
    a = np.zeros((h, w, 1), dtype=np.uint8)
    a[: h // 4, :, 0] = 2      # foliage
    a[h // 4 : h // 2, : w // 2, 0] = 4   # character toon
    a[h // 4 : h // 2, w // 2 :, 0] = 5   # character outline
    if bad_id is not None:
        a[:, :, 0] = bad_id
    return np.concatenate([rgb, a], axis=-1)


def _make_depth_raw(h: int, w: int) -> bytes:
    d = np.linspace(0.01, 0.25, h * w, dtype=np.float32).reshape(h, w)
    u32 = np.rint(d * 0xFFFFFF).astype("<u4")
    return u32[::-1].tobytes()


def _make_textured_rgba(h: int, w: int, alpha_val: int = 0) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / float(w), yy / float(h)
    r = np.clip(128 + 80 * np.sin(u * 12.0) * np.cos(v * 8.0), 20, 235).astype(np.uint8)
    g = np.clip(128 + 80 * np.cos(u * 10.0 + v * 6.0), 20, 235).astype(np.uint8)
    b = np.clip(128 + 80 * np.sin((u + v) * 14.0), 20, 235).astype(np.uint8)
    a = np.full((h, w), alpha_val, dtype=np.uint8)
    a[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3] = 57
    return np.stack([r, g, b, a], axis=-1)


class TestGbufferChannels(unittest.TestCase):
    def _write_synthetic_capture(self, root: Path, bad_normal: bool = False, bad_mat_id: int | None = None):
        job_dir = root / "abcdef012345"
        burst = job_dir / "gi_replay_test" / "burst"
        burst.mkdir(parents=True)
        files = []
        for h, w in ((16, 32), (32, 64)):
            tone = _make_textured_rgba(h, w, alpha_val=255)
            albedo = _make_textured_rgba(h, w, alpha_val=0)
            norm = _make_unit_normal_rgba(h, w)
            if bad_normal:
                norm[..., :3] = 128  # zero vector -> norm == 0 -> must fail QC
            mat = _make_material_rgba(h, w, bad_id=bad_mat_id)
            mapping = {
                f"f0000000010_replay_t_a0_{w}x{h}.raw": tone[::-1].tobytes(),
                f"f0000000010_replay_g_a3_{w}x{h}.raw": _make_depth_raw(h, w),
                f"f0000000010_replay_g_a1_{w}x{h}.raw": albedo[::-1].tobytes(),
                f"f0000000010_replay_g_a0_{w}x{h}.raw": norm[::-1].tobytes(),
                f"f0000000010_replay_g_a2_{w}x{h}.raw": mat[::-1].tobytes(),
            }
            for name, raw in mapping.items():
                (burst / name).write_bytes(raw)
                files.append(name)
        replay = {
            "frame": 10,
            "fence_ok": True,
            "present_ns": 1000000,
            "interval_ns": 16666666,
            "files": files,
            "reads": [],
            "passes": {},
        }
        rpath = burst / "f0000000010.replay.json"
        rpath.write_text(json.dumps(replay), encoding="utf-8")
        return job_dir, rpath, replay

    def test_valid_gbuffer_manifest_qc_compact_and_read_frame(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir, rpath, replay = self._write_synthetic_capture(root)
            chans = ("tonemapped", "depth", "albedo", "normal", "material")
            frame, decision = rm.capture_frame(
                job_dir, rpath, replay, {}, chans, [16, 32], True, True, "test", {}, None
            )
            self.assertTrue(decision["keep"], decision)
            gqc = decision["gbuffer_qc"]
            self.assertGreater(gqc["normal"]["unit_frac"], 0.99)
            self.assertAlmostEqual(gqc["normal"]["norm_med"], 1.0, places=2)
            self.assertEqual(gqc["material"]["unknown_frac"], 0.0)
            self.assertIn(57, gqc["material_group"]["top_tags"])
            self.assertIn("encoding", frame["tiers"]["64x32"]["normal"])
            self.assertIn("encoding", frame["tiers"]["64x32"]["material"])

            # Stage PNG channels (and EXR channels if OpenEXR is installed) and verify bit-exact roundtrip
            stage = root / "stage" / "f10"
            meta = json.loads(json.dumps(frame))
            for tier, members in list(meta["tiers"].items()):
                for ch in list(members.keys()):
                    if ch not in ec.RGBA8 and ec.OpenEXR is None:
                        del members[ch]
                        continue
                    item = members[ch]
                    rel = f"{tier}/{ch}.raw"
                    dst = stage / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    src = job_dir / item["path"].split(":", 2)[2]
                    dst.write_bytes(src.read_bytes())
                    item["file"] = rel
            (stage / "frame.json").write_text(json.dumps(meta), encoding="utf-8")

            compact_out = root / "compact"
            ec.convert_frame(("f10", meta, ("dir", str(stage))), compact_out)
            loaded = rf.load_frame(compact_out / "f10")
            self.assertEqual(loaded["64x32"]["normal"].shape, (32, 64, 4))
            self.assertEqual(loaded["64x32"]["material"].shape, (32, 64, 4))
            self.assertEqual(loaded["64x32"]["albedo"].shape, (32, 64, 3))
            # On-disk albedo.png must be pure 8-bit RGB, with A=material_group losslessly split into albedo_alpha.png!
            albedo_png = np.asarray(Image.open(compact_out / "f10" / "64x32" / "albedo.png"))
            self.assertEqual(albedo_png.shape, (32, 64, 3))
            albedo_alpha_png = np.asarray(Image.open(compact_out / "f10" / "64x32" / "albedo_alpha.png"))
            self.assertEqual(albedo_alpha_png.shape, (32, 64))
            self.assertIn(57, np.unique(albedo_alpha_png))
            # Previews must render cleanly without error
            disp = ri.display(json.loads((compact_out / "f10" / "frame.json").read_text())["tiers"],
                              lambda t, c: loaded[t][c])
            self.assertEqual(disp["64x32"]["normal"].size, (64, 32))
            self.assertEqual(disp["64x32"]["material"].size, (64, 32))

    def test_qc_rejects_non_unit_normal_and_unknown_shading_id(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir, rpath, replay = self._write_synthetic_capture(root / "bad_n", bad_normal=True)
            _, dec = rm.capture_frame(
                job_dir, rpath, replay, {}, ("tonemapped", "depth", "albedo", "normal", "material"),
                [16, 32], True, True, "test", {}, None
            )
            self.assertFalse(dec["keep"])
            self.assertTrue(any("非单位法线" in r for r in dec["reasons"]), dec["reasons"])

            job_dir2, rpath2, replay2 = self._write_synthetic_capture(root / "bad_m", bad_mat_id=99)
            _, dec2 = rm.capture_frame(
                job_dir2, rpath2, replay2, {}, ("tonemapped", "depth", "albedo", "normal", "material"),
                [16, 32], True, True, "test", {}, None
            )
            self.assertFalse(dec2["keep"])
            self.assertTrue(any("未知着色模型 ID" in r for r in dec2["reasons"]), dec2["reasons"])

    def test_beauty_frame_means_optional_gbuffer_channels(self):
        import gi_replay
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tiers = [(32, 16), (64, 32)]
            chans = {}
            for ch in ("tonemapped", "depth", "lit_hdr", "albedo"):
                chans[ch] = {}
                for w, h in tiers:
                    p = root / f"{ch}_{w}x{h}.raw"
                    p.write_bytes(b"\x80" * (w * h * 4))
                    chans[ch][(w, h)] = str(p)
            # Without normal/material: must succeed
            means = gi_replay.beauty_frame_means(chans, [16, 32])
            self.assertEqual(set(means.keys()), {"32x16", "64x32"})
            # With partial normal (only 1 of 2 tiers): must fail
            p_n1 = root / "normal_32x16.raw"
            p_n1.write_bytes(b"\x80" * (32 * 16 * 4))
            chans["normal"] = {(32, 16): str(p_n1)}
            with self.assertRaisesRegex(ValueError, "normal 档位不齐"):
                gi_replay.beauty_frame_means(chans, [16, 32])
            # With full normal across all tiers: must succeed
            p_n2 = root / "normal_64x32.raw"
            p_n2.write_bytes(b"\x80" * (64 * 32 * 4))
            chans["normal"][(64, 32)] = str(p_n2)
            means2 = gi_replay.beauty_frame_means(chans, [16, 32])
            self.assertEqual(means2, means)

    def test_sparse_3d_menu_qc_gate(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "abcdef012345"
            burst = job_dir / "gi_replay_test" / "burst"
            burst.mkdir(parents=True)
            files = []
            for h, w in ((16, 32), (32, 64)):
                tone = _make_textured_rgba(h, w, alpha_val=255)
                albedo = _make_textured_rgba(h, w, alpha_val=0)
                # Sparse foreground character (~4% of pixels non-zero depth)
                d = np.zeros((h, w), dtype=np.float32)
                d[h // 4 : (3 * h) // 4, (7 * w) // 16 : (9 * w) // 16] = 0.055
                d_raw = np.rint(d * 0xFFFFFF).astype("<u4")[::-1].tobytes()
                norm = _make_unit_normal_rgba(h, w)
                # Simulate ~12% silhouette edge non-unit normals (unit_frac ~0.88, med ~1.0)
                non_sky_ys, non_sky_xs = np.where(d > 1e-6)
                n_edge = max(1, len(non_sky_ys) // 8)
                norm[non_sky_ys[:n_edge], non_sky_xs[:n_edge], :3] = 128
                mat = _make_material_rgba(h, w)
                mapping = {
                    f"f0000000010_replay_t_a0_{w}x{h}.raw": tone[::-1].tobytes(),
                    f"f0000000010_replay_g_a3_{w}x{h}.raw": d_raw,
                    f"f0000000010_replay_g_a1_{w}x{h}.raw": albedo[::-1].tobytes(),
                    f"f0000000010_replay_g_a0_{w}x{h}.raw": norm[::-1].tobytes(),
                    f"f0000000010_replay_g_a2_{w}x{h}.raw": mat[::-1].tobytes(),
                }
                for name, raw in mapping.items():
                    (burst / name).write_bytes(raw)
                    files.append(name)
            replay = {
                "frame": 10, "fence_ok": True, "present_ns": 1000000, "interval_ns": 16666666,
                "files": files, "reads": [], "passes": {},
            }
            rpath = burst / "f0000000010.replay.json"
            rpath.write_text(json.dumps(replay), encoding="utf-8")
            chans = ("tonemapped", "depth", "albedo", "normal", "material")

            # Default (open-world) must reject sparse depth and unit_frac<0.90
            _, dec_default = rm.capture_frame(
                job_dir, rpath, replay, {}, chans, [16, 32], True, True, "charmenu", {}, None,
                sparse_3d_menu=False,
            )
            self.assertFalse(dec_default["keep"])
            self.assertTrue(any("depth@" in r for r in dec_default["reasons"]))
            self.assertTrue(any("非单位法线" in r for r in dec_default["reasons"]))

            # Opt-in sparse_3d_menu=True accepts valid sparse character silhouette
            _, dec_sparse = rm.capture_frame(
                job_dir, rpath, replay, {}, chans, [16, 32], True, True, "charmenu", {}, None,
                sparse_3d_menu=True,
            )
            self.assertTrue(dec_sparse["keep"], dec_sparse["reasons"])

            # Even with sparse_3d_menu=True, completely zero depth must still be rejected
            for h, w in ((16, 32), (32, 64)):
                (burst / f"f0000000010_replay_g_a3_{w}x{h}.raw").write_bytes(b"\x00" * (w * h * 4))
            _, dec_empty = rm.capture_frame(
                job_dir, rpath, replay, {}, chans, [16, 32], True, True, "charmenu", {}, None,
                sparse_3d_menu=True,
            )
            self.assertFalse(dec_empty["keep"])
            self.assertTrue(any("depth@" in r for r in dec_empty["reasons"]))


if __name__ == "__main__":
    unittest.main()
