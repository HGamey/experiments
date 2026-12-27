#!/usr/bin/env python3
"""Unit tests for dataset/spatial_proximity_fence.py and G-RT6 3D spatial fence integration."""

import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import adversarial_audit as aa  # noqa: E402
import delivery_audit as da  # noqa: E402
import spatial_proximity_fence as spf  # noqa: E402


def _save_png(path: Path, arr_rgb: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(arr_rgb.astype(np.uint8), mode="RGB")
    im.save(path, format="PNG")
    data = path.read_bytes()
    return len(data), hashlib.sha256(data).hexdigest()


def _make_scene_image(kind: str, idx: int, *, w=160, h=90):
    """Generate distinct deterministic synthetic scenes (including day/night illumination variants)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / float(w)
    yn = yy / float(h)
    shift = (idx % 6) * 0.008
    if kind == "lake_day":
        # Sky top, distant spire & mountain silhouette mid, reflective lake water bottom
        sky = np.stack([110 + 40 * (1 - yn), 165 + 45 * (1 - yn), 225 + 20 * (1 - yn)], axis=-1)
        ridge = yn > (0.44 + 0.08 * np.sin((xn + shift) * 9.0) + 0.05 * np.cos((xn + shift) * 21.0))
        spire = (np.abs(xn - (0.48 + shift)) < 0.045) & (yn > 0.22) & (yn < 0.62)
        water = yn > 0.62
        img = sky.copy()
        img[ridge] = np.stack([55 + 45 * xn, 125 + 35 * yn, 60 + 20 * xn], axis=-1)[ridge]
        img[spire] = np.array([180.0, 175.0, 165.0])
        ripple = 18.0 * np.sin(yn * 90.0 + xn * 25.0 + idx)
        img[water] = np.stack([60 + ripple, 120 + ripple, 175 + ripple], axis=-1)[water]
        return np.clip(img, 0, 255).astype(np.uint8)
    if kind == "lake_night":
        # Same geometric silhouette & edges as lake_day, heavily darkened + cool night color shift
        day = _make_scene_image("lake_day", idx, w=w, h=h).astype(np.float32)
        night = np.empty_like(day)
        night[..., 0] = day[..., 0] * 0.22 + 8.0
        night[..., 1] = day[..., 1] * 0.28 + 12.0
        night[..., 2] = day[..., 2] * 0.42 + 24.0
        return np.clip(night, 0, 255).astype(np.uint8)
    if kind == "lagoon_blue_a":
        # Blue-hour rocky cove scene A
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[..., 0] = 65 + 30 * np.sin((xn + shift) * 6.0) + 20 * yn
        img[..., 1] = 100 + 35 * np.cos((yn + shift) * 5.0) + 25 * (1 - yn)
        img[..., 2] = 145 + 40 * (1 - yn) + 20 * np.sin((xn + shift) * 11.0)
        cliff = (yn > 0.50 + 0.06 * np.sin(xn * 12.0)) & (xn < 0.55)
        img[cliff] = np.array([72.0, 92.0, 118.0])
        return np.clip(img, 0, 255).astype(np.uint8)
    if kind == "lagoon_blue_b":
        # Opposite shore of the same blue-hour cove (same palette, shifted geometry)
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[..., 0] = 66 + 28 * np.sin((xn + 0.15 + shift) * 6.0) + 20 * yn
        img[..., 1] = 101 + 33 * np.cos((yn + shift) * 5.0) + 24 * (1 - yn)
        img[..., 2] = 146 + 38 * (1 - yn) + 18 * np.sin((xn + 0.15 + shift) * 11.0)
        cliff = (yn > 0.52 + 0.06 * np.cos(xn * 11.0)) & (xn > 0.45)
        img[cliff] = np.array([74.0, 93.0, 119.0])
        return np.clip(img, 0, 255).astype(np.uint8)
    if kind == "warm_harbor":
        # Warm sunset wooden pier (distinct palette & geometry from blue-hour cove)
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[..., 0] = 205 - 55 * yn + 25 * np.cos(xn * 14.0 + idx * 0.4)
        img[..., 1] = 135 - 35 * yn + 20 * np.sin(yn * 18.0)
        img[..., 2] = 65 + 30 * (1 - yn)
        planks = (yn > 0.58) & (((xx.astype(int) + idx * 2) % 9) < 3)
        img[planks] = np.array([95.0, 58.0, 32.0])
        return np.clip(img, 0, 255).astype(np.uint8)
    if kind == "indoor_room_a":
        # Warm stone library interior with vertical bookshelves
        img = np.zeros((h, w, 3), dtype=np.float32)
        bars = ((xx.astype(int) + idx * 3) % 16) < 6
        img[..., 0] = np.where(bars, 165.0, 90.0) + 15 * yn
        img[..., 1] = np.where(bars, 115.0, 62.0) + 10 * xn
        img[..., 2] = np.where(bars, 65.0, 38.0)
        return np.clip(img, 0, 255).astype(np.uint8)
    if kind == "indoor_room_b":
        # Cool neon convenience store interior with horizontal shelves
        img = np.zeros((h, w, 3), dtype=np.float32)
        shelves = ((yy.astype(int) + idx * 2) % 14) < 5
        img[..., 0] = np.where(shelves, 42.0, 120.0)
        img[..., 1] = np.where(shelves, 175.0, 200.0)
        img[..., 2] = np.where(shelves, 225.0, 240.0)
        return np.clip(img, 0, 255).astype(np.uint8)
    # Default: unique seeded abstract forest/rock pattern
    rng = np.random.default_rng(abs(hash((kind, idx))) % (2**32))
    base = rng.integers(30, 220, size=(h // 6, w // 6, 3), dtype=np.uint8)
    return np.asarray(Image.fromarray(base).resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)


def _make_view_matrix(up_axis: int = 1):
    V = np.eye(4, dtype=np.float64)
    if up_axis == 2:
        # Z-up camera view matrix: row 1 (camera up in world) points along +Z
        V[0, :3] = [1.0, 0.0, 0.0]
        V[1, :3] = [0.0, 0.0, 1.0]
        V[2, :3] = [0.0, -1.0, 0.0]
    return V.reshape(-1).tolist()


def _build_posed_dataset(
    ds_dir: Path,
    *,
    game_id: str,
    poses,
    scene_kinds,
    segments=None,
    up_axis: int = 1,
    match_mode: str = "triple",
    extra_camera_meta=None,
    extra_meta=None,
):
    ds_dir.mkdir(parents=True, exist_ok=True)
    n = len(poses)
    if isinstance(scene_kinds, str):
        scene_kinds = [scene_kinds] * n
    if segments is None:
        segments = ["burst-01"] * n
    V = _make_view_matrix(up_axis=up_axis)
    for i in range(n):
        fdir = ds_dir / f"abcd1234-{1000 + i:04d}"
        arr = _make_scene_image(scene_kinds[i], i)
        nbytes, sha = _save_png(fdir / "160x90" / "tonemapped.png", arr)
        cmeta = {"match_mode": match_mode, "reverse_z": True}
        if extra_camera_meta:
            cmeta.update(extra_camera_meta)
        meta = {
            "frame": 1000 + i,
            "job": "abcd1234",
            "game_id": game_id,
            "segment": segments[i],
            "camera_pos": [float(v) for v in poses[i]],
            "camera_view": V,
            "camera_meta": cmeta,
            "tiers": {
                "160x90": {
                    "tonemapped": {
                        "file": "160x90/tonemapped.png",
                        "size": [160, 90],
                        "bytes": nbytes,
                        "sha256": sha,
                    }
                }
            },
        }
        if extra_meta:
            meta.update(extra_meta)
        (fdir / "frame.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ds_dir


class TestSpatialProximityFence(unittest.TestCase):
    def test_game_id_normalization_and_unit_up_axis_detection(self):
        self.assertEqual(spf.normalize_game_id("com.miHoYo.Yuanshen"), "gi")
        self.assertEqual(spf.normalize_game_id("GI"), "gi")
        self.assertEqual(spf.normalize_game_id("com.tencent.nrc"), "roco")
        self.assertEqual(spf.normalize_game_id("com.hottagames.yh.laohu"), "yh")
        self.assertEqual(spf.normalize_game_id("custom_game"), "custom_game")

        with tempfile.TemporaryDirectory() as td:
            # UE4 cm + Z-up via camera_view row 1 & ue4_u4fv_triple match_mode
            ds_ue4 = _build_posed_dataset(
                Path(td) / "roco-test-compact",
                game_id="com.tencent.nrc",
                poses=[[4500.0 + i * 20.0, 1200.0, 800.0] for i in range(6)],
                scene_kinds="lagoon_blue_a",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
            )
            sig_ue4 = spf.load_spatial_signatures_from_paths([ds_ue4])[0]
            self.assertEqual(sig_ue4["game_id"], "roco")
            self.assertEqual(sig_ue4["coord_mode"], "global_world")
            self.assertEqual(sig_ue4["meters_per_unit"], 0.01)
            self.assertEqual(sig_ue4["up_axis"], 2)

            # Unity meters + Y-up + floating_origin
            ds_gi = _build_posed_dataset(
                Path(td) / "gi-test-compact",
                game_id="com.miHoYo.Yuanshen",
                poses=[[1.0 + i * 0.2, 215.45, -1.5] for i in range(6)],
                scene_kinds="lake_day",
                up_axis=1,
                match_mode="triple",
            )
            sig_gi = spf.load_spatial_signatures_from_paths([ds_gi])[0]
            self.assertEqual(sig_gi["game_id"], "gi")
            self.assertEqual(sig_gi["coord_mode"], "floating_origin")
            self.assertEqual(sig_gi["meters_per_unit"], 1.0)
            self.assertEqual(sig_gi["up_axis"], 1)

            # Cross-game isolation: identical coordinates across different games MUST NOT compare!
            self.assertIsNone(spf.compare_spatial_proximity(sig_ue4, sig_gi))

    def test_global_world_opposite_shore_lagoon_vs_distinct_biome_and_vertical_layering(self):
        """Global-world UE4 (cm -> m, Z-up):
        (1) Opposite shore of same lagoon cove at 14.1m with shared palette -> FAIL;
        (2) Adjacent distinct biome at 9.6m with distinct palette & structure -> WARN (not FAIL!);
        (3) Upper plaza directly above harbor separated by 18m vertically (dZ=18m) -> PASS;
        (4) Direct same-spot recapture at 1.5m (even day/night low HSV) -> FAIL.
        """
        with tempfile.TemporaryDirectory() as td:
            ds_lagoon_west = _build_posed_dataset(
                Path(td) / "roco-west-cliff-lagoon-compact",
                game_id="com.tencent.nrc",
                poses=[[4500.0 + i * 30.0, 2000.0 + i * 25.0, 200.0] for i in range(10)],
                scene_kinds="lagoon_blue_a",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
            )
            # Opposite shore ~14.1m away (1410 cm), dZ = 4.5m (< 12m), same blue-hour cove palette -> FAIL!
            ds_lagoon_east = _build_posed_dataset(
                Path(td) / "roco-east-ridge-trail-compact",
                game_id="com.tencent.nrc",
                poses=[[4500.0 + i * 30.0, 670.0 + i * 25.0, 650.0] for i in range(10)],
                scene_kinds="lagoon_blue_b",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
            )
            # Adjacent distinct warm harbor pier ~9.6m away (960 cm), distinct palette & structure -> WARN, not FAIL!
            ds_warm_harbor = _build_posed_dataset(
                Path(td) / "roco-warm-harbor-pier-compact",
                game_id="com.tencent.nrc",
                poses=[[4500.0 + i * 30.0, 1050.0 + i * 25.0, 250.0] for i in range(10)],
                scene_kinds="warm_harbor",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
            )
            # Upper academy plaza directly above lagoon (horiz ~0m, dZ = 18.0m >= 12m!) -> PASS!
            ds_upper_plaza = _build_posed_dataset(
                Path(td) / "roco-upper-academy-plaza-compact",
                game_id="com.tencent.nrc",
                poses=[[4500.0 + i * 30.0, 2000.0 + i * 25.0, 2000.0] for i in range(10)],
                scene_kinds="lagoon_blue_a",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
            )
            # Direct same-spot recapture at 1.5m (150 cm) even with completely different night/warm lighting -> FAIL!
            ds_same_spot = _build_posed_dataset(
                Path(td) / "roco-west-cliff-night-reshot-compact",
                game_id="com.tencent.nrc",
                poses=[[4550.0 + i * 30.0, 2100.0 + i * 25.0, 220.0] for i in range(10)],
                scene_kinds="warm_harbor",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
            )

            sigs = {
                name: spf.load_spatial_signatures_from_paths([p])[0]
                for name, p in (
                    ("west", ds_lagoon_west),
                    ("east", ds_lagoon_east),
                    ("harbor", ds_warm_harbor),
                    ("plaza", ds_upper_plaza),
                    ("same", ds_same_spot),
                )
            }

            # 1. Opposite shore lagoon collision -> FAIL (symmetric A<->B!)
            r_we = spf.compare_spatial_proximity(sigs["west"], sigs["east"])
            r_ew = spf.compare_spatial_proximity(sigs["east"], sigs["west"])
            self.assertEqual(r_we["status"], "FAIL", r_we)
            self.assertEqual(r_we["status"], r_ew["status"])
            self.assertEqual(r_we["min_dist_3d_m"], r_ew["min_dist_3d_m"])
            self.assertEqual(r_we["best_segment_dist_3d_m"], r_ew["best_segment_dist_3d_m"])
            self.assertEqual(r_we["hsv_p90"], r_ew["hsv_p90"])
            self.assertGreater(r_we["min_dist_3d_m"], 10.0)
            self.assertLess(r_we["min_dist_3d_m"], 16.0)

            # 2. Adjacent distinct biome at 9.6m -> WARN (0 false-positive FAIL!)
            r_wh = spf.compare_spatial_proximity(sigs["west"], sigs["harbor"])
            self.assertEqual(r_wh["status"], "WARN", r_wh)

            # 3. Vertical elevation layering (18m vertical separation directly overhead) -> PASS!
            r_wp = spf.compare_spatial_proximity(sigs["west"], sigs["plaza"])
            self.assertEqual(r_wp["status"], "PASS", r_wp)
            self.assertGreaterEqual(r_wp["min_vertical_delta_m"], 17.5)

            # 4. Direct same-spot recapture (1.5m) -> FAIL even with different palette!
            r_ws = spf.compare_spatial_proximity(sigs["west"], sigs["same"])
            self.assertEqual(r_ws["status"], "FAIL", r_ws)

    def test_floating_origin_day_night_same_spot_vs_cross_nation_and_vertical_plaza(self):
        """Floating-origin Unity (Y-up meters):
        (1) Multi-segment candidate where burst-02 re-shoots exact same lake spot at night (0.30m) -> FAIL;
        (2) Cross-nation accidental XZ + Y coincidence (0.35m apart in chunk coords, unrelated edges) -> PASS/WARN (not FAIL);
        (3) Upper cathedral plaza (Y=251.57m) vs lower street (Y=221.0m, dY=30.57m) -> PASS!
        """
        with tempfile.TemporaryDirectory() as td:
            ds_lake_day = _build_posed_dataset(
                Path(td) / "gi-pan-starfell-lake-day-compact",
                game_id="com.miHoYo.Yuanshen",
                poses=[[1.5 + i * 0.15, 215.45, -2.0 + i * 0.12] for i in range(12)],
                scene_kinds="lake_day",
                segments=["burst-01"] * 12,
                up_axis=1,
            )
            # Multi-segment candidate: burst-01 is distinct canyon at Y=248m; burst-02 is night recapture at Y=215.15m (dY=0.30m)!
            poses_mixed = [[0.2 + i * 0.1, 248.25, -3.0] for i in range(8)] + [
                [1.5 + i * 0.15, 215.15, -2.0 + i * 0.12] for i in range(12)
            ]
            kinds_mixed = ["warm_harbor"] * 8 + ["lake_night"] * 12
            segs_mixed = ["burst-01"] * 8 + ["burst-02"] * 12
            ds_lake_night_mixed = _build_posed_dataset(
                Path(td) / "gi-starfell-gorge-lake-night-compact",
                game_id="com.miHoYo.Yuanshen",
                poses=poses_mixed,
                scene_kinds=kinds_mixed,
                segments=segs_mixed,
                up_axis=1,
            )
            # Cross-nation dataset at nearly identical chunk-local (X,Z) & Y=215.30m, totally unrelated geometry -> NOT FAIL!
            ds_other_nation = _build_posed_dataset(
                Path(td) / "gi-inazuma-forest-compact",
                game_id="com.miHoYo.Yuanshen",
                poses=[[1.5 + i * 0.15, 215.30, -2.0 + i * 0.12] for i in range(12)],
                scene_kinds="indoor_room_b",
                segments=["burst-01"] * 12,
                up_axis=1,
            )
            # Upper cathedral plaza (Y=251.57m) vs lower Mondstadt street (Y=221.0m, dY=30.57m) -> PASS!
            ds_lower_street = _build_posed_dataset(
                Path(td) / "gi-mondstadt-lower-street-compact",
                game_id="com.miHoYo.Yuanshen",
                poses=[[-1.0 + i * 0.2, 221.0, 0.5] for i in range(10)],
                scene_kinds="lake_day",
                up_axis=1,
            )
            ds_upper_plaza = _build_posed_dataset(
                Path(td) / "gi-cathedral-plaza-day-compact",
                game_id="com.miHoYo.Yuanshen",
                poses=[[-1.0 + i * 0.2, 251.57, 0.5] for i in range(10)],
                scene_kinds="lake_day",
                up_axis=1,
            )

            s_day, s_night, s_other, s_low, s_up = spf.load_spatial_signatures_from_paths(
                [ds_lake_day, ds_lake_night_mixed, ds_other_nation, ds_lower_street, ds_upper_plaza]
            )

            # 1. Night recapture of same Starfell Lake spot -> FAIL (symmetric!)
            r_dn = spf.compare_spatial_proximity(s_day, s_night)
            r_nd = spf.compare_spatial_proximity(s_night, s_day)
            self.assertEqual(r_dn["status"], "FAIL", r_dn)
            self.assertEqual(r_dn["status"], r_nd["status"])
            self.assertEqual(r_dn["best_segment_name"], r_nd["best_segment_name"])
            self.assertIn(r_dn["best_segment_name"], ("burst-01", "burst-02"))
            self.assertLessEqual(r_dn["min_dist_3d_m"], 0.35)
            self.assertLessEqual(r_dn["best_segment_dist_3d_m"], 0.35)

            # 2. Cross-nation coincidence with unrelated edges -> NOT FAIL (0 FP!)
            r_do = spf.compare_spatial_proximity(s_day, s_other)
            self.assertNotEqual(r_do["status"], "FAIL", r_do)

            # 3. Upper cathedral plaza vs lower street (30.57m vertical delta) -> PASS!
            r_lu = spf.compare_spatial_proximity(s_low, s_up)
            self.assertEqual(r_lu["status"], "PASS", r_lu)
            self.assertGreaterEqual(r_lu["min_vertical_delta_m"], 30.0)

    def test_indoor_local_origin_protection_and_same_room_catch(self):
        """Distinct indoor levels sharing local (0, 0, 0) origin MUST NOT FAIL; same indoor room MUST FAIL."""
        with tempfile.TemporaryDirectory() as td:
            ds_lib = _build_posed_dataset(
                Path(td) / "yh-favonius-library-indoor-compact",
                game_id="yh",
                poses=[[0.0 + i * 0.2, 1.5, 0.0] for i in range(8)],
                scene_kinds="indoor_room_a",
                up_axis=1,
                extra_meta={"is_indoor": True},
            )
            ds_mart = _build_posed_dataset(
                Path(td) / "yh-2four-mart-indoor-compact",
                game_id="yh",
                poses=[[0.0 + i * 0.2, 1.5, 0.0] for i in range(8)],
                scene_kinds="indoor_room_b",
                up_axis=1,
                extra_meta={"is_indoor": True},
            )
            ds_lib_dup = _build_posed_dataset(
                Path(td) / "yh-favonius-library-reshot-indoor-compact",
                game_id="yh",
                poses=[[0.1 + i * 0.2, 1.5, 0.1] for i in range(8)],
                scene_kinds="indoor_room_a",
                up_axis=1,
                extra_meta={"is_indoor": True},
            )
            s_lib, s_mart, s_lib_dup = spf.load_spatial_signatures_from_paths([ds_lib, ds_mart, ds_lib_dup])
            self.assertTrue(s_lib["is_indoor"])
            self.assertTrue(s_mart["is_indoor"])

            # Distinct indoor rooms at identical (0, 1.5, 0) -> WARN (exempted from bare-XYZ FAIL!)
            r_diff = spf.compare_spatial_proximity(s_lib, s_mart)
            self.assertNotEqual(r_diff["status"], "FAIL", r_diff)

            # Same indoor room reshot -> FAIL!
            r_same = spf.compare_spatial_proximity(s_lib, s_lib_dup)
            self.assertEqual(r_same["status"], "FAIL", r_same)

    def test_unrounded_boundary_self_exclusion_tar_cli_and_adversarial_audit_integration(self):
        """Verify:
        (1) Unrounded threshold comparison (5.00004m does NOT false-trigger 5.0m hard tier);
        (2) Self-exclusion requires matching dataset_id AND artifact_digest;
        (3) .tar archive support + standalone CLI (--build-index, candidate check, --audit-nxn);
        (4) Opt-in adversarial_audit --reference-datasets integration (without breaking default behavior).
        """
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ds_a = _build_posed_dataset(
                td_p / "roco-cove-a-compact",
                game_id="com.tencent.nrc",
                poses=[[1000.0 + i * 10.0, 1000.0, 200.0] for i in range(6)],
                scene_kinds="lagoon_blue_a",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
            )
            # 5.00004 m away (500.004 cm) with distinct palette -> rounds to 5.0000, strictly > 5.0m -> WARN, NOT FAIL!
            ds_edge = _build_posed_dataset(
                td_p / "roco-edge-500004-compact",
                game_id="com.tencent.nrc",
                poses=[[1000.0 + i * 10.0, 1500.004, 200.0] for i in range(6)],
                scene_kinds="warm_harbor",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
            )
            # Opposite-shore collision at 14.1m with shared palette -> FAIL!
            ds_collide = _build_posed_dataset(
                td_p / "roco-cove-b-compact",
                game_id="com.tencent.nrc",
                poses=[[1000.0 + i * 10.0, 2410.0, 250.0] for i in range(6)],
                scene_kinds="lagoon_blue_b",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
            )

            # Pack ds_collide as a .tar archive to verify archive input support
            tar_path = td_p / "roco-cove-b-compact.tar"
            with tarfile.open(tar_path, "w") as tf:
                for fp in sorted(ds_collide.rglob("*")):
                    if fp.is_file():
                        tf.add(fp, arcname=str(fp.relative_to(ds_collide)))

            s_a, s_edge = spf.load_spatial_signatures_from_paths([ds_a, ds_edge])
            r_edge = spf.compare_spatial_proximity(s_a, s_edge)
            self.assertEqual(r_edge["status"], "WARN", f"5.00004m must NOT false-fail 5.0m hard gate: {r_edge}")

            # Self-exclusion: exact self excluded -> PASS; spoofed same-name without digest -> FAIL!
            rep_self = spf.evaluate_spatial_fence(s_a, [s_a])
            self.assertEqual(rep_self["self_excluded"], 1)
            self.assertEqual(rep_self["verdict"], "PASS")
            s_a_nodig = dict(s_a, artifact_digest=None)
            rep_spoof = spf.evaluate_spatial_fence(s_a, [s_a_nodig])
            self.assertEqual(rep_spoof["self_excluded"], 0)
            self.assertEqual(rep_spoof["verdict"], "FAIL")

            # Standalone CLI: --build-index -> candidate .tar check (exit 1) -> --audit-nxn (exit 1)
            idx_json = td_p / "spatial_idx.json"
            p_build = subprocess.run(
                [sys.executable, str(HERE / "spatial_proximity_fence.py"), "--build-index", str(idx_json), "--reference-datasets", str(ds_a), str(ds_edge)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_build.returncode, 0, p_build.stderr)
            self.assertTrue(idx_json.is_file())

            p_check = subprocess.run(
                [sys.executable, str(HERE / "spatial_proximity_fence.py"), str(tar_path), "--catalog-index", str(idx_json), "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_check.returncode, 1, p_check.stdout + p_check.stderr)
            check_doc = json.loads(p_check.stdout)
            self.assertEqual(check_doc["verdict"], "FAIL")
            self.assertEqual(check_doc["fail_matches"][0]["reference_dataset_id"], ds_a.name)

            idx_all = td_p / "spatial_all.json"
            spf.build_spatial_index([ds_a, ds_collide], out_path=idx_all)
            p_nxn = subprocess.run(
                [sys.executable, str(HERE / "spatial_proximity_fence.py"), "--audit-nxn", str(idx_all), "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_nxn.returncode, 1, p_nxn.stdout + p_nxn.stderr)
            self.assertEqual(json.loads(p_nxn.stdout)["fail_pair_count"], 1)

            # Opt-in adversarial_audit G-RT6 --reference-datasets integration (catches 14.1m lagoon collision!)
            g6 = aa.evaluate_grt6_cross_dataset_dedup(
                da.discover_frames([ds_collide], []),
                dataset_id=ds_collide.name,
                dataset_role="training",
                reference_datasets=[ds_a],
            )
            self.assertEqual(g6["status"], "FAIL", g6)
            self.assertIn("cross_dataset_duplicate", {v["kind"] for v in g6["violations"]})
            self.assertEqual(g6["violations"][0]["spatial_proximity"]["status"], "FAIL")

            # Without --catalog-index or --reference-datasets, default training G-RT6 stays INCOMPLETE (unchanged!)
            g6_default = aa.evaluate_grt6_cross_dataset_dedup(
                da.discover_frames([ds_collide], []),
                dataset_id=ds_collide.name,
                dataset_role="training",
            )
            self.assertEqual(g6_default["status"], "INCOMPLETE", g6_default)


if __name__ == "__main__":
    unittest.main()
