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
            # UE4 cm + Z-up + floating_origin (UE4 World Origin Rebasing) via camera_view row 1 & ue4_u4fv_triple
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
            self.assertEqual(sig_ue4["coord_mode"], "floating_origin")
            self.assertEqual(sig_ue4["meters_per_unit"], 0.01)
            self.assertEqual(sig_ue4["up_axis"], 2)
            self.assertEqual(aa.FLOATING_ORIGIN_GAMES, spf.FLOATING_ORIGIN_GAMES)
            self.assertIn("roco", spf.FLOATING_ORIGIN_GAMES)

            # Global-world game defaults to global_world
            ds_yh = _build_posed_dataset(
                Path(td) / "yh-test-compact",
                game_id="com.hottagames.yh",
                poses=[[10.0 + i * 0.5, 2.0, -5.0] for i in range(6)],
                scene_kinds="warm_harbor",
                up_axis=1,
            )
            sig_yh = spf.load_spatial_signatures_from_paths([ds_yh])[0]
            self.assertEqual(sig_yh["game_id"], "yh")
            self.assertEqual(sig_yh["coord_mode"], "global_world")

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
            gw_meta = {"coord_mode": "global_world"}
            ds_lagoon_west = _build_posed_dataset(
                Path(td) / "roco-west-cliff-lagoon-compact",
                game_id="com.tencent.nrc",
                poses=[[4500.0 + i * 30.0, 2000.0 + i * 25.0, 200.0] for i in range(10)],
                scene_kinds="lagoon_blue_a",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
                extra_camera_meta=gw_meta,
            )
            # Opposite shore ~14.1m away (1410 cm), dZ = 4.5m (< 12m), same blue-hour cove palette -> FAIL!
            ds_lagoon_east = _build_posed_dataset(
                Path(td) / "roco-east-ridge-trail-compact",
                game_id="com.tencent.nrc",
                poses=[[4500.0 + i * 30.0, 670.0 + i * 25.0, 650.0] for i in range(10)],
                scene_kinds="lagoon_blue_b",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
                extra_camera_meta=gw_meta,
            )
            # Adjacent distinct warm harbor pier ~9.6m away (960 cm), distinct palette & structure -> WARN, not FAIL!
            ds_warm_harbor = _build_posed_dataset(
                Path(td) / "roco-warm-harbor-pier-compact",
                game_id="com.tencent.nrc",
                poses=[[4500.0 + i * 30.0, 1050.0 + i * 25.0, 250.0] for i in range(10)],
                scene_kinds="warm_harbor",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
                extra_camera_meta=gw_meta,
            )
            # Upper academy plaza directly above lagoon (horiz ~0m, dZ = 18.0m >= 12m!) -> PASS!
            ds_upper_plaza = _build_posed_dataset(
                Path(td) / "roco-upper-academy-plaza-compact",
                game_id="com.tencent.nrc",
                poses=[[4500.0 + i * 30.0, 2000.0 + i * 25.0, 2000.0] for i in range(10)],
                scene_kinds="lagoon_blue_a",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
                extra_camera_meta=gw_meta,
            )
            # Direct same-spot recapture at 1.5m (150 cm) even with completely different night/warm lighting -> FAIL!
            ds_same_spot = _build_posed_dataset(
                Path(td) / "roco-west-cliff-night-reshot-compact",
                game_id="com.tencent.nrc",
                poses=[[4550.0 + i * 30.0, 2100.0 + i * 25.0, 220.0] for i in range(10)],
                scene_kinds="warm_harbor",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
                extra_camera_meta=gw_meta,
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
            gw_meta = {"coord_mode": "global_world"}
            ds_a = _build_posed_dataset(
                td_p / "roco-cove-a-compact",
                game_id="com.tencent.nrc",
                poses=[[1000.0 + i * 10.0, 1000.0, 200.0] for i in range(6)],
                scene_kinds="lagoon_blue_a",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
                extra_camera_meta=gw_meta,
            )
            # 5.00004 m away (500.004 cm) with distinct palette -> rounds to 5.0000, strictly > 5.0m -> WARN, NOT FAIL!
            ds_edge = _build_posed_dataset(
                td_p / "roco-edge-500004-compact",
                game_id="com.tencent.nrc",
                poses=[[1000.0 + i * 10.0, 1500.004, 200.0] for i in range(6)],
                scene_kinds="warm_harbor",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
                extra_camera_meta=gw_meta,
            )
            # Opposite-shore collision at 14.1m with shared palette -> FAIL!
            ds_collide = _build_posed_dataset(
                td_p / "roco-cove-b-compact",
                game_id="com.tencent.nrc",
                poses=[[1000.0 + i * 10.0, 2410.0, 250.0] for i in range(6)],
                scene_kinds="lagoon_blue_b",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
                extra_camera_meta=gw_meta,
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
            s_a_nodig = dict(s_a, artifact_digest=None, spatial_digest=None)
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

    def test_r2_joint_vertical_binding_cross_tool_digest_strict_catalog_and_edge_cases(self):
        """Regression tests for R2 review fixes:
        (1) Distant same-height point cannot defeat >= 12m vertical layering (both A<>B & B<>A);
        (2) Cross-tool spatial_digest self-exclusion (G-RT6 build_catalog_index -> spatial_proximity_fence);
        (3) Strict --require-catalog-index cannot be bypassed by --reference-datasets or cross-game catalog;
        (4) Malformed/stub index entries ([null, {}], {"dataset_id": "x"}) fail-closed with exit code 2;
        (5) Unrounded meter-scale 5.00004m stays WARN standalone & PASS in G-RT6 (no 4-decimal truncation);
        (6) .tar / .tar.gz suffix stripping preserves yh-room indoor exemption;
        (7) Validated camera_view -R^T t fallback, sheared view rejection, mixed up_axis, bool override & k=1 sampling.
        """
        # 1a. Joint 3D + height pair/segment binding: distant [100, 0, 0] must NOT defeat 12m vertical layering!
        sig_a = {"dataset_id": "yh-lower", "game_id": "yh", "up_axis": 1, "camera_positions": [[0.0, 0.0, 0.0]] * 3}
        sig_b = {"dataset_id": "yh-upper", "game_id": "yh", "up_axis": 1, "camera_positions": [[0.0, 12.0, 0.0]] * 3}
        self.assertEqual(spf.compare_spatial_proximity(sig_a, sig_b, eff_visual_overlap=1.0)["status"], "PASS")
        sig_b_far = dict(sig_b, camera_positions=[[0.0, 12.0, 0.0]] * 3 + [[100.0, 0.0, 0.0]])
        r_ab = spf.compare_spatial_proximity(sig_a, sig_b_far, eff_visual_overlap=1.0)
        r_ba = spf.compare_spatial_proximity(sig_b_far, sig_a, eff_visual_overlap=1.0)
        self.assertEqual(r_ab["status"], "PASS", r_ab)
        self.assertEqual(r_ba["status"], "PASS", r_ba)
        self.assertEqual(r_ab["min_vertical_delta_m"], 12.0)
        self.assertEqual(r_ab["best_segment_vertical_delta_m"], 12.0)

        # 1b. Multi-segment upper (z=15m) + distant (x=300m, z=0m) vs lower (z=0m) -> MUST PASS!
        sig_multi_a = {
            "dataset_id": "roco-multi", "game_id": "roco", "meters_per_unit": 1.0, "up_axis": 2,
            "camera_positions": [[0.0, 0.0, 15.0], [1.0, 0.0, 15.0], [2.0, 0.0, 15.0], [300.0, 0.0, 0.0], [301.0, 0.0, 0.0], [302.0, 0.0, 0.0]],
            "camera_segments": ["seg-upper"] * 3 + ["seg-far"] * 3,
        }
        sig_multi_b = {
            "dataset_id": "roco-lower", "game_id": "roco", "meters_per_unit": 1.0, "up_axis": 2,
            "camera_positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            "camera_segments": ["seg-lower"] * 3,
        }
        self.assertEqual(spf.compare_spatial_proximity(sig_multi_a, sig_multi_b, eff_visual_overlap=1.0)["status"], "PASS")
        self.assertEqual(spf.compare_spatial_proximity(sig_multi_b, sig_multi_a, eff_visual_overlap=1.0)["status"], "PASS")

        # 7a. Mixed up_axis (Y-up vs Z-up) must NOT subtract raw coordinates!
        sig_yup = {"dataset_id": "yh-y", "game_id": "yh", "up_axis": 1, "camera_positions": [[0.0, 50.0, 0.0]] * 3}
        sig_zup = {"dataset_id": "yh-z", "game_id": "yh", "up_axis": 2, "camera_positions": [[0.0, 50.0, 0.0]] * 3}
        r_mix = spf.compare_spatial_proximity(sig_yup, sig_zup)
        self.assertTrue(r_mix["incompatible_up_axis"])
        self.assertEqual(r_mix["status"], "WARN")
        self.assertIsNone(r_mix["min_dist_3d_m"])

        # 7b. Bool override rejected + single-sample _sample_indices(2, 1) no ZeroDivisionError
        with self.assertRaises(spf.SpatialFenceError):
            spf.infer_meters_per_unit("yh", [], override=True)
        self.assertEqual(spf._sample_indices(2, 1), [1])
        self.assertEqual(spf._sample_indices(5, 0), [])

        # 7c. Sheared view matrix cannot flip 15 valid Y-up votes to Z-up, and valid rigid V recovers -R^T t
        sheared_v = np.eye(4, dtype=np.float64)
        sheared_v[1, 2] = 100.0
        self.assertIsNone(spf.parse_valid_rigid_view_matrix(sheared_v.reshape(-1).tolist()))
        valid_frames = [{"meta": {"camera_view": _make_view_matrix(up_axis=1)}} for _ in range(15)]
        valid_frames.append({"meta": {"camera_view": sheared_v.reshape(-1).tolist()}})
        self.assertEqual(spf.infer_up_axis("yh", valid_frames), 1)

        v_shift = np.eye(4, dtype=np.float64)
        v_shift[0, 3] = -2.0
        self.assertEqual(spf.extract_camera_pos({"camera_view": v_shift.reshape(-1).tolist()}), [2.0, 0.0, 0.0])
        self.assertIsNone(spf.extract_camera_pos({"camera_view": sheared_v.reshape(-1).tolist()}))

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 2. Cross-tool spatial_digest self-exclusion: G-RT6 build_catalog_index -> spatial_proximity_fence CLI
            ds_self = _build_posed_dataset(
                td_p / "roco-self-check-compact",
                game_id="com.tencent.nrc",
                poses=[[2000.0 + i * 20.0, 1500.0, 300.0] for i in range(6)],
                scene_kinds="lagoon_blue_a",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
            )
            grt6_cat = td_p / "grt6_catalog.json"
            aa.build_catalog_index([ds_self], out_path=grt6_cat)
            p_self = subprocess.run(
                [sys.executable, str(HERE / "spatial_proximity_fence.py"), str(ds_self), "--catalog-index", str(grt6_cat), "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_self.returncode, 0, p_self.stdout + p_self.stderr)
            self_doc = json.loads(p_self.stdout)
            self.assertEqual(self_doc["verdict"], "PASS", self_doc)
            self.assertEqual(self_doc["self_excluded"], 1, self_doc)
            self.assertEqual(self_doc["compared_datasets"], 0, self_doc)

            # 3. Strict --require-catalog-index with --reference-datasets & cross-game catalog
            ds_yh_a = _build_posed_dataset(
                td_p / "yh-meter-a-compact",
                game_id="yh",
                poses=[[0.0, 0.0, 0.0]] * 3,
                scene_kinds="lagoon_blue_a",
                up_axis=1,
            )
            ds_yh_far = _build_posed_dataset(
                td_p / "yh-meter-far-compact",
                game_id="yh",
                poses=[[100.0, 0.0, 0.0]] * 3,
                scene_kinds="warm_harbor",
                up_axis=1,
            )
            # 3a. Missing catalog_index_path + direct reference -> MUST FAIL under require_catalog_index=True!
            g6_req_noref = aa.evaluate_grt6_cross_dataset_dedup(
                da.discover_frames([ds_yh_a], []),
                dataset_id=ds_yh_a.name,
                dataset_role="training",
                reference_datasets=[ds_yh_far],
                require_catalog_index=True,
            )
            self.assertEqual(g6_req_noref["status"], "FAIL", g6_req_noref)
            self.assertEqual(g6_req_noref["violations"][0]["kind"], "missing_catalog_index")

            # 3b. Cross-game-only catalog + clean same-game direct reference -> MUST STILL FAIL under require_catalog_index=True!
            g6_req_xgame = aa.evaluate_grt6_cross_dataset_dedup(
                da.discover_frames([ds_yh_a], []),
                dataset_id=ds_yh_a.name,
                dataset_role="training",
                catalog_index_path=grt6_cat,  # contains only roco!
                reference_datasets=[ds_yh_far],
                require_catalog_index=True,
            )
            self.assertEqual(g6_req_xgame["status"], "FAIL", g6_req_xgame)
            self.assertEqual(g6_req_xgame["catalog_compared_datasets"], 0)
            self.assertIn("no_comparable_catalog_entries", {v["kind"] for v in g6_req_xgame["violations"]})

            # 4. Malformed / stub / invalid legacy descriptor index entries MUST fail-closed (exit code 2)!
            for bad_name, bad_payload in (
                ("bad_nulls.json", {"datasets": [None, {}]}),
                ("bad_stub.json", {"schema": spf.SPATIAL_INDEX_SCHEMA, "datasets": [None, {}, {"dataset_id": "x"}]}),
                ("bad_vis_null.json", {"datasets": [{"dataset_id": "x", "visual_descriptors": [None]}]}),
                ("bad_vis_width.json", {"datasets": [{"dataset_id": "x", "visual_descriptors": [[1.0, 2.0, 3.0]]}]}),
                ("bad_sem_empty.json", {"datasets": [{"dataset_id": "y", "semantic_embeddings": [[]]}]}),
                ("bad_both_legacy.json", {"datasets": [{"dataset_id": "x", "visual_descriptors": [None]}, {"dataset_id": "y", "semantic_embeddings": [[]]}]}),
            ):
                bad_p = td_p / bad_name
                bad_p.write_text(json.dumps(bad_payload), encoding="utf-8")
                with self.assertRaises(spf.SpatialFenceError):
                    spf.load_index_entries(bad_p)
                with self.assertRaises(spf.SpatialFenceError):
                    spf.evaluate_spatial_fence(spf.load_spatial_signatures_from_paths([ds_self])[0], bad_payload["datasets"])
                with self.assertRaises(spf.SpatialFenceError):
                    spf.audit_spatial_nxn(bad_payload["datasets"])
                p_bad_cand = subprocess.run(
                    [sys.executable, str(HERE / "spatial_proximity_fence.py"), str(ds_self), "--catalog-index", str(bad_p)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_bad_cand.returncode, 2, p_bad_cand.stdout + p_bad_cand.stderr)
                p_bad_nxn = subprocess.run(
                    [sys.executable, str(HERE / "spatial_proximity_fence.py"), "--audit-nxn", str(bad_p)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_bad_nxn.returncode, 2, p_bad_nxn.stdout + p_bad_nxn.stderr)

            # Valid legacy visual/semantic entries & valid pose-less entry MUST still be accepted cleanly!
            valid_legacy = [
                {"dataset_id": "legacy_vis", "visual_descriptors": [[0.0] * (9 * 16 * 3)]},
                {"dataset_id": "legacy_sem", "semantic_embeddings": [[0.5, 0.5, 0.5]]},
                {"dataset_id": "valid_poseless", "camera_positions": [], "frame_count": 12, "artifact_digest": "0" * 64},
            ]
            rep_leg = spf.audit_spatial_nxn(valid_legacy)
            self.assertEqual(rep_leg["verdict"], "PASS", rep_leg)

            # Separate nearest-pair vs qualifying-pair metrics when a closer layered segment coexists with a horizontal hit
            sig_orig = {"dataset_id": "yh-orig", "game_id": "yh", "up_axis": 1, "camera_positions": [[0.0, 0.0, 0.0]] * 3}
            sig_two = {
                "dataset_id": "yh-two", "game_id": "yh", "up_axis": 1,
                "camera_positions": [[0.0, 12.0, 0.0]] * 3 + [[16.0, 0.0, 0.0]] * 3,
                "camera_segments": ["seg-upper"] * 3 + ["seg-horiz"] * 3,
            }
            r_two = spf.compare_spatial_proximity(sig_orig, sig_two, eff_visual_overlap=1.0)
            self.assertEqual(r_two["status"], "FAIL", r_two)
            self.assertEqual(r_two["min_dist_3d_m"], 12.0)
            self.assertEqual(r_two["min_vertical_delta_m"], 12.0)
            self.assertEqual(r_two["qualifying_dist_3d_m"], 16.0)
            self.assertEqual(r_two["qualifying_vertical_delta_m"], 0.0)

            # 5. Unrounded meter-scale 5.00004m MUST NOT truncate to 5.0m in G-RT6!
            ds_yh_500004 = _build_posed_dataset(
                td_p / "yh-meter-edge-compact",
                game_id="yh",
                poses=[[5.00004, 0.0, 0.0]] * 3,
                scene_kinds="warm_harbor",
                up_axis=1,
            )
            g6_edge = aa.evaluate_grt6_cross_dataset_dedup(
                da.discover_frames([ds_yh_a], []),
                dataset_id=ds_yh_a.name,
                dataset_role="training",
                reference_datasets=[ds_yh_500004],
            )
            self.assertEqual(g6_edge["status"], "PASS", f"5.00004m must NOT false-fail G-RT6: {g6_edge}")

            # 6. Packing yh-room as .tar and .tar.gz MUST preserve indoor origin exemption!
            ds_lib = _build_posed_dataset(
                td_p / "yh-library",
                game_id="yh",
                poses=[[0.0, 1.5, 0.0]] * 3,
                scene_kinds="indoor_room_a",
                up_axis=1,
            )
            ds_room = _build_posed_dataset(
                td_p / "yh-room",
                game_id="yh",
                poses=[[0.0, 1.5, 0.0]] * 3,
                scene_kinds="indoor_room_b",
                up_axis=1,
            )
            room_tar = td_p / "yh-room.tar"
            room_tgz = td_p / "yh-room.tar.gz"
            with tarfile.open(room_tar, "w") as tf:
                for fp in sorted(ds_room.rglob("*")):
                    if fp.is_file():
                        tf.add(fp, arcname=str(fp.relative_to(ds_room)))
            with tarfile.open(room_tgz, "w:gz") as tf:
                for fp in sorted(ds_room.rglob("*")):
                    if fp.is_file():
                        tf.add(fp, arcname=str(fp.relative_to(ds_room)))
            for arch in (room_tar, room_tgz):
                s_lib_t = spf.load_spatial_signatures_from_paths([ds_lib])[0]
                s_arch_t = spf.load_spatial_signatures_from_paths([arch])[0]
                self.assertTrue(s_arch_t["is_indoor"], f"{arch.name} should infer is_indoor=True")
                self.assertEqual(spf.compare_spatial_proximity(s_lib_t, s_arch_t)["status"], "WARN")
                g6_arch = aa.evaluate_grt6_cross_dataset_dedup(
                    da.discover_frames([ds_lib], []),
                    dataset_id=ds_lib.name,
                    dataset_role="training",
                    reference_datasets=[arch],
                )
                self.assertEqual(g6_arch["status"], "PASS", f"{arch.name} broke indoor exemption in G-RT6: {g6_arch}")

            # 7d. End-to-end camera_view fallback when camera_pos is omitted
            ds_view_only = td_p / "yh-view-only-compact"
            _build_posed_dataset(
                ds_view_only,
                game_id="yh",
                poses=[[0.0, 0.0, 0.0]] * 3,
                scene_kinds="warm_harbor",
                up_axis=1,
            )
            for fj_p in ds_view_only.rglob("frame.json"):
                doc = json.loads(fj_p.read_text(encoding="utf-8"))
                doc.pop("camera_pos", None)
                doc["camera_view"] = v_shift.reshape(-1).tolist()
                fj_p.write_text(json.dumps(doc), encoding="utf-8")
            s_vo = spf.load_spatial_signatures_from_paths([ds_view_only])[0]
            self.assertEqual(s_vo["camera_positions"][0], [2.0, 0.0, 0.0])
            # 2.0m from ds_yh_a ([0,0,0]) -> FAIL in both standalone and G-RT6!
            self.assertEqual(spf.compare_spatial_proximity(spf.load_spatial_signatures_from_paths([ds_yh_a])[0], s_vo)["status"], "FAIL")
            g6_vo = aa.evaluate_grt6_cross_dataset_dedup(
                da.discover_frames([ds_view_only], []),
                dataset_id=ds_view_only.name,
                dataset_role="training",
                reference_datasets=[ds_yh_a],
            )
            self.assertEqual(g6_vo["status"], "FAIL", g6_vo)

    def test_roco_floating_origin_world_origin_rebasing_and_zone_collision(self):
        """UE4 World Origin Rebasing (roco in FLOATING_ORIGIN_GAMES):
        (1) Opposite-shore same-lagoon collision (~14.1m, dZ=4.5m < 8m, matching palette + structure) -> FAIL (floating_origin_zone_collision), symmetric A<->B, both standalone & G-RT6;
        (2) World-Origin-Rebased unrelated town/harbor (~3.4m apart, dZ=3.3m, distinct palette) -> PASS (0 false FAIL/WARN), both standalone & G-RT6;
        (3) Terraced plaza separation (dZ=9.9m >= 8.0m, even with matching palette + structure) -> PASS;
        (4) Same-spot recapture (0.30m apart, day/night structural match) -> FAIL (floating_origin_same_spot_recapture);
        (5) Unrounded boundaries: 20.00004m -> PASS, dZ=8.00004m -> PASS, 19.99996m & dZ=7.99996m -> FAIL.
        """
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ds_lagoon_a = _build_posed_dataset(
                td_p / "roco-lagoon-west-compact",
                game_id="com.tencent.nrc",
                poses=[[4500.0 + i * 30.0, 2000.0 + i * 25.0, 200.0] for i in range(10)],
                scene_kinds="lagoon_blue_a",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
            )
            # Same-lagoon opposite shore (~14.1m away, dZ=4.5m < 8m, high HSV + Sobel + grad) -> FAIL!
            ds_lagoon_b = _build_posed_dataset(
                td_p / "roco-lagoon-east-compact",
                game_id="com.tencent.nrc",
                poses=[[4500.0 + i * 30.0, 670.0 + i * 25.0, 650.0] for i in range(10)],
                scene_kinds="lagoon_blue_b",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
            )
            # World-Origin-Rebased unrelated town (~3.44m apart, dZ=3.31m, distinct palette) -> PASS!
            ds_rebased_town = _build_posed_dataset(
                td_p / "roco-rebased-market-compact",
                game_id="com.tencent.nrc",
                poses=[[4500.0 + i * 30.0, 1910.0 + i * 25.0, 531.0] for i in range(10)],
                scene_kinds="warm_harbor",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
            )
            # Terraced vertical plaza (dZ=9.9m >= 8.0m, matching palette + structure) -> PASS!
            ds_terrace = _build_posed_dataset(
                td_p / "roco-upper-terrace-compact",
                game_id="com.tencent.nrc",
                poses=[[4500.0 + i * 30.0, 2000.0 + i * 25.0, 1190.0] for i in range(10)],
                scene_kinds="lagoon_blue_a",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
            )
            # Same-spot day/night recapture (0.30m apart) -> FAIL (floating_origin_same_spot_recapture)!
            ds_lake_day = _build_posed_dataset(
                td_p / "roco-lake-day-compact",
                game_id="com.tencent.nrc",
                poses=[[1000.0 + i * 20.0, 1000.0, 500.0] for i in range(10)],
                scene_kinds="lake_day",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
            )
            ds_lake_night = _build_posed_dataset(
                td_p / "roco-lake-night-compact",
                game_id="com.tencent.nrc",
                poses=[[1000.0 + i * 20.0, 1000.0, 530.0] for i in range(10)],
                scene_kinds="lake_night",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
            )

            s_la, s_lb, s_town, s_terr, s_ld, s_ln = spf.load_spatial_signatures_from_paths(
                [ds_lagoon_a, ds_lagoon_b, ds_rebased_town, ds_terrace, ds_lake_day, ds_lake_night]
            )
            self.assertEqual(s_la["coord_mode"], "floating_origin")

            # (1) Opposite-shore lagoon collision -> FAIL (symmetric A<->B)
            r_ab = spf.compare_spatial_proximity(s_la, s_lb)
            r_ba = spf.compare_spatial_proximity(s_lb, s_la)
            self.assertEqual(r_ab["status"], "FAIL", r_ab)
            self.assertEqual(r_ba["status"], "FAIL", r_ba)
            self.assertTrue(any("floating_origin_zone_collision" in r for r in r_ab["reasons"]), r_ab)
            self.assertEqual(r_ab["min_dist_3d_m"], r_ba["min_dist_3d_m"])
            g6_col = aa.evaluate_grt6_cross_dataset_dedup(
                da.discover_frames([ds_lagoon_b], []),
                dataset_id=ds_lagoon_b.name,
                dataset_role="training",
                reference_datasets=[ds_lagoon_a],
            )
            self.assertEqual(g6_col["status"], "FAIL", g6_col)

            # (2) World-Origin-Rebased unrelated town at 3.44m -> PASS both standalone & G-RT6!
            r_town = spf.compare_spatial_proximity(s_la, s_town)
            self.assertEqual(r_town["status"], "PASS", r_town)
            self.assertEqual(r_town["warnings"], [])
            g6_town = aa.evaluate_grt6_cross_dataset_dedup(
                da.discover_frames([ds_rebased_town], []),
                dataset_id=ds_rebased_town.name,
                dataset_role="training",
                reference_datasets=[ds_lagoon_a],
            )
            self.assertEqual(g6_town["status"], "PASS", g6_town)

            # (3) Terraced vertical separation (9.9m >= 8.0m) -> PASS!
            r_terr = spf.compare_spatial_proximity(s_la, s_terr)
            self.assertEqual(r_terr["status"], "PASS", r_terr)

            # (4) Same-spot day/night recapture (0.30m) -> FAIL (floating_origin_same_spot_recapture)!
            r_dn = spf.compare_spatial_proximity(s_ld, s_ln)
            self.assertEqual(r_dn["status"], "FAIL", r_dn)
            self.assertTrue(any("floating_origin_same_spot_recapture" in r for r in r_dn["reasons"]), r_dn)

            # (5) Unrounded floating_origin_zone_collision boundaries (20.0m & 8.0m)
            base_sig = dict(s_la, meters_per_unit=1.0, camera_positions=[[0.0, 0.0, 0.0]] * 6, camera_segments=["s1"] * 6)
            sig_far = dict(base_sig, dataset_id="roco-far-2000004", camera_positions=[[20.00004, 0.0, 0.0]] * 6)
            sig_vert = dict(base_sig, dataset_id="roco-vert-800004", camera_positions=[[5.0, 0.0, 8.00004]] * 6)
            sig_in = dict(base_sig, dataset_id="roco-in-1999996", camera_positions=[[18.3, 0.0, 7.99996]] * 6)
            self.assertEqual(spf.compare_spatial_proximity(base_sig, sig_far)["status"], "PASS")
            self.assertEqual(spf.compare_spatial_proximity(base_sig, sig_vert)["status"], "PASS")
            self.assertEqual(spf.compare_spatial_proximity(base_sig, sig_in)["status"], "FAIL")

    def test_grt6_preserves_floating_origin_spatial_collision_in_mixed_catalog_both_orders(self):
        """Regression test: G-RT6 _compare_signature_pair MUST NOT drop a corroborated floating-origin
        spatial FAIL when a catalog entry carries spatial/HSV/Sobel/grad descriptors + semantic_embeddings
        without visual_descriptors/robust_descriptors (both [B, C] and [C, B] orders and legacy coord_mode),
        while still rejecting uncorroboratable entries with no comparable evidence under require_catalog_index."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ds_a = _build_posed_dataset(
                td_p / "roco-mixed-cand-a-compact",
                game_id="com.tencent.nrc",
                poses=[[4200.0 + 30.0 * i, 0.0, 200.0] for i in range(10)],
                scene_kinds="lagoon_blue_a",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
            )
            ds_b = _build_posed_dataset(
                td_p / "roco-mixed-ref-b-compact",
                game_id="com.tencent.nrc",
                poses=[[5400.0 + 30.0 * i, 0.0, 200.0] for i in range(10)],
                scene_kinds="lagoon_blue_b",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
            )
            ds_c = _build_posed_dataset(
                td_p / "roco-mixed-far-c-compact",
                game_id="com.tencent.nrc",
                poses=[[95000.0 + 30.0 * i, 95000.0, 200.0] for i in range(10)],
                scene_kinds="warm_harbor",
                up_axis=2,
                match_mode="ue4_u4fv_triple",
            )

            sig_b_full = aa.extract_dataset_signature(da.discover_frames([ds_b], []), dataset_id=ds_b.name)
            sig_c_full = aa.extract_dataset_signature(da.discover_frames([ds_c], []), dataset_id=ds_c.name)

            # Strip visual/robust descriptors from B, keep spatial + HSV/Sobel/grad + semantic_embeddings
            entry_b = dict(sig_b_full)
            entry_b.pop("visual_descriptors", None)
            entry_b.pop("robust_descriptors", None)
            entry_b["semantic_embeddings"] = [[1.0, 0.0]]

            entry_b_legacy = dict(entry_b, coord_mode="global_world")

            # Also pure spatial+structural entry from spf.build_spatial_index (NO visual_descriptors, NO semantic_embeddings!)
            entry_b_spatial_only = spf.build_spatial_index([ds_b])["datasets"][0]
            entry_b_spatial_legacy = dict(entry_b_spatial_only, coord_mode="global_world")

            frames_a = da.discover_frames([ds_a], [])
            for tag, cat_entries in (
                ("B_then_C", [entry_b, sig_c_full]),
                ("C_then_B", [sig_c_full, entry_b]),
                ("legacy_B_then_C", [entry_b_legacy, sig_c_full]),
                ("legacy_C_then_B", [sig_c_full, entry_b_legacy]),
                ("spatial_only_B_then_C", [entry_b_spatial_only, sig_c_full]),
                ("spatial_only_C_then_B", [sig_c_full, entry_b_spatial_only]),
                ("spatial_legacy_B_then_C", [entry_b_spatial_legacy, sig_c_full]),
                ("spatial_legacy_C_then_B", [sig_c_full, entry_b_spatial_legacy]),
            ):
                cat_p = td_p / f"cat_{tag}.json"
                cat_p.write_text(json.dumps({"schema": aa.CATALOG_SCHEMA, "datasets": cat_entries}), encoding="utf-8")
                g6 = aa.evaluate_grt6_cross_dataset_dedup(
                    frames_a,
                    dataset_id=ds_a.name,
                    dataset_role="training",
                    catalog_index_path=cat_p,
                    require_catalog_index=True,
                )
                self.assertEqual(g6["status"], "FAIL", f"{tag}: {g6}")
                self.assertEqual(g6["compared_datasets"], 2, f"{tag}: {g6}")
                self.assertEqual(g6["catalog_compared_datasets"], 2, f"{tag}: {g6}")
                self.assertTrue(
                    any("floating_origin_zone_collision" in r for v in g6["violations"] for r in (v.get("reasons") or [])),
                    f"{tag}: {g6}",
                )

            # Floating-origin pose-only stub WITHOUT structural Sobel/grad descriptors & without visual/semantic MUST still be rejected!
            entry_pose_only_stub = {
                "dataset_id": "roco-pose-only-stub-compact",
                "game_id": "roco",
                "coord_mode": "floating_origin",
                "meters_per_unit": 0.01,
                "up_axis": 2,
                "camera_positions": [[4200.0, 0.0, 200.0]] * 6,
            }
            ok_stub, _err_stub = aa._validate_catalog_entry(entry_pose_only_stub)
            self.assertFalse(ok_stub)

            # Corrupted pure-spatial B (wrong grad width 959, all-zero Sobel, all-zero grad, or legacy coord_mode)
            # MUST fail-closed in BOTH mixed catalogs ([B_bad, C] / [C, B_bad]) AND audit_catalog_nxn([A, B_bad])!
            sig_a_full = aa.extract_dataset_signature(frames_a, dataset_id=ds_a.name)
            corrupt_variants = [
                ("grad_959", dict(entry_b_spatial_only, grad_descriptors=[row[:-1] for row in entry_b_spatial_only["grad_descriptors"]])),
                ("sobel_all_zero", dict(entry_b_spatial_only, sobel_z_descriptors=[[0] * spf.SPATIAL_SOBEL_Z_DIM for _ in entry_b_spatial_only["sobel_z_descriptors"]])),
                ("grad_all_zero", dict(entry_b_spatial_only, grad_descriptors=[[0] * spf.SPATIAL_GRAD_DIM for _ in entry_b_spatial_only["grad_descriptors"]])),
                ("legacy_sobel_zero", dict(entry_b_spatial_legacy, sobel_z_descriptors=[[0] * spf.SPATIAL_SOBEL_Z_DIM for _ in entry_b_spatial_legacy["sobel_z_descriptors"]])),
            ]
            for vname, bad_b in corrupt_variants:
                for order_tag, entries in (("badB_C", [bad_b, sig_c_full]), ("C_badB", [sig_c_full, bad_b])):
                    cp = td_p / f"cat_{vname}_{order_tag}.json"
                    cp.write_text(json.dumps({"schema": aa.CATALOG_SCHEMA, "datasets": entries}), encoding="utf-8")
                    g6_bad = aa.evaluate_grt6_cross_dataset_dedup(
                        frames_a,
                        dataset_id=ds_a.name,
                        dataset_role="training",
                        catalog_index_path=cp,
                        require_catalog_index=True,
                    )
                    self.assertEqual(g6_bad["status"], "FAIL", f"{vname}/{order_tag}: {g6_bad}")
                    self.assertIn("invalid_catalog_index_entry", {v["kind"] for v in g6_bad["violations"]}, f"{vname}/{order_tag}")
                nxn_p = td_p / f"nxn_{vname}.json"
                nxn_p.write_text(json.dumps({"schema": aa.CATALOG_SCHEMA, "datasets": [sig_a_full, bad_b]}), encoding="utf-8")
                nxn_rep = aa.audit_catalog_nxn(nxn_p)
                self.assertEqual(nxn_rep["verdict"], "FAIL", f"nxn {vname}: {nxn_rep}")
                self.assertTrue(len(nxn_rep["invalid_entries"]) >= 1, f"nxn {vname}: {nxn_rep}")

            # Partial flat frames (one zero row + valid non-zero rows) in pure-spatial B MUST still be accepted!
            entry_b_partial_flat = dict(
                entry_b_spatial_only,
                sobel_z_descriptors=[[0] * spf.SPATIAL_SOBEL_Z_DIM] + list(entry_b_spatial_only["sobel_z_descriptors"][1:]),
                grad_descriptors=[[0] * spf.SPATIAL_GRAD_DIM] + list(entry_b_spatial_only["grad_descriptors"][1:]),
            )
            ok_pf, err_pf = aa._validate_catalog_entry(entry_b_partial_flat)
            self.assertTrue(ok_pf, err_pf)

            # Full visual entry with valid 480/960 all-zero Sobel/grad (e.g. flat scene) MUST still remain valid via visual_descriptors!
            entry_c_flat_vis = dict(
                sig_c_full,
                sobel_z_descriptors=[[0] * spf.SPATIAL_SOBEL_Z_DIM] * len(sig_c_full["sobel_z_descriptors"]),
                grad_descriptors=[[0] * spf.SPATIAL_GRAD_DIM] * len(sig_c_full["grad_descriptors"]),
            )
            ok_fv, err_fv = aa._validate_catalog_entry(entry_c_flat_vis)
            self.assertTrue(ok_fv, err_fv)

            # Uncorroboratable entry (semantic_embeddings only, no poses or floating-origin poses without Sobel/grad)
            # MUST still be uncomparable -> FAIL with no_comparable_catalog_entries under require_catalog_index=True!
            entry_no_evidence = {
                "dataset_id": "roco-uncorroboratable-compact",
                "game_id": "roco",
                "coord_mode": "floating_origin",
                "meters_per_unit": 0.01,
                "up_axis": 2,
                "camera_positions": [[4200.0, 0.0, 200.0]] * 6,
                "semantic_embeddings": [[1.0, 0.0]],
            }
            cat_uncomp = td_p / "cat_uncomp.json"
            cat_uncomp.write_text(json.dumps({"schema": aa.CATALOG_SCHEMA, "datasets": [entry_no_evidence]}), encoding="utf-8")
            g6_uncomp = aa.evaluate_grt6_cross_dataset_dedup(
                frames_a,
                dataset_id=ds_a.name,
                dataset_role="training",
                catalog_index_path=cat_uncomp,
                require_catalog_index=True,
            )
            self.assertEqual(g6_uncomp["status"], "FAIL", g6_uncomp)
            self.assertEqual(g6_uncomp["catalog_compared_datasets"], 0, g6_uncomp)
            self.assertIn("no_comparable_catalog_entries", {v["kind"] for v in g6_uncomp["violations"]})


if __name__ == "__main__":
    unittest.main()
