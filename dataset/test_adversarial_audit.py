"""Comprehensive unit tests for dataset/adversarial_audit.py (G-RT1..G-RT8) and delivery_audit --adversarial."""

import hashlib
import io
import json
import math
import os
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import adversarial_audit as aa  # noqa: E402
import delivery_audit as da  # noqa: E402

try:
    import OpenEXR
except ImportError:
    OpenEXR = None


def _write_exr(path, channels):
    path.parent.mkdir(parents=True, exist_ok=True)
    stored = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in channels.items()}
    with OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, stored) as f:
        f.write(str(path))


def _save_png(path, arr, mode="RGB"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode).save(path, format="PNG")
    body = path.read_bytes()
    return len(body), hashlib.sha256(body).hexdigest()


def _rich_frame_rgb(w, h, seed=0):
    """High-frequency RGB scene with both shadow band (luma 25..95) and lit band (140..235), unique per seed."""
    rng = np.random.default_rng(seed)
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Vary spatial lighting & color layout strongly across seeds so each frame is visually distinct
    angle = seed * 0.65
    wave = np.sin((gx * math.cos(angle) + gy * math.sin(angle)) * (0.04 + 0.01 * (seed % 5)) + seed)
    # Create distinct dark shadow band (upper/left or lower/right) and bright lit band
    lit_mask = wave > -0.1
    base = np.where(lit_mask, 165.0, 58.0).astype(np.float32)
    # Add crisp high-frequency texture everywhere (both shadow and border and center)
    hf = (
        28.0 * np.sin(gx * 0.85 + seed * 1.3) * np.cos(gy * 0.78 - seed * 0.7)
        + 22.0 * np.sin((gx - gy) * 1.25 + seed)
        + rng.normal(0.0, 14.0, (h, w)).astype(np.float32)
    )
    shift_r = 30.0 * math.sin(seed * 1.1)
    shift_g = 30.0 * math.cos(seed * 0.9)
    shift_b = 30.0 * math.sin(seed * 1.7 + 1.0)
    r = np.clip(base + hf + shift_r, 12, 248).astype(np.uint8)
    g = np.clip(base * 0.92 + hf * 0.9 + shift_g, 12, 248).astype(np.uint8)
    b = np.clip(base * 0.85 + hf * 0.85 + shift_b, 12, 248).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def _reverse_z_depth(w, h, seed=0):
    """Valid reverse-Z depth in [0, 1]: top sky = 0.0, bottom ground = 0.25..0.85."""
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.zeros((h, w), dtype=np.float32)
    sky_h = max(2, h // 4)
    # Ground ramps closer (higher value in reverse-Z) toward bottom
    ramp = np.clip((gy - sky_h) / max(1.0, float(h - sky_h)), 0.0, 1.0)
    d[sky_h:, :] = 0.08 + 0.65 * ramp[sky_h:, :] + 0.03 * np.sin(gx[sky_h:, :] * 0.1 + seed)
    return np.clip(d, 0.0, 0.99).astype(np.float32)


def _build_clean_redteam_dataset(
    root,
    *,
    n_frames=12,
    lo_size=(80, 40),
    hi_size=(160, 80),
    seed_offset=0,
    cam_origin=(0.0, 1.5, 0.0),
    include_albedo=True,
    include_depth=True,
    include_ui_layer=False,
    stereo=False,
    mutate_fn=None,
):
    """Build a synthetic compact dataset that passes all G-RT1..G-RT8 hard gates cleanly."""
    lo_w, lo_h = lo_size
    hi_w, hi_h = hi_size
    root.mkdir(parents=True, exist_ok=True)

    for idx in range(n_frames):
        fno = 1000 + idx
        fdir = root / f"abcd1234-{fno}"
        fdir.mkdir(parents=True, exist_ok=True)
        seed = seed_offset + idx * 7 + 1

        tm_hi = _rich_frame_rgb(hi_w, hi_h, seed=seed)
        tm_lo = np.asarray(Image.fromarray(tm_hi, "RGB").resize((lo_w, lo_h), Image.Resampling.BICUBIC), dtype=np.uint8)
        alb_hi = _rich_frame_rgb(hi_w, hi_h, seed=seed + 500)
        d_lo = _reverse_z_depth(lo_w, lo_h, seed=seed)
        d_hi = _reverse_z_depth(hi_w, hi_h, seed=seed)

        cam_pos = [cam_origin[0] + idx * 8.0, cam_origin[1], cam_origin[2] + idx * 3.0]
        V = np.eye(4, dtype=np.float64)
        V[0, 3] = -cam_pos[0]
        V[1, 3] = -cam_pos[1]
        V[2, 3] = -cam_pos[2]

        state = {
            "idx": idx,
            "frame": fno,
            "tm_hi": tm_hi,
            "tm_lo": tm_lo,
            "tm_hi_mode": "RGB",
            "alb_hi": alb_hi,
            "alb_hi_mode": "RGB",
            "d_lo": d_lo,
            "d_hi": d_hi,
            "depth_meaning": "深度，float32，0-1，reverse-Z：越近越大",
            "cam_pos": cam_pos,
            "camera_view": V.tolist(),
            "extra_meta": {"qc": {"native_history": []}, "gl_errors": 0, "restore": {"ok": True}},
        }
        if stereo:
            # Physically consistent horizontal stereo shift: right eye at +dx shifts scene pixels LEFT (roll -d)
            state["r_tm_hi"] = np.roll(tm_hi, -4, axis=1)
            state["r_tm_lo"] = np.roll(tm_lo, -2, axis=1)
            state["r_d_lo"] = np.roll(d_lo, -2, axis=1)
            state["r_d_hi"] = np.roll(d_hi, -4, axis=1)
            V_r = V.copy()
            V_r[0, 3] -= 0.15
            state["extra_meta"]["cam_delta"] = {
                "applied": True,
                "dx": 0.15,
                "dy": 0.0,
                "dz": 0.0,
                "perturbed_pos": [cam_pos[0] + 0.15, cam_pos[1], cam_pos[2]],
                "perturbed_view": V_r.tolist(),
            }

        if mutate_fn is not None:
            mutate_fn(state, fdir)

        lo_key = f"{lo_w}x{lo_h}"
        hi_key = f"{hi_w}x{hi_h}"
        tiers = {lo_key: {}, hi_key: {}}

        nb, sha = _save_png(fdir / lo_key / "tonemapped.png", state["tm_lo"], mode="RGB")
        tiers[lo_key]["tonemapped"] = {"file": f"{lo_key}/tonemapped.png", "size": [lo_w, lo_h], "bytes": nb, "sha256": sha}
        nb, sha = _save_png(fdir / hi_key / "tonemapped.png", state["tm_hi"], mode=state["tm_hi_mode"])
        tiers[hi_key]["tonemapped"] = {"file": f"{hi_key}/tonemapped.png", "size": [hi_w, hi_h], "bytes": nb, "sha256": sha}

        if include_albedo:
            nb, sha = _save_png(fdir / hi_key / "albedo.png", state["alb_hi"], mode=state["alb_hi_mode"])
            tiers[hi_key]["albedo"] = {"file": f"{hi_key}/albedo.png", "size": [hi_w, hi_h], "bytes": nb, "sha256": sha}

        if include_ui_layer:
            ui_layer = np.zeros((hi_h, hi_w, 4), dtype=np.uint8)
            ui_layer[:10, :20, :] = [220, 200, 180, 128]
            nb, sha = _save_png(fdir / hi_key / "ui_layer.png", ui_layer, mode="RGBA")
            tiers[hi_key]["ui_layer"] = {"file": f"{hi_key}/ui_layer.png", "size": [hi_w, hi_h], "bytes": nb, "sha256": sha}

        if include_depth and OpenEXR is not None:
            _write_exr(fdir / lo_key / "depth.exr", {"Y": state["d_lo"]})
            tiers[lo_key]["depth"] = {"file": f"{lo_key}/depth.exr", "size": [lo_w, lo_h], "meaning": state["depth_meaning"]}
            _write_exr(fdir / hi_key / "depth.exr", {"Y": state["d_hi"]})
            tiers[hi_key]["depth"] = {"file": f"{hi_key}/depth.exr", "size": [hi_w, hi_h], "meaning": state["depth_meaning"]}

        if stereo:
            nb, sha = _save_png(fdir / lo_key / "right_tonemapped.png", state["r_tm_lo"], mode="RGB")
            tiers[lo_key]["right_tonemapped"] = {"file": f"{lo_key}/right_tonemapped.png", "size": [lo_w, lo_h], "bytes": nb, "sha256": sha}
            nb, sha = _save_png(fdir / hi_key / "right_tonemapped.png", state["r_tm_hi"], mode="RGB")
            tiers[hi_key]["right_tonemapped"] = {"file": f"{hi_key}/right_tonemapped.png", "size": [hi_w, hi_h], "bytes": nb, "sha256": sha}
            if include_depth and OpenEXR is not None:
                _write_exr(fdir / lo_key / "right_depth.exr", {"Y": state["r_d_lo"]})
                tiers[lo_key]["right_depth"] = {"file": f"{lo_key}/right_depth.exr", "size": [lo_w, lo_h]}
                _write_exr(fdir / hi_key / "right_depth.exr", {"Y": state["r_d_hi"]})
                tiers[hi_key]["right_depth"] = {"file": f"{hi_key}/right_depth.exr", "size": [hi_w, hi_h]}

        meta = {
            "frame": fno,
            "job": "abcd1234",
            "segment": "seg0",
            "engine_time_s": round(10.0 + idx * 0.033, 6),
            "camera_pos": state["cam_pos"],
            "camera_view": state["camera_view"],
            "tiers": tiers,
            **state["extra_meta"],
        }
        (fdir / "frame.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


class TestAdversarialAudit(unittest.TestCase):
    def test_clean_dataset_passes_all_gates(self):
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-clean-training-20261224-compact"
            ds_other = Path(td) / "gi-distinct-catalog-20261224-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, include_ui_layer=True, seed_offset=0)
            _build_clean_redteam_dataset(ds_other, n_frames=12, seed_offset=400, cam_origin=(500.0, 50.0, 500.0))
            cat_idx = Path(td) / "catalog.json"
            aa.build_catalog_index([ds_other], out_path=cat_idx)

            # Without catalog index, training role returns INCOMPLETE (never silently PASSes G-RT6!)
            rep_no_cat = aa.run_adversarial_audit([ds])
            self.assertEqual(rep_no_cat["verdict"], "INCOMPLETE")
            self.assertEqual(rep_no_cat["gates"]["G-RT6_cross_dataset_dedup"]["status"], "INCOMPLETE")
            self.assertIn("G-RT6_cross_dataset_dedup", rep_no_cat["incomplete_gates"])

            # With valid distinct catalog index, all 10 gates PASS cleanly
            rep = aa.run_adversarial_audit([ds], catalog_index_path=cat_idx)
            self.assertEqual(rep["verdict"], "PASS", rep)
            self.assertEqual(rep["gates"]["G-RT1_png_alpha_blackblock"]["status"], "PASS")
            if OpenEXR is not None:
                self.assertEqual(rep["gates"]["G-RT2_depth_convention"]["status"], "PASS")
            self.assertEqual(rep["gates"]["G-RT3_engine_anomalies"]["status"], "PASS")
            self.assertEqual(rep["gates"]["G-RT4_local_shadow_edge_sharpness"]["status"], "PASS")
            self.assertEqual(rep["gates"]["G-RT5_intradataset_dedup_density"]["status"], "PASS")
            self.assertEqual(rep["gates"]["G-RT6_cross_dataset_dedup"]["status"], "PASS")
            self.assertEqual(rep["gates"]["G-RT7_qwen_redteam_and_role_check"]["status"], "PASS")
            self.assertEqual(rep["gates"]["G-RT8_stereo_true_disparity"]["status"], "SKIP")
            self.assertEqual(rep["gates"]["G-RT9_framing_wall_blur"]["status"], "PASS")
            self.assertEqual(rep["gates"]["G-RT10_segment_time_integrity"]["status"], "PASS")

    # ── G-RT1 Tests ──

    def test_grt1_rejects_force_rgba8_albedo_alpha_lt255(self):
        def inject_alpha(state, _fdir):
            if state["idx"] == 3:
                rgba = np.dstack([state["alb_hi"], np.full(state["alb_hi"].shape[:2], 60, dtype=np.uint8)])
                state["alb_hi"] = rgba
                state["alb_hi_mode"] = "RGBA"

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-alpha-trap-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=inject_alpha)
            rep = aa.run_adversarial_audit([ds])
            self.assertEqual(rep["verdict"], "FAIL")
            g1 = rep["gates"]["G-RT1_png_alpha_blackblock"]
            self.assertEqual(g1["status"], "FAIL")
            self.assertEqual(g1["violations"][0]["kind"], "alpha_blackblock_risk")
            self.assertEqual(g1["violations"][0]["channel"], "albedo")
            self.assertEqual(g1["violations"][0]["alpha_min"], 60)

    def test_grt1_catches_unlisted_png_with_alpha_hole(self):
        def inject_unlisted(state, fdir):
            if state["idx"] == 1:
                arr = np.full((80, 160, 4), [120, 120, 240, 255], dtype=np.uint8)
                arr[10:20, 10:20, 3] = 0
                _save_png(fdir / "160x80" / "normal.png", arr, mode="RGBA")

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-unlisted-normal-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=inject_unlisted)
            rep = aa.run_adversarial_audit([ds])
            self.assertEqual(rep["gates"]["G-RT1_png_alpha_blackblock"]["status"], "FAIL")

            # Also verify uncompressed .tar archive catches the exact same unlisted PNG
            tar_p = Path(td) / "gi-unlisted-normal-compact.tar"
            with tarfile.open(tar_p, "w:") as tf:
                for p in sorted(ds.rglob("*")):
                    if p.is_file():
                        tf.add(p, arcname=p.relative_to(ds).as_posix())
            rep_tar = aa.run_adversarial_audit([tar_p])
            self.assertEqual(rep_tar["gates"]["G-RT1_png_alpha_blackblock"]["status"], "FAIL")

    def test_grt1_rejects_partial_zero_alpha_ui_png_and_opaque_rgba_tonemapped(self):
        # 1. Partial A=0 in ui.png (e.g., 90% A=0 like yh-hm43-sample-pose-time) -> FAIL
        def inject_partial_ui(state, fdir):
            if state["idx"] == 0:
                ui_rgba = np.dstack([state["tm_hi"], np.zeros(state["tm_hi"].shape[:2], dtype=np.uint8)])
                ui_rgba[:8, :, 3] = 255  # 90% A=0, 10% A=255
                _save_png(fdir / "160x80" / "ui.png", ui_rgba, mode="RGBA")

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "yh-ui-partial-alpha-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=inject_partial_ui)
            rep = aa.run_adversarial_audit([ds])
            g1 = rep["gates"]["G-RT1_png_alpha_blackblock"]
            self.assertEqual(g1["status"], "FAIL")
            self.assertEqual(g1["violations"][0]["channel"], "ui")
            self.assertEqual(g1["violations"][0]["kind"], "alpha_blackblock_risk")

        # 2. Opaque RGBA (ct=6, A=255 everywhere) on tonemapped.png -> FAIL (forbid_rgba_alpha_channel)
        def inject_opaque_rgba_tm(state, _fdir):
            if state["idx"] == 2:
                state["tm_hi"] = np.dstack([state["tm_hi"], np.full(state["tm_hi"].shape[:2], 255, dtype=np.uint8)])
                state["tm_hi_mode"] = "RGBA"

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-rgba-tonemapped-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=inject_opaque_rgba_tm)
            rep = aa.run_adversarial_audit([ds])
            g1 = rep["gates"]["G-RT1_png_alpha_blackblock"]
            self.assertEqual(g1["status"], "FAIL")
            self.assertEqual(g1["violations"][0]["channel"], "tonemapped")
            self.assertEqual(g1["violations"][0]["kind"], "forbid_rgba_alpha_channel")

    # ── G-RT2 Tests ──

    @unittest.skipIf(OpenEXR is None, "OpenEXR not installed")
    def test_grt2_rejects_nan_depth_and_silent_standard_z_reversal(self):
        # 1. NaN injection
        def inject_nan(state, _fdir):
            if state["idx"] == 2:
                state["d_hi"][5, 5] = np.nan

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-nan-depth-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=inject_nan)
            rep = aa.run_adversarial_audit([ds])
            self.assertEqual(rep["gates"]["G-RT2_depth_convention"]["status"], "FAIL")
            kinds = {v["kind"] for v in rep["gates"]["G-RT2_depth_convention"]["violations"]}
            self.assertIn("non_finite_depth", kinds)

        # 2. Silent standard-Z reversal (sky=1.0, ground=0.15..0.80, undeclared or declared reverse-Z)
        def inject_std_z(state, _fdir):
            state["d_lo"] = (1.0 - state["d_lo"]).astype(np.float32)
            state["d_hi"] = (1.0 - state["d_hi"]).astype(np.float32)
            state["depth_meaning"] = "深度，float32，0-1"

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "roco-silent-stdz-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=inject_std_z)
            rep = aa.run_adversarial_audit([ds])
            self.assertEqual(rep["gates"]["G-RT2_depth_convention"]["status"], "FAIL")
            kinds = {v["kind"] for v in rep["gates"]["G-RT2_depth_convention"]["violations"]}
            self.assertIn("depth_silent_reversal", kinds)

        # 3. Explicitly declared standard-Z passes ONLY when --allow-declared-standard-z is enabled
        def inject_declared_std_z(state, _fdir):
            state["d_lo"] = (1.0 - state["d_lo"]).astype(np.float32)
            state["d_hi"] = (1.0 - state["d_hi"]).astype(np.float32)
            state["depth_meaning"] = "深度，float32，0-1，standard-Z（越远越大）"

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "roco-declared-stdz-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=inject_declared_std_z)
            rep_strict = aa.run_adversarial_audit([ds])
            self.assertEqual(rep_strict["gates"]["G-RT2_depth_convention"]["status"], "FAIL")
            rep_allow = aa.run_adversarial_audit([ds], allow_declared_standard_z=True)
            self.assertEqual(rep_allow["gates"]["G-RT2_depth_convention"]["status"], "PASS")

    @unittest.skipIf(OpenEXR is None, "OpenEXR not installed")
    def test_grt2_catches_right_depth_nan_skyless_indoor_stdz_and_camera_meta_conflict(self):
        # 1. Stereo right_depth.exr with NaN -> FAIL
        def inject_rdepth_nan(state, _fdir):
            if state["idx"] == 2:
                state["r_d_hi"][4, 4] = np.nan

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "samples" / "yh-stereo-rdepth-nan-compact"
            _build_clean_redteam_dataset(ds, n_frames=6, stereo=True, mutate_fn=inject_rdepth_nan)
            rep = aa.run_adversarial_audit([ds])
            g2 = rep["gates"]["G-RT2_depth_convention"]
            self.assertEqual(g2["status"], "FAIL")
            self.assertTrue(any(v.get("channel") == "right_depth" and v["kind"] == "non_finite_depth" for v in g2["violations"]))

        # 2. Skyless indoor Standard-Z in [0.86, 0.985] with ceiling closer than floor (top_med < bot_med) -> FAIL
        def inject_indoor_stdz(state, _fdir):
            for key in ("d_lo", "d_hi"):
                h, w = state[key].shape
                gy = np.linspace(0.86, 0.985, h, dtype=np.float32)[:, None]
                state[key] = np.repeat(gy, w, axis=1)
            state["depth_meaning"] = "深度，float32，0-1"

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "roco-indoor-stdz-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=inject_indoor_stdz)
            rep = aa.run_adversarial_audit([ds])
            g2 = rep["gates"]["G-RT2_depth_convention"]
            self.assertEqual(g2["status"], "FAIL", g2)
            kinds = {v["kind"] for v in g2["violations"]}
            self.assertIn("depth_silent_reversal", kinds)

        # 3. camera_meta.reverse_z=False + Standard-Z camera_proj conflicts with reverse_z delivery -> FAIL
        def inject_cam_meta_stdz(state, _fdir):
            if state["idx"] == 11:
                state["extra_meta"]["camera_meta"] = {"reverse_z": False}
                P_std = np.zeros((4, 4), dtype=np.float64)
                P_std[0, 0], P_std[1, 1] = 1.0, 2.0
                P_std[2, 2], P_std[2, 3], P_std[3, 2] = -1.0002, -0.25, -1.0
                state["extra_meta"]["camera_proj"] = P_std.tolist()

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-cam-meta-conflict-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=inject_cam_meta_stdz)
            rep = aa.run_adversarial_audit([ds])
            g2 = rep["gates"]["G-RT2_depth_convention"]
            self.assertEqual(g2["status"], "FAIL", g2)
            kinds = {v["kind"] for v in g2["violations"]}
            self.assertIn("depth_camera_convention_mismatch", kinds)

    # ── G-RT3 Tests ──

    def test_grt3_rejects_native_history_taa_gl_errors_and_bad_restore(self):
        # 1. native_history != []
        def inject_nh(state, _fdir):
            if state["idx"] == 0:
                state["extra_meta"]["qc"]["native_history"] = ["prev_frame_lighting_0x123"]

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-nh-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=inject_nh)
            rep = aa.run_adversarial_audit([ds])
            self.assertEqual(rep["gates"]["G-RT3_engine_anomalies"]["status"], "FAIL")
            self.assertEqual(rep["gates"]["G-RT3_engine_anomalies"]["violations"][0]["kind"], "native_history_non_empty")

        # 2. post.replay contains TAA + gl_errors > 0 + restore != ok via sidecars
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-sidecar-bad-compact"
            _build_clean_redteam_dataset(ds, n_frames=12)
            (ds / "replay.json").write_text(json.dumps({"post": {"replay": ["Bloom", "TAA_Resolve", "Tonemap"]}}), encoding="utf-8")
            (ds / "release-qc.json").write_text(json.dumps({"gl_errors": 3, "restore": {"ok": False}}), encoding="utf-8")
            rep = aa.run_adversarial_audit([ds])
            g3 = rep["gates"]["G-RT3_engine_anomalies"]
            self.assertEqual(g3["status"], "FAIL")
            kinds = {v["kind"] for v in g3["violations"]}
            self.assertIn("post_replay_contains_taa", kinds)
            self.assertIn("gl_errors_nonzero", kinds)
            self.assertIn("restore_not_ok", kinds)

        # 3. Explicit taa_bypass wording must NOT false-positive
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-taa-bypass-ok-compact"
            _build_clean_redteam_dataset(ds, n_frames=12)
            (ds / "replay.json").write_text(json.dumps({"post": {"replay": ["Bloom", "taa_bypass", "Tonemap"]}}), encoding="utf-8")
            rep = aa.run_adversarial_audit([ds])
            self.assertEqual(rep["gates"]["G-RT3_engine_anomalies"]["status"], "PASS")

    def test_grt3_catches_real_replay_json_dict_passes_native_history_and_tonemap_native_reads(self):
        # Adversarial PoC matching real f*.replay.json schema where passes is a dict
        real_replay = {
            "frame": 1000,
            "passes": {
                "gbuffer": [{"w": 2140, "h": 968}],
                "tonemap": [{"w": 2140, "h": 968}],
                "post": {"ops": ["bloom:1070x484", "blur1:1070x484", "blur2:1070x484", "blur3:1070x484"]},
                "tone_check": False,
            },
            "reads": [
                {
                    "tier": "2140x968",
                    "light": [
                        {"replayed": True, "reads": [{"w": 2140, "h": 968, "kind": "native", "fmt": 122}]}
                    ],
                    "tonemap": [
                        {"reads": [{"binding": 3, "w": 1070, "h": 484, "fmt": 122, "kind": "native"}]}
                    ],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-real-replay-leak-compact"
            _build_clean_redteam_dataset(ds, n_frames=12)
            (ds / "f0000001000.replay.json").write_text(json.dumps(real_replay), encoding="utf-8")
            rep = aa.run_adversarial_audit([ds])
            g3 = rep["gates"]["G-RT3_engine_anomalies"]
            self.assertEqual(g3["status"], "FAIL", g3)
            self.assertIn("f0000001000.replay.json", g3["sidecars_checked"])
            kinds = {v["kind"] for v in g3["violations"]}
            self.assertIn("native_history_non_empty", kinds)
            self.assertIn("tonemap_motion_blur_native_read", kinds)
            self.assertIn("tonemap_native_screen_read", kinds)

    # ── G-RT4 Tests ──

    def test_grt4_rejects_blurred_shadows_and_blurred_outer_border(self):
        # 1. Blur dark/shadow pixels on hi-res tonemapped while albedo stays crisp
        def blur_shadows(state, _fdir):
            tm = state["tm_hi"]
            luma = aa._rgb_to_luma(tm)
            blurred = np.asarray(Image.fromarray(tm, "RGB").filter(ImageFilter.GaussianBlur(radius=3.0)), dtype=np.uint8)
            sh = (luma >= 8.0) & (luma <= 115.0)
            out = tm.copy()
            out[sh] = blurred[sh]
            state["tm_hi"] = out

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "roco-blur-shadow-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=blur_shadows)
            rep = aa.run_adversarial_audit([ds])
            g4 = rep["gates"]["G-RT4_local_shadow_edge_sharpness"]
            self.assertEqual(g4["status"], "FAIL", g4)
            kinds = {v["kind"] for v in g4["violations"]}
            self.assertTrue(
                "shadow_low_tm_over_albedo" in kinds or "shadow_low_hilo_sharpness_gain" in kinds,
                kinds,
            )

        # 2. Blur outer 10% border while keeping center crisp
        def blur_border(state, _fdir):
            tm = state["tm_hi"]
            h, w, _ = tm.shape
            bh, bw = max(2, int(round(h * 0.12))), max(2, int(round(w * 0.12)))
            blurred = np.asarray(Image.fromarray(tm, "RGB").filter(ImageFilter.GaussianBlur(radius=3.5)), dtype=np.uint8)
            out = tm.copy()
            out[:bh, :] = blurred[:bh, :]
            out[h - bh :, :] = blurred[h - bh :, :]
            out[:, :bw] = blurred[:, :bw]
            out[:, w - bw :] = blurred[:, w - bw :]
            state["tm_hi"] = out

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-blur-border-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=blur_border)
            rep = aa.run_adversarial_audit([ds])
            g4 = rep["gates"]["G-RT4_local_shadow_edge_sharpness"]
            self.assertEqual(g4["status"], "FAIL", g4)
            kinds = {v["kind"] for v in g4["violations"]}
            self.assertTrue(
                "border_low_tm_over_albedo" in kinds or "border_low_hilo_sharpness_gain" in kinds,
                kinds,
            )

    # ── G-RT5 Tests ──

    def test_grt5_rejects_static_and_duplicate_padding(self):
        fixed_hi = _rich_frame_rgb(160, 80, seed=42)
        fixed_lo = np.asarray(Image.fromarray(fixed_hi, "RGB").resize((80, 40), Image.Resampling.BICUBIC), dtype=np.uint8)

        def make_static(state, _fdir):
            state["tm_hi"] = fixed_hi.copy()
            state["tm_lo"] = fixed_lo.copy()

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-static-padding-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=make_static)
            rep = aa.run_adversarial_audit([ds])
            g5 = rep["gates"]["G-RT5_intradataset_dedup_density"]
            self.assertEqual(g5["status"], "FAIL")
            kinds = {v["kind"] for v in g5["violations"]}
            self.assertIn("static_or_near_static", kinds)
            self.assertIn("excessive_near_duplicates", kinds)
            self.assertIn("low_unique8_diversity", kinds)
            self.assertEqual(g5["unique_8"], 1)

    # ── G-RT6 Tests ──

    def test_grt6_cross_dataset_visual_and_camera_dedup(self):
        with tempfile.TemporaryDirectory() as td:
            # Global-world game (yh-*) enforces both visual and 3D Euclidean camera trajectory overlap
            ds_a = Path(td) / "yh-region-a-compact"
            ds_dup = Path(td) / "yh-region-a-copy-compact"
            ds_distinct = Path(td) / "yh-region-b-compact"
            ds_same_cam = Path(td) / "yh-region-a-reshot-compact"

            _build_clean_redteam_dataset(ds_a, n_frames=12, seed_offset=0, cam_origin=(0.0, 1.5, 0.0))
            _build_clean_redteam_dataset(ds_dup, n_frames=12, seed_offset=0, cam_origin=(500.0, 1.5, 500.0))
            _build_clean_redteam_dataset(ds_distinct, n_frames=12, seed_offset=300, cam_origin=(900.0, 1.5, 900.0))
            _build_clean_redteam_dataset(ds_same_cam, n_frames=12, seed_offset=600, cam_origin=(0.5, 1.5, 0.5))

            idx_path = Path(td) / "catalog.json"
            aa.build_catalog_index([ds_a], out_path=idx_path)

            # Distinct dataset passes
            rep_ok = aa.run_adversarial_audit([ds_distinct], catalog_index_path=idx_path)
            self.assertEqual(rep_ok["gates"]["G-RT6_cross_dataset_dedup"]["status"], "PASS")

            # Visual duplicate fails
            rep_vis = aa.run_adversarial_audit([ds_dup], catalog_index_path=idx_path)
            self.assertEqual(rep_vis["gates"]["G-RT6_cross_dataset_dedup"]["status"], "FAIL")

            # Same 3D camera trajectory fails on global-world games
            rep_cam = aa.run_adversarial_audit([ds_same_cam], catalog_index_path=idx_path)
            self.assertEqual(rep_cam["gates"]["G-RT6_cross_dataset_dedup"]["status"], "FAIL")

            # Requiring catalog index without providing it fails
            rep_req = aa.run_adversarial_audit([ds_distinct], require_catalog_index=True)
            self.assertEqual(rep_req["gates"]["G-RT6_cross_dataset_dedup"]["status"], "FAIL")

            # Full N x N catalog audit detects the duplicate pair
            idx_all = Path(td) / "catalog_all.json"
            aa.build_catalog_index([ds_a, ds_dup, ds_distinct], out_path=idx_all)
            nxn = aa.audit_catalog_nxn(idx_all)
            self.assertEqual(nxn["verdict"], "FAIL")
            self.assertEqual(nxn["duplicate_pair_count"], 1)
            pair = {nxn["duplicate_pairs"][0]["dataset_a"], nxn["duplicate_pairs"][0]["dataset_b"]}
            self.assertEqual(pair, {ds_a.name, ds_dup.name})

    # ── G-RT7 Tests ──

    def test_grt7_training_vs_samples_separation_and_qwen_redteam_hook(self):
        with tempfile.TemporaryDirectory() as td:
            # 1. Sample-named dataset delivered into training bucket -> FAIL
            ds_sample_bad = Path(td) / "yh-hm43-vk-sample-stereo-dx015-compact"
            _build_clean_redteam_dataset(ds_sample_bad, n_frames=6, stereo=True)
            rep_bad = aa.run_adversarial_audit([ds_sample_bad], dataset_role="training")
            self.assertEqual(rep_bad["gates"]["G-RT7_qwen_redteam_and_role_check"]["status"], "FAIL")
            self.assertEqual(
                rep_bad["gates"]["G-RT7_qwen_redteam_and_role_check"]["violations"][0]["kind"],
                "sample_leaked_into_training_bucket",
            )

            # 2. Same dataset placed inside samples/ -> PASS
            ds_sample_ok = Path(td) / "samples" / "yh-hm43-vk-sample-stereo-dx015-compact"
            _build_clean_redteam_dataset(ds_sample_ok, n_frames=6, stereo=True)
            rep_ok = aa.run_adversarial_audit([ds_sample_ok])
            self.assertEqual(rep_ok["gates"]["G-RT7_qwen_redteam_and_role_check"]["status"], "PASS")
            self.assertEqual(rep_ok["gates"]["G-RT8_stereo_true_disparity"]["status"], "PASS")

            # 3. Fail-closed when --qwen-redteam is enabled without URL/model config
            ds_train = Path(td) / "gi-clean-qwen-test-compact"
            _build_clean_redteam_dataset(ds_train, n_frames=12)
            clean_env = {
                k: v for k, v in os.environ.items()
                if k not in ("QWEN_API_URL", "VISION_API_URL", "VISION_API_BASE_URL", "OPENAI_BASE_URL", "QWEN_MODEL", "VISION_MODEL")
            }
            with patch.dict(os.environ, clean_env, clear=True):
                with self.assertRaises(aa.AdversarialAuditError):
                    aa.run_adversarial_audit([ds_train], qwen_redteam=True)

            # 4. Mocked --qwen-redteam generates all 3 collages and enforces REJECT/PASS with strict schema
            col_dir = Path(td) / "collages"

            def fake_pass(img_path, *_args, **kwargs):
                kind = kwargs.get("collage_kind") or Path(img_path).stem.split("_")[0]
                if kind == "consumer":
                    data = {"verdict": "PASS", "black_blocks": False, "channel_corrupt": False, "ui_leak": False, "uid_or_popup": False, "summary": "all clean"}
                elif kind == "filmstrip":
                    data = {"verdict": "PASS", "static_or_duplicate": False, "summary": "all clean"}
                else:
                    data = {"verdict": "PASS", "shadow_blur_mosaic": False, "edge_ghosting_blur": False, "overall_blur": False, "summary": "all clean"}
                return {"ok": True, "model": "test-vlm", "data": data}

            with patch.object(aa, "_call_qwen_vision", side_effect=fake_pass):
                rep_qp = aa.run_adversarial_audit(
                    [ds_train],
                    qwen_redteam=True,
                    qwen_url="http://example.invalid/v1/chat/completions",
                    qwen_model="test-vlm",
                    collage_dir=col_dir,
                )
                self.assertEqual(rep_qp["gates"]["G-RT7_qwen_redteam_and_role_check"]["status"], "PASS")
                self.assertTrue((col_dir / "consumer_channels.jpg").is_file())
                self.assertTrue((col_dir / "filmstrip.jpg").is_file())
                self.assertTrue((col_dir / "detail_crops.jpg").is_file())

            def fake_reject(img_path, *_args, **kwargs):
                if Path(img_path).name == "detail_crops.jpg":
                    return {
                        "ok": True,
                        "model": "test-vlm",
                        "data": {"verdict": "REJECT", "shadow_blur_mosaic": True, "edge_ghosting_blur": False, "overall_blur": False, "summary": "阴影马赛克糊化"},
                    }
                return fake_pass(img_path, **kwargs)

            with patch.object(aa, "_call_qwen_vision", side_effect=fake_reject):
                rep_qr = aa.run_adversarial_audit(
                    [ds_train],
                    qwen_redteam=True,
                    qwen_url="http://example.invalid/v1/chat/completions",
                    qwen_model="test-vlm",
                )
                self.assertEqual(rep_qr["verdict"], "FAIL")
                self.assertEqual(rep_qr["gates"]["G-RT7_qwen_redteam_and_role_check"]["status"], "FAIL")

    # ── G-RT8 Tests (Stereo True Disparity Zero-Tolerance Gate) ──

    def test_grt8_stereo_catches_single_identical_stale_ubo_frame(self):
        # Simulate yh-hm43-vk-sample-stereo-dx015 frame 3c72ad5a-4778: 1 frame has L == R (tm MAE=0, depth MAE=0)
        def inject_stale_ubo(state, _fdir):
            if state["idx"] == 4:
                state["r_tm_hi"] = state["tm_hi"].copy()
                state["r_tm_lo"] = state["tm_lo"].copy()
                state["r_d_hi"] = state["d_hi"].copy()
                state["r_d_lo"] = state["d_lo"].copy()

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "samples" / "yh-hm43-vk-sample-stereo-dx015-compact"
            _build_clean_redteam_dataset(ds, n_frames=8, stereo=True, mutate_fn=inject_stale_ubo)
            rep = aa.run_adversarial_audit([ds])
            self.assertEqual(rep["verdict"], "FAIL")
            g8 = rep["gates"]["G-RT8_stereo_true_disparity"]
            self.assertEqual(g8["status"], "FAIL")
            kinds = {v["kind"] for v in g8["violations"]}
            self.assertIn("stereo_zero_rgb_disparity", kinds)
            if OpenEXR is not None:
                self.assertIn("stereo_zero_depth_disparity", kinds)
            # Specifically pinpoints frame 1004 (idx=4)
            bad_frames = {v["frame"] for v in g8["violations"]}
            self.assertEqual(bad_frames, {"abcd1234-1004"})

    def test_grt8_stereo_rejects_zero_cam_delta_pose(self):
        def inject_zero_delta(state, _fdir):
            if state["idx"] == 2:
                state["extra_meta"]["cam_delta"] = {
                    "applied": True,
                    "dx": 0.0,
                    "dy": 0.0,
                    "dz": 0.0,
                    "perturbed_pos": list(state["cam_pos"]),
                    "perturbed_view": state["camera_view"],
                }

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "samples" / "gi-sample-stereo-zero-delta-compact"
            _build_clean_redteam_dataset(ds, n_frames=6, stereo=True, mutate_fn=inject_zero_delta)
            rep = aa.run_adversarial_audit([ds])
            g8 = rep["gates"]["G-RT8_stereo_true_disparity"]
            self.assertEqual(g8["status"], "FAIL")
            self.assertEqual(g8["violations"][0]["kind"], "stereo_invalid_or_zero_cam_delta")

    # ── CLI & delivery_audit --adversarial integration ──

    def test_cli_and_delivery_audit_adversarial_integration(self):
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-cli-clean-compact"
            ds_ref = Path(td) / "gi-cli-ref-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, seed_offset=0)
            _build_clean_redteam_dataset(ds_ref, n_frames=12, seed_offset=500, cam_origin=(800.0, 40.0, 800.0))
            cat_idx = Path(td) / "catalog.json"
            aa.build_catalog_index([ds_ref], out_path=cat_idx)
            out_json = Path(td) / "report.json"

            # Without catalog index, CLI exits 1 (INCOMPLETE)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_inc = aa.main([str(ds)])
            self.assertEqual(rc_inc, 1)

            buf_out, buf_err = io.StringIO(), io.StringIO()
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                rc = aa.main([str(ds), "--catalog-index", str(cat_idx), "--json", str(out_json)])
            self.assertEqual(rc, 0, buf_err.getvalue())
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded["verdict"], "PASS")
            self.assertEqual(len(loaded["gates"]), 10)

            # Test delivery_audit --adversarial integration with --catalog-index & --require-catalog-index
            da_out = Path(td) / "da_report.json"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_da = da.main([
                    str(ds), "--no-sha256", "--sift-samples", "0", "--adversarial",
                    "--catalog-index", str(cat_idx), "--require-catalog-index", "--json", str(da_out),
                ])
            self.assertEqual(rc_da, 0)
            da_rep = json.loads(da_out.read_text(encoding="utf-8"))
            self.assertIn("G-RT1_png_alpha_blackblock", da_rep["gates"])
            self.assertIn("G-RT10_segment_time_integrity", da_rep["gates"])


class TestAdversarialRegressionHarness(unittest.TestCase):
    """Permanent regression harness covering G-RT1..G-RT10 edge cases, zero-FP calibration controls,
    cross-time dedup, floating-origin coordinate handling, VLM error states, and stereo invariants."""

    # ── G-RT4 tail blur & G-RT9 wall-clip / dead-blur / tail collapse / zero-FP controls ──

    def test_grt4_catches_40pct_blurred_tail_hidden_behind_clean_median(self):
        def blur_tail_40pct(state, _fdir):
            if state["idx"] >= 12:  # 8/20 = 40% blurred tail (median stays clean!)
                state["tm_hi"] = np.asarray(
                    Image.fromarray(state["tm_hi"], "RGB").filter(ImageFilter.GaussianBlur(radius=4.0)),
                    dtype=np.uint8,
                )

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-tail-blur-40pct-compact"
            _build_clean_redteam_dataset(ds, n_frames=20, mutate_fn=blur_tail_40pct)
            rep = aa.run_adversarial_audit([ds])
            g4 = rep["gates"]["G-RT4_local_shadow_edge_sharpness"]
            self.assertEqual(g4["status"], "FAIL", g4)
            self.assertTrue(any("tail_blur" in v["kind"] for v in g4["violations"]), g4["violations"])

    def test_grt9_catches_wall_clip_dead_blur_tail_collapse_and_zero_fp_controls(self):
        # 1. Single-frame severe wall-clip + flat rock face -> FAIL
        def inject_wall_clip(state, _fdir):
            if state["idx"] == 5:
                state["tm_hi"] = np.full_like(state["tm_hi"], 110)
                state["d_hi"] = np.full_like(state["d_hi"], 0.94, dtype=np.float32)

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-wall-clip-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=inject_wall_clip)
            rep = aa.run_adversarial_audit([ds])
            g9 = rep["gates"]["G-RT9_framing_wall_blur"]
            self.assertEqual(g9["status"], "FAIL", g9)
            kinds = {v["kind"] for v in g9["violations"]}
            self.assertIn("absolute_dead_blur_frame", kinds)
            if OpenEXR is not None:
                self.assertIn("wall_clip_or_rock_face", kinds)

        # 2. Tail-frame blur collapse (only frames[-1] drops to lap14 ~ 50 vs median ~ 5000) -> FAIL
        def inject_tail_collapse(state, _fdir):
            if state["idx"] == 11:
                state["tm_hi"] = np.asarray(
                    Image.fromarray(state["tm_hi"], "RGB").filter(ImageFilter.GaussianBlur(radius=6.0)),
                    dtype=np.uint8,
                )

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-tail-collapse-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=inject_tail_collapse)
            rep = aa.run_adversarial_audit([ds])
            g9 = rep["gates"]["G-RT9_framing_wall_blur"]
            self.assertEqual(g9["status"], "FAIL", g9)
            self.assertIn("tail_frame_collapse", {v["kind"] for v in g9["violations"]})

        # 3. Zero-FP calibration control: soft pastel grass (lap14 ~ 55, open sky depth dP50 ~ 0.02) MUST PASS G-RT9!
        def make_pastel_grass(state, _fdir):
            rng = np.random.default_rng(state["idx"] + 90)
            h, w, _ = state["tm_hi"].shape
            gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
            base = 140.0 + 18.0 * np.sin(gx * 0.08 + state["idx"]) + 10.0 * np.cos(gy * 0.08)
            noise = rng.normal(0.0, 1.9, (h, w)).astype(np.float32)  # yields lap14 ~ 55..95 > 25
            rgb = np.stack([
                np.clip(base * 0.85 + noise, 20, 235),
                np.clip(base + noise, 20, 235),
                np.clip(base * 0.75 + noise, 20, 235),
            ], axis=-1).astype(np.uint8)
            state["tm_hi"] = rgb
            # Open-field hyperbolic reverse-Z depth (dP50 ~ 0.02)
            state["d_hi"] = np.where(gy < h // 3, 0.0, 0.025).astype(np.float32)
            state["d_lo"] = np.where(np.mgrid[0:40, 0:80][0] < 13, 0.0, 0.025).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "roco-pastel-grass-control-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=make_pastel_grass)
            rep = aa.run_adversarial_audit([ds])
            g9 = rep["gates"]["G-RT9_framing_wall_blur"]
            self.assertEqual(g9["status"], "PASS", g9)
            self.assertGreater(g9["summary"]["lap14_min"], 25.0)
            self.assertLess(g9["summary"]["lap14_median"], 160.0)

    def test_grt10_orphan_segment_time_jump_and_hitstop_control(self):
        with tempfile.TemporaryDirectory() as td:
            # 1. Orphan single-frame segment on training dataset -> FAIL
            ds_orph = Path(td) / "gi-orphan-seg-compact"
            _build_clean_redteam_dataset(ds_orph, n_frames=12)
            f0_json = sorted(ds_orph.glob("*/frame.json"))[0]
            doc = json.loads(f0_json.read_text(encoding="utf-8"))
            doc["segment"] = "orphan-seg"
            f0_json.write_text(json.dumps(doc), encoding="utf-8")
            rep_o = aa.run_adversarial_audit([ds_orph])
            g10_o = rep_o["gates"]["G-RT10_segment_time_integrity"]
            self.assertEqual(g10_o["status"], "FAIL")
            self.assertIn("orphan_single_frame_segment", {v["kind"] for v in g10_o["violations"]})

            # 2. Combat/hitstop single dt=0 frame passes when tagged combat, fails without combat tag
            for ds_name, expected in (("gi-combat-vfx-hitstop-compact", "PASS"), ("gi-normal-walk-stall-compact", "FAIL")):
                ds_t = Path(td) / ds_name
                _build_clean_redteam_dataset(ds_t, n_frames=12)
                for idx, fj in enumerate(sorted(ds_t.glob("*/frame.json"))):
                    d = json.loads(fj.read_text(encoding="utf-8"))
                    t_idx = idx if idx < 5 else idx - 1  # single dt=0 stall between frame 4 and 5
                    d["engine_time_s"] = round(10.0 + t_idx * 0.033, 6)
                    fj.write_text(json.dumps(d), encoding="utf-8")
                rep_t = aa.run_adversarial_audit([ds_t])
                self.assertEqual(rep_t["gates"]["G-RT10_segment_time_integrity"]["status"], expected, rep_t["gates"]["G-RT10_segment_time_integrity"])

    # ── G-RT1 non-sky pure-black hole, degenerate sidecar, and ui_layer 3D bleed ──

    def test_grt1_black_hole_degenerate_sidecar_and_ui_layer_3d_bleed(self):
        # 1. Non-sky local pure-black hole (40%x40% black patch) on RGB albedo -> FAIL
        def inject_black_hole(state, _fdir):
            if state["idx"] == 2:
                h, w, _ = state["alb_hi"].shape
                state["alb_hi"][h // 3 :, : w // 2, :] = 0

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-albedo-blackhole-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=inject_black_hole)
            rep = aa.run_adversarial_audit([ds])
            g1 = rep["gates"]["G-RT1_png_alpha_blackblock"]
            self.assertEqual(g1["status"], "FAIL", g1)
            self.assertIn("local_pure_black_hole", {v["kind"] for v in g1["violations"]})

        # 2. Degenerate all-zero (0) or all-255 *_alpha.png sidecar -> FAIL;
        #    legitimate constant non-0/255 sidecar (e.g. UE5 indoor ShadingModelID=1) -> PASS!
        def inject_const_zero_sidecar(state, fdir):
            if state["idx"] == 1:
                _save_png(fdir / "160x80" / "albedo_alpha.png", np.zeros((80, 160), dtype=np.uint8), mode="L")

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-const-zero-sidecar-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=inject_const_zero_sidecar)
            rep = aa.run_adversarial_audit([ds])
            g1 = rep["gates"]["G-RT1_png_alpha_blackblock"]
            self.assertEqual(g1["status"], "FAIL", g1)
            self.assertIn("degenerate_constant_alpha_sidecar", {v["kind"] for v in g1["violations"]})

        def inject_legit_ue5_id1_sidecar(state, fdir):
            if state["idx"] == 1:
                _save_png(fdir / "160x80" / "material_alpha.png", np.full((80, 160), 1, dtype=np.uint8), mode="L")

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "yh-legit-const-id1-sidecar-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=inject_legit_ue5_id1_sidecar)
            rep = aa.run_adversarial_audit([ds])
            g1 = rep["gates"]["G-RT1_png_alpha_blackblock"]
            self.assertEqual(g1["status"], "PASS", g1)

        # 3. ui_layer.png 3D scene bleed (90% opaque alpha=255) -> FAIL
        def inject_ui_bleed(state, fdir):
            if state["idx"] == 0:
                bleed = np.full((80, 160, 4), [120, 140, 160, 255], dtype=np.uint8)
                _save_png(fdir / "160x80" / "ui_layer.png", bleed, mode="RGBA")

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-uilayer-bleed-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=inject_ui_bleed)
            rep = aa.run_adversarial_audit([ds])
            g1 = rep["gates"]["G-RT1_png_alpha_blackblock"]
            self.assertEqual(g1["status"], "FAIL", g1)
            self.assertIn("ui_layer_3d_bleed_excessive_opacity", {v["kind"] for v in g1["violations"]})

    # ── G-RT2 full-frame NaN (>32 frames) & ambiguous skyless indoor depth ──

    @unittest.skipIf(OpenEXR is None, "OpenEXR not installed")
    def test_grt2_full_frame_scan_past_32_and_ambiguous_indoor_rejected(self):
        # 1. Poison frame #35 out of 40 (beyond old max_frames=32) with NaN -> MUST FAIL!
        def inject_late_nan(state, _fdir):
            if state["idx"] == 35:
                state["d_hi"][2, 2] = np.nan

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-late-nan-40f-compact"
            _build_clean_redteam_dataset(ds, n_frames=40, lo_size=(32, 16), hi_size=(64, 32), mutate_fn=inject_late_nan)
            rep = aa.run_adversarial_audit([ds])
            g2 = rep["gates"]["G-RT2_depth_convention"]
            self.assertEqual(g2["status"], "FAIL", g2)
            self.assertIn("non_finite_depth", {v["kind"] for v in g2["violations"]})

        # 2. Skyless indoor Standard-Z in [0.42, 0.78] without explicit declaration -> FAIL (no silent ambiguous pass!)
        def inject_ambiguous_indoor(state, _fdir):
            for key in ("d_lo", "d_hi"):
                h, w = state[key].shape
                gy = np.linspace(0.42, 0.78, h, dtype=np.float32)[:, None]
                state[key] = np.repeat(gy, w, axis=1)
            state["depth_meaning"] = "深度，float32，0-1"

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "roco-ambiguous-indoor-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, mutate_fn=inject_ambiguous_indoor)
            rep = aa.run_adversarial_audit([ds])
            g2 = rep["gates"]["G-RT2_depth_convention"]
            self.assertEqual(g2["status"], "FAIL", g2)
            self.assertIn("depth_convention_unverifiable_ambiguous", {v["kind"] for v in g2["violations"]})

    # ── G-RT3 tar sidecars, strict multi-line JSON rejection, missing provenance INCOMPLETE ──

    def test_grt3_tar_sidecars_strict_json_and_zero_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-grt3-test-compact"
            _build_clean_redteam_dataset(ds, n_frames=12)

            # 1. Trailing JSON line `{} \n {"gl_errors": 1}` in replay.json -> strict parse error -> FAIL
            bad_replay = Path(td) / "replay.json"
            bad_replay.write_text('{}\n{"gl_errors": 1}', encoding="utf-8")
            frames = da.discover_frames([ds], [])
            g3_ml = aa.evaluate_grt3_engine_anomalies(frames[:1], extra_json_paths=[bad_replay])
            self.assertEqual(g3_ml["status"], "FAIL", g3_ml)
            self.assertIn("sidecar_json_parse_error", {v["kind"] for v in g3_ml["violations"]})

            # 2. Toxic report.json inside .tar archive MUST FAIL identically to directory mode!
            toxic_report = Path(td) / "report.json"
            toxic_report.write_text('{"gl_errors": 1}', encoding="utf-8")
            tar_p = Path(td) / "fixture.tar"
            with tarfile.open(tar_p, "w:") as tf:
                tf.add(toxic_report, arcname="report.json")
                for p in sorted(ds.rglob("*")):
                    if p.is_file():
                        tf.add(p, arcname=p.relative_to(ds).as_posix())
            rep_tar = aa.run_adversarial_audit([tar_p])
            g3_tar = rep_tar["gates"]["G-RT3_engine_anomalies"]
            self.assertEqual(g3_tar["status"], "FAIL", g3_tar)
            self.assertIn("report.json", g3_tar["sidecars_checked"])
            self.assertIn("gl_errors_nonzero", {v["kind"] for v in g3_tar["violations"]})

            # 3. Zero engine provenance (missing OR empty shells like qc={}, restore=None) -> INCOMPLETE!
            for shell_meta in ({}, {"qc": {}, "restore": None, "post": {}}):
                def strip_provenance(state, _fdir, _sm=shell_meta):
                    state["extra_meta"] = dict(_sm)

                ds_noprov = Path(td) / f"gi-no-provenance-{len(shell_meta)}-compact"
                _build_clean_redteam_dataset(ds_noprov, n_frames=12, mutate_fn=strip_provenance)
                rep_np = aa.run_adversarial_audit([ds_noprov])
                self.assertEqual(rep_np["gates"]["G-RT3_engine_anomalies"]["status"], "INCOMPLETE")

    # ── G-RT5 cross-time loops, interleaved repeats, frozen tails, samples static trash ──

    def test_grt5_cross_time_loops_frozen_tail_and_static_sample(self):
        # 1. 6 distinct frames interleaved 4x across 24 observations (18/24 repeats, adj_MAE high!) -> FAIL!
        bank_hi = [_rich_frame_rgb(160, 80, seed=100 + k * 17) for k in range(6)]
        bank_lo = [np.asarray(Image.fromarray(im, "RGB").resize((80, 40), Image.Resampling.BICUBIC), dtype=np.uint8) for im in bank_hi]

        def interleave_6x4(state, _fdir):
            k = state["idx"] % 6
            state["tm_hi"] = bank_hi[k].copy()
            state["tm_lo"] = bank_lo[k].copy()

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-interleaved-18of24-compact"
            _build_clean_redteam_dataset(ds, n_frames=24, mutate_fn=interleave_6x4)
            rep = aa.run_adversarial_audit([ds])
            g5 = rep["gates"]["G-RT5_intradataset_dedup_density"]
            self.assertEqual(g5["status"], "FAIL", g5)
            self.assertIn("excessive_cross_time_duplicates", {v["kind"] for v in g5["violations"]})
            self.assertEqual(g5["full_unique_count"], 6)

        # 2. 35% frozen tail on 30 frames -> FAIL via frozen_frame_run / low_motion_window
        frozen_hi = _rich_frame_rgb(160, 80, seed=999)
        frozen_lo = np.asarray(Image.fromarray(frozen_hi, "RGB").resize((80, 40), Image.Resampling.BICUBIC), dtype=np.uint8)

        def freeze_tail(state, _fdir):
            if state["idx"] >= 20:
                state["tm_hi"] = frozen_hi.copy()
                state["tm_lo"] = frozen_lo.copy()

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-frozen-tail-compact"
            _build_clean_redteam_dataset(ds, n_frames=30, mutate_fn=freeze_tail)
            rep = aa.run_adversarial_audit([ds])
            g5 = rep["gates"]["G-RT5_intradataset_dedup_density"]
            self.assertEqual(g5["status"], "FAIL", g5)
            kinds = {v["kind"] for v in g5["violations"]}
            self.assertTrue("frozen_frame_run" in kinds or "low_motion_window" in kinds, kinds)

        # 3. 100%-static trash hidden in samples/ WITHOUT static_showcase contract -> FAIL!
        def make_static(state, _fdir):
            state["tm_hi"] = frozen_hi.copy()
            state["tm_lo"] = frozen_lo.copy()

        with tempfile.TemporaryDirectory() as td:
            ds_samp = Path(td) / "samples" / "gi-static-trash-sample-compact"
            _build_clean_redteam_dataset(ds_samp, n_frames=6, mutate_fn=make_static)
            rep_s = aa.run_adversarial_audit([ds_samp])
            g5_s = rep_s["gates"]["G-RT5_intradataset_dedup_density"]
            self.assertEqual(g5_s["status"], "FAIL", g5_s)
            self.assertIn("sample_100pct_static_trash", {v["kind"] for v in g5_s["violations"]})

    # ── G-RT6 empty catalog, basename collision, Unity floating origin, shift+brightness dup ──

    def test_grt6_empty_catalog_spoof_floating_origin_and_shifted_dup(self):
        with tempfile.TemporaryDirectory() as td:
            ds_a = Path(td) / "gi-chasm-compact"
            ds_other_region = Path(td) / "gi-chinju-forest-compact"
            _build_clean_redteam_dataset(ds_a, n_frames=12, seed_offset=0, cam_origin=(0.1, 10.0, 0.2))
            # Unity floating-origin: totally different visuals & altitude Y=220m, but chunk-local (X,Z) ~ (0,0)!
            _build_clean_redteam_dataset(ds_other_region, n_frames=12, seed_offset=350, cam_origin=(0.2, 220.0, 0.1))

            # 1. Empty `{}` catalog index MUST FAIL (never silently pass!)
            empty_cat = Path(td) / "empty.json"
            empty_cat.write_text("{}", encoding="utf-8")
            rep_empty = aa.run_adversarial_audit([ds_a], catalog_index_path=empty_cat, require_catalog_index=True)
            self.assertEqual(rep_empty["gates"]["G-RT6_cross_dataset_dedup"]["status"], "FAIL")
            self.assertEqual(rep_empty["gates"]["G-RT6_cross_dataset_dedup"]["violations"][0]["kind"], "empty_or_invalid_catalog_index")

            # 2. Unity floating-origin cross-nation (Chasm vs Chinju Forest near local XZ=0) MUST PASS (0 FP!)
            idx_a = Path(td) / "cat_gi.json"
            aa.build_catalog_index([ds_a], out_path=idx_a)
            rep_float = aa.run_adversarial_audit([ds_other_region], catalog_index_path=idx_a)
            self.assertEqual(rep_float["gates"]["G-RT6_cross_dataset_dedup"]["status"], "PASS", rep_float["gates"]["G-RT6_cross_dataset_dedup"])
            self.assertEqual(rep_float["gates"]["G-RT6_cross_dataset_dedup"]["coord_mode"], "floating_origin")

            # 3. Basename collision: duplicate dataset renamed to SAME basename `gi-chasm-compact`
            #    with 1 tweaked frame so digest differs -> MUST NOT self-exclude, MUST FAIL!
            spoof_dir = Path(td) / "spoof_parent" / "gi-chasm-compact"
            def slight_tweak(state, _fdir):
                if state["idx"] == 0:
                    state["tm_hi"] = np.clip(state["tm_hi"].astype(np.int16) + 2, 0, 255).astype(np.uint8)
            _build_clean_redteam_dataset(spoof_dir, n_frames=12, seed_offset=0, cam_origin=(0.1, 10.0, 0.2), mutate_fn=slight_tweak)
            rep_spoof = aa.run_adversarial_audit([spoof_dir], catalog_index_path=idx_a)
            self.assertEqual(rep_spoof["gates"]["G-RT6_cross_dataset_dedup"]["status"], "FAIL", rep_spoof["gates"]["G-RT6_cross_dataset_dedup"])

            # 4. Shift + brightness duplicate (horizontal pan + +28 brightness shift) -> MUST FAIL!
            ds_shifted = Path(td) / "gi-chasm-shifted-bright-compact"
            def shift_and_brighten(state, _fdir):
                state["tm_hi"] = np.clip(np.roll(state["tm_hi"], 10, axis=1).astype(np.int16) + 28, 0, 255).astype(np.uint8)
                state["tm_lo"] = np.clip(np.roll(state["tm_lo"], 5, axis=1).astype(np.int16) + 28, 0, 255).astype(np.uint8)
            _build_clean_redteam_dataset(ds_shifted, n_frames=12, seed_offset=0, cam_origin=(50.0, 10.0, 50.0), mutate_fn=shift_and_brighten)
            rep_sh = aa.run_adversarial_audit([ds_shifted], catalog_index_path=idx_a)
            self.assertEqual(rep_sh["gates"]["G-RT6_cross_dataset_dedup"]["status"], "FAIL", rep_sh["gates"]["G-RT6_cross_dataset_dedup"])

    # ── G-RT7 strict schema, CONDITIONAL+hard-defect FAIL, VLM 503 -> PENDING_VLM (exit 2) ──

    def test_grt7_strict_schema_hard_defect_and_pending_vlm_exit2(self):
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "gi-vlm-hardening-compact"
            ds_ref = Path(td) / "gi-vlm-ref-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, seed_offset=0)
            _build_clean_redteam_dataset(ds_ref, n_frames=12, seed_offset=500, cam_origin=(500.0, 100.0, 500.0))
            cat_idx = Path(td) / "cat.json"
            aa.build_catalog_index([ds_ref], out_path=cat_idx)

            # 1. CONDITIONAL with hard defect boolean=True MUST FAIL even when qwen_strict_conditional=False!
            def fake_cond_hard_defect(img_path, *_args, **kwargs):
                kind = kwargs.get("collage_kind")
                if kind == "consumer":
                    return {"ok": True, "model": "test-vlm", "data": {
                        "verdict": "CONDITIONAL", "black_blocks": False, "channel_corrupt": False,
                        "ui_leak": True, "uid_or_popup": False, "summary": "HUD leaked",
                    }}
                if kind == "filmstrip":
                    return {"ok": True, "model": "test-vlm", "data": {"verdict": "PASS", "static_or_duplicate": False, "summary": "ok"}}
                return {"ok": True, "model": "test-vlm", "data": {"verdict": "PASS", "shadow_blur_mosaic": False, "edge_ghosting_blur": False, "overall_blur": False, "summary": "ok"}}

            with patch.object(aa, "_call_qwen_vision", side_effect=fake_cond_hard_defect):
                rep_hd = aa.run_adversarial_audit(
                    [ds], catalog_index_path=cat_idx, qwen_redteam=True,
                    qwen_url="http://example.invalid/v1/chat/completions", qwen_model="test-vlm",
                    qwen_strict_conditional=False,
                )
                self.assertEqual(rep_hd["verdict"], "FAIL")
                self.assertEqual(rep_hd["gates"]["G-RT7_qwen_redteam_and_role_check"]["violations"][0]["kind"], "qwen_redteam_hard_defect")

            # 2. Partial schema response (missing required booleans) -> FAIL!
            def fake_partial_schema(*_args, **_kwargs):
                return {"ok": True, "model": "test-vlm", "data": {"verdict": "PASS", "summary": "missing booleans"}}

            with patch.object(aa, "_call_qwen_vision", side_effect=fake_partial_schema):
                rep_ps = aa.run_adversarial_audit(
                    [ds], catalog_index_path=cat_idx, qwen_redteam=True,
                    qwen_url="http://example.invalid/v1/chat/completions", qwen_model="test-vlm",
                )
                self.assertEqual(rep_ps["verdict"], "FAIL")
                self.assertEqual(rep_ps["gates"]["G-RT7_qwen_redteam_and_role_check"]["violations"][0]["kind"], "vlm_invalid_response_schema")

            # 3. VLM 503 service unavailable -> PENDING_VLM with dedicated exit code 2 (never fail-open!)
            def fake_503(*_args, **_kwargs):
                return {"ok": False, "model": "test-vlm", "error": "HTTP 503", "error_kind": "service_unavailable"}

            with patch.object(aa, "_call_qwen_vision", side_effect=fake_503):
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    rc_503 = aa.main([
                        str(ds), "--catalog-index", str(cat_idx), "--qwen-redteam",
                        "--qwen-url", "http://example.invalid/v1/chat/completions", "--qwen-model", "test-vlm",
                    ])
                self.assertEqual(rc_503, aa.EXIT_PENDING_VLM)

    # ── G-RT8 uniform brightness offset fake stereo, reversed disparity sign, missing right tier/depth ──

    def test_grt8_fake_offset_reversed_sign_and_incomplete_stereo(self):
        # 1. Uniform +2 brightness offset fake stereo -> FAIL!
        def inject_plus2_stereo(state, _fdir):
            state["r_tm_hi"] = np.clip(state["tm_hi"].astype(np.int16) + 2, 0, 255).astype(np.uint8)
            state["r_tm_lo"] = np.clip(state["tm_lo"].astype(np.int16) + 2, 0, 255).astype(np.uint8)

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "samples" / "yh-sample-stereo-plus2-fake-compact"
            _build_clean_redteam_dataset(ds, n_frames=6, stereo=True, mutate_fn=inject_plus2_stereo)
            rep = aa.run_adversarial_audit([ds])
            g8 = rep["gates"]["G-RT8_stereo_true_disparity"]
            self.assertEqual(g8["status"], "FAIL", g8)
            self.assertIn("stereo_uniform_offset_fake_disparity", {v["kind"] for v in g8["violations"]})

        # 2. Reversed horizontal disparity sign (+6px roll when dx=+0.15) -> FAIL!
        def inject_reversed_sign(state, _fdir):
            state["r_tm_hi"] = np.roll(state["tm_hi"], +6, axis=1)
            state["r_tm_lo"] = np.roll(state["tm_lo"], +3, axis=1)

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "samples" / "yh-sample-stereo-reversed-sign-compact"
            _build_clean_redteam_dataset(ds, n_frames=6, stereo=True, mutate_fn=inject_reversed_sign)
            rep = aa.run_adversarial_audit([ds])
            g8 = rep["gates"]["G-RT8_stereo_true_disparity"]
            self.assertEqual(g8["status"], "FAIL", g8)
            self.assertIn("stereo_reversed_disparity_sign", {v["kind"] for v in g8["violations"]})

        # 3. Missing right_tonemapped on high tier + no depth + no measured left/right pose -> FAIL!
        with tempfile.TemporaryDirectory() as td:
            st = Path(td) / "stereo_frame"
            p0_b, p0_s = _save_png(st / "l.png", np.full((24, 32, 3), 80, dtype=np.uint8))
            p1_b, p1_s = _save_png(st / "r.png", np.full((24, 32, 3), 82, dtype=np.uint8))
            p0 = {"file": "l.png", "size": [32, 24], "bytes": p0_b, "sha256": p0_s}
            p1 = {"file": "r.png", "size": [32, 24], "bytes": p1_b, "sha256": p1_s}
            stereo = {
                "name": "stereo", "frame": 0, "job": "fixture", "segment": "s", "source": ("dir", str(st)),
                "meta": {
                    "cam_delta": {"dx": 0.02},
                    "tiers": {
                        "32x24": {"tonemapped": p0, "right_tonemapped": p1},
                        "96x64": {"tonemapped": p0},
                    },
                },
            }
            g8_inc = aa.evaluate_grt8_stereo_disparity([stereo])
            self.assertEqual(g8_inc["status"], "FAIL", g8_inc)
            kinds = {v["kind"] for v in g8_inc["violations"]}
            self.assertIn("stereo_missing_right_tonemapped_tier", kinds)
            self.assertIn("stereo_uniform_offset_fake_disparity", kinds)
            self.assertIn("stereo_invalid_or_zero_cam_delta", kinds)

    def test_catalog_entry_validation_partial_stereo_noncontiguous_time_and_tar_duplicates(self):
        """Regression suite for catalog entry validation, per-tier stereo depth completeness,
        non-contiguous frame timestamp monotonicity, and duplicate normalized tar sidecar members."""
        with tempfile.TemporaryDirectory() as td:
            # 1. G-RT6: {"datasets":[null]} and {"datasets":[{}]} MUST FAIL, and missing-digest entry must NOT self-exclude
            ds = Path(td) / "gi-round2-cat-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, seed_offset=0)
            for label, payload in (("null_entry", {"datasets": [None]}), ("empty_dict", {"datasets": [{}]})):
                cp = Path(td) / f"cat_{label}.json"
                cp.write_text(json.dumps(payload), encoding="utf-8")
                rep = aa.run_adversarial_audit([ds], catalog_index_path=cp, require_catalog_index=True)
                g6 = rep["gates"]["G-RT6_cross_dataset_dedup"]
                self.assertEqual(g6["status"], "FAIL", f"{label}: {g6}")
                self.assertEqual(g6["compared_datasets"], 0)
                self.assertIn("invalid_catalog_index_entry", {v["kind"] for v in g6["violations"]})
                self.assertEqual(aa.audit_catalog_nxn(cp)["verdict"], "FAIL")

            # Missing artifact_digest with same dataset_id and identical visual_descriptors MUST NOT self-exclude
            cat_valid = Path(td) / "cat_nodig.json"
            doc = aa.build_catalog_index([ds])
            del doc["datasets"][0]["artifact_digest"]
            cat_valid.write_text(json.dumps(doc), encoding="utf-8")
            rep_nd = aa.run_adversarial_audit([ds], catalog_index_path=cat_valid, require_catalog_index=True)
            self.assertEqual(rep_nd["gates"]["G-RT6_cross_dataset_dedup"]["status"], "FAIL", rep_nd["gates"]["G-RT6_cross_dataset_dedup"])

            # 2. G-RT8: deleting BOTH depth & right_depth on ONE of two stereo tiers MUST FAIL!
            if OpenEXR is not None:
                ds_st = Path(td) / "samples" / "yh-sample-stereo-partial-depth-compact"
                _build_clean_redteam_dataset(ds_st, n_frames=6, stereo=True)
                for fj in sorted(ds_st.glob("*/frame.json")):
                    m = json.loads(fj.read_text(encoding="utf-8"))
                    m["tiers"]["160x80"].pop("depth", None)
                    m["tiers"]["160x80"].pop("right_depth", None)
                    fj.write_text(json.dumps(m), encoding="utf-8")
                rep_st = aa.run_adversarial_audit([ds_st])
                g8 = rep_st["gates"]["G-RT8_stereo_true_disparity"]
                self.assertEqual(g8["status"], "FAIL", g8)
                self.assertIn("stereo_missing_right_depth_tier", {v["kind"] for v in g8["violations"]})

            # 3. G-RT10: non-contiguous frame numbers (0, 2, 4, ..., 22) with strictly regressing engine_time_s MUST FAIL!
            ds_step2 = Path(td) / "gi-step2-time-regress-compact"
            _build_clean_redteam_dataset(ds_step2, n_frames=12)
            for idx, fj in enumerate(sorted(ds_step2.glob("*/frame.json"))):
                m = json.loads(fj.read_text(encoding="utf-8"))
                m["frame"] = idx * 2
                m["engine_time_s"] = round(30.0 - idx * 0.5, 6)  # strictly decreasing!
                fj.write_text(json.dumps(m), encoding="utf-8")
            rep_t = aa.run_adversarial_audit([ds_step2])
            g10 = rep_t["gates"]["G-RT10_segment_time_integrity"]
            self.assertEqual(g10["status"], "FAIL", g10)
            self.assertEqual(g10["time_pairs_checked"], 11)
            self.assertIn("engine_time_regression", {v["kind"] for v in g10["violations"]})

            # Control: same non-contiguous step=2 frames with valid increasing time (0.066s per step=2) PASSES!
            for idx, fj in enumerate(sorted(ds_step2.glob("*/frame.json"))):
                m = json.loads(fj.read_text(encoding="utf-8"))
                m["engine_time_s"] = round(10.0 + idx * 0.066, 6)
                fj.write_text(json.dumps(m), encoding="utf-8")
            rep_t_ok = aa.run_adversarial_audit([ds_step2])
            self.assertEqual(rep_t_ok["gates"]["G-RT10_segment_time_integrity"]["status"], "PASS")

            # 4. G-RT3: appended duplicate report.json (first gl_errors=0, second gl_errors=1) in .tar AND .tar.gz MUST FAIL!
            clean_rep = Path(td) / "clean_report.json"
            clean_rep.write_text('{"gl_errors": 0}', encoding="utf-8")
            toxic_rep = Path(td) / "toxic_report.json"
            toxic_rep.write_text('{"gl_errors": 1}', encoding="utf-8")
            for ext, mode in (("tar", "w:"), ("tar.gz", "w:gz")):
                arc = Path(td) / f"dup_sidecar.{ext}"
                with tarfile.open(arc, mode) as tf:
                    tf.add(clean_rep, arcname="report.json")
                    tf.add(toxic_rep, arcname="./report.json")
                    for p in sorted(ds.rglob("*")):
                        if p.is_file():
                            tf.add(p, arcname=p.relative_to(ds).as_posix())
                rep_arc = aa.run_adversarial_audit([arc])
                g3 = rep_arc["gates"]["G-RT3_engine_anomalies"]
                self.assertEqual(g3["status"], "FAIL", f"{ext}: {g3}")
                kinds = {v["kind"] for v in g3["violations"]}
                self.assertIn("gl_errors_nonzero", kinds, f"{ext}: {kinds}")
                self.assertIn("duplicate_tar_member", kinds, f"{ext}: {kinds}")

    def test_grt6_zero_compare_grt10_gap_and_segment_missing_time_tar_dup_frame_json_and_grt8_corrupt_exr(self):
        """Regression suite for:
        (1) G-RT6 self-only / cross-game-only / dimension-mismatched catalog MUST NOT PASS (compared==0 rejected);
        (2) G-RT10 regression across a missing-timestamp gap and per-segment missing timestamps;
        (3) G-RT3 duplicate normalized frame.json inside .tar/.tar.gz (first gl_errors=1, second gl_errors=0) MUST FAIL;
        (4) G-RT8 corrupted depth EXR on one tier of a stereo frame MUST FAIL.
        """
        with tempfile.TemporaryDirectory() as td:
            ds_gi = Path(td) / "gi-r3-target-compact"
            ds_yh = Path(td) / "yh-r3-othergame-compact"
            _build_clean_redteam_dataset(ds_gi, n_frames=12, seed_offset=0)
            _build_clean_redteam_dataset(ds_yh, n_frames=12, seed_offset=200)

            # 1a. Self-only catalog index -> compared_datasets == 0 -> FAIL under require_catalog_index=True, INCOMPLETE otherwise
            cat_self = Path(td) / "cat_self.json"
            aa.build_catalog_index([ds_gi], out_path=cat_self)
            rep_self_req = aa.run_adversarial_audit([ds_gi], catalog_index_path=cat_self, require_catalog_index=True)
            g6_sr = rep_self_req["gates"]["G-RT6_cross_dataset_dedup"]
            self.assertEqual(g6_sr["status"], "FAIL", g6_sr)
            self.assertEqual(g6_sr["compared_datasets"], 0)
            self.assertIn("no_comparable_catalog_entries", {v["kind"] for v in g6_sr["violations"]})
            rep_self_opt = aa.run_adversarial_audit([ds_gi], catalog_index_path=cat_self, require_catalog_index=False)
            self.assertEqual(rep_self_opt["gates"]["G-RT6_cross_dataset_dedup"]["status"], "INCOMPLETE")

            # 1b. Cross-game-only catalog index -> compared_datasets == 0 -> FAIL under require_catalog_index=True
            cat_xgame = Path(td) / "cat_xgame.json"
            aa.build_catalog_index([ds_yh], out_path=cat_xgame)
            rep_xg = aa.run_adversarial_audit([ds_gi], catalog_index_path=cat_xgame, require_catalog_index=True)
            g6_xg = rep_xg["gates"]["G-RT6_cross_dataset_dedup"]
            self.assertEqual(g6_xg["status"], "FAIL", g6_xg)
            self.assertEqual(g6_xg["compared_datasets"], 0)
            self.assertIn("no_comparable_catalog_entries", {v["kind"] for v in g6_xg["violations"]})

            # 1c. Dimension-mismatched placeholder [[1, 2, 3]] MUST NOT count as compared and MUST FAIL
            cat_dim = Path(td) / "cat_dim.json"
            cat_dim.write_text(json.dumps({"datasets": [{"dataset_id": "x", "visual_descriptors": [[1, 2, 3]]}]}), encoding="utf-8")
            rep_dim = aa.run_adversarial_audit([ds_gi], catalog_index_path=cat_dim, require_catalog_index=True)
            g6_dim = rep_dim["gates"]["G-RT6_cross_dataset_dedup"]
            self.assertEqual(g6_dim["status"], "FAIL", g6_dim)
            self.assertEqual(g6_dim["compared_datasets"], 0)
            self.assertIn("invalid_catalog_index_entry", {v["kind"] for v in g6_dim["violations"]})

            # 2. G-RT10: frames 0,2,...,22 with frame 10 missing engine_time_s and frame 8->12 regressing 30.264 -> 10.396 MUST FAIL!
            ds_gap = Path(td) / "gi-r3-gap-regress-compact"
            _build_clean_redteam_dataset(ds_gap, n_frames=12)
            for idx, fj in enumerate(sorted(ds_gap.glob("*/frame.json"))):
                m = json.loads(fj.read_text(encoding="utf-8"))
                fno = idx * 2
                m["frame"] = fno
                if fno < 10:
                    m["engine_time_s"] = round(30.0 + idx * 0.066, 6)
                elif fno == 10:
                    m.pop("engine_time_s", None)  # missing timestamp on frame 10
                else:
                    m["engine_time_s"] = round(10.0 + idx * 0.066, 6)  # regressed ~20s across gap 8 -> 12!
                fj.write_text(json.dumps(m), encoding="utf-8")
            rep_gap = aa.run_adversarial_audit([ds_gap])
            g10_gap = rep_gap["gates"]["G-RT10_segment_time_integrity"]
            self.assertEqual(g10_gap["status"], "FAIL", g10_gap)
            self.assertIn("engine_time_regression", {v["kind"] for v in g10_gap["violations"]})

            # 2b. Deleting ALL engine_time_s on a multi-frame training segment (or only on segment 2 of 2) MUST return INCOMPLETE!
            ds_notime = Path(td) / "gi-r3-all-missing-time-compact"
            _build_clean_redteam_dataset(ds_notime, n_frames=12)
            for idx, fj in enumerate(sorted(ds_notime.glob("*/frame.json"))):
                m = json.loads(fj.read_text(encoding="utf-8"))
                m["segment"] = "segA" if idx < 6 else "segB"
                if idx >= 6:
                    m.pop("engine_time_s", None)
                fj.write_text(json.dumps(m), encoding="utf-8")
            rep_nt_seg2 = aa.run_adversarial_audit([ds_notime])
            self.assertEqual(rep_nt_seg2["gates"]["G-RT10_segment_time_integrity"]["status"], "INCOMPLETE")
            self.assertTrue(rep_nt_seg2["gates"]["G-RT10_segment_time_integrity"]["segments_missing_timestamps"])
            for fj in sorted(ds_notime.glob("*/frame.json")):
                m = json.loads(fj.read_text(encoding="utf-8"))
                m.pop("engine_time_s", None)
                fj.write_text(json.dumps(m), encoding="utf-8")
            rep_nt = aa.run_adversarial_audit([ds_notime])
            self.assertEqual(rep_nt["gates"]["G-RT10_segment_time_integrity"]["status"], "INCOMPLETE")

            # 3. G-RT3: duplicate normalized frame.json in .tar/.tar.gz (first gl_errors=1, second gl_errors=0) MUST FAIL!
            f0_dir = sorted(p.parent for p in ds_gi.glob("*/frame.json"))[0]
            clean_fj = json.loads((f0_dir / "frame.json").read_text(encoding="utf-8"))
            toxic_fj = dict(clean_fj, gl_errors=1)
            toxic_fj_path = Path(td) / "toxic_frame.json"
            toxic_fj_path.write_text(json.dumps(toxic_fj), encoding="utf-8")
            rel_f0_json = f"{f0_dir.name}/frame.json"
            for ext, mode in (("tar", "w:"), ("tar.gz", "w:gz")):
                arc = Path(td) / f"dup_fj.{ext}"
                with tarfile.open(arc, mode) as tf:
                    tf.add(toxic_fj_path, arcname=rel_f0_json)
                    for p in sorted(ds_gi.rglob("*")):
                        if p.is_file():
                            tf.add(p, arcname=p.relative_to(ds_gi).as_posix())
                rep_dfj = aa.run_adversarial_audit([arc])
                g3_dfj = rep_dfj["gates"]["G-RT3_engine_anomalies"]
                self.assertEqual(g3_dfj["status"], "FAIL", f"{ext}: {g3_dfj}")
                kinds = {v["kind"] for v in g3_dfj["violations"]}
                self.assertIn("gl_errors_nonzero", kinds, f"{ext}: {kinds}")
                self.assertIn("duplicate_tar_member", kinds, f"{ext}: {kinds}")

            # 4. G-RT8: corrupted EXR on one tier of a stereo frame MUST FAIL!
            if OpenEXR is not None:
                ds_bad_exr = Path(td) / "samples" / "yh-sample-stereo-corrupt-exr-compact"
                _build_clean_redteam_dataset(ds_bad_exr, n_frames=4, stereo=True)
                first_fdir = sorted(p.parent for p in ds_bad_exr.glob("*/frame.json"))[0]
                (first_fdir / "160x80" / "right_depth.exr").write_bytes(b"NOT_A_VALID_EXR")
                rep_ce = aa.run_adversarial_audit([ds_bad_exr])
                g8_ce = rep_ce["gates"]["G-RT8_stereo_true_disparity"]
                self.assertEqual(g8_ce["status"], "FAIL", g8_ce)
                self.assertIn("stereo_depth_decode_error", {v["kind"] for v in g8_ce["violations"]})

    @unittest.skipIf(OpenEXR is None, "OpenEXR not installed")
    def test_grt9_nonsky_dp50_allsky_high_texture_rockwall_and_indoor_zero_fp(self):
        """Regression suite for:
        (1) Sky-diluted dP50: all-pixel dP50 < 0.12 while non-sky foreground dP50_nonsky > 0.12 MUST FAIL;
        (2) All-sky degenerate frame & dominant-sky upward shot MUST NOT crash, emit NaN, or false-positive;
        (3) High-texture vertical rock-wall dead-end (lap14 >= 150) MUST FAIL via near_plane_wall_dead_end;
        (4) Open-room indoor & multi-depth close indoor scenes MUST PASS with zero false positives;
        (5) _eroded_flat_depth_fraction is resolution-invariant and NaN/Inf-safe.
        """
        # 5. Resolution invariance & NaN/Inf safety of _eroded_flat_depth_fraction
        for h, w in ((480, 854), (1440, 2560)):
            gy = np.linspace(0.050, 0.065, h, dtype=np.float32)[:, None]
            plane = np.repeat(gy, w, axis=1)
            fl = aa._eroded_flat_depth_fraction(plane)
            self.assertGreater(fl, 0.90, f"{h}x{w}: {fl}")
        nan_plane = np.full((64, 96), 0.06, dtype=np.float32)
        nan_plane[10:20, 10:20] = np.nan
        nan_plane[30:35, 30:35] = np.inf
        fl_nan = aa._eroded_flat_depth_fraction(nan_plane)
        self.assertTrue(np.isfinite(fl_nan))
        self.assertGreater(fl_nan, 0.50)

        with tempfile.TemporaryDirectory() as td:
            # 1. Sky-diluted dP50: 12% sky (0.0), 42% foreground at 0.115, 46% foreground at 0.145
            #    -> dP50_all = 0.115 (< 0.12), dP50_nonsky = 0.145 (> 0.12) -> MUST FAIL!
            def inject_sky_diluted_boulder(state, _fdir):
                h, w = state["d_hi"].shape
                if state["idx"] == 4:
                    d = np.empty((h, w), dtype=np.float32)
                    r_sky = int(round(h * 0.12))
                    r_mid = int(round(h * 0.54))
                    d[:r_sky, :] = 0.0
                    d[r_sky:r_mid, :] = 0.115
                    d[r_mid:, :] = 0.145
                    state["d_hi"] = d
                    # Moderate boulder texture (lap14 ~ 110 < 150) + flat rock surface
                    rng = np.random.default_rng(77)
                    rock = np.clip(65.0 + rng.normal(0.0, 2.5, (h, w)), 15, 220).astype(np.uint8)
                    state["tm_hi"] = np.stack([rock, rock, rock], axis=-1)
                else:
                    # Realistic open-world hyperbolic depth on clean frames (dP50 ~ 0.025)
                    gy = np.mgrid[0:h, 0:w][0]
                    state["d_hi"] = np.where(gy < h // 3, 0.0, 0.025).astype(np.float32)

            ds_dil = Path(td) / "gi-sky-diluted-boulder-compact"
            _build_clean_redteam_dataset(ds_dil, n_frames=12, mutate_fn=inject_sky_diluted_boulder)
            rep_dil = aa.run_adversarial_audit([ds_dil])
            g9_dil = rep_dil["gates"]["G-RT9_framing_wall_blur"]
            self.assertEqual(g9_dil["status"], "FAIL", g9_dil)
            wall_v = [v for v in g9_dil["violations"] if v["kind"] == "wall_clip_or_rock_face"]
            self.assertTrue(wall_v, g9_dil["violations"])
            self.assertLess(wall_v[0]["worst"]["dP50_all"], 0.12)
            self.assertGreater(wall_v[0]["worst"]["dP50_nonsky"], 0.12)
            self.assertLess(g9_dil["summary"]["max_dP50_all"], 0.12)
            self.assertGreater(g9_dil["summary"]["max_dP50_nonsky"], 0.12)

            # 2a. All-sky degenerate dataset (depth == 0.0 everywhere) -> safe, no crash/NaN, dP50_nonsky is None
            def inject_all_sky(state, _fdir):
                state["d_hi"] = np.zeros_like(state["d_hi"], dtype=np.float32)
                state["d_lo"] = np.zeros_like(state["d_lo"], dtype=np.float32)

            ds_allsky = Path(td) / "gi-all-sky-boundary-compact"
            _build_clean_redteam_dataset(ds_allsky, n_frames=6, mutate_fn=inject_all_sky)
            frames_as = da.discover_frames([ds_allsky], [])
            g9_as = aa.evaluate_grt9_framing_wall_blur(frames_as)
            self.assertEqual(g9_as["status"], "PASS", g9_as)
            self.assertIsNone(g9_as["summary"]["max_dP50_nonsky"])
            self.assertEqual(g9_as["summary"]["max_dP50_all"], 0.0)
            self.assertIsNone(g9_as["summary"]["min_bot_top"])

            # 2b. Extreme pure-sky upward shot (90% sky, 10% foreground spire at 0.18) -> MUST NOT false-positive wall_clip
            def inject_upward_sky(state, _fdir):
                if state["idx"] == 3:
                    h, w = state["d_hi"].shape
                    d = np.zeros((h, w), dtype=np.float32)
                    d[int(h * 0.90) :, :] = 0.18
                    state["d_hi"] = d
                    rng = np.random.default_rng(101)
                    sky_img = np.clip(160.0 + rng.normal(0.0, 2.0, (h, w)), 40, 240).astype(np.uint8)
                    state["tm_hi"] = np.stack([sky_img, sky_img, np.clip(sky_img + 20, 0, 255)], axis=-1)

            ds_upsky = Path(td) / "gi-upward-sky-control-compact"
            _build_clean_redteam_dataset(ds_upsky, n_frames=12, mutate_fn=inject_upward_sky)
            rep_up = aa.run_adversarial_audit([ds_upsky])
            g9_up = rep_up["gates"]["G-RT9_framing_wall_blur"]
            self.assertNotIn("wall_clip_or_rock_face", {v["kind"] for v in g9_up["violations"]}, g9_up)

            # 2c. Half-screen close boulder (55% sky, 45% close rock face at 0.145) -> MUST FAIL wall_clip_or_rock_face!
            def inject_halfsky_boulder(state, _fdir):
                h, w = state["d_hi"].shape
                if state["idx"] == 4:
                    d = np.zeros((h, w), dtype=np.float32)
                    d[int(round(h * 0.55)) :, :] = 0.145
                    state["d_hi"] = d
                    rng = np.random.default_rng(109)
                    rock = np.clip(75.0 + rng.normal(0.0, 2.5, (h, w)), 20, 220).astype(np.uint8)
                    state["tm_hi"] = np.stack([rock, rock, rock], axis=-1)
                else:
                    gy = np.mgrid[0:h, 0:w][0]
                    state["d_hi"] = np.where(gy < h // 3, 0.0, 0.025).astype(np.float32)

            ds_half = Path(td) / "gi-halfsky-boulder-compact"
            _build_clean_redteam_dataset(ds_half, n_frames=12, mutate_fn=inject_halfsky_boulder)
            rep_half = aa.run_adversarial_audit([ds_half])
            g9_half = rep_half["gates"]["G-RT9_framing_wall_blur"]
            self.assertEqual(g9_half["status"], "FAIL", g9_half)
            self.assertIn("wall_clip_or_rock_face", {v["kind"] for v in g9_half["violations"]})

            # 3. High-texture vertical rock-wall dead-end (lap14 > 200 >= 150, low flatE_luma, smooth close vertical depth) -> MUST FAIL!
            def inject_high_texture_rockwall(state, _fdir):
                if state["idx"] >= 6:  # 6/12 = 50% frames stuck facing vertical textured rock wall
                    h, w = state["d_hi"].shape
                    # 1% sliver of sky at very top, 99% continuous close vertical rock wall (bot/top ~ 1.25, dP50_ns ~ 0.058)
                    gy = np.linspace(0.052, 0.065, h, dtype=np.float32)[:, None]
                    d = np.repeat(gy, w, axis=1)
                    d[:1, :] = 0.0
                    state["d_hi"] = d
                    # High-frequency grainy rock texture so lap14 >> 150 and flatE_luma ~ 0
                    rng = np.random.default_rng(500 + state["idx"])
                    grain = np.clip(120.0 + rng.normal(0.0, 12.0, (h, w, 3)), 30, 220).astype(np.uint8)
                    state["tm_hi"] = grain

            ds_rock = Path(td) / "gi-high-texture-rockwall-compact"
            _build_clean_redteam_dataset(ds_rock, n_frames=12, mutate_fn=inject_high_texture_rockwall)
            rep_rock = aa.run_adversarial_audit([ds_rock])
            g9_rock = rep_rock["gates"]["G-RT9_framing_wall_blur"]
            self.assertEqual(g9_rock["status"], "FAIL", g9_rock)
            kinds_rock = {v["kind"] for v in g9_rock["violations"]}
            self.assertIn("near_plane_wall_dead_end", kinds_rock)
            self.assertIn("tail_frame_collapse", kinds_rock)
            self.assertGreater(g9_rock["summary"]["lap14_min"], 150.0)

            # 4a. Open-room indoor scene zero-FP control (sky=0%, bot/top ~ 1.2, smooth walls flatE_depth > 0.90, dP50_ns ~ 0.025 <= 0.04) -> PASS!
            def make_indoor_room(state, _fdir):
                h, w = state["d_hi"].shape
                gy = np.linspace(0.022, 0.029, h, dtype=np.float32)[:, None]
                state["d_hi"] = np.repeat(gy, w, axis=1)
                state["d_lo"] = np.repeat(np.linspace(0.022, 0.029, 40, dtype=np.float32)[:, None], 80, axis=1)

            ds_indoor = Path(td) / "yh-indoor-room-control-compact"
            _build_clean_redteam_dataset(ds_indoor, n_frames=12, mutate_fn=make_indoor_room)
            rep_in = aa.run_adversarial_audit([ds_indoor])
            g9_in = rep_in["gates"]["G-RT9_framing_wall_blur"]
            self.assertEqual(g9_in["status"], "PASS", g9_in)
            self.assertEqual(g9_in["summary"]["min_sky_frac"], 0.0)

            # 4b. Close-up multi-depth indoor shelves/furniture (sky=0%, bot/top ~ 1.2, dP50_ns ~ 0.055, discontinuous depths so flatE_depth < 0.70) -> PASS!
            def make_indoor_shelves(state, _fdir):
                h, w = state["d_hi"].shape
                # Alternating depth strips (shelves/furniture/corridor edges) -> discontinuous depth, low flatE_depth
                yy, xx = np.mgrid[0:h, 0:w]
                d = np.where(((xx // 4) + (yy // 4)) % 2 == 0, 0.052, 0.075).astype(np.float32)
                state["d_hi"] = d
                yy2, xx2 = np.mgrid[0:40, 0:80]
                state["d_lo"] = np.where(((xx2 // 4) + (yy2 // 4)) % 2 == 0, 0.052, 0.075).astype(np.float32)

            ds_shelf = Path(td) / "yh-indoor-shelves-control-compact"
            _build_clean_redteam_dataset(ds_shelf, n_frames=12, mutate_fn=make_indoor_shelves)
            rep_sh = aa.run_adversarial_audit([ds_shelf])
            g9_sh = rep_sh["gates"]["G-RT9_framing_wall_blur"]
            self.assertEqual(g9_sh["status"], "PASS", g9_sh)
            self.assertLess(g9_sh["summary"]["max_flatE_depth_frac"], 0.70)

    @unittest.skipIf(OpenEXR is None, "OpenEXR not installed")
    def test_grt9_unrounded_thresholds_resolution_invariance_and_standard_z(self):
        """End-to-end regression suite for:
        (1) Unrounded threshold comparisons (values in rounding margin: dP50_nonsky=0.040004,
            sky_frac=0.04998, bot_top=1.7996, flatE_depth_frac=0.700025 MUST NOT bypass G-RT9);
        (2) End-to-end 720p vs 2x nearest-neighbor 1440p non-uniform depth field consistency
            (60-stripe and checkerboard fields give identical flatE_depth_frac and identical verdicts);
        (3) End-to-end Standard-Z depth handling, including float32 (1.0 - 1e-4) sky boundary precision.
        """
        with tempfile.TemporaryDirectory() as td:
            # 1a. Unrounded dP50_nonsky=0.040004, sky_frac=0.04998, bot_top=1.7996 -> MUST FAIL!
            def make_unrounded_wall(state, _fdir):
                h, w = 200, 250  # 50,000 pixels -> 2499/50000 = 0.04998 (rounds to 0.0500)
                d = np.full((h, w), 0.040004, dtype=np.float32)  # rounds to 0.04000
                # Bottom third: 0.040004 * 1.7996 = 0.0719912 -> bot_top = 1.7996 (rounds to 1.800)
                band_h = h // 3
                d[h - band_h :, :] = np.float32(0.040004 * 1.7996)
                # Top 2499 pixels = sky 0.0 -> sky_frac = 0.04998 < 0.05
                d.ravel()[:2499] = 0.0
                state["d_hi"] = d
                rng = np.random.default_rng(700 + state["idx"])
                state["tm_hi"] = np.clip(120.0 + rng.normal(0.0, 12.0, (h, w, 3)), 30, 220).astype(np.uint8)

            ds_unr = Path(td) / "gi-unrounded-boundary-compact"
            _build_clean_redteam_dataset(ds_unr, n_frames=4, hi_size=(250, 200), mutate_fn=make_unrounded_wall)
            g9_unr = aa.evaluate_grt9_framing_wall_blur(da.discover_frames([ds_unr], []))
            self.assertEqual(g9_unr["status"], "FAIL", g9_unr)
            self.assertIn("near_plane_wall_dead_end", {v["kind"] for v in g9_unr["violations"]})
            # Verify serialized display fields round right onto the boundary while raw comparison caught it
            self.assertEqual(g9_unr["summary"]["max_dP50_nonsky"], 0.04)
            self.assertEqual(g9_unr["summary"]["min_sky_frac"], 0.05)
            self.assertEqual(g9_unr["summary"]["min_bot_top"], 1.8)

            # 1b. Unrounded flatE_depth_frac = 21,684 / 30,976 = 0.7000258 (rounds to 0.7000) -> MUST FAIL!
            def make_unrounded_flatd(state, _fdir):
                # On 180x180 (== canon_short_side), valid eroded interior is 176x176 = 30,976 pixels.
                # Keep top 123 interior rows fully smooth (123*176 = 21,648) + 36 smooth pixels on row 123
                # -> exact 21,684 / 30,976 = 0.700025826 (rounds to 0.7000, strictly > 0.70).
                h, w = 180, 180
                d = np.full((h, w), 0.055, dtype=np.float32)
                yy = np.mgrid[0:h, 0:w][0]
                d[(yy >= 127) & ((yy % 2) == 1)] = 0.080
                # Smooth prefix along row 127 (with row 128 rough) yields exact 21,684 / 30,976 = 0.7000258
                d[127, :40] = 0.055
                d[128, :] = 0.080
                state["d_hi"] = d
                rng = np.random.default_rng(750 + state["idx"])
                state["tm_hi"] = np.clip(120.0 + rng.normal(0.0, 12.0, (h, w, 3)), 30, 220).astype(np.uint8)

            ds_fld = Path(td) / "gi-unrounded-flatd-compact"
            _build_clean_redteam_dataset(ds_fld, n_frames=4, hi_size=(180, 180), mutate_fn=make_unrounded_flatd)
            g9_fld = aa.evaluate_grt9_framing_wall_blur(da.discover_frames([ds_fld], []))
            self.assertEqual(g9_fld["status"], "FAIL", g9_fld)
            self.assertIn("near_plane_wall_dead_end", {v["kind"] for v in g9_fld["violations"]})
            self.assertEqual(g9_fld["summary"]["max_flatE_depth_frac"], 0.7)

            # 2. End-to-end 720p vs 2x NN 1440p non-uniform depth field consistency (60 stripes + checkerboard)
            w720, h720 = 1280, 720
            xx7 = np.arange(w720)
            d720_stripe = np.broadcast_to(
                np.where(((xx7 * 60) // w720) % 2 == 0, 0.052, 0.075).astype(np.float32),
                (h720, w720),
            ).copy()
            d1440_stripe = np.repeat(np.repeat(d720_stripe, 2, axis=0), 2, axis=1)

            yyc, xxc = np.mgrid[0:h720, 0:w720]
            d720_chk = np.where(((xxc // 32) + (yyc // 32)) % 2 == 0, 0.052, 0.075).astype(np.float32)
            d1440_chk = np.repeat(np.repeat(d720_chk, 2, axis=0), 2, axis=1)
            # Fine sub-cell depth discontinuity: 2px shelves at 720p == 4px shelves at 2x NN 1440p
            # (must NOT be smoothed away by 180p area pooling -> flatE_depth_frac == 0.0, PASS!)
            d720_fine = np.where(((xxc // 2) + (yyc // 2)) % 2 == 0, 0.052, 0.075).astype(np.float32)
            d1440_fine = np.repeat(np.repeat(d720_fine, 2, axis=0), 2, axis=1)

            rng_tm = np.random.default_rng(888)
            tm720 = np.clip(120.0 + rng_tm.normal(0.0, 12.0, (h720, w720, 3)), 30, 220).astype(np.uint8)
            tm1440 = np.repeat(np.repeat(tm720, 2, axis=0), 2, axis=1)

            for pattern_name, d_lo_res, d_hi_res, expected_status in (
                ("stripe60", d720_stripe, d1440_stripe, "PASS"),
                ("checker32", d720_chk, d1440_chk, "PASS"),
                ("fine_shelves_2px_4px", d720_fine, d1440_fine, "PASS"),
            ):
                results_pair = []
                for tag, (w_cur, h_cur), d_cur, tm_cur in (
                    ("720p", (w720, h720), d_lo_res, tm720),
                    ("1440p", (w720 * 2, h720 * 2), d_hi_res, tm1440),
                ):
                    fdir = Path(td) / f"{pattern_name}_{tag}" / "frame_0000"
                    tier = f"{w_cur}x{h_cur}"
                    tm_b, tm_s = _save_png(fdir / tier / "tonemapped.png", tm_cur)
                    _write_exr(fdir / tier / "depth.exr", {"Y": d_cur})
                    meta = {
                        "frame": 0, "job": "fixture", "segment": "seg",
                        "depth_convention": "reverse_z",
                        "tiers": {
                            tier: {
                                "tonemapped": {"file": f"{tier}/tonemapped.png", "size": [w_cur, h_cur], "bytes": tm_b, "sha256": tm_s},
                                "depth": {"file": f"{tier}/depth.exr", "size": [w_cur, h_cur], "depth_convention": "reverse_z"},
                            }
                        },
                    }
                    (fdir / "frame.json").write_text(json.dumps(meta), encoding="utf-8")
                    res = aa.evaluate_grt9_framing_wall_blur(da.discover_frames([fdir.parent], []))
                    results_pair.append(res)
                r720, r1440 = results_pair
                self.assertEqual(r720["status"], expected_status, f"{pattern_name} 720p: {r720}")
                self.assertEqual(r1440["status"], expected_status, f"{pattern_name} 1440p: {r1440}")
                self.assertAlmostEqual(
                    r720["summary"]["max_flatE_depth_frac"],
                    r1440["summary"]["max_flatE_depth_frac"],
                    places=4,
                    msg=f"{pattern_name}: 720p={r720['summary']} vs 1440p={r1440['summary']}",
                )
                if pattern_name == "fine_shelves_2px_4px":
                    self.assertEqual(r720["summary"]["max_flatE_depth_frac"], 0.0)
                    self.assertEqual(r1440["summary"]["max_flatE_depth_frac"], 0.0)

            # 3. End-to-end Standard-Z: float32 (1.0 - 1e-4) sky boundary + sky-diluted boulder
            def make_stdz_clean(state, _fdir):
                h, w = state["d_hi"].shape
                gy = np.mgrid[0:h, 0:w][0]
                # Top 25% sky stored right at float32(1.0 - 1e-4) boundary, foreground at 1.0 - 0.025 = 0.975
                state["d_hi"] = np.where(gy < h // 4, np.float32(1.0 - 1e-4), np.float32(1.0 - 0.025))
                gy_lo = np.mgrid[0:40, 0:80][0]
                state["d_lo"] = np.where(gy_lo < 10, np.float32(1.0 - 1e-4), np.float32(1.0 - 0.025))
                state["depth_meaning"] = "Standard-Z depth, 0=near, 1=far/sky"
                state["extra_meta"] = {
                    "depth_convention": "standard_z",
                    "qc": {"restore": "ok"},
                    "gl_errors": 0,
                    "camera_meta": {"reverse_z": False},
                }

            ds_stdz_ok = Path(td) / "roco-stdz-boundary-clean-compact"
            _build_clean_redteam_dataset(ds_stdz_ok, n_frames=6, mutate_fn=make_stdz_clean)
            g9_stdz_ok = aa.evaluate_grt9_framing_wall_blur(da.discover_frames([ds_stdz_ok], []))
            self.assertEqual(g9_stdz_ok["status"], "PASS", g9_stdz_ok)
            self.assertGreaterEqual(g9_stdz_ok["summary"]["min_sky_frac"], 0.24)
            self.assertAlmostEqual(g9_stdz_ok["summary"]["max_dP50_nonsky"], 0.025, places=3)

            def make_stdz_boulder(state, _fdir):
                make_stdz_clean(state, _fdir)
                if state["idx"] == 3:
                    h, w = state["d_hi"].shape
                    d = np.empty((h, w), dtype=np.float32)
                    r_sky = int(round(h * 0.12))
                    r_mid = int(round(h * 0.54))
                    d[:r_sky, :] = np.float32(1.0 - 1e-4)  # float32 sky boundary!
                    d[r_sky:r_mid, :] = np.float32(1.0 - 0.115)
                    d[r_mid:, :] = np.float32(1.0 - 0.145)
                    state["d_hi"] = d
                    rng = np.random.default_rng(909)
                    rock = np.clip(70.0 + rng.normal(0.0, 2.5, (h, w)), 20, 220).astype(np.uint8)
                    state["tm_hi"] = np.stack([rock, rock, rock], axis=-1)

            ds_stdz_bad = Path(td) / "roco-stdz-boundary-boulder-compact"
            _build_clean_redteam_dataset(ds_stdz_bad, n_frames=6, mutate_fn=make_stdz_boulder)
            g9_stdz_bad = aa.evaluate_grt9_framing_wall_blur(da.discover_frames([ds_stdz_bad], []))
            self.assertEqual(g9_stdz_bad["status"], "FAIL", g9_stdz_bad)
            wall_std = [v for v in g9_stdz_bad["violations"] if v["kind"] == "wall_clip_or_rock_face"]
            self.assertTrue(wall_std, g9_stdz_bad["violations"])
            self.assertGreaterEqual(wall_std[0]["worst"]["sky_frac"], 0.10)
            self.assertLess(wall_std[0]["worst"]["dP50_all"], 0.12)
            self.assertGreater(wall_std[0]["worst"]["dP50_nonsky"], 0.12)

            # 4. End-to-end 1080p vs 2x NN 2160p critical triangle-slope resolution invariance
            #    (both base=1.0105 and base=1.01125 must produce identical flatE_depth_frac and verdicts!)
            h1080, w1080 = 1080, 1920
            x1080 = np.arange(w1080, dtype=np.float64)
            t_tri = ((x1080 + 0.5) * 1080.0 / h1080) % 32.0
            rng_tri = np.random.default_rng(911)
            tm1080 = np.clip(120.0 + rng_tri.normal(0.0, 12.0, (h1080, w1080, 3)), 30, 220).astype(np.uint8)
            tm2160 = np.repeat(np.repeat(tm1080, 2, axis=0), 2, axis=1)
            for slope_base in (1.0105, 1.01125):
                row_tri = (0.052 * (slope_base ** np.minimum(t_tri, 32.0 - t_tri))).astype(np.float32)
                d1080_tri = np.broadcast_to(row_tri, (h1080, w1080)).copy()
                d2160_tri = np.repeat(np.repeat(d1080_tri, 2, axis=0), 2, axis=1)
                tri_results = []
                for tag, (w_cur, h_cur), d_cur, tm_cur in (
                    ("1080p", (w1080, h1080), d1080_tri, tm1080),
                    ("2160p", (w1080 * 2, h1080 * 2), d2160_tri, tm2160),
                ):
                    fdir = Path(td) / f"tri_{slope_base}_{tag}" / "frame_0000"
                    tier = f"{w_cur}x{h_cur}"
                    tm_b, tm_s = _save_png(fdir / tier / "tonemapped.png", tm_cur)
                    _write_exr(fdir / tier / "depth.exr", {"Y": d_cur})
                    meta = {
                        "frame": 0, "job": "fixture", "segment": "seg",
                        "depth_convention": "reverse_z",
                        "tiers": {
                            tier: {
                                "tonemapped": {"file": f"{tier}/tonemapped.png", "size": [w_cur, h_cur], "bytes": tm_b, "sha256": tm_s},
                                "depth": {"file": f"{tier}/depth.exr", "size": [w_cur, h_cur], "depth_convention": "reverse_z"},
                            }
                        },
                    }
                    (fdir / "frame.json").write_text(json.dumps(meta), encoding="utf-8")
                    tri_results.append(aa.evaluate_grt9_framing_wall_blur(da.discover_frames([fdir.parent], [])))
                self.assertEqual(tri_results[0]["status"], tri_results[1]["status"], f"base={slope_base}: {tri_results}")
                self.assertEqual(tri_results[0]["status"], "PASS", tri_results[0])
                self.assertEqual(
                    tri_results[0]["summary"]["max_flatE_depth_frac"],
                    tri_results[1]["summary"]["max_flatE_depth_frac"],
                    f"base={slope_base}: {tri_results}",
                )

            # 5. Reverse-Z vs Standard-Z exact unified SKY_REV_TOL round-trip consistency:
            #    d=0.0001000 and r=float32(1)-float32(1-1e-4) -> sky (0.10) in BOTH;
            #    d=0.0001005 -> foreground (0.0) in BOTH.
            r_roundtrip = float(np.float32(1.0) - np.float32(1.0 - 1e-4))
            for d_band, expected_sky in ((0.0001000, 0.1), (r_roundtrip, 0.1), (0.0001005, 0.0)):
                skies = {}
                for conv in ("reverse_z", "standard_z"):
                    def make_rt(state, _fdir, _db=d_band, _cv=conv):
                        h, w = state["d_hi"].shape
                        rev_arr = np.full((h, w), 0.025, dtype=np.float32)
                        rev_arr[: h // 10, :] = np.float32(_db)
                        if _cv == "standard_z":
                            state["d_hi"] = np.float32(1.0) - rev_arr
                            state["depth_meaning"] = "Standard-Z depth, 0=near, 1=far/sky"
                            state["extra_meta"] = {
                                "depth_convention": "standard_z",
                                "qc": {"restore": "ok"},
                                "gl_errors": 0,
                                "camera_meta": {"reverse_z": False},
                            }
                        else:
                            state["d_hi"] = rev_arr
                            state["extra_meta"] = {
                                "depth_convention": "reverse_z",
                                "qc": {"restore": "ok"},
                                "gl_errors": 0,
                                "camera_meta": {"reverse_z": True},
                            }
                    ds_rt = Path(td) / f"rt_{conv}_{str(d_band).replace('.', '_')}"
                    _build_clean_redteam_dataset(ds_rt, n_frames=2, hi_size=(160, 80), mutate_fn=make_rt)
                    g9_rt = aa.evaluate_grt9_framing_wall_blur(da.discover_frames([ds_rt], []))
                    skies[conv] = g9_rt["summary"]["min_sky_frac"]
                self.assertEqual(skies["reverse_z"], expected_sky, f"d={d_band}: {skies}")
                self.assertEqual(skies["standard_z"], expected_sky, f"d={d_band}: {skies}")

    def test_grt9_checkerboard_dither_fade_and_zero_fp_controls(self):
        """End-to-end regression suite for 1px screen-door checkerboard near-camera fade detection:
        (1) Single-frame 1px screen-door fade (including bright/dark horizon contrast flip) -> FAIL;
        (2) Sample-role dataset with 1px checkerboard fade -> MUST STILL FAIL (zero tolerance);
        (3) Unrounded raw float comparison right above 0.20 (rounds to 0.2000) -> MUST FAIL;
        (4) Native cross-resolution consistency (540p, 720p, 1080p, 1440p) -> all FAIL with matching scores;
        (5) Zero-FP high-frequency controls (1px vertical fence, 1px horizontal blinds, 4px indoor
            checkerboard shelves, heavy random foliage noise std=45) -> ALL PASS.
        """
        with tempfile.TemporaryDirectory() as td:
            # 1. Single-frame 1px screen-door fade with horizon contrast reversal (bright sky top + dark bench bottom)
            def inject_horizon_fade(state, _fdir):
                if state["idx"] == 5:
                    h, w = state["tm_hi"].shape[:2]
                    yy, xx = np.mgrid[0:h, 0:w]
                    bg = np.where(yy[:, :, None] < h // 2, 220, 40).astype(np.uint8)
                    im = np.repeat(bg, 3, axis=2)
                    # Center faded silhouette (~15% of frame) alternating background and mid-tone character
                    cm = (yy >= int(h * 0.25)) & (yy < int(h * 0.75)) & (xx >= int(w * 0.35)) & (xx < int(w * 0.65))
                    im[cm & (((yy + xx) & 1) == 1)] = [75, 115, 195]
                    state["tm_hi"] = im

            ds_fade = Path(td) / "roco-checker-dither-fade-compact"
            _build_clean_redteam_dataset(ds_fade, n_frames=12, hi_size=(320, 180), mutate_fn=inject_horizon_fade)
            rep_f = aa.run_adversarial_audit([ds_fade])
            g9_f = rep_f["gates"]["G-RT9_framing_wall_blur"]
            self.assertEqual(g9_f["status"], "FAIL", g9_f)
            chk_v = [v for v in g9_f["violations"] if v["kind"] == "checkerboard_dither_fade"]
            self.assertTrue(chk_v, g9_f["violations"])
            self.assertEqual(chk_v[0]["count"], 1)
            self.assertEqual(chk_v[0]["frames"], ["abcd1234-1005"])
            self.assertGreater(chk_v[0]["worst"]["checker_patch_peak"], 0.20)
            self.assertGreater(chk_v[0]["worst"]["checker_nyq_ratio"], 0.15)

            # 2. Sample-role dataset with 1px checkerboard fade -> MUST STILL FAIL!
            ds_samp_fade = Path(td) / "samples" / "roco-sample-checker-fade-compact"
            _build_clean_redteam_dataset(ds_samp_fade, n_frames=6, hi_size=(320, 180), mutate_fn=inject_horizon_fade)
            g9_sf = aa.evaluate_grt9_framing_wall_blur(da.discover_frames([ds_samp_fade], []), dataset_role="sample")
            self.assertEqual(g9_sf["status"], "FAIL", g9_sf)
            self.assertIn("checkerboard_dither_fade", {v["kind"] for v in g9_sf["violations"]})

            # 3. Unrounded boundary test: on 1202x1202, ch=cw=1200, wh=ww=150 (area=22,500).
            #    Create exact 4,501 coherent checkerboard pixels inside the top-left 150x150 window
            #    -> peak = 4,501 / 22,500 = 0.20004444 (rounds to 0.2000, strictly > 0.20) -> MUST FAIL!
            h_b, w_b = 1202, 1202
            im_b = np.full((h_b, w_b, 3), 200, dtype=np.uint8)
            yy_b, xx_b = np.mgrid[0:h_b, 0:w_b]
            chk_mask = np.zeros((h_b, w_b), dtype=bool)
            chk_mask[:32, :152] = True
            chk_mask[32, :3] = True
            im_b[chk_mask & (((yy_b + xx_b) & 1) == 0)] = 40
            im_b[32, 3] = 40  # break right neighbor so ONLY (30, 0) adds +1 -> exact 4,501 / 22,500 = 0.20004444
            fdir_b = Path(td) / "unrounded_chk" / "frame_0000"
            tier_b = f"{w_b}x{h_b}"
            tm_b, tm_s = _save_png(fdir_b / tier_b / "tonemapped.png", im_b)
            (fdir_b / "frame.json").write_text(json.dumps({
                "frame": 0, "job": "fixture", "segment": "seg",
                "tiers": {tier_b: {"tonemapped": {"file": f"{tier_b}/tonemapped.png", "size": [w_b, h_b], "bytes": tm_b, "sha256": tm_s}}},
            }), encoding="utf-8")
            g9_b = aa.evaluate_grt9_framing_wall_blur(da.discover_frames([fdir_b.parent], []))
            self.assertEqual(g9_b["status"], "FAIL", g9_b)
            self.assertIn("checkerboard_dither_fade", {v["kind"] for v in g9_b["violations"]})
            self.assertEqual(g9_b["summary"]["max_checker_patch_peak"], 0.2)

            # 4. Native cross-resolution consistency (540p, 720p, 1080p, 1440p) for identical angular fade region
            res_scores = []
            for h_r, w_r in ((540, 960), (720, 1280), (1080, 1920), (1440, 2560)):
                yr, xr = np.mgrid[0:h_r, 0:w_r]
                im_r = np.full((h_r, w_r, 3), 180, dtype=np.uint8)
                cm_r = (yr >= int(h_r * 0.30)) & (yr < int(h_r * 0.70)) & (xr >= int(w_r * 0.35)) & (xr < int(w_r * 0.65))
                im_r[cm_r & (((yr + xr) & 1) == 1)] = 65
                fdir_r = Path(td) / f"native_{h_r}p" / "frame_0000"
                tier_r = f"{w_r}x{h_r}"
                tb, ts = _save_png(fdir_r / tier_r / "tonemapped.png", im_r)
                (fdir_r / "frame.json").write_text(json.dumps({
                    "frame": 0, "job": "fixture", "segment": "seg",
                    "tiers": {tier_r: {"tonemapped": {"file": f"{tier_r}/tonemapped.png", "size": [w_r, h_r], "bytes": tb, "sha256": ts}}},
                }), encoding="utf-8")
                g9_r = aa.evaluate_grt9_framing_wall_blur(da.discover_frames([fdir_r.parent], []))
                self.assertEqual(g9_r["status"], "FAIL", f"{h_r}p: {g9_r}")
                self.assertIn("checkerboard_dither_fade", {v["kind"] for v in g9_r["violations"]})
                res_scores.append((g9_r["summary"]["max_checker_frac"], g9_r["summary"]["max_checker_patch_peak"], g9_r["summary"]["max_checker_nyq_ratio"]))
            # Verify tight cross-resolution consistency from 540p through 1440p
            for frac, peak, nyq in res_scores:
                self.assertAlmostEqual(frac, res_scores[0][0], delta=0.01)
                self.assertGreater(peak, 0.95)
                self.assertGreater(nyq, 0.95)

            # 5. Zero-FP high-frequency texture controls (fences, blinds, 4px indoor shelves, heavy random foliage noise)
            h_c, w_c = 360, 640
            yc, xc = np.mgrid[0:h_c, 0:w_c]
            rng_c = np.random.default_rng(2026)
            controls = {
                "vertical_fence_1px": np.repeat(np.where((xc & 1)[..., None] == 0, 40, 210).astype(np.uint8), 3, axis=2),
                "horizontal_blinds_1px": np.repeat(np.where((yc & 1)[..., None] == 0, 40, 210).astype(np.uint8), 3, axis=2),
                "indoor_shelves_4px": np.repeat(np.where((((xc // 4) + (yc // 4)) & 1)[..., None] == 0, 50, 200).astype(np.uint8), 3, axis=2),
                "heavy_foliage_noise": np.clip(128.0 + rng_c.normal(0.0, 45.0, (h_c, w_c, 3)), 0, 255).astype(np.uint8),
            }
            for cname, im_c in controls.items():
                fdir_c = Path(td) / f"ctrl_{cname}" / "frame_0000"
                tier_c = f"{w_c}x{h_c}"
                tb, ts = _save_png(fdir_c / tier_c / "tonemapped.png", im_c)
                (fdir_c / "frame.json").write_text(json.dumps({
                    "frame": 0, "job": "fixture", "segment": "seg",
                    "tiers": {tier_c: {"tonemapped": {"file": f"{tier_c}/tonemapped.png", "size": [w_c, h_c], "bytes": tb, "sha256": ts}}},
                }), encoding="utf-8")
                g9_c = aa.evaluate_grt9_framing_wall_blur(da.discover_frames([fdir_c.parent], []))
                self.assertEqual(g9_c["status"], "PASS", f"{cname}: {g9_c}")
                self.assertNotIn("checkerboard_dither_fade", {v["kind"] for v in g9_c["violations"]})

            # 6. Mirror invariance under tied peak_coh windows (original + H-flip + V-flip MUST all FAIL identically!)
            #    Left region has peak=1.0 checkerboard on a strong ramp (low nyq ~0.08); right region has peak=1.0
            #    pure checkerboard (nyq=1.0). Test both even (360x640) and odd (361x641) dimensions.
            for hm, wm in ((360, 640), (361, 641)):
                ym, xm = np.mgrid[0:hm, 0:wm]
                im_m = np.full((hm, wm, 3), 120, dtype=np.uint8)
                ramp_m = np.clip(20 + (xm * 200) // max(1, wm // 3), 0, 235).astype(np.uint8)
                lbox = (ym >= 40) & (ym < 180) & (xm >= 20) & (xm < 220)
                rbox = (ym >= 40) & (ym < 180) & (xm >= wm - 220) & (xm < wm - 20)
                oddm = ((ym + xm) & 1) == 1
                for ch_i in range(3):
                    im_m[lbox, ch_i] = np.where(oddm[lbox], np.clip(ramp_m[lbox].astype(int) + 18, 0, 255), ramp_m[lbox])
                    im_m[rbox, ch_i] = np.where(oddm[rbox], 200, 40)
                m_outs = []
                for variant, arr_v in (("orig", im_m), ("hflip", im_m[:, ::-1, :]), ("vflip", im_m[::-1, :, :])):
                    fd_m = Path(td) / f"mirror_{hm}x{wm}_{variant}" / "frame_0000"
                    t_m = f"{wm}x{hm}"
                    tb, ts = _save_png(fd_m / t_m / "tonemapped.png", arr_v)
                    (fd_m / "frame.json").write_text(json.dumps({
                        "frame": 0, "job": "fixture", "segment": "seg",
                        "tiers": {t_m: {"tonemapped": {"file": f"{t_m}/tonemapped.png", "size": [wm, hm], "bytes": tb, "sha256": ts}}},
                    }), encoding="utf-8")
                    g9_m = aa.evaluate_grt9_framing_wall_blur(da.discover_frames([fd_m.parent], []))
                    self.assertEqual(g9_m["status"], "FAIL", f"{hm}x{wm} {variant}: {g9_m}")
                    self.assertIn("checkerboard_dither_fade", {v["kind"] for v in g9_m["violations"]})
                    m_outs.append((
                        g9_m["summary"]["max_checker_frac"],
                        g9_m["summary"]["max_checker_patch_peak"],
                        g9_m["summary"]["max_checker_nyq_ratio"],
                    ))
                self.assertEqual(m_outs[0], m_outs[1], f"H-flip drift on {hm}x{wm}: {m_outs}")
                self.assertEqual(m_outs[0], m_outs[2], f"V-flip drift on {hm}x{wm}: {m_outs}")

            # 7. Exact integer luma shift-invariance at nyq == 0.15: gray AND gray+1 MUST both PASS identically!
            ys_e, xs_e = np.mgrid[0:20, 0:20]
            car_e = np.where(((ys_e + xs_e) & 1) == 0, 1, -1)
            sig2_e = np.zeros((20, 20), dtype=np.int64)
            sig2_e[:5, :] = 10
            sig2_e[5, :2] = 10
            sig2_e[10:15, :] = -10
            sig2_e[15, :2] = -10
            # Scale by 2 so 2*(3*car) = +/-6 -> 12 >= diff_thresh (12.0), preserving exact 3/20 = 0.15 Nyquist ratio!
            sub_e = 120 + 2 * (3 * car_e + sig2_e)
            # Tile into 306x306 (ch=304 -> wh=38 -> ph=40 -> exact 20x20 sub-tiles everywhere!)
            tile_e = np.tile(sub_e, (16, 16))[:306, :306].astype(np.uint8)
            rgb_e0 = np.stack([tile_e, tile_e, tile_e], axis=-1)
            rgb_e1 = (rgb_e0.astype(np.int16) + 1).astype(np.uint8)
            e_scores = []
            for label_e, arr_e in (("gray0", rgb_e0), ("gray_plus1", rgb_e1)):
                fd_e = Path(td) / f"exact015_{label_e}" / "frame_0000"
                t_e = "306x306"
                tb, ts = _save_png(fd_e / t_e / "tonemapped.png", arr_e)
                (fd_e / "frame.json").write_text(json.dumps({
                    "frame": 0, "job": "fixture", "segment": "seg",
                    "tiers": {t_e: {"tonemapped": {"file": f"{t_e}/tonemapped.png", "size": [306, 306], "bytes": tb, "sha256": ts}}},
                }), encoding="utf-8")
                g9_e = aa.evaluate_grt9_framing_wall_blur(da.discover_frames([fd_e.parent], []))
                self.assertEqual(g9_e["status"], "PASS", f"{label_e}: {g9_e}")
                self.assertNotIn("checkerboard_dither_fade", {v["kind"] for v in g9_e["violations"]})
                e_scores.append((g9_e["summary"]["max_checker_patch_peak"], g9_e["summary"]["max_checker_nyq_ratio"]))
            self.assertEqual(e_scores[0], e_scores[1], e_scores)

            # 8. adversarial_target_indices MUST prioritize genuine violating frame (idx=2) over non-violating
            #    high-peak/low-Nyquist frame (idx=6)!
            def inject_viol_vs_decoy(state, _fdir):
                h, w = state["tm_hi"].shape[:2]
                yy, xx = np.mgrid[0:h, 0:w]
                if state["idx"] == 2:
                    # Genuine violation: moderate peak (~0.41), high Nyquist (~0.95)
                    im = state["tm_hi"].copy()
                    box = (yy >= 40) & (yy < 56) & (xx >= 80) & (xx < 108)
                    im[box] = 160
                    im[box & (((yy + xx) & 1) == 1)] = 50
                    state["tm_hi"] = im
                elif state["idx"] == 6:
                    # Non-violating decoy: peak == 1.0 everywhere, but strong smooth low-frequency
                    # waves (exact sub-tile periods 12 & 21) keep Nyquist ratio ~0.10 <= 0.15 everywhere!
                    base = (
                        128.0
                        + 42.0 * np.sin(2.0 * np.pi * yy / 12.0)
                        + 62.0 * np.sin(2.0 * np.pi * xx / 21.0)
                    )
                    car = np.where(((yy + xx) & 1) == 0, 18.0, -18.0)
                    g = np.clip(np.rint(base + car), 0, 255).astype(np.uint8)
                    state["tm_hi"] = np.stack([g, g, g], axis=-1)

            ds_pri = Path(td) / "roco-checker-priority-compact"
            _build_clean_redteam_dataset(ds_pri, n_frames=8, hi_size=(320, 180), mutate_fn=inject_viol_vs_decoy)
            g9_pri = aa.evaluate_grt9_framing_wall_blur(da.discover_frames([ds_pri], []))
            self.assertEqual(g9_pri["status"], "FAIL", g9_pri)
            chk_pri = [v for v in g9_pri["violations"] if v["kind"] == "checkerboard_dither_fade"]
            self.assertTrue(chk_pri, g9_pri["violations"])
            self.assertEqual(chk_pri[0]["frames"], ["abcd1234-1002"])
            self.assertLess(chk_pri[0]["worst"]["checker_patch_peak"], 0.90)
            self.assertAlmostEqual(g9_pri["summary"]["max_checker_patch_peak"], 1.0, places=3)
            self.assertIn(2, g9_pri["adversarial_target_indices"], g9_pri["adversarial_target_indices"])

            # 9. Exact rational 3/20 boundary (408^2 / (40 * 27744) == 3/20, whose float64 division
            #    gives 0.15000000000000002 > 0.15): MUST PASS on both training & sample roles; nudging
            #    one carrier pixel strictly above 3/20 MUST FAIL!
            S_rat = np.array([28, 24, 23, 23, 23, -23, -23, -23, -24, -28], dtype=np.int64)
            a_rat = np.array([10, 10, 10, 10, 11, 11, 10, 10, 10, 10], dtype=np.int64)
            yy_r, xx_r = np.mgrid[0:4, 0:10]
            car_r = np.where(((yy_r + xx_r) & 1) == 0, 1, -1)
            tile_eq = (128 + S_rat[None, :] + a_rat[None, :] * car_r).astype(np.uint8)
            im_eq = np.tile(tile_eq, (13, 15))[:50, :146]
            rgb_eq = np.stack([im_eq, im_eq, im_eq], axis=-1)

            for role_r in ("training", "sample"):
                fd_eq = Path(td) / f"exact_rat320_{role_r}" / "frame_0000"
                t_r = "146x50"
                tb, ts = _save_png(fd_eq / t_r / "tonemapped.png", rgb_eq)
                (fd_eq / "frame.json").write_text(json.dumps({
                    "frame": 0, "job": "fixture", "segment": "seg",
                    "tiers": {t_r: {"tonemapped": {"file": f"{t_r}/tonemapped.png", "size": [146, 50], "bytes": tb, "sha256": ts}}},
                }), encoding="utf-8")
                g9_eq = aa.evaluate_grt9_framing_wall_blur(da.discover_frames([fd_eq.parent], []), dataset_role=role_r)
                self.assertEqual(g9_eq["status"], "PASS", f"{role_r} exact 3/20 should PASS: {g9_eq}")
                self.assertNotIn("checkerboard_dither_fade", {v["kind"] for v in g9_eq["violations"]})
                self.assertEqual(g9_eq["summary"]["max_checker_nyq_ratio"], 0.15)

            # Strictly above 3/20 (increase carrier amplitude on one column from 10 to 11 -> ratio > 3/20): MUST FAIL!
            a_gt = a_rat.copy()
            a_gt[0] = 11
            tile_gt = (128 + S_rat[None, :] + a_gt[None, :] * car_r).astype(np.uint8)
            im_gt = np.tile(tile_gt, (13, 15))[:50, :146]
            rgb_gt = np.stack([im_gt, im_gt, im_gt], axis=-1)
            fd_gt = Path(td) / "exact_rat_gt320" / "frame_0000"
            tb, ts = _save_png(fd_gt / "146x50" / "tonemapped.png", rgb_gt)
            (fd_gt / "frame.json").write_text(json.dumps({
                "frame": 0, "job": "fixture", "segment": "seg",
                "tiers": {"146x50": {"tonemapped": {"file": "146x50/tonemapped.png", "size": [146, 50], "bytes": tb, "sha256": ts}}},
            }), encoding="utf-8")
            g9_gt = aa.evaluate_grt9_framing_wall_blur(da.discover_frames([fd_gt.parent], []))
            self.assertEqual(g9_gt["status"], "FAIL", g9_gt)
            self.assertIn("checkerboard_dither_fade", {v["kind"] for v in g9_gt["violations"]})


if __name__ == "__main__":
    unittest.main()
