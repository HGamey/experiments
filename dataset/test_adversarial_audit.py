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
            # Horizontal pixel shift simulates real stereo disparity
            state["r_tm_hi"] = np.roll(tm_hi, 4, axis=1)
            state["r_tm_lo"] = np.roll(tm_lo, 2, axis=1)
            state["r_d_lo"] = np.roll(d_lo, 2, axis=1)
            state["r_d_hi"] = np.roll(d_hi, 4, axis=1)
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
            _build_clean_redteam_dataset(ds, n_frames=12, include_ui_layer=True)
            rep = aa.run_adversarial_audit([ds])
            self.assertEqual(rep["verdict"], "PASS", rep)
            self.assertEqual(rep["gates"]["G-RT1_png_alpha_blackblock"]["status"], "PASS")
            if OpenEXR is not None:
                self.assertEqual(rep["gates"]["G-RT2_depth_convention"]["status"], "PASS")
            self.assertEqual(rep["gates"]["G-RT3_engine_anomalies"]["status"], "PASS")
            self.assertEqual(rep["gates"]["G-RT4_local_shadow_edge_sharpness"]["status"], "PASS")
            self.assertEqual(rep["gates"]["G-RT5_intradataset_dedup_density"]["status"], "PASS")
            self.assertEqual(rep["gates"]["G-RT6_cross_dataset_dedup"]["status"], "SKIP")
            self.assertEqual(rep["gates"]["G-RT7_qwen_redteam_and_role_check"]["status"], "PASS")
            self.assertEqual(rep["gates"]["G-RT8_stereo_true_disparity"]["status"], "SKIP")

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
            ds_a = Path(td) / "gi-region-a-compact"
            ds_dup = Path(td) / "gi-region-a-copy-compact"
            ds_distinct = Path(td) / "gi-region-b-compact"
            ds_same_cam = Path(td) / "gi-region-a-reshot-compact"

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

            # Same 3D camera trajectory fails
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

            # 4. Mocked --qwen-redteam generates all 3 collages and enforces REJECT/PASS
            col_dir = Path(td) / "collages"

            def fake_pass(*_args, **_kwargs):
                return {"ok": True, "model": "test-vlm", "data": {"verdict": "PASS", "summary": "all clean"}}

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

            def fake_reject(img_path, *_args, **_kwargs):
                if Path(img_path).name == "detail_crops.jpg":
                    return {"ok": True, "model": "test-vlm", "data": {"verdict": "REJECT", "summary": "阴影马赛克糊化"}}
                return {"ok": True, "model": "test-vlm", "data": {"verdict": "PASS", "summary": "ok"}}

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
            _build_clean_redteam_dataset(ds, n_frames=12)
            out_json = Path(td) / "report.json"

            buf_out, buf_err = io.StringIO(), io.StringIO()
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                rc = aa.main([str(ds), "--json", str(out_json)])
            self.assertEqual(rc, 0, buf_err.getvalue())
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded["verdict"], "PASS")
            self.assertEqual(len(loaded["gates"]), 8)

            # Test delivery_audit --adversarial integration
            da_out = Path(td) / "da_report.json"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_da = da.main([str(ds), "--no-sha256", "--sift-samples", "0", "--adversarial", "--json", str(da_out)])
            self.assertEqual(rc_da, 0)
            da_rep = json.loads(da_out.read_text(encoding="utf-8"))
            self.assertIn("G-RT1_png_alpha_blackblock", da_rep["gates"])
            self.assertIn("G-RT8_stereo_true_disparity", da_rep["gates"])


if __name__ == "__main__":
    unittest.main()
