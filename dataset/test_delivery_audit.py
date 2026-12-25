"""Unit tests for dataset/delivery_audit.py — verifies clean PASS and 100% interception of all 4 fault classes."""

import hashlib
import io
import json
import math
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

import camera_pose_qc  # noqa: E402
import delivery_audit as da  # noqa: E402

try:
    import OpenEXR
except ImportError:
    OpenEXR = None


def _write_exr(path, channels):
    stored = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in channels.items()}
    with OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, stored) as f:
        f.write(str(path))


def _make_view(cam_pos, yaw_deg=0.0, pitch_deg=0.0):
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float64)
    R = Rx @ Ry
    V = np.eye(4, dtype=np.float64)
    V[:3, :3] = R
    V[:3, 3] = -(R @ np.asarray(cam_pos, dtype=np.float64))
    return V


def _make_vulkan_reverse_z_proj(fov_y_deg=45.0, aspect=2.0, near=0.25, far=1000.0):
    f = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
    P = np.zeros((4, 4), dtype=np.float64)
    P[0, 0] = f / aspect
    P[1, 1] = -f  # Vulkan NDC y-down
    P[2, 2] = near / (far - near)
    P[2, 3] = (far * near) / (far - near)
    P[3, 2] = -1.0
    return P


def _sharp_pattern(w, h, seed=0):
    """High-frequency RGB texture so hi-res vs downscaled-upscaled has strong native sharpness ratio."""
    rng = np.random.default_rng(seed)
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float64)
    base = (
        128.0
        + 45.0 * np.sin(gx * 0.75 + seed) * np.cos(gy * 0.65)
        + 35.0 * np.sin((gx - gy) * 1.15)
        + rng.normal(0.0, 22.0, (h, w))
    )
    r = np.clip(base, 0, 255).astype(np.uint8)
    g = np.clip(base * 0.9 + 15.0 * np.cos(gx * 0.9), 0, 255).astype(np.uint8)
    b = np.clip(base * 0.8 + 20.0 * np.sin(gy * 0.85), 0, 255).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def _save_png(path, arr, mode="RGB"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode).save(path, format="PNG")
    body = path.read_bytes()
    return len(body), hashlib.sha256(body).hexdigest()


def _build_clean_compact_dataset(
    root,
    *,
    n_frames=7,
    lo_size=(64, 32),
    hi_size=(128, 64),
    include_camera_mv=True,
    include_albedo=True,
    mutate_fn=None,
):
    """Create a multi-tier synthetic compact dataset that passes all 4 gates cleanly by default."""
    lo_w, lo_h = lo_size
    hi_w, hi_h = hi_size
    P = _make_vulkan_reverse_z_proj(fov_y_deg=45.0, aspect=lo_w / float(lo_h), near=0.25, far=1000.0)
    prev_V = None
    prev_P = None

    for idx in range(n_frames):
        fno = 100 + idx
        fdir = root / f"deadbeef-{fno}"
        fdir.mkdir(parents=True, exist_ok=True)
        V = _make_view([0.2 * idx, 1.5, -5.0], yaw_deg=1.5 * idx, pitch_deg=0.4 * idx)
        VP = P @ V

        tm_hi = _sharp_pattern(hi_w, hi_h, seed=10 + idx)
        tm_lo = np.asarray(Image.fromarray(tm_hi).resize((lo_w, lo_h), Image.BICUBIC))
        alb_hi = np.dstack([_sharp_pattern(hi_w, hi_h, seed=100 + idx), np.full((hi_h, hi_w), 60, dtype=np.uint8)])

        depth_lo = np.full((lo_h, lo_w), 0.15, dtype=np.float32)
        if prev_V is not None and include_camera_mv:
            mv_pred, _ = camera_pose_qc.predict_static_mv_from_depth(depth_lo, V, P, prev_V, prev_P)
        else:
            mv_pred = np.zeros((lo_h, lo_w, 2), dtype=np.float32)

        frame_state = {
            "idx": idx,
            "frame": fno,
            "tm_hi": tm_hi,
            "tm_lo": tm_lo,
            "tm_hi_mode": "RGB",
            "tm_lo_mode": "RGB",
            "tm_format": "PNG 8 位 RGB",
            "alpha_omitted_constant": None,
            "alb_hi": alb_hi,
            "engine_time_s": round(10.0 + idx * 0.02, 6),
            "engine_dt_s": 0.02,
            "camera_proj_params": [-1.0, 0.25, 1000.0, 1.0 / 1000.0],
            "camera_view": V,
            "camera_proj": P,
            "camera_vp": VP,
            "mv_curr": mv_pred,
            "depth_lo": depth_lo,
        }
        if mutate_fn is not None:
            mutate_fn(frame_state)

        lo_key = f"{lo_w}x{lo_h}"
        hi_key = f"{hi_w}x{hi_h}"
        tiers = {lo_key: {}, hi_key: {}}

        nb, sha = _save_png(fdir / lo_key / "tonemapped.png", frame_state["tm_lo"], frame_state["tm_lo_mode"])
        lo_tm_item = {
            "file": f"{lo_key}/tonemapped.png",
            "size": [lo_w, lo_h],
            "format": frame_state["tm_format"],
            "bytes": nb,
            "sha256": sha,
            "meaning": "成品画面",
        }
        if frame_state["alpha_omitted_constant"] is not None:
            lo_tm_item["alpha_omitted_constant"] = frame_state["alpha_omitted_constant"]
        tiers[lo_key]["tonemapped"] = lo_tm_item

        nb_hi, sha_hi = _save_png(fdir / hi_key / "tonemapped.png", frame_state["tm_hi"], frame_state["tm_hi_mode"])
        hi_tm_item = {
            "file": f"{hi_key}/tonemapped.png",
            "size": [hi_w, hi_h],
            "format": frame_state["tm_format"],
            "bytes": nb_hi,
            "sha256": sha_hi,
            "meaning": "成品画面",
        }
        if frame_state["alpha_omitted_constant"] is not None:
            hi_tm_item["alpha_omitted_constant"] = frame_state["alpha_omitted_constant"]
        tiers[hi_key]["tonemapped"] = hi_tm_item

        if include_albedo:
            ab, asha = _save_png(fdir / hi_key / "albedo.png", frame_state["alb_hi"], "RGBA")
            tiers[hi_key]["albedo"] = {
                "file": f"{hi_key}/albedo.png",
                "size": [hi_w, hi_h],
                "format": "PNG 8 位 RGBA",
                "bytes": ab,
                "sha256": asha,
            }

        if include_camera_mv and OpenEXR is not None:
            dpath = fdir / lo_key / "depth.exr"
            _write_exr(dpath, {"Y": frame_state["depth_lo"]})
            tiers[lo_key]["depth"] = {
                "file": f"{lo_key}/depth.exr",
                "size": [lo_w, lo_h],
                "format": "OpenEXR ZIP, Y float32",
                "bytes": dpath.stat().st_size,
            }
            mvpath = fdir / lo_key / "motion_vectors.exr"
            mv_arr = frame_state["mv_curr"]
            _write_exr(
                mvpath,
                {
                    "R": mv_arr[..., 0],
                    "G": mv_arr[..., 1],
                    "B": np.zeros((lo_h, lo_w), dtype=np.float32),
                },
            )
            tiers[lo_key]["motion_vectors"] = {
                "file": f"{lo_key}/motion_vectors.exr",
                "size": [lo_w, lo_h],
                "format": "OpenEXR ZIP, R G B float32",
                "bytes": mvpath.stat().st_size,
            }

        meta = {
            "frame": fno,
            "job": "deadbeef1234",
            "segment": "burst-01",
            "present_ns": 1_000_000_000 + idx * 20_000_000,
            "interval_ns": 20_000_000,
            "engine_time_s": frame_state["engine_time_s"],
            "engine_dt_s": frame_state["engine_dt_s"],
            "tiers": tiers,
        }
        if include_camera_mv:
            meta["camera_view"] = frame_state["camera_view"].ravel().tolist()
            meta["camera_proj"] = frame_state["camera_proj"].ravel().tolist()
            meta["camera_vp"] = frame_state["camera_vp"].ravel().tolist()
            meta["camera_proj_params"] = frame_state["camera_proj_params"]
        (fdir / "frame.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

        prev_V = V
        prev_P = P


@unittest.skipIf(OpenEXR is None, "OpenEXR required for full 4-gate delivery audit tests")
class TestDeliveryAudit(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.work = Path(td.name)

    def test_clean_dataset_passes_all_four_gates_dir_and_tar(self):
        ds_dir = self.work / "clean_ds"
        _build_clean_compact_dataset(ds_dir)

        rep = da.run_audit([ds_dir], workers=2)
        self.assertEqual(rep["verdict"], "PASS", json.dumps(rep, ensure_ascii=False, indent=2))
        self.assertTrue(rep["overall_pass"])
        for gname in ("png_channel_blackscreen", "time_proj_consistency", "camera_reproj_vs_mv", "first_frame_sharpness"):
            self.assertEqual(rep["gates"][gname]["status"], "PASS", f"{gname}: {rep['gates'][gname]}")
        self.assertEqual(rep["gates"]["vision_visual_check"]["status"], "SKIP")
        self.assertEqual(rep["gates"]["camera_reproj_vs_mv"]["pairs_evaluated"], 6)
        self.assertLess(rep["gates"]["camera_reproj_vs_mv"]["err_med_px_max"], 0.05)

        # Uncompressed tar input (parallel offset reads) must pass identically
        tar_path = self.work / "clean_ds.tar"
        with tarfile.open(tar_path, "w") as tar:
            tar.add(ds_dir, arcname="clean_ds")
        out_json = self.work / "audit.json"
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with redirect_stdout(out_buf), redirect_stderr(err_buf):
            rc = da.main([str(tar_path), "--workers", "2", "--json", str(out_json)])
        self.assertEqual(rc, 0, out_buf.getvalue() + err_buf.getvalue())
        saved = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(saved["verdict"], "PASS")
        self.assertEqual(saved["frames"], 7)

    def test_gate1_catches_rgba_alpha0_blackscreen_and_constant_image(self):
        # Fault 1A: RGBA with A==0 (Roco bug)
        ds_a0 = self.work / "fault_a0"

        def inject_a0(st):
            if st["idx"] == 2:
                st["tm_hi"] = np.dstack([st["tm_hi"], np.zeros(st["tm_hi"].shape[:2], dtype=np.uint8)])
                st["tm_hi_mode"] = "RGBA"
                st["tm_format"] = "PNG 8 位 RGBA"

        _build_clean_compact_dataset(ds_a0, include_camera_mv=False, mutate_fn=inject_a0)
        rep = da.run_audit([ds_a0], workers=1)
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertIn("png_channel_blackscreen", rep["failed_gates"])
        kinds = {v["kind"] for v in rep["gates"]["png_channel_blackscreen"]["violations"]}
        self.assertIn("rgba_all_zero_alpha", kinds)

        # Fault 1B: All-black RGB frame
        ds_blk = self.work / "fault_black"

        def inject_black(st):
            if st["idx"] == 3:
                st["tm_hi"] = np.zeros_like(st["tm_hi"])

        _build_clean_compact_dataset(ds_blk, include_camera_mv=False, mutate_fn=inject_black)
        rep_blk = da.run_audit([ds_blk], workers=1)
        self.assertEqual(rep_blk["verdict"], "FAIL")
        kinds_blk = {v["kind"] for v in rep_blk["gates"]["png_channel_blackscreen"]["violations"]}
        self.assertIn("all_black", kinds_blk)

        # Fault 1C: alpha_omitted_constant=0 metadata on an RGBA PNG
        ds_meta = self.work / "fault_aoc_mismatch"

        def inject_aoc_bad(st):
            if st["idx"] == 1:
                st["tm_hi"] = np.dstack([st["tm_hi"], np.full(st["tm_hi"].shape[:2], 255, dtype=np.uint8)])
                st["tm_hi_mode"] = "RGBA"
                st["alpha_omitted_constant"] = 0

        _build_clean_compact_dataset(ds_meta, include_camera_mv=False, mutate_fn=inject_aoc_bad)
        rep_meta = da.run_audit([ds_meta], workers=1)
        self.assertEqual(rep_meta["verdict"], "FAIL")
        kinds_m = {v["kind"] for v in rep_meta["gates"]["png_channel_blackscreen"]["violations"]}
        self.assertIn("alpha_omitted_constant_mismatch", kinds_m)

    def test_gate1_verifies_alpha_sidecar_mode_and_sha256(self):
        ds = self.work / "sidecar_ok"
        _build_clean_compact_dataset(ds, n_frames=2, include_camera_mv=False)
        fdir = sorted(p.parent for p in ds.glob("*/frame.json"))[0]
        meta = json.loads((fdir / "frame.json").read_text(encoding="utf-8"))
        hi_tier = sorted(meta["tiers"], key=lambda t: int(t.split("x")[1]))[-1]
        alb_item = meta["tiers"][hi_tier]["albedo"]
        w, h = alb_item["size"]
        alb_path = fdir / hi_tier / "albedo.png"
        with Image.open(alb_path) as im:
            im.convert("RGB").save(alb_path, format="PNG")
        alb_bytes = alb_path.read_bytes()
        alb_item["format"] = "PNG 8 位 RGB"
        alb_item["bytes"] = len(alb_bytes)
        alb_item["sha256"] = hashlib.sha256(alb_bytes).hexdigest()
        sc_arr = np.full((h, w), 57, dtype=np.uint8)
        sc_path = fdir / hi_tier / "albedo_alpha.png"
        Image.fromarray(sc_arr, mode="L").save(sc_path, format="PNG")
        sc_bytes = sc_path.read_bytes()
        alb_item["alpha_sidecar"] = f"{hi_tier}/albedo_alpha.png"
        alb_item["alpha_sidecar_channel"] = "albedo_alpha"
        meta["tiers"][hi_tier]["albedo_alpha"] = {
            "file": f"{hi_tier}/albedo_alpha.png",
            "size": [w, h],
            "format": "PNG 8 位灰度",
            "row_order": "top_first",
            "bytes": len(sc_bytes),
            "sha256": hashlib.sha256(sc_bytes).hexdigest(),
            "raw_channel": "albedo",
            "raw_byte_index": 3,
        }
        (fdir / "frame.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        rep_ok = da.run_audit([ds], workers=1, verify_sha256=True)
        self.assertEqual(rep_ok["gates"]["png_channel_blackscreen"]["status"], "PASS", rep_ok["gates"]["png_channel_blackscreen"])
        # Corrupt sidecar sha256 -> caught by Gate 1 when verify_sha256=True
        meta["tiers"][hi_tier]["albedo_alpha"]["sha256"] = "0" * 64
        (fdir / "frame.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        rep_bad = da.run_audit([ds], workers=1, verify_sha256=True)
        self.assertEqual(rep_bad["gates"]["png_channel_blackscreen"]["status"], "FAIL")
        kinds = {v["kind"] for v in rep_bad["gates"]["png_channel_blackscreen"]["violations"]}
        self.assertIn("alpha_sidecar_sha256_mismatch", kinds)

    def test_gate2_catches_engine_time_regression_and_proj_sign_mismatch(self):
        # Fault 2A: engine_time_s regression (stale ring-buffer UBO bug)
        ds_time = self.work / "fault_time"

        def inject_time_reg(st):
            if st["idx"] == 4:
                st["engine_time_s"] = 9.50

        _build_clean_compact_dataset(ds_time, mutate_fn=inject_time_reg)
        rep = da.run_audit([ds_time], workers=1)
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertIn("time_proj_consistency", rep["failed_gates"])
        self.assertEqual(rep["gates"]["time_proj_consistency"]["engine_time_monotonicity"]["regressions"], 1)

        # Fault 2B: camera_proj_params[0] = +1.0 while P[1,1] < 0 (secondary camera pollution bug)
        ds_sign = self.work / "fault_proj_sign"

        def inject_proj_sign(st):
            if st["idx"] == 2:
                st["camera_proj_params"] = [+1.0, 0.25, 1000.0, 1.0 / 1000.0]

        _build_clean_compact_dataset(ds_sign, mutate_fn=inject_proj_sign)
        rep_s = da.run_audit([ds_sign], workers=1)
        self.assertEqual(rep_s["verdict"], "FAIL")
        self.assertIn("time_proj_consistency", rep_s["failed_gates"])
        self.assertEqual(len(rep_s["gates"]["time_proj_consistency"]["proj_sign_mismatches"]), 1)

    def test_gate3_catches_mv_y_sign_flip_and_flags_ndc_y_flip(self):
        ds_mv = self.work / "fault_mv_flip"

        def inject_y_flip(st):
            if st["idx"] == 3:
                # Flip MV y-component (simulating OpenGL/Vulkan NDC y-sign mismatch)
                mv = st["mv_curr"].copy()
                mv[..., 1] = -mv[..., 1]
                # Ensure noticeable vertical flow so error is unmistakable
                mv[..., 1] += 8.0
                st["mv_curr"] = mv

        _build_clean_compact_dataset(ds_mv, mutate_fn=inject_y_flip)
        rep = da.run_audit([ds_mv], workers=2)
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertIn("camera_reproj_vs_mv", rep["failed_gates"])
        self.assertGreaterEqual(rep["gates"]["camera_reproj_vs_mv"]["pairs_failed"], 1)

    def test_gate4_catches_cold_start_f0_blur_dip(self):
        ds_blur = self.work / "fault_f0_blur"

        def inject_f0_blur(st):
            if st["idx"] == 0:
                blurred = Image.fromarray(st["tm_hi"]).filter(ImageFilter.GaussianBlur(radius=3.0))
                st["tm_hi"] = np.asarray(blurred)

        _build_clean_compact_dataset(ds_blur, include_camera_mv=False, mutate_fn=inject_f0_blur)
        rep = da.run_audit([ds_blur], workers=1)
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertIn("first_frame_sharpness", rep["failed_gates"])
        v0 = rep["gates"]["first_frame_sharpness"]["violations"][0]
        self.assertEqual(v0["kind"], "cold_start_blur")
        self.assertEqual(v0["index"], 0)
        self.assertLess(v0["tm_alb_ratio_vs_steady"], 0.55)

        # CLI returns exit code 1 on FAIL
        err = io.StringIO()
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = da.main([str(ds_blur), "--workers", "1"])
        self.assertEqual(rc, 1)
        self.assertIn("first_frame_sharpness", err.getvalue())

    def test_gate3_sift_crosscheck_hook_invoked_when_cv2_present(self):
        ds_dir = self.work / "sift_hook_ds"
        _build_clean_compact_dataset(ds_dir)
        fake_sift_fail = {
            "status": "OK",
            "method": "SIFT",
            "n_matches": 40,
            "sift_vs_mv_med_px": 9.5,
            "sift_vs_reproj_med_px": 0.4,
        }
        with patch.object(da, "cv2", object()), patch.object(da, "_sift_orb_crosscheck", return_value=fake_sift_fail):
            rep = da.run_audit([ds_dir], workers=1, cfg_overrides={"sift_samples": 2})
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertIn("camera_reproj_vs_mv", rep["failed_gates"])
        self.assertTrue(any("sift_vs_mv_med_px" in " ".join(p.get("fail_reasons", [])) for p in rep["gates"]["camera_reproj_vs_mv"]["failed_pairs"]))

    def test_optional_vision_sample_gate_pass_and_ui_leak_fail_offline(self):
        ds_dir = self.work / "vision_ds"
        _build_clean_compact_dataset(ds_dir, include_camera_mv=False)

        class _FakeResp:
            def __init__(self, payload):
                self._data = json.dumps(payload).encode("utf-8")

            def read(self):
                return self._data

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        # 1. All 3 sampled frames (first/mid/last) pass
        ok_body = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({
                            "pass": True,
                            "ui_leak": False,
                            "black_or_corrupt": False,
                            "severe_blur_or_ghosting": False,
                            "popup_or_glitch": False,
                            "reason": "clean",
                        })
                    }
                }
            ]
        }
        with patch.object(da.urllib.request, "urlopen", return_value=_FakeResp(ok_body)) as mock_open:
            rep = da.run_audit(
                [ds_dir],
                workers=1,
                vision_sample=3,
                vision_base_url="http://mock.invalid/v1",
                vision_api_key="test-key",
                vision_model="mock-vlm",
                vision_concurrency=2,
            )
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual(rep["gates"]["vision_visual_check"]["status"], "PASS")
        self.assertEqual(rep["gates"]["vision_visual_check"]["checked"], 3)
        self.assertEqual(mock_open.call_count, 3)

        # 2. One sampled frame reports ui_leak=True -> overall FAIL
        bad_body = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({
                            "pass": False,
                            "ui_leak": True,
                            "black_or_corrupt": False,
                            "severe_blur_or_ghosting": False,
                            "popup_or_glitch": False,
                            "reason": "UID watermark visible",
                        })
                    }
                }
            ]
        }
        with patch.object(da.urllib.request, "urlopen", return_value=_FakeResp(bad_body)):
            rep_bad = da.run_audit(
                [ds_dir],
                workers=1,
                vision_sample=2,
                vision_base_url="http://mock.invalid/v1",
                vision_concurrency=2,
            )
        self.assertEqual(rep_bad["verdict"], "FAIL")
        self.assertIn("vision_visual_check", rep_bad["failed_gates"])
        self.assertEqual(rep_bad["gates"]["vision_visual_check"]["failed_count"], 2)

    def test_valid_alpha0_metadata_and_targz_and_engine_time_stall(self):
        # 1. Valid repacked Roco-like RGB with alpha_omitted_constant=0 passes cleanly (even via .tar.gz)
        ds_roco = self.work / "roco_v2"

        def mark_aoc0(st):
            st["alpha_omitted_constant"] = 0

        _build_clean_compact_dataset(ds_roco, include_camera_mv=False, include_albedo=False, mutate_fn=mark_aoc0)
        tgz = self.work / "roco_v2.tar.gz"
        with tarfile.open(tgz, "w:gz") as tar:
            tar.add(ds_roco, arcname="roco_v2")
        rep_roco = da.run_audit([tgz], workers=2)
        self.assertEqual(rep_roco["verdict"], "PASS", rep_roco)
        self.assertEqual(rep_roco["gates"]["png_channel_blackscreen"]["status"], "PASS")
        self.assertEqual(rep_roco["gates"]["camera_reproj_vs_mv"]["status"], "SKIP")
        self.assertEqual(rep_roco["gates"]["first_frame_sharpness"]["status"], "PASS")

        # 2. Frozen / duplicate engine_time_s (delta == 0) must FAIL Gate 2
        ds_stall = self.work / "fault_stall"

        def inject_stall(st):
            if st["idx"] == 3:
                st["engine_time_s"] = round(10.0 + 2 * 0.02, 6)  # identical to idx 2

        _build_clean_compact_dataset(ds_stall, include_camera_mv=False, mutate_fn=inject_stall)
        rep_stall = da.run_audit([ds_stall], workers=1)
        self.assertEqual(rep_stall["verdict"], "FAIL")
        self.assertIn("time_proj_consistency", rep_stall["failed_gates"])
        self.assertEqual(rep_stall["gates"]["time_proj_consistency"]["engine_time_monotonicity"]["non_increasing"], 1)

    def test_sift_crosscheck_mutual_edge_dyn_and_albedo_preference(self):
        H, W = 64, 96
        prev_rgb = np.full((H, W, 3), 1, dtype=np.uint8)
        curr_rgb = np.full((H, W, 3), 2, dtype=np.uint8)
        depth = np.full((H, W), 0.5, dtype=np.float32)
        dyn = np.zeros((H, W), dtype=bool)
        dyn[10, 10] = True  # single dynamic pixel -> dilated 9x9 covers [6..14, 6..14]

        mv_pred = np.zeros((H, W, 2), dtype=np.float32)
        mv_pred[..., 0] = 20.0
        # Inject sharp 12px depth/parallax discontinuity around x=48
        mv_pred[:, 48:, 0] = 32.0
        mv_curr = mv_pred.copy()

        class _KP:
            def __init__(self, x, y):
                self.pt = (float(x), float(y))

        class _DM:
            def __init__(self, q, t, d):
                self.queryIdx = q
                self.trainIdx = t
                self.distance = d

        # 6 clean interior matches + 1 near dyn_mask + 1 on parallax edge + 1 one-way bogus match
        kp_c = [
            _KP(20, 30), _KP(22, 34), _KP(25, 38), _KP(28, 42), _KP(31, 46), _KP(34, 50),
            _KP(13, 13),  # 3px from dyn_mask (10,10) -> must be excluded by 9x9 dilation
            _KP(48, 30),  # right on 12px parallax jump -> must be excluded by pred_span5
            _KP(70, 30),  # one-way false match (300px error) -> must be excluded by mutual check
        ]
        kp_p = [
            _KP(0.0, 30.0), _KP(2.0, 34.0), _KP(5.0, 38.0), _KP(8.0, 42.0), _KP(11.0, 46.0), _KP(14.0, 50.0),
            _KP(5.0, 13.0),     # wrong flow (obs_x=8 vs 20) near dyn_mask
            _KP(28.0, 30.0),    # straddling edge (obs_x=20 vs 32)
            _KP(370.0, 30.0),   # bogus match (obs_x=-300)
        ]

        class _FakeDet:
            def detectAndCompute(self, img, _mask):
                if int(img[0, 0]) == 1:
                    return kp_p, np.ones((len(kp_p), 4), dtype=np.float32)
                return kp_c, np.ones((len(kp_c), 4), dtype=np.float32)

        class _FakeBF:
            def knnMatch(self, des1, des2, k=2):
                # Distinguish forward (curr->prev) vs reverse (prev->curr) via call count
                self.calls = getattr(self, "calls", 0) + 1
                if self.calls == 1:
                    return [[_DM(i, i, 10.0), _DM(i, (i + 1) % len(kp_p), 50.0)] for i in range(len(kp_c))]
                # Reverse: index 8 maps to 0 (NOT 8), breaking mutual consistency for the bogus match
                out = [[_DM(i, i, 10.0), _DM(i, (i + 1) % len(kp_c), 50.0)] for i in range(len(kp_p) - 1)]
                out.append([_DM(8, 0, 10.0), _DM(8, 1, 50.0)])
                return out

        def _box_op(arr, k, fn):
            kh, kw = k.shape
            py, px = kh // 2, kw // 2
            pad = np.pad(arr, ((py, py), (px, px)), mode="edge")
            out = np.empty_like(arr)
            for y in range(arr.shape[0]):
                for x in range(arr.shape[1]):
                    out[y, x] = fn(pad[y : y + kh, x : x + kw])
            return out

        class _FakeCV2:
            COLOR_RGB2GRAY = 1
            NORM_L2 = 2
            @staticmethod
            def cvtColor(img, _code):
                return img[..., 0]
            @staticmethod
            def SIFT_create(nfeatures=3000):
                return _FakeDet()
            @staticmethod
            def BFMatcher(_norm):
                return _FakeBF()
            @staticmethod
            def dilate(arr, k):
                return _box_op(arr, k, np.max)
            @staticmethod
            def erode(arr, k):
                return _box_op(arr, k, np.min)

        with patch.object(da, "cv2", _FakeCV2):
            res = da._sift_orb_crosscheck(
                prev_rgb, curr_rgb, mv_curr, mv_pred, dyn, depth, min_matches=5, source_channel="albedo"
            )
            self.assertEqual(res["status"], "OK", res)
            self.assertEqual(res["source_channel"], "albedo")
            self.assertEqual(res["n_matches"], 6)
            self.assertLess(res["sift_vs_mv_med_px"], 0.01)
            self.assertLess(res["sift_vs_reproj_med_px"], 0.01)

            # Real bias (+6px) on clean interior must still be detected!
            mv_bad = mv_curr.copy()
            mv_bad[..., 0] += 6.0
            res_bad = da._sift_orb_crosscheck(
                prev_rgb, curr_rgb, mv_bad, mv_pred, dyn, depth, min_matches=5, source_channel="albedo"
            )
            self.assertEqual(res_bad["status"], "OK")
            self.assertAlmostEqual(res_bad["sift_vs_mv_med_px"], 6.0, places=3)

        # Verify Gate 3 prefers opaque albedo PNG over tonemapped PNG when both exist
        ds_dir = self.work / "sift_ch_pref"
        _build_clean_compact_dataset(ds_dir, n_frames=3, include_camera_mv=True, include_albedo=False)
        for fdir in sorted(ds_dir.glob("deadbeef-*")):
            meta = json.loads((fdir / "frame.json").read_text(encoding="utf-8"))
            lo_key = next(t for t, chs in meta["tiers"].items() if "depth" in chs)
            lw, lh = meta["tiers"][lo_key]["tonemapped"]["size"]
            alb_path = fdir / lo_key / "albedo.png"
            alb_arr = np.full((lh, lw, 3), 128, dtype=np.uint8)
            ab, asha = _save_png(alb_path, alb_arr, "RGB")
            meta["tiers"][lo_key]["albedo"] = {
                "file": f"{lo_key}/albedo.png",
                "size": [lw, lh],
                "format": "PNG 8 位 RGB",
                "bytes": ab,
                "sha256": asha,
            }
            (fdir / "frame.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

        seen_channels = []

        def _spy_sift(*args, **kwargs):
            seen_channels.append(kwargs.get("source_channel"))
            return {"status": "SKIP", "reason": "spy", "source_channel": kwargs.get("source_channel")}

        with patch.object(da, "cv2", object()), patch.object(da, "_sift_orb_crosscheck", side_effect=_spy_sift):
            rep = da.run_audit([ds_dir], workers=1, cfg_overrides={"sift_samples": 2})
        self.assertEqual(rep["verdict"], "PASS", rep)
        self.assertTrue(seen_channels)
        self.assertTrue(all(ch == "albedo" for ch in seen_channels), seen_channels)

    @unittest.skipIf(da.OpenEXR is None, "OpenEXR not installed locally")
    def test_gate3_ue5_dynamic_only_scenevelocity_passes(self):
        ds_ue5 = self.work / "ue5_dyn_mv"

        def zero_static_mv(st):
            st["mv_curr"] = np.zeros_like(st["mv_curr"])

        _build_clean_compact_dataset(ds_ue5, include_camera_mv=True, mutate_fn=zero_static_mv)
        for fj in sorted(ds_ue5.rglob("frame.json")):
            doc = json.loads(fj.read_text(encoding="utf-8"))
            for t in doc["tiers"].values():
                if "motion_vectors" in t:
                    t["motion_vectors"]["meaning"] = "UE5 SceneVelocity 动态物体运动矢量 (R16G16_UNORM 解码)"
                    t["motion_vectors"]["raw"] = {"format": "R16G16_UNORM(77)"}
            fj.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

        rep = da.run_audit([ds_ue5], workers=1)
        self.assertEqual(rep["verdict"], "PASS", rep)
        self.assertEqual(rep["gates"]["camera_reproj_vs_mv"]["status"], "PASS")
        self.assertGreaterEqual(rep["gates"]["camera_reproj_vs_mv"]["pairs_evaluated"], 1)

    def test_gate4_nearest_neighbor_2x_upscale_intercepted_and_odd_dims_safe(self):
        # 1. Pure 2x nearest-neighbor upscaling of tm_lo into tm_hi fools naive 3x3 Laplacian
        #    (sharp step edges at odd->even boundaries), but must FAIL Gate 4 via parity check.
        ds_nn = self.work / "fault_nn2x"

        def make_nn2x(st):
            lo = st["tm_lo"]
            hi_h, hi_w = st["tm_hi"].shape[:2]
            nn = np.asarray(Image.fromarray(lo).resize((hi_w, hi_h), Image.NEAREST))
            st["tm_hi"] = nn

        _build_clean_compact_dataset(ds_nn, include_camera_mv=False, mutate_fn=make_nn2x)
        rep = da.run_audit([ds_nn], workers=1)
        self.assertEqual(rep["verdict"], "FAIL", rep)
        self.assertIn("first_frame_sharpness", rep["failed_gates"])
        g4 = rep["gates"]["first_frame_sharpness"]
        self.assertTrue(any(v.get("kind") == "nearest_neighbor_upscale" for v in g4["violations"]), g4)
        self.assertLess(g4["segments"][0]["parity_h_ratio_min"], 0.05)
        self.assertLess(g4["segments"][0]["parity_v_ratio_min"], 0.05)

        # 2. 1-pixel phase-shifted 2x nearest-neighbor and odd dimensions are also caught safely.
        base_odd = _sharp_pattern(33, 19, seed=7)
        nn_shift = np.repeat(np.repeat(base_odd, 2, axis=0), 2, axis=1)
        nn_shift = np.roll(nn_shift, 1, axis=1)[:-1, :-1]  # odd dims 37x65 + 1px horizontal phase shift
        pm_bad = da._adjacent_parity_metrics(nn_shift)
        self.assertIsNotNone(pm_bad)
        self.assertLess(pm_bad["h_ratio"], 0.05)
        self.assertLess(pm_bad["v_ratio"], 0.05)

        # 3. Genuine native high-res pattern has parity ratio near 1.0 on both axes.
        pm_ok = da._adjacent_parity_metrics(_sharp_pattern(129, 65, seed=9))
        self.assertIsNotNone(pm_ok)
        self.assertGreater(pm_ok["h_ratio"], 0.85)
        self.assertGreater(pm_ok["v_ratio"], 0.85)

    def test_w2_sample_segment_indices_preserves_tail_and_missing_sha256_fails(self):
        # Codex A1: _sample_segment_indices(100, 4) MUST include both 0 and 99 (never truncate tail!)
        idxs = da._sample_segment_indices(100, 4)
        self.assertEqual(len(idxs), 4)
        self.assertEqual(idxs[0], 0)
        self.assertEqual(idxs[-1], 99)

        # Codex A2: verify_sha256=True MUST fail when sha256 field is missing in frame.json
        ds = self.work / "missing_sha"
        _build_clean_compact_dataset(ds, n_frames=2, include_camera_mv=False)
        fj = sorted(ds.glob("*/frame.json"))[0]
        doc = json.loads(fj.read_text(encoding="utf-8"))
        for t in doc["tiers"].values():
            if "tonemapped" in t:
                t["tonemapped"].pop("sha256", None)
        fj.write_text(json.dumps(doc), encoding="utf-8")
        rep = da.run_audit([ds], workers=1, verify_sha256=True)
        self.assertEqual(rep["verdict"], "FAIL")
        kinds = {v["kind"] for v in rep["gates"]["png_channel_blackscreen"]["violations"]}
        self.assertIn("missing_sha256", kinds)

        # V-09: Gate 5 vision rejects incomplete VLM JSON missing required boolean keys
        class _FakeResp:
            def __init__(self, payload):
                self._data = json.dumps(payload).encode("utf-8")
            def read(self):
                return self._data
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        partial_body = {"choices": [{"message": {"content": json.dumps({"pass": True, "reason": "partial"})}}]}
        with patch.object(da.urllib.request, "urlopen", return_value=_FakeResp(partial_body)):
            rep_v = da.run_audit(
                [ds], workers=1, verify_sha256=False, vision_sample=1,
                vision_base_url="http://mock.invalid/v1", vision_model="mock-vlm",
            )
            self.assertEqual(rep_v["gates"]["vision_visual_check"]["status"], "FAIL")
            self.assertGreaterEqual(rep_v["gates"]["vision_visual_check"]["error_count"], 1)


if __name__ == "__main__":
    unittest.main()
