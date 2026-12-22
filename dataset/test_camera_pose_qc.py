#!/usr/bin/env python3
"""Unit tests for dataset/camera_pose_qc.py and release_manifest camera pose propagation."""
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dataset import camera_pose_qc as qc
from dataset import release_manifest as rm


def _make_reverse_z_proj(fov_y_deg: float, aspect: float, near: float = 0.25, far: float = 6001.0, y_flip: bool = False):
    fy = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
    fx = fy / aspect
    if y_flip:
        fy = -fy
    az = near / (far - near)
    bz = (near * far) / (far - near)
    P = np.array([
        [fx, 0.0, 0.0, 0.0],
        [0.0, fy, 0.0, 0.0],
        [0.0, 0.0, az, bz],
        [0.0, 0.0, -1.0, 0.0],
    ], dtype=np.float64)
    return P


def _make_view(pos, yaw_deg: float, pitch_deg: float = 0.0, rh_unity: bool = True):
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float64)
    R = Rx @ Ry
    if rh_unity:
        # Unity world->view negates Z row so det(R) == -1
        R = np.diag([1.0, 1.0, -1.0]) @ R
    t = -(R @ np.asarray(pos, dtype=np.float64))
    V = np.eye(4, dtype=np.float64)
    V[:3, :3] = R
    V[:3, 3] = t
    return V


class TestCameraPoseQc(unittest.TestCase):
    def test_algebra_and_reprojection_exact_both_y_conventions(self):
        H, W = 90, 200
        aspect = W / float(H)
        for y_flip in (False, True):
            P_prev = _make_reverse_z_proj(45.0, aspect, y_flip=y_flip)
            P_curr = _make_reverse_z_proj(45.0, aspect, y_flip=y_flip)
            V_prev = _make_view([10.0, 2.0, -5.0], yaw_deg=15.0, pitch_deg=-5.0)
            V_curr = _make_view([10.35, 2.05, -4.75], yaw_deg=17.5, pitch_deg=-4.2)

            meta = {
                "camera_view": V_curr.ravel().tolist(),
                "camera_proj": P_curr.ravel().tolist(),
                "camera_vp": (P_curr @ V_curr).ravel().tolist(),
            }
            alg = qc.check_pose_algebra(meta, W, H)
            self.assertTrue(alg["ok"], alg)
            self.assertLess(alg["ortho_err"], 1e-6)
            self.assertAlmostEqual(abs(alg["det_r"]), 1.0, places=5)
            self.assertAlmostEqual(alg["fov_y_deg"], 45.0, places=2)

            # Build synthetic depth plane at z_eye in [2m, 60m] -> Reverse-Z d = (near*far/(far-near))/z_eye + near/(far-near)
            yy, xx = np.mgrid[0:H, 0:W]
            z_eye = 2.0 + 58.0 * (1.0 - yy / float(H))
            near, far = 0.25, 6001.0
            depth = ((near * far / (far - near)) / z_eye + near / (far - near)).astype(np.float32)

            # Ground-truth MV from exact unproject->reproject
            gt_mv, valid = qc.predict_static_mv_from_depth(depth, V_curr, P_curr, V_prev, P_prev, y_flip=y_flip)
            self.assertTrue(np.all(valid))
            dyn_mask = np.zeros((H, W), dtype=bool)
            dyn_mask[35:55, 90:110] = True
            noisy_mv = gt_mv.copy()
            noisy_mv[dyn_mask] += np.array([12.0, -4.0], dtype=np.float32)

            ev = qc.evaluate_pair(
                depth, noisy_mv, dyn_mask, V_curr, P_curr, V_prev, P_prev,
                zbuffer_params=[far / near - 1.0, 1.0, (far / near - 1.0) / far, 1.0 / far],
            )
            self.assertTrue(ev["ok"], ev)
            self.assertLess(ev["err_med_px"], 1e-4)
            self.assertGreater(ev["mv_mag_med_px"], 2.0)
            self.assertGreater(ev["dyn_err_med_px"], 10.0)
            self.assertGreater(ev["alt_y_flip_err_med_px"], 1.0)
            self.assertIn("near_lt15m", ev["strata"])
            self.assertIn("mid_15_80m", ev["strata"])

    def test_raw_dir_reads_committed_segments_as_the_flat_directory(self):
        # gi_replay batches keep each segment (previous frame + kept frame) in replay/<label>/ and say in the report which
        # are committed: the pairs checked are those of the committed segments, the same as the flat layout of their files
        from unittest.mock import patch
        P = _make_reverse_z_proj(45.0, 2.0)
        meta = lambda n: {"frame": n, "camera_view": _make_view([n * 0.1, 0, 0], 15.0).ravel().tolist(),
                          "camera_proj": P.ravel().tolist(), "camera_vp": (P @ _make_view([n * 0.1, 0, 0], 15.0)).ravel().tolist()}

        def lay(directory, label, first):
            """One --segment-pairs segment as gi_replay commits it; returns its report entry with the captured digests."""
            directory.mkdir(parents=True, exist_ok=True)
            record = {"label": label, "frame": f"{first + 1:010d}", "previous": f"{first:010d}"}
            for n, name, key in ((first, f"{label}_prev_replay.json", "previous_files"), (first + 1, f"{label}_replay.json", "files")):
                raws = [f"f{n:010d}_replay_{tag}_8x4.raw" for tag in ("g_a3", "v_a0")]
                (directory / name).write_text(json.dumps({**meta(n), "files": raws, "fence_ok": True}) + "\n")
                for raw in raws:
                    (directory / raw).write_bytes(bytes([n]) * 8 * 4 * 4)
                record[key] = {r: {"bytes": 8 * 4 * 4, "sha256": hashlib.sha256(bytes([n]) * 8 * 4 * 4).hexdigest()} for r in raws}
            return record
        with tempfile.TemporaryDirectory() as work, \
                patch.object(qc, "decode_depth", return_value=None), \
                patch.object(qc, "decode_mv_and_dyn_mask", return_value=(None, None)), \
                patch.object(qc, "evaluate_pair", side_effect=lambda *a, **k: {"ok": True, "err_med_px": 0.0, "mv_mag_med_px": 1.0}):
            segmented, flat = Path(work, "seg", "replay"), Path(work, "flat", "replay")
            records = [lay(segmented / label, label, first) for label, first in (("b0", 40), ("b1", 50), ("b2", 60))]
            for label, first in (("b0", 40), ("b1", 50)):
                lay(flat, label, first)
            Path(work, "seg", "report.json").write_text(json.dumps({
                "heights": "4", "props": {"debug.knobs.framedump_beauty_read": "depth,mv"},
                "batch": {"staged": True, "frames": [{**r, "committed": r["label"] != "b2"} for r in records]}}))
            stray = segmented / "b0"   # a frame no record lists, left in a committed segment: not checked
            (stray / "b0_w1_replay.json").write_text(json.dumps({**meta(77), "files": []}) + "\n")
            for tag in ("g_a3", "v_a0"):
                (stray / f"f0000000077_replay_{tag}_8x4.raw").write_bytes(bytes(8 * 4 * 4))
            pairs = lambda res: [(p["frame_prev"], p["frame_curr"]) for p in res["pairs"]]
            seg, fl = qc.run_raw_dir(segmented, None, None), qc.run_raw_dir(flat, None, None)
            self.assertEqual((pairs(seg), seg["n_frames"]), ([(40, 41), (50, 51)], 4))
            self.assertEqual((pairs(fl), fl["n_frames"]), (pairs(seg), seg["n_frames"]))

    def test_release_manifest_propagates_camera_fields(self):
        V = _make_view([1.0, 2.0, 3.0], yaw_deg=10.0)
        P = _make_reverse_z_proj(45.0, 2.21)
        VP = P @ V
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_dir = root / "gi_replay_test"
            raw_dir.mkdir()
            raw = raw_dir / "f0000000001_replay_t_a1_4x2.raw"
            raw.write_bytes(bytes(4 * 2 * 4))
            replay_path = raw_dir / "f0000000001.replay.json"
            replay = {
                "frame": 1,
                "fence_ok": True,
                "present_ns": 1000,
                "interval_ns": 16666666,
                "wall_ns": 1700000000000000000,
                "engine_dt_s": 0.01667,
                "camera_view": V.ravel().tolist(),
                "camera_proj": P.ravel().tolist(),
                "camera_vp": VP.ravel().tolist(),
                "camera_pos": [1.0, 2.0, 3.0],
                "camera_proj_params": [-1.0, 0.25, 6001.0, 1.0 / 6001.0],
                "camera_zbuffer_params": [24003.0, 1.0, 4.0, 1.0 / 6001.0],
                "camera_meta": {
                    "has_view": True,
                    "has_proj": True,
                    "convention": "row_major_clip_eq_P_V_world",
                    "ubo_layout": "col_major",
                    "reverse_z": True,
                },
                "files": [raw.name],
            }
            replay_path.write_text(json.dumps(replay), encoding="utf-8")
            frame, _ = rm.capture_frame(
                root, replay_path, replay, {}, ("tonemapped",), [2], False, False, "test", {}, None
            )
            self.assertEqual(len(frame["camera_view"]), 16)
            self.assertEqual(len(frame["camera_proj"]), 16)
            self.assertEqual(len(frame["camera_vp"]), 16)
            self.assertEqual(frame["camera_pos"], [1.0, 2.0, 3.0])
            self.assertEqual(frame["camera_meta"]["ubo_layout"], "col_major")

    def test_decode_mv_and_dyn_mask_reads_low_10_bit_b_channel(self):
        # A2R10G10B10_UNORM_PACK32 layout: R in bits 20..29 (mv_x), G in bits 10..19 (mv_y), B in bits 0..9 (dyn mask).
        # Static background with positive mv_x (R >= 512, B = 0) must NOT be classified as dynamic.
        w, h = 4, 2
        words = np.zeros((h, w), dtype=np.uint32)
        # Bottom row in raw (becomes top row after [::-1]): static pixels with R=900 (>=512), G=509, B=0
        words[1, :] = (900 << 20) | (509 << 10) | 0
        # Top row in raw (becomes bottom row after [::-1]): dynamic pixels with R=100 (<512), G=509, B=1023
        words[0, :] = (100 << 20) | (509 << 10) | 1023
        mv, dyn = qc.decode_mv_and_dyn_mask(words.tobytes(), w, h)
        self.assertEqual(mv.shape, (h, w, 2))
        self.assertEqual(dyn.shape, (h, w))
        self.assertFalse(bool(np.any(dyn[0, :])), "static R>=512/B=0 row must not be masked as dynamic")
        self.assertTrue(bool(np.all(dyn[1, :])), "dynamic R<512/B=1023 row must be masked as dynamic")


if __name__ == "__main__":
    unittest.main()
