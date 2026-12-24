"""End-to-end tests for Roco UE4 GLES opt-in ui, ui_layer, dynamic_mask (s_a0 R8_UNORM), and camera pose/time."""

import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import capture_run  # noqa: E402
import delivery_audit  # noqa: E402
import export_compact  # noqa: E402
import read_frame  # noqa: E402
import release_images  # noqa: E402
import release_manifest  # noqa: E402
import roco_replay  # noqa: E402


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_tonemapped_a0(w: int, h: int, seed: int = 0) -> bytes:
    """Roco UE4 GLES tonemapped RGBA8 raw (RGB textured, A=0 constant, top_first)."""
    y = np.arange(h, dtype=np.uint8)[:, None]
    x = np.arange(w, dtype=np.uint8)[None, :]
    r = ((x * 7 + y * 3 + seed * 19) & 0xFF).astype(np.uint8)
    g = ((x * 5 + y * 11 + seed * 23) & 0xFF).astype(np.uint8)
    b = (((x ^ y) * 13 + seed * 29) & 0xFF).astype(np.uint8)
    # Add crisp high-frequency checkerboard details so 1440p/1080p vs 540p sharpness ratio passes
    chk = (((np.arange(h)[:, None] + np.arange(w)[None, :]) % 2) * 40).astype(np.uint8)
    r = np.clip(r.astype(np.int32) + chk, 0, 255).astype(np.uint8)
    a = np.zeros((h, w), dtype=np.uint8)
    return np.stack([r, g, b, a], axis=-1).tobytes()


def _make_ui_pair(tone_bytes: bytes, w: int, h: int):
    """Build consistent (ui_bytes, ui_layer_bytes) where ui == composite(ui_layer, tone)."""
    tone = np.frombuffer(tone_bytes, np.uint8).reshape(h, w, 4).copy()
    ui_layer = np.zeros((h, w, 4), dtype=np.uint8)
    # Opaque badge in top-left corner
    ui_layer[: max(2, h // 8), : max(2, w // 8)] = [240, 200, 40, 255]
    # Translucent bar along bottom
    ui_layer[h - max(2, h // 10) :, :] = [16, 16, 20, 128]
    a = ui_layer[..., 3:4].astype(np.int32)
    rgb = np.minimum(
        ui_layer[..., :3].astype(np.int32) + (tone[..., :3].astype(np.int32) * (255 - a) + 127) // 255,
        255,
    ).astype(np.uint8)
    ui = np.dstack([rgb, np.full((h, w), 255, dtype=np.uint8)])
    return ui.tobytes(), ui_layer.tobytes()


def _make_lit_hdr(w: int, h: int) -> bytes:
    # B10G11R11_UFLOAT packed u32: exponent=15 (1.0) in R/G/B with spatial gradient
    words = np.empty((h, w), dtype="<u4")
    for yy in range(h):
        for xx in range(w):
            r = (15 << 6) | ((xx * 3) & 63)
            g = (15 << 6) | ((yy * 5) & 63)
            b = (15 << 5) | (((xx + yy) * 2) & 31)
            words[yy, xx] = r | (g << 11) | (b << 22)
    return words.tobytes()


def _make_depth(w: int, h: int) -> bytes:
    y = np.linspace(0.05, 0.9, h, dtype=np.float64)[:, None]
    x = np.linspace(0.0, 0.05, w, dtype=np.float64)[None, :]
    d24 = np.clip(np.rint((y + x) * 0xFFFFFF), 1, 0xFFFFFF).astype("<u4")
    return d24.tobytes()


def _make_dynamic_mask(w: int, h: int) -> bytes:
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[h // 4 : (3 * h) // 4, w // 3 : (2 * w) // 3] = 3
    mask[h // 3 : h // 2, w // 2 : (2 * w) // 3] = 7
    return mask.tobytes()


def _ue4_cam_meta(w: int, h: int, frame_idx: int) -> dict:
    """Real UE4 Mobile GLES Reverse-Z OpenGL-NDC (P[1,1] > 0, P[3,2] = +1) camera metadata."""
    aspect = float(w) / float(h)
    V = np.array([
        [-0.8490, -0.5283,  0.0000, 355.70 + frame_idx * 0.5],
        [-0.0866,  0.1392,  0.9865, -193.31],
        [-0.5212,  0.8375, -0.1640, 402.38],
        [ 0.0000,  0.0000,  0.0000,   1.0000],
    ], dtype=np.float64)
    # Orthonormalize V[:3,:3] via QR so check_pose_algebra passes to machine precision
    q, r = np.linalg.qr(V[:3, :3])
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    V[:3, :3] = q
    cam_pos = -(q.T @ V[:3, 3])
    P = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, aspect, 0.0, 0.0],
        [0.0, 0.0, 0.0, 10.0],
        [0.0, 0.0, 1.0, 0.0],
    ], dtype=np.float64)
    VP = P @ V
    out = {
        "engine_time_s": round(20.0 + frame_idx * 0.033, 6),
        "camera_view": [float(x) for x in V.reshape(-1)],
        "camera_proj": [float(x) for x in P.reshape(-1)],
        "camera_vp": [float(x) for x in VP.reshape(-1)],
        "camera_pos": [float(x) for x in cam_pos],
        "camera_proj_params": [1.0, 10.0, 0.0, 0.0],
        "camera_zbuffer_params": [0.0, 1.0, 0.1, 0.0],
        "camera_meta": {
            "has_view": True,
            "has_proj": True,
            "has_vp": True,
            "convention": "row_major_clip_eq_P_V_world",
            "ubo_layout": "row_major",
            "reverse_z": True,
            "camera_relative": False,
            "match_mode": "ue4_u4fv_triple",
            "vp_err": 1.0e-6,
            "aspect": aspect,
            "jitter": [0.0, 0.0],
            "has_jitter": False,
        },
    }
    if frame_idx > 0:
        out["engine_dt_s"] = 0.033
    return out


class RocoUe4CamUiMaskTest(unittest.TestCase):
    def test_roco_replay_opt_in_roles_knobs_and_validate_segment(self):
        # Default args keep exact 3-channel roles & empty opt-in knobs (zero regression)
        default_args = SimpleNamespace(ui=False, ui_layer=False, dynamic_mask=False, camera_pose=False)
        self.assertEqual(roco_replay._active_attachment_roles(default_args), {"t0": "tonemapped", "l0": "lit_hdr", "g3": "depth"})
        self.assertEqual(roco_replay._opt_in_knobs(default_args), {})

        # All opt-in flags enabled
        full_args = SimpleNamespace(ui=True, ui_layer=True, dynamic_mask=True, camera_pose=True)
        roles = roco_replay._active_attachment_roles(full_args)
        self.assertEqual(
            roles,
            {"t0": "tonemapped", "l0": "lit_hdr", "g3": "depth", "u0": "ui", "h0": "ui_layer", "s0": "dynamic_mask"},
        )
        self.assertEqual(
            roco_replay._opt_in_knobs(full_args),
            {
                "gles_replay_ui": "1",
                "gles_replay_uimatte": "1",
                "gles_replay_char_mask": "1",
                "gles_replay_ue4_cam": "1",
            },
        )
        self.assertEqual(
            roco_replay.parse_raw_full("f0000001001_replay_s_a0_32x16.raw"),
            (1001, "s0", "dynamic_mask", 32, 16),
        )

        with tempfile.TemporaryDirectory() as td:
            seg = Path(td)
            files = []
            for w, h in ((32, 16), (64, 32)):
                tone = _make_tonemapped_a0(w, h)
                ui, uil = _make_ui_pair(tone, w, h)
                hdr = _make_lit_hdr(w, h)
                dep = _make_depth(w, h)
                msk = _make_dynamic_mask(w, h)
                for code, payload in (
                    ("t_a0", tone),
                    ("l_a0", hdr),
                    ("g_a3", dep),
                    ("u_a0", ui),
                    ("h_a0", uil),
                    ("s_a0", msk),
                ):
                    fname = f"f0000001001_replay_{code}_{w}x{h}.raw"
                    (seg / fname).write_bytes(payload)
                    files.append(fname)
            (seg / "replay.json").write_text(json.dumps({"frame": 1001, "fence_ok": True, "files": files}))
            (seg / "replay_summary.json").write_text(json.dumps({"gl_errors": 0}))

            entry = roco_replay.validate_segment(
                "seg_1",
                seg,
                (16, 32),
                False,
                acquired_files={"replay.json", "replay_summary.json", *files},
                required_channels=tuple(roles.values()),
            )
            self.assertEqual(entry["frame"], 1001)
            self.assertEqual(entry["checks"]["f0000001001_replay_s_a0_64x32.raw"]["bytes"], 64 * 32)
            self.assertEqual(entry["checks"]["f0000001001_replay_s_a0_64x32.raw"]["channel"], "dynamic_mask")

            # Corrupt dynamic_mask size must fail
            (seg / "f0000001001_replay_s_a0_32x16.raw").write_bytes(b"\x00" * 10)
            with self.assertRaises(ValueError):
                roco_replay.check_raw(seg / "f0000001001_replay_s_a0_32x16.raw", 32, 16, "dynamic_mask")

    def test_release_manifest_export_compact_and_delivery_audit_6ch_roco(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jid = "a1b2c3d4e5f6"
            job_dir = root / jid
            run_dir = job_dir / "roco_replay_test"
            bdir = run_dir / "burst"
            bdir.mkdir(parents=True)

            tiers_wh = ((32, 16), (64, 32))
            roles = {
                "t0": "tonemapped",
                "l0": "lit_hdr",
                "g3": "depth",
                "u0": "ui",
                "h0": "ui_layer",
                "s0": "dynamic_mask",
            }
            frames_report = []
            csv_lines = ["seq,frame,t_ns,dt_ns,gap_before,file,write_us"]
            t_ns = 1_000_000_000
            for idx in range(4):
                fnum = 2000 + idx
                dt_ns = 33_333_333
                t_ns += dt_ns
                files = []
                file_ev = {}
                for w, h in tiers_wh:
                    tone = _make_tonemapped_a0(w, h, seed=idx)
                    ui, uil = _make_ui_pair(tone, w, h)
                    hdr = _make_lit_hdr(w, h)
                    dep = _make_depth(w, h)
                    msk = _make_dynamic_mask(w, h)
                    for code, payload in (
                        ("t_a0", tone),
                        ("l_a0", hdr),
                        ("g_a3", dep),
                        ("u_a0", ui),
                        ("h_a0", uil),
                        ("s_a0", msk),
                    ):
                        fname = f"f{fnum:010d}_replay_{code}_{w}x{h}.raw"
                        (bdir / fname).write_bytes(payload)
                        files.append(fname)
                        file_ev[fname] = {"bytes": len(payload), "sha256": _sha(payload)}
                mname = f"f{fnum:010d}.replay.json"
                cam = _ue4_cam_meta(64, 32, idx)
                manifest_doc = {
                    "frame": fnum,
                    "present_ns": t_ns,
                    "interval_ns": dt_ns,
                    "wall_ns": 1_766_400_000_000_000_000 + idx * dt_ns,
                    "fence_ok": True,
                    "row_order": "top_first",
                    "gl_errors": 0,
                    "files": files,
                    **cam,
                }
                (bdir / mname).write_text(json.dumps(manifest_doc), encoding="utf-8")
                csv_lines.append(f"{idx + 1},{fnum},{t_ns},{dt_ns},0,{mname},1000")
                frames_report.append({
                    "frame": fnum,
                    "present_ns": t_ns,
                    "interval_ns": dt_ns,
                    "files": file_ev,
                })

            (bdir / "index.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
            report_doc = {
                "package": roco_replay.PACKAGE,
                "sig": roco_replay.DEFAULT_SIG,
                "api": "gles",
                "samples": 4,
                "row_order": "top_first",
                "attachment_roles": roles,
                "heights": [16, 32],
                "height_tiers": [16, 32],
                "scene": "波罗斯广场",
                "burst": 4,
                "restored": True,
                "frames": frames_report,
            }
            (run_dir / "report.json").write_text(json.dumps(report_doc), encoding="utf-8")

            tpl_path = root / "template.json"
            tpl_path.write_text(json.dumps({
                "dataset": {"name": "roco-sample", "version": "1"},
                "labels": {"game_id": roco_replay.PACKAGE},
                "limitations": [],
            }))
            out_manifest = root / "release" / "dataset-manifest.json"
            release_manifest.make_manifest(SimpleNamespace(
                template=tpl_path,
                job=[str(job_dir)],
                run_ids=None,
                scene=None,
                include_rejected=False,
                workers=1,
                exclude=None,
                dedupe=None,
                render_description="UE4 GLES 6-channel sample",
                max_gap_s=1.0,
                keep_composited_ui=True,
                out=out_manifest,
            ))

            doc = json.loads(out_manifest.read_text(encoding="utf-8"))
            self.assertEqual(len(doc["frames"]), 4)
            self.assertEqual(
                set(doc["channels"]),
                {"tonemapped", "lit_hdr", "depth", "ui", "ui_layer", "dynamic_mask"},
            )
            self.assertEqual(doc["channels"]["dynamic_mask"], "R8_UNORM(9)")
            self.assertTrue(doc["timing"]["engine_time_monotonicity"]["ok"])
            self.assertIn("ui_layer", doc)
            self.assertEqual(
                doc["ui_layer"]["measured"]["counts"]["opaque_exact"],
                doc["ui_layer"]["measured"]["counts"]["opaque"],
            )
            self.assertIn("1 字节/像素", doc["render"]["raw_layout"])

            # Verify release_images.display renders all 6 channels cleanly from raw
            pics = release_images.pictures(doc["frames"][0], {jid: job_dir})
            self.assertEqual(pics["64x32"]["dynamic_mask"].size, (64, 32))
            self.assertEqual(pics["64x32"]["ui_layer"].size, (64, 32))

            # Materialize frame directories matching platform download layout, then export_compact + delivery_audit
            raw_dl = root / "dl_raw"
            for fr in doc["frames"]:
                fdir = raw_dl / f"{jid[:8]}-{fr['frame']}"
                fmeta = {k: v for k, v in fr.items() if k != "tiers"}
                fmeta["tiers"] = {}
                for tier, members in fr["tiers"].items():
                    fmeta["tiers"][tier] = {}
                    for ch, art in members.items():
                        _, _, rel = art["path"].split(":", 2)
                        dst = fdir / tier / f"{ch}.raw"
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes((job_dir / rel).read_bytes())
                        item = dict(art)
                        item["file"] = f"{tier}/{ch}.raw"
                        fmeta["tiers"][tier][ch] = item
                (fdir / "frame.json").write_text(json.dumps(fmeta), encoding="utf-8")

            # Verify read_frame decodes raw dynamic_mask as (H, W) uint8
            loaded_raw = read_frame.load_frame(raw_dl / f"{jid[:8]}-2000", check=True)
            self.assertEqual(loaded_raw["64x32"]["dynamic_mask"].shape, (32, 64))
            self.assertEqual(loaded_raw["64x32"]["dynamic_mask"].dtype, np.uint8)
            self.assertEqual(int(loaded_raw["64x32"]["dynamic_mask"].max()), 7)

            if export_compact.OpenEXR is not None:
                compact_out = root / "compact_out"
                rc = export_compact.main([str(raw_dl), "--out", str(compact_out), "--workers", "1"])
                self.assertEqual(rc, 0)

                readme_txt = (compact_out / "README.md").read_text(encoding="utf-8")
                self.assertIn("dynamic_mask.png", readme_txt)
                self.assertIn("ui_layer.png", readme_txt)

                # Verify bit-exact roundtrip via read_frame on exported compact frame
                loaded_cmp = read_frame.load_frame(compact_out / f"{jid[:8]}-2000", check=True)
                self.assertTrue(np.array_equal(loaded_raw["64x32"]["dynamic_mask"], loaded_cmp["64x32"]["dynamic_mask"]))
                with Image.open(compact_out / f"{jid[:8]}-2000" / "64x32" / "tonemapped.png") as im:
                    self.assertEqual(im.mode, "RGB")
                with Image.open(compact_out / f"{jid[:8]}-2000" / "64x32" / "dynamic_mask.png") as im:
                    self.assertEqual(im.mode, "L")
                with Image.open(compact_out / f"{jid[:8]}-2000" / "64x32" / "ui_layer.png") as im:
                    self.assertEqual(im.mode, "RGBA")

                # Verify delivery_audit PASS on compact 6-channel Roco dataset
                audit_res = delivery_audit.run_audit(
                    [str(compact_out)],
                    workers=1,
                    cfg_overrides={"min_abs_native_ratio": 0.5},
                )
                self.assertEqual(audit_res["verdict"], "PASS", audit_res)
                self.assertEqual(audit_res["gates"]["png_channel_blackscreen"]["status"], "PASS")
                self.assertEqual(audit_res["gates"]["time_proj_consistency"]["status"], "PASS")
                self.assertEqual(audit_res["gates"]["camera_reproj_vs_mv"]["status"], "SKIP")
                self.assertEqual(audit_res["gates"]["first_frame_sharpness"]["status"], "PASS")

    def test_capture_run_ui_meta_infers_from_attachment_roles(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "roco_replay_ui_meta"
            run = capture_run.CaptureRun.open(
                run_dir=run_dir,
                prefix="roco_replay",
                script="roco_replay.py",
                package=roco_replay.PACKAGE,
                device_parent="/data/data/com.tencent.nrc/files",
                device_prefix="rb",
                allow_empty_dir=True,
                metadata={"scene": "波罗斯之家", "heights": [16], "sig": roco_replay.DEFAULT_SIG, "ui": True},
            )
            seg = run.reserve_segment_dir("seg_1")
            tone = _make_tonemapped_a0(32, 16)
            ui, _ = _make_ui_pair(tone, 32, 16)
            p_t = seg / "f0000001001_replay_t_a0_32x16.raw"
            p_u = seg / "f0000001001_replay_u_a0_32x16.raw"
            p_r = seg / "replay.json"
            p_t.write_bytes(tone)
            p_u.write_bytes(ui)
            p_r.write_text(json.dumps({"frame": 1001, "fence_ok": True, "files": [p_t.name, p_u.name]}))
            ev = run.record_frame(1001, segment="seg_1", replay_path=p_r, raw_paths=[p_t, p_u])
            run.finalize(ok=True)
            report = {
                "run_id": run.run_id,
                "package": roco_replay.PACKAGE,
                "sig": roco_replay.DEFAULT_SIG,
                "heights": [16],
                "scene": "波罗斯之家",
                "attachment_roles": {"t0": "tonemapped", "u0": "ui"},
                "restored": True,
                "frames": [{"frame": 1001, "files": ev}],
            }
            run.write_report(report)
            run.close()

            # Passes when attachment_roles includes "ui" even without explicit top-level report["ui"]
            loaded = capture_run.load_verified_run(run_dir)
            self.assertIsNotNone(loaded)

            # Fails closed when neither report["ui"] nor attachment_roles declares "ui"
            bad_report = dict(report, attachment_roles={"t0": "tonemapped"})
            with self.assertRaises(capture_run.CaptureRunError):
                capture_run.load_verified_run(run_dir, report=bad_report)

    def test_roco_replay_opt_in_cam_delta_pair_and_replace(self):
        pair_args = SimpleNamespace(
            ui=False, ui_layer=False, dynamic_mask=True, camera_pose=True,
            cam_delta="0.15,0,0,0,pair;-0.15,0,0,0,pair",
        )
        self.assertEqual(
            roco_replay._parse_cam_delta_specs(pair_args.cam_delta),
            ["0.15,0,0,0,pair", "-0.15,0,0,0,pair"],
        )
        roles = roco_replay._active_attachment_roles(pair_args)
        self.assertEqual(
            roles,
            {
                "t0": "tonemapped", "l0": "lit_hdr", "g3": "depth", "s0": "dynamic_mask",
                "p0": "right_tonemapped", "k0": "right_lit_hdr", "q3": "right_depth", "z0": "right_dynamic_mask",
            },
        )
        self.assertEqual(roco_replay._opt_in_knobs(pair_args)["gles_replay_cam_delta"], "0.15,0,0,0,pair")
        self.assertEqual(
            roco_replay.parse_raw_full("f0000001306_replay_z_a0_32x16.raw"),
            (1306, "z0", "right_dynamic_mask", 32, 16),
        )
        self.assertEqual(
            roco_replay.parse_raw_full("f0000001306_replay_p_a0_32x16.raw"),
            (1306, "p0", "right_tonemapped", 32, 16),
        )

        # replace mode must NOT add extra pair attachment roles
        repl_args = SimpleNamespace(
            ui=False, ui_layer=False, dynamic_mask=True, camera_pose=True,
            cam_delta="0.15,0,0,0,replace",
        )
        self.assertEqual(
            roco_replay._active_attachment_roles(repl_args),
            {"t0": "tonemapped", "l0": "lit_hdr", "g3": "depth", "s0": "dynamic_mask"},
        )

        # force-samples opt-in knob (0=native/omitted, 1/2/4 explicit override)
        a0 = SimpleNamespace(ui=False, ui_layer=False, dynamic_mask=False, camera_pose=False, cam_delta=None, force_samples=0)
        self.assertEqual(roco_replay._opt_in_knobs(a0), {})
        a1 = SimpleNamespace(ui=False, ui_layer=False, dynamic_mask=False, camera_pose=False, cam_delta=None, force_samples=1)
        self.assertEqual(roco_replay._opt_in_knobs(a1), {"gles_replay_force_samples": "1"})
        a2 = SimpleNamespace(ui=False, ui_layer=False, dynamic_mask=False, camera_pose=False, cam_delta=None, force_samples=2)
        self.assertEqual(roco_replay._opt_in_knobs(a2), {"gles_replay_force_samples": "2"})

        # mixing pair and replace modes in a single run must fail closed
        with self.assertRaises(ValueError):
            roco_replay._parse_cam_delta_specs("0.15,0,0,0,pair;0.15,0,0,0,replace")
        with self.assertRaises(ValueError):
            roco_replay._active_attachment_roles(SimpleNamespace(
                ui=False, ui_layer=False, dynamic_mask=False, camera_pose=False,
                cam_delta="0.15,0,0,0;0.15,0,0,0,replace",
            ))

        # Validate segment with paired p0/k0/q3/z0 files (including all-zero static mask + burst scalar grid checks)
        with tempfile.TemporaryDirectory() as td:
            seg = Path(td)
            files = []
            grids_by_tier = {}
            for w, h in ((32, 16), (64, 32)):
                tone = _make_tonemapped_a0(w, h)
                hdr = _make_lit_hdr(w, h)
                dep = _make_depth(w, h)
                msk = _make_dynamic_mask(w, h)
                zero_msk = bytes(w * h)
                for code, payload in (
                    ("t_a0", tone), ("l_a0", hdr), ("g_a3", dep), ("s_a0", msk),
                    ("p_a0", tone), ("k_a0", hdr), ("q_a3", dep), ("z_a0", zero_msk),
                ):
                    fname = f"f0000001306_replay_{code}_{w}x{h}.raw"
                    p = seg / fname
                    p.write_bytes(payload)
                    files.append(fname)
                    ch, rw, rh = roco_replay.parse_raw_meta(fname)
                    grids_by_tier[(rh, ch)] = roco_replay.preview_grid(p, rw, rh, ch)
            (seg / "replay.json").write_text(json.dumps({"frame": 1306, "fence_ok": True, "files": files}))
            (seg / "replay_summary.json").write_text(json.dumps({"gl_errors": 0}))
            entry = roco_replay.validate_segment(
                "seg_1", seg, (16, 32), False,
                acquired_files={"replay.json", "replay_summary.json", *files},
                required_channels=tuple(roles.values()),
            )
            self.assertEqual(entry["checks"]["f0000001306_replay_z_a0_64x32.raw"]["bytes"], 64 * 32)
            self.assertEqual(
                entry["best_grid_offset_xy"]["32_right_depth"],
                entry["best_grid_offset_xy"]["32_depth"],
            )
            self.assertEqual(entry["best_grid_offset_xy"]["32_right_dynamic_mask"], [0, 0])

            # Mirror burst-loop checks: constant mask exempted, right_depth peak=1.0, scalar grid offset no IndexError
            for ch in ("right_depth", "right_dynamic_mask"):
                ref = grids_by_tier[(16, ch)]
                obs = grids_by_tier[(32, ch)]
                self.assertIn(ch, roco_replay.SCALAR_GRID_CHANNELS)
                if ch == "right_dynamic_mask":
                    self.assertEqual(min(obs), max(obs))
                    self.assertIn(ch, roco_replay.ALLOW_CONST_CHANNELS)
                got_off = list(roco_replay.best_grid_offset(ref, obs, depth=(ch in roco_replay.SCALAR_GRID_CHANNELS)))
                self.assertEqual(got_off, entry["best_grid_offset_xy"][f"32_{ch}"])

    def test_roco_cam_delta_pair_release_manifest_and_export_compact(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jid = "b2c3d4e5f601"
            job_dir = root / jid
            run_dir = job_dir / "roco_delta_test"
            seg_dir = run_dir / "seg_1"
            seg_dir.mkdir(parents=True)

            tiers_wh = ((32, 16), (64, 32))
            roles = {
                "t0": "tonemapped",
                "l0": "lit_hdr",
                "g3": "depth",
                "s0": "dynamic_mask",
                "p0": "right_tonemapped",
                "k0": "right_lit_hdr",
                "q3": "right_depth",
                "z0": "right_dynamic_mask",
            }
            fnum = 1306
            files = []
            file_ev = {}
            for w, h in tiers_wh:
                tone = _make_tonemapped_a0(w, h, seed=1)
                rtone = _make_tonemapped_a0(w, h, seed=2)
                hdr = _make_lit_hdr(w, h)
                dep = _make_depth(w, h)
                msk = _make_dynamic_mask(w, h)
                for code, payload in (
                    ("t_a0", tone), ("l_a0", hdr), ("g_a3", dep), ("s_a0", msk),
                    ("p_a0", rtone), ("k_a0", hdr), ("q_a3", dep), ("z_a0", msk),
                ):
                    fname = f"f{fnum:010d}_replay_{code}_{w}x{h}.raw"
                    (seg_dir / fname).write_bytes(payload)
                    files.append(fname)
                    file_ev[fname] = {"bytes": len(payload), "sha256": _sha(payload)}

            cam = _ue4_cam_meta(64, 32, 0)
            manifest_doc = {
                "frame": fnum,
                "fence_ok": True,
                "row_order": "top_first",
                "gl_errors": 0,
                "files": files,
                **cam,
                "cam_delta": {
                    "mode": "pair",
                    "applied": True,
                    "dx": 0.15,
                    "dy": 0.0,
                    "dz": 0.0,
                    "yaw_deg": 0.0,
                    "pitch_deg": 0.0,
                    "perturbed_view": cam["camera_view"],
                    "perturbed_proj": cam["camera_proj"],
                    "perturbed_vp": cam["camera_vp"],
                    "perturbed_pos": [cam["camera_pos"][0] + 0.15, cam["camera_pos"][1], cam["camera_pos"][2]],
                },
            }
            (seg_dir / "replay.json").write_text(json.dumps(manifest_doc), encoding="utf-8")
            (seg_dir / "replay_summary.json").write_text(json.dumps({"gl_errors": 0}), encoding="utf-8")
            report_doc = {
                "package": roco_replay.PACKAGE,
                "sig": roco_replay.DEFAULT_SIG,
                "api": "gles",
                "samples": 4,
                "row_order": "top_first",
                "attachment_roles": roles,
                "cam_delta": "0.15,0,0,0,pair",
                "heights": [16, 32],
                "height_tiers": [16, 32],
                "scene": "波罗斯广场",
                "restored": True,
                "frames": [{"segment": "seg_1", "frame": fnum, "files": file_ev}],
            }
            (run_dir / "report.json").write_text(json.dumps(report_doc), encoding="utf-8")

            tpl_path = root / "template.json"
            tpl_path.write_text(json.dumps({
                "dataset": {"name": "roco-delta-sample", "version": "1"},
                "labels": {"game_id": roco_replay.PACKAGE},
                "limitations": [],
            }))
            out_manifest = root / "release" / "dataset-manifest.json"
            release_manifest.make_manifest(SimpleNamespace(
                template=tpl_path,
                job=[str(job_dir)],
                run_ids=None,
                scene=None,
                include_rejected=False,
                workers=1,
                exclude=None,
                dedupe=None,
                render_description="UE4 GLES stereo cam_delta sample",
                max_gap_s=1.0,
                keep_composited_ui=True,
                out=out_manifest,
            ))

            doc = json.loads(out_manifest.read_text(encoding="utf-8"))
            self.assertEqual(len(doc["frames"]), 1)
            self.assertEqual(set(doc["channels"]), set(roles.values()))
            self.assertEqual(doc["channels"]["right_dynamic_mask"], "R8_UNORM(9)")
            self.assertIn("right_dynamic_mask", doc["render"]["raw_layout"])
            fr0 = doc["frames"][0]
            self.assertTrue(fr0["cam_delta"]["applied"])
            self.assertEqual(fr0["cam_delta"]["dx"], 0.15)
            self.assertEqual(fr0["tiers"]["64x32"]["right_dynamic_mask"]["row_order"], "top_first")

            pics = release_images.pictures(fr0, {jid: job_dir})
            self.assertEqual(pics["64x32"]["right_tonemapped"].size, (64, 32))
            self.assertEqual(pics["64x32"]["right_dynamic_mask"].size, (64, 32))

            raw_dl = root / "dl_raw"
            fdir = raw_dl / f"{jid[:8]}-{fnum}"
            fmeta = {k: v for k, v in fr0.items() if k != "tiers"}
            fmeta["tiers"] = {}
            for tier, members in fr0["tiers"].items():
                fmeta["tiers"][tier] = {}
                for ch, art in members.items():
                    _, _, rel = art["path"].split(":", 2)
                    dst = fdir / tier / f"{ch}.raw"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes((job_dir / rel).read_bytes())
                    item = dict(art)
                    item["file"] = f"{tier}/{ch}.raw"
                    fmeta["tiers"][tier][ch] = item
            (fdir / "frame.json").write_text(json.dumps(fmeta), encoding="utf-8")

            loaded_raw = read_frame.load_frame(fdir, check=True)
            self.assertEqual(loaded_raw["64x32"]["right_dynamic_mask"].shape, (32, 64))
            self.assertEqual(loaded_raw["64x32"]["right_dynamic_mask"].dtype, np.uint8)

            if export_compact.OpenEXR is not None:
                compact_out = root / "compact_out"
                rc = export_compact.main([str(raw_dl), "--out", str(compact_out), "--workers", "1"])
                self.assertEqual(rc, 0)
                loaded_cmp = read_frame.load_frame(compact_out / f"{jid[:8]}-{fnum}", check=True)
                self.assertTrue(np.array_equal(loaded_raw["64x32"]["right_dynamic_mask"], loaded_cmp["64x32"]["right_dynamic_mask"]))
                with Image.open(compact_out / f"{jid[:8]}-{fnum}" / "64x32" / "right_tonemapped.png") as im:
                    self.assertEqual(im.mode, "RGB")
                with Image.open(compact_out / f"{jid[:8]}-{fnum}" / "64x32" / "right_dynamic_mask.png") as im:
                    self.assertEqual(im.mode, "L")
                readme_txt = (compact_out / "README.md").read_text(encoding="utf-8")
                self.assertIn("right_dynamic_mask.png", readme_txt)


if __name__ == "__main__":
    unittest.main()
