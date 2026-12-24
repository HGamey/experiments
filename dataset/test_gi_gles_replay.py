"""Unit and FakeDevice end-to-end tests for dataset/gi_gles_replay.py and GLES Genshin release_manifest."""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import re
import shlex
import threading
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import capture_run  # noqa: E402
import export_compact  # noqa: E402
import gi_gles_replay as mod  # noqa: E402
import read_frame  # noqa: E402
import release_manifest  # noqa: E402
import roco_replay  # noqa: E402
from fake_device import FakeDevice  # noqa: E402


VALID_PREFS_XML = (
    '<?xml version="1.0" encoding="utf-8"?>'
    "<map>"
    '<int name="Screenmanager Resolution Height" value="860" />'
    '<string name="GENERAL_DATA">'
    "%7B%22globalPerfData%22%3A%22%7B%5C%22saveItems%5C%22%3A%5B%7B%5C%22entryType%5C%22%3A11%2C%5C%22index%5C%22%3A0%7D%5D%7D%22%7D"
    "</string>"
    "</map>"
)


def _make_raw(w, h, channel, seed=1):
    buf = bytearray(w * h * 4)
    for y in range(h):
        for x in range(w):
            off = (y * w + x) * 4
            if channel == "depth":
                # Standard-Z GLES depth in [0.90, 0.99]
                val = int((0.90 + 0.08 * ((x + y + seed) % 17) / 16.0) * 16777215)
                struct.pack_into("<I", buf, off, val & 0xFFFFFF)
            elif channel == "motion_vectors":
                # A2R10G10B10_UNORM around zero point 509
                r = 509 + ((seed + x) % 5)
                g = 509 - ((seed + y) % 3)
                b = 0
                word = ((r & 1023) << 20) | ((g & 1023) << 10) | (b & 1023)
                struct.pack_into("<I", buf, off, word)
            elif channel == "lit_hdr":
                struct.pack_into("<I", buf, off, (100 + ((x + y) & 0xFF)) | ((120 + (y & 0xFF)) << 11) | (60 << 22))
            else:
                buf[off] = (30 + x * 7 + seed * 3) & 0xFF
                buf[off + 1] = (60 + y * 9 + seed * 5) & 0xFF
                buf[off + 2] = (90 + (x + y) * 5) & 0xFF
                buf[off + 3] = 4 if channel == "material" else 255
    return bytes(buf)


def _build_device_burst_files(frames, tiers, roles):
    """Build synthetic device burst files (summary.json, index.csv, manifests, raw files)."""
    files = {}
    idx_rows = []
    t0 = 1_000_000_000
    wall0 = 1_797_600_000_000_000_000
    total_raw_bytes = 0
    for seq, fnum in enumerate(frames):
        t_ns = t0 + seq * 16_666_667
        dt_ns = 16_666_667
        raw_names = []
        for w, h in tiers:
            for rkey, ch in roles.items():
                sc, ai = rkey[0], rkey[1]
                fname = f"f{fnum:010d}_replay_{sc}_a{ai}_{w}x{h}.raw"
                raw = _make_raw(w, h, ch, seed=fnum)
                files[fname] = raw
                raw_names.append(fname)
                total_raw_bytes += len(raw)
        mname = f"f{fnum:010d}.replay.json"
        files[mname] = json.dumps({
            "frame": fnum,
            "present_ns": t_ns,
            "interval_ns": dt_ns,
            "wall_ns": wall0 + seq * dt_ns,
            "fence_ok": True,
            "native_size": [1920, 860],
            "row_order": "bottom_first",
            "gl_errors": 0,
            "files": raw_names,
        }).encode("utf-8")
        idx_rows.append([seq, fnum, t_ns, dt_ns, 0, mname, 1000])

    sio = io.StringIO()
    wcsv = csv.writer(sio)
    wcsv.writerow(["seq", "frame", "t_ns", "dt_ns", "gap_before", "file", "write_us"])
    wcsv.writerows(idx_rows)
    files["index.csv"] = sio.getvalue().encode("utf-8")
    files["summary.json"] = json.dumps({
        "schema": "gles_refknobs/burst_summary@1",
        "tag": "burst",
        "mode": "deferred_rec_replay_gbuf_light_mv_post_tone",
        "burst_requested": len(frames),
        "first_frame": frames[0],
        "last_frame": frames[-1],
        "replay_frames_written": len(frames),
        "replay_bytes_written": total_raw_bytes,
        "peak_frames_inflight": 1,
        "gl_errors": 0,
        "preexisting_gl_errors": 0,
        "native_size": [1920, 860],
        "err": "",
    }).encode("utf-8")
    return files


class _FakeSession:
    def __init__(self):
        self.rc = None

    def poll(self):
        return self.rc

    def send_signal(self, _sig):
        self.rc = 0

    def wait(self, timeout=None):
        return 0


class GiGlesReplayUnitTests(unittest.TestCase):
    def test_parse_heights_and_channels(self):
        self.assertEqual(mod.parse_heights("1440,540,720,1080,540"), (540, 720, 1080, 1440))
        with self.assertRaises(ValueError):
            mod.parse_heights("")
        with self.assertRaises(ValueError):
            mod.parse_heights("32")

        names, roles, fmts = mod.parse_channels("default")
        self.assertEqual(names, mod.DEFAULT_CHANNELS)
        self.assertEqual(roles["v0"], "motion_vectors")
        self.assertEqual(roles["g3"], "depth")
        self.assertEqual(fmts["motion_vectors"], "A2R10G10B10_UNORM")

        all_names, all_roles, _ = mod.parse_channels("all")
        self.assertIn("hdr", all_names)
        self.assertEqual(all_roles["l0"], "lit_hdr")

        light_names, _, _ = mod.parse_channels("tone,light,depth")
        self.assertEqual(light_names, ("tone", "hdr", "depth"))

        ui_names, ui_roles, ui_fmts = mod.parse_channels("tone,depth,ui,uimatte")
        self.assertEqual(ui_names, ("tone", "depth", "ui", "ui_layer"))
        self.assertEqual(ui_roles["u0"], "ui")
        self.assertEqual(ui_roles["h0"], "ui_layer")
        self.assertEqual(ui_fmts["ui_layer"], "R8G8B8A8_UNORM")
        # Default and 'all' keep ui/ui_layer opt-in
        self.assertNotIn("ui", all_names)
        self.assertNotIn("ui_layer", all_names)

        with self.assertRaises(ValueError):
            mod.parse_channels("depth,mv")
        with self.assertRaises(ValueError):
            mod.parse_channels("tone,bogus")

    def test_parse_raw_name(self):
        self.assertEqual(
            mod.parse_raw_name("f0000002046_replay_v_a0_1206x540.raw"),
            (2046, "v0", "motion_vectors", 1206, 540),
        )
        self.assertEqual(
            mod.parse_raw_name("f0000002046_replay_g_a3_3216x1440.raw"),
            (2046, "g3", "depth", 3216, 1440),
        )
        self.assertEqual(
            mod.parse_raw_name("f0000002046_replay_u_a0_3216x1440.raw"),
            (2046, "u0", "ui", 3216, 1440),
        )
        self.assertEqual(
            mod.parse_raw_name("f0000002046_replay_h_a0_3216x1440.raw"),
            (2046, "h0", "ui_layer", 3216, 1440),
        )
        with self.assertRaises(ValueError):
            mod.parse_raw_name("f0000002046_replay_m_a0_1206x540.raw")
        with self.assertRaises(ValueError):
            mod.parse_raw_name("f0000002046_replay_t_a0_0x540.raw")

    def test_validate_native_compare(self):
        good = {
            "gl_errors": 0,
            "compare": {k: {"byte_identical": True, "diff_bytes": 0} for k in mod.REQUIRED_COMPARE_KEYS},
        }
        ok, err = mod.validate_native_compare(good)
        self.assertTrue(ok)
        self.assertIsNone(err)

        ok, err = mod.validate_native_compare(dict(good, gl_errors=1))
        self.assertFalse(ok)
        self.assertIn("gl_errors=1", err)

        bad_stage = {
            "gl_errors": 0,
            "compare": {k: {"byte_identical": (k != "gi_gbuf_depth")} for k in mod.REQUIRED_COMPARE_KEYS},
        }
        ok, err = mod.validate_native_compare(bad_stage)
        self.assertFalse(ok)
        self.assertIn("gi_gbuf_depth", err)

    def test_parse_screen_height_pref(self):
        self.assertEqual(mod.parse_screen_height_pref(VALID_PREFS_XML), 860)
        self.assertIsNone(mod.parse_screen_height_pref("<map/>"))

    def test_preview_grid_and_offset(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "f0000000001_replay_t_a0_64x32.raw"
            p.write_bytes(_make_raw(64, 32, "tonemapped", seed=3))
            g = mod.sample_preview_grid(p, 64, 32, "tonemapped")
            self.assertEqual(len(g), 32 * 16)
            self.assertGreater(max(g), min(g))
            self.assertEqual(mod.grid_rmse(g, g, "tonemapped"), 0.0)
            self.assertEqual(mod.best_grid_offset(g, g), [0, 0])

    def test_restore_device_clean_fail_closed(self):
        # pm path empty -> fail-closed (ok=False, so_left="pm_path_empty")
        def fake_adb_empty_pm(_serial, _sub, cmd, **_kw):
            if cmd.startswith("pm path"):
                return ""
            if cmd == "getprop":
                return ""
            if cmd.startswith("settings get"):
                return "null"
            return ""

        with patch.object(roco_replay, "adb", side_effect=fake_adb_empty_pm), \
                patch.object(mod, "root_sh", return_value=""), \
                patch("time.sleep"):
            res = mod.restore_device_clean("SER")
        self.assertFalse(res["ok"])
        self.assertEqual(res["so_left"], "pm_path_empty")

        # ls without sentinel -> fail-closed (ok=False, so_left="ls_incomplete")
        def fake_adb_ok_pm(_serial, _sub, cmd, **_kw):
            if cmd.startswith("pm path"):
                return "package:/data/app/com.miHoYo.Yuanshen/base.apk"
            if cmd == "getprop":
                return ""
            if cmd.startswith("settings get"):
                return "null"
            return ""

        with patch.object(roco_replay, "adb", side_effect=fake_adb_ok_pm), \
                patch.object(mod, "root_sh", return_value="libunity.so\n"), \
                patch("time.sleep"):
            res2 = mod.restore_device_clean("SER")
        self.assertFalse(res2["ok"])
        self.assertEqual(res2["so_left"], "ls_incomplete")

        # residual refknobs .so -> fail-closed
        with patch.object(roco_replay, "adb", side_effect=fake_adb_ok_pm), \
                patch.object(mod, "root_sh", return_value="libGLES_layer_refknobs.so\n__GI_GLES_LS_OK__\n"), \
                patch("time.sleep"):
            res3 = mod.restore_device_clean("SER")
        self.assertFalse(res3["ok"])
        self.assertIn("refknobs", res3["so_left"])

    def test_release_manifest_depth_convention_and_export_compact(self):
        """Verify depth_convention=standard_z_gles propagates through release_manifest and export_compact."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "a1b2c3d4e5f6"
            root.mkdir()
            names, roles, fmts = mod.parse_channels("default")
            tiers = [(32, 16), (64, 32)]
            heights = [16, 32]
            run = capture_run.CaptureRun.open(
                out_root=root,
                prefix="gi_gles",
                script="gi_gles_replay.py",
                package=mod.PACKAGE,
                device_parent="/storage/emulated/0/Android/data/com.miHoYo.Yuanshen/files",
                device_prefix="gg",
                allow_empty_dir=False,
                metadata={"heights": heights, "channels": list(names)},
            )
            local = run.reserve_segment_dir("burst")
            burst_files = _build_device_burst_files((100, 101), tiers, roles)
            for fname, data in burst_files.items():
                (local / fname).write_bytes(data)
            frames_meta = []
            for fnum in (100, 101):
                mpath = local / f"f{fnum:010d}.replay.json"
                mdata = json.loads(mpath.read_text(encoding="utf-8"))
                digests = run.record_frame(
                    fnum,
                    segment="burst",
                    replay_path=mpath,
                    raw_paths=[local / n for n in sorted(mdata["files"])],
                )
                frames_meta.append({
                    "frame": fnum,
                    "present_ns": mdata["present_ns"],
                    "interval_ns": mdata["interval_ns"],
                    "files": digests,
                })
            run.set_clock(local / "index.csv")
            run.finalize(ok=True)
            run.write_report({
                "package": mod.PACKAGE,
                "scene": "hm43-grass-pan",
                "height_tiers": heights,
                "channels": list(names),
                "attachment_roles": roles,
                "channel_formats": fmts,
                "row_order": "bottom_first",
                "samples": 1,
                "pass_signature": mod.DEFAULT_SIG,
                "depth_convention": "standard_z_gles",
                "source_size": [1920, 860],
                "burst": {"requested": 2, "captured": 2, "first_frame": 100, "last_frame": 101},
                "frames": frames_meta,
                "restored": True,
                "error": None,
            })
            run.close()

            tpl = {
                "dataset": {"name": "gi-hm43-test", "version": "1.0.0"},
                "title": "HM4.3 Test",
                "description": "test",
                "labels": {"game_id": mod.PACKAGE},
                "channels": list(roles.values()),
            }
            tpl_path = Path(td) / "tpl.json"
            tpl_path.write_text(json.dumps(tpl), encoding="utf-8")
            args = argparse.Namespace(
                job=[str(root)],
                run_ids=None,
                scene=None,
                template=tpl_path,
                out=Path(td) / "dataset-manifest.json",
                render_description=None,
                dedupe=None,
                exclude=None,
                include_rejected=False,
                keep_composited_ui=False,
                max_gap_s=2.0,
                workers=1,
            )
            release_manifest.make_manifest(args)
            manifest = json.loads(args.out.read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["frames"]), 2)
            self.assertEqual(manifest["render"]["depth_convention"], "standard_z_gles")
            self.assertIn("eglSwapBuffers", manifest["timing"]["present_ns"])
            self.assertIn(release_manifest.STANDARD_Z_LIMITATION, manifest["limitations"])

            t32 = manifest["frames"][0]["tiers"]["32x16"]
            self.assertEqual(t32["depth"]["depth_convention"], "standard_z_gles")
            self.assertIn("Standard-Z", t32["depth"]["encoding"])
            self.assertIn("encoding", t32["normal"])
            self.assertIn("encoding", t32["material"])
            for ch in roles.values():
                self.assertNotIn("row_order", t32[ch])

            # Verify read_frame.decode and export_compact.depth / readme agree on standard-Z
            for ch, item in t32.items():
                rel = item["path"].split(":", 2)[2]
                raw_bytes = (root / rel).read_bytes()
                arr = read_frame.decode(ch, item, raw_bytes)
                self.assertEqual(arr.shape[:2], (16, 32))
                if ch == "depth":
                    item_with_file = dict(item, file="32x16/depth.raw")
                    _, _, (_, meaning) = export_compact.depth(item_with_file, raw_bytes)
                    self.assertIn("standard-Z", meaning)
                    self.assertNotIn("reverse-Z", meaning)
            rd = export_compact.readme(set(roles.values()), depth_convention="standard_z_gles")
            self.assertIn("standard-Z", rd)
            self.assertNotIn("reverse-Z", rd)

            # Fail-closed: restored=False refused
            rep_path = next(root.glob("gi_gles_*/report.json"))
            bad_rep = json.loads(rep_path.read_text(encoding="utf-8"))
            bad_rep["restored"] = False
            rep_path.write_text(json.dumps(bad_rep), encoding="utf-8")
            with self.assertRaises(ValueError):
                release_manifest.make_manifest(args)


class GiGlesMainEndToEndTests(unittest.TestCase):
    """End-to-end tests invoking gi_gles_replay.main() over FakeDevice (TEAM.md merge rule #3)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dev = FakeDevice(self.root / "fake")
        self.base_dev = f"/storage/emulated/0/Android/data/{mod.PACKAGE}/files/gg_fixed"
        self.burst_dev = f"{self.base_dev}/burst"
        self.dev.alias(
            rf"/storage/emulated/0/Android/data/{re.escape(mod.PACKAGE)}/files/gg_[A-Za-z0-9._-]+",
            self.base_dev,
        )
        self.dev.add_file(
            f"/data/data/{mod.PACKAGE}/shared_prefs/{mod.PACKAGE}.v2.playerprefs.xml",
            VALID_PREFS_XML,
        )
        # Provide APK lib/arm64 directory and clean shell tools (pm, settings, dumpsys) on FakeDevice PATH
        self.dev.add_file(f"/data/app/{mod.PACKAGE}/lib/arm64/libunity.so", b"elf")
        fake_bin = self.root / "fake" / "bin"
        fake_bin.mkdir(parents=True, exist_ok=True)
        for name, body in {
            "pm": f"#!/bin/sh\necho 'package:/data/app/{mod.PACKAGE}/base.apk'\n",
            "settings": "#!/bin/sh\nif [ \"$1\" = get ]; then echo null; fi\nexit 0\n",
            "dumpsys": "#!/bin/sh\necho '  temperature: 310'\n",
        }.items():
            p = fake_bin / name
            p.write_text(body, encoding="utf-8")
            p.chmod(0o755)
        self.jid = self.root / "c1d2e3f4a5b6"
        self.jid.mkdir()
        self.tpl_path = self.root / "tpl.json"
        self.tpl_path.write_text(
            json.dumps({
                "dataset": {"name": "gi-hm43-e2e", "version": "1.0.0"},
                "title": "HM4.3 E2E",
                "description": "e2e",
                "labels": {"game_id": mod.PACKAGE},
            }),
            encoding="utf-8",
        )

    def _arm_game_burst(self, frames):
        _, roles, _ = mod.parse_channels("default")
        tiers = [(32, 64), (64, 128)]
        files = _build_device_burst_files(frames, tiers, roles)
        self.dev.on_command(
            r"setprop debug\.knobs\.gles_replay_go burst",
            {f"{self.burst_dev}/{name}": data for name, data in files.items()},
        )
        return {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}

    def _run_main(self, extra_args=(), *, battery_end_exc=False):
        real_popen = subprocess.Popen
        real_adb = roco_replay.adb
        state = {"stopped": False}

        def popen(argv, *a, **kw):
            if len(argv) >= 3 and list(argv[1:3]) == ["gray-layer", "session"]:
                state["stopped"] = False
                return _FakeSession()
            return real_popen(argv, *a, **kw)

        def wrapped_adb(serial, *args, **kw):
            if len(args) >= 2 and args[0] == "shell":
                cmd = args[1]
                if f"am force-stop {mod.PACKAGE}" in cmd:
                    state["stopped"] = True
                elif cmd.startswith(f"pidof {mod.PACKAGE}"):
                    return "" if state["stopped"] else "33333"
            return real_adb(serial, *args, **kw)

        temp_calls = {"n": 0}
        orig_temp = mod.battery_temp_c

        def flaky_temp(serial):
            temp_calls["n"] += 1
            if battery_end_exc and temp_calls["n"] >= 2:
                raise RuntimeError("adb disconnected")
            return orig_temp(serial)

        argv = [
            "--serial", "FAKE_SER",
            "--out", str(self.jid),
            "--so", "/fake/libGLES_layer_refknobs.so",
            "--heights", "64,128",
            "--burst", "2",
            "--motion", "static",
            "--no-compare-native",
            "--settle", "0",
            *extra_args,
        ]
        with self.dev.active(timeout_clamp=15), \
                patch.object(subprocess, "Popen", side_effect=popen), \
                patch.object(roco_replay, "adb", side_effect=wrapped_adb), \
                patch.object(mod, "pf_json", return_value=(0, {"phase": "ready", "session_id": "s1"})), \
                patch.object(mod, "screencap_rgb", return_value=object()), \
                patch.object(mod, "in_world", return_value=True), \
                patch.object(mod, "battery_temp_c", side_effect=flaky_temp), \
                patch("time.sleep"), \
                patch.dict(os.environ, {"PF_LOCK_FDS": "3"}), \
                contextlib.redirect_stdout(io.StringIO()):
            return mod.main(argv)

    def test_consecutive_two_captures_into_same_out_publish_only_second(self):
        # Run #1: frames 1000..1001
        exp1 = self._arm_game_burst((1000, 1001))
        rc1 = self._run_main()
        self.assertEqual(rc1, 0)
        self.assertEqual(self.dev.snapshot(self.burst_dev), {})

        run_dirs_1 = sorted(self.jid.glob("gi_gles_*"))
        self.assertEqual(len(run_dirs_1), 1)
        run1_dir = run_dirs_1[0]
        rep1 = json.loads((run1_dir / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(rep1["restored"], True)
        self.assertEqual([f["frame"] for f in rep1["frames"]], [1000, 1001])
        run1_snap = {p.name: p.read_bytes() for p in (run1_dir / "burst").iterdir()}
        self.assertTrue(all(hashlib.sha256(run1_snap[n]).hexdigest() == d for n, d in exp1.items()))

        # Run #2 into the EXACT same --out directory: frames 2000..2001
        self.dev.clear_triggers()
        exp2 = self._arm_game_burst((2000, 2001))
        rc2 = self._run_main()
        self.assertEqual(rc2, 0)
        self.assertEqual(self.dev.snapshot(self.burst_dev), {})

        run_dirs_2 = sorted(self.jid.glob("gi_gles_*"))
        self.assertEqual(len(run_dirs_2), 2)
        run2_dir = next(d for d in run_dirs_2 if d != run1_dir)
        rep2 = json.loads((run2_dir / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(rep2["restored"], True)
        self.assertEqual([f["frame"] for f in rep2["frames"]], [2000, 2001])
        self.assertTrue(
            all(hashlib.sha256((run2_dir / "burst" / n).read_bytes()).hexdigest() == d for n, d in exp2.items())
        )

        # Ambiguous 2-run job dir without --run must be refused
        out_manifest = self.root / "dataset-manifest.json"
        base_ns = argparse.Namespace(
            job=[str(self.jid)],
            run_ids=None,
            scene=None,
            template=self.tpl_path,
            out=out_manifest,
            render_description=None,
            dedupe=None,
            exclude=None,
            include_rejected=False,
            keep_composited_ui=False,
            max_gap_s=2.0,
            workers=1,
        )
        with self.assertRaises(ValueError):
            release_manifest.make_manifest(base_ns)

        # Selecting run #2 via --run publishes ONLY frames [2000, 2001] with zero mixing from run #1
        base_ns.run_ids = [f"{self.jid.name}={rep2['run_id']}"]
        release_manifest.make_manifest(base_ns)
        doc = json.loads(out_manifest.read_text(encoding="utf-8"))
        self.assertEqual([f["frame"] for f in doc["frames"]], [2000, 2001])
        self.assertEqual(doc["render"]["depth_convention"], "standard_z_gles")
        for f in doc["frames"]:
            for members in f["tiers"].values():
                for item in members.values():
                    self.assertIn(run2_dir.name, item["path"])
                    self.assertNotIn(run1_dir.name, item["path"])

        # Reusing explicit --run-dir of run #1 is refused and alters nothing in run #1
        rc_reuse = self._run_main(extra_args=("--run-dir", str(run1_dir)))
        self.assertNotEqual(rc_reuse, 0)
        now_snap = {p.name: p.read_bytes() for p in (run1_dir / "burst").iterdir()}
        self.assertEqual(now_snap, run1_snap)

    def test_transfer_abort_preserves_originals_writes_repull_and_refuses_publish(self):
        expected = self._arm_game_burst((3000, 3001))
        self.dev.inject("pull_abort", files=1)
        rc = self._run_main()
        self.assertNotEqual(rc, 0)

        # Every original on the phone must remain intact with identical SHA-256
        on_phone = self.dev.snapshot(self.burst_dev)
        self.assertEqual(on_phone, expected)

        run_dir = next(self.jid.glob("gi_gles_*"))
        rep = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
        self.assertTrue(rep.get("error"))
        self.assertIn("preserved_device_dir", rep)
        self.assertIn("repull_command", rep)
        self.assertIn("tar -cf -", rep["repull_command"])

        # release_manifest must refuse to publish the failed run
        args = argparse.Namespace(
            job=[str(self.jid)],
            run_ids=None,
            scene=None,
            template=self.tpl_path,
            out=self.root / "fail-manifest.json",
            render_description=None,
            dedupe=None,
            exclude=None,
            include_rejected=False,
            keep_composited_ui=False,
            max_gap_s=2.0,
            workers=1,
        )
        with self.assertRaises(ValueError):
            release_manifest.make_manifest(args)

    def test_missing_raw_and_finally_adb_disconnect_still_write_report(self):
        expected = self._arm_game_burst((4000, 4001))
        raw_name = next(n for n in expected if n.endswith(".raw"))
        self.dev.inject("drop_files", names=[raw_name], where=["pull", "tar"])
        rc = self._run_main(battery_end_exc=True)
        self.assertNotEqual(rc, 0)
        self.assertEqual(self.dev.snapshot(self.burst_dev), expected)

        run_dir = next(self.jid.glob("gi_gles_*"))
        rep = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
        self.assertIsNone(rep["battery_temp_c_end"])
        self.assertTrue(rep.get("error"))
        self.assertIn("preserved_device_dir", rep)
        self.assertIn("repull_command", rep)


def _make_ohos_prefs(entry11=0, custom11=1, motion_blur=False):
    gpd = {"saveItems": [{"entryType": 18, "index": 4}, {"entryType": 1, "index": 2}, {"entryType": 11, "index": entry11}]}
    gr = {"customVolatileGrades": [{"key": 11, "value": custom11}]}
    gd = {
        "globalPerfData": json.dumps(gpd, separators=(",", ":")),
        "graphicsData": json.dumps(gr, separators=(",", ":")),
        "motionBlur": motion_blur,
    }
    return '{"Screenmanager Resolution Width":"1919"}\n' + json.dumps({"GENERAL_DATA": json.dumps(gd)}) + "\n"


class GiGlesHdcTests(unittest.TestCase):
    def test_parse_ohos_param_get(self):
        self.assertEqual(mod.parse_ohos_param_get(""), "")
        self.assertEqual(mod.parse_ohos_param_get("   \r\n"), "")
        self.assertEqual(
            mod.parse_ohos_param_get('Get parameter "debug.graphic.knobs.gles_replay" fail! errNum is:106!\n'),
            "",
        )
        self.assertEqual(
            mod.parse_ohos_param_get('Get parameter "debug.graphic.debug_layer" fail! errNum is:106'),
            "",
        )
        # Non-106 errors (e.g. permission denied 105) must remain fail-closed
        err105 = 'Get parameter "debug.graphic.debug_layer" fail! errNum is:105!'
        self.assertEqual(mod.parse_ohos_param_get(err105), err105)
        self.assertEqual(mod.parse_ohos_param_get("GLES_layer_refknobs\n"), "GLES_layer_refknobs")

    def test_parse_ohos_motion_blur_pref(self):
        ok, info, err = mod.parse_ohos_motion_blur_pref(_make_ohos_prefs(entry11=0, custom11=1))
        self.assertTrue(ok, err)
        self.assertEqual(info["entry11_index"], 0)
        self.assertEqual(info["custom_grade_11"], 1)

        ok2, _, err2 = mod.parse_ohos_motion_blur_pref(_make_ohos_prefs(entry11=2, custom11=1))
        self.assertFalse(ok2)
        self.assertIn("entryType=11", err2)

        ok3, _, err3 = mod.parse_ohos_motion_blur_pref(_make_ohos_prefs(entry11=0, custom11=3))
        self.assertFalse(ok3)
        self.assertIn("customVolatileGrades key=11", err3)

        ok4, _, _ = mod.parse_ohos_motion_blur_pref("")
        self.assertFalse(ok4)

        # Malformed globalPerfData JSON -> fail-closed tuple (no uncaught JSONDecodeError)
        bad_gpd = json.dumps({"GENERAL_DATA": json.dumps({"globalPerfData": "{truncated"})}) + "\n"
        ok5, _, err5 = mod.parse_ohos_motion_blur_pref(bad_gpd)
        self.assertFalse(ok5)
        self.assertIn("globalPerfData", err5)

        # Malformed graphicsData JSON -> fail-closed (must not silently skip custom11)
        gpd_ok = json.dumps({"saveItems": [{"entryType": 11, "index": 0}]})
        bad_gr = json.dumps({"GENERAL_DATA": json.dumps({"globalPerfData": gpd_ok, "graphicsData": "{bad"})}) + "\n"
        ok6, _, err6 = mod.parse_ohos_motion_blur_pref(bad_gr)
        self.assertFalse(ok6)
        self.assertIn("graphicsData", err6)

    def test_hdc_battery_status_and_low_battery_refusal(self):
        with patch.object(mod, "dev_shell", return_value="capacity: 85\ntemperature: 280\n"):
            temp_c, cap = mod.battery_status("hdc:TEST_OHOS")
        self.assertEqual(temp_c, 28.0)
        self.assertEqual(cap, 85)

        with tempfile.TemporaryDirectory() as td:
            with patch.object(mod, "battery_status", return_value=(28.0, 22)), \
                    patch.object(mod, "restore_device_clean", return_value={"ok": True}), \
                    patch("time.sleep"):
                rc = mod.main([
                    "--serial", "hdc:TEST_OHOS",
                    "--out", td,
                    "--so", "@layer",
                    "--burst", "2",
                    "--motion", "static",
                ])
            self.assertNotEqual(rc, 0)
            rep = json.loads((Path(td) / "report.json").read_text(encoding="utf-8"))
            self.assertIn("below minimum 30%", rep["error"])

    def test_hdc_restore_device_clean_fail_closed(self):
        def _knobs_output(overrides=None):
            ov = overrides or {}
            lines = []
            for k in mod.OHOS_KNOB_SUFFIXES:
                full = f"debug.graphic.knobs.{k}"
                val = ov.get(k, f'Get parameter "{full}" fail! errNum is:106!')
                lines.append(f"{full}={val}")
            lines.append("__KNOBS_OK__")
            return "\n".join(lines) + "\n"

        # errNum is:106! (unset) across all knobs + debug_layer + debug_hap -> clean
        def fake_clean_106(_serial, cmd, timeout=30):
            if "echo __ABSENT__" in cmd:
                return "__ABSENT__\n"
            if "echo __KNOBS_OK__" in cmd:
                # OpenHarmony /bin/sh lacks `tr`; verify restore check uses shell builtins only.
                self.assertNotIn("tr ", cmd)
                return _knobs_output()
            if cmd.startswith("param get debug.graphic.debug_layer"):
                return 'Get parameter "debug.graphic.debug_layer" fail! errNum is:106!\n'
            if cmd.startswith("param get debug.graphic.debug_hap"):
                return 'Get parameter "debug.graphic.debug_hap" fail! errNum is:106!\n'
            if cmd.startswith("pidof "):
                return "\n"
            return ""

        with patch.object(mod, "dev_shell", side_effect=fake_clean_106), patch("time.sleep"):
            res = mod.restore_device_clean("hdc:TEST_OHOS", device_base="/data/app/el2/100/base/com.miHoYo.Yuanshen/haps/entry/files/gg_1")
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["knobs_left"], [])
        self.assertEqual(res["debug_graphic_layer"], "")
        self.assertEqual(res["debug_graphic_hap"], "")

        # Non-106 error (e.g. errNum is:105!) in debug_layer or knob -> fail-closed
        def fake_err_105_layer(_serial, cmd, timeout=30):
            if cmd.startswith("param get debug.graphic.debug_layer"):
                return 'Get parameter "debug.graphic.debug_layer" fail! errNum is:105!\n'
            return fake_clean_106(_serial, cmd, timeout=timeout)

        with patch.object(mod, "dev_shell", side_effect=fake_err_105_layer), patch("time.sleep"):
            res105 = mod.restore_device_clean("hdc:TEST_OHOS")
        self.assertFalse(res105["ok"])
        self.assertIn("errNum is:105", res105["debug_graphic_layer"])

        def fake_err_105_knob(_serial, cmd, timeout=30):
            if "echo __KNOBS_OK__" in cmd:
                return _knobs_output({"gles_replay": 'Get parameter "debug.graphic.knobs.gles_replay" fail! errNum is:105!'})
            return fake_clean_106(_serial, cmd, timeout=timeout)

        with patch.object(mod, "dev_shell", side_effect=fake_err_105_knob), patch("time.sleep"):
            res105k = mod.restore_device_clean("hdc:TEST_OHOS")
        self.assertFalse(res105k["ok"])
        self.assertEqual(len(res105k["knobs_left"]), 1)
        self.assertIn("errNum is:105", res105k["knobs_left"][0])

        # Residual .so in /system/lib64 -> fail-closed
        def fake_so_left(_serial, cmd, timeout=30):
            if mod.OHOS_SYS_SO_PATH in cmd and "PRESENT" in cmd:
                return "PRESENT\n"
            return fake_clean_106(_serial, cmd, timeout=timeout)

        with patch.object(mod, "dev_shell", side_effect=fake_so_left), patch("time.sleep"):
            res2 = mod.restore_device_clean("hdc:TEST_OHOS")
        self.assertFalse(res2["ok"])
        self.assertEqual(res2["so_left"], mod.OHOS_SYS_SO_PATH)

        # Residual debug.graphic.knobs.* value -> fail-closed
        def fake_knob_left(_serial, cmd, timeout=30):
            if "echo __KNOBS_OK__" in cmd:
                return _knobs_output({"gles_replay": "1"})
            return fake_clean_106(_serial, cmd, timeout=timeout)

        with patch.object(mod, "dev_shell", side_effect=fake_knob_left), patch("time.sleep"):
            res3 = mod.restore_device_clean("hdc:TEST_OHOS")
        self.assertFalse(res3["ok"])
        self.assertEqual(res3["knobs_left"], ["debug.graphic.knobs.gles_replay=1"])

    def test_hdc_pull_files_staged_rejects_rc0_fail_banner_and_removes_part(self):
        with tempfile.TemporaryDirectory() as td:
            local = Path(td)

            def fake_hdc_fail(_serial, *args, timeout=120, binary=False):
                # Simulate hdc file recv writing a truncated .part and exiting 0 with [Fail]
                Path(args[3]).write_bytes(b"truncated")
                return "[Fail]Error opening file: interrupted\n"

            with patch.object(mod, "hdc", side_effect=fake_hdc_fail):
                with self.assertRaises(RuntimeError) as ctx:
                    mod.pull_files_staged("hdc:TEST_OHOS", "/dev/dir", local, ["summary.json"])
            self.assertIn("[Fail]", str(ctx.exception))
            self.assertFalse((local / "summary.json").exists())
            self.assertFalse((local / ".summary.json.part").exists())

    def test_hdc_main_end_to_end_and_pull_failure_preservation(self):
        tiers = [(128, 64), (256, 128)]
        _, roles, _ = mod.parse_channels("tone,depth,mv")
        burst_files = _build_device_burst_files((5000, 5001), tiers, roles)

        for fail_mode in (None, "exc", "rc0_fail"):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                out_dir = root / "out"
                vdev_files = {}
                seen_session_cmds = []
                seen_knobs = {}
                wall_now = [1_797_600_000_000_000_000]
                armed_base = [None]
                pull_count = [0]
                motion_done = threading.Event()

                def fake_popen(cmd, **_kw):
                    seen_session_cmds.append(list(cmd))
                    for i, tok in enumerate(cmd):
                        if tok == "--knob" and i + 1 < len(cmd) and cmd[i + 1].startswith("gles_replay_base="):
                            sb = cmd[i + 1].split("=", 1)[1]
                            armed_base[0] = f"{mod.OHOS_HOST_FILES_DIR}/{os.path.basename(sb)}"
                    return _FakeSession()

                def fake_hdc(_serial, *args, timeout=30, binary=False):
                    if args[0] == "file" and args[1] == "recv":
                        src, dst = args[2], Path(args[3])
                        pull_count[0] += 1
                        if fail_mode == "exc" and src.endswith(".raw"):
                            raise RuntimeError("simulated hdc recv failure")
                        if fail_mode == "rc0_fail" and src.endswith(".raw"):
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            dst.write_bytes(b"half")
                            return "[Fail]Transfer interrupted\n"
                        if src not in vdev_files:
                            raise RuntimeError(f"missing virtual file: {src}")
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(vdev_files[src])
                        return "FileTransfer finish\n"
                    if args[0] == "shell":
                        cmd = args[1]
                        if "hidumper -s 3302" in cmd:
                            return "capacity: 92\ntemperature: 290\n"
                        if "hidumper -s 10" in cmd:
                            return "screen 2848x1276\n"
                        if "PlayerPreference.txt" in cmd:
                            return _make_ohos_prefs(entry11=0, custom11=1)
                        if "gles_layer_out.json" in cmd and cmd.startswith("cat "):
                            return json.dumps({"last_frame_fbo_binds": 42, "last_frame_draws": 350})
                        if cmd.startswith("param set debug.graphic.knobs."):
                            for m in re.finditer(r"param set debug\.graphic\.knobs\.(\S+)\s+('[^']*'|\S+)", cmd):
                                k, v = m.group(1), m.group(2).strip("'")
                                seen_knobs[k] = v
                                if k == "gles_replay_go" and v == "cmp_nat" and armed_base[0]:
                                    cmp_p = f"{armed_base[0]}/cmp_nat/replay_summary.json"
                                    vdev_files[cmp_p] = json.dumps({
                                        "gl_errors": 0,
                                        "native_size": [1534, 688],
                                        "compare": {ck: {"byte_identical": True, "diff_bytes": 0} for ck in mod.REQUIRED_COMPARE_KEYS},
                                    }).encode("utf-8")
                                elif k == "gles_replay_go" and v == "burst" and armed_base[0]:
                                    for fn, blob in burst_files.items():
                                        vdev_files[f"{armed_base[0]}/burst/{fn}"] = blob
                            if "date +%s%N" in cmd:
                                return f"{wall_now[0]}\n"
                            return "Set parameter success\n"
                        if "uinput -T -m" in cmd and "date +%s%N" in cmd:
                            t0 = wall_now[0] + 1_000_000
                            t1 = t0 + 10_000_000
                            motion_done.set()
                            return f"{t0} {t1}\n"
                        if "replay_summary.json" in cmd and "echo YES" in cmd:
                            m = re.search(r"(\S+/replay_summary\.json)", cmd)
                            p = m.group(1).strip("'\"") if m else ""
                            return "YES\n" if p in vdev_files else "\n"
                        if cmd.startswith("cat ") and "replay_summary.json" in cmd:
                            p = cmd.split("cat ", 1)[1].strip().strip("'\"")
                            return vdev_files[p].decode("utf-8")
                        if "echo SUMMARY" in cmd:
                            motion_done.wait(timeout=2.0)
                            m = re.search(r"(\S+/summary\.json)", cmd)
                            p = m.group(1).strip("'\"") if m else ""
                            return "SUMMARY\n" if p in vdev_files else "\n"
                        if "__GI_GLES_DIR_OK__" in cmd:
                            m = re.search(r"ls -1A\s+(\S+)", cmd)
                            dprefix = m.group(1).strip("'\"") + "/"
                            names = sorted(k[len(dprefix):] for k in vdev_files if k.startswith(dprefix) and "/" not in k[len(dprefix):])
                            return "\n".join(names + ["__GI_GLES_DIR_OK__"]) + "\n"
                        if cmd.startswith("rm -f "):
                            for tok in shlex.split(cmd)[2:]:
                                vdev_files.pop(tok, None)
                            return ""
                        if cmd.startswith("rm -rf "):
                            m = re.search(r"rm -rf\s+(\S+)", cmd)
                            pref = m.group(1).strip("'\"") if m else ""
                            for k in [kk for kk in list(vdev_files) if kk == pref or kk.startswith(pref + "/")]:
                                vdev_files.pop(k, None)
                            return "__ABSENT__\n" if "__ABSENT__" in cmd else ""
                        if "echo __ABSENT__" in cmd:
                            return "__ABSENT__\n"
                        if "echo __KNOBS_OK__" in cmd:
                            return "__KNOBS_OK__\n"
                        if cmd.startswith("param get "):
                            return "\n"
                        if cmd.startswith("pidof "):
                            return "" if "power-shell" in cmd else ("41986\n" if armed_base[0] else "\n")
                        return ""
                    raise AssertionError(f"unexpected hdc args: {args}")

                with patch.object(mod, "hdc", side_effect=fake_hdc), \
                        patch.object(mod.subprocess, "Popen", side_effect=fake_popen), \
                        patch.object(mod, "pf_json", return_value=(0, {"phase": "ready"})), \
                        patch.object(mod, "restore_device_clean", return_value={"ok": True, "so_left": "", "knobs_left": []}), \
                        patch("time.sleep"):
                    rc = mod.main([
                        "--serial", "hdc:TEST_OHOS",
                        "--out", str(out_dir),
                        "--so", "@layer",
                        "--heights", "64,128",
                        "--channels", "tone,depth,mv",
                        "--burst", "2",
                        "--motion", "pan",
                        "--scene", "chasm-day",
                    ])

                run_dir = next(out_dir.glob("gi_gles_*"))
                rep = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
                # Verify sandbox path passed to gray-layer session
                self.assertTrue(any(
                    f"gles_replay_base={mod.OHOS_SANDBOX_FILES_DIR}/" in tok
                    for cmd in seen_session_cmds for tok in cmd
                ))
                if fail_mode is None:
                    self.assertEqual(rc, 0, rep)
                    self.assertTrue(rep["restored"])
                    self.assertEqual(rep["depth_convention"], "standard_z_gles")
                    self.assertEqual(len(rep["frames"]), 2)
                    self.assertTrue(rep["native_compare"]["ok"])
                    self.assertEqual(seen_knobs.get("gles_replay_heights"), "64,128")
                    # Verified burst files removed from device
                    self.assertEqual([k for k in vdev_files if "/burst/" in k], [])
                else:
                    self.assertNotEqual(rc, 0)
                    self.assertIn("preserved_device_dir", rep)
                    self.assertIn("repull_command", rep)
                    # Originals preserved on device when pull fails
                    self.assertEqual(len([k for k in vdev_files if "/burst/" in k]), len(burst_files))
                    # Truncated .part must never be promoted to a final .raw
                    self.assertEqual(list((run_dir / "burst").glob("*.raw")), [])
                    self.assertEqual(list((run_dir / "burst").glob("*.part")), [])

    def test_hdc_dynamic_native_compare_retry_and_fail_closed(self):
        tiers = [(128, 64), (256, 128)]
        _, roles, _ = mod.parse_channels("tone,depth,mv")
        burst_files = _build_device_burst_files((6000, 6001), tiers, roles)

        for mode in ("dynamic_height_retry", "real_pixel_diff_no_retry"):
            with tempfile.TemporaryDirectory() as td:
                out_dir = Path(td) / "out"
                vdev_files = {}
                cmp_heights_history = []
                cmp_tags_seen = []
                armed_base = [None]
                wall_now = [1_797_600_000_000_000_000]
                cur_heights = [""]

                def fake_popen(cmd, **_kw):
                    for i, tok in enumerate(cmd):
                        if tok == "--knob" and i + 1 < len(cmd) and cmd[i + 1].startswith("gles_replay_base="):
                            sb = cmd[i + 1].split("=", 1)[1]
                            armed_base[0] = f"{mod.OHOS_HOST_FILES_DIR}/{os.path.basename(sb)}"
                    return _FakeSession()

                def fake_hdc(_serial, *args, timeout=30, binary=False):
                    if args[0] == "file" and args[1] == "recv":
                        src, dst = args[2], Path(args[3])
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(vdev_files[src])
                        return "FileTransfer finish\n"
                    cmd = args[1]
                    if "hidumper -s 3302" in cmd:
                        return "capacity: 95\ntemperature: 280\n"
                    if "hidumper -s 10" in cmd:
                        return "screen 2848x1276\n"
                    if "PlayerPreference.txt" in cmd:
                        return _make_ohos_prefs(entry11=0, custom11=1)
                    if "gles_layer_out.json" in cmd and cmd.startswith("cat "):
                        return json.dumps({"last_frame_fbo_binds": 42, "last_frame_draws": 350})
                    if cmd.startswith("param set debug.graphic.knobs."):
                        for m in re.finditer(r"param set debug\.graphic\.knobs\.(\S+)\s+('[^']*'|\S+)", cmd):
                            k, v = m.group(1), m.group(2).strip("'")
                            if k == "gles_replay_heights":
                                cur_heights[0] = v
                            elif k == "gles_replay_go" and v.startswith("cmp_nat") and armed_base[0]:
                                cmp_tags_seen.append(v)
                                cmp_heights_history.append(cur_heights[0])
                                cmp_p = f"{armed_base[0]}/{v}/replay_summary.json"
                                if mode == "dynamic_height_retry":
                                    if v == "cmp_nat":
                                        # Device dynamically renders at 774p (neither 688 nor 860) -> all valid=False
                                        vdev_files[cmp_p] = json.dumps({
                                            "gl_errors": 0,
                                            "native_size": [1726, 774],
                                            "compare": {ck: {"valid": False, "byte_identical": False, "diff_bytes": 0} for ck in mod.REQUIRED_COMPARE_KEYS},
                                        }).encode("utf-8")
                                    else:
                                        vdev_files[cmp_p] = json.dumps({
                                            "gl_errors": 0,
                                            "native_size": [1726, 774],
                                            "compare": {ck: {"valid": True, "byte_identical": True, "diff_bytes": 0} for ck in mod.REQUIRED_COMPARE_KEYS},
                                        }).encode("utf-8")
                                else:
                                    # Actual pixel mismatch on gi_tone_c0 -> must fail immediately with zero retry
                                    cmp_obj = {ck: {"valid": True, "byte_identical": True, "diff_bytes": 0} for ck in mod.REQUIRED_COMPARE_KEYS}
                                    cmp_obj["gi_tone_c0"] = {"valid": True, "byte_identical": False, "diff_bytes": 128}
                                    vdev_files[cmp_p] = json.dumps({
                                        "gl_errors": 0,
                                        "native_size": [1534, 688],
                                        "compare": cmp_obj,
                                    }).encode("utf-8")
                            elif k == "gles_replay_go" and v == "burst" and armed_base[0]:
                                for fn, blob in burst_files.items():
                                    vdev_files[f"{armed_base[0]}/burst/{fn}"] = blob
                        if "date +%s%N" in cmd:
                            return f"{wall_now[0]}\n"
                        return "Set parameter success\n"
                    if "replay_summary.json" in cmd and "echo YES" in cmd:
                        m = re.search(r"(\S+/replay_summary\.json)", cmd)
                        p = m.group(1).strip("'\"") if m else ""
                        return "YES\n" if p in vdev_files else "\n"
                    if cmd.startswith("cat ") and "replay_summary.json" in cmd:
                        p = cmd.split("cat ", 1)[1].strip().strip("'\"")
                        return vdev_files[p].decode("utf-8")
                    if "echo SUMMARY" in cmd:
                        m = re.search(r"(\S+/summary\.json)", cmd)
                        p = m.group(1).strip("'\"") if m else ""
                        return "SUMMARY\n" if p in vdev_files else "\n"
                    if "__GI_GLES_DIR_OK__" in cmd:
                        m = re.search(r"ls -1A\s+(\S+)", cmd)
                        dprefix = m.group(1).strip("'\"") + "/"
                        names = sorted(k[len(dprefix):] for k in vdev_files if k.startswith(dprefix) and "/" not in k[len(dprefix):])
                        return "\n".join(names + ["__GI_GLES_DIR_OK__"]) + "\n"
                    if cmd.startswith("rm -f "):
                        for tok in shlex.split(cmd)[2:]:
                            vdev_files.pop(tok, None)
                        return ""
                    if cmd.startswith("rm -rf "):
                        m = re.search(r"rm -rf\s+(\S+)", cmd)
                        pref = m.group(1).strip("'\"") if m else ""
                        for k in [kk for kk in list(vdev_files) if kk == pref or kk.startswith(pref + "/")]:
                            vdev_files.pop(k, None)
                        return "__ABSENT__\n" if "__ABSENT__" in cmd else ""
                    if cmd.startswith("pidof "):
                        return "41986\n"
                    return ""

                with patch.object(mod, "hdc", side_effect=fake_hdc), \
                        patch.object(mod.subprocess, "Popen", side_effect=fake_popen), \
                        patch.object(mod, "pf_json", return_value=(0, {"phase": "ready"})), \
                        patch.object(mod, "restore_device_clean", return_value={"ok": True, "so_left": "", "knobs_left": []}), \
                        patch("time.sleep"):
                    rc = mod.main([
                        "--serial", "hdc:TEST_OHOS",
                        "--out", str(out_dir),
                        "--so", "@layer",
                        "--heights", "64,128",
                        "--channels", "tone,depth,mv",
                        "--burst", "2",
                        "--motion", "static",
                        "--scene", "liyue-harbor",
                    ])

                if mode == "dynamic_height_retry":
                    self.assertEqual(rc, 0)
                    self.assertEqual(cmp_tags_seen, ["cmp_nat", "cmp_nat_1"])
                    self.assertEqual(cmp_heights_history, ["688,860", "688,774,860"])
                else:
                    self.assertNotEqual(rc, 0)
                    self.assertEqual(cmp_tags_seen, ["cmp_nat"])
                    self.assertEqual(cmp_heights_history, ["688,860"])

    def test_opt_in_cam_delta_roles_and_ohos_knob_suffix(self):
        self.assertIn("gles_replay_cam_delta", mod.OHOS_KNOB_SUFFIXES)
        names, roles, fmts = mod.parse_channels("tone,depth,mv,albedo,normal,material")
        p_roles, p_fmts = mod.apply_cam_delta_roles(names, roles, fmts, "0.15,0,0,0,pair")
        # mv is skipped on pair-extra delta tiers; tone/depth/albedo/normal/material expand to right_*
        self.assertEqual(p_roles["p0"], "right_tonemapped")
        self.assertEqual(p_roles["q0"], "right_normal")
        self.assertEqual(p_roles["q1"], "right_albedo")
        self.assertEqual(p_roles["q2"], "right_material")
        self.assertEqual(p_roles["q3"], "right_depth")
        self.assertEqual(p_fmts["right_depth"], "D24_UNORM_S8_UINT")
        self.assertEqual(len(p_roles), len(roles) + 5)

        # replace mode leaves attachment roles untouched
        r_roles, _ = mod.apply_cam_delta_roles(names, roles, fmts, "0.15,0,0,0,replace")
        self.assertEqual(r_roles, roles)

        # RAW_RE & preview grid work on right_* channels
        self.assertEqual(
            mod.parse_raw_name("f0000000100_replay_p_a0_64x32.raw"),
            (100, "p0", "right_tonemapped", 64, 32),
        )
        self.assertEqual(
            mod.parse_raw_name("f0000000100_replay_q_a3_64x32.raw"),
            (100, "q3", "right_depth", 64, 32),
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "f0000000100_replay_q_a3_64x32.raw"
            p.write_bytes(_make_raw(64, 32, "depth", seed=5))
            g = mod.sample_preview_grid(p, 64, 32, "right_depth")
            self.assertEqual(mod.grid_rmse(g, g, "right_depth"), 0.0)

        # End-to-end release_manifest.make_manifest() accepts gi_gles_replay pair output cleanly
        import hashlib
        import release_manifest
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jid = "c3d4e5f60123"
            job_dir = root / jid
            run_dir = job_dir / "gi_gles_delta"
            bdir = run_dir / "burst"
            bdir.mkdir(parents=True)
            names2, roles2, fmts2 = mod.parse_channels("tone,depth,albedo,normal,material")
            p_roles2, p_fmts2 = mod.apply_cam_delta_roles(names2, roles2, fmts2, "0.15,0,0,0,pair")
            fnum = 100
            files = []
            file_ev = {}
            for w, h in ((32, 16), (64, 32)):
                for rkey, ch in p_roles2.items():
                    stage, att = rkey[0], rkey[1:]
                    base_ch = ch.removeprefix("right_")
                    payload = _make_raw(w, h, base_ch, seed=7)
                    fname = f"f{fnum:010d}_replay_{stage}_a{att}_{w}x{h}.raw"
                    (bdir / fname).write_bytes(payload)
                    files.append(fname)
                    file_ev[fname] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            mname = f"f{fnum:010d}.replay.json"
            (bdir / mname).write_text(json.dumps({
                "frame": fnum,
                "present_ns": 1_000_000_000,
                "interval_ns": 33_333_333,
                "wall_ns": 1_766_400_000_000_000_000,
                "fence_ok": True,
                "gl_errors": 0,
                "files": files,
                "cam_delta": {
                    "mode": "pair",
                    "applied": True,
                    "dx": 0.15,
                    "dy": 0.0,
                    "dz": 0.0,
                    "yaw_deg": 0.0,
                    "pitch_deg": 0.0,
                },
            }), encoding="utf-8")
            (bdir / "index.csv").write_text(
                f"seq,frame,t_ns,dt_ns,gap_before,file,write_us\n1,{fnum},1000000000,33333333,0,{mname},1000\n",
                encoding="utf-8",
            )
            (run_dir / "report.json").write_text(json.dumps({
                "package": mod.PACKAGE,
                "sig": mod.DEFAULT_SIG,
                "api": "gles",
                "samples": 1,
                "row_order": "bottom_first",
                "depth_convention": "standard_z_gles",
                "attachment_roles": p_roles2,
                "channel_formats": p_fmts2,
                "cam_delta": "0.15,0,0,0,pair",
                "heights": [16, 32],
                "height_tiers": [16, 32],
                "scene": "liyue-harbor",
                "burst": 1,
                "restored": True,
                "frames": [{"frame": fnum, "present_ns": 1_000_000_000, "interval_ns": 33_333_333, "files": file_ev}],
            }), encoding="utf-8")
            tpl = root / "tpl.json"
            tpl.write_text(json.dumps({
                "dataset": {"name": "gi-gles-delta", "version": "1"},
                "labels": {"game_id": mod.PACKAGE},
                "limitations": [],
            }))
            out_m = root / "release" / "dataset-manifest.json"
            release_manifest.make_manifest(SimpleNamespace(
                template=tpl,
                job=[str(job_dir)],
                run_ids=None,
                scene=None,
                include_rejected=False,
                workers=1,
                exclude=None,
                dedupe=None,
                render_description="GI GLES stereo pair",
                max_gap_s=1.0,
                keep_composited_ui=False,
                out=out_m,
            ))
            doc = json.loads(out_m.read_text(encoding="utf-8"))
            self.assertEqual(set(doc["channels"]), set(p_roles2.values()))
            self.assertTrue(doc["frames"][0]["cam_delta"]["applied"])
            self.assertIn("encoding", doc["frames"][0]["tiers"]["64x32"]["right_normal"])
            self.assertEqual(doc["frames"][0]["tiers"]["64x32"]["right_depth"]["depth_convention"], "standard_z_gles")

    def test_ohos_set_knob_falls_back_to_knobs_cfg_on_param_fail_and_restore_cleans(self):
        cmds = []

        def fake_dev_shell(_serial, cmd, timeout=30):
            cmds.append(cmd)
            if "gles_replay_cam_delta" in cmd and cmd.startswith("param set "):
                return "Set parameter debug.graphic.knobs.gles_replay_cam_delta 0.15,0,0,0,pair fail! errNum is:103!\n"
            if cmd.startswith("param set "):
                return "Set parameter success\n"
            return ""

        with patch.object(mod, "dev_shell", side_effect=fake_dev_shell):
            mod.set_knob("hdc:TEST_OHOS", "gles_replay_heights", "720,1080")
            self.assertEqual(len(cmds), 1)
            mod.set_knob("hdc:TEST_OHOS", "gles_replay_cam_delta", "0.15,0,0,0,pair")
            self.assertEqual(len(cmds), 3)
            self.assertIn(mod.OHOS_KNOBS_CFG_PATH, cmds[2])
            self.assertIn("debug.graphic.knobs.gles_replay_cam_delta=0.15,0,0,0,pair", cmds[2])
            mod.clear_gles_knobs("hdc:TEST_OHOS")
            self.assertIn(f"rm -f {mod.OHOS_KNOBS_CFG_PATH}", cmds[-1])

        # Residual gles_knobs.cfg on device must fail closed in restore_device_clean
        def fake_cfg_left(_serial, cmd, timeout=30):
            if mod.OHOS_KNOBS_CFG_PATH in cmd and "PRESENT" in cmd:
                return "PRESENT\n"
            if "echo __ABSENT__" in cmd:
                return "__ABSENT__\n"
            if "echo __KNOBS_OK__" in cmd:
                lines = [
                    f'debug.graphic.knobs.{k}=Get parameter "debug.graphic.knobs.{k}" fail! errNum is:106!'
                    for k in mod.OHOS_KNOB_SUFFIXES
                ]
                lines.append("__KNOBS_OK__")
                return "\n".join(lines) + "\n"
            if cmd.startswith("param get "):
                return 'Get parameter "x" fail! errNum is:106!\n'
            return ""

        with patch.object(mod, "dev_shell", side_effect=fake_cfg_left), patch("time.sleep"):
            res = mod.restore_device_clean("hdc:TEST_OHOS")
        self.assertFalse(res["ok"])
        self.assertTrue(any("gles_knobs.cfg" in item for item in res["knobs_left"]))

    def test_csm_scale_and_mid_fullres_cli_and_ohos_knobs(self):
        for suf in ("gles_replay_mid", "gles_replay_mid_fullres", "gles_replay_csm_scale"):
            self.assertIn(suf, mod.OHOS_KNOB_SUFFIXES)
        p = mod.build_parser()
        a_def = p.parse_args(["--serial", "hdc:TEST", "--so", "/tmp/l.so"])
        self.assertEqual(a_def.csm_scale, 1)
        self.assertFalse(a_def.mid_fullres)
        self.assertFalse(a_def.no_mid)
        a_opt = p.parse_args(["--serial", "hdc:TEST", "--so", "/tmp/l.so", "--csm-scale", "4", "--mid-fullres", "--motion", "explore"])
        self.assertEqual(a_opt.csm_scale, 4)
        self.assertTrue(a_opt.mid_fullres)
        self.assertEqual(a_opt.motion, "explore")
        self.assertFalse(a_opt.no_mid)
        a_nomid = p.parse_args(["--serial", "hdc:TEST", "--so", "/tmp/l.so", "--no-mid"])
        self.assertTrue(a_nomid.no_mid)


if __name__ == "__main__":
    unittest.main()
