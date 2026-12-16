"""Tests for Roco Kingdom World (UE4 Mobile GLES 4-tier t_a0/l_a0/g_a3) capture and release pipeline."""

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import read_frame  # noqa: E402
import roco_replay  # noqa: E402


def _pack_b10g11r11(r, g, b):
    def enc(val, mbits):
        if val <= 0.0:
            return 0
        m, e = math.frexp(val)
        m *= 2.0
        e -= 1
        exp = max(1, min(30, e + 15))
        mant = int(round((m - 1.0) * (1 << mbits)))
        return (exp << mbits) | min((1 << mbits) - 1, mant)
    return enc(r, 6) | (enc(g, 6) << 11) | (enc(b, 5) << 22)


def _make_top_bright_rgba8(w, h):
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[: h // 2, :, :] = (220, 180, 120, 255)
    arr[h // 2 :, :, :] = (30, 50, 90, 255)
    return arr.tobytes()


def _make_top_bright_hdr(w, h):
    words = np.zeros((h, w), dtype="<u4")
    words[: h // 2, :] = _pack_b10g11r11(1.5, 0.75, 0.25)
    words[h // 2 :, :] = _pack_b10g11r11(0.125, 0.125, 0.25)
    return words.tobytes()


def _make_top_near_depth(w, h):
    words = np.zeros((h, w), dtype="<u4")
    words[: h // 2, :] = int(0.04 * 0xFFFFFF)
    words[h // 2 :, :] = int(0.001 * 0xFFFFFF)
    return words.tobytes()


def _write_seg_files(seg_dir, tiers, frame=900, gl_errors=0, compare=None):
    seg_dir.mkdir(parents=True, exist_ok=True)
    replay_files = []
    checks = {}
    file_digests = {}
    for w, h in tiers:
        for suffix, ch, data in [
            ("t_a0", "tonemapped", _make_top_bright_rgba8(w, h)),
            ("l_a0", "lit_hdr", _make_top_bright_hdr(w, h)),
            ("g_a3", "depth", _make_top_near_depth(w, h)),
        ]:
            name = f"f{frame:010d}_replay_{suffix}_{w}x{h}.raw"
            p = seg_dir / name
            p.write_bytes(data)
            roco_replay.check_raw(p, w, h, ch)
            sha = hashlib.sha256(data).hexdigest()
            replay_files.append(name)
            checks[name] = {"channel": ch, "w": w, "h": h, "bytes": len(data), "sha256": sha}
            file_digests[name] = {"bytes": len(data), "sha256": sha}
    replay_doc = {
        "frame": frame,
        "fence_ok": True,
        "wall_ns": 1797316186855757467,
        "native_size": list(tiers[0]),
        "row_order": "top_first",
        "files": replay_files,
    }
    summary_doc = {
        "schema": "gles_refknobs/replay@1",
        "frame_num": frame,
        "gl_errors": gl_errors,
        "compare": compare if compare is not None else {
            k: {"valid": False, "byte_identical": False, "diff_bytes": 0, "total_bytes": 0}
            for k in roco_replay.REQUIRED_COMPARE_KEYS
        },
    }
    (seg_dir / "replay.json").write_text(json.dumps(replay_doc), encoding="utf-8")
    (seg_dir / "replay_summary.json").write_text(json.dumps(summary_doc), encoding="utf-8")
    return replay_doc, checks, file_digests


def _base_args(so_path, **overrides):
    defaults = dict(
        serial="TESTSER",
        so=str(so_path) if so_path else None,
        scene="新手湖",
        heights=(20, 40),
        compare_source=False,
        direct_mount=True,
        stay_title=False,
        enter_wait=0.01,
        enter_tap=(0.50, 0.75),
        ingame_wait=0.01,
        frames=1,
        interval=0.0,
        walk=False,
        session_seconds=60,
        out=None,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class RocoReleasePipelineTests(unittest.TestCase):
    def _write_roco_job(self, root, job_id):
        job_dir = root / job_id
        seg = job_dir / "roco_replay" / "seg_1"
        tiers = [(44, 20), (88, 40)]
        replay_doc, checks, file_digests = _write_seg_files(seg, tiers)
        report = {
            "package": roco_replay.PACKAGE,
            "sig": roco_replay.DEFAULT_SIG,
            "pass_signature": roco_replay.DEFAULT_SIG,
            "api": "gles",
            "samples": 4,
            "row_order": "top_first",
            "attachment_roles": dict(roco_replay.ATTACHMENT_ROLES),
            "height_tiers": [20, 40],
            "heights": [20, 40],
            "scene": "新手湖",
            "frames": [{
                "segment": "seg_1",
                "frame": 900,
                "replay": replay_doc,
                "files": file_digests,
                "checks": checks,
            }],
        }
        (job_dir / "roco_replay" / "report.json").write_text(json.dumps(report), encoding="utf-8")
        return job_dir

    def test_roco_manifest_previews_and_decoding(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = self._write_roco_job(root, "a1b2c3d4e5f6")
            tpl = root / "template.json"
            tpl.write_text(json.dumps({
                "result_id": "roco-test-v1",
                "title": "洛克王国世界测试",
                "labels": {"game_id": "com.tencent.nrc"},
                "dataset": {"name": "洛克王国世界新手湖", "version": "20261215", "purpose": "GLES四档原生重渲染"},
                "limitations": ["UE4 Mobile Forward+4xMSAA，三通道(tonemapped/lit_hdr/depth)"],
            }), encoding="utf-8")
            out_dir = root / "pub"
            manifest = out_dir / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir), "--out", str(manifest),
            ], check=True)
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(list(doc["tiers"]), ["44x20", "88x40"])
            self.assertEqual(set(doc["channels"]), {"tonemapped", "lit_hdr", "depth"})
            frame = doc["frames"][0]
            for tier_members in frame["tiers"].values():
                for ch_item in tier_members.values():
                    self.assertEqual(ch_item["row_order"], "top_first")

            t88 = frame["tiers"]["88x40"]
            for ch in ("tonemapped", "lit_hdr", "depth"):
                item = t88[ch]
                rel = item["path"].split(":", 2)[2]
                arr = read_frame.decode(ch, item, (job_dir / rel).read_bytes())
                self.assertGreater(arr[:20].mean(), arr[20:].mean())

            subprocess.run([
                sys.executable, str(HERE / "release.py"), "previews",
                "--manifest", str(manifest), "--job", str(job_dir),
            ], check=True)
            for ch in ("tonemapped", "lit_hdr", "depth"):
                prev = np.asarray(Image.open(out_dir / f"frames/a1b2c3d4-900/88x40.{ch}.original.png"))
                self.assertGreater(prev[:20].mean(), prev[20:].mean() + 40.0)

    def test_validate_segment_rejects_missing_tier_gl_errors_and_invalid_compare(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Missing requested tier/channel (only 20p tonemapped present, 40p missing)
            seg_missing = root / "seg_missing"
            _write_seg_files(seg_missing, [(44, 20)])
            doc = json.loads((seg_missing / "replay.json").read_text())
            doc["files"] = [f for f in doc["files"] if "_t_a0_" in f]
            (seg_missing / "replay.json").write_text(json.dumps(doc))
            with self.assertRaisesRegex(RuntimeError, "missing requested tier/channel.*20p/lit_hdr.*40p/tonemapped"):
                roco_replay.validate_segment("seg_missing", seg_missing, (20, 40), False)

            # 2. Nonzero gl_errors rejected even when all files exist
            seg_gl = root / "seg_gl"
            _write_seg_files(seg_gl, [(44, 20), (88, 40)], gl_errors=1)
            with self.assertRaisesRegex(RuntimeError, "gl_errors=1"):
                roco_replay.validate_segment("seg_gl", seg_gl, (20, 40), False)

            # 3. --compare-source requires valid=True on all 4 compare keys
            seg_cmp = root / "seg_cmp"
            _write_seg_files(seg_cmp, [(44, 20)], gl_errors=0)
            with self.assertRaisesRegex(RuntimeError, "invalid/missing compare entries.*p02_c0"):
                roco_replay.validate_segment("seg_cmp", seg_cmp, (20,), True)

            # Valid compare passes
            valid_cmp = {k: {"valid": True, "byte_identical": True, "diff_bytes": 0, "total_bytes": 16} for k in roco_replay.REQUIRED_COMPARE_KEYS}
            _write_seg_files(seg_cmp, [(44, 20)], gl_errors=0, compare=valid_cmp)
            entry = roco_replay.validate_segment("seg_cmp", seg_cmp, (20,), True)
            self.assertIn("source_compare", entry)

    def test_direct_mount_preflight_preserves_existing_so_and_running_process(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libGLES_layer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF")

            # Case A: existing .so in target dir -> preflight fails, never deletes .so or force-stops app
            cmds_a = []

            def fake_adb_a(_serial, *args, binary=False, timeout=90):
                cmd = " ".join(args)
                cmds_a.append(cmd)
                if "getprop" in cmd:
                    return ""
                if "dumpsys package" in cmd:
                    return "legacyNativeLibraryDir=/data/app/pkg/lib"
                if "libGLES_layer_refknobs.so" in cmd and "test ! -e" in cmd:
                    return ""  # already exists!
                return ""

            out_a = root / "out_a"
            out_a.mkdir()
            with mock.patch.object(roco_replay, "adb", side_effect=fake_adb_a):
                rc = roco_replay.capture(_base_args(fake_so), out_a)
            self.assertEqual(rc, 1)
            self.assertFalse(any("rm -f" in c for c in cmds_a), cmds_a)
            self.assertFalse(any("force-stop" in c for c in cmds_a), cmds_a)
            rep_a = json.loads((out_a / "report.json").read_text())
            self.assertIn("refusing overwrite", rep_a["error"])

            # Case B: debug.gles.layers already non-empty -> preflight fails, never stops app or clears prop
            cmds_b = []

            def fake_adb_b(_serial, *args, binary=False, timeout=90):
                cmd = " ".join(args)
                cmds_b.append(cmd)
                if "getprop debug.gles.layers" in cmd:
                    return "libOtherLayer.so"
                return ""

            out_b = root / "out_b"
            out_b.mkdir()
            with mock.patch.object(roco_replay, "adb", side_effect=fake_adb_b):
                rc = roco_replay.capture(_base_args(fake_so), out_b)
            self.assertEqual(rc, 1)
            self.assertFalse(any("force-stop" in c for c in cmds_b), cmds_b)
            self.assertFalse(any("setprop debug.gles.layers" in c for c in cmds_b), cmds_b)
            rep_b = json.loads((out_b / "report.json").read_text())
            self.assertIn("already set", rep_b["error"])

    def test_cleanup_continues_after_rm_failure_and_reports_unrestored(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libGLES_layer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF")
            out = root / "out"
            out.mkdir()
            props_written = {}

            def fake_adb(_serial, *args, binary=False, timeout=90):
                cmd = args[1] if len(args) > 1 and args[0] == "shell" else " ".join(args)
                if cmd.startswith("getprop "):
                    return props_written.get(cmd.split()[1], "")
                if "dumpsys package" in cmd:
                    return "legacyNativeLibraryDir=/data/app/pkg/lib"
                if "test ! -e" in cmd:
                    return "absent"
                if "resolve-activity" in cmd:
                    return "com.tencent.nrc/com.example.Main"
                if "setprop " in cmd:
                    for part in cmd.split("&&"):
                        toks = part.strip().split()
                        if len(toks) >= 2 and toks[0] == "setprop":
                            val = toks[2].strip("'\"") if len(toks) >= 3 else ""
                            props_written[toks[1]] = val
                    return ""
                if "cat " in cmd and "gles_layer_out.json" in cmd:
                    return json.dumps({"frames": 30, "last_frame_draws": 10})
                if cmd.startswith("pidof "):
                    return ""  # causes early error after mounting!
                if "rm -rf" in cmd and "roco_replay_" in cmd:
                    raise subprocess.CalledProcessError(1, ["adb"])
                return ""

            with mock.patch.object(roco_replay, "adb", side_effect=fake_adb), \
                 mock.patch.object(roco_replay.time, "sleep", return_value=None):
                rc = roco_replay.capture(_base_args(fake_so), out)

            self.assertEqual(rc, 1)
            rep = json.loads((out / "report.json").read_text())
            self.assertFalse(rep["restored"])
            self.assertTrue(any("remove_base" in e for e in rep.get("cleanup_errors", [])))
            # Despite rm -rf base failing, all 9 debug.knobs.* props were STILL restored to ""!
            for k in (
                "debug.knobs.gles_target", "debug.knobs.gles_replay",
                "debug.knobs.gles_replay_base", "debug.knobs.gles_replay_go",
                "debug.knobs.gles_replay_heights", "debug.knobs.gles_replay_compare",
                "debug.knobs.gles_replay_fmt", "debug.knobs.gles_replay_trace",
                "debug.knobs.gles_replay_ext_msaa",
            ):
                self.assertEqual(props_written.get(k), "", f"prop {k} not restored: {props_written}")

    def test_scene_entry_timeout_fails_and_preserves_ingame_png(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libGLES_layer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF")
            out = root / "out"
            out.mkdir()
            props = {}
            clock = [0.0]

            def fake_monotonic():
                clock[0] += 5.0
                return clock[0]

            def fake_adb(_serial, *args, binary=False, timeout=90):
                if binary:
                    return b"\x89PNGFAKE"
                cmd = args[1] if len(args) > 1 and args[0] == "shell" else " ".join(args)
                if cmd.startswith("getprop "):
                    return props.get(cmd.split()[1], "")
                if "dumpsys package" in cmd:
                    return "legacyNativeLibraryDir=/data/app/pkg/lib"
                if "test ! -e" in cmd:
                    return "absent"
                if "resolve-activity" in cmd:
                    return "com.tencent.nrc/com.example.Main"
                if "wm size" in cmd:
                    return "Physical size: 1272x2800"
                if "setprop " in cmd:
                    for part in cmd.split("&&"):
                        toks = part.strip().split()
                        if len(toks) >= 2 and toks[0] == "setprop":
                            props[toks[1]] = toks[2].strip("'\"") if len(toks) >= 3 else ""
                    return ""
                if "cat " in cmd and "gles_layer_out.json" in cmd:
                    return json.dumps({"frames": 60, "last_frame_draws": 25})
                if cmd.startswith("pidof "):
                    return "" if "am force-stop" in props else "12345"
                if "am force-stop" in cmd:
                    props["am force-stop"] = "1"
                    return ""
                if "am start" in cmd:
                    props.pop("am force-stop", None)
                    return ""
                return ""

            with mock.patch.object(roco_replay, "adb", side_effect=fake_adb), \
                 mock.patch.object(roco_replay.time, "sleep", return_value=None), \
                 mock.patch.object(roco_replay.time, "monotonic", side_effect=fake_monotonic):
                rc = roco_replay.capture(_base_args(fake_so, stay_title=False), out)

            self.assertEqual(rc, 1)
            self.assertTrue((out / "ingame.png").is_file())
            rep = json.loads((out / "report.json").read_text())
            self.assertIn("failed to confirm 3D scene entry", rep["error"])
            self.assertEqual(rep["frames"], [])

    def test_managed_phonefarm_gles_session_end_to_end_and_release(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "b2c3d4e5f6a1"
            out = job_dir / "roco_replay"
            out.mkdir(parents=True)
            captured_cmds = []
            status_polls = {}

            class FakeProc:
                def __init__(self, cmd, ctrl_dir):
                    self.cmd = cmd
                    self.ctrl_dir = Path(ctrl_dir)
                    self.ctrl_dir.mkdir(parents=True, exist_ok=True)
                    self._done = False

                def poll(self):
                    return 0 if self._done else None

                def send_signal(self, _sig):
                    self._done = True
                    (self.ctrl_dir / "session-control.json").write_text(json.dumps({
                        "recovery": {"status": "reported_complete"},
                    }))

                def wait(self, timeout=None):
                    self._done = True
                    return 0

            def fake_popen(cmd, **_kwargs):
                captured_cmds.append(cmd)
                ctrl_dir = cmd[cmd.index("--out") + 1]
                return FakeProc(cmd, ctrl_dir)

            def fake_pf_json(_pf, *args):
                if args[1] == "session-status":
                    if "--request-id" in args:
                        rid = args[args.index("--request-id") + 1]
                        ctrl_dir = Path(args[args.index("--out") + 1])
                        n = status_polls.get(rid, 0) + 1
                        status_polls[rid] = n
                        if n == 1:
                            return 0, {"status": "accepted", "request_id": rid}
                        art_dir = ctrl_dir / "gray-control" / "artifacts" / rid
                        replay_doc, _checks, file_digests = _write_seg_files(art_dir, [(44, 20), (88, 40)], frame=950, gl_errors=0)
                        manifest_files = []
                        for fname in ("replay.json", "replay_summary.json", *replay_doc["files"]):
                            p = art_dir / fname
                            manifest_files.append({
                                "name": fname,
                                "path": f"gray-control/artifacts/{rid}/{fname}",
                                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                "bytes": p.stat().st_size,
                            })
                        (art_dir / "replay-manifest.json").write_text(json.dumps({
                            "schema": "phonefarm/gray-control-replay@1",
                            "label": "seg_1",
                            "path": f"gray-control/artifacts/{rid}",
                            "summary_path": f"gray-control/artifacts/{rid}/replay_summary.json",
                            "replay_manifest_path": f"gray-control/artifacts/{rid}/replay.json",
                            "files": manifest_files,
                        }))
                        (art_dir / "marker.json").write_text(json.dumps({"layer_loaded": True}))
                        return 0, {
                            "status": "completed",
                            "request_id": rid,
                            "result": {
                                "summary_path": f"gray-control/artifacts/{rid}/replay_summary.json",
                                "replay_manifest_path": f"gray-control/artifacts/{rid}/replay.json",
                            },
                        }
                    return 0, {"phase": "ready", "session_id": "gray-sess-1", "controller": {"actor_id": "agent", "epoch": 1}}
                if args[1] == "session-action":
                    req_file = Path(args[args.index("--request") + 1])
                    req = json.loads(req_file.read_text())
                    self.assertEqual(req["action"], "replay")
                    self.assertEqual(req["params"]["heights"], [20, 40])
                    return 0, {"status": "accepted", "request_id": req["request_id"]}
                return 1, {}

            def fake_adb(_serial, *args, binary=False, timeout=90):
                if binary:
                    return b"\x89PNGFAKE"
                cmd = args[1] if len(args) > 1 and args[0] == "shell" else " ".join(args)
                if cmd.startswith("pidof "):
                    return "22222"
                if "wm size" in cmd:
                    return "Physical size: 1272x2800"
                if "cat " in cmd and "gles_layer_out.json" in cmd:
                    return json.dumps({"frames": 100, "last_frame_draws": 151})
                return ""

            # Verify phonefarm_supports_gles_api() detects --api via unsupported --api message
            with mock.patch.object(roco_replay.subprocess, "run", return_value=mock.Mock(stdout="", stderr="unsupported --api invalid_probe_api")):
                self.assertTrue(roco_replay.phonefarm_supports_gles_api())
            with mock.patch.object(roco_replay.subprocess, "run", return_value=mock.Mock(stdout="", stderr="unknown option --api")):
                self.assertFalse(roco_replay.phonefarm_supports_gles_api())

            clock = [0.0]

            def fake_monotonic():
                clock[0] += 5.0
                return clock[0]

            with mock.patch.object(roco_replay, "phonefarm_supports_gles_api", return_value=True), \
                 mock.patch.object(roco_replay.subprocess, "Popen", side_effect=fake_popen), \
                 mock.patch.object(roco_replay.replay.ab, "pf_json", side_effect=fake_pf_json), \
                 mock.patch.object(roco_replay, "adb", side_effect=fake_adb), \
                 mock.patch.object(roco_replay.time, "sleep", return_value=None), \
                 mock.patch.object(roco_replay.time, "monotonic", side_effect=fake_monotonic):
                rc = roco_replay.capture(_base_args(None, direct_mount=False), out)

            self.assertEqual(rc, 0)
            rep = json.loads((out / "report.json").read_text())
            dev_seg = rep["frames"][0]["device_segment"]
            self.assertTrue(dev_seg.endswith("_seg_1"), dev_seg)
            self.assertEqual(status_polls.get(f"replay-{dev_seg}"), 2)
            self.assertEqual(len(captured_cmds), 1)
            self.assertIn("--api", captured_cmds[0])
            self.assertIn("gles", captured_cmds[0])
            self.assertIn("replay", captured_cmds[0])
            self.assertIn("gles_replay_heights=20,40", captured_cmds[0])
            self.assertTrue(rep["restored"])
            self.assertEqual(len(rep["frames"]), 1)
            self.assertEqual(rep["frames"][0]["frame"], 950)

            # Control dir lives outside roco_replay; every receipt path & hash stays readable,
            # while roco_replay itself has exactly one replay.json for release.py.
            ctrl_root = job_dir / "roco_replay_control"
            art_dir = ctrl_root / "gray-control" / "artifacts" / f"replay-{dev_seg}"
            rm = json.loads((art_dir / "replay-manifest.json").read_text())
            self.assertTrue((art_dir / "marker.json").is_file())
            self.assertTrue((ctrl_root / rm["summary_path"]).is_file())
            self.assertTrue((ctrl_root / rm["replay_manifest_path"]).is_file())
            for entry in rm["files"]:
                fp = ctrl_root / entry["path"]
                self.assertTrue(fp.is_file(), f"receipt artifact missing: {fp}")
                self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest(), entry["sha256"])
                seg_fp = out / "seg_1" / entry["name"]
                self.assertTrue(seg_fp.is_file())
                self.assertEqual(hashlib.sha256(seg_fp.read_bytes()).hexdigest(), entry["sha256"])
            self.assertEqual(len(list(out.rglob("replay.json"))), 1)

            # Release manifest + previews succeed directly on the managed capture output
            tpl = root / "template.json"
            tpl.write_text(json.dumps({
                "result_id": "roco-managed-test-v1",
                "title": "洛克王国世界托管测试",
                "labels": {"game_id": "com.tencent.nrc"},
                "dataset": {"name": "洛克王国世界新手湖", "version": "20261215", "purpose": "GLES托管四档测试"},
                "limitations": ["托管测试"],
            }), encoding="utf-8")
            pub_dir = root / "pub_managed"
            manifest = pub_dir / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir), "--out", str(manifest),
            ], check=True)
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "previews",
                "--manifest", str(manifest), "--job", str(job_dir),
            ], check=True)
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(len(doc["frames"]), 1)
            self.assertTrue((pub_dir / "frames/b2c3d4e5-950/88x40.tonemapped.original.png").is_file())

    def test_partial_install_and_partial_setprop_cleanup_and_verification(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libGLES_layer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF")

            # Case A: cp succeeds then chcon fails -> installed .so must be removed & verified
            for stuck_file in (False, True):
                out_a = root / f"out_chcon_{stuck_file}"
                out_a.mkdir()
                device_files = set()

                def fake_adb_chcon(_serial, *args, binary=False, timeout=90, _files=device_files, _stuck=stuck_file):
                    cmd = args[1] if len(args) > 1 and args[0] == "shell" else " ".join(args)
                    if cmd.startswith("getprop "):
                        return ""
                    if "dumpsys package" in cmd:
                        return "legacyNativeLibraryDir=/data/app/pkg/lib"
                    if "test ! -e" in cmd:
                        for f in _files:
                            if f in cmd:
                                return ""
                        return "absent"
                    if "resolve-activity" in cmd:
                        return "com.tencent.nrc/com.example.Main"
                    if "mkdir -p " in cmd:
                        _files.add(cmd.split("mkdir -p ", 1)[1].strip("'\""))
                        return ""
                    if "chcon " in cmd:
                        _files.add("/data/app/pkg/lib/arm64/libGLES_layer_refknobs.so")
                        raise subprocess.CalledProcessError(1, ["adb"])
                    if "rm -f " in cmd and "libGLES_layer_refknobs.so" in cmd:
                        if not _stuck:
                            _files.discard("/data/app/pkg/lib/arm64/libGLES_layer_refknobs.so")
                        return ""
                    if "rm -rf " in cmd and "roco-gles-" in cmd:
                        for f in list(_files):
                            if "roco-gles-" in f:
                                _files.discard(f)
                        return ""
                    return ""

                with mock.patch.object(roco_replay, "adb", side_effect=fake_adb_chcon):
                    rc = roco_replay.capture(_base_args(fake_so), out_a)
                self.assertEqual(rc, 1)
                rep = json.loads((out_a / "report.json").read_text())
                if not stuck_file:
                    self.assertNotIn("/data/app/pkg/lib/arm64/libGLES_layer_refknobs.so", device_files)
                    self.assertTrue(rep["restored"])
                else:
                    self.assertFalse(rep["restored"])

            # Case B: setprop writes first 2 props then fails on 3rd -> all props restored individually
            for stuck_prop in (False, True):
                out_b = root / f"out_prop_{stuck_prop}"
                out_b.mkdir()
                props = {}
                failed_once = [False]

                def fake_adb_prop(_serial, *args, binary=False, timeout=90, _props=props, _stuck=stuck_prop, _f=failed_once):
                    cmd = args[1] if len(args) > 1 and args[0] == "shell" else " ".join(args)
                    if cmd.startswith("getprop "):
                        return _props.get(cmd.split()[1], "")
                    if "dumpsys package" in cmd:
                        return "legacyNativeLibraryDir=/data/app/pkg/lib"
                    if "test ! -e" in cmd:
                        return "absent"
                    if "resolve-activity" in cmd:
                        return "com.tencent.nrc/com.example.Main"
                    if "setprop " in cmd:
                        parts = [p.strip() for p in cmd.split("&&")]
                        if len(parts) > 2 and not _f[0]:
                            _f[0] = True
                            for p in parts[:2]:
                                toks = p.split()
                                _props[toks[1]] = toks[2].strip("'\"") if len(toks) >= 3 else ""
                            raise subprocess.CalledProcessError(1, ["adb"])
                        for p in parts:
                            toks = p.split()
                            if len(toks) >= 2 and toks[0] == "setprop":
                                val = toks[2].strip("'\"") if len(toks) >= 3 else ""
                                if _stuck and toks[1] == "debug.knobs.gles_target" and val == "":
                                    continue
                                _props[toks[1]] = val
                        return ""
                    return ""

                with mock.patch.object(roco_replay, "adb", side_effect=fake_adb_prop):
                    rc = roco_replay.capture(_base_args(fake_so), out_b)
                self.assertEqual(rc, 1)
                rep = json.loads((out_b / "report.json").read_text())
                if not stuck_prop:
                    self.assertEqual(props.get("debug.knobs.gles_target"), "")
                    self.assertEqual(props.get("debug.knobs.gles_replay"), "")
                    self.assertTrue(rep["restored"])
                else:
                    self.assertFalse(rep["restored"])

    def test_direct_mount_refuses_preexisting_marker_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libGLES_layer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF")
            out = root / "out"
            out.mkdir()
            cmds = []

            def fake_adb(_serial, *args, binary=False, timeout=90):
                cmd = args[1] if len(args) > 1 and args[0] == "shell" else " ".join(args)
                cmds.append(cmd)
                if cmd.startswith("getprop "):
                    return ""
                if "dumpsys package" in cmd:
                    return "legacyNativeLibraryDir=/data/app/pkg/lib"
                if "gles_layer_out.json" in cmd and "test ! -e" in cmd:
                    return ""  # marker already exists!
                if "test ! -e" in cmd:
                    return "absent"
                return ""

            with mock.patch.object(roco_replay, "adb", side_effect=fake_adb):
                rc = roco_replay.capture(_base_args(fake_so), out)
            self.assertEqual(rc, 1)
            self.assertFalse(any("rm -f" in c for c in cmds), cmds)
            self.assertFalse(any("force-stop" in c for c in cmds), cmds)
            rep = json.loads((out / "report.json").read_text())
            self.assertIn("pre-existing GLES marker", rep["error"])

    def test_reused_segment_dir_and_unacquired_stale_raw_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. validate_segment rejects file present on disk but not in acquired_files
            seg = root / "seg_stale"
            replay_doc, _, _ = _write_seg_files(seg, [(44, 20), (88, 40)], frame=901)
            all_names = {"replay.json", "replay_summary.json", *replay_doc["files"]}
            missing_one = replay_doc["files"][-1]
            acquired_incomplete = all_names - {missing_one}
            with self.assertRaisesRegex(RuntimeError, f"not acquired in this run: {missing_one}"):
                roco_replay.validate_segment("seg_stale", seg, (20, 40), False, acquired_files=acquired_incomplete)

            # 2. capture rejects non-empty output dir BEFORE writing report.json or title.png,
            #    preserving prior capture's report, screenshots, and release.py manifest scene.
            job_dir = root / "c3d4e5f6a1b2"
            out = job_dir / "roco_replay"
            seg1 = out / "seg_1"
            replay_doc1, checks1, digests1 = _write_seg_files(seg1, [(44, 20), (88, 40)], frame=902)
            orig_title = b"\x89PNG_ORIG_TITLE"
            (out / "title.png").write_bytes(orig_title)
            orig_report = {
                "package": roco_replay.PACKAGE,
                "sig": roco_replay.DEFAULT_SIG,
                "pass_signature": roco_replay.DEFAULT_SIG,
                "api": "gles",
                "samples": 4,
                "row_order": "top_first",
                "attachment_roles": dict(roco_replay.ATTACHMENT_ROLES),
                "height_tiers": [20, 40],
                "heights": [20, 40],
                "scene": "新手湖",
                "frames": [{
                    "segment": "seg_1",
                    "frame": 902,
                    "replay": replay_doc1,
                    "files": digests1,
                    "checks": checks1,
                }],
                "restored": True,
            }
            orig_report_bytes = json.dumps(orig_report, ensure_ascii=False, indent=2).encode("utf-8")
            (out / "report.json").write_bytes(orig_report_bytes)

            fake_so = root / "libGLES_layer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF")
            adb_calls = []

            with mock.patch.object(roco_replay, "adb", side_effect=lambda *_a, **_kw: adb_calls.append(_a) or ""):
                rc = roco_replay.capture(_base_args(fake_so, scene="错误新场景", stay_title=True), out)
            self.assertEqual(rc, 1)
            self.assertEqual(adb_calls, [])
            self.assertEqual((out / "report.json").read_bytes(), orig_report_bytes)
            self.assertEqual((out / "title.png").read_bytes(), orig_title)

            # main() also refuses reusing an existing run directory directly (--run-dir or --out pointing at it)
            for flag in ("--run-dir", "--out"):
                with mock.patch.object(roco_replay.replay, "lock_fds", return_value=[3]), \
                     mock.patch.object(sys, "argv", ["roco_replay.py", "TESTSER", "--direct-mount", "--so", str(fake_so), "--scene", "错误新场景", flag, str(out)]):
                    rc_main = roco_replay.main()
                self.assertEqual(rc_main, 1)
                self.assertEqual((out / "report.json").read_bytes(), orig_report_bytes)
                self.assertEqual((out / "title.png").read_bytes(), orig_title)

            # release.py manifest still publishes the original capture with original scene
            tpl = root / "template_retry.json"
            tpl.write_text(json.dumps({
                "result_id": "roco-retry-test-v1",
                "title": "洛克王国重试保护测试",
                "labels": {"game_id": "com.tencent.nrc"},
                "dataset": {"name": "洛克王国世界新手湖", "version": "20261215", "purpose": "重试保护"},
                "limitations": ["测试"],
            }), encoding="utf-8")
            manifest = root / "pub_retry" / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir), "--out", str(manifest),
            ], check=True)
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(len(doc["frames"]), 1)
            self.assertEqual(doc["frames"][0]["scene"], "新手湖")

    def _make_fake_burst_device_files(self, dev_bdir, tiers, frames=(1000, 1001, 1002), gap_at=None, gl_errors=0, err=""):
        dev_bdir.mkdir(parents=True, exist_ok=True)
        rows = ["seq,frame,t_ns,dt_ns,gap_before,file,write_us"]
        t0 = 2435000000000000
        dt_step = 200000000
        total_raw = 0
        for idx, fnum in enumerate(frames):
            ts = t0 + idx * dt_step
            dt = 0 if idx == 0 else dt_step
            raw_files = []
            for w, h in tiers:
                for suffix, ch, data in [
                    ("t_a0", "tonemapped", _make_top_bright_rgba8(w, h)),
                    ("l_a0", "lit_hdr", _make_top_bright_hdr(w, h)),
                    ("g_a3", "depth", _make_top_near_depth(w, h)),
                ]:
                    name = f"f{fnum:010d}_replay_{suffix}_{w}x{h}.raw"
                    (dev_bdir / name).write_bytes(data)
                    raw_files.append(name)
                    total_raw += len(data)
            mname = f"f{fnum:010d}.replay.json"
            mdoc = {
                "frame": fnum,
                "present_ns": ts,
                "interval_ns": dt,
                "wall_ns": 1797367000000000000 + idx * dt_step,
                "fence_ok": True,
                "native_size": list(tiers[0]),
                "row_order": "top_first",
                "gl_errors": 0,
                "preexisting_gl_errors": 0,
                "files": raw_files,
            }
            (dev_bdir / mname).write_text(json.dumps(mdoc), encoding="utf-8")
            gb = 1 if gap_at == fnum else 0
            rows.append(f"{idx},{fnum},{ts},{dt},{gb},{mname},72000")
        (dev_bdir / "index.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        summary = {
            "schema": "gles_refknobs/burst_summary@1",
            "tag": "burst",
            "mode": "unified_rec_replay_p02_p06_p22",
            "burst_requested": len(frames),
            "first_frame": frames[0],
            "last_frame": frames[-1],
            "replay_frames_written": len(frames),
            "replay_bytes_written": total_raw,
            "peak_frames_inflight": 1,
            "gl_errors": gl_errors,
            "preexisting_gl_errors": 1,
            "native_size": list(tiers[0]),
            "err": err,
        }
        (dev_bdir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        return summary

    def test_burst_managed_session_end_to_end_and_release(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "b1c2d3e4f5a6"
            out = job_dir / "roco_replay"
            ctrl = job_dir / "roco_replay_control"
            base_wall = 1797367000000000000
            dev_base = root / "fake_device_base"
            dev_bdir = dev_base / "burst"
            tiers = [(44, 20), (88, 40)]
            self._make_fake_burst_device_files(dev_bdir, tiers, frames=(1000, 1001, 1002))

            events = []
            summary_probes = [0]
            sess_cmd_seen = []
            rm_rf_seen = []
            swipe_clock = [base_wall + 50_000_000]  # inside [first_wall_ns, last_wall_ns] = [base_wall, base_wall+400ms]

            class FakeProc:
                def __init__(self, cmd, **_kw):
                    sess_cmd_seen.extend(cmd)
                    self._rc = None

                def poll(self):
                    return self._rc

                def send_signal(self, _sig):
                    events.append("stop_session")
                    self._rc = 0
                    (ctrl / "session-control.json").write_text(
                        json.dumps({"recovery": {"status": "reported_complete"}}),
                        encoding="utf-8",
                    )

                def wait(self, timeout=None):
                    self._rc = 0
                    return 0

            def _map_dev_path(p):
                if "/burst/" in p:
                    return dev_bdir / p.split("/burst/", 1)[1]
                if p.endswith("/burst"):
                    return dev_bdir
                return dev_base

            def fake_adb(_serial, *args, binary=False, timeout=90):
                if binary:
                    return b"\x89PNG"
                cmd = args[1] if len(args) > 1 and args[0] == "shell" else " ".join(args)
                if cmd.startswith("su -c "):
                    inner = roco_replay.shlex.split(cmd)[2]
                else:
                    inner = cmd
                if "test ! -e" in inner and "rb_" in inner:
                    return "absent" if not dev_base.exists() else ""
                if "pidof" in inner:
                    return "33333"
                if "wm size" in inner:
                    return "Physical size: 1272x2800"
                if "gles_layer_out.json" in inner:
                    return json.dumps({"frames": 100, "last_frame_draws": 220})
                if "setprop debug.knobs.gles_replay_go burst" in inner:
                    events.append("trigger_burst")
                    return str(base_wall - 10_000_000)
                if "input swipe" in inner:
                    events.append("swipe")
                    t0 = swipe_clock[0]
                    t1 = t0 + 80_000_000
                    swipe_clock[0] = t1 + 20_000_000
                    return f"{t0} {t1}"
                if "refused.json" in inner:
                    return ""
                if "test -e" in inner and "summary.json" in inner:
                    summary_probes[0] += 1
                    if summary_probes[0] >= 3 and "swipe" in events:
                        return "yes"
                    return ""
                if inner.startswith("ls -1A "):
                    names = sorted(p.name for p in dev_bdir.iterdir())
                    return "\n".join(names + ["__ROCO_LS_OK__"])
                if inner.startswith("rm -f "):
                    for tok in roco_replay.shlex.split(inner)[2:]:
                        _map_dev_path(tok).unlink(missing_ok=True)
                    events.append("rm_verified")
                    return ""
                if inner.startswith("rmdir "):
                    target = _map_dev_path(roco_replay.shlex.split(inner)[1])
                    try:
                        target.rmdir()
                    except OSError as exc:
                        raise subprocess.CalledProcessError(1, ["adb"], stderr=str(exc)) from exc
                    return ""
                if "if [ -e " in inner and "rmdir " in inner:
                    if dev_base.exists():
                        try:
                            dev_base.rmdir()
                        except OSError as exc:
                            raise subprocess.CalledProcessError(1, ["adb"], stderr=str(exc)) from exc
                    return ""
                if "rm -rf " in inner:
                    rm_rf_seen.append(inner)
                    return ""
                if "logcat" in inner:
                    return "BURST DONE"
                return ""

            def fake_pull(_serial, _directory, local, names):
                events.append("pull:" + (names[0] if names else ""))
                # Ensure session was stopped BEFORE pulling any burst files!
                self.assertIn("stop_session", events)
                for n in names:
                    src = dev_bdir / n
                    if not src.is_file():
                        raise RuntimeError(f"missing on device: {n}")
                    (Path(local) / n).write_bytes(src.read_bytes())
                return set(names)

            args = _base_args(None, direct_mount=False, burst=3, burst_motion="pan", scene="星月村广场")
            # Pre-start with dev_base absent until trigger creates dev_bdir (simulate clean preflight)
            staged_files = {p.name: p.read_bytes() for p in dev_bdir.iterdir()}
            for p in list(dev_bdir.iterdir()):
                p.unlink()
            dev_bdir.rmdir()
            dev_base.rmdir()

            orig_fake_adb = fake_adb

            def fake_adb_with_trigger(_serial, *a, binary=False, timeout=90):
                cmd = a[1] if len(a) > 1 and a[0] == "shell" else " ".join(a)
                if "setprop debug.knobs.gles_replay_go burst" in cmd:
                    dev_bdir.mkdir(parents=True, exist_ok=True)
                    for fname, data in staged_files.items():
                        (dev_bdir / fname).write_bytes(data)
                return orig_fake_adb(_serial, *a, binary=binary, timeout=timeout)

            with mock.patch.object(roco_replay, "phonefarm_supports_gles_api", return_value=True), \
                 mock.patch.object(roco_replay.subprocess, "Popen", side_effect=FakeProc), \
                 mock.patch.object(roco_replay.replay.ab, "pf_json", return_value=(0, {"phase": "ready", "session_id": "s1"})), \
                 mock.patch.object(roco_replay, "adb", side_effect=fake_adb_with_trigger), \
                 mock.patch.object(roco_replay, "pull_files_staged", side_effect=fake_pull):
                rc = roco_replay.capture(args, out)

            self.assertEqual(rc, 0)
            self.assertIn("--mode", sess_cmd_seen)
            self.assertEqual(sess_cmd_seen[sess_cmd_seen.index("--mode") + 1], "probe")
            self.assertIn("--keep-prop", sess_cmd_seen)
            self.assertIn("gles_replay_burst=3", sess_cmd_seen)
            self.assertEqual(rm_rf_seen, [])
            self.assertFalse(dev_base.exists())

            rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertTrue(rep["restored"])
            self.assertEqual(rep["burst"], 3)
            self.assertEqual(rep["burst_motion"], "pan")
            self.assertGreaterEqual(rep["burst_motion_actions"], 1)
            self.assertEqual(rep["burst_motion_window_wall_ns"]["first_frame"], base_wall)
            self.assertEqual(rep["burst_motion_window_wall_ns"]["last_frame"], base_wall + 400_000_000)
            self.assertEqual([f["frame"] for f in rep["frames"]], [1000, 1001, 1002])
            self.assertEqual(rep["timing"]["frames"], 3)
            self.assertEqual(rep["timing"]["median_ms"], 200.0)

            # Full release.py manifest + previews integration on burst output
            tpl = root / "tpl_burst.json"
            tpl.write_text(json.dumps({
                "result_id": "roco-burst-test-v1",
                "title": "洛克王国连拍测试",
                "labels": {"game_id": "com.tencent.nrc"},
                "dataset": {"name": "洛克王国连拍测试", "version": "20261215", "purpose": "连拍测试"},
                "limitations": ["测试"],
            }), encoding="utf-8")
            pub_dir = root / "pub_burst"
            manifest = pub_dir / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir), "--out", str(manifest),
            ], check=True)
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(len(doc["frames"]), 3)
            self.assertEqual(doc["timing"]["source"], "job:b1c2d3e4f5a6:roco_replay/burst/index.csv")
            self.assertIn("eglSwapBuffers", doc["timing"]["present_ns"])
            self.assertEqual(len(doc["segments"]), 1)
            self.assertEqual([f["frame"] for f in doc["frames"]], [1000, 1001, 1002])
            self.assertEqual([f["elapsed_ns"] for f in doc["frames"]], [0, 200000000, 400000000])
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "previews",
                "--manifest", str(manifest), "--job", str(job_dir), "--legacy-previews",
            ], check=True)
            prev = json.loads((pub_dir / "previews.json").read_text(encoding="utf-8"))
            self.assertEqual(len(prev["frames"]), 3)

    def test_burst_rejects_discontinuity_refusal_and_unrestored_release(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tiers = [(44, 20)]

            # Case 1: gap_before=1 in index.csv fails closed and preserves device dir
            dev_gap = root / "dev_gap"
            self._make_fake_burst_device_files(dev_gap, tiers, frames=(200, 201), gap_at=201)
            out_gap = root / "job_gap" / "roco_replay"
            ctrl_gap = root / "job_gap" / "roco_replay_control"

            class FakeProcSimple:
                def __init__(self, *_a, **_kw):
                    self._rc = None
                def poll(self):
                    return self._rc
                def send_signal(self, _s):
                    self._rc = 0
                    (ctrl_gap / "session-control.json").write_text(json.dumps({"recovery": {"status": "reported_complete"}}))
                def wait(self, timeout=None):
                    return 0

            def fake_adb_gap(_s, *args, binary=False, timeout=90):
                if binary:
                    return b"\x89PNG"
                cmd = " ".join(args)
                if "test ! -e" in cmd:
                    return "absent"
                if "pidof" in cmd:
                    return "44444"
                if "wm size" in cmd:
                    return "Physical size: 1272x2800"
                if "gles_layer_out.json" in cmd:
                    return json.dumps({"frames": 50, "last_frame_draws": 180})
                if "setprop debug.knobs.gles_replay_go burst" in cmd:
                    return "1797366999990000000"
                if "refused.json" in cmd:
                    return ""
                if "test -e" in cmd and "summary.json" in cmd:
                    return "yes"
                if "ls -1A " in cmd:
                    return "\n".join(sorted(p.name for p in dev_gap.iterdir()) + ["__ROCO_LS_OK__"])
                return ""

            def fake_pull_gap(_s, _d, local, names):
                for n in names:
                    (Path(local) / n).write_bytes((dev_gap / n).read_bytes())
                return set(names)

            with mock.patch.object(roco_replay, "phonefarm_supports_gles_api", return_value=True), \
                 mock.patch.object(roco_replay.subprocess, "Popen", side_effect=FakeProcSimple), \
                 mock.patch.object(roco_replay.replay.ab, "pf_json", return_value=(0, {"phase": "ready", "session_id": "s2"})), \
                 mock.patch.object(roco_replay, "adb", side_effect=fake_adb_gap), \
                 mock.patch.object(roco_replay, "pull_files_staged", side_effect=fake_pull_gap):
                rc = roco_replay.capture(_base_args(None, direct_mount=False, heights=(20,), burst=2, burst_motion="static"), out_gap)
            self.assertEqual(rc, 1)
            rep_gap = json.loads((out_gap / "report.json").read_text())
            self.assertIn("discontinuity", rep_gap["error"])
            self.assertIn("preserved_device_dir", rep_gap)

            # Case 2: release_manifest refuses to publish a failed or unrestored Roco burst report
            job_bad = root / "d4e5f6a1b2c3"
            out_bad = job_bad / "roco_replay"
            out_bad.mkdir(parents=True)
            (out_bad / "report.json").write_text(json.dumps({
                "package": roco_replay.PACKAGE,
                "sig": roco_replay.DEFAULT_SIG,
                "heights": [20],
                "height_tiers": [20],
                "scene": "测试",
                "burst": 2,
                "restored": False,
                "frames": [],
            }))
            tpl = root / "tpl_bad.json"
            tpl.write_text(json.dumps({
                "result_id": "roco-bad-v1",
                "title": "坏连拍",
                "labels": {"game_id": "com.tencent.nrc"},
                "dataset": {"name": "坏连拍", "version": "20261215", "purpose": "测试"},
                "limitations": ["测试"],
            }))
            res = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_bad), "--out", str(root / "bad_m.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("restored=true", res.stderr + res.stdout)

    def test_pull_files_staged_sha_mismatch_and_cleanup_error(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            dst = root / "dst"
            src.mkdir()
            payload = b"hello roco burst payload"
            (src / "a.raw").write_bytes(payload)
            good_sha = hashlib.sha256(payload).hexdigest()
            bad_sha = "0" * 64
            stage_cleaned = []

            def make_fake_adb(sha_to_report, fail_cleanup=False):
                def _fake_adb(_serial, *args, binary=False, timeout=90):
                    cmd = " ".join(args)
                    if "stat -c" in cmd:
                        return f"{len(payload)} a.raw"
                    if "sha256sum" in cmd:
                        return f"{sha_to_report}  a.raw"
                    if "rm -rf" in cmd and "roco_pull_" in cmd:
                        if fail_cleanup:
                            raise subprocess.CalledProcessError(1, ["adb"], stderr="rm failed")
                        stage_cleaned.append(cmd)
                        return ""
                    return ""
                return _fake_adb

            def fake_sub_pull(cmd, **_kw):
                tmp_dst = Path(cmd[-1])
                (tmp_dst / "a.raw").write_bytes(payload)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            # 1. Good pull succeeds & cleans stage
            with mock.patch.object(roco_replay, "adb", side_effect=make_fake_adb(good_sha)), \
                 mock.patch.object(roco_replay.subprocess, "run", side_effect=fake_sub_pull):
                got = roco_replay.pull_files_staged("SER", "/data/dev", dst, ["a.raw"])
            self.assertEqual(got, {"a.raw"})
            self.assertEqual((dst / "a.raw").read_bytes(), payload)
            self.assertEqual(len(stage_cleaned), 1)

            # 2. SHA-256 mismatch aborts before os.replace (dst2 stays empty)
            dst2 = root / "dst2"
            with mock.patch.object(roco_replay, "adb", side_effect=make_fake_adb(bad_sha)), \
                 mock.patch.object(roco_replay.subprocess, "run", side_effect=fake_sub_pull):
                with self.assertRaisesRegex(RuntimeError, "sha256 mismatch"):
                    roco_replay.pull_files_staged("SER", "/data/dev", dst2, ["a.raw"])
            self.assertFalse((dst2 / "a.raw").exists())

            # 3. Stage cleanup failure raises StageCleanupError
            dst3 = root / "dst3"
            with mock.patch.object(roco_replay, "adb", side_effect=make_fake_adb(good_sha, fail_cleanup=True)), \
                 mock.patch.object(roco_replay.subprocess, "run", side_effect=fake_sub_pull):
                with self.assertRaises(roco_replay.StageCleanupError):
                    roco_replay.pull_files_staged("SER", "/data/dev", dst3, ["a.raw"])

    def _run_simulated_burst_fs(
        self,
        root,
        case_name,
        *,
        tiers=((44, 20),),
        frames=(1000, 1001),
        burst_motion="static",
        extra_files=None,
        ls_omit=(),
        ls_drop_sentinel=False,
        refused_payload=None,
        trigger_wall_ns=1797366999990000000,
        swipe_windows=(),
        summary_delay_polls=0,
    ):
        job_dir = root / case_name
        out = job_dir / "roco_replay"
        ctrl = job_dir / "roco_replay_control"
        dev_base = root / f"dev_{case_name}"
        dev_bdir = dev_base / "burst"
        staged = {}
        if refused_payload is None:
            self._make_fake_burst_device_files(dev_bdir, tiers, frames=frames)
        else:
            dev_bdir.mkdir(parents=True, exist_ok=True)
            (dev_bdir / "refused.json").write_text(refused_payload, encoding="utf-8")
        for fname, data in (extra_files or {}).items():
            (dev_bdir / fname).write_bytes(data)
        for p in list(dev_bdir.iterdir()):
            staged[p.name] = p.read_bytes()
            p.unlink()
        dev_bdir.rmdir()
        dev_base.rmdir()

        polls = [0]
        swipe_idx = [0]
        swipes_run = [0]

        class FakeProc:
            def __init__(self, *_a, **_kw):
                self._rc = None

            def poll(self):
                return self._rc

            def send_signal(self, _s):
                self._rc = 0
                (ctrl / "session-control.json").write_text(
                    json.dumps({"recovery": {"status": "reported_complete"}}),
                    encoding="utf-8",
                )

            def wait(self, timeout=None):
                self._rc = 0
                return 0

        def _map_path(p):
            if "/burst/" in p:
                return dev_bdir / p.split("/burst/", 1)[1]
            if p.endswith("/burst"):
                return dev_bdir
            return dev_base

        def fake_adb(_serial, *args, binary=False, timeout=90):
            if binary:
                return b"\x89PNG"
            cmd = args[1] if len(args) > 1 and args[0] == "shell" else " ".join(args)
            inner = roco_replay.shlex.split(cmd)[2] if cmd.startswith("su -c ") else cmd
            if "test ! -e" in inner and "rb_" in inner:
                return "absent" if not dev_base.exists() else ""
            if "pidof" in inner:
                return "55555"
            if "wm size" in inner:
                return "Physical size: 1272x2800"
            if "gles_layer_out.json" in inner:
                return json.dumps({"frames": 80, "last_frame_draws": 190})
            if "setprop debug.knobs.gles_replay_go burst" in inner:
                dev_bdir.mkdir(parents=True, exist_ok=True)
                for fname, data in staged.items():
                    (dev_bdir / fname).write_bytes(data)
                return str(trigger_wall_ns)
            if "input swipe" in inner:
                i = swipe_idx[0]
                swipe_idx[0] += 1
                swipes_run[0] += 1
                if i < len(swipe_windows):
                    t0, t1 = swipe_windows[i]
                elif swipe_windows:
                    t0, t1 = swipe_windows[-1]
                else:
                    t0, t1 = trigger_wall_ns + 50_000_000, trigger_wall_ns + 100_000_000
                return f"{t0} {t1}"
            if "test -e" in inner and "refused.json" in inner:
                return "yes" if (dev_bdir / "refused.json").exists() else ""
            if "test -e" in inner and "summary.json" in inner:
                polls[0] += 1
                if polls[0] <= summary_delay_polls:
                    return ""
                return "yes" if (dev_bdir / "summary.json").exists() else ""
            if inner.startswith("ls -1A "):
                names = sorted(p.name for p in dev_bdir.iterdir() if p.name not in ls_omit)
                if not ls_drop_sentinel:
                    names.append("__ROCO_LS_OK__")
                return "\n".join(names)
            if inner.startswith("rm -f "):
                for tok in roco_replay.shlex.split(inner)[2:]:
                    _map_path(tok).unlink(missing_ok=True)
                return ""
            if inner.startswith("rmdir "):
                target = _map_path(roco_replay.shlex.split(inner)[1])
                try:
                    target.rmdir()
                except OSError as exc:
                    raise subprocess.CalledProcessError(1, ["adb"], stderr=str(exc)) from exc
                return ""
            if "if [ -e " in inner and "rmdir " in inner:
                if dev_base.exists():
                    try:
                        dev_base.rmdir()
                    except OSError as exc:
                        raise subprocess.CalledProcessError(1, ["adb"], stderr=str(exc)) from exc
                return ""
            return ""

        def fake_pull(_serial, _directory, local, names):
            for n in names:
                src = dev_bdir / n
                if not src.is_file():
                    raise RuntimeError(f"device file missing: {n}")
                (Path(local) / n).write_bytes(src.read_bytes())
            return set(names)

        args = _base_args(
            None,
            direct_mount=False,
            stay_title=True,
            heights=tuple(h for _, h in tiers),
            burst=len(frames),
            burst_motion=burst_motion,
        )
        with mock.patch.object(roco_replay, "phonefarm_supports_gles_api", return_value=True), \
             mock.patch.object(roco_replay.subprocess, "Popen", side_effect=FakeProc), \
             mock.patch.object(roco_replay.replay.ab, "pf_json", return_value=(0, {"phase": "ready", "session_id": "s"})), \
             mock.patch.object(roco_replay, "adb", side_effect=fake_adb), \
             mock.patch.object(roco_replay, "pull_files_staged", side_effect=fake_pull):
            rc = roco_replay.capture(args, out)
        rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
        return rc, rep, job_dir, dev_base, dev_bdir, swipes_run[0]

    def test_burst_preserves_unverified_device_files_on_extra_raw_or_ls_omission(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            extra_name = "f0000001002_replay_t_a0_44x20.raw"
            extra_payload = _make_top_bright_rgba8(44, 20)

            # A. Extra unreferenced raw listed by ls -> fails before deleting anything; extra & all files preserved
            rc_a, rep_a, _, _, bdir_a, _ = self._run_simulated_burst_fs(
                root, "extra_listed", extra_files={extra_name: extra_payload}
            )
            self.assertEqual(rc_a, 1)
            self.assertIn("directory mismatch", rep_a["error"])
            self.assertIn("preserved_device_dir", rep_a)
            self.assertTrue((bdir_a / extra_name).is_file())
            self.assertEqual((bdir_a / extra_name).read_bytes(), extra_payload)
            self.assertTrue((bdir_a / "summary.json").is_file())

            # B. Extra unreferenced raw silently omitted by ls (exit 0) -> rmdir fails, extra raw preserved!
            rc_b, rep_b, _, _, bdir_b, _ = self._run_simulated_burst_fs(
                root, "extra_hidden_from_ls", extra_files={extra_name: extra_payload}, ls_omit=(extra_name,)
            )
            self.assertEqual(rc_b, 1)
            self.assertIn("rmdir burst dir", rep_b["error"])
            self.assertIn("preserved_device_dir", rep_b)
            self.assertTrue((bdir_b / extra_name).is_file())
            self.assertEqual((bdir_b / extra_name).read_bytes(), extra_payload)

            # C. ls silently omits summary.json (exit 0) -> fails closed, preserves device files, local verified copy kept
            rc_c, rep_c, jdir_c, _, bdir_c, _ = self._run_simulated_burst_fs(
                root, "ls_omits_summary", ls_omit=("summary.json",)
            )
            self.assertEqual(rc_c, 1)
            self.assertIn("summary.json", rep_c["error"])
            self.assertIn("preserved_device_dir", rep_c)
            self.assertTrue((bdir_c / "summary.json").is_file())
            self.assertTrue((jdir_c / "roco_replay" / "burst" / "summary.json").is_file())

            # D. Truncated ls output (missing completion sentinel) -> fails closed & preserves device files
            rc_d, rep_d, _, _, bdir_d, _ = self._run_simulated_burst_fs(
                root, "ls_truncated", ls_drop_sentinel=True
            )
            self.assertEqual(rc_d, 1)
            self.assertIn("incomplete directory listing", rep_d["error"])
            self.assertIn("preserved_device_dir", rep_d)
            self.assertTrue((bdir_d / "summary.json").is_file())

    def test_burst_refusal_preserves_raw_files_and_cleans_sole_refused_json(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_map = {
                f"f000000100{i}_replay_{s}_44x20.raw": _make_top_bright_rgba8(44, 20)
                for i in (0, 1)
                for s in ("t_a0", "l_a0", "g_a3")
            }

            # A. Refusal dir containing refused.json + 6 raw files (listed) -> all 6 raw files preserved
            rc_a, rep_a, jdir_a, _, bdir_a, _ = self._run_simulated_burst_fs(
                root, "refused_with_raws", refused_payload='{"reason":"low_disk"}', extra_files=raw_map
            )
            self.assertEqual(rc_a, 1)
            self.assertIn("burst refused", rep_a["error"])
            self.assertIn("preserved_device_dir", rep_a)
            self.assertTrue((jdir_a / "roco_replay" / "burst" / "refused.json").is_file())
            for fname, payload in raw_map.items():
                self.assertTrue((bdir_a / fname).is_file(), f"raw lost on refusal: {fname}")
                self.assertEqual((bdir_a / fname).read_bytes(), payload)

            # B. Refusal dir containing refused.json + 6 raw files hidden from ls -> rmdir fails, all 6 raw preserved
            rc_b, rep_b, _, _, bdir_b, _ = self._run_simulated_burst_fs(
                root,
                "refused_with_hidden_raws",
                refused_payload='{"reason":"low_disk"}',
                extra_files=raw_map,
                ls_omit=tuple(raw_map.keys()),
            )
            self.assertEqual(rc_b, 1)
            self.assertIn("burst refused", rep_b["error"])
            self.assertIn("preserved_device_dir", rep_b)
            for fname, payload in raw_map.items():
                self.assertTrue((bdir_b / fname).is_file(), f"hidden raw lost on refusal: {fname}")
                self.assertEqual((bdir_b / fname).read_bytes(), payload)

            # C. Clean refusal (only refused.json in bdir) -> local copy saved, device dirs removed via rmdir
            rc_c, rep_c, jdir_c, base_c, _, _ = self._run_simulated_burst_fs(
                root, "refused_clean", refused_payload='{"reason":"insufficient_storage"}'
            )
            self.assertEqual(rc_c, 1)
            self.assertIn("burst refused", rep_c["error"])
            self.assertNotIn("preserved_device_dir", rep_c)
            self.assertTrue(rep_c["restored"])
            self.assertFalse(base_c.exists())
            self.assertTrue((jdir_c / "roco_replay" / "burst" / "refused.json").is_file())

    def test_burst_motion_rejects_late_input_after_last_present_while_summary_delayed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Frame wall_ns range in _make_fake_burst_device_files for 3 frames is:
            #   first_wall_ns = 1797367000_000_000_000
            #   last_wall_ns  = 1797367000_400_000_000
            # Simulate last present completing BEFORE first swipe (+61ms after last_wall_ns),
            # while summary.json stays absent across multiple polls.
            last_wall = 1797367000_400_000_000
            late_windows = [
                (last_wall + 61_000_000, last_wall + 120_000_000),
                (last_wall + 150_000_000, last_wall + 210_000_000),
                (last_wall + 240_000_000, last_wall + 300_000_000),
            ]
            rc, rep, job_dir, _, bdir, swipes_run = self._run_simulated_burst_fs(
                root,
                "late_motion",
                frames=(1000, 1001, 1002),
                burst_motion="pan",
                trigger_wall_ns=last_wall + 10_000_000,  # trigger even returned after last present
                swipe_windows=late_windows,
                summary_delay_polls=4,
            )
            self.assertEqual(rc, 1)
            self.assertGreaterEqual(swipes_run, 1)
            self.assertIn("0 actions confirmed within capture frame window", rep["error"])
            self.assertIn("preserved_device_dir", rep)
            self.assertTrue((bdir / "summary.json").is_file())

            # Also test swipe that started just before last_wall_ns but finished AFTER last_wall_ns
            straddle_windows = [
                (last_wall - 10_000_000, last_wall + 90_000_000),
            ]
            rc2, rep2, _, _, bdir2, _ = self._run_simulated_burst_fs(
                root,
                "straddle_motion",
                frames=(1000, 1001, 1002),
                burst_motion="pan",
                trigger_wall_ns=1797366999_990_000_000,
                swipe_windows=straddle_windows,
                summary_delay_polls=3,
            )
            self.assertEqual(rc2, 1)
            self.assertIn("0 actions confirmed within capture frame window", rep2["error"])
            self.assertIn("preserved_device_dir", rep2)
            self.assertTrue((bdir2 / "summary.json").is_file())

            # Release manifest refuses to publish the rejected late-motion burst
            tpl = root / "tpl_late.json"
            tpl.write_text(json.dumps({
                "result_id": "roco-late-v1",
                "title": "迟滞运动拒收测试",
                "labels": {"game_id": "com.tencent.nrc"},
                "dataset": {"name": "迟滞测试", "version": "20261215", "purpose": "测试"},
                "limitations": ["测试"],
            }), encoding="utf-8")
            res = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir), "--out", str(root / "late_m.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0)

    def test_burst_single_frame_requires_static_before_touching_device(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. CLI main() rejects --burst 1 with default pan and explicit walk/run BEFORE lease/device access
            for extra in ([], ["--burst-motion", "walk"], ["--burst-motion", "run"]):
                res = subprocess.run(
                    [sys.executable, str(HERE / "roco_replay.py"), "TESTSER", "--burst", "1", *extra],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res.returncode, 2)
                self.assertIn("--burst-motion static", res.stderr)

            # 2. Programmatic capture() rejects burst=1 + motion BEFORE any adb / phonefarm call
            adb_calls = []
            popen_calls = []
            out = root / "out_b1_pan"
            with mock.patch.object(roco_replay, "adb", side_effect=lambda *_a, **_kw: adb_calls.append(_a) or ""), \
                 mock.patch.object(roco_replay.subprocess, "Popen", side_effect=lambda *_a, **_kw: popen_calls.append(_a)):
                rc = roco_replay.capture(_base_args(None, direct_mount=False, burst=1, burst_motion="pan"), out)
            self.assertEqual(rc, 1)
            self.assertEqual(adb_calls, [])
            self.assertEqual(popen_calls, [])
            self.assertFalse(out.exists())

            # 3. burst=1 + static succeeds cleanly and cleans device dir
            rc_s, rep_s, _, base_s, _, _ = self._run_simulated_burst_fs(
                root, "single_frame_static", frames=(1000,), burst_motion="static"
            )
            self.assertEqual(rc_s, 0)
            self.assertTrue(rep_s["restored"])
            self.assertEqual(len(rep_s["frames"]), 1)
            self.assertFalse(base_s.exists())

    def test_burst_capture_run_manifest_tamper_and_resume_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, rep, job_dir, base_dev, _, _ = self._run_simulated_burst_fs(
                root, "a1b2c3d4e5f6", frames=(1000, 1001), burst_motion="static"
            )
            self.assertEqual(rc, 0)
            self.assertFalse(base_dev.exists())
            run_dir = job_dir / "roco_replay"
            self.assertTrue((run_dir / "capture_run.json").is_file())
            manifest_doc = json.loads((run_dir / "capture_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest_doc["status"], "completed")
            self.assertEqual(manifest_doc["clock"], "burst/index.csv")
            self.assertIn("burst/summary.json", manifest_doc["files"])
            self.assertEqual([f["frame"] for f in manifest_doc["frames"]], [1000, 1001])

            # Attempting --burst --resume on an existing completed burst MUST fail before touching the run!
            orig_report = (run_dir / "report.json").read_text(encoding="utf-8")
            orig_manifest = (run_dir / "capture_manifest.json").read_text(encoding="utf-8")
            cli_res = subprocess.run(
                [sys.executable, str(HERE / "roco_replay.py"), "TESTSER", "--burst", "2", "--burst-motion", "static", "--resume", str(run_dir)],
                capture_output=True, text=True,
            )
            self.assertEqual(cli_res.returncode, 2)
            self.assertIn("--resume", cli_res.stderr)

            resume_args = _base_args(None, direct_mount=False, burst=2, burst_motion="static")
            resume_args.resume = str(run_dir)
            self.assertEqual(roco_replay.capture(resume_args, run_dir), 1)
            self.assertEqual((run_dir / "report.json").read_text(encoding="utf-8"), orig_report)
            self.assertEqual((run_dir / "capture_manifest.json").read_text(encoding="utf-8"), orig_manifest)

            # Tampering one raw byte MUST cause release.py manifest to fail closed on SHA-256 verification!
            raw_path = next((run_dir / "burst").glob("f0000001000_replay_t_a0_*.raw"))
            raw_bytes = bytearray(raw_path.read_bytes())
            raw_bytes[0] ^= 0xFF
            raw_path.write_bytes(bytes(raw_bytes))
            tpl = root / "tpl_tamper.json"
            tpl.write_text(json.dumps({
                "result_id": "roco-tamper-v1",
                "title": "篡改拒发测试",
                "labels": {"game_id": "com.tencent.nrc"},
                "dataset": {"name": "篡改拒发测试", "version": "20261215", "purpose": "测试"},
                "limitations": ["测试"],
            }), encoding="utf-8")
            tamper_res = subprocess.run(
                [sys.executable, str(HERE / "release.py"), "manifest", "--template", str(tpl), "--job", str(job_dir), "--out", str(root / "tamper.json")],
                capture_output=True, text=True,
            )
            self.assertNotEqual(tamper_res.returncode, 0)
            self.assertIn("mismatch", (tamper_res.stderr + tamper_res.stdout).lower())

    def test_camera_pan_band_clears_right_quest_tracker_and_left_joystick(self):
        """All camera-pan coordinates must stay strictly in (0.50w, 0.70w] to avoid triggering
        the right-edge 4-line quest tracker (x >= 0.74w in minimap HUD mode, job 0db5cb7c7334)."""
        for w, h in ((2800, 1272), (2400, 1080), (1920, 1080), (1600, 720)):
            x0, x1, y = roco_replay._camera_pan_band(w, h)
            self.assertGreater(x0, w // 2)
            self.assertLess(x0, x1)
            self.assertLessEqual(x1, int(w * 0.70))
            self.assertGreaterEqual(y, int(h * 0.35))
            self.assertLessEqual(y, int(h * 0.45))

    def test_burst_and_prewalk_pan_swipes_stay_in_safe_right_band(self):
        """End-to-end check on capture() that emitted pan swipes (both forward and reverse)
        stay strictly inside (0.50w, 0.70w] across pan/walk/run burst modes and pre-walk."""
        w, h = 2800, 1272
        swipe_re = re.compile(r"input swipe (\d+) (\d+) (\d+) (\d+) (\d+)")
        for mode in ("pan", "walk", "run"):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                out = root / f"out_{mode}"
                dev_root = root / "dev"
                dev_root.mkdir()
                swipes = []
                base_wall = 1797380000_000_000_000
                summary_after_swipes = 8 if mode == "run" else (6 if mode == "walk" else 2)

                def _make_fake_burst_files(bdir):
                    bdir.mkdir(parents=True, exist_ok=True)
                    rows = []
                    for idx, fid in enumerate((1000, 1001)):
                        t_ns = 1000_000_000 + idx * 200_000_000
                        w_ns = base_wall + idx * 200_000_000
                        names = []
                        for ch_k, role in (("t", "tonemapped"), ("l", "lit_hdr"), ("g", "depth")):
                            fn = f"f{fid:010d}_replay_{ch_k}_a{3 if ch_k == 'g' else 0}_44x20.raw"
                            names.append(fn)
                            buf = bytearray(44 * 20 * 4)
                            for p in range(44 * 20):
                                if ch_k == "g":
                                    v = ((p + idx * 17) % 1000) + 100
                                    buf[p * 4 : p * 4 + 4] = v.to_bytes(4, "little")
                                elif ch_k == "l":
                                    v = _pack_b10g11r11(((p + idx * 13) % 100) / 100.0 + 0.05, 0.3, 0.6)
                                    buf[p * 4 : p * 4 + 4] = v.to_bytes(4, "little")
                                else:
                                    buf[p * 4 : p * 4 + 4] = bytes([(p + idx * 31) % 256, 80, 140, 255])
                            (bdir / fn).write_bytes(bytes(buf))
                        (bdir / f"f{fid:010d}.replay.json").write_text(json.dumps({
                            "frame": fid, "present_ns": t_ns, "interval_ns": 0 if idx == 0 else 200_000_000,
                            "wall_ns": w_ns, "fence_ok": True, "native_size": [1584, 720],
                            "row_order": "top_first", "gl_errors": 0, "preexisting_gl_errors": 0,
                            "files": names,
                        }), encoding="utf-8")
                        rows.append(f"{idx},{fid},{t_ns},{0 if idx == 0 else 200_000_000},0,f{fid:010d}.replay.json,5000\n")
                    (bdir / "index.csv").write_text("seq,frame,t_ns,dt_ns,gap_before,file,write_us\n" + "".join(rows), encoding="utf-8")
                    (bdir / "summary.json").write_text(json.dumps({
                        "schema": "gles_refknobs/burst_summary@1", "tag": "burst",
                        "mode": "unified_rec_replay_p02_p06_p22", "burst_requested": 2,
                        "first_frame": 1000, "last_frame": 1001, "replay_frames_written": 2,
                        "replay_bytes_written": 2 * 3 * 44 * 20 * 4, "peak_frames_inflight": 1,
                        "gl_errors": 0, "preexisting_gl_errors": 0, "native_size": [1584, 720], "err": "",
                    }), encoding="utf-8")

                class FakeProc:
                    def __init__(self, cmd, **_kw):
                        self.ctrl = Path(cmd[cmd.index("--out") + 1])
                        self.base = next(c.split("=", 1)[1] for c in cmd if c.startswith("gles_replay_base="))
                        self.rc = None
                    def poll(self):
                        return self.rc
                    def send_signal(self, _sig):
                        self.rc = 0
                        (self.ctrl / "session-control.json").write_text(
                            json.dumps({"recovery": {"status": "reported_complete", "restored": True}}),
                            encoding="utf-8",
                        )
                    def wait(self, timeout=None):
                        self.rc = 0
                        return 0

                state = {"base": None, "swipes_done": 0}

                def fake_adb(_serial, *a, binary=False, timeout=90):
                    if binary:
                        return b"\x89PNG\r\n\x1a\n"
                    cmd = a[1] if len(a) > 1 and a[0] == "shell" else " ".join(a)
                    inner = roco_replay.shlex.split(cmd)[2] if cmd.startswith("su -c ") else cmd
                    if "wm size" in inner:
                        return f"Physical size: {h}x{w}"
                    if "pidof" in inner:
                        return "4242"
                    if "gles_layer_out.json" in inner:
                        return json.dumps({"frames": 400, "last_frame_draws": 300})
                    if "test ! -e" in inner and "rb_" in inner:
                        return "absent"
                    if "setprop debug.knobs.gles_replay_go burst" in inner:
                        return str(base_wall - 10_000_000)
                    if "input swipe" in inner:
                        m = swipe_re.search(inner)
                        if m:
                            swipes.append(tuple(int(m.group(i)) for i in range(1, 6)))
                        if "date +%s%N" in inner:
                            state["swipes_done"] += 1
                            if state["swipes_done"] >= summary_after_swipes and state["base"] is not None:
                                bdir = dev_root / Path(state["base"]).name / "burst"
                                if not (bdir / "summary.json").exists():
                                    _make_fake_burst_files(bdir)
                            t0 = base_wall + 20_000_000 + state["swipes_done"] * 1_000_000
                            return f"{t0} {t0 + 500_000}"
                        return ""
                    if "test -e" in inner and "summary.json" in inner:
                        if state["base"] is not None:
                            bdir = dev_root / Path(state["base"]).name / "burst"
                            if (bdir / "summary.json").exists():
                                return "yes"
                        return ""
                    if "refused.json" in inner:
                        return ""
                    if inner.startswith("ls -1A "):
                        bdir = dev_root / Path(state["base"]).name / "burst"
                        names = sorted(p.name for p in bdir.iterdir()) if bdir.exists() else []
                        return "\n".join(names + ["__ROCO_LS_OK__"])
                    if inner.startswith("rm -f "):
                        bdir = dev_root / Path(state["base"]).name / "burst"
                        for tok in roco_replay.shlex.split(inner)[2:]:
                            (bdir / Path(tok).name).unlink(missing_ok=True)
                        return ""
                    if inner.startswith("rmdir ") or ("if [ -e " in inner and "rmdir " in inner):
                        return ""
                    if "sha256sum" in inner:
                        bdir = dev_root / Path(state["base"]).name / "burst"
                        lines = []
                        for p in sorted(bdir.iterdir()):
                            if p.is_file() and p.name in inner:
                                lines.append(f"{roco_replay.sha256_file(p)}  {p.name}")
                        return "\n".join(lines)
                    return ""

                def fake_pull(_serial, _directory, local, names, **_kw):
                    bdir = dev_root / Path(state["base"]).name / "burst"
                    for n in names:
                        (Path(local) / n).write_bytes((bdir / n).read_bytes())
                    return set(names)

                def make_proc(cmd, **kw):
                    p = FakeProc(cmd, **kw)
                    state["base"] = p.base
                    return p

                args = _base_args(None, direct_mount=False, heights=(20,), burst=2, burst_motion=mode, scene="测")
                args.pre_walk = 2 if mode == "pan" else 0
                with mock.patch.object(roco_replay, "phonefarm_supports_gles_api", return_value=True), \
                     mock.patch.object(roco_replay.subprocess, "Popen", side_effect=make_proc), \
                     mock.patch.object(roco_replay.replay.ab, "pf_json", return_value=(0, {"phase": "ready", "session_id": "s1"})), \
                     mock.patch.object(roco_replay, "adb", side_effect=fake_adb), \
                     mock.patch.object(roco_replay, "pull_files_staged", side_effect=fake_pull), \
                     mock.patch.object(roco_replay.time, "sleep", return_value=None):
                    rc = roco_replay.capture(args, out)

                self.assertEqual(rc, 0, f"mode={mode} failed")
                pan_swipes = [s for s in swipes if s[0] > w // 2 or s[2] > w // 2]
                self.assertGreaterEqual(len(pan_swipes), 2, f"expected >=2 pan swipes (both directions) for mode={mode}, got {swipes}")
                # Must see both left-to-right and right-to-left pans and ALL endpoints strictly in (w/2, 0.70*w]
                self.assertTrue(any(x0 < x1 for x0, _, x1, _, _ in pan_swipes), f"no CW pan for {mode}: {pan_swipes}")
                self.assertTrue(any(x0 > x1 for x0, _, x1, _, _ in pan_swipes), f"no CCW pan for {mode}: {pan_swipes}")
                for x0, y0, x1, y1, _dur in pan_swipes:
                    self.assertGreater(x0, w // 2, f"mode={mode} x0={x0}")
                    self.assertGreater(x1, w // 2, f"mode={mode} x1={x1}")
                    self.assertLessEqual(x0, int(w * 0.70), f"mode={mode} x0={x0} overlaps quest tracker")
                    self.assertLessEqual(x1, int(w * 0.70), f"mode={mode} x1={x1} overlaps quest tracker")
                    self.assertEqual(y0, y1)


if __name__ == "__main__":
    unittest.main()
