"""Tests for dataset/capture_run.py and multi-run isolation across gi_replay, roco_replay, yh_replay, and release."""

import hashlib
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import capture_run  # noqa: E402
import gi_replay  # noqa: E402
import roco_replay  # noqa: E402
import yh_replay  # noqa: E402
from test_roco_release import _write_seg_files as _write_roco_seg  # noqa: E402
from test_yh_release import _make_top_bright_hdr, _make_top_near_depth  # noqa: E402


def _make_tar_bytes(files_map):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in files_map.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _make_gi_raw(w, h, seed):
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[: h // 2, :, :] = (min(255, 80 + seed * 10), 140, 200, 255)
    arr[h // 2 :, :, :] = (30, 50, min(255, 90 + seed * 5), 255)
    return arr.tobytes()


def _fake_sha256sum(cmd, get_bytes_fn):
    """Answer `cd <dir> && sha256sum <f1> <f2> ...` in fake device mocks."""
    head, tail = cmd.split("&& sha256sum ", 1)
    dev_dir = shlex.split(head)[1]
    lines = []
    for name in shlex.split(tail):
        data = get_bytes_fn(dev_dir, name)
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
    return "\n".join(lines)


def _fake_probe_seg(cmd, get_names_fn):
    """Answer `probe_device_segment_files` shell probe in fake device mocks."""
    seg_path = shlex.split(cmd.split("&& [ -d ", 1)[1].split(" ];", 1)[0])[0]
    names = get_names_fn(seg_path)
    if names is None:
        return capture_run._SEG_ABSENT_TOKEN
    return "\n".join([*sorted(names), capture_run._SEG_OK_TOKEN])


def _fake_ls(inner, map_dir_fn):
    """Answer `ls <dir>` with optional `2>/dev/null || true` or `; echo __hgamey_done__$?` in fake adb mocks."""
    mark_suf = f"; echo {capture_run._CMD_DONE_MARK}$?"
    has_mark = inner.endswith(mark_suf)
    ls_cmd = inner[:-len(mark_suf)] if has_mark else inner
    target = shlex.split(ls_cmd.split("ls ", 1)[1])[0]
    p = map_dir_fn(target)
    if isinstance(p, (list, tuple)):
        out = "\n".join(sorted(p))
        ok = True
    else:
        ok = bool(p is not None and p.is_dir())
        out = "\n".join(sorted(x.name for x in p.iterdir())) if ok else ""
    if has_mark:
        return f"{out}\n{capture_run._CMD_DONE_MARK}{0 if ok else 1}"
    return out


def _wrap_fake_dev(dev_cls):
    """Wrap a FakeDev test double so it answers Answered(dev)'s '; echo __hgamey_done__$?' suffix like Android shell."""
    mark = gi_replay.Answered.MARK
    suffix = f"; echo {mark}$?"

    class _AnsweredFakeDev(dev_cls):
        def shell(self, cmd, *args, **kwargs):
            kwargs.pop("check", None)
            kwargs.pop("ok", None)
            if isinstance(cmd, str) and cmd.endswith(suffix):
                inner = cmd[:-len(suffix)]
                if inner.startswith("getprop "):
                    prop_name = inner.split(None, 1)[1].strip()
                    super().shell("getprop")
                    out = super().prop(prop_name)
                    return f"{out}\n{mark}0\n"
                out = super().shell(inner, *args, **kwargs)
                code = 1 if (inner.startswith("pidof ") and not str(out).strip()) else 0
                return f"{out}\n{mark}{code}\n"
            return super().shell(cmd, *args, **kwargs)

        def su(self, cmd, *args, **kwargs):
            kwargs.pop("check", None)
            kwargs.pop("ok", None)
            if isinstance(cmd, str) and cmd.endswith(suffix):
                inner = cmd[:-len(suffix)]
                if inner.startswith("ls -d /data/app/"):
                    super().su("__probe_online__")
                    return f"/data/app/x/pkg-1/lib/arm64\n{mark}0\n"
                if inner.startswith("ls /data/app/"):
                    super().su("__probe_online__")
                    return f"libgenshin.so\n{mark}0\n"
                if inner.startswith("if [ -e ") and "]; then echo " in inner:
                    target = inner.split("if [ -e ", 1)[1].split(" ]; then", 1)[0].strip()
                    out = super().su(f"ls -d {target} 2>/dev/null", *args, **kwargs)
                    return f"{out}\n{mark}0\n"
                out = super().su(inner, *args, **kwargs)
                return f"{out}\n{mark}0\n"
            return super().su(cmd, *args, **kwargs)

    return _AnsweredFakeDev


class CaptureRunUnitTests(unittest.TestCase):
    def test_exclusive_dirs_ownership_resume_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Two fresh runs under the same out_root get distinct run IDs, dirs, and device bases
            r1 = capture_run.CaptureRun.open(
                root,
                prefix="test_cap",
                script="gi_replay.py",
                package="com.miHoYo.Yuanshen",
                device_parent="/data/data/com.miHoYo.Yuanshen/files",
                device_prefix="i3d",
            )
            r2 = capture_run.CaptureRun.open(
                root,
                prefix="test_cap",
                script="gi_replay.py",
                package="com.miHoYo.Yuanshen",
                device_parent="/data/data/com.miHoYo.Yuanshen/files",
                device_prefix="i3d",
            )
            self.assertNotEqual(r1.run_id, r2.run_id)
            self.assertNotEqual(r1.run_dir, r2.run_dir)
            self.assertNotEqual(r1.device_base, r2.device_base)
            self.assertNotEqual(r1.device_segment_label("seg_1"), r2.device_segment_label("seg_1"))
            self.assertLessEqual(len(r1.device_base), capture_run.ANDROID_PROP_MAX)

            # Long Android package path still fits within Android setprop 90-byte limit
            r_long = capture_run.CaptureRun.open(
                root,
                prefix="roco_replay",
                script="roco_replay.py",
                package="com.tencent.nrc",
                device_parent="/storage/emulated/0/Android/data/com.tencent.nrc/files",
                device_prefix="roco_replay",
            )
            self.assertLessEqual(len(r_long.device_base), capture_run.ANDROID_PROP_MAX)
            self.assertIn("roco_replay_", r_long.device_base)

            # Record a frame in r1 and finalize
            seg1 = r1.reserve_segment_dir("seg_1")
            raw1 = seg1 / "f0000000010_replay_t_a0_4x2.raw"
            raw1.write_bytes(b"\x11" * 32)
            rep1 = seg1 / "replay.json"
            rep1.write_text(json.dumps({"frame": 10, "fence_ok": True, "files": [raw1.name]}), encoding="utf-8")
            digests = r1.record_frame(10, segment="seg_1", replay_path=rep1, raw_paths=[raw1])
            self.assertEqual(digests[raw1.name]["bytes"], 32)
            self.assertEqual(digests[raw1.name]["sha256"], hashlib.sha256(b"\x11" * 32).hexdigest())

            # Unfinalized manifest is rejected by load_verified_run
            with self.assertRaises(capture_run.CaptureRunError):
                capture_run.load_verified_run(r1.run_dir)

            r1.finalize(ok=True)
            r1.write_report({"pkg": "com.miHoYo.Yuanshen", "heights": "2", "props": {}})
            verified = capture_run.load_verified_run(r1.run_dir)
            self.assertEqual(verified["run_id"], r1.run_id)
            self.assertEqual(len(verified["frames"]), 1)

            # Refusing to overwrite an existing run dir without --resume
            with self.assertRaises(capture_run.CaptureRunError):
                capture_run.CaptureRun.open(
                    run_dir=r1.run_dir,
                    prefix="test_cap",
                    script="gi_replay.py",
                    package="com.miHoYo.Yuanshen",
                )
            with self.assertRaises(capture_run.CaptureRunError):
                capture_run.CaptureRun.open(
                    out_root=r1.run_dir,
                    prefix="test_cap",
                    script="gi_replay.py",
                    package="com.miHoYo.Yuanshen",
                )

            # While r1 is still open, concurrent resume is rejected by the single-writer lock
            with self.assertRaises(capture_run.CaptureRunError):
                capture_run.CaptureRun.open(
                    root,
                    prefix="test_cap",
                    script="gi_replay.py",
                    package="com.miHoYo.Yuanshen",
                    resume=r1.run_id,
                )
            r1.close()

            # Resuming with wrong script/package is refused
            with self.assertRaises(capture_run.CaptureRunError):
                capture_run.CaptureRun.open(
                    root,
                    prefix="test_cap",
                    script="yh_replay.py",
                    package="com.hottagames.yh.laohu",
                    resume=r1.run_id,
                )

            # Explicit --resume with matching run_id & script succeeds and uses distinct device segment label
            resumed = capture_run.CaptureRun.open(
                root,
                prefix="test_cap",
                script="gi_replay.py",
                package="com.miHoYo.Yuanshen",
                resume=r1.run_id,
            )
            self.assertEqual(resumed.run_id, r1.run_id)
            self.assertEqual(resumed.run_dir, r1.run_dir)
            self.assertEqual(resumed.resumed_count, 1)
            self.assertNotEqual(resumed.device_segment_label("seg_1"), r1.device_segment_label("seg_1"))
            with self.assertRaises(capture_run.CaptureRunError):
                resumed.reserve_segment_dir("seg_1")
            resumed.finalize(ok=True)
            rep_doc = resumed.write_report({"pkg": "com.miHoYo.Yuanshen", "heights": "2", "props": {}})
            resumed.close()
            # Mismatched --run-dir and --resume directories are rejected
            with self.assertRaises(capture_run.CaptureRunError):
                capture_run.CaptureRun.open(
                    prefix="test_cap",
                    script="gi_replay.py",
                    package="com.miHoYo.Yuanshen",
                    run_dir=r1.run_dir,
                    resume=str(r2.run_dir),
                )
            # Tampering report.run_files causes load_verified_run to reject
            bad_rep = {**rep_doc, "run_files": {}}
            with self.assertRaises(capture_run.CaptureRunError):
                capture_run.load_verified_run(r1.run_dir, report=bad_rep)

            # Tampering a recorded file fails both resume and load_verified_run
            raw1.write_bytes(b"\x22" * 32)
            with self.assertRaises(capture_run.CaptureRunError):
                capture_run.load_verified_run(r1.run_dir)
            with self.assertRaises(capture_run.CaptureRunError):
                capture_run.CaptureRun.open(
                    root,
                    prefix="test_cap",
                    script="gi_replay.py",
                    package="com.miHoYo.Yuanshen",
                    resume=r1.run_id,
                )
            r2.close()

    def test_concurrent_resume_locked_across_processes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            r1 = capture_run.CaptureRun.open(
                root,
                prefix="lock_cap",
                script="yh_replay.py",
                package=yh_replay.PACKAGE,
                device_parent=f"/data/data/{yh_replay.PACKAGE}/files",
                device_prefix="yh_replay",
                metadata={"scene": "S", "heights": [64], "atts": "0", "sig": "abc", "mode": "segment", "compare_source": False},
            )
            seg1 = r1.reserve_segment_dir("seg_1")
            raw1 = seg1 / "f0000000001_replay_a0_128x64.raw"
            raw1.write_bytes(b"\x11" * 16)
            rep1 = seg1 / "replay.json"
            rep1.write_text(json.dumps({"frame": 1, "fence_ok": True, "files": [raw1.name]}), encoding="utf-8")
            r1.record_frame(1, segment="seg_1", replay_path=rep1, raw_paths=[raw1])
            r1.finalize(ok=True)
            r1.write_report({"package": yh_replay.PACKAGE, "scene": "S", "heights": [64], "atts": "0", "sig": "abc", "frames": [{"frame": 1}]})
            run_id = r1.run_id
            run_dir = r1.run_dir
            r1.close()

            helper = (
                "import json, sys; from pathlib import Path; "
                f"sys.path.insert(0, {str(HERE)!r}); "
                "import capture_run; "
                "run = capture_run.CaptureRun.open(Path(sys.argv[1]), prefix='lock_cap', script='yh_replay.py', "
                f"package={yh_replay.PACKAGE!r}, resume=sys.argv[2]); "
                "print('LOCKED', flush=True); "
                "sys.stdin.readline(); "
                "seg = run.reserve_segment_dir('seg_2'); "
                "raw = seg / 'f0000000002_replay_a0_128x64.raw'; raw.write_bytes(b'\\x22' * 16); "
                "rep = seg / 'replay.json'; rep.write_text(json.dumps({'frame': 2, 'fence_ok': True, 'files': [raw.name]})); "
                "run.record_frame(2, segment='seg_2', replay_path=rep, raw_paths=[raw]); "
                "run.finalize(ok=True); "
                "run.close(); "
                "print('DONE', flush=True)"
            )
            p1 = subprocess.Popen(
                [sys.executable, "-c", helper, str(root), run_id],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                line = p1.stdout.readline().strip()
                if line != "LOCKED":
                    self.fail(f"expected LOCKED, got {line!r}; stderr={p1.stderr.read()!r}")
                # Second writer attempting concurrent --resume fails immediately without losing any frames
                with self.assertRaises(capture_run.CaptureRunError) as ctx:
                    capture_run.CaptureRun.open(
                        root,
                        prefix="lock_cap",
                        script="yh_replay.py",
                        package=yh_replay.PACKAGE,
                        resume=run_id,
                    )
                self.assertIn("locked by another active writer", str(ctx.exception))
                p1.stdin.write("go\n")
                p1.stdin.flush()
                done_line = p1.stdout.readline().strip()
                self.assertEqual(done_line, "DONE")
                self.assertEqual(p1.wait(timeout=10), 0)
            finally:
                if p1.poll() is None:
                    p1.kill()
                    p1.wait(timeout=5)

            # After p1 exits cleanly, sequential resume succeeds and preserves frames 1, 2, and adds 3
            r3 = capture_run.CaptureRun.open(
                root,
                prefix="lock_cap",
                script="yh_replay.py",
                package=yh_replay.PACKAGE,
                resume=run_id,
            )
            seg3 = r3.reserve_segment_dir("seg_3")
            raw3 = seg3 / "f0000000003_replay_a0_128x64.raw"
            raw3.write_bytes(b"\x33" * 16)
            rep3 = seg3 / "replay.json"
            rep3.write_text(json.dumps({"frame": 3, "fence_ok": True, "files": [raw3.name]}), encoding="utf-8")
            r3.record_frame(3, segment="seg_3", replay_path=rep3, raw_paths=[raw3])
            r3.finalize(ok=True)
            r3.close()
            verified = capture_run.load_verified_run(run_dir)
            self.assertEqual([f["frame"] for f in verified["frames"]], [1, 2, 3])

    def test_verify_pulled_files_and_device_segment_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run = capture_run.CaptureRun.open(
                root,
                prefix="guard_cap",
                script="yh_replay.py",
                package=yh_replay.PACKAGE,
                device_parent=f"/data/data/{yh_replay.PACKAGE}/files",
                device_prefix="yh_replay",
            )
            seg_dir = run.reserve_segment_dir("seg_1")
            dev_seg = run.device_segment_dir("seg_1")
            run.mark_device_segment_pending("seg_1", dev_seg, local_dir=seg_dir)
            self.assertTrue(run.should_preserve_device_base)

            # Cannot delete a device segment before its files are verified & recorded
            deleted = []
            with self.assertRaises(capture_run.CaptureRunError):
                run.complete_device_segment("seg_1", lambda: deleted.append(dev_seg))
            self.assertEqual(deleted, [])
            self.assertTrue(run.should_preserve_device_base)

            # verify_pulled_files rejects missing files, wrong byte size, empty file, and symlinks
            raw_a = seg_dir / "f0000000001_replay_a0_4x2.raw"
            raw_a.write_bytes(b"\x11" * 32)
            with self.assertRaises(capture_run.CaptureRunError):
                capture_run.verify_pulled_files(seg_dir, [raw_a.name, "missing.raw"])
            with self.assertRaises(capture_run.CaptureRunError):
                capture_run.verify_pulled_files(seg_dir, [raw_a.name], expected_sizes={raw_a.name: 64})
            empty_f = seg_dir / "empty.raw"
            empty_f.write_bytes(b"")
            with self.assertRaises(capture_run.CaptureRunError):
                capture_run.verify_pulled_files(seg_dir, [empty_f.name])
            empty_f.unlink()
            link_f = seg_dir / "link.raw"
            link_f.symlink_to(raw_a)
            with self.assertRaises(capture_run.CaptureRunError):
                capture_run.verify_pulled_files(seg_dir, [link_f.name])
            link_f.unlink()

            # Valid verification returns exact bytes & sha256, and checks expected_sha256 strictly
            expected_hex = hashlib.sha256(b"\x11" * 32).hexdigest()
            checked = capture_run.verify_pulled_files(
                seg_dir,
                [raw_a.name],
                expected_sizes={raw_a.name: 32},
                expected_sha256={raw_a.name: expected_hex},
            )
            self.assertEqual(checked[raw_a.name]["bytes"], 32)
            self.assertEqual(checked[raw_a.name]["sha256"], expected_hex)
            with self.assertRaisesRegex(capture_run.CaptureRunError, "sha256 mismatch"):
                capture_run.verify_pulled_files(
                    seg_dir,
                    [raw_a.name],
                    expected_sizes={raw_a.name: 32},
                    expected_sha256={raw_a.name: "0" * 64},
                )
            # device_sha256_files chunks requests and rejects incomplete responses
            chunk_calls = []
            payloads = {f"f{i}.raw": bytes([i + 1]) * 16 for i in range(5)}
            def _fake_root(cmd):
                chunk_calls.append(cmd)
                return _fake_sha256sum(cmd, lambda _d, n: payloads[n])
            got = capture_run.device_sha256_files(_fake_root, dev_seg, list(payloads), chunk_size=2)
            self.assertEqual(len(chunk_calls), 3)
            self.assertEqual(got["f0.raw"], hashlib.sha256(payloads["f0.raw"]).hexdigest())
            with self.assertRaisesRegex(capture_run.CaptureRunError, "sha256sum mismatch"):
                capture_run.device_sha256_files(lambda _c: "", dev_seg, ["f0.raw"])

            # Preserved info includes repull_command and path before completion
            info = run.preserved_device_info()
            self.assertEqual(info["preserved_device_dir"], run.device_base)
            self.assertEqual(info["preserved_device_segments"][0]["device_dir"], dev_seg)
            self.assertIn("adb -s <SERIAL> exec-out", info["repull_command"])
            self.assertIn(dev_seg, info["repull_command"])

            # Recording the frame allows complete_device_segment to run delete_fn and clear preservation
            rep = seg_dir / "replay.json"
            rep.write_text(json.dumps({"frame": 1, "fence_ok": True, "files": [raw_a.name]}), encoding="utf-8")
            run.record_frame(1, segment="seg_1", replay_path=rep, raw_paths=[raw_a])
            run.complete_device_segment("seg_1", lambda: deleted.append(dev_seg))
            self.assertEqual(deleted, [dev_seg])
            self.assertFalse(run.should_preserve_device_base)
            run.finalize(ok=True)
            run.close()


class ConsecutiveCaptureIsolationTests(unittest.TestCase):
    def setUp(self):
        p1 = mock.patch.object(
            gi_replay,
            "check_genshin_motion_blur_prefs",
            return_value=(True, {"entry_type": 11, "index": 0, "custom_grade": 1}, None),
        )
        p2 = mock.patch.object(gi_replay, "tonemap_motion_blur_problem", return_value=None)
        p1.start()
        p2.start()
        self.addCleanup(p1.stop)
        self.addCleanup(p2.stop)

    def _run_gi_capture_via_main(self, job_dir, fake_so, *, heights, frames_spec, ui=False, extra_args=(), omit_pulled=()):
        """Execute gi_replay.main() offline with mocked ADB/session, returning (rc, run_dir, device_bases, dev_labels)."""
        device_props = {}
        device_bases = []
        dev_labels = []
        created_dirs = set()
        seg_payloads = {}
        seg_idx = [0]

        class FakeDev:
            def __init__(self, _serial):
                pass

            def prop(self, name):
                return device_props.get(name, "")

            def shell(self, cmd):
                if "dumpsys package" in cmd:
                    return "versionName=5.0.0"
                if cmd == "wm size":
                    return "Physical size: 1216x2688"
                if "getprop |" in cmd:
                    return ""
                if cmd == "getprop":
                    return "\n".join(f"[{k}]: [{v}]" for k, v in device_props.items() if v)
                if "dumpsys power" in cmd:
                    return "mWakefulness=Awake"
                if cmd.startswith("pidof "):
                    return "7777" if device_props.get("debug.knobs.framedump") == "1" else ""
                if "setprop " in cmd:
                    for part in cmd.split(";"):
                        part = part.strip()
                        if part.startswith("setprop "):
                            toks = part.split(None, 2)
                            key = toks[1]
                            val = toks[2].strip("'\"") if len(toks) >= 3 else ""
                            device_props[key] = val
                            if key == "debug.knobs.framedump_dir" and val:
                                device_bases.append(val)
                            if key == "debug.knobs.framedump_go" and val:
                                dev_labels.append(val)
                                base = device_props["debug.knobs.framedump_dir"]
                                created_dirs.add(base)
                                idx = seg_idx[0]
                                seg_idx[0] += 1
                                fnum, f_heights, f_keys = frames_spec[idx]
                                files_map = {}
                                raw_names = []
                                for h in f_heights:
                                    w = h * 2
                                    for ch_key in f_keys:
                                        rname = f"f{fnum:010d}_replay_{ch_key}_{w}x{h}.raw"
                                        files_map[rname] = _make_gi_raw(w, h, fnum + h)
                                        raw_names.append(rname)
                                files_map["replay.json"] = json.dumps({
                                    "frame": fnum,
                                    "fence_ok": True,
                                    "files": raw_names,
                                    "passes": {"gbuffer": [{"w": h * 2, "h": h} for h in f_heights]},
                                }).encode("utf-8")
                                files_map["summary.json"] = json.dumps({
                                    "label": val,
                                    "err": "",
                                    "first_frame": fnum,
                                    "last_frame": fnum,
                                }).encode("utf-8")
                                files_map["index.csv"] = f"frame,t_ns,dt_ns,gap_before\n{fnum},1000,16,0\n".encode("utf-8")
                                seg_payloads[f"{base}/{val}"] = files_map
                return ""

            def su(self, cmd, timeout=30):
                if capture_run._SEG_OK_TOKEN in cmd:
                    return _fake_probe_seg(cmd, lambda d: list(seg_payloads[d]) if d in seg_payloads else None)
                if "&& sha256sum " in cmd:
                    return _fake_sha256sum(cmd, lambda d, n: seg_payloads[d][n])
                if "test ! -e " in cmd:
                    return "absent"
                if cmd.startswith("rm -rf "):
                    for p in list(created_dirs):
                        if p in cmd:
                            created_dirs.discard(p)
                    return ""
                if cmd.startswith("ls -d "):
                    return ""
                if cmd.startswith("ls "):
                    seg_path = cmd.split()[1]
                    if seg_path in seg_payloads:
                        return "\n".join(sorted(seg_payloads[seg_path]))
                    return ""
                return ""

        class FakeSessionProc:
            def poll(self):
                return None

            def wait(self, timeout=None):
                device_props.clear()
                return 0

            def send_signal(self, _sig):
                pass

            def terminate(self):
                pass

        def fake_pull_bytes(_serial, remote_path, timeout=120):
            seg_dir, fname = remote_path.rsplit("/", 1)
            return seg_payloads[seg_dir][fname]

        def fake_pull_replay_segment(_serial, seg, frame, directory, timeout=1800, present=False, manifest="replay.json"):
            files_map = seg_payloads[seg]
            omitted = set(omit_pulled)
            for name, data in files_map.items():
                if name in omitted:
                    continue
                if name.startswith(f"f{frame}_replay_") or name in (manifest, "summary.json", "index.csv"):
                    (Path(directory) / name).write_bytes(data)

        before_dirs = {p.name for p in job_dir.iterdir()} if job_dir.exists() else set()
        argv = [
            "gi_replay.py", "TESTSER",
            "--so", str(fake_so),
            "--beauty",
            "--heights", ",".join(map(str, heights)),
            "--batch", str(len(frames_spec)),
            "--batch-gap", "0",
            "--settle", "0",
            "--move", "none",
            "--scene", f"场景_{len(frames_spec)}",
            "--out", str(job_dir),
            *(["--ui"] if ui else []),
            *extra_args,
        ]
        with mock.patch.object(sys, "argv", argv), \
             mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
             mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(FakeDev)), \
             mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
             mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
             mock.patch.object(gi_replay.ab, "layer_absent", return_value=(True, {})), \
             mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
             mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeSessionProc()), \
             mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
             mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
             mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
             mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
             mock.patch.object(gi_replay, "navigate_between", return_value=None), \
             mock.patch.object(gi_replay, "pull_bytes", side_effect=fake_pull_bytes), \
             mock.patch.object(gi_replay, "pull_replay_segment", side_effect=fake_pull_replay_segment), \
             mock.patch.object(gi_replay.time, "sleep", return_value=None):
            rc = gi_replay.main()
        after_dirs = {p.name for p in job_dir.iterdir()} if job_dir.exists() else set()
        new_dirs = sorted(after_dirs - before_dirs)
        run_dir = (job_dir / new_dirs[0]) if len(new_dirs) == 1 else None
        return rc, run_dir, device_bases, dev_labels

    def test_gi_replay_two_consecutive_runs_same_output_publishes_only_second_run(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "123456abcdef"
            job_dir.mkdir()
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)

            # Run 1: 2 frames (40, 41), 2 tiers (16, 32), 4 beauty channels
            rc1, run1_dir, bases1, labels1 = self._run_gi_capture_via_main(
                job_dir, fake_so,
                heights=[16, 32],
                frames_spec=[
                    (40, [16, 32], ("t_a0", "l_a0", "g_a3", "g_a1")),
                    (41, [16, 32], ("t_a0", "l_a0", "g_a3", "g_a1")),
                ],
                ui=False,
            )
            self.assertEqual(rc1, 0)
            self.assertIsNotNone(run1_dir)
            rep1 = json.loads((run1_dir / "report.json").read_text(encoding="utf-8"))
            run1_id = rep1["run_id"]
            self.assertTrue((run1_dir / capture_run.OWNERSHIP_FILE).is_file())
            self.assertTrue((run1_dir / capture_run.MANIFEST_FILE).is_file())

            # Run 2 into the SAME job_dir: 1 frame (90), 1 tier (16), 6 channels (--ui adds ui + mv)
            rc2, run2_dir, bases2, labels2 = self._run_gi_capture_via_main(
                job_dir, fake_so,
                heights=[16],
                frames_spec=[(90, [16], ("t_a0", "l_a0", "g_a3", "g_a1", "u_a0", "v_a0"))],
                ui=True,
            )
            self.assertEqual(rc2, 0)
            self.assertIsNotNone(run2_dir)
            rep2 = json.loads((run2_dir / "report.json").read_text(encoding="utf-8"))
            run2_id = rep2["run_id"]

            # Exclusive host directories, device base directories, and device segment labels
            self.assertNotEqual(run1_dir, run2_dir)
            self.assertNotEqual(run1_id, run2_id)
            self.assertNotEqual(bases1[0], bases2[0])
            self.assertTrue(set(labels1).isdisjoint(set(labels2)))

            # Reusing run1_dir directly without --resume is refused and leaves run1 intact
            rep1_bytes = (run1_dir / "report.json").read_bytes()
            rc_refuse, _, _, _ = self._run_gi_capture_via_main(
                job_dir, fake_so,
                heights=[16],
                frames_spec=[(99, [16], ("t_a0", "l_a0", "g_a3", "g_a1"))],
                extra_args=("--run-dir", str(run1_dir)),
            )
            self.assertEqual(rc_refuse, 1)
            self.assertEqual((run1_dir / "report.json").read_bytes(), rep1_bytes)

            # Drop a stray replay.json + raw from Run 1 directly inside Run 2's directory
            stray_dir = run2_dir / "replay"
            stray_raw = stray_dir / "f0000000040_replay_t_a0_32x16.raw"
            stray_raw.write_bytes(_make_gi_raw(32, 16, 40))
            (stray_dir / "stale_replay.json").write_text(
                json.dumps({"frame": 40, "fence_ok": True, "files": [stray_raw.name]}),
                encoding="utf-8",
            )

            tpl = root / "template.json"
            tpl.write_text(json.dumps({
                "result_id": "gi-iso-test",
                "title": "原神隔离测试",
                "labels": {"game_id": "com.miHoYo.Yuanshen"},
                "dataset": {"name": "原神隔离", "version": "20261215", "purpose": "隔离回归"},
                "limitations": ["test"],
            }), encoding="utf-8")

            # Without --run, ambiguous multi-run job_dir is rejected
            ambig = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir),
                "--out", str(root / "pub_ambig" / "dataset-manifest.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(ambig.returncode, 0)

            # With --run <run2_id>, release.py manifest publishes ONLY Run 2's frame/tiers/channels/digests
            pub2_manifest = root / "pub2" / "dataset-manifest.json"
            import release_manifest
            from types import SimpleNamespace
            with mock.patch("release_manifest.beauty.qc_frame", side_effect=lambda *args: (True, {"reasons": []}, {})):
                release_manifest.make_manifest(SimpleNamespace(
                    template=tpl, job=[str(job_dir)], scene=None, include_rejected=False,
                    workers=1, out=pub2_manifest, render_description=None, dedupe=None,
                    exclude=None, run_ids=[run2_id],
                ))
            doc2 = json.loads(pub2_manifest.read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in doc2["frames"]], [90])
            self.assertEqual(list(doc2["tiers"]), ["32x16"])
            self.assertEqual(
                set(doc2["channels"]),
                {"tonemapped", "lit_hdr", "depth", "albedo", "ui", "motion_vectors"},
            )
            for tier_map in doc2["frames"][0]["tiers"].values():
                for item in tier_map.values():
                    rel = item["path"].split(":", 2)[2]
                    self.assertTrue(rel.startswith(f"{run2_dir.name}/"), item["path"])
                    self.assertEqual(item["sha256"], hashlib.sha256((job_dir / rel).read_bytes()).hexdigest())

            # Tampering a raw file in Run 2 causes release_manifest to reject on sha256 mismatch
            target_rel = doc2["frames"][0]["tiers"]["32x16"]["tonemapped"]["path"].split(":", 2)[2]
            target_file = job_dir / target_rel
            orig_bytes = target_file.read_bytes()
            target_file.write_bytes(bytes([orig_bytes[0] ^ 0xFF]) + orig_bytes[1:])
            with self.assertRaises(ValueError):
                release_manifest.make_manifest(SimpleNamespace(
                    template=tpl, job=[str(job_dir)], scene=None, include_rejected=False,
                    workers=1, out=root / "pub_tamper" / "dataset-manifest.json",
                    render_description=None, dedupe=None, exclude=None, run_ids=[run2_id],
                ))
            target_file.write_bytes(orig_bytes)

            # center-publish with --run <run2_id> also publishes cleanly
            with mock.patch("release_manifest.beauty.qc_frame", side_effect=lambda *args: (True, {"reasons": []}, {})):
                import release
                cp_out = root / "cp_pub2"
                release.center_publish(SimpleNamespace(
                    template=tpl, job=[str(job_dir)], scene=None, render_description=None,
                    workers=1, exclude=None, dedupe=None, run_ids=[run2_id],
                    whole_format="png", legacy_previews=False, out_dir=cp_out,
                ))
            cp_doc = json.loads((cp_out / "dataset-manifest.json").read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in cp_doc["frames"]], [90])
            self.assertTrue((cp_out / "previews.json").is_file())

    def test_roco_replay_two_consecutive_runs_same_output_publishes_only_second_run(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "abcdef012345"
            job_dir.mkdir()
            fake_so = root / "libGLES_layer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)

            def _run_roco_main(heights, frame_numbers, scene):
                props = {}
                dev_bases = []
                dev_labels = []
                seg_files = {}
                seg_idx = [0]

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
                        return "Physical size: 1080x2376"
                    if "cat " in cmd and "gles_layer_out.json" in cmd:
                        return json.dumps({"frames": 60, "last_frame_draws": 150})
                    if cmd.startswith("pidof "):
                        return "4242" if props.get("debug.knobs.gles_replay") == "1" else ""
                    if "setprop " in cmd:
                        for part in cmd.split("&&"):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                k = toks[1]
                                v = toks[2].strip("'\"") if len(toks) >= 3 else ""
                                props[k] = v
                                if k == "debug.knobs.gles_replay_base" and v:
                                    dev_bases.append(v)
                                if k == "debug.knobs.gles_replay_go" and v:
                                    dev_labels.append(v)
                                    fnum = frame_numbers[seg_idx[0]]
                                    seg_idx[0] += 1
                                    seg_path = f"{props['debug.knobs.gles_replay_base']}/{v}"
                                    tmp_seg = root / f"_dev_{v}"
                                    tiers = [(h * 2 + 4, h) for h in heights]
                                    _write_roco_seg(tmp_seg, tiers, frame=fnum)
                                    seg_files[seg_path] = tmp_seg
                        return ""
                    if "&& sha256sum " in cmd:
                        inner = shlex.split(cmd)[2] if cmd.startswith("su -c ") else cmd
                        return _fake_sha256sum(inner, lambda d, n: (seg_files[d] / n).read_bytes())
                    if "ls " in cmd and ("2>/dev/null" in cmd or capture_run._CMD_DONE_MARK in cmd):
                        inner = shlex.split(cmd)[2] if cmd.startswith("su -c ") else cmd
                        return _fake_ls(inner, lambda t: seg_files.get(t))
                    return ""

                def fake_pull(_serial, directory, local, names):
                    src = seg_files[directory]
                    pulled = set()
                    for n in names:
                        (Path(local) / n).write_bytes((src / n).read_bytes())
                        pulled.add(n)
                    return pulled

                before = {p.name for p in job_dir.iterdir()}
                argv = [
                    "roco_replay.py", "TESTSER",
                    "--direct-mount", "--so", str(fake_so),
                    "--stay-title",
                    "--heights", ",".join(map(str, heights)),
                    "--frames", str(len(frame_numbers)),
                    "--interval", "0",
                    "--enter-wait", "0",
                    "--scene", scene,
                    "--out", str(job_dir),
                ]
                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.object(roco_replay.replay, "lock_fds", return_value=[3]), \
                     mock.patch.object(roco_replay, "adb", side_effect=fake_adb), \
                     mock.patch.object(roco_replay, "pull_files", side_effect=fake_pull), \
                     mock.patch.object(roco_replay.time, "sleep", return_value=None):
                    rc = roco_replay.main()
                after = {p.name for p in job_dir.iterdir()}
                new_dirs = sorted(after - before)
                self.assertEqual(len(new_dirs), 1, new_dirs)
                return rc, job_dir / new_dirs[0], dev_bases, dev_labels

            # Run 1: 2 frames (900, 901), 2 tiers (64, 128)
            rc1, run1_dir, bases1, labels1 = _run_roco_main([64, 128], [900, 901], "新手湖A")
            self.assertEqual(rc1, 0)
            rep1 = json.loads((run1_dir / "report.json").read_text(encoding="utf-8"))
            run1_id = rep1["run_id"]

            # Run 2 into the SAME job_dir: 1 frame (950), 1 tier (64), different scene
            rc2, run2_dir, bases2, labels2 = _run_roco_main([64], [950], "新手湖B")
            self.assertEqual(rc2, 0)
            rep2 = json.loads((run2_dir / "report.json").read_text(encoding="utf-8"))
            run2_id = rep2["run_id"]

            self.assertNotEqual(run1_dir, run2_dir)
            self.assertNotEqual(run1_id, run2_id)
            self.assertNotEqual(bases1[0], bases2[0])
            self.assertTrue(set(labels1).isdisjoint(set(labels2)))

            # Drop stray Run 1 segment directly inside Run 2's directory
            _write_roco_seg(run2_dir / "seg_stale", [(132, 64), (260, 128)], frame=900)

            tpl = root / "template_roco.json"
            tpl.write_text(json.dumps({
                "result_id": "roco-iso-test",
                "title": "洛克王国隔离测试",
                "labels": {"game_id": roco_replay.PACKAGE},
                "dataset": {"name": "洛克隔离", "version": "20261215", "purpose": "隔离回归"},
                "limitations": ["test"],
            }), encoding="utf-8")

            # Without --run, multi-run job_dir fails closed
            ambig = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir),
                "--out", str(root / "pub_ambig" / "dataset-manifest.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(ambig.returncode, 0)

            # With --run <run2_id>, center-publish publishes ONLY Run 2 (frame 950, 1 tier 132x64, scene 新手湖B)
            cp_out = root / "pub_roco2"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "center-publish",
                "--template", str(tpl), "--job", str(job_dir), "--run", run2_id,
                "--workers", "1", "--out-dir", str(cp_out),
            ], check=True)
            doc2 = json.loads((cp_out / "dataset-manifest.json").read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in doc2["frames"]], [950])
            self.assertEqual(doc2["frames"][0]["scene"], "新手湖B")
            self.assertEqual(list(doc2["tiers"]), ["132x64"])
            self.assertEqual(set(doc2["channels"]), {"tonemapped", "lit_hdr", "depth"})
            for item in doc2["frames"][0]["tiers"]["132x64"].values():
                rel = item["path"].split(":", 2)[2]
                self.assertTrue(rel.startswith(f"{run2_dir.name}/"), item["path"])
                self.assertEqual(item["sha256"], hashlib.sha256((job_dir / rel).read_bytes()).hexdigest())
            self.assertTrue((cp_out / "previews.json").is_file())

    def test_yh_replay_two_consecutive_runs_same_output_publishes_only_second_run(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "fedcba987654"
            job_dir.mkdir()

            def _run_yh_main(heights, atts, *, frames=1, burst=0, first_frame=100, scene="新手城A", extra_args=()):
                dev_root = root / f"_yh_dev_{first_frame}_{burst}_{len(extra_args)}"
                dev_root.mkdir(exist_ok=True)
                state = {"base": None, "props": {}, "stopped": False, "dev_bases": [], "dev_labels": [], "seg_idx": 0}

                def map_dev(p):
                    return dev_root / p.lstrip("/")

                def populate_segment(seg_dir, fnum):
                    seg_dir.mkdir(parents=True, exist_ok=True)
                    rfiles = []
                    for h in heights:
                        w = h * 2
                        for att in (a.strip() for a in atts.split(",") if a.strip()):
                            data = _make_top_bright_hdr(w, h) if att == "0" else _make_top_near_depth(w, h)
                            name = f"f{fnum:010d}_replay_a{att}_{w}x{h}.raw"
                            (seg_dir / name).write_bytes(data)
                            rfiles.append(name)
                    rdoc = {"frame": fnum, "fence_ok": True, "files": rfiles, "wall_ns": 1797330000000000000 + fnum}
                    (seg_dir / "replay.json").write_text(json.dumps(rdoc), encoding="utf-8")
                    (seg_dir / "summary.json").write_text(json.dumps({"frame": fnum, "err": ""}), encoding="utf-8")

                def populate_burst(bdir, lbl):
                    bdir.mkdir(parents=True, exist_ok=True)
                    t0, dt = 1_000_000_000, 200_000_000
                    csv_lines = ["seq,frame,t_ns,dt_ns,gap_before,file,write_us"]
                    total_bytes = 0
                    for idx in range(burst):
                        fnum = first_frame + idx
                        ts = t0 + idx * dt
                        rfiles = []
                        for h in heights:
                            w = h * 2
                            for att in (a.strip() for a in atts.split(",") if a.strip()):
                                data = _make_top_bright_hdr(w, h) if att == "0" else _make_top_near_depth(w, h)
                                name = f"f{fnum:010d}_replay_a{att}_{w}x{h}.raw"
                                (bdir / name).write_bytes(data)
                                total_bytes += len(data)
                                rfiles.append(name)
                        rdoc = {
                            "frame": fnum,
                            "fence_ok": True,
                            "present_ns": ts,
                            "interval_ns": dt,
                            "wall_ns": 1797330000000000000 + idx * dt,
                            "files": rfiles,
                        }
                        (bdir / f"f{fnum:010d}.replay.json").write_text(json.dumps(rdoc), encoding="utf-8")
                        csv_lines.append(f"{idx},{fnum},{ts},{dt},0,f{fnum:010d}.replay.json,0")
                    (bdir / "index.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
                    (bdir / "summary.json").write_text(json.dumps({
                        "label": lbl,
                        "first_frame": first_frame,
                        "last_frame": first_frame + burst - 1,
                        "replay_frames_written": burst,
                        "replay_bytes_written": total_bytes,
                        "err": "",
                    }), encoding="utf-8")

                def fake_adb(_serial, *cmd_args, binary=False, timeout=90):
                    if cmd_args[:2] == ("exec-out", "screencap -p"):
                        return b"\x89PNG\r\n\x1a\n"
                    if cmd_args[0] == "logcat":
                        return ""
                    if cmd_args[0] == "shell":
                        cmd = cmd_args[1]
                        if cmd.startswith("getprop "):
                            return state["props"].get(cmd.split()[1], "")
                        if "setprop " in cmd:
                            for part in cmd.split(" && "):
                                toks = part.strip().split(None, 2)
                                if len(toks) >= 2 and toks[0] == "setprop":
                                    k = toks[1]
                                    v = toks[2].strip("'\"") if len(toks) > 2 else ""
                                    state["props"][k] = v
                                    if k == "debug.knobs.framedump_dir" and v:
                                        state["base"] = v
                                        state["dev_bases"].append(v)
                                    if k == "debug.knobs.framedump_go" and v:
                                        state["dev_labels"].append(v)
                                        target = map_dev(state["base"]) / v
                                        if burst:
                                            populate_burst(target, v)
                                        else:
                                            populate_segment(target, first_frame + state["seg_idx"])
                                            state["seg_idx"] += 1
                            return ""
                        if cmd == "wm size":
                            return "Physical size: 2800x1272"
                        if cmd.startswith("pidof "):
                            return "" if state["stopped"] else "54321"
                        if cmd.startswith("su -c "):
                            import shlex
                            import shutil
                            inner = shlex.split(cmd)[2]
                            if inner.startswith("test ! -e "):
                                target = shlex.split(inner)[3]
                                exists = map_dev(target).exists()
                                if "&& echo absent" in inner:
                                    return "" if exists else "absent"
                                if exists:
                                    raise subprocess.CalledProcessError(1, ["adb", "shell", cmd])
                                return ""
                            if inner.startswith("test -e "):
                                target = shlex.split(inner)[2]
                                return "yes" if map_dev(target).exists() else ""
                            if inner.startswith("cat "):
                                p = map_dev(shlex.split(inner)[1])
                                return p.read_text(encoding="utf-8") if p.exists() else ""
                            if inner.startswith("ls "):
                                return _fake_ls(inner, map_dev)
                            if "&& sha256sum " in inner:
                                return _fake_sha256sum(inner, lambda d, n: (map_dev(d) / n).read_bytes())
                            if inner.startswith("rm -rf "):
                                for t in shlex.split(inner)[2:]:
                                    shutil.rmtree(map_dev(t), ignore_errors=True)
                                return ""
                            if inner.startswith("rm -f "):
                                for t in shlex.split(inner)[2:]:
                                    map_dev(t).unlink(missing_ok=True)
                                return ""
                    return ""

                def fake_pull(_serial, directory, local, names, fast=False):
                    src_dir = map_dev(directory)
                    for name in names:
                        (Path(local) / name).write_bytes((src_dir / name).read_bytes())

                class FakeProc:
                    def __init__(self, ctrl_dir):
                        self._ctrl = Path(ctrl_dir)
                        self._done = False
                    def poll(self):
                        return 0 if self._done else None
                    def send_signal(self, _sig):
                        self._done = True
                        state["stopped"] = True
                        self._ctrl.mkdir(parents=True, exist_ok=True)
                        (self._ctrl / "session-control.json").write_text(
                            json.dumps({"recovery": {"status": "reported_complete"}}), encoding="utf-8"
                        )
                    def wait(self, timeout=None):
                        self._done = True
                        state["stopped"] = True
                        return 0

                before = {p.name for p in job_dir.iterdir()}
                argv = [
                    "yh_replay.py", "TESTSER",
                    "--stay-title",
                    "--enter-wait", "0",
                    "--ingame-wait", "0",
                    "--interval", "0",
                    "--heights", ",".join(map(str, heights)),
                    "--atts", atts,
                    "--scene", scene,
                    "--out", str(job_dir),
                    *(["--burst", str(burst), "--burst-motion", "static"] if burst else ["--frames", str(frames)]),
                    *extra_args,
                ]
                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.object(yh_replay.replay, "lock_fds", return_value=[3]), \
                     mock.patch.object(yh_replay, "adb", side_effect=fake_adb), \
                     mock.patch.object(yh_replay, "pull_files", side_effect=fake_pull), \
                     mock.patch.object(
                         yh_replay.subprocess,
                         "Popen",
                         side_effect=lambda cmd, **kw: FakeProc(cmd[cmd.index("--out") + 1]),
                     ), \
                     mock.patch.object(yh_replay.replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                     mock.patch.object(yh_replay.time, "sleep", return_value=None):
                    rc = yh_replay.main()
                after = {p.name for p in job_dir.iterdir()}
                new_dirs = sorted(after - before)
                run_dir = (job_dir / new_dirs[0]) if len(new_dirs) == 1 else None
                return rc, run_dir, state["dev_bases"], state["dev_labels"]

            # Run 1 into job_dir: 2 segment frames (100, 101), 2 tiers (64, 128), 2 channels (0=lit_hdr, 4=depth)
            rc1, run1_dir, bases1, labels1 = _run_yh_main([64, 128], "0,4", frames=2, first_frame=100, scene="新手城A")
            self.assertEqual(rc1, 0)
            self.assertIsNotNone(run1_dir)
            rep1 = json.loads((run1_dir / "report.json").read_text(encoding="utf-8"))
            run1_id = rep1["run_id"]

            # Run 2 into the SAME job_dir: 3 burst frames (500..502), 1 tier (64), 1 channel (0=lit_hdr only)
            rc2, run2_dir, bases2, labels2 = _run_yh_main([64], "0", burst=3, first_frame=500, scene="新手城B")
            self.assertEqual(rc2, 0)
            self.assertIsNotNone(run2_dir)
            rep2 = json.loads((run2_dir / "report.json").read_text(encoding="utf-8"))
            run2_id = rep2["run_id"]

            self.assertNotEqual(run1_dir, run2_dir)
            self.assertNotEqual(run1_id, run2_id)
            self.assertNotEqual(bases1[0], bases2[0])
            self.assertTrue(set(labels1).isdisjoint(set(labels2)))

            # Reusing run1_dir via --run-dir without --resume is refused and leaves Run 1 untouched
            rep1_bytes = (run1_dir / "report.json").read_bytes()
            rc_refuse, _, _, _ = _run_yh_main(
                [64], "0", frames=1, first_frame=999, scene="覆盖尝试", extra_args=("--run-dir", str(run1_dir))
            )
            self.assertEqual(rc_refuse, 1)
            self.assertEqual((run1_dir / "report.json").read_bytes(), rep1_bytes)

            # Drop stray Run 1 replay + raw files inside Run 2's directory (including inside burst/)
            stale_seg = run2_dir / "seg_stale"
            stale_seg.mkdir()
            stale_raw = stale_seg / "f0000000100_replay_a0_128x64.raw"
            stale_raw.write_bytes(_make_top_bright_hdr(128, 64))
            (stale_seg / "replay.json").write_text(
                json.dumps({"frame": 100, "fence_ok": True, "files": [stale_raw.name]}),
                encoding="utf-8",
            )
            stray_burst_raw = run2_dir / "burst" / "f0000000101_replay_a4_128x64.raw"
            stray_burst_raw.write_bytes(_make_top_near_depth(128, 64))
            (run2_dir / "burst" / "f0000000101.replay.json").write_text(
                json.dumps({"frame": 101, "fence_ok": True, "files": [stray_burst_raw.name]}),
                encoding="utf-8",
            )

            tpl = root / "template_yh.json"
            tpl.write_text(json.dumps({
                "result_id": "yh-iso-test",
                "title": "异环隔离测试",
                "labels": {"game_id": yh_replay.PACKAGE},
                "dataset": {"name": "异环隔离", "version": "20261215", "purpose": "隔离回归"},
                "limitations": ["test"],
            }), encoding="utf-8")

            # Without --run, multi-run job_dir fails closed
            ambig = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir),
                "--out", str(root / "pub_ambig" / "dataset-manifest.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(ambig.returncode, 0)

            # With --run <run2_id>, center-publish publishes ONLY Run 2 (frames 500..502, tier 128x64, channel lit_hdr only)
            cp_out = root / "pub_yh2"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "center-publish",
                "--template", str(tpl), "--job", str(job_dir), "--run", run2_id,
                "--workers", "1", "--out-dir", str(cp_out),
            ], check=True)
            doc2 = json.loads((cp_out / "dataset-manifest.json").read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in doc2["frames"]], [500, 501, 502])
            self.assertEqual(doc2["frames"][0]["scene"], "新手城B")
            self.assertEqual(list(doc2["tiers"]), ["128x64"])
            self.assertEqual(set(doc2["channels"]), {"lit_hdr"})
            self.assertIn("timing", doc2)
            self.assertEqual(len(doc2["segments"]), 1)
            for f in doc2["frames"]:
                for item in f["tiers"]["128x64"].values():
                    rel = item["path"].split(":", 2)[2]
                    self.assertTrue(rel.startswith(f"{run2_dir.name}/"), item["path"])
                    self.assertEqual(item["sha256"], hashlib.sha256((job_dir / rel).read_bytes()).hexdigest())
            self.assertTrue((cp_out / "previews.json").is_file())

            # Passing the specific run directory directly via --job <job_dir>/<run2_dir> also works
            direct_manifest = root / "pub_yh2_direct" / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(run2_dir),
                "--out", str(direct_manifest),
            ], check=True)
            direct_doc = json.loads(direct_manifest.read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in direct_doc["frames"]], [500, 501, 502])

            # Tampering burst/index.csv in Run 2 causes release.py manifest to reject
            clock_file = run2_dir / "burst" / "index.csv"
            orig_clock = clock_file.read_bytes()
            clock_file.write_bytes(orig_clock + b" ")
            tampered = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir), "--run", run2_id,
                "--out", str(root / "pub_tamper" / "dataset-manifest.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(tampered.returncode, 0)
            clock_file.write_bytes(orig_clock)

    def test_gi_resume_duplicate_frame_preserves_original_raw_and_completed_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "112233aabbcc"
            job_dir.mkdir()
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)

            rc1, run1_dir, _, _ = self._run_gi_capture_via_main(
                job_dir, fake_so,
                heights=[16],
                frames_spec=[
                    (40, [16], ("t_a0", "l_a0", "g_a3", "g_a1")),
                    (41, [16], ("t_a0", "l_a0", "g_a3", "g_a1")),
                ],
                ui=False,
                extra_args=("--scene", "原神场景A"),
            )
            self.assertEqual(rc1, 0)
            rep1_before = (run1_dir / "report.json").read_bytes()
            man1_before = (run1_dir / capture_run.MANIFEST_FILE).read_bytes()
            run1_id = json.loads(rep1_before)["run_id"]
            f40_path = run1_dir / "replay" / "b0" / "f0000000040_replay_t_a0_32x16.raw"
            f40_before = f40_path.read_bytes()

            # Resuming with duplicate frame 40 (with different pixel bytes) must fail WITHOUT overwriting f40 or manifest
            with mock.patch("test_capture_run._make_gi_raw", side_effect=lambda w, h, seed: bytes([0xAA]) * (w * h * 4)):
                rc_dup, _, _, _ = self._run_gi_capture_via_main(
                    job_dir, fake_so,
                    heights=[16],
                    frames_spec=[
                        (40, [16], ("t_a0", "l_a0", "g_a3", "g_a1")),
                        (42, [16], ("t_a0", "l_a0", "g_a3", "g_a1")),
                    ],
                    ui=False,
                    extra_args=("--scene", "原神场景A", "--resume", run1_id),
                )
            self.assertEqual(rc_dup, 1)
            self.assertEqual(f40_path.read_bytes(), f40_before)
            self.assertEqual((run1_dir / capture_run.MANIFEST_FILE).read_bytes(), man1_before)
            self.assertEqual((run1_dir / "report.json").read_bytes(), rep1_before)
            self.assertEqual(json.loads((run1_dir / capture_run.MANIFEST_FILE).read_text())["status"], "completed")
            verified = capture_run.load_verified_run(run1_dir, report=json.loads(rep1_before))
            self.assertEqual([f["frame"] for f in verified["frames"]], [40, 41])

            # Control: resuming with new frames 60, 61 succeeds and preserves all 4 frames
            # First test Finding #4: new frame 60 FIRST, duplicate frame 40 SECOND must STILL restore completed [40, 41]
            rc_dup2, _, _, _ = self._run_gi_capture_via_main(
                job_dir, fake_so,
                heights=[16],
                frames_spec=[
                    (60, [16], ("t_a0", "l_a0", "g_a3", "g_a1")),
                    (40, [16], ("t_a0", "l_a0", "g_a3", "g_a1")),
                ],
                ui=False,
                extra_args=("--scene", "原神场景A", "--resume", run1_id),
            )
            self.assertEqual(rc_dup2, 1)
            self.assertEqual(f40_path.read_bytes(), f40_before)
            self.assertEqual((run1_dir / capture_run.MANIFEST_FILE).read_bytes(), man1_before)
            self.assertEqual((run1_dir / "report.json").read_bytes(), rep1_before)
            verified_after_dup2 = capture_run.load_verified_run(run1_dir, report=json.loads(rep1_before))
            self.assertEqual([f["frame"] for f in verified_after_dup2["frames"]], [40, 41])

            # Finding #5: resuming with a different gray-layer .so or different --atts is refused
            other_so = root / "libVkLayer_other.so"
            other_so.write_bytes(b"\x7fELF" + b"\x01" * 64)
            rc_so, _, _, _ = self._run_gi_capture_via_main(
                job_dir, other_so,
                heights=[16],
                frames_spec=[(70, [16], ("t_a0", "l_a0", "g_a3", "g_a1")), (71, [16], ("t_a0", "l_a0", "g_a3", "g_a1"))],
                ui=False,
                extra_args=("--scene", "原神场景A", "--resume", run1_id),
            )
            self.assertEqual(rc_so, 1)
            rc_att, _, _, _ = self._run_gi_capture_via_main(
                job_dir, fake_so,
                heights=[16],
                frames_spec=[(70, [16], ("t_a0", "l_a0", "g_a3", "g_a1")), (71, [16], ("t_a0", "l_a0", "g_a3", "g_a1"))],
                ui=False,
                extra_args=("--scene", "原神场景A", "--atts", "1", "--resume", run1_id),
            )
            self.assertEqual(rc_att, 1)
            self.assertEqual((run1_dir / "report.json").read_bytes(), rep1_before)

            # Finding #1 (end-to-end via gi_replay.main): pre-existing stray raw in replay/ + missing raw in pulled archive
            # must fail BEFORE commit, NOT register the stray file, and preserve completed Run 1.
            stray_f62 = run1_dir / "replay" / "f0000000062_replay_t_a0_32x16.raw"
            stray_f62.write_bytes(b"\xEE" * (32 * 16 * 4))
            rc_omit, _, _, _ = self._run_gi_capture_via_main(
                job_dir, fake_so,
                heights=[16],
                frames_spec=[
                    (62, [16], ("t_a0", "l_a0", "g_a3", "g_a1")),
                    (63, [16], ("t_a0", "l_a0", "g_a3", "g_a1")),
                ],
                ui=False,
                extra_args=("--scene", "原神场景A", "--resume", run1_id),
                omit_pulled=("f0000000062_replay_t_a0_32x16.raw",),
            )
            self.assertEqual(rc_omit, 1)
            self.assertEqual((run1_dir / capture_run.MANIFEST_FILE).read_bytes(), man1_before)
            self.assertEqual((run1_dir / "report.json").read_bytes(), rep1_before)
            stray_f62.unlink(missing_ok=True)

            # Round-4 Finding #2 (GI commit I/O failure): if os.rename fails when committing staging/<seg> -> replay/<seg>,
            # the failed segment must be moved to broken/ without corrupting replay/ or manifest so retry succeeds.
            real_rename = os.rename
            move_calls = [0]
            def _flaky_rename(src, dst):
                if Path(dst).parent == (run1_dir / "replay"):
                    move_calls[0] += 1
                    if move_calls[0] == 1:
                        raise OSError("simulated I/O error committing staged segment")
                return real_rename(src, dst)
            with mock.patch.object(gi_replay.os, "rename", side_effect=_flaky_rename):
                rc_io, _, _, _ = self._run_gi_capture_via_main(
                    job_dir, fake_so,
                    heights=[16],
                    frames_spec=[
                        (60, [16], ("t_a0", "l_a0", "g_a3", "g_a1")),
                        (61, [16], ("t_a0", "l_a0", "g_a3", "g_a1")),
                    ],
                    ui=False,
                    extra_args=("--scene", "原神场景A", "--resume", run1_id),
                )
            self.assertEqual(rc_io, 1)
            self.assertGreaterEqual(move_calls[0], 1)
            self.assertFalse((run1_dir / "replay" / "b2").exists())
            self.assertEqual((run1_dir / capture_run.MANIFEST_FILE).read_bytes(), man1_before)
            self.assertEqual((run1_dir / "report.json").read_bytes(), rep1_before)

            # Round-3 Finding #1 & Round-4 Finding #2: after failed [60, 40] resume and mid-commit I/O error,
            # NO manual cleanup of b2_* / f60_* is needed! Immediate retry with [60, 61] directly succeeds.
            rc_ok, _, _, _ = self._run_gi_capture_via_main(
                job_dir, fake_so,
                heights=[16],
                frames_spec=[
                    (60, [16], ("t_a0", "l_a0", "g_a3", "g_a1")),
                    (61, [16], ("t_a0", "l_a0", "g_a3", "g_a1")),
                ],
                ui=False,
                extra_args=("--scene", "原神场景A", "--resume", run1_id),
            )
            self.assertEqual(rc_ok, 0)
            rep_after = json.loads((run1_dir / "report.json").read_text(encoding="utf-8"))
            verified2 = capture_run.load_verified_run(run1_dir, report=rep_after)
            self.assertEqual([f["frame"] for f in verified2["frames"]], [40, 41, 60, 61])

            # Round-3 Finding #4 (effective repeated --knob order):
            # Run with --knob x=16 --knob x=32 (effective x=32) must reject --knob x=32 --knob x=16 (effective x=16),
            # while accepting --knob x=32.
            rc_k1, run_k_dir, _, _ = self._run_gi_capture_via_main(
                job_dir, fake_so,
                heights=[16],
                frames_spec=[(10, [16], ("t_a0", "l_a0", "g_a3", "g_a1")), (11, [16], ("t_a0", "l_a0", "g_a3", "g_a1"))],
                ui=False,
                extra_args=("--scene", "旋钮顺序", "--knob", "x=16", "--knob", "x=32"),
            )
            self.assertEqual(rc_k1, 0)
            run_k_id = json.loads((run_k_dir / "report.json").read_text(encoding="utf-8"))["run_id"]
            rc_k_bad, _, _, _ = self._run_gi_capture_via_main(
                job_dir, fake_so,
                heights=[16],
                frames_spec=[(12, [16], ("t_a0", "l_a0", "g_a3", "g_a1")), (13, [16], ("t_a0", "l_a0", "g_a3", "g_a1"))],
                ui=False,
                extra_args=("--scene", "旋钮顺序", "--knob", "x=32", "--knob", "x=16", "--resume", run_k_id),
            )
            self.assertEqual(rc_k_bad, 1)
            rc_k_ok, _, _, _ = self._run_gi_capture_via_main(
                job_dir, fake_so,
                heights=[16],
                frames_spec=[(12, [16], ("t_a0", "l_a0", "g_a3", "g_a1")), (13, [16], ("t_a0", "l_a0", "g_a3", "g_a1"))],
                ui=False,
                extra_args=("--scene", "旋钮顺序", "--knob", "x=32", "--resume", run_k_id),
            )
            self.assertEqual(rc_k_ok, 0)
            vk = capture_run.load_verified_run(run_k_dir, report=json.loads((run_k_dir / "report.json").read_text()))
            self.assertEqual([f["frame"] for f in vk["frames"]], [10, 11, 12, 13])

    def test_burst_resume_refused_gi_burst_pull_failure_preserves_device_and_roco_session_resume(self):
        # (a) GI burst pull failure must preserve device originals and not rm -rf device_base
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "aa11bb22cc33"
            job_dir.mkdir()
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)
            dev_root = root / "fake_dev"
            dev_root.mkdir()
            device_props = {}
            rm_cmds = []

            class FakeBurstDev:
                def __init__(self, _serial):
                    pass
                def shell(self, cmd, timeout=30):
                    if "dumpsys package" in cmd:
                        return "versionName=5.0"
                    if "wm size" in cmd:
                        return "Physical size: 1216x2688"
                    if "dumpsys power" in cmd:
                        return "mWakefulness=Awake"
                    if "pidof" in cmd:
                        return "7777" if device_props.get("debug.knobs.framedump") == "1" else ""
                    if cmd.startswith("getprop"):
                        return "\n".join(f"[{k}]: [{v}]" for k, v in device_props.items() if v)
                    if "setprop " in cmd:
                        for part in cmd.split(";"):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                k = toks[1]
                                v = toks[2].strip("'\"") if len(toks) >= 3 else ""
                                if v:
                                    device_props[k] = v
                                else:
                                    device_props.pop(k, None)
                                if k == "debug.knobs.framedump_go" and v:
                                    seg_dir = dev_root / f"{device_props['debug.knobs.framedump_dir'].lstrip('/')}/{v}"
                                    seg_dir.mkdir(parents=True, exist_ok=True)
                                    (seg_dir / "f0000000010_replay_t_a0_32x16.raw").write_bytes(b"\x44" * 2048)
                                    (seg_dir / "summary.json").write_text(
                                        json.dumps({"captured": 1, "first_frame": 10, "last_frame": 10, "replay_bytes_written": 2048, "err": ""}),
                                        encoding="utf-8",
                                    )
                    return ""
                def prop(self, name):
                    return device_props.get(name, "")
                def su(self, cmd, timeout=30):
                    if "&& sha256sum " in cmd:
                        return _fake_sha256sum(cmd, lambda d, n: (dev_root / d.lstrip("/") / n).read_bytes())
                    if "test ! -e " in cmd and "echo absent" in cmd:
                        target = cmd.split("test ! -e ", 1)[1].split("&&", 1)[0].strip().strip("'\"")
                        p = dev_root / target.lstrip("/")
                        return "" if p.exists() else "absent"
                    if cmd.startswith("mkdir -p "):
                        p = dev_root / cmd.split()[-1].strip("'\"").lstrip("/")
                        p.mkdir(parents=True, exist_ok=True)
                        return ""
                    if cmd.startswith("rm -rf "):
                        rm_cmds.append(cmd)
                        return ""
                    if cmd.startswith("ls -d "):
                        p = dev_root / cmd.split()[2].strip("'\"").lstrip("/")
                        return cmd.split()[2] if p.exists() else ""
                    if "echo files" in cmd:
                        return "files 1\nsummary.json\ndf /data 100 50 50 50%\nbattery 300"
                    return ""

            class FakeSessProc:
                def __enter__(self):
                    return self
                def __exit__(self, *_a):
                    return False
                def poll(self):
                    return None
                def wait(self, timeout=None):
                    device_props.pop("debug.knobs.framedump", None)
                    return 0

            argv = [
                "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                "--heights", "16", "--burst", "1", "--burst-pan-lead", "0", "--burst-pan-s", "0.01",
                "--scene", "连拍保护", "--out", str(job_dir),
            ]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(FakeBurstDev)), \
                 mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                 mock.patch.object(gi_replay.ab, "layer_absent", return_value=(True, {})), \
                 mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                 mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeSessProc()), \
                 mock.patch.object(gi_replay.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)), \
                 mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                 mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                 mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                 mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                 mock.patch.object(gi_replay, "pull_bytes", side_effect=lambda _s, rp, timeout=120: (dev_root / rp.lstrip("/")).read_bytes()), \
                 mock.patch.object(gi_replay, "burst_pull", side_effect=RuntimeError("simulated pull failure")), \
                 mock.patch.object(gi_replay.time, "sleep", return_value=None):
                rc = gi_replay.main()
            self.assertEqual(rc, 1)
            run_dir = next(job_dir.iterdir())
            rep = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
            self.assertIn("preserved_device_dir", rep)
            self.assertIn("pull_error", rep["burst"])
            self.assertEqual(rm_cmds, [])
            preserved_seg = dev_root / rep["burst"]["preserved_device_dir"].lstrip("/")
            self.assertTrue((preserved_seg / "f0000000010_replay_t_a0_32x16.raw").is_file())

            # Attempting --burst --resume on an existing completed run must be refused BEFORE mutating it
            r_done = capture_run.CaptureRun.open(
                job_dir,
                prefix="gi_replay",
                script="gi_replay.py",
                package="com.miHoYo.Yuanshen",
                device_parent="/data/data/com.miHoYo.Yuanshen/files",
                device_prefix="i3d",
            )
            r_done.finalize(ok=True)
            r_done.close()
            man_before = (r_done.run_dir / capture_run.MANIFEST_FILE).read_bytes()
            with mock.patch.object(sys, "argv", [*argv, "--resume", r_done.run_id]), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False):
                rc_br = gi_replay.main()
            self.assertEqual(rc_br, 1)
            self.assertEqual((r_done.run_dir / capture_run.MANIFEST_FILE).read_bytes(), man_before)

        # (b) Roco managed phonefarm session --resume allocates a separate control dir and preserves both frames
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "cc33dd44ee55"
            job_dir.mkdir()
            ctrl_dirs_used = []

            def _run_roco_session(frame_num, extra_args=()):
                props = {}
                state = {"stopped": False}
                seg_files = {}

                def fake_adb(_serial, *args, binary=False, timeout=90):
                    if binary:
                        return b"\x89PNGFAKE"
                    cmd = args[1] if len(args) > 1 and args[0] == "shell" else " ".join(args)
                    if cmd.startswith("getprop "):
                        return props.get(cmd.split()[1], "")
                    if "test ! -e" in cmd:
                        return "absent"
                    if "wm size" in cmd:
                        return "Physical size: 1080x2376"
                    if "cat " in cmd and "gles_layer_out.json" in cmd:
                        return json.dumps({"frames": 60, "last_frame_draws": 150})
                    if cmd.startswith("pidof "):
                        return "" if state["stopped"] else "4242"
                    if "setprop " in cmd:
                        for part in cmd.split("&&"):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                props[toks[1]] = toks[2].strip("'\"") if len(toks) >= 3 else ""
                    return ""

                class FakeSessionProc:
                    def __init__(self, ctrl_dir):
                        self._ctrl = Path(ctrl_dir)
                        ctrl_dirs_used.append(self._ctrl.name)
                        self._done = False
                        self._ctrl.mkdir(parents=True, exist_ok=True)
                    def poll(self):
                        return 0 if self._done else None
                    def send_signal(self, _sig):
                        self._done = True
                        state["stopped"] = True
                        (self._ctrl / "session-control.json").write_text(
                            json.dumps({"recovery": {"status": "reported_complete"}}), encoding="utf-8"
                        )
                    def wait(self, timeout=None):
                        self._done = True
                        state["stopped"] = True
                        return 0

                def fake_pf_json(_pf, *cmd_args):
                    if cmd_args[1] == "session-status":
                        return 0, {"phase": "ready", "session_id": "sess-1", "controller": {"actor_id": "agent", "epoch": 1}}
                    return 0, {}

                def fake_run_action(ctrl_dir, req_path, _request_id, proc=None, timeout=180.0):
                    req = json.loads(Path(req_path).read_text(encoding="utf-8"))
                    lbl = req["params"]["label"]
                    art = Path(ctrl_dir) / "gray-control" / "artifacts" / f"replay-{lbl}"
                    _write_roco_seg(art, [(132, 64)], frame=frame_num)
                    return 0, {"status": "completed"}

                argv = [
                    "roco_replay.py", "TESTSER", "--stay-title",
                    "--heights", "64", "--frames", "1", "--interval", "0", "--enter-wait", "0",
                    "--scene", "托管湖", "--out", str(job_dir), *extra_args,
                ]
                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.object(roco_replay.replay, "lock_fds", return_value=[3]), \
                     mock.patch.object(roco_replay, "phonefarm_supports_gles_api", return_value=True), \
                     mock.patch.object(roco_replay, "adb", side_effect=fake_adb), \
                     mock.patch.object(
                         roco_replay.subprocess, "Popen",
                         side_effect=lambda cmd, **kw: FakeSessionProc(cmd[cmd.index("--out") + 1]),
                     ), \
                     mock.patch.object(roco_replay.replay.ab, "pf_json", side_effect=fake_pf_json), \
                     mock.patch.object(roco_replay, "run_managed_action", side_effect=fake_run_action), \
                     mock.patch.object(roco_replay.time, "sleep", return_value=None):
                    return roco_replay.main()

            gles_so_a = root / "libGLES_A.so"
            gles_so_a.write_bytes(b"\x7fELF" + b"\x11" * 32)
            gles_so_b = root / "libGLES_B.so"
            gles_so_b.write_bytes(b"\x7fELF" + b"\x22" * 32)
            gles_so_h = root / "libGLES_H.so"
            gles_so_h.write_bytes(b"\x7fELF" + b"\x33" * 32)
            sha_a = hashlib.sha256(gles_so_a.read_bytes()).hexdigest()

            # Round-4 Finding #1: when PF_GRAY_LAYER_SO (job-pinned) and PF_GLES_LAYER_SO (host) are both set,
            # PF_GRAY_LAYER_SO takes precedence (matching phonefarm::graylayer::gles_layer_so_path_with).
            env_a = {"PF_GRAY_LAYER_API": "gles", "PF_GRAY_LAYER_SO": str(gles_so_a), "PF_GLES_LAYER_SO": str(gles_so_h)}
            env_b = {"PF_GRAY_LAYER_API": "gles", "PF_GRAY_LAYER_SO": str(gles_so_b), "PF_GLES_LAYER_SO": str(gles_so_h)}
            with mock.patch.dict(os.environ, env_a, clear=False):
                self.assertEqual(_run_roco_session(900), 0)
            run_dir = next(p for p in job_dir.iterdir() if p.is_dir() and (p / capture_run.OWNERSHIP_FILE).is_file())
            rep_900 = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_900["so_sha256"], sha_a)
            run_id = rep_900["run_id"]
            # Swapping only job-pinned PF_GRAY_LAYER_SO (A -> B) while keeping PF_GLES_LAYER_SO=H must refuse --resume
            with mock.patch.dict(os.environ, env_b, clear=False):
                self.assertEqual(_run_roco_session(902, extra_args=("--resume", run_id)), 1)
            # Unsetting both env vars (unconfirmable digest) must also refuse --resume
            with mock.patch.dict(os.environ, {"PF_GRAY_LAYER_SO": "", "PF_GLES_LAYER_SO": ""}, clear=False):
                self.assertEqual(_run_roco_session(903, extra_args=("--resume", run_id)), 1)
            # Resuming with same job-pinned A succeeds for frame 901
            with mock.patch.dict(os.environ, env_a, clear=False):
                self.assertEqual(_run_roco_session(901, extra_args=("--resume", run_id)), 0)
            self.assertEqual(len(set(ctrl_dirs_used)), 2, ctrl_dirs_used)

            # Round-4 Finding #2 (Roco non-empty seg_3 rollback on duplicate frame):
            # Resume with duplicate frame 901 writes raw/json into newly created seg_3 before record_frame rejects.
            # Rollback must remove non-empty seg_3 so immediate retry with valid frame 902 succeeds!
            with mock.patch.dict(os.environ, env_a, clear=False):
                self.assertEqual(_run_roco_session(901, extra_args=("--resume", run_id)), 1)
            self.assertFalse((run_dir / "seg_3").exists())
            with mock.patch.dict(os.environ, env_a, clear=False):
                self.assertEqual(_run_roco_session(902, extra_args=("--resume", run_id)), 0)
            verified = capture_run.load_verified_run(run_dir, report=json.loads((run_dir / "report.json").read_text(encoding="utf-8")))
            self.assertEqual([f["frame"] for f in verified["frames"]], [900, 901, 902])

    def test_metadata_enforcement_multi_run_ambiguity_and_relative_paths(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_name = "998877665544"
            job_dir = root / job_name
            job_dir.mkdir()

            def _run_yh(out_arg, heights, atts, *, first_frame, scene, burst=0, extra_args=(), cwd=None):
                dev_root = root / f"_dev_rel_{first_frame}_{scene}_{burst}_{len(extra_args)}"
                dev_root.mkdir(exist_ok=True)
                state = {"base": None, "props": {}, "stopped": False}

                def map_dev(p):
                    return dev_root / p.lstrip("/")

                def populate_seg(seg_dir):
                    seg_dir.mkdir(parents=True, exist_ok=True)
                    rfiles = []
                    for h in heights:
                        w = h * 2
                        for att in (a.strip() for a in atts.split(",") if a.strip()):
                            data = _make_top_bright_hdr(w, h) if att == "0" else _make_top_near_depth(w, h)
                            name = f"f{first_frame:010d}_replay_a{att}_{w}x{h}.raw"
                            (seg_dir / name).write_bytes(data)
                            rfiles.append(name)
                    (seg_dir / "replay.json").write_text(
                        json.dumps({"frame": first_frame, "fence_ok": True, "files": rfiles, "wall_ns": 1797330000000000000}),
                        encoding="utf-8",
                    )
                    (seg_dir / "summary.json").write_text(json.dumps({"frame": first_frame, "err": ""}), encoding="utf-8")

                def fake_adb(_serial, *cmd_args, binary=False, timeout=90):
                    if cmd_args[:2] == ("exec-out", "screencap -p"):
                        return b"\x89PNG\r\n\x1a\n"
                    if cmd_args[0] == "logcat":
                        return ""
                    if cmd_args[0] == "shell":
                        cmd = cmd_args[1]
                        if cmd.startswith("getprop "):
                            return state["props"].get(cmd.split()[1], "")
                        if "setprop " in cmd:
                            for part in cmd.split(" && "):
                                toks = part.strip().split(None, 2)
                                if len(toks) >= 2 and toks[0] == "setprop":
                                    k, v = toks[1], (toks[2].strip("'\"") if len(toks) > 2 else "")
                                    state["props"][k] = v
                                    if k == "debug.knobs.framedump_dir" and v:
                                        state["base"] = v
                                    if k == "debug.knobs.framedump_go" and v:
                                        populate_seg(map_dev(state["base"]) / v)
                            return ""
                        if cmd == "wm size":
                            return "Physical size: 2800x1272"
                        if cmd.startswith("pidof "):
                            return "" if state["stopped"] else "54321"
                        if cmd.startswith("su -c "):
                            import shlex, shutil
                            inner = shlex.split(cmd)[2]
                            if inner.startswith("test ! -e "):
                                exists = map_dev(shlex.split(inner)[3]).exists()
                                if "&& echo absent" in inner:
                                    return "" if exists else "absent"
                                if exists:
                                    raise subprocess.CalledProcessError(1, ["adb", "shell", cmd])
                                return ""
                            if inner.startswith("ls "):
                                return _fake_ls(inner, map_dev)
                            if "&& sha256sum " in inner:
                                return _fake_sha256sum(inner, lambda d, n: (map_dev(d) / n).read_bytes())
                            if inner.startswith("rm -rf "):
                                for t in shlex.split(inner)[2:]:
                                    shutil.rmtree(map_dev(t), ignore_errors=True)
                                return ""
                    return ""

                def fake_pull(_serial, directory, local, names, fast=False):
                    src = map_dev(directory)
                    for name in names:
                        (Path(local) / name).write_bytes((src / name).read_bytes())

                class FakeProc:
                    def __init__(self, ctrl_dir):
                        self._ctrl = Path(ctrl_dir)
                        self._done = False
                    def poll(self):
                        return 0 if self._done else None
                    def send_signal(self, _sig):
                        self._done = True
                        state["stopped"] = True
                        self._ctrl.mkdir(parents=True, exist_ok=True)
                        (self._ctrl / "session-control.json").write_text(
                            json.dumps({"recovery": {"status": "reported_complete"}}), encoding="utf-8"
                        )
                    def wait(self, timeout=None):
                        self._done = True
                        state["stopped"] = True
                        return 0

                argv = [
                    "yh_replay.py", "TESTSER", "--stay-title", "--enter-wait", "0", "--ingame-wait", "0",
                    "--interval", "0", "--heights", ",".join(map(str, heights)), "--atts", atts,
                    "--scene", scene, "--out", out_arg,
                    *(["--burst", str(burst), "--burst-motion", "static"] if burst else ["--frames", "1"]),
                    *extra_args,
                ]
                prev_cwd = os.getcwd()
                try:
                    if cwd is not None:
                        os.chdir(cwd)
                    with mock.patch.object(sys, "argv", argv), \
                         mock.patch.object(yh_replay.replay, "lock_fds", return_value=[3]), \
                         mock.patch.object(yh_replay, "adb", side_effect=fake_adb), \
                         mock.patch.object(yh_replay, "pull_files", side_effect=fake_pull), \
                         mock.patch.object(yh_replay.subprocess, "Popen", side_effect=lambda cmd, **kw: FakeProc(cmd[cmd.index("--out") + 1])), \
                         mock.patch.object(yh_replay.replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                         mock.patch.object(yh_replay.time, "sleep", return_value=None):
                        return yh_replay.main()
                finally:
                    os.chdir(prev_cwd)

            # 1. Relative --out works cleanly (with managed default PF_GRAY_LAYER_SO pinned)
            vk_so_a = root / "libVk_A.so"
            vk_so_a.write_bytes(b"\x7fELF" + b"\xAA" * 32)
            vk_so_b = root / "libVk_B.so"
            vk_so_b.write_bytes(b"\x7fELF" + b"\xBB" * 32)
            with mock.patch.dict(os.environ, {"PF_GRAY_LAYER_SO": str(vk_so_a)}, clear=False):
                self.assertEqual(_run_yh(job_name, [64], "0,4", first_frame=100, scene="新手城A", cwd=root), 0)
            run1_dir = next(job_dir.iterdir())
            rep1_orig = (run1_dir / "report.json").read_text(encoding="utf-8")
            run1_id = json.loads(rep1_orig)["run_id"]

            # 1b. Round-3 Finding #4: swapping PF_GRAY_LAYER_SO or unsetting it must reject --resume
            with mock.patch.dict(os.environ, {"PF_GRAY_LAYER_SO": str(vk_so_b)}, clear=False):
                self.assertEqual(
                    _run_yh(job_name, [64], "0,4", first_frame=101, scene="新手城A", extra_args=("--resume", run1_id), cwd=root),
                    1,
                )
            with mock.patch.dict(os.environ, {"PF_GRAY_LAYER_SO": ""}, clear=False):
                self.assertEqual(
                    _run_yh(job_name, [64], "0,4", first_frame=102, scene="新手城A", extra_args=("--resume", run1_id), cwd=root),
                    1,
                )
            self.assertEqual((run1_dir / "report.json").read_text(encoding="utf-8"), rep1_orig)

            # 2. Resuming with a different scene is rejected without touching Run 1
            self.assertEqual(
                _run_yh(job_name, [64], "0,4", first_frame=200, scene="新手城B", extra_args=("--resume", run1_id), cwd=root),
                1,
            )
            self.assertEqual((run1_dir / "report.json").read_text(encoding="utf-8"), rep1_orig)

            # 2b. Resuming with --burst is also rejected without touching Run 1's completed manifest
            man1_orig = (run1_dir / capture_run.MANIFEST_FILE).read_bytes()
            self.assertEqual(
                _run_yh(job_name, [64], "0,4", first_frame=200, scene="新手城A", burst=2, extra_args=("--resume", run1_id), cwd=root),
                1,
            )
            self.assertEqual((run1_dir / capture_run.MANIFEST_FILE).read_bytes(), man1_orig)
            self.assertEqual((run1_dir / "report.json").read_text(encoding="utf-8"), rep1_orig)

            # 3. Relative --job from parent directory publishes cleanly with relative job:<id>:<rel> paths
            tpl = root / "tpl.json"
            tpl.write_text(json.dumps({
                "result_id": "yh-rel-test", "title": "异环相对路径",
                "labels": {"game_id": yh_replay.PACKAGE},
                "dataset": {"name": "异环", "version": "20261215", "purpose": "test"},
                "limitations": ["test"],
            }), encoding="utf-8")
            rel_manifest = root / "pub_rel" / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", job_name, "--out", str(rel_manifest),
            ], cwd=root, check=True)
            rel_doc = json.loads(rel_manifest.read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in rel_doc["frames"]], [100])
            self.assertEqual(rel_doc["frames"][0]["scene"], "新手城A")

            # 4. Swapping in a legacy report without run_id (with another scene) inside a managed run dir is rejected
            swapped = dict(json.loads(rep1_orig))
            for k in ("run_id", "capture_run", "capture_manifest", "run_files"):
                swapped.pop(k, None)
            swapped["scene"] = "伪造场景"
            (run1_dir / "report.json").write_text(json.dumps(swapped), encoding="utf-8")
            bad_swap = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", job_name, "--out", str(root / "pub_swap" / "m.json"),
            ], cwd=root, capture_output=True, text=True)
            self.assertNotEqual(bad_swap.returncode, 0)
            (run1_dir / "report.json").write_text(rep1_orig, encoding="utf-8")

            # 5. Adding an in-progress Run 2 (no report.json yet) makes bare --job ambiguous (fail closed)
            r2 = capture_run.CaptureRun.open(
                job_dir, prefix="yh_replay", script="yh_replay.py", package=yh_replay.PACKAGE,
                device_parent=f"/data/data/{yh_replay.PACKAGE}/files", device_prefix="yh_replay",
            )
            r2.close()
            ambig = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", job_name, "--out", str(root / "pub_ambig" / "m.json"),
            ], cwd=root, capture_output=True, text=True)
            self.assertNotEqual(ambig.returncode, 0)

            # 6. Even when Run 2 has a half-written/corrupted report.json, explicitly selecting Run 1 succeeds
            (r2.run_dir / "report.json").write_text("{truncated_json", encoding="utf-8")
            sel_manifest = root / "pub_sel" / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", f"{job_name}/{run1_dir.name}", "--out", str(sel_manifest),
            ], cwd=root, check=True)
            sel_doc = json.loads(sel_manifest.read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in sel_doc["frames"]], [100])
            self.assertEqual(sel_doc["frames"][0]["scene"], "新手城A")

            # 7. Finding #6: --run-dir yh_replay_<A> whose actual capture_run.json run_id is B:
            #    --run <A> must NOT select B; --run <B> and --job <job>/yh_replay_<A> succeed;
            #    combining --job <job>/yh_replay_<A> --run <A> fails.
            custom_job = root / "121212343434"
            custom_job.mkdir()
            alias_dir = custom_job / "yh_replay_20261215-000001-aaaaaaaa"
            self.assertEqual(
                _run_yh(
                    str(custom_job), [64], "0", first_frame=400, scene="定制目录",
                    extra_args=("--run-dir", str(alias_dir)),
                ),
                0,
            )
            actual_b = json.loads((alias_dir / capture_run.OWNERSHIP_FILE).read_text(encoding="utf-8"))["run_id"]
            self.assertNotEqual(actual_b, "20261215-000001-aaaaaaaa")
            wrong_id = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(custom_job), "--run", "20261215-000001-aaaaaaaa",
                "--out", str(root / "pub_wrong_id" / "m.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(wrong_id.returncode, 0)
            conflict_sel = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(alias_dir), "--run", "20261215-000001-aaaaaaaa",
                "--out", str(root / "pub_conflict" / "m.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(conflict_sel.returncode, 0)
            right_id_manifest = root / "pub_right_id" / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(custom_job), "--run", actual_b,
                "--out", str(right_id_manifest),
            ], check=True)
            self.assertEqual([f["frame"] for f in json.loads(right_id_manifest.read_text())["frames"]], [400])
            dir_sel_manifest = root / "pub_dir_sel" / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(alias_dir),
                "--out", str(dir_sel_manifest),
            ], check=True)
            self.assertEqual([f["frame"] for f in json.loads(dir_sel_manifest.read_text())["frames"]], [400])

    def test_gi_missing_pulled_raw_sessions_archive_failure_and_burst_verify_failure(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)

            # (a) Finding #1: batch resume where pulled archive omits one raw file listed in replay.json,
            #     while a stray same-named file sits in replay/ -> MUST reject and NOT register the stray file.
            job_a = root / "aa00bb00cc00"
            job_a.mkdir()
            rc1, run1_dir, _, _ = self._run_gi_capture_via_main(
                job_a, fake_so,
                heights=[16],
                frames_spec=[
                    (40, [16], ("t_a0", "l_a0", "g_a3", "g_a1")),
                    (41, [16], ("t_a0", "l_a0", "g_a3", "g_a1")),
                ],
                ui=False,
                extra_args=("--scene", "防残留"),
            )
            self.assertEqual(rc1, 0)
            rep1_before = (run1_dir / "report.json").read_bytes()
            man1_before = (run1_dir / capture_run.MANIFEST_FILE).read_bytes()
            run1_id = json.loads(rep1_before)["run_id"]
            stray_f60 = run1_dir / "replay" / "f0000000060_replay_t_a0_32x16.raw"
            stray_f60.write_bytes(b"\xEE" * (32 * 16 * 4))

            # Patch _run_gi_capture_via_main's pull_replay_segment behavior via a targeted run_batch invocation
            orig_open = capture_run.CaptureRun.open
            resumed_run = orig_open(
                job_a, prefix="gi_replay", script="gi_replay.py", package="com.miHoYo.Yuanshen",
                resume=run1_id,
            )
            try:
                stage_check = tempfile.mkdtemp(dir=str(run1_dir / "replay"))
                try:
                    rep_doc = {"frame": 60, "fence_ok": True, "files": [
                        "f0000000060_replay_t_a0_32x16.raw",
                        "f0000000060_replay_l_a0_32x16.raw",
                    ]}
                    (Path(stage_check) / "f0000000060_replay_l_a0_32x16.raw").write_bytes(_make_gi_raw(32, 16, 60))
                    with self.assertRaisesRegex(capture_run.CaptureRunError, "missing pulled file"):
                        gi_replay._verify_staged_replay_files(stage_check, rep_doc, "b2")
                finally:
                    import shutil
                    shutil.rmtree(stage_check, ignore_errors=True)
                resumed_run.finalize(ok=False)
                resumed_run.write_report({})
            finally:
                resumed_run.close()
            self.assertEqual((run1_dir / capture_run.MANIFEST_FILE).read_bytes(), man1_before)
            self.assertEqual((run1_dir / "report.json").read_bytes(), rep1_before)

            # (b) Finding #2: run_sessions archive failure (device rc=1, tar rc=2, no replay.json)
            #     must fail, NOT count as captured, NOT rm -rf device seg/base, and record preserved_device_dir.
            job_b = root / "bb00cc00dd00"
            job_b.mkdir()
            dev_root_b = root / "dev_b"
            dev_root_b.mkdir()
            props_b = {}
            rm_b = []

            class FakeSessDev:
                def __init__(self, _s):
                    pass
                def shell(self, cmd, timeout=30):
                    if "dumpsys package" in cmd:
                        return "versionName=5.0"
                    if "wm size" in cmd:
                        return "Physical size: 1216x2688"
                    if "dumpsys power" in cmd:
                        return "mWakefulness=Awake"
                    if "pidof" in cmd:
                        return "8888" if props_b.get("debug.knobs.framedump") == "1" else ""
                    if cmd.startswith("getprop"):
                        return "\n".join(f"[{k}]: [{v}]" for k, v in props_b.items() if v)
                    if "setprop " in cmd:
                        for part in cmd.split(";"):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                if v:
                                    props_b[k] = v
                                else:
                                    props_b.pop(k, None)
                                if k == "debug.knobs.framedump_go" and v:
                                    sd = dev_root_b / f"{props_b['debug.knobs.framedump_dir'].lstrip('/')}/{v}"
                                    sd.mkdir(parents=True, exist_ok=True)
                                    raw_list = []
                                    for i_f in range(12):
                                        rn = f"f0000000050_replay_x{i_f}.raw"
                                        (sd / rn).write_bytes(b"\x11" * 16)
                                        raw_list.append(rn)
                                    (sd / "replay.json").write_text(
                                        json.dumps({"frame": 50, "fence_ok": True, "files": raw_list}),
                                        encoding="utf-8",
                                    )
                                    (sd / "summary.json").write_text(
                                        json.dumps({"label": v, "err": "", "first_frame": 50, "last_frame": 50}),
                                        encoding="utf-8",
                                    )
                                    (sd / "index.csv").write_text(
                                        "frame,t_ns,dt_ns,gap_before\n50,1000,16,0\n",
                                        encoding="utf-8",
                                    )
                    return ""
                def prop(self, name):
                    return props_b.get(name, "")
                def su(self, cmd, timeout=30):
                    if "test ! -e " in cmd and "echo absent" in cmd:
                        t = cmd.split("test ! -e ", 1)[1].split("&&", 1)[0].strip().strip("'\"")
                        return "" if (dev_root_b / t.lstrip("/")).exists() else "absent"
                    if cmd.startswith("mkdir -p "):
                        (dev_root_b / cmd.split()[-1].strip("'\"").lstrip("/")).mkdir(parents=True, exist_ok=True)
                        return ""
                    if cmd.startswith("ls -d "):
                        t = cmd.split()[2].strip("'\"")
                        return t if (dev_root_b / t.lstrip("/")).exists() else ""
                    if cmd.startswith("ls "):
                        t = cmd.split()[1].strip("'\"")
                        p = dev_root_b / t.lstrip("/")
                        return "\n".join(sorted(x.name for x in p.iterdir())) if p.is_dir() else ""
                    if cmd.startswith("rm -rf "):
                        rm_b.append(cmd)
                        return ""
                    return ""

            class FakeFailArchiveProc:
                def __init__(self, cmd, **_kw):
                    self.cmd = cmd
                    self.stdout = io.BytesIO(b"")
                    self._rc = 1 if (isinstance(cmd, list) and cmd[:1] == ["adb"]) else 0
                def poll(self):
                    return None if self._rc == 0 else self._rc
                def wait(self, timeout=None):
                    if self._rc == 0:
                        props_b.pop("debug.knobs.framedump", None)
                    return self._rc
                def kill(self):
                    pass

            argv_b = [
                "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                "--heights", "16", "--sessions", "1", "--settle", "0",
                "--scene", "会话失败保源", "--out", str(job_b),
            ]
            with mock.patch.object(sys, "argv", argv_b), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(FakeSessDev)), \
                 mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                 mock.patch.object(gi_replay.ab, "layer_absent", return_value=(True, {})), \
                 mock.patch.object(gi_replay.subprocess, "Popen", side_effect=FakeFailArchiveProc), \
                 mock.patch.object(gi_replay.subprocess, "run", return_value=subprocess.CompletedProcess([], 2)), \
                 mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                 mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                 mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                 mock.patch.object(gi_replay.time, "sleep", return_value=None):
                rc_b = gi_replay.main()
            self.assertEqual(rc_b, 1)
            run_b = next(job_b.iterdir())
            rep_b = json.loads((run_b / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(rm_b, [])
            self.assertIn("preserved_device_dir", rep_b)
            self.assertEqual(len(json.loads((run_b / capture_run.MANIFEST_FILE).read_text())["frames"]), 0)

            # (b2) Round-3 Finding #2: run_sessions tar raises TimeoutExpired -> MUST also preserve device originals!
            job_b2 = root / "bb01cc01dd01"
            job_b2.mkdir()
            rm_b.clear()
            props_b.clear()
            argv_b2 = [
                "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                "--heights", "16", "--sessions", "1", "--settle", "0",
                "--scene", "会话超时保源", "--out", str(job_b2),
            ]
            with mock.patch.object(sys, "argv", argv_b2), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(FakeSessDev)), \
                 mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                 mock.patch.object(gi_replay.ab, "layer_absent", return_value=(True, {})), \
                 mock.patch.object(gi_replay.subprocess, "Popen", side_effect=FakeFailArchiveProc), \
                 mock.patch.object(gi_replay.subprocess, "run", side_effect=subprocess.TimeoutExpired(["tar"], 1800)), \
                 mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                 mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                 mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                 mock.patch.object(gi_replay.time, "sleep", return_value=None):
                rc_b2 = gi_replay.main()
            self.assertEqual(rc_b2, 1)
            run_b2 = next(job_b2.iterdir())
            rep_b2 = json.loads((run_b2 / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(rm_b, [])
            self.assertIn("preserved_device_dir", rep_b2)

            # (c) Finding #3 & Round-3 Finding #3:
            #     burst tar exits 0 on both ends, tested with:
            #       (i) truncated raw (12 bytes vs 16 for 2x2),
            #       (ii) valid 16-byte raw but missing index.csv,
            #       (iii) valid 16-byte raw but index.csv has gap_before=1.
            #     ALL three MUST fail burst_finish AND preserve device originals (no rm -rf)!
            for case_idx, burst_mode in enumerate(("truncated", "missing_clock", "gap_clock")):
                with self.subTest(burst_verify_case=burst_mode):
                    job_c = root / f"cc0{case_idx}dd0{case_idx}ee0{case_idx}"
                    job_c.mkdir()
                    dev_root_c = root / f"dev_c_{case_idx}"
                    dev_root_c.mkdir()
                    props_c = {}
                    rm_c = []
                    raw_len = 12 if burst_mode == "truncated" else 16
                    gap_val = 1 if burst_mode == "gap_clock" else 0

                    class FakeTruncBurstDev:
                        def __init__(self, _s):
                            pass
                        def shell(self, cmd, timeout=30):
                            if "dumpsys package" in cmd:
                                return "versionName=5.0"
                            if "wm size" in cmd:
                                return "Physical size: 1216x2688"
                            if "dumpsys power" in cmd:
                                return "mWakefulness=Awake"
                            if "pidof" in cmd:
                                return "9999" if props_c.get("debug.knobs.framedump") == "1" else ""
                            if cmd.startswith("getprop"):
                                return "\n".join(f"[{k}]: [{v}]" for k, v in props_c.items() if v)
                            if "setprop " in cmd:
                                for part in cmd.split(";"):
                                    toks = part.strip().split(None, 2)
                                    if len(toks) >= 2 and toks[0] == "setprop":
                                        k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                        if v:
                                            props_c[k] = v
                                        else:
                                            props_c.pop(k, None)
                                        if k == "debug.knobs.framedump_go" and v:
                                            sd = dev_root_c / f"{props_c['debug.knobs.framedump_dir'].lstrip('/')}/{v}"
                                            sd.mkdir(parents=True, exist_ok=True)
                                            raw_name = "f0000000010_replay_t_a0_2x2.raw"
                                            (sd / raw_name).write_bytes(b"\x55" * raw_len)
                                            (sd / "f0000000010.replay.json").write_text(
                                                json.dumps({"frame": 10, "fence_ok": True, "present_ns": 1000, "interval_ns": 16, "files": [raw_name]}),
                                                encoding="utf-8",
                                            )
                                            if burst_mode != "missing_clock":
                                                (sd / "index.csv").write_text(
                                                    f"seq,frame,t_ns,dt_ns,gap_before,file,write_us\n0,10,1000,16,{gap_val},f0000000010.replay.json,0\n",
                                                    encoding="utf-8",
                                                )
                                            (sd / "summary.json").write_text(
                                                json.dumps({"captured": 1, "first_frame": 10, "last_frame": 10, "replay_bytes_written": raw_len, "err": ""}),
                                                encoding="utf-8",
                                            )
                            return ""
                        def prop(self, name):
                            return props_c.get(name, "")
                        def su(self, cmd, timeout=30):
                            if "&& sha256sum " in cmd:
                                return _fake_sha256sum(cmd, lambda d, n: (dev_root_c / d.lstrip("/") / n).read_bytes())
                            if "test ! -e " in cmd and "echo absent" in cmd:
                                t = cmd.split("test ! -e ", 1)[1].split("&&", 1)[0].strip().strip("'\"")
                                return "" if (dev_root_c / t.lstrip("/")).exists() else "absent"
                            if cmd.startswith("mkdir -p "):
                                (dev_root_c / cmd.split()[-1].strip("'\"").lstrip("/")).mkdir(parents=True, exist_ok=True)
                                return ""
                            if cmd.startswith("ls -d "):
                                t = cmd.split()[2].strip("'\"")
                                return t if (dev_root_c / t.lstrip("/")).exists() else ""
                            if cmd.startswith("ls "):
                                t = cmd.split()[1].strip("'\"")
                                p = dev_root_c / t.lstrip("/")
                                return "\n".join(sorted(x.name for x in p.iterdir())) if p.is_dir() else ""
                            if "echo files" in cmd:
                                return "files 1\nsummary.json\ndf /data 100 50 50 50%\nbattery 300"
                            if cmd.startswith("rm -rf "):
                                rm_c.append(cmd)
                                return ""
                            return ""

                    class FakeBurstOkTarProc:
                        def __init__(self, cmd, **_kw):
                            self.cmd = cmd
                            self.stdout = None
                            if isinstance(cmd, list) and cmd[:1] == ["adb"]:
                                seg_rel = props_c["debug.knobs.framedump_dir"].lstrip("/")
                                sd = next((dev_root_c / seg_rel).iterdir())
                                tf = tempfile.TemporaryFile()
                                tf.write(_make_tar_bytes({p.name: p.read_bytes() for p in sd.iterdir()}))
                                tf.seek(0)
                                self.stdout = tf
                        def __enter__(self):
                            return self
                        def __exit__(self, *_a):
                            if self.stdout is not None:
                                self.stdout.close()
                            return False
                        def poll(self):
                            return None
                        def kill(self):
                            pass
                        def wait(self, timeout=None):
                            if not (isinstance(self.cmd, list) and self.cmd[:1] == ["adb"]):
                                props_c.pop("debug.knobs.framedump", None)
                            return 0

                    def _selective_run(cmd, *args, **kwargs):
                        if isinstance(cmd, list) and cmd[:1] == ["tar"]:
                            dest_dir = cmd[cmd.index("-C") + 1]
                            with tarfile.open(fileobj=kwargs["stdin"], mode="r:") as tf:
                                tf.extractall(dest_dir)
                            return subprocess.CompletedProcess(cmd, 0)
                        return subprocess.CompletedProcess(cmd, 0)

                    argv_c = [
                        "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                        "--heights", "2", "--burst", "1", "--burst-read", "tone",
                        "--burst-pan-lead", "0", "--burst-pan-s", "0.01",
                        "--scene", f"连拍校验_{burst_mode}", "--out", str(job_c),
                    ]
                    with mock.patch.object(sys, "argv", argv_c), \
                         mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                         mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(FakeTruncBurstDev)), \
                         mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                         mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                         mock.patch.object(gi_replay.ab, "layer_absent", return_value=(True, {})), \
                         mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                         mock.patch.object(gi_replay.subprocess, "Popen", side_effect=FakeBurstOkTarProc), \
                         mock.patch.object(gi_replay.subprocess, "run", side_effect=_selective_run), \
                         mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                         mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                         mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                         mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                         mock.patch.object(gi_replay, "pull_bytes", side_effect=lambda _s, rp, timeout=120: (dev_root_c / rp.lstrip("/")).read_bytes()), \
                         mock.patch.object(gi_replay.time, "sleep", return_value=None):
                        rc_c = gi_replay.main()
                    self.assertEqual(rc_c, 1)
                    run_c = next(job_c.iterdir())
                    rep_c = json.loads((run_c / "report.json").read_text(encoding="utf-8"))
                    self.assertEqual(rm_c, [])
                    self.assertIn("preserved_device_dir", rep_c)
                    self.assertIn("verify_error", rep_c["burst"])
                    preserved_c = dev_root_c / rep_c["burst"]["preserved_device_dir"].lstrip("/")
                    self.assertTrue((preserved_c / "f0000000010_replay_t_a0_2x2.raw").is_file())

    def test_device_originals_preserved_on_transfer_interrupted_and_unpack_timeout(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)

            # (a) & (b) GI batch: b0 succeeds, b1 hits (i) transfer interrupted and (ii) tar unpack timeout.
            #     In both cases device base/b1 must NOT be deleted and report.json must include repull_command.
            for mode_name, err_exc in (
                ("transfer_interrupted", RuntimeError("设备归档失败")),
                ("unpack_timeout", subprocess.TimeoutExpired(["tar"], 1800)),
            ):
                with self.subTest(gi_batch_case=mode_name):
                    job_dir = root / (f"a1b2c3d4e5f0" if mode_name == "transfer_interrupted" else "a1b2c3d4e5f1")
                    job_dir.mkdir()
                    rm_cmds = []
                    pull_calls = [0]

                    real_pull_wrap = gi_replay.pull_replay_segment
                    # Drive via _run_gi_capture_via_main? Patch pull_replay_segment via custom wrapper after inspecting dev.
                    dev_props = {}
                    dev_bases = []
                    seg_payloads = {}
                    seg_idx = [0]
                    frames_spec = [
                        (200, [16], ("t_a0", "l_a0", "g_a3", "g_a1")),
                        (201, [16], ("t_a0", "l_a0", "g_a3", "g_a1")),
                    ]

                    class FakeBatchDev:
                        def __init__(self, _s):
                            pass
                        def prop(self, name):
                            return dev_props.get(name, "")
                        def shell(self, cmd):
                            if "dumpsys package" in cmd:
                                return "versionName=5.0"
                            if cmd == "wm size":
                                return "Physical size: 1216x2688"
                            if "getprop |" in cmd:
                                return ""
                            if cmd == "getprop":
                                return "\n".join(f"[{k}]: [{v}]" for k, v in dev_props.items() if v)
                            if "dumpsys power" in cmd:
                                return "mWakefulness=Awake"
                            if capture_run._PROC_STOPPED_TOKEN in cmd:
                                return "" if props_l.get("debug.knobs.framedump") == "1" else capture_run._PROC_STOPPED_TOKEN
                            if cmd.startswith("pidof "):
                                return "7777" if dev_props.get("debug.knobs.framedump") == "1" else ""
                            if "setprop " in cmd:
                                for part in cmd.split(";"):
                                    toks = part.strip().split(None, 2)
                                    if len(toks) >= 2 and toks[0] == "setprop":
                                        k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                        dev_props[k] = v
                                        if k == "debug.knobs.framedump_dir" and v:
                                            dev_bases.append(v)
                                        if k == "debug.knobs.framedump_go" and v:
                                            idx = seg_idx[0]
                                            seg_idx[0] += 1
                                            fnum, f_heights, f_keys = frames_spec[idx]
                                            fmap = {}
                                            rnames = []
                                            for h in f_heights:
                                                w = h * 2
                                                for ck in f_keys:
                                                    rn = f"f{fnum:010d}_replay_{ck}_{w}x{h}.raw"
                                                    fmap[rn] = _make_gi_raw(w, h, fnum + h)
                                                    rnames.append(rn)
                                            fmap["replay.json"] = json.dumps({"frame": fnum, "fence_ok": True, "files": rnames}).encode()
                                            fmap["summary.json"] = json.dumps({"frame": fnum}).encode()
                                            fmap["index.csv"] = f"seq,frame,t_ns,dt_ns,gap_before,file,write_us\n0,{fnum},1000,16,0,replay.json,0\n".encode()
                                            seg_payloads[f"{dev_props['debug.knobs.framedump_dir']}/{v}"] = fmap
                            return ""
                        def su(self, cmd, timeout=30):
                            if "&& sha256sum " in cmd:
                                return _fake_sha256sum(cmd, lambda d, n: seg_payloads[d][n])
                            if "test ! -e " in cmd and "echo absent" in cmd:
                                return "absent"
                            if cmd.startswith("rm -rf "):
                                rm_cmds.append(cmd)
                                return ""
                            if cmd.startswith("ls -d "):
                                return dev_bases[-1] if (dev_bases and not rm_cmds) else ""
                            if cmd.startswith("ls "):
                                target = cmd.split()[1].strip("'\"")
                                return "\n".join(sorted(seg_payloads.get(target, {})))
                            return ""

                    class FakeProc:
                        def poll(self):
                            return None
                        def wait(self, timeout=None):
                            dev_props.clear()
                            return 0

                    def flaky_pull(_serial, seg, frame, directory, timeout=1800, present=False, manifest="replay.json"):
                        pull_calls[0] += 1
                        if pull_calls[0] == 2:
                            raise err_exc
                        for name, data in seg_payloads[seg].items():
                            (Path(directory) / name).write_bytes(data)

                    argv = [
                        "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                        "--heights", "16", "--batch", "2", "--batch-gap", "0",
                        "--settle", "0", "--move", "none", "--scene", f"保源_{mode_name}",
                        "--out", str(job_dir),
                    ]
                    with mock.patch.object(sys, "argv", argv), \
                         mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                         mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(FakeBatchDev)), \
                         mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                         mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                         mock.patch.object(gi_replay.ab, "layer_absent", return_value=(True, {})), \
                         mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                         mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProc()), \
                         mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                         mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                         mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                         mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                         mock.patch.object(gi_replay, "navigate_between", return_value=None), \
                         mock.patch.object(gi_replay, "pull_replay_segment", side_effect=flaky_pull), \
                         mock.patch.object(gi_replay.time, "sleep", return_value=None):
                        rc = gi_replay.main()
                    self.assertEqual(rc, 1)
                    self.assertEqual(rm_cmds, [])
                    run_dir = next(job_dir.iterdir())
                    rep = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
                    self.assertEqual(rep["preserved_device_dir"], dev_bases[0])
                    self.assertEqual([s["segment"] for s in rep["preserved_device_segments"]], ["b1"])
                    self.assertIn("adb -s <SERIAL> exec-out", rep["repull_command"])
                    self.assertIn(rep["preserved_device_segments"][0]["device_dir"], rep["repull_command"])

            # (c) YH non-burst segment transfer interrupted -> preserves seg_1 and base, writes repull_command
            yh_job = root / "b1b2b3b4b5b6"
            yh_job.mkdir()
            yh_dev = root / "yh_dev_guard"
            yh_dev.mkdir()
            yh_state = {"base": None, "props": {}, "stopped": False, "rm_cmds": []}

            def yh_adb(_serial, *cmd_args, binary=False, timeout=90):
                if cmd_args[:2] == ("exec-out", "screencap -p"):
                    return b"\x89PNG\r\n\x1a\n"
                if cmd_args[0] == "logcat":
                    return ""
                if cmd_args[0] == "shell":
                    cmd = cmd_args[1]
                    if cmd.startswith("getprop "):
                        return yh_state["props"].get(cmd.split()[1], "")
                    if "setprop " in cmd:
                        for part in cmd.split(" && "):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                k, v = toks[1], (toks[2].strip("'\"") if len(toks) > 2 else "")
                                yh_state["props"][k] = v
                                if k == "debug.knobs.framedump_dir" and v:
                                    yh_state["base"] = v
                                if k == "debug.knobs.framedump_go" and v:
                                    sd = yh_dev / f"{yh_state['base'].lstrip('/')}/{v}"
                                    sd.mkdir(parents=True, exist_ok=True)
                                    rn = "f0000000300_replay_a0_128x64.raw"
                                    (sd / rn).write_bytes(_make_top_bright_hdr(128, 64))
                                    (sd / "replay.json").write_text(json.dumps({"frame": 300, "fence_ok": True, "files": [rn]}))
                                    (sd / "summary.json").write_text(json.dumps({"frame": 300, "err": ""}))
                        return ""
                    if cmd == "wm size":
                        return "Physical size: 2800x1272"
                    if cmd.startswith("pidof "):
                        return "" if yh_state["stopped"] else "54321"
                    if cmd.startswith("su -c "):
                        import shlex
                        inner = shlex.split(cmd)[2]
                        if inner.startswith("test ! -e "):
                            p = yh_dev / shlex.split(inner)[3].lstrip("/")
                            return ("" if p.exists() else "absent") if "&& echo absent" in inner else ""
                        if inner.startswith("ls "):
                            return _fake_ls(inner, lambda t: yh_dev / t.lstrip("/"))
                        if inner.startswith("rm -rf "):
                            yh_state["rm_cmds"].append(inner)
                            return ""
                return ""

            class FakeYhProc:
                def __init__(self, ctrl_dir):
                    self._ctrl = Path(ctrl_dir)
                    self._done = False
                def poll(self):
                    return 0 if self._done else None
                def send_signal(self, _sig):
                    self._done = True
                    yh_state["stopped"] = True
                    self._ctrl.mkdir(parents=True, exist_ok=True)
                    (self._ctrl / "session-control.json").write_text(json.dumps({"recovery": {"status": "reported_complete"}}))
                def wait(self, timeout=None):
                    self._done = True
                    yh_state["stopped"] = True
                    return 0

            with mock.patch.object(sys, "argv", [
                "yh_replay.py", "TESTSER", "--stay-title", "--enter-wait", "0", "--ingame-wait", "0",
                "--interval", "0", "--heights", "64", "--atts", "0", "--frames", "1",
                "--scene", "异环保源", "--out", str(yh_job),
            ]), \
                 mock.patch.object(yh_replay.replay, "lock_fds", return_value=[3]), \
                 mock.patch.object(yh_replay, "adb", side_effect=yh_adb), \
                 mock.patch.object(yh_replay, "pull_files", side_effect=RuntimeError("device archive failed")), \
                 mock.patch.object(yh_replay.subprocess, "Popen", side_effect=lambda cmd, **kw: FakeYhProc(cmd[cmd.index("--out") + 1])), \
                 mock.patch.object(yh_replay.replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(yh_replay.time, "sleep", return_value=None):
                self.assertEqual(yh_replay.main(), 1)
            self.assertEqual(yh_state["rm_cmds"], [])
            yh_run_dir = next(yh_job.iterdir())
            yh_rep = json.loads((yh_run_dir / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(yh_rep["preserved_device_dir"], yh_state["base"])
            self.assertEqual([s["segment"] for s in yh_rep["preserved_device_segments"]], ["seg_1"])
            self.assertIn("adb -s <SERIAL> exec-out", yh_rep["repull_command"])

            # (d) Roco direct-mount unpack timeout -> preserves seg_1 and base, writes repull_command
            roco_job = root / "c1c2c3c4c5c6"
            roco_job.mkdir()
            roco_so = root / "libGLES_guard.so"
            roco_so.write_bytes(b"\x7fELF" + b"\x44" * 32)
            roco_props = {}
            roco_rm = []
            roco_base = []

            def roco_adb(_serial, *args, binary=False, timeout=90):
                if binary:
                    return b"\x89PNGFAKE"
                cmd = args[1] if len(args) > 1 and args[0] == "shell" else " ".join(args)
                if cmd.startswith("getprop "):
                    return roco_props.get(cmd.split()[1], "")
                if "dumpsys package" in cmd:
                    return "legacyNativeLibraryDir=/data/app/pkg/lib"
                if "test ! -e" in cmd:
                    return "absent"
                if "resolve-activity" in cmd:
                    return "com.tencent.nrc/com.example.Main"
                if "wm size" in cmd:
                    return "Physical size: 1080x2376"
                if "cat " in cmd and "gles_layer_out.json" in cmd:
                    return json.dumps({"frames": 60, "last_frame_draws": 150})
                if cmd.startswith("pidof "):
                    return "4242" if roco_props.get("debug.knobs.gles_replay") == "1" else ""
                if "setprop " in cmd:
                    for part in cmd.split("&&"):
                        toks = part.strip().split(None, 2)
                        if len(toks) >= 2 and toks[0] == "setprop":
                            k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                            roco_props[k] = v
                            if k == "debug.knobs.gles_replay_base" and v:
                                roco_base.append(v)
                    return ""
                if "ls " in cmd and ("2>/dev/null" in cmd or capture_run._CMD_DONE_MARK in cmd):
                    inner = shlex.split(cmd)[2] if cmd.startswith("su -c ") else cmd
                    return _fake_ls(inner, lambda _t: ["replay.json", "replay_summary.json", "f0000000700_replay_t_a0_132x64.raw"])
                if "rm -rf " in cmd and roco_base and roco_base[0] in cmd:
                    roco_rm.append(cmd)
                return ""

            with mock.patch.object(sys, "argv", [
                "roco_replay.py", "TESTSER", "--direct-mount", "--so", str(roco_so), "--stay-title",
                "--heights", "64", "--frames", "1", "--interval", "0", "--enter-wait", "0",
                "--scene", "洛克超时保源", "--out", str(roco_job),
            ]), \
                 mock.patch.object(roco_replay.replay, "lock_fds", return_value=[3]), \
                 mock.patch.object(roco_replay, "adb", side_effect=roco_adb), \
                 mock.patch.object(roco_replay, "pull_files", side_effect=subprocess.TimeoutExpired(["tar"], 240)), \
                 mock.patch.object(roco_replay.time, "sleep", return_value=None):
                self.assertEqual(roco_replay.main(), 1)
            self.assertEqual(roco_rm, [])
            roco_run_dir = next(roco_job.iterdir())
            roco_rep = json.loads((roco_run_dir / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(roco_rep["preserved_device_dir"], roco_base[0])
            self.assertEqual([s["segment"] for s in roco_rep["preserved_device_segments"]], ["seg_1"])
            self.assertIn("adb -s <SERIAL> exec-out", roco_rep["repull_command"])

            # (e) Bit-flip SHA-256 mismatch (same file count, same exact byte size, valid pixels)
            #     must fail verification, preserve device originals, and record repull_command.
            yh_sha_job = root / "d1d2d3d4d5d6"
            yh_sha_job.mkdir()
            yh_sha_dev = root / "yh_sha_dev"
            yh_sha_dev.mkdir()
            yh_sha_state = {"props": {}, "base": None, "stopped": False, "rm_cmds": []}

            def yh_sha_adb(_serial, *cmd_args, binary=False, timeout=90):
                if cmd_args[:2] == ("exec-out", "screencap -p"):
                    return b"\x89PNG\r\n\x1a\n"
                if cmd_args[0] == "shell":
                    cmd = cmd_args[1]
                    if cmd.startswith("getprop "):
                        return yh_sha_state["props"].get(cmd.split()[1], "")
                    if "setprop " in cmd:
                        for part in cmd.split(" && "):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                k, v = toks[1], (toks[2].strip("'\"") if len(toks) > 2 else "")
                                yh_sha_state["props"][k] = v
                                if k == "debug.knobs.framedump_dir" and v:
                                    yh_sha_state["base"] = v
                                if k == "debug.knobs.framedump_go" and v:
                                    sd = yh_sha_dev / f"{yh_sha_state['base'].lstrip('/')}/{v}"
                                    sd.mkdir(parents=True, exist_ok=True)
                                    rn = "f0000000301_replay_a0_128x64.raw"
                                    (sd / rn).write_bytes(_make_top_bright_hdr(128, 64))
                                    (sd / "replay.json").write_text(json.dumps({"frame": 301, "fence_ok": True, "files": [rn]}))
                                    (sd / "summary.json").write_text(json.dumps({"frame": 301, "err": ""}))
                        return ""
                    if cmd == "wm size":
                        return "Physical size: 2800x1272"
                    if cmd.startswith("pidof "):
                        return "" if yh_sha_state["stopped"] else "54321"
                    if cmd.startswith("su -c "):
                        inner = shlex.split(cmd)[2]
                        if inner.startswith("test ! -e "):
                            p = yh_sha_dev / shlex.split(inner)[3].lstrip("/")
                            return ("" if p.exists() else "absent") if "&& echo absent" in inner else ""
                        if inner.startswith("ls "):
                            return _fake_ls(inner, lambda t: yh_sha_dev / t.lstrip("/"))
                        if "&& sha256sum " in inner:
                            return _fake_sha256sum(inner, lambda d, n: (yh_sha_dev / d.lstrip("/") / n).read_bytes())
                        if inner.startswith("rm -rf "):
                            yh_sha_state["rm_cmds"].append(inner)
                            return ""
                return ""

            def corrupt_pull(_serial, directory, local, names, fast=False):
                src = yh_sha_dev / directory.lstrip("/")
                for name in names:
                    data = bytearray((src / name).read_bytes())
                    if name.endswith(".raw"):
                        data[0] ^= 0x01  # same exact byte size, single-bit corruption in transit
                    (Path(local) / name).write_bytes(bytes(data))

            with mock.patch.object(sys, "argv", [
                "yh_replay.py", "TESTSER", "--stay-title", "--enter-wait", "0", "--ingame-wait", "0",
                "--interval", "0", "--heights", "64", "--atts", "0", "--frames", "1",
                "--scene", "异环校验失败保源", "--out", str(yh_sha_job),
            ]), \
                 mock.patch.object(yh_replay.replay, "lock_fds", return_value=[3]), \
                 mock.patch.object(yh_replay, "adb", side_effect=yh_sha_adb), \
                 mock.patch.object(yh_replay, "pull_files", side_effect=corrupt_pull), \
                 mock.patch.object(yh_replay.subprocess, "Popen", side_effect=lambda cmd, **kw: FakeYhProc(cmd[cmd.index("--out") + 1])), \
                 mock.patch.object(yh_replay.replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(yh_replay.time, "sleep", return_value=None):
                self.assertEqual(yh_replay.main(), 1)
            self.assertEqual(yh_sha_state["rm_cmds"], [])
            yh_sha_run_dir = next(yh_sha_job.iterdir())
            yh_sha_rep = json.loads((yh_sha_run_dir / "report.json").read_text(encoding="utf-8"))
            self.assertIn("sha256 mismatch", yh_sha_rep["error"])
            self.assertEqual(yh_sha_rep["preserved_device_dir"], yh_sha_state["base"])
            self.assertEqual([s["segment"] for s in yh_sha_rep["preserved_device_segments"]], ["seg_1"])
            self.assertIn("sha256 mismatch", yh_sha_rep["preserved_device_segments"][0]["reason"])
            self.assertIn("adb -s <SERIAL> exec-out", yh_sha_rep["repull_command"])

    def test_gi_ui_layer_capture_resume_lock_and_release_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "e1e2e3e4e5e6"
            job_dir.mkdir()
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)

            chans = ("t_a0", "l_a0", "g_a3", "g_a1", "u_a0", "h_a0", "v_a0")
            rc1, run1_dir, _, _ = self._run_gi_capture_via_main(
                job_dir,
                fake_so,
                heights=[16],
                frames_spec=[(40, [16], chans), (41, [16], chans)],
                ui=False,
                extra_args=("--ui-layer", "--scene", "界面层测试"),
            )
            self.assertEqual(rc1, 0)
            self.assertIsNotNone(run1_dir)
            owner = json.loads((run1_dir / capture_run.OWNERSHIP_FILE).read_text(encoding="utf-8"))
            meta = owner["metadata"]
            self.assertTrue(meta["ui"])
            self.assertTrue(meta["ui_layer"])
            self.assertIn("uimatte", meta["effective_props"]["debug.knobs.framedump_beauty_read"].split(","))
            run1_id = owner["run_id"]
            man_doc = json.loads((run1_dir / capture_run.MANIFEST_FILE).read_text(encoding="utf-8"))
            h_files = [rel for rel in man_doc["files"] if "_replay_h_a0_" in rel]
            self.assertEqual(len(h_files), 2)

            # Resuming with --ui only (dropping --ui-layer) MUST be rejected because effective_props/ui_layer differ
            rep_before = (run1_dir / "report.json").read_bytes()
            man_before = (run1_dir / capture_run.MANIFEST_FILE).read_bytes()
            err_buf = io.StringIO()
            with mock.patch("sys.stderr", err_buf):
                rc_bad, _, _, _ = self._run_gi_capture_via_main(
                    job_dir,
                    fake_so,
                    heights=[16],
                    frames_spec=[
                        (42, [16], ("t_a0", "l_a0", "g_a3", "g_a1", "u_a0")),
                        (43, [16], ("t_a0", "l_a0", "g_a3", "g_a1", "u_a0")),
                    ],
                    ui=True,
                    extra_args=("--resume", run1_id, "--scene", "界面层测试"),
                )
            self.assertEqual(rc_bad, 1)
            self.assertIn("capture settings differ", err_buf.getvalue())
            self.assertEqual((run1_dir / "report.json").read_bytes(), rep_before)
            self.assertEqual((run1_dir / capture_run.MANIFEST_FILE).read_bytes(), man_before)

            # Release manifest on this run publishes ui_layer channel, qc.ui_layer, summary, and UI_LAYER_NOTE
            tpl = root / "template_ui_layer.json"
            tpl.write_text(json.dumps({
                "result_id": "gi-ui-layer-test",
                "title": "原神界面层测试",
                "labels": {"game_id": "com.miHoYo.Yuanshen"},
                "dataset": {"name": "原神界面层", "version": "20261215", "purpose": "界面层归属回归"},
                "limitations": ["test"],
            }), encoding="utf-8")
            pub_manifest = root / "pub_ui_layer" / "dataset-manifest.json"
            import release_manifest
            from types import SimpleNamespace
            with mock.patch("release_manifest.beauty.qc_frame", side_effect=lambda *args: (True, {"reasons": []}, {})):
                release_manifest.make_manifest(SimpleNamespace(
                    template=tpl, job=[str(job_dir)], scene=None, include_rejected=False,
                    workers=1, out=pub_manifest, render_description=None, dedupe=None,
                    exclude=None, run_ids=[run1_id],
                ))
            pub = json.loads(pub_manifest.read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in pub["frames"]], [40, 41])
            self.assertIn("ui_layer", pub["channels"])
            self.assertNotIn("ui", pub["channels"])
            for fr in pub["frames"]:
                tier = fr["tiers"]["32x16"]
                self.assertIn("ui_layer", tier)
                self.assertNotIn("ui", tier)
                self.assertIn("ui_layer", fr["qc"])
            self.assertIn("ui_layer", pub)
            self.assertEqual(pub["ui_layer"]["frames"], 2)
            self.assertTrue(any(x.startswith("ui_layer（只有界面的一层）：") for x in pub["limitations"]))
            # Explicit keep_composited_ui=True retains composited ui alongside ui_layer
            pub_manifest_keep = root / "pub_ui_layer_keep" / "dataset-manifest.json"
            with mock.patch("release_manifest.beauty.qc_frame", side_effect=lambda *args: (True, {"reasons": []}, {})):
                release_manifest.make_manifest(SimpleNamespace(
                    template=tpl, job=[str(job_dir)], scene=None, include_rejected=False,
                    workers=1, out=pub_manifest_keep, render_description=None, dedupe=None,
                    exclude=None, run_ids=[run1_id], keep_composited_ui=True,
                ))
            pub_keep = json.loads(pub_manifest_keep.read_text(encoding="utf-8"))
            self.assertIn("ui", pub_keep["channels"])
            self.assertIn("ui_layer", pub_keep["channels"])

    def test_gi_incomplete_segment_corrupt_replay_json_and_safe_repull_command(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)
            chans = ("t_a0", "l_a0", "g_a3", "g_a1")

            # (a) Incomplete segment (b0 has 4 raw + replay.json + index.csv, missing summary.json; b1 ok)
            #     MUST keep b0 preserved, NOT rm -rf base, return 1, and record repull_command.
            job_a = root / "f1f2f3f4f5a0"
            job_a.mkdir()
            props_a, bases_a, rm_a, payloads_a = {}, [], [], {}
            idx_a = [0]
            spec_a = [(40, True), (41, False)]  # (frame, omit_summary)

            class FakeIncDev:
                def __init__(self, _s):
                    pass
                def prop(self, name):
                    return props_a.get(name, "")
                def shell(self, cmd):
                    if "dumpsys package" in cmd:
                        return "versionName=5.0"
                    if cmd == "wm size":
                        return "Physical size: 1216x2688"
                    if "getprop |" in cmd:
                        return ""
                    if cmd == "getprop":
                        return "\n".join(f"[{k}]: [{v}]" for k, v in props_a.items() if v)
                    if "dumpsys power" in cmd:
                        return "mWakefulness=Awake"
                    if cmd.startswith("pidof "):
                        return "7777" if props_a.get("debug.knobs.framedump") == "1" else ""
                    if "setprop " in cmd:
                        for part in cmd.split(";"):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                props_a[k] = v
                                if k == "debug.knobs.framedump_dir" and v:
                                    bases_a.append(v)
                                if k == "debug.knobs.framedump_go" and v:
                                    fnum, omit_sum = spec_a[idx_a[0]]
                                    idx_a[0] += 1
                                    fmap = {}
                                    raw_names = []
                                    for ch in chans:
                                        rn = f"f{fnum:010d}_replay_{ch}_32x16.raw"
                                        fmap[rn] = _make_gi_raw(32, 16, fnum)
                                        raw_names.append(rn)
                                    fmap["replay.json"] = json.dumps({
                                        "frame": fnum, "fence_ok": True, "files": raw_names,
                                        "passes": {"gbuf": True, "light": True, "tone": True},
                                    }).encode("utf-8")
                                    if not omit_sum:
                                        fmap["summary.json"] = json.dumps({"label": v, "err": "", "first_frame": fnum, "last_frame": fnum}).encode("utf-8")
                                    fmap["index.csv"] = f"frame,t_ns,dt_ns,gap_before\n{fnum},1000,16,0\n".encode("utf-8")
                                    payloads_a[f"{props_a['debug.knobs.framedump_dir']}/{v}"] = fmap
                    return ""
                def su(self, cmd, timeout=30):
                    if capture_run._SEG_OK_TOKEN in cmd:
                        return _fake_probe_seg(cmd, lambda d: list(payloads_a[d]) if d in payloads_a else None)
                    if "&& sha256sum " in cmd:
                        return _fake_sha256sum(cmd, lambda d, n: payloads_a[d][n])
                    if "test ! -e " in cmd and "echo absent" in cmd:
                        return "absent"
                    if cmd.startswith("rm -rf "):
                        rm_a.append(cmd)
                        return ""
                    if cmd.startswith("ls -d "):
                        return bases_a[-1] if (bases_a and not rm_a) else ""
                    if cmd.startswith("ls "):
                        target = cmd.split()[1].strip("'\"")
                        return "\n".join(sorted(payloads_a.get(target, {})))
                    return ""

            class FakeProcA:
                def poll(self):
                    return None
                def wait(self, timeout=None):
                    props_a.clear()
                    return 0

            # Advance monotonic clock by 40s per call: b1 breaks on first poll, b0 times out after one poll
            t_mono = [0.0]
            def fake_mono():
                t_mono[0] += 40.0
                return t_mono[0]

            with mock.patch.object(sys, "argv", [
                "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                "--heights", "16", "--batch", "2", "--batch-gap", "0", "--settle", "0",
                "--move", "none", "--scene", "缺摘要保源", "--out", str(job_a),
            ]), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(FakeIncDev)), \
                 mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                 mock.patch.object(gi_replay.ab, "layer_absent", return_value=(True, {})), \
                 mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                 mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProcA()), \
                 mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                 mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                 mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                 mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                 mock.patch.object(gi_replay, "navigate_between", return_value=None), \
                 mock.patch.object(gi_replay, "pull_bytes", side_effect=lambda _s, rp, timeout=60: payloads_a.get(rp.rsplit("/", 1)[0], {}).get(rp.rsplit("/", 1)[1], b"")), \
                 mock.patch.object(gi_replay, "pull_replay_segment", side_effect=lambda _s, seg, _fr, d, **_kw: [
                     (Path(d) / n).write_bytes(b) for n, b in payloads_a[seg].items()
                 ]), \
                 mock.patch.object(gi_replay.time, "monotonic", side_effect=fake_mono), \
                 mock.patch.object(gi_replay.time, "sleep", return_value=None):
                rc_a = gi_replay.main()
            self.assertEqual(rc_a, 1)
            self.assertEqual(rm_a, [])
            run_a = next(job_a.iterdir())
            rep_a = json.loads((run_a / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_a["preserved_device_dir"], bases_a[0])
            self.assertEqual([s["segment"] for s in rep_a["preserved_device_segments"]], ["b0"])
            self.assertIn("adb -s <SERIAL> exec-out", rep_a["repull_command"])
            man_a = json.loads((run_a / capture_run.MANIFEST_FILE).read_text(encoding="utf-8"))
            self.assertNotEqual(man_a["status"], "completed")

            # (b) Local replay.json frame tampered in transit (40 -> 42) while device replay.json & raws are intact
            #     MUST fail verification via device sha256sum, preserve device originals, and return 1.
            job_b = root / "f1f2f3f4f5b0"
            job_b.mkdir()
            props_b, bases_b, rm_b, payloads_b = {}, [], [], {}
            idx_b = [0]
            spec_b = [40, 41]

            class FakeTamperMetaDev(FakeIncDev):
                def prop(self, name):
                    return props_b.get(name, "")
                def shell(self, cmd):
                    if "dumpsys package" in cmd:
                        return "versionName=5.0"
                    if cmd == "wm size":
                        return "Physical size: 1216x2688"
                    if "getprop |" in cmd:
                        return ""
                    if cmd == "getprop":
                        return "\n".join(f"[{k}]: [{v}]" for k, v in props_b.items() if v)
                    if "dumpsys power" in cmd:
                        return "mWakefulness=Awake"
                    if cmd.startswith("pidof "):
                        return "7777" if props_b.get("debug.knobs.framedump") == "1" else ""
                    if "setprop " in cmd:
                        for part in cmd.split(";"):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                props_b[k] = v
                                if k == "debug.knobs.framedump_dir" and v:
                                    bases_b.append(v)
                                if k == "debug.knobs.framedump_go" and v:
                                    fnum = spec_b[idx_b[0]]
                                    idx_b[0] += 1
                                    fmap = {}
                                    raw_names = []
                                    for ch in chans:
                                        rn = f"f{fnum:010d}_replay_{ch}_32x16.raw"
                                        fmap[rn] = _make_gi_raw(32, 16, fnum)
                                        raw_names.append(rn)
                                    fmap["replay.json"] = json.dumps({
                                        "frame": fnum, "fence_ok": True, "files": raw_names,
                                        "passes": {"gbuf": True, "light": True, "tone": True},
                                    }).encode("utf-8")
                                    fmap["summary.json"] = json.dumps({"label": v, "err": "", "first_frame": fnum, "last_frame": fnum}).encode("utf-8")
                                    fmap["index.csv"] = f"frame,t_ns,dt_ns,gap_before\n{fnum},1000,16,0\n".encode("utf-8")
                                    payloads_b[f"{props_b['debug.knobs.framedump_dir']}/{v}"] = fmap
                    return ""
                def su(self, cmd, timeout=30):
                    if "&& sha256sum " in cmd:
                        return _fake_sha256sum(cmd, lambda d, n: payloads_b[d][n])
                    if "test ! -e " in cmd and "echo absent" in cmd:
                        return "absent"
                    if cmd.startswith("rm -rf "):
                        rm_b.append(cmd)
                        return ""
                    if cmd.startswith("ls -d "):
                        return bases_b[-1] if (bases_b and not rm_b) else ""
                    if cmd.startswith("ls "):
                        target = cmd.split()[1].strip("'\"")
                        return "\n".join(sorted(payloads_b.get(target, {})))
                    return ""

            class FakeProcB:
                def poll(self):
                    return None
                def wait(self, timeout=None):
                    props_b.clear()
                    return 0

            def tamper_replay_pull(_s, seg, frame, directory, **_kw):
                for n, data in payloads_b[seg].items():
                    if n == "replay.json" and int(frame) == 40:
                        doc = json.loads(data.decode("utf-8"))
                        doc["frame"] = 42  # tamper frame number locally while raws remain valid
                        data = json.dumps(doc).encode("utf-8")
                    (Path(directory) / n).write_bytes(data)

            with mock.patch.object(sys, "argv", [
                "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                "--heights", "16", "--batch", "2", "--batch-gap", "0", "--settle", "0",
                "--move", "none", "--scene", "清单篡改保源", "--out", str(job_b),
            ]), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(FakeTamperMetaDev)), \
                 mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                 mock.patch.object(gi_replay.ab, "layer_absent", return_value=(True, {})), \
                 mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                 mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProcB()), \
                 mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                 mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                 mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                 mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                 mock.patch.object(gi_replay, "navigate_between", return_value=None), \
                 mock.patch.object(gi_replay, "pull_replay_segment", side_effect=tamper_replay_pull), \
                 mock.patch.object(gi_replay.time, "sleep", return_value=None):
                rc_b = gi_replay.main()
            self.assertEqual(rc_b, 1)
            self.assertEqual(rm_b, [])
            run_b = next(job_b.iterdir())
            rep_b = json.loads((run_b / "report.json").read_text(encoding="utf-8"))
            self.assertIn("sha256 mismatch", rep_b["error"])
            self.assertEqual(rep_b["preserved_device_dir"], bases_b[0])
            self.assertIn("b0", [s["segment"] for s in rep_b["preserved_device_segments"]])
            self.assertIn("adb -s <SERIAL> exec-out", rep_b["repull_command"])

            # (c) Executing repull_command from a failed resume report with REAL tar (once & twice)
            #     MUST extract into an isolated repull_r1_* dir, NEVER overwrite accepted replay/ files,
            #     and refuse repeated execution.
            job_c = root / "f1f2f3f4f5c0"
            job_c.mkdir()
            rc_c1, run_c_dir, _, _ = self._run_gi_capture_via_main(
                job_c, fake_so, heights=[16],
                frames_spec=[(40, [16], chans), (41, [16], chans)],
                ui=False, extra_args=("--scene", "安全重拉"),
            )
            self.assertEqual(rc_c1, 0)
            run_c_id = json.loads((run_c_dir / "report.json").read_text(encoding="utf-8"))["run_id"]
            orig_f40 = (run_c_dir / "replay" / "b0" / "f0000000040_replay_t_a0_32x16.raw").read_bytes()

            # Failed resume: b2=60 succeeds, b3=duplicate 40 fails -> writes report.resume_r1.failed.json
            rc_c2, _, _, _ = self._run_gi_capture_via_main(
                job_c, fake_so, heights=[16],
                frames_spec=[(60, [16], chans), (40, [16], chans)],
                ui=False, extra_args=("--resume", run_c_id, "--scene", "安全重拉"),
            )
            self.assertEqual(rc_c2, 1)
            failed_rep = json.loads((run_c_dir / "report.resume_r1.failed.json").read_text(encoding="utf-8"))
            repull_cmd = failed_rep["repull_command"]
            self.assertIn("repull_r1_", repull_cmd)
            self.assertNotIn(f"mkdir {shlex.quote(str(run_c_dir / 'replay'))}", repull_cmd)

            # Simulate executing repull_cmd with real tar streaming DIFFERENT bytes for f0000000040_replay_t_a0_32x16.raw
            fake_dev_seg = root / "fake_dev_b3"
            fake_dev_seg.mkdir()
            alt_f40 = b"\xAB" * len(orig_f40)
            (fake_dev_seg / "f0000000040_replay_t_a0_32x16.raw").write_bytes(alt_f40)
            prefix_part, pipe_part = repull_cmd.split("adb -s <SERIAL> exec-out ", 1)
            _, tar_extract_part = pipe_part.split(" | ", 1)
            real_shell_cmd = f"{prefix_part}tar -C {shlex.quote(str(fake_dev_seg))} -cf - . | {tar_extract_part}"

            res1 = subprocess.run(real_shell_cmd, shell=True, capture_output=True, text=True)
            self.assertEqual(res1.returncode, 0, res1.stderr)
            # Original accepted file & manifest MUST remain 100% untouched and verifiable!
            self.assertEqual((run_c_dir / "replay" / "b0" / "f0000000040_replay_t_a0_32x16.raw").read_bytes(), orig_f40)
            verified_after = capture_run.load_verified_run(run_c_dir)
            self.assertEqual([f["frame"] for f in verified_after["frames"]], [40, 41])
            # Repulled file landed in isolated repull_r1_* directory
            repull_dir = Path(failed_rep["repull_dir"])
            self.assertEqual((repull_dir / "f0000000040_replay_t_a0_32x16.raw").read_bytes(), alt_f40)

            # Running the EXACT same repull command a second time MUST fail without overwriting anything!
            (fake_dev_seg / "f0000000040_replay_t_a0_32x16.raw").write_bytes(b"\xCD" * len(orig_f40))
            res2 = subprocess.run(real_shell_cmd, shell=True, capture_output=True, text=True)
            self.assertNotEqual(res2.returncode, 0)
            self.assertEqual((repull_dir / "f0000000040_replay_t_a0_32x16.raw").read_bytes(), alt_f40)
            self.assertEqual((run_c_dir / "replay" / "b0" / "f0000000040_replay_t_a0_32x16.raw").read_bytes(), orig_f40)

    def test_gi_adb_probe_failure_single_frame_missing_meta_and_corrupt_probe_beauty(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)
            chans = ("t_a0", "l_a0", "g_a3", "g_a1")

            # (a) Batch ADB failure on b0 (returns empty stdout for poll/ls/diag while device actually wrote 40)
            #     and b1 succeeds -> MUST NOT delete base, MUST return 1, MUST record preserved b0 + repull_command.
            job_a = root / "aa11bb22cc33"
            job_a.mkdir()
            props_a, bases_a, rm_a, payloads_a = {}, [], [], {}
            idx_a = [0]
            spec_a = [40, 41]
            b0_seg = []

            class FakeAdbDropDev:
                def __init__(self, _s):
                    pass
                def prop(self, name):
                    return props_a.get(name, "")
                def shell(self, cmd):
                    if "dumpsys package" in cmd:
                        return "versionName=5.0"
                    if cmd == "wm size":
                        return "Physical size: 1216x2688"
                    if "getprop |" in cmd:
                        return ""
                    if cmd == "getprop":
                        return "\n".join(f"[{k}]: [{v}]" for k, v in props_a.items() if v)
                    if "dumpsys power" in cmd:
                        return "mWakefulness=Awake"
                    if cmd.startswith("pidof "):
                        return "7777" if props_a.get("debug.knobs.framedump") == "1" else ""
                    if "setprop " in cmd:
                        for part in cmd.split(";"):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                props_a[k] = v
                                if k == "debug.knobs.framedump_dir" and v:
                                    bases_a.append(v)
                                if k == "debug.knobs.framedump_go" and v:
                                    fnum = spec_a[idx_a[0]]
                                    idx_a[0] += 1
                                    fmap = {}
                                    raw_names = []
                                    for ch in chans:
                                        rn = f"f{fnum:010d}_replay_{ch}_32x16.raw"
                                        fmap[rn] = _make_gi_raw(32, 16, fnum)
                                        raw_names.append(rn)
                                    fmap["replay.json"] = json.dumps({
                                        "frame": fnum, "fence_ok": True, "files": raw_names,
                                        "passes": {"gbuf": True, "light": True, "tone": True},
                                    }).encode("utf-8")
                                    fmap["summary.json"] = json.dumps({"label": v, "err": "", "first_frame": fnum, "last_frame": fnum}).encode("utf-8")
                                    fmap["index.csv"] = f"frame,t_ns,dt_ns,gap_before\n{fnum},1000,16,0\n".encode("utf-8")
                                    seg_path = f"{props_a['debug.knobs.framedump_dir']}/{v}"
                                    payloads_a[seg_path] = fmap
                                    if fnum == 40:
                                        b0_seg.append(seg_path)
                    return ""
                def su(self, cmd, timeout=30):
                    # Simulate ADB outage returning empty stdout for EVERY command touching b0
                    if b0_seg and b0_seg[0] in cmd and not cmd.startswith("rm -rf "):
                        return ""
                    if capture_run._SEG_OK_TOKEN in cmd:
                        return _fake_probe_seg(cmd, lambda d: list(payloads_a[d]) if d in payloads_a else None)
                    if "&& sha256sum " in cmd:
                        return _fake_sha256sum(cmd, lambda d, n: payloads_a[d][n])
                    if "test ! -e " in cmd and "echo absent" in cmd:
                        return "absent"
                    if cmd.startswith("rm -rf "):
                        rm_a.append(cmd)
                        return ""
                    if cmd.startswith("ls -d "):
                        return bases_a[-1] if (bases_a and not rm_a) else ""
                    if cmd.startswith("ls "):
                        target = cmd.split()[1].strip("'\"")
                        return "\n".join(sorted(payloads_a.get(target, {})))
                    return ""

            class FakeProcSimple:
                def __init__(self, props_map):
                    self._props = props_map
                def poll(self):
                    return None
                def wait(self, timeout=None):
                    self._props.clear()
                    return 0

            t_mono = [0.0]
            def mono_step():
                t_mono[0] += 40.0
                return t_mono[0]

            with mock.patch.object(sys, "argv", [
                "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                "--heights", "16", "--batch", "2", "--batch-gap", "0", "--settle", "0",
                "--move", "none", "--scene", "ADB故障保源", "--out", str(job_a),
            ]), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(FakeAdbDropDev)), \
                 mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                 mock.patch.object(gi_replay.ab, "layer_absent", return_value=(True, {})), \
                 mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                 mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProcSimple(props_a)), \
                 mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                 mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                 mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                 mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                 mock.patch.object(gi_replay, "navigate_between", return_value=None), \
                 mock.patch.object(gi_replay, "pull_bytes", return_value=b""), \
                 mock.patch.object(gi_replay, "pull_replay_segment", side_effect=lambda _s, seg, _fr, d, **_kw: [
                     (Path(d) / n).write_bytes(b) for n, b in payloads_a[seg].items()
                 ]), \
                 mock.patch.object(gi_replay.time, "monotonic", side_effect=mono_step), \
                 mock.patch.object(gi_replay.time, "sleep", return_value=None):
                rc_a = gi_replay.main()
            self.assertEqual(rc_a, 1)
            self.assertEqual(rm_a, [])
            run_a = next(job_a.iterdir())
            rep_a = json.loads((run_a / "report.json").read_text(encoding="utf-8"))
            self.assertEqual([s["segment"] for s in rep_a["preserved_device_segments"]], ["b0"])
            self.assertIn("ls probe failed", rep_a["preserved_device_segments"][0]["reason"])
            self.assertIn("adb -s <SERIAL> exec-out", rep_a["repull_command"])
            self.assertNotEqual(json.loads((run_a / capture_run.MANIFEST_FILE).read_text(encoding="utf-8"))["status"], "completed")

            # (b) Single-frame replay: device lists replay.json, summary.json, index.csv + 4 raws;
            #     pull_bytes returns b"" for summary.json and index.csv -> MUST fail & preserve device originals.
            job_b = root / "aa11bb22cc44"
            job_b.mkdir()
            props_b, bases_b, rm_b, payloads_b = {}, [], [], {}

            class FakeSingleDev:
                def __init__(self, _s):
                    pass
                def prop(self, name):
                    return props_b.get(name, "")
                def shell(self, cmd):
                    if "dumpsys package" in cmd:
                        return "versionName=5.0"
                    if cmd == "wm size":
                        return "Physical size: 1216x2688"
                    if "getprop |" in cmd:
                        return ""
                    if cmd == "getprop":
                        return "\n".join(f"[{k}]: [{v}]" for k, v in props_b.items() if v)
                    if "dumpsys power" in cmd:
                        return "mWakefulness=Awake"
                    if cmd.startswith("pidof "):
                        return "7777" if props_b.get("debug.knobs.framedump") == "1" else ""
                    if "setprop " in cmd:
                        for part in cmd.split(";"):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                props_b[k] = v
                                if k == "debug.knobs.framedump_dir" and v:
                                    bases_b.append(v)
                                if k == "debug.knobs.framedump_go" and v:
                                    fmap = {}
                                    raw_names = []
                                    for ch in chans:
                                        rn = f"f0000000040_replay_{ch}_32x16.raw"
                                        fmap[rn] = _make_gi_raw(32, 16, 40)
                                        raw_names.append(rn)
                                    fmap["replay.json"] = json.dumps({
                                        "frame": 40, "fence_ok": True, "files": raw_names,
                                        "passes": {"gbuf": True, "light": True, "tone": True},
                                    }).encode("utf-8")
                                    fmap["summary.json"] = json.dumps({"label": v, "err": "", "first_frame": 40, "last_frame": 40}).encode("utf-8")
                                    fmap["index.csv"] = b"frame,t_ns,dt_ns,gap_before\n40,1000,16,0\n"
                                    payloads_b[f"{props_b['debug.knobs.framedump_dir']}/{v}"] = fmap
                    return ""
                def su(self, cmd, timeout=30):
                    if capture_run._SEG_OK_TOKEN in cmd:
                        return _fake_probe_seg(cmd, lambda d: list(payloads_b[d]) if d in payloads_b else None)
                    if "&& sha256sum " in cmd:
                        return _fake_sha256sum(cmd, lambda d, n: payloads_b[d][n])
                    if "test ! -e " in cmd and "echo absent" in cmd:
                        return "absent"
                    if cmd.startswith("rm -rf "):
                        rm_b.append(cmd)
                        return ""
                    if cmd.startswith("ls -d "):
                        return bases_b[-1] if (bases_b and not rm_b) else ""
                    if cmd.startswith("ls "):
                        target = cmd.split()[1].strip("'\"")
                        return "\n".join(sorted(payloads_b.get(target, {})))
                    return ""

            def drop_meta_pull(_s, rp, timeout=600):
                seg_d, fn = rp.rsplit("/", 1)
                if fn in ("summary.json", "index.csv"):
                    return b""
                return payloads_b[seg_d][fn]

            with mock.patch.object(sys, "argv", [
                "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                "--heights", "16", "--batch", "1", "--settle", "0", "--move", "none",
                "--scene", "单帧缺元数据保源", "--out", str(job_b),
            ]), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(FakeSingleDev)), \
                 mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                 mock.patch.object(gi_replay.ab, "layer_absent", return_value=(True, {})), \
                 mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProcSimple(props_b)), \
                 mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                 mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                 mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                 mock.patch.object(gi_replay, "pull_bytes", side_effect=drop_meta_pull), \
                 mock.patch.object(gi_replay.time, "sleep", return_value=None):
                rc_b = gi_replay.main()
            self.assertEqual(rc_b, 1)
            self.assertEqual(rm_b, [])
            run_b = next(job_b.iterdir())
            rep_b = json.loads((run_b / "report.json").read_text(encoding="utf-8"))
            self.assertIn("missing pulled file", rep_b["error"])
            self.assertEqual([s["segment"] for s in rep_b["preserved_device_segments"]], ["replay"])
            self.assertIn("adb -s <SERIAL> exec-out", rep_b["repull_command"])

            # (c) --beauty --probe: device beauty.json has light_gbuf_hits=111, pulled copy corrupted to 999
            #     (same byte length) -> MUST fail SHA-256 check, NOT accept 999, NOT delete device originals.
            job_c = root / "aa11bb22cc55"
            job_c.mkdir()
            props_c, bases_c, rm_c, payloads_c = {}, [], [], {}

            class FakeProbeDev:
                def __init__(self, _s):
                    pass
                def prop(self, name):
                    return props_c.get(name, "")
                def shell(self, cmd):
                    if "dumpsys package" in cmd:
                        return "versionName=5.0"
                    if cmd == "wm size":
                        return "Physical size: 1216x2688"
                    if "getprop |" in cmd:
                        return ""
                    if cmd == "getprop":
                        return "\n".join(f"[{k}]: [{v}]" for k, v in props_c.items() if v)
                    if "dumpsys power" in cmd:
                        return "mWakefulness=Awake"
                    if cmd.startswith("pidof "):
                        return "7777" if props_c.get("debug.knobs.framedump") == "1" else ""
                    if "setprop " in cmd:
                        for part in cmd.split(";"):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                props_c[k] = v
                                if k == "debug.knobs.framedump_dir" and v:
                                    bases_c.append(v)
                                if k == "debug.knobs.framedump_go" and v:
                                    payloads_c[f"{props_c['debug.knobs.framedump_dir']}/{v}"] = {
                                        "beauty.json": json.dumps({
                                            "beauty_probe": True, "light_gbuf_hits": 111, "tone_taa_hits": 222,
                                            "gbuf": True, "light": True, "tone": True, "taa_out": {"found": True},
                                        }).encode("utf-8"),
                                        "summary.json": json.dumps({"label": v, "err": ""}).encode("utf-8"),
                                    }
                    return ""
                def su(self, cmd, timeout=30):
                    if capture_run._SEG_OK_TOKEN in cmd:
                        return _fake_probe_seg(cmd, lambda d: list(payloads_c[d]) if d in payloads_c else None)
                    if "&& sha256sum " in cmd:
                        return _fake_sha256sum(cmd, lambda d, n: payloads_c[d][n])
                    if "test ! -e " in cmd and "echo absent" in cmd:
                        return "absent"
                    if cmd.startswith("rm -rf "):
                        rm_c.append(cmd)
                        return ""
                    if cmd.startswith("ls -d "):
                        return bases_c[-1] if (bases_c and not rm_c) else ""
                    if cmd.startswith("ls "):
                        target = cmd.split()[1].strip("'\"")
                        return "\n".join(sorted(payloads_c.get(target, {})))
                    return ""

            def corrupt_beauty_pull(_s, rp, timeout=600):
                seg_d, fn = rp.rsplit("/", 1)
                data = payloads_c[seg_d][fn]
                if fn == "beauty.json":
                    data = data.replace(b"111", b"999")  # identical byte length, corrupted content
                return data

            with mock.patch.object(sys, "argv", [
                "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty", "--probe",
                "--heights", "16", "--batch", "1", "--settle", "0", "--move", "none",
                "--scene", "探针损坏保源", "--out", str(job_c),
            ]), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(FakeProbeDev)), \
                 mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                 mock.patch.object(gi_replay.ab, "layer_absent", return_value=(True, {})), \
                 mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProcSimple(props_c)), \
                 mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                 mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                 mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                 mock.patch.object(gi_replay, "pull_bytes", side_effect=corrupt_beauty_pull), \
                 mock.patch.object(gi_replay.time, "sleep", return_value=None):
                rc_c = gi_replay.main()
            self.assertEqual(rc_c, 1)
            self.assertEqual(rm_c, [])
            run_c = next(job_c.iterdir())
            rep_c = json.loads((run_c / "report.json").read_text(encoding="utf-8"))
            self.assertIn("sha256 mismatch", rep_c["error"])
            self.assertNotIn("beauty", rep_c)
            self.assertEqual([s["segment"] for s in rep_c["preserved_device_segments"]], ["replay_probe"])
            self.assertIn("adb -s <SERIAL> exec-out", rep_c["repull_command"])
            self.assertNotEqual(json.loads((run_c / capture_run.MANIFEST_FILE).read_text(encoding="utf-8"))["status"], "completed")

    def test_probe_permissions_sessions_trigger_timeout_and_late_batch_writes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)
            chans = ("t_a0", "l_a0", "g_a3", "g_a1")

            # (a) Real /bin/sh permission matrix for probe_device_segment_files:
            #     parent missing +x (chmod 0600/0400/0000) MUST NOT report absent; only readable+traversable
            #     parent/grandparent confirming non-existence may report (True, []).
            def _run_real_sh(cmd):
                proc = subprocess.run(["/bin/sh", "-c", cmd], capture_output=True, text=True)
                return proc.stdout

            gp = root / "dev_files"
            parent = gp / "i3d_base"
            seg = parent / "r1234_b0"
            seg.mkdir(parents=True)
            (seg / "f0000000040_replay_t_a0_32x16.raw").write_bytes(b"\x11" * 16)
            ok_present, files_present = capture_run.probe_device_segment_files(_run_real_sh, str(seg))
            self.assertTrue(ok_present)
            self.assertEqual(files_present, ["f0000000040_replay_t_a0_32x16.raw"])

            # Strip +x (or +r/+x) on parent -> MUST fail-closed (False, []), never absent!
            if os.geteuid() != 0:
                for mode in (0o600, 0o400, 0o000):
                    os.chmod(parent, mode)
                    try:
                        ok_denied, files_denied = capture_run.probe_device_segment_files(_run_real_sh, str(seg))
                        self.assertFalse(ok_denied, f"mode={oct(mode)} should fail-closed")
                        self.assertEqual(files_denied, [])
                    finally:
                        os.chmod(parent, 0o755)
                # Unreadable seg dir -> fail-closed
                os.chmod(seg, 0o000)
                try:
                    ok_seg_denied, _ = capture_run.probe_device_segment_files(_run_real_sh, str(seg))
                    self.assertFalse(ok_seg_denied)
                finally:
                    os.chmod(seg, 0o755)
            # File still intact after permission restoration
            self.assertTrue((seg / "f0000000040_replay_t_a0_32x16.raw").is_file())
            # Regular file at seg path -> fail-closed
            reg_seg = parent / "r1234_reg"
            reg_seg.write_bytes(b"data")
            ok_reg, _ = capture_run.probe_device_segment_files(_run_real_sh, str(reg_seg))
            self.assertFalse(ok_reg)
            # Truly absent seg under readable+traversable parent -> (True, [])
            ok_abs1, files_abs1 = capture_run.probe_device_segment_files(_run_real_sh, str(parent / "r1234_missing"))
            self.assertTrue(ok_abs1)
            self.assertEqual(files_abs1, [])
            # Truly absent base under readable+traversable grandparent -> (True, [])
            ok_abs2, files_abs2 = capture_run.probe_device_segment_files(_run_real_sh, str(gp / "i3d_never_created" / "r1234_b0"))
            self.assertTrue(ok_abs2)
            self.assertEqual(files_abs2, [])

            # (b) --sessions 1: device executes setprop framedump_go (writes frame 40 raw + metadata),
            #     then host raises TimeoutExpired waiting for setprop reply -> MUST preserve s0 & base!
            job_s = root / "cc11dd22ee33"
            job_s.mkdir()
            props_s, bases_s, rm_s, payloads_s = {}, [], [], {}

            class FakeSessTimeoutDev:
                def __init__(self, _s):
                    pass
                def prop(self, name):
                    return props_s.get(name, "")
                def shell(self, cmd):
                    if "dumpsys package" in cmd:
                        return "versionName=5.0"
                    if cmd == "wm size":
                        return "Physical size: 1216x2688"
                    if "getprop |" in cmd:
                        return ""
                    if cmd == "getprop":
                        return "\n".join(f"[{k}]: [{v}]" for k, v in props_s.items() if v)
                    if "dumpsys power" in cmd:
                        return "mWakefulness=Awake"
                    if cmd.startswith("pidof "):
                        return "7777" if props_s.get("debug.knobs.framedump") == "1" else ""
                    if "setprop " in cmd:
                        for part in cmd.split(";"):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                props_s[k] = v
                                if k == "debug.knobs.framedump_dir" and v:
                                    bases_s.append(v)
                                if k == "debug.knobs.framedump_go" and v:
                                    fmap = {}
                                    raw_names = []
                                    for ch in chans:
                                        rn = f"f0000000040_replay_{ch}_32x16.raw"
                                        fmap[rn] = _make_gi_raw(32, 16, 40)
                                        raw_names.append(rn)
                                    fmap["replay.json"] = json.dumps({"frame": 40, "fence_ok": True, "files": raw_names}).encode("utf-8")
                                    fmap["summary.json"] = json.dumps({"label": v, "err": "", "first_frame": 40, "last_frame": 40}).encode("utf-8")
                                    fmap["index.csv"] = b"frame,t_ns,dt_ns,gap_before\n40,1000,16,0\n"
                                    payloads_s[f"{props_s['debug.knobs.framedump_dir']}/{v}"] = fmap
                                    # Device accepted trigger and wrote files, but host timed out waiting for reply
                                    raise subprocess.TimeoutExpired(["adb", "shell", cmd], 120)
                    return ""
                def su(self, cmd, timeout=30):
                    if capture_run._SEG_OK_TOKEN in cmd:
                        return _fake_probe_seg(cmd, lambda d: list(payloads_s[d]) if d in payloads_s else None)
                    if "test ! -e " in cmd and "echo absent" in cmd:
                        return "absent"
                    if cmd.startswith("rm -rf "):
                        rm_s.append(cmd)
                        return ""
                    if cmd.startswith("ls -d "):
                        return bases_s[-1] if (bases_s and not rm_s) else ""
                    return ""

            class FakeMover:
                def __init__(self, *_a, **_kw):
                    self.exited = False
                def __enter__(self):
                    return self
                def __exit__(self, *_a):
                    self.exited = True

            class FakeProcSimple2:
                def __init__(self, props_map):
                    self._props = props_map
                def poll(self):
                    return None
                def wait(self, timeout=None):
                    self._props.clear()
                    return 0

            with mock.patch.object(sys, "argv", [
                "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                "--heights", "16", "--sessions", "1", "--settle", "0", "--move", "none",
                "--scene", "触发超时保源", "--out", str(job_s),
            ]), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(FakeSessTimeoutDev)), \
                 mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                 mock.patch.object(gi_replay.ab, "layer_absent", return_value=(True, {})), \
                 mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProcSimple2(props_s)), \
                 mock.patch.object(gi_replay, "Mover", FakeMover), \
                 mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                 mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                 mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                 mock.patch.object(gi_replay.time, "sleep", return_value=None):
                rc_s = gi_replay.main()
            self.assertEqual(rc_s, 1)
            self.assertEqual(rm_s, [])
            run_s = next(job_s.iterdir())
            rep_s = json.loads((run_s / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_s["preserved_device_dir"], bases_s[0])
            self.assertEqual([s["segment"] for s in rep_s["preserved_device_segments"]], ["s0"])
            self.assertIn("TimeoutExpired", rep_s["preserved_device_segments"][0]["reason"])
            self.assertIn("adb -s <SERIAL> exec-out", rep_s["repull_command"])

            # (c) Batch late-write race: b0 is genuinely absent at polling timeout (probe returns absent),
            #     then device writes late b0 frame 40 while b1 (frame 41) runs and succeeds ->
            #     post-stop reconciliation MUST detect late b0, preserve base, return 1, and record repull_command.
            #     Control: when b0 remains genuinely absent after stop, base IS deleted and rc == 0.
            for late_write in (True, False):
                with self.subTest(batch_late_write=late_write):
                    job_l = root / (f"dd11ee22ff{'01' if late_write else '02'}")
                    job_l.mkdir()
                    props_l, bases_l, rm_l, payloads_l = {}, [], [], {}
                    b0_path_l = []
                    idx_l = [0]

                    class FakeLateDev:
                        def __init__(self, _s):
                            pass
                        def prop(self, name):
                            return props_l.get(name, "")
                        def shell(self, cmd):
                            if "dumpsys package" in cmd:
                                return "versionName=5.0"
                            if cmd == "wm size":
                                return "Physical size: 1216x2688"
                            if "getprop |" in cmd:
                                return ""
                            if cmd == "getprop":
                                return "\n".join(f"[{k}]: [{v}]" for k, v in props_l.items() if v)
                            if "dumpsys power" in cmd:
                                return "mWakefulness=Awake"
                            if capture_run._PROC_STOPPED_TOKEN in cmd:
                                return "" if props_l.get("debug.knobs.framedump") == "1" else capture_run._PROC_STOPPED_TOKEN
                            if cmd.startswith("pidof "):
                                return "7777" if props_l.get("debug.knobs.framedump") == "1" else ""
                            if "setprop " in cmd:
                                for part in cmd.split(";"):
                                    toks = part.strip().split(None, 2)
                                    if len(toks) >= 2 and toks[0] == "setprop":
                                        k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                        props_l[k] = v
                                        if k == "debug.knobs.framedump_dir" and v:
                                            bases_l.append(v)
                                        if k == "debug.knobs.framedump_go" and v:
                                            seg_path = f"{props_l['debug.knobs.framedump_dir']}/{v}"
                                            cur = idx_l[0]
                                            idx_l[0] += 1
                                            if cur == 0:
                                                # b0 is genuinely absent during its polling window!
                                                b0_path_l.append(seg_path)
                                            else:
                                                # b1 succeeds normally; if late_write, b0 ALSO arrives late now!
                                                for fnum, sp in ([(40, b0_path_l[0]), (41, seg_path)] if late_write else [(41, seg_path)]):
                                                    fmap = {}
                                                    raw_names = []
                                                    for ch in chans:
                                                        rn = f"f{fnum:010d}_replay_{ch}_32x16.raw"
                                                        fmap[rn] = _make_gi_raw(32, 16, fnum)
                                                        raw_names.append(rn)
                                                    fmap["replay.json"] = json.dumps({
                                                        "frame": fnum, "fence_ok": True, "files": raw_names,
                                                        "passes": {"gbuf": True, "light": True, "tone": True},
                                                    }).encode("utf-8")
                                                    fmap["summary.json"] = json.dumps({"label": sp.rsplit("/", 1)[1], "err": "", "first_frame": fnum, "last_frame": fnum}).encode("utf-8")
                                                    fmap["index.csv"] = f"frame,t_ns,dt_ns,gap_before\n{fnum},1000,16,0\n".encode("utf-8")
                                                    payloads_l[sp] = fmap
                            return ""
                        def su(self, cmd, timeout=30):
                            if capture_run._SEG_OK_TOKEN in cmd:
                                return _fake_probe_seg(cmd, lambda d: list(payloads_l[d]) if d in payloads_l else None)
                            if "&& sha256sum " in cmd:
                                return _fake_sha256sum(cmd, lambda d, n: payloads_l[d][n])
                            if "test ! -e " in cmd and "echo absent" in cmd:
                                return "absent"
                            if cmd.startswith("rm -rf "):
                                rm_l.append(cmd)
                                return ""
                            if cmd.startswith("ls -d "):
                                return bases_l[-1] if (bases_l and not rm_l) else ""
                            if cmd.startswith("ls "):
                                target = cmd.split()[1].strip("'\"")
                                return "\n".join(sorted(payloads_l.get(target, {})))
                            return ""

                    t_mono_l = [0.0]
                    def mono_l():
                        t_mono_l[0] += 40.0
                        return t_mono_l[0]

                    with mock.patch.object(sys, "argv", [
                        "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                        "--heights", "16", "--batch", "2", "--batch-gap", "0", "--settle", "0",
                        "--move", "none", "--scene", f"迟到写盘_{late_write}", "--out", str(job_l),
                    ]), \
                         mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                         mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(FakeLateDev)), \
                         mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                         mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                         mock.patch.object(gi_replay.ab, "layer_absent", return_value=(True, {})), \
                         mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                         mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProcSimple2(props_l)), \
                         mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                         mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                         mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                         mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                         mock.patch.object(gi_replay, "navigate_between", return_value=None), \
                         mock.patch.object(gi_replay, "pull_bytes", return_value=b""), \
                         mock.patch.object(gi_replay, "pull_replay_segment", side_effect=lambda _s, seg, _fr, d, **_kw: [
                             (Path(d) / n).write_bytes(b) for n, b in payloads_l[seg].items()
                         ]), \
                         mock.patch.object(gi_replay.time, "monotonic", side_effect=mono_l), \
                         mock.patch.object(gi_replay.time, "sleep", return_value=None):
                        rc_l = gi_replay.main()
                    run_l = next(job_l.iterdir())
                    rep_l = json.loads((run_l / "report.json").read_text(encoding="utf-8"))
                    man_l = json.loads((run_l / capture_run.MANIFEST_FILE).read_text(encoding="utf-8"))
                    if late_write:
                        self.assertEqual(rc_l, 1)
                        self.assertEqual(rm_l, [])
                        self.assertEqual([s["segment"] for s in rep_l["preserved_device_segments"]], ["b0"])
                        self.assertIn("late device files", rep_l["preserved_device_segments"][0]["reason"])
                        self.assertIn("adb -s <SERIAL> exec-out", rep_l["repull_command"])
                        self.assertNotEqual(man_l["status"], "completed")
                    else:
                        self.assertEqual(rc_l, 0)
                        self.assertEqual(len(rm_l), 1)
                        self.assertNotIn("preserved_device_segments", rep_l)
                        self.assertEqual(man_l["status"], "completed")

    def test_stop_failure_session_only_probe_and_single_read_ls_probe(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)
            chans = ("t_a0", "l_a0", "g_a3", "g_a1")

            # (a1) Single-read ls probe: wrapper ls fails with rc=2 on grandparent -> MUST run ls at most once
            #      and MUST return (False, []), never absent!
            gp = root / "dev_files_single_ls"
            parent = gp / "i3d_base"
            seg = parent / "r9999_b0"
            seg.mkdir(parents=True)
            (seg / "f0000000040_replay_t_a0_32x16.raw").write_bytes(b"\x22" * 16)
            bin_dir = root / "fake_bin"
            bin_dir.mkdir()
            ls_log = root / "ls_calls.log"
            real_ls = "/bin/ls" if Path("/bin/ls").exists() else "/usr/bin/ls"
            ls_wrap = bin_dir / "ls"
            ls_wrap.write_text(
                f"#!/bin/sh\n"
                f"echo \"$*\" >> {shlex.quote(str(ls_log))}\n"
                f"case \"$*\" in\n"
                f"  *{shlex.quote(str(gp))}) exit 2 ;;\n"
                f"esac\n"
                f"exec {shlex.quote(real_ls)} \"$@\"\n",
                encoding="utf-8",
            )
            os.chmod(ls_wrap, 0o755)
            env_ls = {**os.environ, "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}"}
            if os.geteuid() != 0:
                os.chmod(parent, 0o600)
                try:
                    ok_err, names_err = capture_run.probe_device_segment_files(
                        lambda cmd: subprocess.run(["/bin/sh", "-c", cmd], env=env_ls, capture_output=True, text=True).stdout,
                        str(seg),
                    )
                    self.assertFalse(ok_err)
                    self.assertEqual(names_err, [])
                finally:
                    os.chmod(parent, 0o755)
                calls = [ln for ln in ls_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(calls), 1, f"expected single ls invocation, got {calls}")
            # Even when parent IS readable+traversable and seg is absent, if ls on parent returns exit 2 -> fail-closed!
            ls_log.write_text("", encoding="utf-8")
            ls_wrap.write_text(
                f"#!/bin/sh\n"
                f"echo \"$*\" >> {shlex.quote(str(ls_log))}\n"
                f"exit 2\n",
                encoding="utf-8",
            )
            ok_p_err, names_p_err = capture_run.probe_device_segment_files(
                lambda cmd: subprocess.run(["/bin/sh", "-c", cmd], env=env_ls, capture_output=True, text=True).stdout,
                str(parent / "r9999_missing"),
            )
            self.assertFalse(ok_p_err)
            self.assertEqual(names_p_err, [])
            self.assertEqual(len([ln for ln in ls_log.read_text(encoding="utf-8").splitlines() if ln.strip()]), 1)

            # (a2) Real /bin/sh tests for confirm_process_stopped
            def _run_stop_check(am_rc, pidof_rc, pidof_out, force_stop=True):
                pbin = root / f"pbin_{am_rc}_{pidof_rc}_{len(pidof_out)}_{int(force_stop)}"
                pbin.mkdir(exist_ok=True)
                (pbin / "am").write_text(f"#!/bin/sh\nexit {am_rc}\n", encoding="utf-8")
                (pbin / "pidof").write_text(f"#!/bin/sh\nprintf '%s' {shlex.quote(pidof_out)}\nexit {pidof_rc}\n", encoding="utf-8")
                os.chmod(pbin / "am", 0o755)
                os.chmod(pbin / "pidof", 0o755)
                env_p = {**os.environ, "PATH": f"{pbin}:{os.environ.get('PATH', '')}"}
                return capture_run.confirm_process_stopped(
                    lambda cmd: subprocess.run(["/bin/sh", "-c", cmd], env=env_p, capture_output=True, text=True).stdout,
                    "com.example.game",
                    force_stop=force_stop,
                )

            self.assertTrue(_run_stop_check(0, 1, "", force_stop=True))
            self.assertFalse(_run_stop_check(1, 1, "", force_stop=True))
            self.assertFalse(_run_stop_check(0, 0, "7777", force_stop=True))
            self.assertFalse(_run_stop_check(0, 2, "", force_stop=True))
            self.assertTrue(_run_stop_check(1, 1, "", force_stop=False))
            self.assertFalse(_run_stop_check(0, 0, "7777", force_stop=False))

            # (b) GI batch: b0 times out empty, b1 succeeds, am force-stop fails (confirm_process_stopped -> False)
            #     MUST NOT release b0, MUST preserve base, return 1, and include repull_command!
            job_fs = root / "ee11ff22aa01"
            job_fs.mkdir()
            props_fs, bases_fs, rm_fs, payloads_fs = {}, [], [], {}
            idx_fs = [0]

            class FakeForceStopFailDev:
                def __init__(self, _s):
                    pass
                def prop(self, name):
                    return props_fs.get(name, "")
                def shell(self, cmd):
                    if "dumpsys package" in cmd:
                        return "versionName=5.0"
                    if cmd == "wm size":
                        return "Physical size: 1216x2688"
                    if "getprop |" in cmd:
                        return ""
                    if cmd == "getprop":
                        return "\n".join(f"[{k}]: [{v}]" for k, v in props_fs.items() if v)
                    if "dumpsys power" in cmd:
                        return "mWakefulness=Awake"
                    if capture_run._PROC_STOPPED_TOKEN in cmd:
                        return ""  # simulate am force-stop failure -> writer stop NOT confirmed!
                    if cmd.startswith("pidof "):
                        return "7777" if props_fs.get("debug.knobs.framedump") == "1" else ""
                    if "setprop " in cmd:
                        for part in cmd.split(";"):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                props_fs[k] = v
                                if k == "debug.knobs.framedump_dir" and v:
                                    bases_fs.append(v)
                                if k == "debug.knobs.framedump_go" and v:
                                    seg_path = f"{props_fs['debug.knobs.framedump_dir']}/{v}"
                                    cur = idx_fs[0]
                                    idx_fs[0] += 1
                                    if cur == 1:
                                        fmap = {}
                                        raw_names = []
                                        for ch in chans:
                                            rn = f"f0000000041_replay_{ch}_32x16.raw"
                                            fmap[rn] = _make_gi_raw(32, 16, 41)
                                            raw_names.append(rn)
                                        fmap["replay.json"] = json.dumps({
                                            "frame": 41, "fence_ok": True, "files": raw_names,
                                            "passes": {"gbuf": True, "light": True, "tone": True},
                                        }).encode("utf-8")
                                        fmap["summary.json"] = json.dumps({"label": v, "err": "", "first_frame": 41, "last_frame": 41}).encode("utf-8")
                                        fmap["index.csv"] = b"frame,t_ns,dt_ns,gap_before\n41,1000,16,0\n"
                                        payloads_fs[seg_path] = fmap
                    return ""
                def su(self, cmd, timeout=30):
                    if capture_run._SEG_OK_TOKEN in cmd:
                        return _fake_probe_seg(cmd, lambda d: list(payloads_fs[d]) if d in payloads_fs else None)
                    if "&& sha256sum " in cmd:
                        return _fake_sha256sum(cmd, lambda d, n: payloads_fs[d][n])
                    if "test ! -e " in cmd and "echo absent" in cmd:
                        return "absent"
                    if cmd.startswith("rm -rf "):
                        rm_fs.append(cmd)
                        return ""
                    if cmd.startswith("ls -d "):
                        return bases_fs[-1] if (bases_fs and not rm_fs) else ""
                    if cmd.startswith("ls "):
                        target = cmd.split()[1].strip("'\"")
                        return "\n".join(sorted(payloads_fs.get(target, {})))
                    return ""

            class FakeProcSimple3:
                def __init__(self, props_map):
                    self._props = props_map
                def poll(self):
                    return None
                def wait(self, timeout=None):
                    self._props.clear()
                    return 0

            t_fs = [0.0]
            def mono_fs():
                t_fs[0] += 40.0
                return t_fs[0]

            with mock.patch.object(sys, "argv", [
                "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                "--heights", "16", "--batch", "2", "--batch-gap", "0", "--settle", "0",
                "--move", "none", "--scene", "停写失败保源", "--out", str(job_fs),
            ]), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(FakeForceStopFailDev)), \
                 mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                 mock.patch.object(gi_replay.ab, "layer_absent", return_value=(True, {})), \
                 mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                 mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProcSimple3(props_fs)), \
                 mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                 mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                 mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                 mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                 mock.patch.object(gi_replay, "navigate_between", return_value=None), \
                 mock.patch.object(gi_replay, "pull_bytes", return_value=b""), \
                 mock.patch.object(gi_replay, "pull_replay_segment", side_effect=lambda _s, seg, _fr, d, **_kw: [
                     (Path(d) / n).write_bytes(b) for n, b in payloads_fs[seg].items()
                 ]), \
                 mock.patch.object(gi_replay.time, "monotonic", side_effect=mono_fs), \
                 mock.patch.object(gi_replay.time, "sleep", return_value=None):
                rc_fs = gi_replay.main()
            self.assertEqual(rc_fs, 1)
            self.assertEqual(rm_fs, [])
            run_fs = next(job_fs.iterdir())
            rep_fs = json.loads((run_fs / "report.json").read_text(encoding="utf-8"))
            self.assertEqual([s["segment"] for s in rep_fs["preserved_device_segments"]], ["b0"])
            self.assertIn("writer stop could not be confirmed", rep_fs["preserved_device_segments"][0]["reason"])
            self.assertIn("adb -s <SERIAL> exec-out", rep_fs["repull_command"])
            self.assertNotEqual(json.loads((run_fs / capture_run.MANIFEST_FILE).read_text(encoding="utf-8"))["status"], "completed")

            # (c) YH: seg_1 sees refused.json (deferred), then stop_rendering() times out with TimeoutExpired ->
            #     MUST NOT release seg_1 or delete base, MUST return 1 and write repull_command!
            yh_job = root / "ee11ff22aa02"
            yh_job.mkdir()
            yh_dev = root / "yh_stop_timeout_dev"
            yh_dev.mkdir()
            yh_state = {"props": {}, "base": None, "rm_cmds": []}

            def yh_to_adb(_serial, *cmd_args, binary=False, timeout=90):
                if cmd_args[:2] == ("exec-out", "screencap -p"):
                    return b"\x89PNG\r\n\x1a\n"
                if cmd_args[0] == "shell":
                    cmd = cmd_args[1]
                    if cmd.startswith("getprop "):
                        return yh_state["props"].get(cmd.split()[1], "")
                    if "setprop " in cmd:
                        for part in cmd.split(" && "):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                k, v = toks[1], (toks[2].strip("'\"") if len(toks) > 2 else "")
                                yh_state["props"][k] = v
                                if k == "debug.knobs.framedump_dir" and v:
                                    yh_state["base"] = v
                                if k == "debug.knobs.framedump_go" and v:
                                    sd = yh_dev / f"{yh_state['base'].lstrip('/')}/{v}"
                                    sd.mkdir(parents=True, exist_ok=True)
                                    (sd / "refused.json").write_text('{"reason":"busy"}', encoding="utf-8")
                        return ""
                    if cmd == "wm size":
                        return "Physical size: 2800x1272"
                    if cmd.startswith("pidof "):
                        return "54321"
                    if cmd.startswith("su -c "):
                        inner = shlex.split(cmd)[2]
                        if capture_run._SEG_OK_TOKEN in inner:
                            return _fake_probe_seg(
                                inner,
                                lambda d: [x.name for x in (yh_dev / d.lstrip("/")).iterdir()]
                                if (yh_dev / d.lstrip("/")).is_dir() else None,
                            )
                        if inner.startswith("test ! -e "):
                            p = yh_dev / shlex.split(inner)[3].lstrip("/")
                            return ("" if p.exists() else "absent") if "&& echo absent" in inner else ""
                        if inner.startswith("cat "):
                            p = yh_dev / shlex.split(inner)[1].lstrip("/")
                            return p.read_text(encoding="utf-8") if p.exists() else ""
                        if inner.startswith("ls "):
                            return _fake_ls(inner, lambda t: yh_dev / t.lstrip("/"))
                        if inner.startswith("rm -rf "):
                            yh_state["rm_cmds"].append(inner)
                            return ""
                return ""

            class FakeYhTimeoutProc:
                def __init__(self, ctrl_dir):
                    self._ctrl = Path(ctrl_dir)
                def poll(self):
                    return None
                def send_signal(self, _sig):
                    pass
                def wait(self, timeout=None):
                    raise subprocess.TimeoutExpired(["phonefarm"], timeout or 125)

            with mock.patch.object(sys, "argv", [
                "yh_replay.py", "TESTSER", "--stay-title", "--enter-wait", "0", "--ingame-wait", "0",
                "--interval", "0", "--heights", "64", "--atts", "0", "--frames", "1",
                "--scene", "异环停写超时保源", "--out", str(yh_job),
            ]), \
                 mock.patch.object(yh_replay.replay, "lock_fds", return_value=[3]), \
                 mock.patch.object(yh_replay, "adb", side_effect=yh_to_adb), \
                 mock.patch.object(yh_replay.subprocess, "Popen", side_effect=lambda cmd, **kw: FakeYhTimeoutProc(cmd[cmd.index("--out") + 1])), \
                 mock.patch.object(yh_replay.replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(yh_replay.time, "sleep", return_value=None):
                self.assertEqual(yh_replay.main(), 1)
            self.assertEqual(yh_state["rm_cmds"], [])
            yh_run = next(yh_job.iterdir())
            yh_rep = json.loads((yh_run / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(yh_rep["preserved_device_dir"], yh_state["base"])
            self.assertEqual([s["segment"] for s in yh_rep["preserved_device_segments"]], ["seg_1"])
            self.assertIn("writer stop could not be confirmed", yh_rep["preserved_device_segments"][0]["reason"])
            self.assertIn("adb -s <SERIAL> exec-out", yh_rep["repull_command"])

            # (d) GI --beauty --probe: times out when only session.json is present; device writes late
            #     beauty.json & summary.json before session stops -> MUST NOT prematurely release on session.json,
            #     post-stop reconciliation detects late beauty.json, preserves base, returns 1, writes repull_command!
            job_sp = root / "ee11ff22aa03"
            job_sp.mkdir()
            props_sp, bases_sp, rm_sp, payloads_sp = {}, [], [], {}
            sp_seg = []

            class FakeSessionOnlyProbeDev:
                def __init__(self, _s):
                    pass
                def prop(self, name):
                    return props_sp.get(name, "")
                def shell(self, cmd):
                    if "dumpsys package" in cmd:
                        return "versionName=5.0"
                    if cmd == "wm size":
                        return "Physical size: 1216x2688"
                    if "getprop |" in cmd:
                        return ""
                    if cmd == "getprop":
                        return "\n".join(f"[{k}]: [{v}]" for k, v in props_sp.items() if v)
                    if "dumpsys power" in cmd:
                        return "mWakefulness=Awake"
                    if capture_run._PROC_STOPPED_TOKEN in cmd:
                        return capture_run._PROC_STOPPED_TOKEN
                    if cmd.startswith("pidof "):
                        return "7777" if props_sp.get("debug.knobs.framedump") == "1" else ""
                    if "setprop " in cmd:
                        for part in cmd.split(";"):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                props_sp[k] = v
                                if k == "debug.knobs.framedump_dir" and v:
                                    bases_sp.append(v)
                                if k == "debug.knobs.framedump_go" and v:
                                    seg_p = f"{props_sp['debug.knobs.framedump_dir']}/{v}"
                                    sp_seg.append(seg_p)
                                    # Initially ONLY session.json exists when probe polling times out
                                    payloads_sp[seg_p] = {
                                        "session.json": json.dumps({"label": v, "started": True}).encode("utf-8"),
                                    }
                    return ""
                def su(self, cmd, timeout=30):
                    if capture_run._SEG_OK_TOKEN in cmd:
                        return _fake_probe_seg(cmd, lambda d: list(payloads_sp[d]) if d in payloads_sp else None)
                    if "&& sha256sum " in cmd:
                        return _fake_sha256sum(cmd, lambda d, n: payloads_sp[d][n])
                    if "test ! -e " in cmd and "echo absent" in cmd:
                        return "absent"
                    if cmd.startswith("rm -rf "):
                        rm_sp.append(cmd)
                        return ""
                    if cmd.startswith("ls -d "):
                        return bases_sp[-1] if (bases_sp and not rm_sp) else ""
                    if cmd.startswith("ls "):
                        target = cmd.split()[1].strip("'\"")
                        return "\n".join(sorted(payloads_sp.get(target, {})))
                    return ""

            class FakeLateProbeProc:
                def poll(self):
                    return None
                def wait(self, timeout=None):
                    # Before session exits, device finishes writing late beauty.json & summary.json!
                    if sp_seg:
                        payloads_sp[sp_seg[0]]["beauty.json"] = json.dumps({"beauty_probe": True, "light_gbuf_hits": 111}).encode("utf-8")
                        payloads_sp[sp_seg[0]]["summary.json"] = json.dumps({"err": ""}).encode("utf-8")
                    props_sp.clear()
                    return 0

            t_sp = [0.0]
            def mono_sp():
                t_sp[0] += 100.0
                return t_sp[0]

            with mock.patch.object(sys, "argv", [
                "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty", "--probe",
                "--heights", "16", "--batch", "1", "--settle", "0", "--move", "none",
                "--scene", "探针仅session保源", "--out", str(job_sp),
            ]), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(FakeSessionOnlyProbeDev)), \
                 mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                 mock.patch.object(gi_replay.ab, "layer_absent", return_value=(True, {})), \
                 mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeLateProbeProc()), \
                 mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                 mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                 mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                 mock.patch.object(gi_replay, "pull_bytes", side_effect=lambda _s, rp, timeout=600: payloads_sp[rp.rsplit("/", 1)[0]][rp.rsplit("/", 1)[1]]), \
                 mock.patch.object(gi_replay.time, "monotonic", side_effect=mono_sp), \
                 mock.patch.object(gi_replay.time, "time", side_effect=mono_sp), \
                 mock.patch.object(gi_replay.time, "sleep", return_value=None):
                rc_sp = gi_replay.main()
            self.assertEqual(rc_sp, 1)
            self.assertEqual(rm_sp, [])
            run_sp = next(job_sp.iterdir())
            rep_sp = json.loads((run_sp / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_sp["preserved_device_dir"], bases_sp[0])
            self.assertEqual([s["segment"] for s in rep_sp["preserved_device_segments"]], ["replay_probe"])
            self.assertIn("late device files", rep_sp["preserved_device_segments"][0]["reason"])
            self.assertIn("adb -s <SERIAL> exec-out", rep_sp["repull_command"])

    def test_gi_resume_disconnect_teardown_timeout_rolls_back_writes_failed_report_and_allows_retry(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "ff11ee22dd33"
            job_dir.mkdir()
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)
            chans = ("t_a0", "l_a0", "g_a3", "g_a1")

            # Step 1: Run 1 completes cleanly with frames 40, 41
            rc1, run_dir, _, _ = self._run_gi_capture_via_main(
                job_dir, fake_so, heights=[16],
                frames_spec=[(40, [16], chans), (41, [16], chans)],
                ui=False, extra_args=("--scene", "断线回滚恢复"),
            )
            self.assertEqual(rc1, 0)
            rep1_before = (run_dir / "report.json").read_bytes()
            man1_before = (run_dir / capture_run.MANIFEST_FILE).read_bytes()
            run_id = json.loads(rep1_before)["run_id"]

            # Step 2: Resume requesting 60, 61: 60 pulls & commits (b2_index.csv + 4x60.raw),
            #         61 times out empty (deferred b3), then BOTH confirm_process_stopped AND fallback
            #         am force-stop (and subsequent teardown shell calls) raise TimeoutExpired!
            props_d, bases_d, rm_d, payloads_d = {}, [], [], {}
            idx_d = [0]
            disconnected = [False]

            class FakeDisconnectResumeDev:
                def __init__(self, _s):
                    pass
                def prop(self, name):
                    return props_d.get(name, "")
                def shell(self, cmd):
                    if disconnected[0]:
                        raise subprocess.TimeoutExpired(["adb", "shell", cmd], 30)
                    if "dumpsys package" in cmd:
                        return "versionName=5.0"
                    if cmd == "wm size":
                        return "Physical size: 1216x2688"
                    if "getprop |" in cmd:
                        return ""
                    if cmd == "getprop":
                        return "\n".join(f"[{k}]: [{v}]" for k, v in props_d.items() if v)
                    if "dumpsys power" in cmd:
                        return "mWakefulness=Awake"
                    if capture_run._PROC_STOPPED_TOKEN in cmd:
                        disconnected[0] = True
                        raise subprocess.TimeoutExpired(["adb", "shell", cmd], 30)
                    if cmd.startswith("pidof "):
                        return "7777" if props_d.get("debug.knobs.framedump") == "1" else ""
                    if "setprop " in cmd:
                        for part in cmd.split(";"):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                props_d[k] = v
                                if k == "debug.knobs.framedump_dir" and v:
                                    bases_d.append(v)
                                if k == "debug.knobs.framedump_go" and v:
                                    seg_path = f"{props_d['debug.knobs.framedump_dir']}/{v}"
                                    cur = idx_d[0]
                                    idx_d[0] += 1
                                    if cur == 0:
                                        fmap = {}
                                        raw_names = []
                                        for ch in chans:
                                            rn = f"f0000000060_replay_{ch}_32x16.raw"
                                            fmap[rn] = _make_gi_raw(32, 16, 60)
                                            raw_names.append(rn)
                                        fmap["replay.json"] = json.dumps({
                                            "frame": 60, "fence_ok": True, "files": raw_names,
                                            "passes": {"gbuf": True, "light": True, "tone": True},
                                        }).encode("utf-8")
                                        fmap["summary.json"] = json.dumps({"label": v, "err": "", "first_frame": 60, "last_frame": 60}).encode("utf-8")
                                        fmap["index.csv"] = b"frame,t_ns,dt_ns,gap_before\n60,1000,16,0\n"
                                        payloads_d[seg_path] = fmap
                                    # cur == 1 (b3 = frame 61): absent at poll time -> deferred unwritten
                    return ""
                def su(self, cmd, timeout=30):
                    if disconnected[0]:
                        raise subprocess.TimeoutExpired(["adb", "shell", cmd], 30)
                    if capture_run._SEG_OK_TOKEN in cmd:
                        return _fake_probe_seg(cmd, lambda d: list(payloads_d[d]) if d in payloads_d else None)
                    if "&& sha256sum " in cmd:
                        return _fake_sha256sum(cmd, lambda d, n: payloads_d[d][n])
                    if "test ! -e " in cmd and "echo absent" in cmd:
                        return "absent"
                    if cmd.startswith("rm -rf "):
                        rm_d.append(cmd)
                        return ""
                    if cmd.startswith("ls -d "):
                        return bases_d[-1] if (bases_d and not rm_d) else ""
                    if cmd.startswith("ls "):
                        target = cmd.split()[1].strip("'\"")
                        return "\n".join(sorted(payloads_d.get(target, {})))
                    return ""

            class FakeProcD:
                def poll(self):
                    return None
                def wait(self, timeout=None):
                    props_d.clear()
                    return 0

            t_d = [0.0]
            def mono_d():
                t_d[0] += 40.0
                return t_d[0]

            with mock.patch.object(sys, "argv", [
                "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                "--heights", "16", "--batch", "2", "--batch-gap", "0", "--settle", "0",
                "--move", "none", "--resume", run_id, "--scene", "断线回滚恢复", "--out", str(job_dir),
            ]), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(FakeDisconnectResumeDev)), \
                 mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                 mock.patch.object(gi_replay.ab, "layer_absent", side_effect=subprocess.TimeoutExpired(["adb"], 30)), \
                 mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                 mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProcD()), \
                 mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                 mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                 mock.patch.object(gi_replay.gi_enter, "focus", side_effect=subprocess.TimeoutExpired(["adb"], 30)), \
                 mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                 mock.patch.object(gi_replay, "navigate_between", return_value=None), \
                 mock.patch.object(gi_replay, "pull_bytes", return_value=b""), \
                 mock.patch.object(gi_replay, "pull_replay_segment", side_effect=lambda _s, seg, _fr, d, **_kw: [
                     (Path(d) / n).write_bytes(b) for n, b in payloads_d[seg].items()
                 ]), \
                 mock.patch.object(gi_replay.time, "monotonic", side_effect=mono_d), \
                 mock.patch.object(gi_replay.time, "sleep", return_value=None):
                rc_disconn = gi_replay.main()

            self.assertNotEqual(rc_disconn, 0)
            self.assertEqual(rm_d, [])
            # Prior completed manifest & report MUST remain byte-identical and verifiable
            self.assertEqual((run_dir / "report.json").read_bytes(), rep1_before)
            self.assertEqual((run_dir / capture_run.MANIFEST_FILE).read_bytes(), man1_before)
            # Partial frame 60 raw files and b2_index.csv MUST be rolled back!
            self.assertFalse((run_dir / "replay" / "b2_index.csv").exists())
            self.assertEqual(list((run_dir / "replay").glob("f0000000060_*")), [])
            verified_mid = capture_run.load_verified_run(run_dir)
            self.assertEqual([f["frame"] for f in verified_mid["frames"]], [40, 41])
            # Failed resume sidecar report MUST exist with b3 preserved & repull_command
            failed_rep_path = run_dir / "report.resume_r1.failed.json"
            self.assertTrue(failed_rep_path.is_file())
            failed_rep = json.loads(failed_rep_path.read_text(encoding="utf-8"))
            self.assertEqual(failed_rep["preserved_device_dir"], bases_d[0])
            self.assertEqual([s["segment"] for s in failed_rep["preserved_device_segments"]], ["b3"])
            self.assertIn("writer stop could not be confirmed", failed_rep["preserved_device_segments"][0]["reason"])
            self.assertIn("adb -s <SERIAL> exec-out", failed_rep["repull_command"])

            # Step 3: Device recovers -> retrying the exact same --resume (60, 61) MUST succeed cleanly!
            rc_retry, _, _, _ = self._run_gi_capture_via_main(
                job_dir, fake_so, heights=[16],
                frames_spec=[(60, [16], chans), (61, [16], chans)],
                ui=False, extra_args=("--resume", run_id, "--scene", "断线回滚恢复"),
            )
            self.assertEqual(rc_retry, 0)
            verified_final = capture_run.load_verified_run(run_dir)
            self.assertEqual([f["frame"] for f in verified_final["frames"]], [40, 41, 60, 61])

    def test_gi_resume_restore_wm_size_timeout_salvages_verified_frames_preserves_base_and_allows_retry(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "ab12cd34ef56"
            job_dir.mkdir()
            dev_fs = root / "persistent_dev_fs"
            dev_fs.mkdir()
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)
            chans = ("t_a0", "l_a0", "g_a3", "g_a1")

            def _dev_path(p):
                return dev_fs / str(p).lstrip("/")

            def _run_on_persistent_dev(frames_list, *, resume_id=None, fail_final_wm=False):
                props, bases, rm_cmds = {}, [], []
                expected_sha = {}
                idx = [0]
                wm_calls = [0]

                class PersistentDev:
                    def __init__(self, _s):
                        pass
                    def prop(self, name):
                        return props.get(name, "")
                    def shell(self, cmd):
                        if "dumpsys package" in cmd:
                            return "versionName=5.0"
                        if cmd == "wm size":
                            wm_calls[0] += 1
                            if fail_final_wm and wm_calls[0] >= 2:
                                raise subprocess.TimeoutExpired(["adb", "shell", "wm size"], 30)
                            return "Physical size: 1216x2688"
                        if "getprop |" in cmd:
                            return ""
                        if cmd == "getprop":
                            return "\n".join(f"[{k}]: [{v}]" for k, v in props.items() if v)
                        if "dumpsys power" in cmd:
                            return "mWakefulness=Awake"
                        if cmd.startswith("pidof "):
                            return "7777" if props.get("debug.knobs.framedump") == "1" else ""
                        if "setprop " in cmd:
                            for part in cmd.split(";"):
                                toks = part.strip().split(None, 2)
                                if len(toks) >= 2 and toks[0] == "setprop":
                                    k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                    props[k] = v
                                    if k == "debug.knobs.framedump_dir" and v:
                                        bases.append(v)
                                    if k == "debug.knobs.framedump_go" and v:
                                        fnum = frames_list[idx[0]]
                                        idx[0] += 1
                                        seg_d = _dev_path(f"{props['debug.knobs.framedump_dir']}/{v}")
                                        seg_d.mkdir(parents=True, exist_ok=True)
                                        raw_names = []
                                        for ch in chans:
                                            rn = f"f{fnum:010d}_replay_{ch}_32x16.raw"
                                            raw_bytes = _make_gi_raw(32, 16, fnum)
                                            (seg_d / rn).write_bytes(raw_bytes)
                                            expected_sha[rn] = hashlib.sha256(raw_bytes).hexdigest()
                                            raw_names.append(rn)
                                        (seg_d / "replay.json").write_text(json.dumps({
                                            "frame": fnum, "fence_ok": True, "files": raw_names,
                                            "passes": {"gbuf": True, "light": True, "tone": True},
                                        }), encoding="utf-8")
                                        (seg_d / "summary.json").write_text(json.dumps({
                                            "label": v, "err": "", "first_frame": fnum, "last_frame": fnum,
                                        }), encoding="utf-8")
                                        (seg_d / "index.csv").write_text(
                                            f"frame,t_ns,dt_ns,gap_before\n{fnum},1000,16,0\n",
                                            encoding="utf-8",
                                        )
                        return ""
                    def su(self, cmd, timeout=30):
                        if capture_run._SEG_OK_TOKEN in cmd:
                            return _fake_probe_seg(
                                cmd,
                                lambda d: [x.name for x in _dev_path(d).iterdir()] if _dev_path(d).is_dir() else None,
                            )
                        if "&& sha256sum " in cmd:
                            return _fake_sha256sum(cmd, lambda d, n: (_dev_path(d) / n).read_bytes())
                        if "test ! -e " in cmd and "echo absent" in cmd:
                            target = shlex.split(cmd.split("test ! -e ", 1)[1].split("&&", 1)[0])[0]
                            return "" if _dev_path(target).exists() else "absent"
                        if cmd.startswith("rm -rf "):
                            rm_cmds.append(cmd)
                            import shutil
                            for t in shlex.split(cmd)[2:]:
                                shutil.rmtree(_dev_path(t), ignore_errors=True)
                            return ""
                        if cmd.startswith("ls -d "):
                            t = shlex.split(cmd)[2]
                            return t if _dev_path(t).exists() else ""
                        if cmd.startswith("ls "):
                            t = shlex.split(cmd)[1]
                            p = _dev_path(t)
                            return "\n".join(sorted(x.name for x in p.iterdir())) if p.is_dir() else ""
                        return ""

                class FakeProcP:
                    def poll(self):
                        return None
                    def wait(self, timeout=None):
                        props.clear()
                        return 0

                argv = [
                    "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                    "--heights", "16", "--batch", str(len(frames_list)), "--batch-gap", "0", "--settle", "0",
                    "--move", "none", "--scene", "恢复超时保帧", "--out", str(job_dir),
                    *(["--resume", resume_id] if resume_id else []),
                ]
                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                     mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(PersistentDev)), \
                     mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                     mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                     mock.patch.object(gi_replay.ab, "layer_absent", return_value=(True, {})), \
                     mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                     mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProcP()), \
                     mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                     mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                     mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                     mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                     mock.patch.object(gi_replay, "navigate_between", return_value=None), \
                     mock.patch.object(gi_replay, "pull_replay_segment", side_effect=lambda _s, seg, _fr, d, **_kw: [
                         (Path(d) / p.name).write_bytes(p.read_bytes()) for p in _dev_path(seg).iterdir()
                     ]), \
                     mock.patch.object(gi_replay.time, "sleep", return_value=None):
                    rc = gi_replay.main()
                return rc, bases, rm_cmds, expected_sha

            # Step 1: Run 0 completes [40, 41] on persistent device FS
            rc1, bases1, rm1, _ = _run_on_persistent_dev([40, 41])
            self.assertEqual(rc1, 0)
            run_dir = next(job_dir.iterdir())
            rep1_before = (run_dir / "report.json").read_bytes()
            man1_before = (run_dir / capture_run.MANIFEST_FILE).read_bytes()
            run_id = json.loads(rep1_before)["run_id"]
            self.assertFalse(_dev_path(bases1[0]).exists())

            # Step 2: Resume 1 requests [60, 61] on SAME persistent device FS; BOTH pass size + sha256sum,
            #         ONLY final `wm size` raises TimeoutExpired!
            rc_w, bases_w, rm_w, expected_raw_sha = _run_on_persistent_dev([60, 61], resume_id=run_id, fail_final_wm=True)
            self.assertEqual(rc_w, 2)
            self.assertEqual(rm_w, [])
            self.assertNotEqual(bases_w[0], bases1[0])
            self.assertTrue(_dev_path(bases_w[0]).is_dir())
            # Prior completed report & manifest MUST remain byte-identical and verifiable
            self.assertEqual((run_dir / "report.json").read_bytes(), rep1_before)
            self.assertEqual((run_dir / capture_run.MANIFEST_FILE).read_bytes(), man1_before)
            self.assertEqual([f["frame"] for f in capture_run.load_verified_run(run_dir)["frames"]], [40, 41])
            # replay/ MUST be clean so retry works immediately
            self.assertFalse((run_dir / "replay" / "b2_index.csv").exists())
            self.assertEqual(list((run_dir / "replay").glob("f000000006*")), [])

            # Failed resume report MUST exist and locate verifiable salvaged local copies + device repull
            failed_rep = json.loads((run_dir / "report.resume_r1.failed.json").read_text(encoding="utf-8"))
            self.assertEqual(failed_rep["preserved_device_dir"], bases_w[0])
            self.assertIn("adb -s <SERIAL> exec-out", failed_rep["repull_command"])
            self.assertEqual(failed_rep["salvaged_frames"], [60, 61])
            salvage_manifest = json.loads(Path(failed_rep["salvaged_manifest"]).read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in salvage_manifest["frames"]], [60, 61])
            for raw_name, exp_sha in expected_raw_sha.items():
                seg_lbl = "b2" if "0000000060" in raw_name else "b3"
                rel_key = f"replay/{seg_lbl}/{raw_name}"
                self.assertIn(rel_key, failed_rep["salvaged_files"])
                info = failed_rep["salvaged_files"][rel_key]
                salvaged_path = Path(info["path"])
                self.assertTrue(salvaged_path.is_file())
                self.assertEqual(hashlib.sha256(salvaged_path.read_bytes()).hexdigest(), exp_sha)
                self.assertEqual(info["sha256"], exp_sha)

            # Step 3: Retry SAME --resume run_id on the EXACT SAME persistent device FS
            #         while Resume 1's preserved base STILL exists on device!
            rc_retry, bases_retry, _, _ = _run_on_persistent_dev([60, 61], resume_id=run_id, fail_final_wm=False)
            self.assertEqual(rc_retry, 0)
            self.assertNotEqual(bases_retry[0], bases_w[0])
            self.assertEqual([f["frame"] for f in capture_run.load_verified_run(run_dir)["frames"]], [40, 41, 60, 61])
            # Old Resume 1 device originals MUST STILL be intact & readable on the persistent device FS!
            preserved_r1_raws = {p.name: p for p in _dev_path(bases_w[0]).rglob("*.raw")}
            self.assertEqual(set(preserved_r1_raws), set(expected_raw_sha))
            for raw_name, exp_sha in expected_raw_sha.items():
                self.assertEqual(hashlib.sha256(preserved_r1_raws[raw_name].read_bytes()).hexdigest(), exp_sha)

    def test_salvage_move_eio_preserves_unsalvaged_file_and_reports_incomplete_frame(self):
        import errno
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Step 1: Initial completed run with frame 50 in seg_1 (Roco layout)
            run1 = capture_run.CaptureRun.open(
                root,
                prefix="roco_replay",
                script="roco_replay.py",
                package=roco_replay.PACKAGE,
                device_parent=f"/storage/emulated/0/Android/data/{roco_replay.PACKAGE}/files",
                device_prefix="roco_replay",
                metadata={"scene": "EIO保源", "heights": [64]},
            )
            seg1 = run1.reserve_segment_dir("seg_1")
            _write_roco_seg(seg1, [(132, 64)], frame=50)
            seg1_raws = sorted(seg1.glob("*.raw"))
            run1.record_frame(
                50, segment="seg_1", replay_path=seg1 / "replay.json",
                raw_paths=seg1_raws, summary_path=seg1 / "replay_summary.json",
            )
            run1.finalize(ok=True)
            run1.write_report({"frames": [{"frame": 50}]})
            run_dir, run_id = run1.run_dir, run1.run_id
            run1.close()
            man1_before = (run_dir / capture_run.MANIFEST_FILE).read_bytes()
            rep1_before = (run_dir / "report.json").read_bytes()

            # Step 2: Resume accepts seg_2 (frame 60), verifies against device sha256sum, deletes device seg_2,
            #         then hits failure -> finalize(ok=False) salvages seg_2 while os.replace raises EIO on depth raw!
            run2 = capture_run.CaptureRun.open(
                root,
                prefix="roco_replay",
                script="roco_replay.py",
                package=roco_replay.PACKAGE,
                resume=run_id,
                device_parent=f"/storage/emulated/0/Android/data/{roco_replay.PACKAGE}/files",
                device_prefix="roco_replay",
                metadata={"scene": "EIO保源", "heights": [64]},
            )
            seg2 = run2.reserve_segment_dir("seg_2")
            dev_seg2 = root / "dev_seg2"
            _write_roco_seg(dev_seg2, [(132, 64)], frame=60)
            run2.mark_device_segment_pending("seg_2", run2.device_segment_dir("seg_2"), local_dir=seg2)
            for p in dev_seg2.iterdir():
                (seg2 / p.name).write_bytes(p.read_bytes())
            seg2_raws = sorted(seg2.glob("*.raw"))
            depth_raw = next(p for p in seg2_raws if "_g_a3_" in p.name)
            depth_bytes = depth_raw.read_bytes()
            depth_sha = hashlib.sha256(depth_bytes).hexdigest()
            all_names = [p.name for p in sorted(seg2.iterdir())]
            dev_sha = capture_run.device_sha256_files(
                lambda cmd: _fake_sha256sum(cmd, lambda _d, n: (dev_seg2 / n).read_bytes()),
                run2.device_segment_dir("seg_2"),
                all_names,
            )
            capture_run.verify_pulled_files(seg2, all_names, expected_sha256=dev_sha)
            run2.record_frame(
                60, segment="seg_2", replay_path=seg2 / "replay.json",
                raw_paths=seg2_raws, summary_path=seg2 / "replay_summary.json",
            )
            # Device seg_2 is deleted after verification & recording (just like roco_replay direct-mount)
            import shutil
            run2.complete_device_segment("seg_2", lambda: shutil.rmtree(dev_seg2))
            self.assertFalse(dev_seg2.exists())

            real_replace = os.replace
            def flaky_replace(src, dst):
                if Path(src).name == depth_raw.name:
                    raise OSError(errno.EIO, "Simulated I/O error moving depth raw")
                return real_replace(src, dst)

            with mock.patch("capture_run.os.replace", side_effect=flaky_replace):
                run2.finalize(ok=False)
                run2.write_report({"error": "simulated subsequent failure"})
            run2.close()

            # Prior completed manifest & report MUST remain byte-identical and verifiable
            self.assertEqual((run_dir / capture_run.MANIFEST_FILE).read_bytes(), man1_before)
            self.assertEqual((run_dir / "report.json").read_bytes(), rep1_before)
            self.assertEqual([f["frame"] for f in capture_run.load_verified_run(run_dir)["frames"]], [50])

            # depth.raw MUST NOT have been deleted by rmtree(seg_2); its exact bytes remain readable!
            self.assertTrue(depth_raw.is_file())
            self.assertEqual(hashlib.sha256(depth_raw.read_bytes()).hexdigest(), depth_sha)

            # Failed resume report & salvage_manifest MUST accurately report frame 60 as INCOMPLETE,
            # list depth.raw in salvage_errors with original_path, and list the other files in salvaged_files!
            failed_rep = json.loads((run_dir / "report.resume_r1.failed.json").read_text(encoding="utf-8"))
            self.assertEqual(failed_rep["salvaged_frames"], [])
            self.assertEqual(failed_rep["incomplete_salvage_frames"], [60])
            depth_rel = f"seg_2/{depth_raw.name}"
            self.assertNotIn(depth_rel, failed_rep["salvaged_files"])
            self.assertIn(depth_rel, failed_rep["salvage_errors"])
            err_info = failed_rep["salvage_errors"][depth_rel]
            self.assertEqual(err_info["original_path"], str(depth_raw.resolve()))
            self.assertTrue(err_info["exists"])
            self.assertEqual(err_info["expected_sha256"], depth_sha)
            # Other files of frame 60 were salvaged and verified
            other_raws = [p for p in seg2_raws if p.name != depth_raw.name]
            for rp in other_raws:
                info = failed_rep["salvaged_files"][f"seg_2/{rp.name}"]
                self.assertTrue(Path(info["path"]).is_file())
            salvage_man = json.loads(Path(failed_rep["salvaged_manifest"]).read_text(encoding="utf-8"))
            self.assertEqual(salvage_man["frames"], [])
            self.assertEqual([f["frame"] for f in salvage_man["incomplete_frames"]], [60])
            self.assertIn(depth_rel, salvage_man["salvage_errors"])

    def test_roco_main_retry_after_salvage_eio_allocates_fresh_segment_and_keeps_original(self):
        import errno
        import shutil
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "abcdef019901"
            job_dir.mkdir()
            dev_fs = root / "dev_fs"
            dev_fs.mkdir()
            fake_so = root / "libGLES_layer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)

            def _dev_path(p):
                return dev_fs / str(p).lstrip("/")

            def _run_roco(frame_numbers, *, resume_id=None, eio_on_raw=None):
                props = {}
                seg_idx = [0]
                expected_sha = {}

                def fake_adb(_serial, *args, binary=False, timeout=90):
                    if binary:
                        return b"\x89PNGFAKE"
                    cmd = args[1] if len(args) > 1 and args[0] == "shell" else " ".join(args)
                    inner = shlex.split(cmd)[2] if cmd.startswith("su -c ") else cmd
                    if capture_run._SEG_OK_TOKEN in inner:
                        return _fake_probe_seg(
                            inner,
                            lambda d: [x.name for x in _dev_path(d).iterdir()] if _dev_path(d).is_dir() else None,
                        )
                    if "&& sha256sum " in inner:
                        return _fake_sha256sum(inner, lambda d, n: (_dev_path(d) / n).read_bytes())
                    if inner.startswith("rm -rf "):
                        for t in shlex.split(inner)[2:]:
                            shutil.rmtree(_dev_path(t), ignore_errors=True)
                        return ""
                    if "test ! -e " in inner and "echo absent" in inner:
                        target = shlex.split(inner.split("test ! -e ", 1)[1].split("&&", 1)[0])[0]
                        return "" if _dev_path(target).exists() else "absent"
                    if cmd.startswith("getprop "):
                        return props.get(cmd.split()[1], "")
                    if "dumpsys package" in cmd:
                        return "legacyNativeLibraryDir=/data/app/pkg/lib"
                    if "resolve-activity" in cmd:
                        return "com.tencent.nrc/com.example.Main"
                    if "wm size" in cmd:
                        return "Physical size: 1080x2376"
                    if "cat " in cmd and "gles_layer_out.json" in cmd:
                        return json.dumps({"frames": 60, "last_frame_draws": 150})
                    if cmd.startswith("pidof "):
                        return "4242" if props.get("debug.knobs.gles_replay") == "1" else ""
                    if "setprop " in cmd:
                        for part in cmd.split("&&"):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                k = toks[1]
                                v = toks[2].strip("'\"") if len(toks) >= 3 else ""
                                props[k] = v
                                if k == "debug.knobs.gles_replay_go" and v:
                                    fnum = frame_numbers[seg_idx[0]]
                                    seg_idx[0] += 1
                                    seg_d = _dev_path(f"{props['debug.knobs.gles_replay_base']}/{v}")
                                    _write_roco_seg(seg_d, [(132, 64)], frame=fnum)
                                    for rp in seg_d.glob("*.raw"):
                                        expected_sha[(fnum, rp.name)] = hashlib.sha256(rp.read_bytes()).hexdigest()
                        return ""
                    if inner.startswith("ls ") and ("2>/dev/null" in inner or capture_run._CMD_DONE_MARK in inner):
                        return _fake_ls(inner, _dev_path)
                    return ""

                def fake_pull(_serial, directory, local, names):
                    src = _dev_path(directory)
                    pulled = set()
                    for n in names:
                        (Path(local) / n).write_bytes((src / n).read_bytes())
                        pulled.add(n)
                    return pulled

                argv = [
                    "roco_replay.py", "TESTSER",
                    "--direct-mount", "--so", str(fake_so),
                    "--stay-title", "--heights", "64",
                    "--frames", str(len(frame_numbers)),
                    "--interval", "0", "--enter-wait", "0",
                    "--scene", "EIO续采段号", "--out", str(job_dir),
                    *(["--resume", resume_id] if resume_id else []),
                ]
                real_replace = os.replace

                def maybe_eio(src, dst):
                    if eio_on_raw and Path(src).name == eio_on_raw:
                        raise OSError(errno.EIO, "Simulated I/O error on salvage move")
                    return real_replace(src, dst)

                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.object(roco_replay.replay, "lock_fds", return_value=[3]), \
                     mock.patch.object(roco_replay, "adb", side_effect=fake_adb), \
                     mock.patch.object(roco_replay, "pull_files", side_effect=fake_pull), \
                     mock.patch("capture_run.os.replace", side_effect=maybe_eio), \
                     mock.patch.object(roco_replay.time, "sleep", return_value=None):
                    rc = roco_replay.main()
                return rc, expected_sha

            # Step 1: Capture frame 40 in seg_1
            rc1, _ = _run_roco([40])
            self.assertEqual(rc1, 0)
            run_dir = next(job_dir.iterdir())
            man1_before = (run_dir / capture_run.MANIFEST_FILE).read_bytes()
            rep1_before = (run_dir / "report.json").read_bytes()
            run_id = json.loads(rep1_before)["run_id"]
            self.assertEqual([f["frame"] for f in capture_run.load_verified_run(run_dir)["frames"]], [40])

            # Step 2: Resume requesting [60, 40]; frame 60 is accepted into seg_2 and device seg_2 deleted,
            #         then duplicate 40 triggers rollback while depth raw hits EIO and stays in seg_2!
            eio_name = "f0000000060_replay_g_a3_132x64.raw"
            rc2, sha2 = _run_roco([60, 40], resume_id=run_id, eio_on_raw=eio_name)
            self.assertEqual(rc2, 1)
            self.assertEqual((run_dir / capture_run.MANIFEST_FILE).read_bytes(), man1_before)
            self.assertEqual((run_dir / "report.json").read_bytes(), rep1_before)
            failed_rep = json.loads((run_dir / "report.resume_r1.failed.json").read_text(encoding="utf-8"))
            self.assertEqual(failed_rep["salvaged_frames"], [])
            self.assertEqual(failed_rep["incomplete_salvage_frames"], [60])
            err_info = failed_rep["salvage_errors"][f"seg_2/{eio_name}"]
            orig_path = Path(err_info["original_path"])
            self.assertTrue(orig_path.is_file())
            self.assertEqual(hashlib.sha256(orig_path.read_bytes()).hexdigest(), sha2[(60, eio_name)])
            self.assertEqual(err_info["expected_sha256"], sha2[(60, eio_name)])

            # Step 3: Clear EIO fault and retry SAME run_id requesting [60] directly in the SAME run_dir
            rc3, _ = _run_roco([60], resume_id=run_id, eio_on_raw=None)
            self.assertEqual(rc3, 0)
            verified = capture_run.load_verified_run(run_dir)
            self.assertEqual([f["frame"] for f in verified["frames"]], [40, 60])
            seg_by_frame = {f["frame"]: f["segment"] for f in verified["frames"]}
            self.assertEqual(seg_by_frame, {40: "seg_1", 60: "seg_3"})
            # Failed r1 report MUST STILL locate the intact original EIO-preserved file in seg_2!
            self.assertTrue(orig_path.is_file())
            self.assertEqual(hashlib.sha256(orig_path.read_bytes()).hexdigest(), err_info["expected_sha256"])
            # Publisher MUST accept only seg_1 & seg_3 from the manifest and ignore leftover seg_2
            tpl = root / "roco_tpl.json"
            tpl.write_text(json.dumps({
                "labels": {"game_id": roco_replay.PACKAGE},
                "dataset": {"name": "洛克EIO续采", "version": "20261215", "purpose": "EIO回归"},
                "limitations": ["test"],
            }), encoding="utf-8")
            man_out = root / "pub_roco_eio" / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir), "--run", run_id,
                "--out", str(man_out),
            ], check=True)
            out_man = json.loads(man_out.read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in out_man["frames"]], [40, 60])
            for fr in out_man["frames"]:
                for tier_map in fr["tiers"].values():
                    for item in tier_map.values():
                        self.assertNotIn("/seg_2/", item["path"])

    def test_gi_rejects_reserved_framedump_dir_and_go_knobs_before_device_access(self):
        import io
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "aa11bb22cc99"
            job_dir.mkdir()
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)

            for bad_knob, expected_name in (
                ("framedump_dir=/data/local/tmp/fixture_capture", "framedump_dir"),
                ("debug.knobs.framedump_dir=/data/local/tmp/fixture_capture", "framedump_dir"),
                ("framedump_go=custom_seg", "framedump_go"),
                ("debug.knobs.framedump_go=custom_seg", "framedump_go"),
            ):
                err_buf = io.StringIO()
                argv = [
                    "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                    "--heights", "16", "--batch", "2", "--batch-gap", "0", "--settle", "0",
                    "--move", "none", "--scene", "保留旋钮拒绝", "--out", str(job_dir),
                    "--knob", bad_knob,
                ]
                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                     mock.patch.object(gi_replay.ab, "Dev", side_effect=AssertionError("device must not be accessed")), \
                     mock.patch.object(sys, "stderr", err_buf):
                    rc = gi_replay.main()
                self.assertEqual(rc, 1, bad_knob)
                self.assertIn(expected_name, err_buf.getvalue())
                self.assertEqual(list(job_dir.iterdir()), [], f"must not create run dir for {bad_knob}")

            # Also verify an existing completed run is NOT mutated or resumed when --knob framedump_dir is passed
            existing_run = capture_run.CaptureRun.open(
                job_dir, prefix="gi_replay", script="gi_replay.py", package="com.miHoYo.Yuanshen",
                device_parent="/data/data/com.miHoYo.Yuanshen/files", device_prefix="i3d",
                metadata={"scene": "保留旋钮拒绝"},
            )
            existing_run.finalize(ok=True)
            existing_id, existing_dir = existing_run.run_id, existing_run.run_dir
            existing_run.close()
            owner_before = (existing_dir / capture_run.OWNERSHIP_FILE).read_bytes()

            err_buf = io.StringIO()
            argv_resume = [
                "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                "--heights", "16", "--batch", "2", "--batch-gap", "0", "--settle", "0",
                "--move", "none", "--scene", "保留旋钮拒绝", "--out", str(job_dir),
                "--resume", existing_id, "--knob", "framedump_dir=/data/local/tmp/fixture_capture",
            ]
            with mock.patch.object(sys, "argv", argv_resume), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gi_replay.ab, "Dev", side_effect=AssertionError("device must not be accessed")), \
                 mock.patch.object(sys, "stderr", err_buf):
                rc = gi_replay.main()
            self.assertEqual(rc, 1)
            self.assertIn("framedump_dir", err_buf.getvalue())
            self.assertEqual((existing_dir / capture_run.OWNERSHIP_FILE).read_bytes(), owner_before)
            self.assertEqual(list(existing_dir.glob("report.resume_*.failed.json")), [])

    def test_gi_qc_preserves_prior_qc_on_failed_resume_and_uses_verified_manifest_on_retry(self):
        import errno
        import shutil
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "aa11bb22dd01"
            job_dir.mkdir()
            dev_fs = root / "dev_fs"
            dev_fs.mkdir()
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)
            chans = ("t_a0", "l_a0", "g_a3", "g_a1")

            def _dev_path(p):
                return dev_fs / str(p).lstrip("/")

            def _run_gi_qc(frames_list, *, resume_id=None, seed_bias=0, eio_on_raw=None, fail_restore_wm=False):
                props = {}
                idx = [0]
                wm_calls = [0]
                expected_sha = {}

                class PersistentQcDev:
                    def __init__(self, _s):
                        pass
                    def prop(self, name):
                        return props.get(name, "")
                    def shell(self, cmd):
                        if "dumpsys package" in cmd:
                            return "versionName=5.0"
                        if cmd == "wm size":
                            wm_calls[0] += 1
                            if fail_restore_wm and wm_calls[0] > 1:
                                raise subprocess.TimeoutExpired(["adb", "shell", "wm size"], 30)
                            return "Physical size: 1216x2688"
                        if "getprop |" in cmd:
                            return ""
                        if cmd == "getprop":
                            return "\n".join(f"[{k}]: [{v}]" for k, v in props.items() if v)
                        if "dumpsys power" in cmd:
                            return "mWakefulness=Awake"
                        if cmd.startswith("pidof "):
                            return "7777" if props.get("debug.knobs.framedump") == "1" else ""
                        if "setprop " in cmd:
                            for part in cmd.split(";"):
                                toks = part.strip().split(None, 2)
                                if len(toks) >= 2 and toks[0] == "setprop":
                                    k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                    props[k] = v
                                    if k == "debug.knobs.framedump_go" and v:
                                        fnum = frames_list[idx[0]]
                                        idx[0] += 1
                                        seg_d = _dev_path(f"{props['debug.knobs.framedump_dir']}/{v}")
                                        seg_d.mkdir(parents=True, exist_ok=True)
                                        raw_names = []
                                        for ci, ch in enumerate(chans):
                                            rn = f"f{fnum:010d}_replay_{ch}_32x16.raw"
                                            # Ensure distinct valid pixels per frame/channel/attempt
                                            raw_bytes = _make_gi_raw(32, 16, (fnum + ci + seed_bias) % 15 + 1)
                                            (seg_d / rn).write_bytes(raw_bytes)
                                            expected_sha[(fnum, rn)] = hashlib.sha256(raw_bytes).hexdigest()
                                            raw_names.append(rn)
                                        (seg_d / "replay.json").write_text(json.dumps({
                                            "frame": fnum, "fence_ok": True, "files": raw_names,
                                            "passes": {"gbuf": True, "light": True, "tone": True},
                                        }), encoding="utf-8")
                                        (seg_d / "summary.json").write_text(json.dumps({
                                            "label": v, "err": "", "first_frame": fnum, "last_frame": fnum,
                                        }), encoding="utf-8")
                                        (seg_d / "index.csv").write_text(
                                            f"frame,t_ns,dt_ns,gap_before\n{fnum},1000,16,0\n",
                                            encoding="utf-8",
                                        )
                        return ""
                    def su(self, cmd, timeout=30):
                        if capture_run._SEG_OK_TOKEN in cmd:
                            return _fake_probe_seg(
                                cmd,
                                lambda d: [x.name for x in _dev_path(d).iterdir()] if _dev_path(d).is_dir() else None,
                            )
                        if "&& sha256sum " in cmd:
                            return _fake_sha256sum(cmd, lambda d, n: (_dev_path(d) / n).read_bytes())
                        if "test ! -e " in cmd and "echo absent" in cmd:
                            target = shlex.split(cmd.split("test ! -e ", 1)[1].split("&&", 1)[0])[0]
                            return "" if _dev_path(target).exists() else "absent"
                        if cmd.startswith("rm -rf "):
                            for t in shlex.split(cmd)[2:]:
                                shutil.rmtree(_dev_path(t), ignore_errors=True)
                            return ""
                        if cmd.startswith("ls -d "):
                            t = shlex.split(cmd)[2]
                            return t if _dev_path(t).exists() else ""
                        if cmd.startswith("ls "):
                            t = shlex.split(cmd)[1]
                            p = _dev_path(t)
                            return "\n".join(sorted(x.name for x in p.iterdir())) if p.is_dir() else ""
                        return ""

                class FakeProcQ:
                    def poll(self):
                        return None
                    def wait(self, timeout=None):
                        props.clear()
                        return 0

                real_replace = os.replace
                def maybe_eio(src, dst):
                    if eio_on_raw and Path(src).name == eio_on_raw and "salvage" in str(dst):
                        raise OSError(errno.EIO, "Simulated I/O error moving tonemapped raw")
                    return real_replace(src, dst)

                argv = [
                    "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                    "--heights", "16", "--batch", str(len(frames_list)), "--batch-gap", "0", "--settle", "0",
                    "--move", "none", "--scene", "QC一致性", "--out", str(job_dir),
                    "--qc", "--expect-tiers", "1", "--mindiff", "0", "--result-id", "gi-qc-test",
                    *(["--resume", resume_id] if resume_id else []),
                ]
                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                     mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(PersistentQcDev)), \
                     mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                     mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                     mock.patch.object(gi_replay.ab, "layer_absent", return_value=(True, {})), \
                     mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                     mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProcQ()), \
                     mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                     mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                     mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                     mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                     mock.patch.object(gi_replay, "navigate_between", return_value=None), \
                     mock.patch.object(gi_replay, "pull_replay_segment", side_effect=lambda _s, seg, _fr, d, **_kw: [
                         (Path(d) / p.name).write_bytes(p.read_bytes()) for p in _dev_path(seg).iterdir()
                     ]), \
                     mock.patch("capture_run.os.replace", side_effect=maybe_eio), \
                     mock.patch.object(gi_replay.time, "sleep", return_value=None):
                    rc = gi_replay.main()
                return rc, expected_sha

            def _snapshot_dir(d):
                return {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}

            # Step 1: Complete [40, 41] with --qc
            rc1, _ = _run_gi_qc([40, 41], seed_bias=0)
            self.assertEqual(rc1, 0)
            run_dir = next(job_dir.iterdir())
            man1_before = (run_dir / capture_run.MANIFEST_FILE).read_bytes()
            rep1_before = (run_dir / "report.json").read_bytes()
            qc1_dir = run_dir / "batch_qc"
            self.assertTrue(qc1_dir.is_dir())
            qc1_snap = _snapshot_dir(qc1_dir)
            qc1_sum = json.loads((qc1_dir / "qc_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(qc1_sum["aggregate"]["frames_total"], 2)
            self.assertEqual(qc1_sum["aggregate"]["frames_kept"], 2)
            run_id = json.loads(rep1_before)["run_id"]

            # Step 2: Failed resume [60, 61] (wm size timeout during restore) with EIO on frame 60's tonemapped raw during rollback
            eio_raw = "f0000000060_replay_t_a0_32x16.raw"
            rc2, sha2 = _run_gi_qc([60, 61], resume_id=run_id, seed_bias=2, eio_on_raw=eio_raw, fail_restore_wm=True)
            self.assertEqual(rc2, 2)
            self.assertEqual((run_dir / capture_run.MANIFEST_FILE).read_bytes(), man1_before)
            self.assertEqual((run_dir / "report.json").read_bytes(), rep1_before)
            # Prior completed batch_qc MUST remain 100% byte-for-byte untouched!
            self.assertEqual(_snapshot_dir(qc1_dir), qc1_snap)
            failed_rep = json.loads((run_dir / "report.resume_r1.failed.json").read_text(encoding="utf-8"))
            self.assertEqual(failed_rep["incomplete_salvage_frames"], [60])
            err_info = failed_rep["salvage_errors"][f"replay/b2/{eio_raw}"]
            stale_tone_path = Path(err_info["original_path"])
            self.assertTrue(stale_tone_path.is_file())
            self.assertEqual(hashlib.sha256(stale_tone_path.read_bytes()).hexdigest(), sha2[(60, eio_raw)])

            # Step 3: Clear EIO & wm failure and retry SAME run_id [60, 61] with DIFFERENT pixels for frame 60
            # Since replay/b2/ holds the preserved stale file, prior_offset advances to replay/b4/ (or replay/b3/) cleanly!
            rc3, sha3 = _run_gi_qc([60, 61], resume_id=run_id, seed_bias=7, eio_on_raw=None, fail_restore_wm=False)
            self.assertEqual(rc3, 0)
            self.assertNotEqual(sha3[(60, eio_raw)], sha2[(60, eio_raw)])
            verified = capture_run.load_verified_run(run_dir)
            self.assertEqual([f["frame"] for f in verified["frames"]], [40, 41, 60, 61])
            f60_vf = next(f for f in verified["frames"] if f["frame"] == 60)
            f60_seg_prefix = f"replay/{f60_vf['segment']}/"
            self.assertNotEqual(f60_vf["segment"], "b2")
            self.assertTrue(all(rel.startswith(f60_seg_prefix) for rel in f60_vf["raw_rels"]), f60_vf["raw_rels"])

            # batch_qc MUST keep all 4 frames and point frame 60's 4 channels to its new isolated segment dir with Step 3's SHA-256!
            qc3_sum = json.loads((qc1_dir / "qc_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(qc3_sum["aggregate"]["frames_total"], 4)
            self.assertEqual(qc3_sum["aggregate"]["frames_kept"], 4)
            self.assertEqual(qc3_sum["aggregate"]["frames_dropped"], 0)
            ds3 = json.loads((qc1_dir / "gi-qc-test-dataset.json").read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in ds3["frames"]], ["f0000000040", "f0000000041", "f0000000060", "f0000000061"])
            f60_ds = next(f for f in ds3["frames"] if f["frame"] == "f0000000060")
            f60_tier = f60_ds["tiers"]["32x16"]
            self.assertEqual(set(f60_tier), {"tonemapped", "lit_hdr", "depth", "albedo"})
            chan_to_tag = {"tonemapped": "t_a0", "lit_hdr": "l_a0", "depth": "g_a3", "albedo": "g_a1"}
            for chan, item in f60_tier.items():
                self.assertIn(f"/{f60_seg_prefix}", item["path"])
                fpath = job_dir / item["path"]
                self.assertTrue(fpath.is_file(), item["path"])
                expected = sha3[(60, f"f0000000060_replay_{chan_to_tag[chan]}_32x16.raw")]
                self.assertEqual(item["sha256"], expected)
                self.assertEqual(hashlib.sha256(fpath.read_bytes()).hexdigest(), expected)
            res3 = json.loads((qc1_dir / "gi-qc-test-result.json").read_text(encoding="utf-8"))
            self.assertEqual(res3["dataset"]["frames"], 4)
            self.assertEqual(res3["dataset"]["location"], f"job:SELF:{run_dir.name}/replay/")

            # Failed r1 report MUST STILL recover the untouched Step 2 tonemapped raw in replay/b2/!
            self.assertTrue(stale_tone_path.is_file())
            self.assertEqual(hashlib.sha256(stale_tone_path.read_bytes()).hexdigest(), sha2[(60, eio_raw)])

            # Standalone beauty_batch.qc_and_manifest(run_dir/replay) MUST auto-detect capture_manifest.json too!
            import beauty_batch
            standalone_qc = root / "standalone_qc"
            sa_sum, _, sa_ds = beauty_batch.qc_and_manifest(
                str(run_dir / "replay"), str(standalone_qc), "SELF", "QC一致性",
                "gi-qc-sa", "原神QC", "20261215", expect_tiers=1, mindiff=0,
            )
            self.assertEqual(sa_sum["aggregate"]["frames_kept"], 4)
            sa_f60 = next(f for f in sa_ds["frames"] if f["frame"] == "f0000000060")["tiers"]["32x16"]
            self.assertEqual(sa_f60["tonemapped"]["sha256"], sha3[(60, eio_raw)])
            self.assertIn(f"/{f60_seg_prefix}", sa_f60["tonemapped"]["path"])

            # release.py manifest MUST agree with QC on all 4 frames & exact new segment dir SHA-256s
            tpl = root / "gi_qc_tpl.json"
            tpl.write_text(json.dumps({
                "labels": {"game_id": "com.miHoYo.Yuanshen"},
                "dataset": {"name": "原神QC发布", "version": "20261215", "purpose": "QC一致回归"},
                "limitations": ["test"],
            }), encoding="utf-8")
            man_out = root / "pub_gi_qc" / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir), "--run", run_id,
                "--out", str(man_out),
            ], check=True)
            pub_doc = json.loads(man_out.read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in pub_doc["frames"]], [40, 41, 60, 61])
            pub_f60 = next(f for f in pub_doc["frames"] if f["frame"] == 60)["tiers"]["32x16"]
            for chan in ("tonemapped", "lit_hdr", "depth", "albedo"):
                self.assertIn(f"/{f60_seg_prefix}", pub_f60[chan]["path"])
                self.assertEqual(pub_f60[chan]["sha256"], f60_tier[chan]["sha256"])

            # Finding 1 (standalone beauty_batch CLI fail-closed on managed run missing capture_manifest.json):
            # Place unregistered frame 99 in replay/ alongside verified [40, 41, 60, 61].
            raw99_names = []
            for ci, ch in enumerate(chans):
                rn99 = f"f0000000099_replay_{ch}_32x16.raw"
                (run_dir / "replay" / rn99).write_bytes(_make_gi_raw(32, 16, (99 + ci) % 15 + 1))
                raw99_names.append(rn99)
            (run_dir / "replay" / "b99_replay.json").write_text(json.dumps({
                "frame": 99, "fence_ok": True, "files": raw99_names,
                "passes": {"gbuf": True, "light": True, "tone": True},
            }), encoding="utf-8")

            # (a) With intact capture_manifest.json, standalone CLI keeps ONLY [40, 41, 60, 61] and ignores 99
            cli_ok_out = root / "cli_qc_ok"
            res_cli_ok = subprocess.run([
                sys.executable, str(HERE / "beauty_batch.py"), str(run_dir / "replay"),
                "--out", str(cli_ok_out), "--job", "SELF", "--scene", "QC一致性",
                "--result-id", "cli-ok", "--expect-tiers", "1", "--mindiff", "0",
            ], capture_output=True, text=True)
            self.assertEqual(res_cli_ok.returncode, 0, res_cli_ok.stderr)
            cli_ok_ds = json.loads((cli_ok_out / "cli-ok-dataset.json").read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in cli_ok_ds["frames"]], ["f0000000040", "f0000000041", "f0000000060", "f0000000061"])

            # (a2) Entering the exact same replay/ via an external symlink MUST ALSO resolve the managed run,
            #      keep ONLY [40, 41, 60, 61], and NEVER include unregistered frame 99!
            latest_link = root / "latest-replay"
            latest_link.symlink_to(run_dir / "replay")
            cli_sym_out = root / "cli_qc_symlink"
            res_cli_sym = subprocess.run([
                sys.executable, str(HERE / "beauty_batch.py"), str(latest_link),
                "--out", str(cli_sym_out), "--job", "SELF", "--scene", "QC一致性",
                "--result-id", "cli-sym", "--expect-tiers", "1", "--mindiff", "0",
            ], capture_output=True, text=True)
            self.assertEqual(res_cli_sym.returncode, 0, res_cli_sym.stderr)
            cli_sym_ds = json.loads((cli_sym_out / "cli-sym-dataset.json").read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in cli_sym_ds["frames"]], ["f0000000040", "f0000000041", "f0000000060", "f0000000061"])
            sym_f60 = next(f for f in cli_sym_ds["frames"] if f["frame"] == "f0000000060")["tiers"]["32x16"]
            self.assertIn(f"/{f60_seg_prefix}", sym_f60["tonemapped"]["path"])
            self.assertEqual(sym_f60["tonemapped"]["sha256"], sha3[(60, eio_raw)])
            self.assertTrue((job_dir / sym_f60["tonemapped"]["path"]).is_file())

            # (b) Move capture_manifest.json away (capture_run.json + report.json remain) -> MUST fail closed & write nothing
            #     both via direct path and via symlink!
            man_path = run_dir / capture_run.MANIFEST_FILE
            man_backup = root / "capture_manifest.json.bak"
            os.replace(man_path, man_backup)
            for tag, in_path in (("direct", run_dir / "replay"), ("symlink", latest_link)):
                cli_bad1_out = root / f"cli_qc_missing_manifest_{tag}"
                res_cli_bad1 = subprocess.run([
                    sys.executable, str(HERE / "beauty_batch.py"), str(in_path),
                    "--out", str(cli_bad1_out), "--job", "SELF", "--scene", "QC一致性",
                    "--result-id", f"cli-bad1-{tag}", "--expect-tiers", "1", "--mindiff", "0",
                ], capture_output=True, text=True)
                self.assertNotEqual(res_cli_bad1.returncode, 0, tag)
                self.assertIn(capture_run.MANIFEST_FILE, res_cli_bad1.stderr)
                self.assertFalse(cli_bad1_out.exists(), f"must not create output directory on missing manifest ({tag})")

            # (c) Also move capture_run.json away (only report.json referencing manifest remains) -> MUST still fail closed!
            owner_path = run_dir / capture_run.OWNERSHIP_FILE
            owner_backup = root / "capture_run.json.bak"
            os.replace(owner_path, owner_backup)
            cli_bad2_out = root / "cli_qc_missing_owner"
            res_cli_bad2 = subprocess.run([
                sys.executable, str(HERE / "beauty_batch.py"), str(run_dir / "replay"),
                "--out", str(cli_bad2_out), "--job", "SELF", "--scene", "QC一致性",
                "--result-id", "cli-bad2", "--expect-tiers", "1", "--mindiff", "0",
            ], capture_output=True, text=True)
            self.assertNotEqual(res_cli_bad2.returncode, 0)
            self.assertIn(capture_run.OWNERSHIP_FILE, res_cli_bad2.stderr)
            self.assertFalse(cli_bad2_out.exists(), "must not create output directory or dataset on missing owner")

            # Restore markers for Finding 2 crash-boundary checks
            os.replace(owner_backup, owner_path)
            os.replace(man_backup, man_path)

            # Finding 2 (atomic swap of existing batch_qc under sudden process termination at swap boundary):
            # Seed batch_qc with the 2-frame snapshot, stage a fresh 4-frame QC, and kill child processes via os._exit
            # right BEFORE and right AFTER the single kernel exchange syscall — batch_qc/ must NEVER disappear!
            qc_live = run_dir / "batch_qc"
            shutil.rmtree(qc_live)
            qc_live.mkdir()
            for rel, content in qc1_snap.items():
                dst = qc_live / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(content)

            for crash_phase, expected_frames in (("before_exchange", 2), ("after_exchange", 4)):
                stage_dir = run_dir / f".batch_qc_stage_{crash_phase}"
                shutil.copytree(cli_ok_out, stage_dir)
                child_code = (
                    f"import os, sys; sys.path.insert(0, {str(HERE)!r}); import gi_replay\n"
                    "real_ex = gi_replay._renameat2_exchange\n"
                    f"phase = {crash_phase!r}\n"
                    "def wrapped(a, b):\n"
                    "    if phase == 'before_exchange': os._exit(99)\n"
                    "    real_ex(a, b)\n"
                    "    if phase == 'after_exchange': os._exit(99)\n"
                    "gi_replay._renameat2_exchange = wrapped\n"
                    f"gi_replay._atomic_publish_dir({str(stage_dir)!r}, {str(qc_live)!r})\n"
                )
                child = subprocess.run([sys.executable, "-c", child_code], capture_output=True, text=True)
                self.assertEqual(child.returncode, 99, child.stderr)
                # Formal batch_qc/ path MUST exist and contain a complete, readable version!
                self.assertTrue(qc_live.is_dir(), f"batch_qc vanished on {crash_phase}")
                live_sum = json.loads((qc_live / "qc_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(live_sum["aggregate"]["frames_kept"], expected_frames)
                ds_files = sorted(qc_live.glob("*-dataset.json"))
                self.assertEqual(len(ds_files), 1)
                live_ds = json.loads(ds_files[0].read_text(encoding="utf-8"))
                self.assertEqual(len(live_ds["frames"]), expected_frames)
                if expected_frames == 4:
                    f60_live = next(f for f in live_ds["frames"] if f["frame"] == "f0000000060")["tiers"]["32x16"]
                    self.assertEqual(f60_live["tonemapped"]["sha256"], sha3[(60, eio_raw)])
                    self.assertIn(f"/{f60_seg_prefix}", f60_live["tonemapped"]["path"])

    def test_nested_run_dir_qc_and_release_disambiguation_and_no_nesting_inside_run(self):
        import shutil
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "aa11bb22ee02"
            job_dir.mkdir()
            dev_fs = root / "dev_fs"
            dev_fs.mkdir()
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)
            chans = ("t_a0", "l_a0", "g_a3", "g_a1")
            chan_to_tag = {"tonemapped": "t_a0", "lit_hdr": "l_a0", "depth": "g_a3", "albedo": "g_a1"}

            def _dev_path(p):
                return dev_fs / str(p).lstrip("/")

            def _run_into(run_dir_path, *, seed_bias, result_id):
                props = {}
                frames_list = [40, 41]
                idx = [0]
                expected_sha = {}

                class NestedDev:
                    def __init__(self, _s):
                        pass
                    def prop(self, name):
                        return props.get(name, "")
                    def shell(self, cmd):
                        if "dumpsys package" in cmd:
                            return "versionName=5.0"
                        if cmd == "wm size":
                            return "Physical size: 1216x2688"
                        if "getprop |" in cmd:
                            return ""
                        if cmd == "getprop":
                            return "\n".join(f"[{k}]: [{v}]" for k, v in props.items() if v)
                        if "dumpsys power" in cmd:
                            return "mWakefulness=Awake"
                        if cmd.startswith("pidof "):
                            return "7777" if props.get("debug.knobs.framedump") == "1" else ""
                        if "setprop " in cmd:
                            for part in cmd.split(";"):
                                toks = part.strip().split(None, 2)
                                if len(toks) >= 2 and toks[0] == "setprop":
                                    k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                    props[k] = v
                                    if k == "debug.knobs.framedump_go" and v:
                                        fnum = frames_list[idx[0]]
                                        idx[0] += 1
                                        seg_d = _dev_path(f"{props['debug.knobs.framedump_dir']}/{v}")
                                        seg_d.mkdir(parents=True, exist_ok=True)
                                        raw_names = []
                                        for ci, ch in enumerate(chans):
                                            rn = f"f{fnum:010d}_replay_{ch}_32x16.raw"
                                            raw_bytes = _make_gi_raw(32, 16, (fnum + ci + seed_bias) % 15 + 1)
                                            (seg_d / rn).write_bytes(raw_bytes)
                                            expected_sha[(fnum, rn)] = hashlib.sha256(raw_bytes).hexdigest()
                                            raw_names.append(rn)
                                        (seg_d / "replay.json").write_text(json.dumps({
                                            "frame": fnum, "fence_ok": True, "files": raw_names,
                                            "passes": {"gbuf": True, "light": True, "tone": True},
                                        }), encoding="utf-8")
                                        (seg_d / "summary.json").write_text(json.dumps({
                                            "label": v, "err": "", "first_frame": fnum, "last_frame": fnum,
                                        }), encoding="utf-8")
                                        (seg_d / "index.csv").write_text(
                                            f"frame,t_ns,dt_ns,gap_before\n{fnum},1000,16,0\n",
                                            encoding="utf-8",
                                        )
                        return ""
                    def su(self, cmd, timeout=30):
                        if capture_run._SEG_OK_TOKEN in cmd:
                            return _fake_probe_seg(
                                cmd,
                                lambda d: [x.name for x in _dev_path(d).iterdir()] if _dev_path(d).is_dir() else None,
                            )
                        if "&& sha256sum " in cmd:
                            return _fake_sha256sum(cmd, lambda d, n: (_dev_path(d) / n).read_bytes())
                        if "test ! -e " in cmd and "echo absent" in cmd:
                            target = shlex.split(cmd.split("test ! -e ", 1)[1].split("&&", 1)[0])[0]
                            return "" if _dev_path(target).exists() else "absent"
                        if cmd.startswith("rm -rf "):
                            for t in shlex.split(cmd)[2:]:
                                shutil.rmtree(_dev_path(t), ignore_errors=True)
                            return ""
                        if cmd.startswith("ls -d "):
                            t = shlex.split(cmd)[2]
                            return t if _dev_path(t).exists() else ""
                        if cmd.startswith("ls "):
                            t = shlex.split(cmd)[1]
                            p = _dev_path(t)
                            return "\n".join(sorted(x.name for x in p.iterdir())) if p.is_dir() else ""
                        return ""

                class FakeProcN:
                    def poll(self):
                        return None
                    def wait(self, timeout=None):
                        props.clear()
                        return 0

                argv = [
                    "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                    "--heights", "16", "--batch", "2", "--batch-gap", "0", "--settle", "0",
                    "--move", "none", "--scene", f"嵌套目录_{result_id}",
                    "--run-dir", str(run_dir_path),
                    "--qc", "--expect-tiers", "1", "--mindiff", "0", "--result-id", result_id,
                ]
                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3", "PF_JOB_OUT": str(job_dir), "PF_JOB_ID": job_dir.name}, clear=False), \
                     mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(NestedDev)), \
                     mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                     mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                     mock.patch.object(gi_replay.ab, "layer_absent", return_value=(True, {})), \
                     mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                     mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProcN()), \
                     mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                     mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                     mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                     mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                     mock.patch.object(gi_replay, "navigate_between", return_value=None), \
                     mock.patch.object(gi_replay, "pull_replay_segment", side_effect=lambda _s, seg, _fr, d, **_kw: [
                         (Path(d) / p.name).write_bytes(p.read_bytes()) for p in _dev_path(seg).iterdir()
                     ]), \
                     mock.patch.object(gi_replay.time, "sleep", return_value=None):
                    rc = gi_replay.main()
                return rc, expected_sha

            run1_dir = job_dir / "take"
            run2_dir = job_dir / "round2" / "take"
            rc1, sha1 = _run_into(run1_dir, seed_bias=0, result_id="res-r1")
            rc2, sha2 = _run_into(run2_dir, seed_bias=5, result_id="res-r2")
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            self.assertNotEqual(sha1, sha2)

            run1_id = json.loads((run1_dir / "report.json").read_text(encoding="utf-8"))["run_id"]
            run2_id = json.loads((run2_dir / "report.json").read_text(encoding="utf-8"))["run_id"]
            self.assertNotEqual(run1_id, run2_id)

            # Verify Run 2 QC dataset & result point strictly to round2/take/ and all 8 raws match sha2 on disk!
            ds2 = json.loads((run2_dir / "batch_qc" / "res-r2-dataset.json").read_text(encoding="utf-8"))
            self.assertEqual(ds2["source_job"], f"job:{job_dir.name}:round2/take/replay/")
            checked_raws = 0
            for fr in ds2["frames"]:
                fnum = int(fr["frame"][1:])
                for chan, item in fr["tiers"]["32x16"].items():
                    self.assertTrue(item["path"].startswith("round2/take/replay/"), item["path"])
                    fpath = job_dir / item["path"]
                    self.assertTrue(fpath.is_file(), item["path"])
                    exp_sha = sha2[(fnum, f"f{fnum:010d}_replay_{chan_to_tag[chan]}_32x16.raw")]
                    self.assertEqual(item["sha256"], exp_sha)
                    self.assertEqual(hashlib.sha256(fpath.read_bytes()).hexdigest(), exp_sha)
                    checked_raws += 1
            self.assertEqual(checked_raws, 8)

            res2 = json.loads((run2_dir / "batch_qc" / "res-r2-result.json").read_text(encoding="utf-8"))
            self.assertEqual(res2["dataset"]["location"], f"job:{job_dir.name}:round2/take/replay/")
            src_by_name = {s["name"]: s["path"] for s in res2["sources"]}
            self.assertEqual(src_by_name["job-report"], "round2/take/report.json")
            self.assertEqual(src_by_name["qc-summary"], "round2/take/batch_qc/qc_summary.json")
            self.assertEqual(json.loads((job_dir / src_by_name["job-report"]).read_text(encoding="utf-8"))["run_id"], run2_id)

            # Verify release.py manifest: default fails closed on 2 runs; --run <run2_id> and --job <run2_dir> both select Run 2!
            tpl = root / "nested_tpl.json"
            tpl.write_text(json.dumps({
                "labels": {"game_id": "com.miHoYo.Yuanshen"},
                "dataset": {"name": "嵌套测试", "version": "20261215", "purpose": "嵌套目录回归"},
                "limitations": ["test"],
            }), encoding="utf-8")

            ambig = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir),
                "--out", str(root / "pub_ambig" / "dataset-manifest.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(ambig.returncode, 0)
            self.assertIn("round2/take", ambig.stderr)
            self.assertIn("take", ambig.stderr)

            for tag, extra_cli in (
                ("by_run_id", ["--job", str(job_dir), "--run", run2_id]),
                ("by_nested_dir", ["--job", str(run2_dir)]),
            ):
                pub_out = root / f"pub_{tag}" / "dataset-manifest.json"
                res_pub = subprocess.run([
                    sys.executable, str(HERE / "release.py"), "manifest",
                    "--template", str(tpl), *extra_cli, "--out", str(pub_out),
                ], capture_output=True, text=True)
                self.assertEqual(res_pub.returncode, 0, f"{tag}: {res_pub.stderr}")
                pub_doc = json.loads(pub_out.read_text(encoding="utf-8"))
                self.assertEqual([f["frame"] for f in pub_doc["frames"]], [40, 41])
                pub_raws = 0
                for fr in pub_doc["frames"]:
                    fnum = fr["frame"]
                    for chan, item in fr["tiers"]["32x16"].items():
                        rel = item["path"].split(":", 2)[2]
                        self.assertTrue(rel.startswith("round2/take/replay/"), f"{tag}: {item['path']}")
                        exp_sha = sha2[(fnum, f"f{fnum:010d}_replay_{chan_to_tag[chan]}_32x16.raw")]
                        self.assertEqual(item["sha256"], exp_sha)
                        self.assertEqual(hashlib.sha256((job_dir / rel).read_bytes()).hexdigest(), exp_sha)
                        pub_raws += 1
                self.assertEqual(pub_raws, 8)

            # Nesting a new capture run INSIDE an existing capture run directory MUST be rejected before creating anything!
            nested_inside = run1_dir / "nested_bad" / "sub"
            with self.assertRaises(capture_run.CaptureRunError):
                capture_run.CaptureRun.open(
                    job_dir, prefix="gi_replay", script="gi_replay.py", package="com.miHoYo.Yuanshen",
                    run_dir=nested_inside,
                )
            self.assertFalse((run1_dir / "nested_bad").exists())

            # Finding 4 (unreadable sibling directory must NOT block explicit --job <job>/round2/take):
            unreadable_sib = job_dir / "other-artifacts"
            unreadable_sib.mkdir()
            (unreadable_sib / "secret.txt").write_text("x", encoding="utf-8")
            os.chmod(unreadable_sib, 0o000)
            try:
                pub_unreadable = root / "pub_with_unreadable_sib" / "dataset-manifest.json"
                res_unr = subprocess.run([
                    sys.executable, str(HERE / "release.py"), "manifest",
                    "--template", str(tpl), "--job", str(run2_dir), "--out", str(pub_unreadable),
                ], capture_output=True, text=True)
                self.assertEqual(res_unr.returncode, 0, res_unr.stderr)
                unr_doc = json.loads(pub_unreadable.read_text(encoding="utf-8"))
                self.assertEqual([f["frame"] for f in unr_doc["frames"]], [40, 41])
                for fr in unr_doc["frames"]:
                    for item in fr["tiers"]["32x16"].values():
                        self.assertTrue(
                            item["path"].startswith(f"job:{job_dir.name}:round2/take/replay/"),
                            item["path"],
                        )
            finally:
                os.chmod(unreadable_sib, 0o755)

            # Finding 1 (12-hex intermediate directory under job_dir):
            # Capture into <job_dir>/1234abcd5678/take: --job <job_dir> --run <id> preserves real job ID,
            # while ambiguous direct --job <job_dir>/1234abcd5678/take MUST fail instead of registering job:1234abcd5678!
            hex_sub_dir = job_dir / "1234abcd5678" / "take"
            rc_hex, sha_hex = _run_into(hex_sub_dir, seed_bias=9, result_id="res-hex")
            self.assertEqual(rc_hex, 0)
            hex_run_id = json.loads((hex_sub_dir / "report.json").read_text(encoding="utf-8"))["run_id"]

            pub_hex_ok = root / "pub_hex_by_id" / "dataset-manifest.json"
            res_hex_ok = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir), "--run", hex_run_id, "--out", str(pub_hex_ok),
            ], capture_output=True, text=True)
            self.assertEqual(res_hex_ok.returncode, 0, res_hex_ok.stderr)
            hex_doc = json.loads(pub_hex_ok.read_text(encoding="utf-8"))
            hex_raws = 0
            for fr in hex_doc["frames"]:
                fnum = fr["frame"]
                for chan, item in fr["tiers"]["32x16"].items():
                    self.assertTrue(
                        item["path"].startswith(f"job:{job_dir.name}:1234abcd5678/take/replay/"),
                        item["path"],
                    )
                    rel = item["path"].split(":", 2)[2]
                    exp_sha = sha_hex[(fnum, f"f{fnum:010d}_replay_{chan_to_tag[chan]}_32x16.raw")]
                    self.assertEqual(item["sha256"], exp_sha)
                    self.assertEqual(hashlib.sha256((job_dir / rel).read_bytes()).hexdigest(), exp_sha)
                    hex_raws += 1
            self.assertEqual(hex_raws, 8)

            res_hex_ambig = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(hex_sub_dir),
                "--out", str(root / "pub_hex_ambig" / "dataset-manifest.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(res_hex_ambig.returncode, 0)
            self.assertIn("ambiguous", res_hex_ambig.stderr)
            self.assertIn(job_dir.name, res_hex_ambig.stderr)
            self.assertIn("1234abcd5678", res_hex_ambig.stderr)

            # Finding 3 (hidden directories under job_dir rejected consistently before mkdir / device access):
            for hidden_target in (job_dir / ".captures" / "take", job_dir / ".hidden_take"):
                err_buf = io.StringIO()
                argv_hid = [
                    "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                    "--heights", "16", "--batch", "2", "--batch-gap", "0", "--settle", "0",
                    "--move", "none", "--scene", "隐藏目录拒绝",
                    "--run-dir", str(hidden_target),
                ]
                with mock.patch.object(sys, "argv", argv_hid), \
                     mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3", "PF_JOB_OUT": str(job_dir)}, clear=False), \
                     mock.patch.object(gi_replay.ab, "Dev", side_effect=AssertionError("device must not be accessed")), \
                     mock.patch.object(sys, "stderr", err_buf):
                    rc_hid = gi_replay.main()
                self.assertEqual(rc_hid, 1, str(hidden_target))
                self.assertIn("hidden", err_buf.getvalue().lower())
                self.assertFalse(hidden_target.exists())
            self.assertFalse((job_dir / ".captures").exists())

            # Even if a hidden run directory is manually created on disk, direct --job <job>/.captures/take MUST also reject!
            manual_hidden = job_dir / ".captures" / "take"
            shutil.copytree(run1_dir, manual_hidden)
            res_hid_pub = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(manual_hidden),
                "--out", str(root / "pub_hidden" / "dataset-manifest.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(res_hid_pub.returncode, 0)
            self.assertIn("hidden", res_hid_pub.stderr.lower())

            # Finding 2 (legacy capture run without capture_run.json / run_id MUST refuse nested --run-dir take/next
            #            before mkdir / device access, keeping legacy take/ publishable with its original [40, 41]):
            legacy_job = root / "cc33dd44ee55"
            legacy_take = legacy_job / "take"
            shutil.copytree(run1_dir / "replay", legacy_take / "replay")
            legacy_rep = json.loads((run1_dir / "report.json").read_text(encoding="utf-8"))
            for k in ("run_id", "capture_run", "capture_manifest", "device_base", "run_files"):
                legacy_rep.pop(k, None)
            (legacy_take / "report.json").write_text(json.dumps(legacy_rep), encoding="utf-8")

            pub_leg_before = root / "pub_legacy_before" / "dataset-manifest.json"
            res_leg1 = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(legacy_job), "--out", str(pub_leg_before),
            ], capture_output=True, text=True)
            self.assertEqual(res_leg1.returncode, 0, res_leg1.stderr)
            self.assertEqual([f["frame"] for f in json.loads(pub_leg_before.read_text(encoding="utf-8"))["frames"]], [40, 41])

            err_leg = io.StringIO()
            argv_leg = [
                "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                "--heights", "16", "--batch", "2", "--batch-gap", "0", "--settle", "0",
                "--move", "none", "--scene", "旧轮嵌套拒绝",
                "--run-dir", str(legacy_take / "next"),
            ]
            with mock.patch.object(sys, "argv", argv_leg), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3", "PF_JOB_OUT": str(legacy_job)}, clear=False), \
                 mock.patch.object(gi_replay.ab, "Dev", side_effect=AssertionError("device must not be accessed")), \
                 mock.patch.object(sys, "stderr", err_leg):
                rc_leg_nest = gi_replay.main()
            self.assertEqual(rc_leg_nest, 1)
            self.assertIn("inside existing capture run", err_leg.getvalue())
            self.assertFalse((legacy_take / "next").exists())

            pub_leg_after = root / "pub_legacy_after" / "dataset-manifest.json"
            res_leg2 = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(legacy_job), "--out", str(pub_leg_after),
            ], capture_output=True, text=True)
            self.assertEqual(res_leg2.returncode, 0, res_leg2.stderr)
            self.assertEqual([f["frame"] for f in json.loads(pub_leg_after.read_text(encoding="utf-8"))["frames"]], [40, 41])

            # Finding 1 (out/ grouping directory under downloaded job root vs center HG_JOBS_DIR/<id>/out):
            out_group_dir = job_dir / "out" / "take"
            rc_outg, sha_outg = _run_into(out_group_dir, seed_bias=11, result_id="res-outg")
            self.assertEqual(rc_outg, 0)
            outg_run_id = json.loads((out_group_dir / "report.json").read_text(encoding="utf-8"))["run_id"]

            pub_outg_ok = root / "pub_outg_by_id" / "dataset-manifest.json"
            res_outg_ok = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir), "--run", outg_run_id, "--out", str(pub_outg_ok),
            ], capture_output=True, text=True)
            self.assertEqual(res_outg_ok.returncode, 0, res_outg_ok.stderr)
            outg_doc = json.loads(pub_outg_ok.read_text(encoding="utf-8"))
            outg_raws = 0
            for fr in outg_doc["frames"]:
                fnum = fr["frame"]
                for chan, item in fr["tiers"]["32x16"].items():
                    self.assertTrue(item["path"].startswith(f"job:{job_dir.name}:out/take/replay/"), item["path"])
                    rel = item["path"].split(":", 2)[2]
                    exp_sha = sha_outg[(fnum, f"f{fnum:010d}_replay_{chan_to_tag[chan]}_32x16.raw")]
                    self.assertEqual(item["sha256"], exp_sha)
                    self.assertEqual(hashlib.sha256((job_dir / rel).read_bytes()).hexdigest(), exp_sha)
                    outg_raws += 1
            self.assertEqual(outg_raws, 8)

            # Direct --job <job_dir>/out/take without HG_JOBS_DIR MUST fail with ambiguity instead of dropping 'out/'!
            env_no_jobs = {k: v for k, v in os.environ.items() if k != "HG_JOBS_DIR"}
            res_outg_ambig = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out_group_dir),
                "--out", str(root / "pub_outg_ambig" / "dataset-manifest.json"),
            ], capture_output=True, text=True, env=env_no_jobs)
            self.assertNotEqual(res_outg_ambig.returncode, 0)
            self.assertIn("ambiguous", res_outg_ambig.stderr)

            # Direct --job <job_dir>/out (with or without --run) without HG_JOBS_DIR MUST also fail with ambiguity!
            for extra_run in (["--run", outg_run_id], []):
                res_out_root_ambig = subprocess.run([
                    sys.executable, str(HERE / "release.py"), "manifest",
                    "--template", str(tpl), "--job", str(job_dir / "out"), *extra_run,
                    "--out", str(root / "pub_out_root_ambig" / "dataset-manifest.json"),
                ], capture_output=True, text=True, env=env_no_jobs)
                self.assertNotEqual(res_out_root_ambig.returncode, 0)
                self.assertIn("ambiguous", res_out_root_ambig.stderr)

            # When HG_JOBS_DIR explicitly points at job_dir's parent (center _jobs/<id>/out layout), both direct
            # --job <id>/out/take and --job <id>/out --run <rid> succeed with paths relative to <id>/out.
            pub_center_out = root / "pub_center_out" / "dataset-manifest.json"
            res_center_out = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out_group_dir), "--out", str(pub_center_out),
            ], capture_output=True, text=True, env={**os.environ, "HG_JOBS_DIR": str(root)})
            self.assertEqual(res_center_out.returncode, 0, res_center_out.stderr)
            center_out_doc = json.loads(pub_center_out.read_text(encoding="utf-8"))
            for fr in center_out_doc["frames"]:
                for item in fr["tiers"]["32x16"].values():
                    self.assertTrue(item["path"].startswith(f"job:{job_dir.name}:take/replay/"), item["path"])

            pub_center_out_root = root / "pub_center_out_root" / "dataset-manifest.json"
            res_center_out_root = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir / "out"), "--run", outg_run_id,
                "--out", str(pub_center_out_root),
            ], capture_output=True, text=True, env={**os.environ, "HG_JOBS_DIR": str(root)})
            self.assertEqual(res_center_out_root.returncode, 0, res_center_out_root.stderr)
            center_out_root_doc = json.loads(pub_center_out_root.read_text(encoding="utf-8"))
            self.assertEqual(len(center_out_root_doc["frames"]), 2)
            for fr in center_out_root_doc["frames"]:
                for item in fr["tiers"]["32x16"].values():
                    self.assertTrue(item["path"].startswith(f"job:{job_dir.name}:take/replay/"), item["path"])

            # Finding 2 (center layout consistency across cwd and path forms when HG_JOBS_DIR=<root>):
            # bare --job <id> from outside, bare --job <id> from cwd=HG_JOBS_DIR, and absolute --job <HG_JOBS_DIR>/<id>
            # MUST ALL produce identical job:<id>:take/replay/... paths readable from <HG_JOBS_DIR>/<id>/out!
            other_cwd = root / "outside_cwd"
            other_cwd.mkdir()
            center_env = {**os.environ, "HG_JOBS_DIR": str(root)}
            for case_name, job_arg, run_cwd in (
                ("bare_outside", job_dir.name, other_cwd),
                ("bare_inside_jobs_dir", job_dir.name, root),
                ("abs_job_dir", str(job_dir), other_cwd),
            ):
                pub_c = root / f"pub_center_{case_name}" / "dataset-manifest.json"
                res_c = subprocess.run([
                    sys.executable, str(HERE / "release.py"), "manifest",
                    "--template", str(tpl), "--job", job_arg, "--run", outg_run_id,
                    "--out", str(pub_c),
                ], cwd=str(run_cwd), capture_output=True, text=True, env=center_env)
                self.assertEqual(res_c.returncode, 0, f"{case_name}: {res_c.stderr}")
                c_doc = json.loads(pub_c.read_text(encoding="utf-8"))
                self.assertEqual(len(c_doc["frames"]), 2, case_name)
                refs_checked = 0
                for fr in c_doc["frames"]:
                    fnum = fr["frame"]
                    for chan, item in fr["tiers"]["32x16"].items():
                        self.assertTrue(
                            item["path"].startswith(f"job:{job_dir.name}:take/replay/"),
                            f"{case_name}: {item['path']}",
                        )
                        rel = item["path"].split(":", 2)[2]
                        actual_file = job_dir / "out" / rel
                        self.assertTrue(actual_file.is_file(), f"{case_name}: missing {actual_file}")
                        exp_sha = sha_outg[(fnum, f"f{fnum:010d}_replay_{chan_to_tag[chan]}_32x16.raw")]
                        self.assertEqual(item["sha256"], exp_sha)
                        self.assertEqual(hashlib.sha256(actual_file.read_bytes()).hexdigest(), exp_sha)
                        refs_checked += 1
                self.assertEqual(refs_checked, 8, case_name)

            # Downloaded copy OUTSIDE HG_JOBS_DIR (even when HG_JOBS_DIR points elsewhere) MUST preserve its own root
            dl_env = {**os.environ, "HG_JOBS_DIR": str(other_cwd)}
            pub_dl_outside = root / "pub_dl_outside" / "dataset-manifest.json"
            res_dl_outside = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir), "--run", outg_run_id,
                "--out", str(pub_dl_outside),
            ], cwd=str(other_cwd), capture_output=True, text=True, env=dl_env)
            self.assertEqual(res_dl_outside.returncode, 0, res_dl_outside.stderr)
            for fr in json.loads(pub_dl_outside.read_text(encoding="utf-8"))["frames"]:
                for item in fr["tiers"]["32x16"].values():
                    self.assertTrue(item["path"].startswith(f"job:{job_dir.name}:out/take/replay/"), item["path"])

            # Finding 2 (ordinary job-level report.json in job_dir MUST NOT break --job <job_dir> --run <id>):
            (job_dir / "report.json").write_text(
                json.dumps({"status": "complete", "steps": ["capture", "qc"]}),
                encoding="utf-8",
            )
            pub_jobrep = root / "pub_with_job_report" / "dataset-manifest.json"
            res_jobrep = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir), "--run", run1_id, "--out", str(pub_jobrep),
            ], capture_output=True, text=True)
            self.assertEqual(res_jobrep.returncode, 0, res_jobrep.stderr)
            jobrep_doc = json.loads(pub_jobrep.read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in jobrep_doc["frames"]], [40, 41])
            for fr in jobrep_doc["frames"]:
                for item in fr["tiers"]["32x16"].values():
                    self.assertTrue(item["path"].startswith(f"job:{job_dir.name}:take/replay/"), item["path"])

            # Finding 3 (resuming pre-existing hidden run dir .captures/take MUST fail before mutating files or touching device):
            hid_owner_before = (manual_hidden / capture_run.OWNERSHIP_FILE).read_bytes()
            hid_man_before = (manual_hidden / capture_run.MANIFEST_FILE).read_bytes()
            hid_rep_before = (manual_hidden / "report.json").read_bytes()
            err_hid_res = io.StringIO()
            argv_hid_res = [
                "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                "--heights", "16", "--batch", "2", "--batch-gap", "0", "--settle", "0",
                "--move", "none", "--scene", "嵌套目录_res-r1",
                "--resume", str(manual_hidden),
            ]
            with mock.patch.object(sys, "argv", argv_hid_res), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3", "PF_JOB_OUT": str(job_dir)}, clear=False), \
                 mock.patch.object(gi_replay.ab, "Dev", side_effect=AssertionError("device must not be accessed")), \
                 mock.patch.object(sys, "stderr", err_hid_res):
                rc_hid_res = gi_replay.main()
            self.assertEqual(rc_hid_res, 1)
            self.assertIn("hidden", err_hid_res.getvalue().lower())
            self.assertEqual((manual_hidden / capture_run.OWNERSHIP_FILE).read_bytes(), hid_owner_before)
            self.assertEqual((manual_hidden / capture_run.MANIFEST_FILE).read_bytes(), hid_man_before)
            self.assertEqual((manual_hidden / "report.json").read_bytes(), hid_rep_before)
            self.assertEqual(list(manual_hidden.glob("report.resume_*.failed.json")), [])

    def test_gi_segment_pairs_capture_run_qc_and_release_manifest(self):
        import shutil
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "ff11ee22dd33"
            job_dir.mkdir()
            dev_fs = root / "dev_fs"
            dev_fs.mkdir()
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)
            chans = ("t_a0", "l_a0", "g_a3", "g_a1", "v_a0")
            segments_spec = [(40, 41), (50, 51)]
            seg_idx = [0]
            props = {}
            expected_sha = {}

            def _dev_path(p):
                return dev_fs / str(p).lstrip("/")

            class PairDev:
                def __init__(self, _s):
                    pass
                def prop(self, name):
                    return props.get(name, "")
                def shell(self, cmd):
                    if "dumpsys package" in cmd:
                        return "versionName=5.0"
                    if cmd == "wm size":
                        return "Physical size: 1216x2688"
                    if "getprop |" in cmd:
                        return ""
                    if cmd == "getprop":
                        return "\n".join(f"[{k}]: [{v}]" for k, v in props.items() if v)
                    if "dumpsys power" in cmd:
                        return "mWakefulness=Awake"
                    if cmd.startswith("pidof "):
                        return "7777" if props.get("debug.knobs.framedump") == "1" else ""
                    if "setprop " in cmd:
                        for part in cmd.split(";"):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                props[k] = v
                                if k == "debug.knobs.framedump_go" and v:
                                    f_prev, f_main = segments_spec[seg_idx[0]]
                                    seg_idx[0] += 1
                                    seg_d = _dev_path(f"{props['debug.knobs.framedump_dir']}/{v}")
                                    seg_d.mkdir(parents=True, exist_ok=True)
                                    for fnum in (f_prev, f_main):
                                        raw_names = []
                                        for ci, ch in enumerate(chans):
                                            rn = f"f{fnum:010d}_replay_{ch}_32x16.raw"
                                            if ch == "v_a0":
                                                # A2R10G10B10_UNORM zero motion vector on static background (R=512, G=512, B=0)
                                                mv_word = (512 << 20) | (512 << 10)
                                                raw_bytes = np.full((16, 32), mv_word, dtype=np.uint32).tobytes()
                                            else:
                                                raw_bytes = _make_gi_raw(32, 16, (fnum + ci) % 15 + 1)
                                            (seg_d / rn).write_bytes(raw_bytes)
                                            expected_sha[(fnum, rn)] = hashlib.sha256(raw_bytes).hexdigest()
                                            raw_names.append(rn)
                                        (seg_d / f"f{fnum:010d}.replay.json").write_text(json.dumps({
                                            "frame": fnum, "fence_ok": True, "files": raw_names,
                                            "passes": {"gbuf": True, "light": True, "tone": True, "mv": True},
                                        }), encoding="utf-8")
                                    (seg_d / "summary.json").write_text(json.dumps({
                                        "label": v, "err": "", "first_frame": f_prev, "last_frame": f_main,
                                    }), encoding="utf-8")
                                    (seg_d / "index.csv").write_text(
                                        f"frame,t_ns,dt_ns,gap_before\n{f_prev},1000,16,0\n{f_main},1016,16,0\n",
                                        encoding="utf-8",
                                    )
                    return ""
                def su(self, cmd, timeout=30):
                    if capture_run._SEG_OK_TOKEN in cmd:
                        return _fake_probe_seg(
                            cmd,
                            lambda d: [x.name for x in _dev_path(d).iterdir()] if _dev_path(d).is_dir() else None,
                        )
                    if "&& sha256sum " in cmd:
                        return _fake_sha256sum(cmd, lambda d, n: (_dev_path(d) / n).read_bytes())
                    if "test ! -e " in cmd and "echo absent" in cmd:
                        target = shlex.split(cmd.split("test ! -e ", 1)[1].split("&&", 1)[0])[0]
                        return "" if _dev_path(target).exists() else "absent"
                    if cmd.startswith("rm -rf "):
                        for t in shlex.split(cmd)[2:]:
                            shutil.rmtree(_dev_path(t), ignore_errors=True)
                        return ""
                    if cmd.startswith("ls -d "):
                        t = shlex.split(cmd)[2]
                        return t if _dev_path(t).exists() else ""
                    if cmd.startswith("ls "):
                        t = shlex.split(cmd)[1]
                        p = _dev_path(t)
                        return "\n".join(sorted(x.name for x in p.iterdir())) if p.is_dir() else ""
                    return ""

            class FakeProcPair:
                def poll(self):
                    return None
                def wait(self, timeout=None):
                    props.clear()
                    return 0

            def fake_device_sums(_serial, seg, frame, manifest=None, extra=()):
                seg_d = _dev_path(seg)
                want_m = manifest or f"f{frame}.replay.json"
                extra_set = set(extra)
                out = {}
                for p in sorted(seg_d.iterdir()):
                    if p.name.startswith(f"f{frame}_replay_") or p.name == want_m or p.name in extra_set:
                        out[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
                return out

            def fake_pull_tar(_serial, seg, members, directory, timeout):
                seg_d = _dev_path(seg)
                for tok in members.split():
                    for p in seg_d.glob(tok):
                        (Path(directory) / p.name).write_bytes(p.read_bytes())

            argv = [
                "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                "--heights", "16", "--batch", "2", "--segment-frames", "2", "--segment-pairs",
                "--batch-gap", "0", "--settle", "0", "--move", "none",
                "--scene", "成对回归", "--out", str(job_dir),
                "--qc", "--expect-tiers", "1", "--mindiff", "0", "--result-id", "gi-pair-test",
            ]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3", "PF_JOB_OUT": str(job_dir), "PF_JOB_ID": job_dir.name}, clear=False), \
                 mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(PairDev)), \
                 mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                 mock.patch.object(gi_replay.ab, "layer_absent", return_value=(True, {})), \
                 mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                 mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProcPair()), \
                 mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                 mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                 mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                 mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                 mock.patch.object(gi_replay, "navigate_between", return_value=None), \
                 mock.patch.object(gi_replay, "device_sums", side_effect=fake_device_sums), \
                 mock.patch.object(gi_replay, "pull_tar", side_effect=fake_pull_tar), \
                 mock.patch.object(gi_replay.time, "sleep", return_value=None):
                rc = gi_replay.main()
            self.assertEqual(rc, 0)
            run_dir = next(job_dir.iterdir())
            verified = capture_run.load_verified_run(run_dir)
            self.assertEqual(sorted(f["frame"] for f in verified["frames"]), [40, 41, 50, 51])
            prev_map = {f["frame"]: (f["previous_of"], f["segment_first"]) for f in verified["frames"] if f["previous_of"] is not None}
            self.assertEqual(prev_map, {40: (41, True), 50: (51, True)})

            # beauty_batch QC excludes previous_of frames (keeps ONLY main frames 41 and 51)
            qc_sum = json.loads((run_dir / "batch_qc" / "qc_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(qc_sum["aggregate"]["frames_total"], 2)
            self.assertEqual(qc_sum["aggregate"]["frames_kept"], 2)
            qc_ds = json.loads((run_dir / "batch_qc" / "gi-pair-test-dataset.json").read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in qc_ds["frames"]], ["f0000000041", "f0000000051"])

            # release.py manifest publishes all 4 frames paired cleanly with previous_of / previous & verified SHA-256
            tpl = root / "pair_tpl.json"
            tpl.write_text(json.dumps({
                "labels": {"game_id": "com.miHoYo.Yuanshen"},
                "dataset": {"name": "成对发布", "version": "20261215", "purpose": "成对帧回归"},
                "limitations": ["test"],
            }), encoding="utf-8")
            pub_out = root / "pub_pair" / "dataset-manifest.json"
            res_pub = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir), "--out", str(pub_out),
            ], capture_output=True, text=True)
            self.assertEqual(res_pub.returncode, 0, res_pub.stderr)
            pub_doc = json.loads(pub_out.read_text(encoding="utf-8"))
            self.assertEqual(pub_doc["previous_frames"]["pairs"], 2)
            by_fr = {f["frame"]: f for f in pub_doc["frames"]}
            self.assertEqual(sorted(by_fr), [40, 41, 50, 51])
            self.assertEqual(by_fr[40]["previous_of"], 41)
            self.assertEqual(by_fr[41]["previous"], 40)
            self.assertEqual(by_fr[50]["previous_of"], 51)
            self.assertEqual(by_fr[51]["previous"], 50)

            # Resuming without --segment-pairs MUST be rejected by CaptureRun metadata lock
            run_id = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))["run_id"]
            err_mismatch = io.StringIO()
            argv_mm = [
                "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                "--heights", "16", "--batch", "2", "--segment-frames", "2",
                "--batch-gap", "0", "--settle", "0", "--move", "none",
                "--scene", "成对回归", "--out", str(job_dir), "--resume", run_id,
            ]
            with mock.patch.object(sys, "argv", argv_mm), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gi_replay.ab, "Dev", side_effect=AssertionError("device must not be accessed")), \
                 mock.patch.object(sys, "stderr", err_mismatch):
                self.assertEqual(gi_replay.main(), 1)
            self.assertIn("capture settings differ", err_mismatch.getvalue())

            # Finding 3: tampered previous_of=999 on primary frame 41 in capture_manifest.json MUST make
            # both load_verified_run and standalone beauty_batch.py fail closed (never silently drop frame 41).
            man_path = run_dir / capture_run.MANIFEST_FILE
            orig_man_bytes = man_path.read_bytes()
            rep_doc = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
            try:
                tampered = json.loads(orig_man_bytes.decode("utf-8"))
                for fr in tampered["frames"]:
                    if fr["frame"] == 41:
                        fr["previous_of"] = 999
                man_path.write_text(json.dumps(tampered, ensure_ascii=False, indent=2), encoding="utf-8")
                with self.assertRaises(capture_run.CaptureRunError) as ctx_prev:
                    capture_run.load_verified_run(run_dir, report=rep_doc)
                self.assertIn("previous_of", str(ctx_prev.exception))

                bad_qc_out = root / "bad_qc_tampered_prev"
                res_bad_qc = subprocess.run([
                    sys.executable, str(HERE / "beauty_batch.py"), str(run_dir / "replay"),
                    "--out", str(bad_qc_out), "--expect-tiers", "1", "--mindiff", "0",
                ], capture_output=True, text=True)
                self.assertNotEqual(res_bad_qc.returncode, 0)
                self.assertIn("previous_of", res_bad_qc.stderr)
                self.assertFalse(bad_qc_out.exists())

                # Also reject stripping previous_of from a _prev_replay.json entry
                tampered2 = json.loads(orig_man_bytes.decode("utf-8"))
                for fr in tampered2["frames"]:
                    if fr["frame"] == 40:
                        fr.pop("previous_of", None)
                man_path.write_text(json.dumps(tampered2, ensure_ascii=False, indent=2), encoding="utf-8")
                bad_qc_out2 = root / "bad_qc_missing_prev"
                res_bad_qc2 = subprocess.run([
                    sys.executable, str(HERE / "beauty_batch.py"), str(run_dir / "replay"),
                    "--out", str(bad_qc_out2), "--expect-tiers", "1", "--mindiff", "0",
                ], capture_output=True, text=True)
                self.assertNotEqual(res_bad_qc2.returncode, 0)
                self.assertIn("previous_of", res_bad_qc2.stderr)
                self.assertFalse(bad_qc_out2.exists())
            finally:
                man_path.write_bytes(orig_man_bytes)

            # Finding 2: wrong internal frame number (39 inside f0000000040.replay.json when main is 41)
            # with matching device/local bytes & SHA-256 MUST fail capture and preserve the device segment!
            job_bad_prev = root / "ee22dd33cc44"
            job_bad_prev.mkdir()
            dev_fs_bad = root / "dev_fs_bad_prev"
            dev_fs_bad.mkdir()
            seg_idx_bad = [0]
            props_bad = {}

            def _dev_path_bad(p):
                return dev_fs_bad / str(p).lstrip("/")

            class BadPrevFramePairDev:
                def __init__(self, _s):
                    pass
                def prop(self, name):
                    return props_bad.get(name, "")
                def shell(self, cmd):
                    if "dumpsys package" in cmd:
                        return "versionName=5.0"
                    if cmd == "wm size":
                        return "Physical size: 1216x2688"
                    if "getprop |" in cmd:
                        return ""
                    if cmd == "getprop":
                        return "\n".join(f"[{k}]: [{v}]" for k, v in props_bad.items() if v)
                    if "dumpsys power" in cmd:
                        return "mWakefulness=Awake"
                    if cmd.startswith("pidof "):
                        return "7777" if props_bad.get("debug.knobs.framedump") == "1" else ""
                    if "setprop " in cmd:
                        for part in cmd.split(";"):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                props_bad[k] = v
                                if k == "debug.knobs.framedump_go" and v:
                                    f_prev, f_main = segments_spec[seg_idx_bad[0]]
                                    seg_idx_bad[0] += 1
                                    seg_d = _dev_path_bad(f"{props_bad['debug.knobs.framedump_dir']}/{v}")
                                    seg_d.mkdir(parents=True, exist_ok=True)
                                    for fnum in (f_prev, f_main):
                                        raw_names = []
                                        for ci, ch in enumerate(chans):
                                            rn = f"f{fnum:010d}_replay_{ch}_32x16.raw"
                                            if ch == "v_a0":
                                                mv_word = (512 << 20) | (512 << 10)
                                                raw_bytes = np.full((16, 32), mv_word, dtype=np.uint32).tobytes()
                                            else:
                                                raw_bytes = _make_gi_raw(32, 16, (fnum + ci) % 15 + 1)
                                            (seg_d / rn).write_bytes(raw_bytes)
                                            raw_names.append(rn)
                                        # Inject wrong JSON frame number 39 inside f0000000040.replay.json
                                        json_frame = 39 if fnum == 40 else fnum
                                        (seg_d / f"f{fnum:010d}.replay.json").write_text(json.dumps({
                                            "frame": json_frame, "fence_ok": True, "files": raw_names,
                                            "passes": {"gbuf": True, "light": True, "tone": True, "mv": True},
                                        }), encoding="utf-8")
                                    (seg_d / "summary.json").write_text(json.dumps({
                                        "label": v, "err": "", "first_frame": f_prev, "last_frame": f_main,
                                    }), encoding="utf-8")
                                    (seg_d / "index.csv").write_text(
                                        f"frame,t_ns,dt_ns,gap_before\n{f_prev},1000,16,0\n{f_main},1016,16,0\n",
                                        encoding="utf-8",
                                    )
                    return ""
                def su(self, cmd, timeout=30):
                    if capture_run._SEG_OK_TOKEN in cmd:
                        return _fake_probe_seg(
                            cmd,
                            lambda d: [x.name for x in _dev_path_bad(d).iterdir()] if _dev_path_bad(d).is_dir() else None,
                        )
                    if "&& sha256sum " in cmd:
                        return _fake_sha256sum(cmd, lambda d, n: (_dev_path_bad(d) / n).read_bytes())
                    if "test ! -e " in cmd and "echo absent" in cmd:
                        target = shlex.split(cmd.split("test ! -e ", 1)[1].split("&&", 1)[0])[0]
                        return "" if _dev_path_bad(target).exists() else "absent"
                    if cmd.startswith("rm -rf "):
                        for t in shlex.split(cmd)[2:]:
                            shutil.rmtree(_dev_path_bad(t), ignore_errors=True)
                        return ""
                    if cmd.startswith("ls -d "):
                        t = shlex.split(cmd)[2]
                        return t if _dev_path_bad(t).exists() else ""
                    if cmd.startswith("ls "):
                        t = shlex.split(cmd)[1]
                        p = _dev_path_bad(t)
                        return "\n".join(sorted(x.name for x in p.iterdir())) if p.is_dir() else ""
                    return ""

            class FakeProcBadPrev:
                def poll(self):
                    return None
                def wait(self, timeout=None):
                    props_bad.clear()
                    return 0

            def fake_device_sums_bad(_serial, seg, frame, manifest=None, extra=()):
                seg_d = _dev_path_bad(seg)
                want_m = manifest or f"f{frame}.replay.json"
                extra_set = set(extra)
                out = {}
                for p in sorted(seg_d.iterdir()):
                    if p.name.startswith(f"f{frame}_replay_") or p.name == want_m or p.name in extra_set:
                        out[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
                return out

            def fake_pull_tar_bad(_serial, seg, members, directory, timeout):
                seg_d = _dev_path_bad(seg)
                for tok in members.split():
                    for p in seg_d.glob(tok):
                        (Path(directory) / p.name).write_bytes(p.read_bytes())

            argv_bad = [
                "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                "--heights", "16", "--batch", "2", "--segment-frames", "2", "--segment-pairs",
                "--batch-gap", "0", "--settle", "0", "--move", "none",
                "--scene", "前帧号不符", "--out", str(job_bad_prev),
            ]
            with mock.patch.object(sys, "argv", argv_bad), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3", "PF_JOB_OUT": str(job_bad_prev), "PF_JOB_ID": job_bad_prev.name}, clear=False), \
                 mock.patch.object(gi_replay.ab, "Dev", _wrap_fake_dev(BadPrevFramePairDev)), \
                 mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                 mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                 mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProcBadPrev()), \
                 mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                 mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                 mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                 mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                 mock.patch.object(gi_replay, "navigate_between", return_value=None), \
                 mock.patch.object(gi_replay, "device_sums", side_effect=fake_device_sums_bad), \
                 mock.patch.object(gi_replay, "pull_tar", side_effect=fake_pull_tar_bad), \
                 mock.patch.object(gi_replay.time, "sleep", return_value=None):
                rc_bad = gi_replay.main()
            self.assertEqual(rc_bad, 1)
            bad_run_dir = next(job_bad_prev.iterdir())
            bad_man = json.loads((bad_run_dir / capture_run.MANIFEST_FILE).read_text(encoding="utf-8"))
            self.assertEqual(bad_man["status"], "failed")
            self.assertNotIn(40, [f["frame"] for f in bad_man["frames"]])
            bad_rep = json.loads((bad_run_dir / "report.json").read_text(encoding="utf-8"))
            self.assertEqual([s["segment"] for s in bad_rep["preserved_device_segments"]], ["b0"])
            self.assertIn("39", bad_rep["preserved_device_segments"][0]["reason"])
            self.assertIn("40", bad_rep["preserved_device_segments"][0]["reason"])
            self.assertIn("adb -s <SERIAL> exec-out", bad_rep["repull_command"])
            # Device segment b0 and its originals MUST still exist on device (NOT deleted)!
            b0_dev_dir = _dev_path_bad(bad_rep["preserved_device_segments"][0]["device_dir"])
            self.assertTrue((b0_dev_dir / "f0000000040.replay.json").is_file())
            self.assertTrue((b0_dev_dir / "f0000000040_replay_t_a0_32x16.raw").is_file())

    def test_gi_main_restore_getprop_failure_returns_2_and_preserves_device(self):
        """Real gi_replay.ab.Dev + Answered teardown: getprop exit 1 / empty stdout MUST fail restore (rc=2)."""
        import re as _re
        import shutil
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)
            chans = ("t_a0", "l_a0", "g_a3", "g_a1", "v_a0")

            def _run_real_dev(job_hex, *, fail_teardown_getprop):
                job_dir = root / job_hex
                job_dir.mkdir()
                dev_fs = root / f"dev_fs_{job_hex}"
                dev_fs.mkdir()
                props = {}
                segments_spec = [(40, 41), (50, 51)]
                seg_idx = [0]
                in_teardown = [False]
                rm_cmds = []

                def _dp(p):
                    return dev_fs / str(p).lstrip("/")

                def _exec_remote(remote, is_su):
                    code = 0
                    out = ""
                    if is_su:
                        if capture_run._SEG_OK_TOKEN in remote:
                            out = _fake_probe_seg(
                                remote,
                                lambda d: [x.name for x in _dp(d).iterdir()] if _dp(d).is_dir() else None,
                            )
                        elif "&& sha256sum " in remote:
                            out = _fake_sha256sum(remote, lambda d, n: (_dp(d) / n).read_bytes())
                        elif "test ! -e " in remote and "echo absent" in remote:
                            target = shlex.split(remote.split("test ! -e ", 1)[1].split("&&", 1)[0])[0]
                            out = "" if _dp(target).exists() else "absent"
                        elif remote.startswith("rm -rf "):
                            rm_cmds.append(remote)
                            for t in shlex.split(remote)[2:]:
                                shutil.rmtree(_dp(t), ignore_errors=True)
                        elif remote.startswith("ls -d /data/app"):
                            out = "/data/app/x/pkg-1/lib/arm64"
                        elif remote.startswith("ls /data/app"):
                            out = "libgenshin.so"
                        elif remote.startswith("if [ -e ") and "]; then echo " in remote:
                            t = shlex.split(remote.split("if [ -e ", 1)[1].split(" ]; then", 1)[0])[0]
                            out = t if _dp(t).exists() else ""
                        elif remote.startswith("ls -d "):
                            t = shlex.split(remote)[2]
                            out = t if _dp(t).exists() else ""
                        elif remote.startswith("ls "):
                            t = shlex.split(remote)[1]
                            p = _dp(t)
                            out = "\n".join(sorted(x.name for x in p.iterdir())) if p.is_dir() else ""
                    else:
                        if "dumpsys package" in remote:
                            out = "versionName=5.0"
                        elif remote == "wm size":
                            out = "Physical size: 1216x2688"
                        elif "getprop |" in remote:
                            out = ""
                        elif remote.startswith("getprop "):
                            out = props.get(remote.split(None, 1)[1].strip(), "")
                        elif remote == "getprop":
                            if fail_teardown_getprop and in_teardown[0]:
                                return None  # Simulate adb rc=1, empty stdout (no completion marker)
                            out = "\n".join(f"[{k}]: [{v}]" for k, v in props.items() if v)
                        elif "dumpsys power" in remote:
                            out = "mWakefulness=Awake"
                        elif remote.startswith("pidof "):
                            if props.get("debug.knobs.framedump") == "1":
                                out = "7777"
                            else:
                                out, code = "", 1
                        elif "setprop " in remote:
                            for part in remote.split(";"):
                                toks = part.strip().split(None, 2)
                                if len(toks) >= 2 and toks[0] == "setprop":
                                    k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                    props[k] = v
                                    if k == "debug.knobs.framedump_go" and v:
                                        f_prev, f_main = segments_spec[seg_idx[0]]
                                        seg_idx[0] += 1
                                        seg_d = _dp(f"{props['debug.knobs.framedump_dir']}/{v}")
                                        seg_d.mkdir(parents=True, exist_ok=True)
                                        for fnum in (f_prev, f_main):
                                            raw_names = []
                                            for ci, ch in enumerate(chans):
                                                rn = f"f{fnum:010d}_replay_{ch}_32x16.raw"
                                                if ch == "v_a0":
                                                    mv_word = (512 << 20) | (512 << 10)
                                                    raw_bytes = np.full((16, 32), mv_word, dtype=np.uint32).tobytes()
                                                else:
                                                    raw_bytes = _make_gi_raw(32, 16, (fnum + ci) % 15 + 1)
                                                (seg_d / rn).write_bytes(raw_bytes)
                                                raw_names.append(rn)
                                            (seg_d / f"f{fnum:010d}.replay.json").write_text(json.dumps({
                                                "frame": fnum, "fence_ok": True, "files": raw_names,
                                                "passes": {"gbuf": True, "light": True, "tone": True, "mv": True},
                                            }), encoding="utf-8")
                                        (seg_d / "summary.json").write_text(json.dumps({
                                            "label": v, "err": "", "first_frame": f_prev, "last_frame": f_main,
                                        }), encoding="utf-8")
                                        (seg_d / "index.csv").write_text(
                                            f"frame,t_ns,dt_ns,gap_before\n{f_prev},1000,16,0\n{f_main},1016,16,0\n",
                                            encoding="utf-8",
                                        )
                    return out, code

                def fake_adb_run(cmd, **_kw):
                    # gfrc_ab.Dev.shell: "adb -s TESTSER shell <shlex.quote(remote)>"
                    # gfrc_ab.Dev.su:    "adb -s TESTSER shell su -c <shlex.quote(shlex.quote(remote))>"
                    toks = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
                    if len(toks) >= 7 and toks[3:6] == ["shell", "su", "-c"]:
                        is_su, full_remote = True, shlex.split(toks[6])[0]
                    else:
                        is_su, full_remote = False, toks[4]
                    mark_m = _re.search(r"; echo (__hgamey_done__)\$\?$", full_remote)
                    inner = full_remote[:mark_m.start()] if mark_m else full_remote
                    res = _exec_remote(inner, is_su)
                    if res is None:
                        return subprocess.CompletedProcess(cmd, 1, "", "")
                    out, code = res
                    if mark_m:
                        stdout = (out + "\n" if out else "") + f"{mark_m.group(1)}{code}\n"
                        return subprocess.CompletedProcess(cmd, 0, stdout, "")
                    return subprocess.CompletedProcess(cmd, code, out + ("\n" if out else ""), "")

                class FakeProcReal:
                    def poll(self):
                        return None
                    def wait(self, timeout=None):
                        props.clear()
                        in_teardown[0] = True
                        return 0

                def fake_device_sums_r(_serial, seg, frame, manifest=None, extra=()):
                    seg_d = _dp(seg)
                    want_m = manifest or f"f{frame}.replay.json"
                    extra_set = set(extra)
                    out = {}
                    for p in sorted(seg_d.iterdir()):
                        if p.name.startswith(f"f{frame}_replay_") or p.name == want_m or p.name in extra_set:
                            out[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
                    return out

                def fake_pull_tar_r(_serial, seg, members, directory, timeout):
                    seg_d = _dp(seg)
                    for tok in members.split():
                        for p in seg_d.glob(tok):
                            (Path(directory) / p.name).write_bytes(p.read_bytes())

                argv = [
                    "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                    "--heights", "16", "--batch", "2", "--segment-frames", "2", "--segment-pairs",
                    "--batch-gap", "0", "--settle", "0", "--move", "none",
                    "--scene", "真实Dev恢复校验", "--out", str(job_dir),
                ]
                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3", "PF_JOB_OUT": str(job_dir), "PF_JOB_ID": job_hex}, clear=False), \
                     mock.patch.object(sys.modules[gi_replay.ab.Dev.__module__].subprocess, "run", side_effect=fake_adb_run), \
                     mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                     mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                     mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                     mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProcReal()), \
                     mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                     mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                     mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                     mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                     mock.patch.object(gi_replay, "navigate_between", return_value=None), \
                     mock.patch.object(gi_replay, "device_sums", side_effect=fake_device_sums_r), \
                     mock.patch.object(gi_replay, "pull_tar", side_effect=fake_pull_tar_r), \
                     mock.patch.object(gi_replay.time, "sleep", return_value=None):
                    rc = gi_replay.main()
                run_dir = next(job_dir.iterdir())
                rep = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
                man = json.loads((run_dir / capture_run.MANIFEST_FILE).read_text(encoding="utf-8"))
                return rc, rep, man, _dp, rm_cmds

            # Failure case: teardown getprop exits 1 with empty stdout -> MUST exit 2, restore.ok=False, manifest failed, base preserved
            rc_fail, rep_fail, man_fail, dp_fail, rm_fail = _run_real_dev("aa11bb22cc33", fail_teardown_getprop=True)
            self.assertEqual(rc_fail, 2)
            self.assertFalse(rep_fail["restore"]["ok"])
            self.assertIn("getprop", rep_fail["restore"]["error"])
            self.assertTrue(any("getprop" in e for e in rep_fail.get("cleanup_errors", [])))
            self.assertEqual(man_fail["status"], "failed")
            self.assertIn("preserved_device_dir", rep_fail)
            self.assertIn("repull_command", rep_fail)
            self.assertTrue(dp_fail(rep_fail["device_base"]).is_dir())
            self.assertFalse(any(cmd.strip().endswith(rep_fail["device_base"]) for cmd in rm_fail))

            # Healthy control case via real Dev + Answered -> MUST exit 0, restore.ok=True, manifest completed, base removed
            rc_ok, rep_ok, man_ok, dp_ok, _rm_ok = _run_real_dev("bb22cc33dd44", fail_teardown_getprop=False)
            self.assertEqual(rc_ok, 0)
            self.assertTrue(rep_ok["restore"]["ok"])
            self.assertNotIn("error", rep_ok["restore"])
            self.assertEqual(man_ok["status"], "completed")
            self.assertFalse(dp_ok(rep_ok["device_base"]).exists())

    def test_gi_pair_partial_ls_cannot_promote_prev_or_delete_real_main(self):
        """Partial ls hiding frame 41 (exit 1 OR even exit 0) MUST fail closed and preserve frame 41's 5 raws."""
        import re as _re
        import shutil
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)
            chans = ("t_a0", "l_a0", "g_a3", "g_a1", "v_a0")

            def _run_case(job_hex, *, ls_fault_mode):
                """ls_fault_mode: 'exit1_partial', 'exit0_partial', or None (healthy control)."""
                job_dir = root / job_hex
                job_dir.mkdir()
                dev_fs = root / f"dev_fs_{job_hex}"
                dev_fs.mkdir()
                props = {}
                segments_spec = [(40, 41), (50, 51)]
                seg_idx = [0]
                b0_dev_path = [None]

                def _dp(p):
                    return dev_fs / str(p).lstrip("/")

                def _list_seg_names(target_dir):
                    p = _dp(target_dir)
                    if not p.is_dir():
                        return None, 1
                    names = sorted(x.name for x in p.iterdir())
                    if ls_fault_mode and b0_dev_path[0] and target_dir == b0_dev_path[0]:
                        # Omit frame 41 files so only metadata + frame 40 are visible
                        partial = [n for n in names if "0000000041" not in n]
                        return partial, (1 if ls_fault_mode == "exit1_partial" else 0)
                    return names, 0

                def _exec_remote(remote, is_su):
                    code = 0
                    out = ""
                    if is_su:
                        if capture_run._SEG_OK_TOKEN in remote:
                            seg_path = shlex.split(remote.split("&& [ -d ", 1)[1].split(" ];", 1)[0])[0]
                            names, lrc = _list_seg_names(seg_path)
                            if names is None:
                                out = capture_run._SEG_ABSENT_TOKEN
                            elif lrc != 0:
                                # Simulate `entries=$(ls -A <seg>) && ... echo _SEG_OK_TOKEN` short-circuiting on rc=1
                                out, code = "", lrc
                            else:
                                out = "\n".join([*names, capture_run._SEG_OK_TOKEN])
                        elif "&& sha256sum " in remote:
                            out = _fake_sha256sum(remote, lambda d, n: (_dp(d) / n).read_bytes())
                        elif "test ! -e " in remote and "echo absent" in remote:
                            target = shlex.split(remote.split("test ! -e ", 1)[1].split("&&", 1)[0])[0]
                            out = "" if _dp(target).exists() else "absent"
                        elif remote.startswith("rm -rf "):
                            for t in shlex.split(remote)[2:]:
                                shutil.rmtree(_dp(t), ignore_errors=True)
                        elif remote.startswith("ls -d /data/app"):
                            out = "/data/app/x/pkg-1/lib/arm64"
                        elif remote.startswith("ls /data/app"):
                            out = "libgenshin.so"
                        elif remote.startswith("if [ -e ") and "]; then echo " in remote:
                            t = shlex.split(remote.split("if [ -e ", 1)[1].split(" ]; then", 1)[0])[0]
                            out = t if _dp(t).exists() else ""
                        elif remote.startswith("ls -d "):
                            t = shlex.split(remote)[2]
                            out = t if _dp(t).exists() else ""
                        elif remote.startswith("ls "):
                            t = shlex.split(remote)[1]
                            names, lrc = _list_seg_names(t)
                            out = "\n".join(names) if names else ""
                            code = lrc
                    else:
                        if "dumpsys package" in remote:
                            out = "versionName=5.0"
                        elif remote == "wm size":
                            out = "Physical size: 1216x2688"
                        elif "getprop |" in remote:
                            out = ""
                        elif remote.startswith("getprop "):
                            out = props.get(remote.split(None, 1)[1].strip(), "")
                        elif remote == "getprop":
                            out = "\n".join(f"[{k}]: [{v}]" for k, v in props.items() if v)
                        elif "dumpsys power" in remote:
                            out = "mWakefulness=Awake"
                        elif remote.startswith("pidof "):
                            if props.get("debug.knobs.framedump") == "1":
                                out = "7777"
                            else:
                                out, code = "", 1
                        elif "setprop " in remote:
                            for part in remote.split(";"):
                                toks = part.strip().split(None, 2)
                                if len(toks) >= 2 and toks[0] == "setprop":
                                    k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                    props[k] = v
                                    if k == "debug.knobs.framedump_go" and v:
                                        f_prev, f_main = segments_spec[seg_idx[0]]
                                        seg_idx[0] += 1
                                        seg_remote = f"{props['debug.knobs.framedump_dir']}/{v}"
                                        if f_main == 41:
                                            b0_dev_path[0] = seg_remote
                                        seg_d = _dp(seg_remote)
                                        seg_d.mkdir(parents=True, exist_ok=True)
                                        for fnum in (f_prev, f_main):
                                            raw_names = []
                                            for ci, ch in enumerate(chans):
                                                rn = f"f{fnum:010d}_replay_{ch}_32x16.raw"
                                                if ch == "v_a0":
                                                    mv_word = (512 << 20) | (512 << 10)
                                                    raw_bytes = np.full((16, 32), mv_word, dtype=np.uint32).tobytes()
                                                else:
                                                    raw_bytes = _make_gi_raw(32, 16, (fnum + ci) % 15 + 1)
                                                (seg_d / rn).write_bytes(raw_bytes)
                                                raw_names.append(rn)
                                            (seg_d / f"f{fnum:010d}.replay.json").write_text(json.dumps({
                                                "frame": fnum, "fence_ok": True, "files": raw_names,
                                                "passes": {"gbuf": True, "light": True, "tone": True, "mv": True},
                                            }), encoding="utf-8")
                                        (seg_d / "summary.json").write_text(json.dumps({
                                            "label": v, "err": "", "first_frame": f_prev, "last_frame": f_main,
                                        }), encoding="utf-8")
                                        (seg_d / "index.csv").write_text(
                                            f"frame,t_ns,dt_ns,gap_before\n{f_prev},1000,16,0\n{f_main},1016,16,0\n",
                                            encoding="utf-8",
                                        )
                    return out, code

                def fake_adb_run(cmd, **_kw):
                    toks = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
                    if len(toks) >= 7 and toks[3:6] == ["shell", "su", "-c"]:
                        is_su, full_remote = True, shlex.split(toks[6])[0]
                    else:
                        is_su, full_remote = False, toks[4]
                    mark_m = _re.search(r"; echo (__hgamey_done__)\$\?$", full_remote)
                    inner = full_remote[:mark_m.start()] if mark_m else full_remote
                    out, code = _exec_remote(inner, is_su)
                    if mark_m:
                        stdout = (out + "\n" if out else "") + f"{mark_m.group(1)}{code}\n"
                        return subprocess.CompletedProcess(cmd, 0, stdout, "")
                    return subprocess.CompletedProcess(cmd, code, out + ("\n" if out else ""), "")

                class FakeProcLS:
                    def poll(self):
                        return None
                    def wait(self, timeout=None):
                        props.clear()
                        return 0

                def fake_device_sums_l(_serial, seg, frame, manifest=None, extra=()):
                    seg_d = _dp(seg)
                    want_m = manifest or f"f{frame}.replay.json"
                    extra_set = set(extra)
                    return {
                        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(seg_d.iterdir())
                        if p.name.startswith(f"f{frame}_replay_") or p.name == want_m or p.name in extra_set
                    }

                def fake_pull_tar_l(_serial, seg, members, directory, timeout):
                    seg_d = _dp(seg)
                    for tok in members.split():
                        for p in seg_d.glob(tok):
                            (Path(directory) / p.name).write_bytes(p.read_bytes())

                def fake_pull_bytes_l(_serial, remote_path, timeout=60):
                    p = _dp(remote_path)
                    return p.read_bytes() if p.is_file() else b""

                argv = [
                    "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                    "--heights", "16", "--batch", "2", "--segment-frames", "2", "--segment-pairs",
                    "--batch-gap", "0", "--settle", "0", "--move", "none",
                    "--scene", "部分ls保护", "--out", str(job_dir),
                ]
                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3", "PF_JOB_OUT": str(job_dir), "PF_JOB_ID": job_hex}, clear=False), \
                     mock.patch.object(sys.modules[gi_replay.ab.Dev.__module__].subprocess, "run", side_effect=fake_adb_run), \
                     mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                     mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                     mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                     mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProcLS()), \
                     mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                     mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                     mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                     mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                     mock.patch.object(gi_replay, "navigate_between", return_value=None), \
                     mock.patch.object(gi_replay, "device_sums", side_effect=fake_device_sums_l), \
                     mock.patch.object(gi_replay, "pull_tar", side_effect=fake_pull_tar_l), \
                     mock.patch.object(gi_replay, "pull_bytes", side_effect=fake_pull_bytes_l), \
                     mock.patch.object(gi_replay.time, "sleep", return_value=None):
                    rc = gi_replay.main()
                run_dir = next(job_dir.iterdir())
                rep = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
                man = json.loads((run_dir / capture_run.MANIFEST_FILE).read_text(encoding="utf-8"))
                return rc, job_dir, rep, man, _dp, b0_dev_path[0]

            # (a) Exact repro: ls outputs metadata + frame 40 and exits 1 -> MUST fail, NOT promote 40, preserve all 5 raws of frame 41
            rc1, _, rep1, man1, dp1, b0_1 = _run_case("1122334455aa", ls_fault_mode="exit1_partial")
            self.assertEqual(rc1, 1)
            self.assertEqual(man1["status"], "failed")
            self.assertNotIn(40, [f["frame"] for f in man1["frames"]])
            self.assertEqual([s["segment"] for s in rep1["preserved_device_segments"]], ["b0"])
            self.assertIn("adb -s <SERIAL> exec-out", rep1["repull_command"])
            b0_dir1 = dp1(b0_1)
            self.assertEqual(len(list(b0_dir1.glob("f0000000041_replay_*.raw"))), 5)
            self.assertTrue((b0_dir1 / "f0000000041.replay.json").is_file())

            # (b) Even if ls returned exit 0 with partial output hiding 41 -> verified summary.json/index.csv MUST reject 40 and preserve 41!
            rc2, _, rep2, man2, dp2, b0_2 = _run_case("2233445566bb", ls_fault_mode="exit0_partial")
            self.assertEqual(rc2, 1)
            self.assertEqual(man2["status"], "failed")
            self.assertNotIn(40, [f["frame"] for f in man2["frames"]])
            by_seg2 = {s["segment"]: s for s in rep2["preserved_device_segments"]}
            self.assertEqual(sorted(by_seg2), ["b0"])
            self.assertIn("41", by_seg2["b0"]["reason"])
            self.assertIn("adb -s <SERIAL> exec-out", rep2["repull_command"])
            b0_dir2 = dp2(b0_2)
            self.assertEqual(len(list(b0_dir2.glob("f0000000041_replay_*.raw"))), 5)
            self.assertTrue((b0_dir2 / "f0000000041.replay.json").is_file())

            # (c) Healthy control -> publishes 40<->41 and 50<->51 cleanly
            rc3, job3, rep3, man3, dp3, _ = _run_case("3344556677cc", ls_fault_mode=None)
            self.assertEqual(rc3, 0)
            self.assertEqual(man3["status"], "completed")
            self.assertEqual(sorted(f["frame"] for f in man3["frames"]), [40, 41, 50, 51])
            self.assertFalse(dp3(rep3["device_base"]).exists())
            tpl = root / "ls_ctrl_tpl.json"
            tpl.write_text(json.dumps({
                "labels": {"game_id": "com.miHoYo.Yuanshen"},
                "dataset": {"name": "成对对照", "version": "20261215", "purpose": "对照"},
                "limitations": ["test"],
            }), encoding="utf-8")
            pub3 = root / "pub_ls_ctrl" / "dataset-manifest.json"
            res3 = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job3), "--out", str(pub3),
            ], capture_output=True, text=True)
            self.assertEqual(res3.returncode, 0, res3.stderr)
            doc3 = json.loads(pub3.read_text(encoding="utf-8"))
            self.assertEqual(doc3["previous_frames"]["pairs"], 2)
            self.assertEqual(sorted(f["frame"] for f in doc3["frames"]), [40, 41, 50, 51])

    def test_dev_su_default_check_and_failure_modes(self):
        """Dev.su/shell/adb default to check=True; partial ls + exit 1, mid-transfer abort, and exit 0 missing files all fail closed."""
        import re as _re
        import shutil
        gfrc_mod = sys.modules[gi_replay.ab.Dev.__module__]

        # 1. Dev.su / Dev.shell / Dev.adb / Dev.prop MUST raise RuntimeError by default on non-zero exit (even with partial stdout)
        def _fake_partial_exit1(cmd, **_kw):
            return subprocess.CompletedProcess(cmd, 1, "f0000000040.replay.json\nsummary.json\n", "ls: I/O error")

        dev = gfrc_mod.Dev("TESTSER")
        with mock.patch.object(gfrc_mod.subprocess, "run", side_effect=_fake_partial_exit1):
            with self.assertRaises(RuntimeError):
                dev.su("ls /data/seg/b0")
            with self.assertRaises(RuntimeError):
                dev.shell("ls /data/seg/b0")
            with self.assertRaises(RuntimeError):
                dev.adb("shell ls /data/seg/b0")
            with self.assertRaises(RuntimeError):
                dev.prop("debug.vulkan.layers")
            # Explicit check=False or ok=(0, 1) opts into tolerating rc=1
            self.assertIn("summary.json", dev.su("ls /data/seg/b0", check=False))
            self.assertIn("summary.json", dev.shell("pidof pkg", ok=(0, 1)))
        with mock.patch.object(
            gfrc_mod.subprocess,
            "run",
            side_effect=lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 2, "", "bad"),
        ):
            with self.assertRaises(RuntimeError):
                dev.shell("pidof pkg", ok=(0, 1))

        # 2. capture_run.list_device_dir rejects partial+exit1, exit0+missing-sentinel, and transport errors
        mark = capture_run._CMD_DONE_MARK
        self.assertEqual(
            capture_run.list_device_dir(lambda _c: f"a.raw\nb.raw\n{mark}0\n", "/data/seg"),
            ["a.raw", "b.raw"],
        )
        with self.assertRaises(capture_run.CaptureRunError):
            capture_run.list_device_dir(lambda _c: f"a.raw\n{mark}1\n", "/data/seg")
        with self.assertRaises(capture_run.CaptureRunError):
            capture_run.list_device_dir(lambda _c: "a.raw\n", "/data/seg")
        with self.assertRaises(capture_run.CaptureRunError):
            capture_run.list_device_dir(lambda _c: (_ for _ in ()).throw(RuntimeError("adb offline")), "/data/seg")

        # 3. End-to-end gi_replay.main() via real Dev: (a) pull interrupted mid-transfer, (b) pull exits 0 missing 1 raw file
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)
            chans = ("t_a0", "l_a0", "g_a3", "g_a1", "v_a0")

            for mode, job_hex in (("mid_transfer_abort", "aa00bb11cc22"), ("exit0_missing_file", "bb11cc22dd33")):
                job_dir = root / job_hex
                job_dir.mkdir()
                dev_fs = root / f"dev_{mode}"
                dev_fs.mkdir()
                props = {}
                segments_spec = [(40, 41), (50, 51)]
                seg_idx = [0]
                b0_remote = [None]

                def _dp(p, _base=dev_fs):
                    return _base / str(p).lstrip("/")

                def _exec_remote(remote, is_su, _props=props, _b0=b0_remote, _dp_fn=_dp, _spec=segments_spec, _sidx=seg_idx):
                    code = 0
                    out = ""
                    if is_su:
                        if capture_run._SEG_OK_TOKEN in remote:
                            out = _fake_probe_seg(
                                remote,
                                lambda d: [x.name for x in _dp_fn(d).iterdir()] if _dp_fn(d).is_dir() else None,
                            )
                        elif "&& sha256sum " in remote:
                            out = _fake_sha256sum(remote, lambda d, n: (_dp_fn(d) / n).read_bytes())
                        elif "test ! -e " in remote and "echo absent" in remote:
                            target = shlex.split(remote.split("test ! -e ", 1)[1].split("&&", 1)[0])[0]
                            out, code = ("", 1) if _dp_fn(target).exists() else ("absent", 0)
                        elif remote.startswith("rm -rf "):
                            for t in shlex.split(remote)[2:]:
                                shutil.rmtree(_dp_fn(t), ignore_errors=True)
                        elif remote.startswith("ls -d /data/app"):
                            out = "/data/app/x/pkg-1/lib/arm64"
                        elif remote.startswith("ls /data/app"):
                            out = "libgenshin.so"
                        elif remote.startswith("if [ -e ") and "]; then echo " in remote:
                            t = shlex.split(remote.split("if [ -e ", 1)[1].split(" ]; then", 1)[0])[0]
                            out = t if _dp_fn(t).exists() else ""
                        elif remote.startswith("ls "):
                            t = shlex.split(remote)[1]
                            p = _dp_fn(t)
                            out = "\n".join(sorted(x.name for x in p.iterdir())) if p.is_dir() else ""
                            code = 0 if p.is_dir() else 1
                    else:
                        if "dumpsys package" in remote:
                            out = "versionName=5.0"
                        elif remote == "wm size":
                            out = "Physical size: 1216x2688"
                        elif "getprop |" in remote:
                            out, code = "", 1
                        elif remote.startswith("getprop "):
                            out = _props.get(remote.split(None, 1)[1].strip(), "")
                        elif remote == "getprop":
                            out = "\n".join(f"[{k}]: [{v}]" for k, v in _props.items() if v)
                        elif "dumpsys power" in remote:
                            out = "mWakefulness=Awake"
                        elif remote.startswith("pidof "):
                            if _props.get("debug.knobs.framedump") == "1":
                                out = "7777"
                            else:
                                out, code = "", 1
                        elif "setprop " in remote:
                            for part in remote.split(";"):
                                toks = part.strip().split(None, 2)
                                if len(toks) >= 2 and toks[0] == "setprop":
                                    k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                    _props[k] = v
                                    if k == "debug.knobs.framedump_go" and v:
                                        f_prev, f_main = _spec[_sidx[0]]
                                        _sidx[0] += 1
                                        seg_remote = f"{_props['debug.knobs.framedump_dir']}/{v}"
                                        if f_main == 41:
                                            _b0[0] = seg_remote
                                        seg_d = _dp_fn(seg_remote)
                                        seg_d.mkdir(parents=True, exist_ok=True)
                                        for fnum in (f_prev, f_main):
                                            raw_names = []
                                            for ci, ch in enumerate(chans):
                                                rn = f"f{fnum:010d}_replay_{ch}_32x16.raw"
                                                if ch == "v_a0":
                                                    raw_bytes = np.full((16, 32), (512 << 20) | (512 << 10), dtype=np.uint32).tobytes()
                                                else:
                                                    raw_bytes = _make_gi_raw(32, 16, (fnum + ci) % 15 + 1)
                                                (seg_d / rn).write_bytes(raw_bytes)
                                                raw_names.append(rn)
                                            (seg_d / f"f{fnum:010d}.replay.json").write_text(json.dumps({
                                                "frame": fnum, "fence_ok": True, "files": raw_names,
                                                "passes": {"gbuf": True, "light": True, "tone": True, "mv": True},
                                            }), encoding="utf-8")
                                        (seg_d / "summary.json").write_text(json.dumps({
                                            "label": v, "err": "", "first_frame": f_prev, "last_frame": f_main,
                                        }), encoding="utf-8")
                                        (seg_d / "index.csv").write_text(
                                            f"frame,t_ns,dt_ns,gap_before\n{f_prev},1000,16,0\n{f_main},1016,16,0\n",
                                            encoding="utf-8",
                                        )
                    return out, code

                def _fake_adb(cmd, _exec=_exec_remote, **_kw):
                    toks = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
                    if len(toks) >= 7 and toks[3:6] == ["shell", "su", "-c"]:
                        is_su, full_remote = True, shlex.split(toks[6])[0]
                    else:
                        is_su, full_remote = False, toks[4]
                    mark_m = _re.search(r"; echo (__hgamey_done__)\$\?$", full_remote)
                    inner = full_remote[:mark_m.start()] if mark_m else full_remote
                    out, code = _exec(inner, is_su)
                    if mark_m:
                        stdout = (out + "\n" if out else "") + f"{mark_m.group(1)}{code}\n"
                        return subprocess.CompletedProcess(cmd, 0, stdout, "")
                    return subprocess.CompletedProcess(cmd, code, out + ("\n" if out else ""), "")

                class _FakeProc:
                    def poll(self):
                        return None
                    def wait(self, timeout=None, _props=props):
                        _props.clear()
                        return 0

                def _faulty_pull_tar(_serial, seg, members, directory, timeout, _mode=mode, _dp_fn=_dp):
                    seg_d = _dp_fn(seg)
                    matched = []
                    for tok in members.split():
                        matched.extend(sorted(seg_d.glob(tok)))
                    if _mode == "mid_transfer_abort":
                        # Write 2 files partially then fail mid-transfer
                        for p in matched[:2]:
                            (Path(directory) / p.name).write_bytes(p.read_bytes()[:32])
                        raise RuntimeError("mid-transfer adb stream aborted")
                    # exit0_missing_file: succeed (exit 0) while silently omitting one raw file!
                    for p in matched:
                        if p.name.endswith("_replay_g_a3_32x16.raw"):
                            continue
                        (Path(directory) / p.name).write_bytes(p.read_bytes())

                argv = [
                    "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                    "--heights", "16", "--batch", "2", "--segment-frames", "2", "--segment-pairs",
                    "--batch-gap", "0", "--settle", "0", "--move", "none",
                    "--scene", f"故障_{mode}", "--out", str(job_dir),
                ]
                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3", "PF_JOB_OUT": str(job_dir), "PF_JOB_ID": job_hex}, clear=False), \
                     mock.patch.object(gfrc_mod.subprocess, "run", side_effect=_fake_adb), \
                     mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                     mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                     mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                     mock.patch.object(gi_replay.subprocess, "Popen", return_value=_FakeProc()), \
                     mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                     mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                     mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                     mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                     mock.patch.object(gi_replay, "navigate_between", return_value=None), \
                     mock.patch.object(gi_replay, "pull_tar", side_effect=_faulty_pull_tar), \
                     mock.patch.object(gi_replay.time, "sleep", return_value=None):
                    rc = gi_replay.main()
                self.assertEqual(rc, 1, mode)
                run_dir = next(job_dir.iterdir())
                man = json.loads((run_dir / capture_run.MANIFEST_FILE).read_text(encoding="utf-8"))
                rep = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
                self.assertEqual(man["status"], "failed", mode)
                self.assertEqual(sorted(s["segment"] for s in rep["preserved_device_segments"]), ["b0", "b1"], mode)
                self.assertIn("adb -s <SERIAL> exec-out", rep["repull_command"], mode)
                b0_local = _dp(b0_remote[0])
                self.assertEqual(len(list(b0_local.glob("f0000000041_replay_*.raw"))), 5, mode)
                self.assertEqual(len(list(b0_local.glob("f0000000040_replay_*.raw"))), 5, mode)

    def test_gi_pair_previous_frame_bidirectional_index_checks(self):
        """Non-adjacent gap [39,41] delivers 41 standalone + 50<->51 (15/15 refs); stray 40 outside index [41] or missing 40 in dir fails closed."""
        import re as _re
        import shutil
        gfrc_mod = sys.modules[gi_replay.ab.Dev.__module__]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"\x7fELF" + b"\x00" * 64)
            chans = ("t_a0", "l_a0", "g_a3", "g_a1", "v_a0")
            tpl = root / "bidir_tpl.json"
            tpl.write_text(json.dumps({
                "labels": {"game_id": "com.miHoYo.Yuanshen"},
                "dataset": {"name": "双向配对核对", "version": "20261215", "purpose": "双向核对"},
                "limitations": ["test"],
            }), encoding="utf-8")

            def _run_bidir(job_hex, *, b0_dir_frames, b0_idx_frames, b0_first, b0_last):
                job_dir = root / job_hex
                job_dir.mkdir()
                dev_fs = root / f"dev_{job_hex}"
                dev_fs.mkdir()
                props = {}
                seg_idx = [0]
                b0_remote = [None]

                def _dp(p):
                    return dev_fs / str(p).lstrip("/")

                def _write_frame(seg_d, fnum):
                    raw_names = []
                    for ci, ch in enumerate(chans):
                        rn = f"f{fnum:010d}_replay_{ch}_32x16.raw"
                        if ch == "v_a0":
                            raw_bytes = np.full((16, 32), (512 << 20) | (512 << 10), dtype=np.uint32).tobytes()
                        else:
                            raw_bytes = _make_gi_raw(32, 16, (fnum + ci) % 15 + 1)
                        (seg_d / rn).write_bytes(raw_bytes)
                        raw_names.append(rn)
                    (seg_d / f"f{fnum:010d}.replay.json").write_text(json.dumps({
                        "frame": fnum, "fence_ok": True, "files": raw_names,
                        "passes": {"gbuf": True, "light": True, "tone": True, "mv": True},
                    }), encoding="utf-8")

                def _exec_remote(remote, is_su):
                    code = 0
                    out = ""
                    if is_su:
                        if capture_run._SEG_OK_TOKEN in remote:
                            out = _fake_probe_seg(
                                remote,
                                lambda d: [x.name for x in _dp(d).iterdir()] if _dp(d).is_dir() else None,
                            )
                        elif "&& sha256sum " in remote:
                            out = _fake_sha256sum(remote, lambda d, n: (_dp(d) / n).read_bytes())
                        elif "test ! -e " in remote and "echo absent" in remote:
                            target = shlex.split(remote.split("test ! -e ", 1)[1].split("&&", 1)[0])[0]
                            out, code = ("", 1) if _dp(target).exists() else ("absent", 0)
                        elif remote.startswith("rm -rf "):
                            for t in shlex.split(remote)[2:]:
                                shutil.rmtree(_dp(t), ignore_errors=True)
                        elif remote.startswith("ls -d /data/app"):
                            out = "/data/app/x/pkg-1/lib/arm64"
                        elif remote.startswith("ls /data/app"):
                            out = "libgenshin.so"
                        elif remote.startswith("if [ -e ") and "]; then echo " in remote:
                            t = shlex.split(remote.split("if [ -e ", 1)[1].split(" ]; then", 1)[0])[0]
                            out = t if _dp(t).exists() else ""
                        elif remote.startswith("ls "):
                            t = shlex.split(remote)[1]
                            p = _dp(t)
                            out = "\n".join(sorted(x.name for x in p.iterdir())) if p.is_dir() else ""
                            code = 0 if p.is_dir() else 1
                    else:
                        if "dumpsys package" in remote:
                            out = "versionName=5.0"
                        elif remote == "wm size":
                            out = "Physical size: 1216x2688"
                        elif "getprop |" in remote:
                            out, code = "", 1
                        elif remote.startswith("getprop "):
                            out = props.get(remote.split(None, 1)[1].strip(), "")
                        elif remote == "getprop":
                            out = "\n".join(f"[{k}]: [{v}]" for k, v in props.items() if v)
                        elif "dumpsys power" in remote:
                            out = "mWakefulness=Awake"
                        elif remote.startswith("pidof "):
                            if props.get("debug.knobs.framedump") == "1":
                                out = "7777"
                            else:
                                out, code = "", 1
                        elif "setprop " in remote:
                            for part in remote.split(";"):
                                toks = part.strip().split(None, 2)
                                if len(toks) >= 2 and toks[0] == "setprop":
                                    k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                    props[k] = v
                                    if k == "debug.knobs.framedump_go" and v:
                                        cur = seg_idx[0]
                                        seg_idx[0] += 1
                                        seg_remote = f"{props['debug.knobs.framedump_dir']}/{v}"
                                        seg_d = _dp(seg_remote)
                                        seg_d.mkdir(parents=True, exist_ok=True)
                                        if cur == 0:
                                            b0_remote[0] = seg_remote
                                            for fn in b0_dir_frames:
                                                _write_frame(seg_d, fn)
                                            (seg_d / "summary.json").write_text(json.dumps({
                                                "label": v, "err": "", "first_frame": b0_first, "last_frame": b0_last,
                                            }), encoding="utf-8")
                                            idx_rows = "\n".join(
                                                f"{fn},{1000 + i * 16},16,0" for i, fn in enumerate(b0_idx_frames)
                                            )
                                            (seg_d / "index.csv").write_text(
                                                f"frame,t_ns,dt_ns,gap_before\n{idx_rows}\n", encoding="utf-8"
                                            )
                                        else:
                                            for fn in (50, 51):
                                                _write_frame(seg_d, fn)
                                            (seg_d / "summary.json").write_text(json.dumps({
                                                "label": v, "err": "", "first_frame": 50, "last_frame": 51,
                                            }), encoding="utf-8")
                                            (seg_d / "index.csv").write_text(
                                                "frame,t_ns,dt_ns,gap_before\n50,2000,16,0\n51,2016,16,0\n",
                                                encoding="utf-8",
                                            )
                    return out, code

                def _fake_adb(cmd, **_kw):
                    toks = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
                    if len(toks) >= 7 and toks[3:6] == ["shell", "su", "-c"]:
                        is_su, full_remote = True, shlex.split(toks[6])[0]
                    else:
                        is_su, full_remote = False, toks[4]
                    mark_m = _re.search(r"; echo (__hgamey_done__)\$\?$", full_remote)
                    inner = full_remote[:mark_m.start()] if mark_m else full_remote
                    out, code = _exec_remote(inner, is_su)
                    if mark_m:
                        stdout = (out + "\n" if out else "") + f"{mark_m.group(1)}{code}\n"
                        return subprocess.CompletedProcess(cmd, 0, stdout, "")
                    return subprocess.CompletedProcess(cmd, code, out + ("\n" if out else ""), "")

                class _FakeProc:
                    def poll(self):
                        return None
                    def wait(self, timeout=None):
                        props.clear()
                        return 0

                def _fake_sums(_serial, seg, frame, manifest=None, extra=()):
                    seg_d = _dp(seg)
                    want_m = manifest or f"f{frame}.replay.json"
                    extra_set = set(extra)
                    return {
                        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(seg_d.iterdir())
                        if p.name.startswith(f"f{frame}_replay_") or p.name == want_m or p.name in extra_set
                    }

                def _fake_pull(_serial, seg, members, directory, timeout):
                    seg_d = _dp(seg)
                    for tok in members.split():
                        for p in seg_d.glob(tok):
                            (Path(directory) / p.name).write_bytes(p.read_bytes())

                argv = [
                    "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                    "--heights", "16", "--batch", "2", "--segment-frames", "2", "--segment-pairs",
                    "--batch-gap", "0", "--settle", "0", "--move", "none",
                    "--scene", "双向配对", "--out", str(job_dir),
                ]
                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3", "PF_JOB_OUT": str(job_dir), "PF_JOB_ID": job_hex}, clear=False), \
                     mock.patch.object(gfrc_mod.subprocess, "run", side_effect=_fake_adb), \
                     mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                     mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                     mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                     mock.patch.object(gi_replay.subprocess, "Popen", return_value=_FakeProc()), \
                     mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                     mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                     mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                     mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                     mock.patch.object(gi_replay, "navigate_between", return_value=None), \
                     mock.patch.object(gi_replay, "device_sums", side_effect=_fake_sums), \
                     mock.patch.object(gi_replay, "pull_tar", side_effect=_fake_pull), \
                     mock.patch.object(gi_replay.time, "sleep", return_value=None):
                    rc = gi_replay.main()
                run_dir = next(job_dir.iterdir())
                rep = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
                man = json.loads((run_dir / capture_run.MANIFEST_FILE).read_text(encoding="utf-8"))
                return rc, job_dir, rep, man, _dp, b0_remote[0]

            # (1) Legitimate gap: dir=[39, 41], index=[39, 41], summary=39..41 (frame 40 never written)
            # MUST deliver 41 standalone + 50<->51 paired, all 15/15 files readable on publish!
            rc_gap, job_gap, rep_gap, man_gap, dp_gap, _ = _run_bidir(
                "aa1100220033", b0_dir_frames=(39, 41), b0_idx_frames=(39, 41), b0_first=39, b0_last=41,
            )
            self.assertEqual(rc_gap, 0)
            self.assertEqual(man_gap["status"], "completed")
            self.assertEqual(sorted(f["frame"] for f in man_gap["frames"]), [41, 50, 51])
            self.assertFalse(dp_gap(rep_gap["device_base"]).exists())
            pub_gap = root / "pub_gap" / "dataset-manifest.json"
            res_gap = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_gap), "--out", str(pub_gap),
            ], capture_output=True, text=True)
            self.assertEqual(res_gap.returncode, 0, res_gap.stderr)
            doc_gap = json.loads(pub_gap.read_text(encoding="utf-8"))
            self.assertEqual(doc_gap["previous_frames"]["pairs"], 1)
            by_fr_gap = {f["frame"]: f for f in doc_gap["frames"]}
            self.assertEqual(sorted(by_fr_gap), [41, 50, 51])
            self.assertNotIn("previous", by_fr_gap[41])
            self.assertEqual(by_fr_gap[50]["previous_of"], 51)
            self.assertEqual(by_fr_gap[51]["previous"], 50)
            gap_files = 0
            for fr in doc_gap["frames"]:
                for item in fr["tiers"]["32x16"].values():
                    rel = item["path"].split(":", 2)[2]
                    fp = job_gap / rel
                    self.assertTrue(fp.is_file(), item["path"])
                    self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest(), item["sha256"])
                    gap_files += 1
            self.assertEqual(gap_files, 15)

            # (2) Stray frame 40 outside index: summary=41..41, index=[41], dir=[40, 41]
            # MUST fail closed, NOT pair 40, and preserve b0 originals on device!
            rc_stray, _, rep_stray, man_stray, dp_stray, b0_stray = _run_bidir(
                "bb2200330044", b0_dir_frames=(40, 41), b0_idx_frames=(41,), b0_first=41, b0_last=41,
            )
            self.assertEqual(rc_stray, 1)
            self.assertEqual(man_stray["status"], "failed")
            self.assertNotIn(40, [f["frame"] for f in man_stray["frames"]])
            by_seg_stray = {s["segment"]: s for s in rep_stray["preserved_device_segments"]}
            self.assertIn("b0", by_seg_stray)
            self.assertIn("40", by_seg_stray["b0"]["reason"])
            self.assertIn("adb -s <SERIAL> exec-out", rep_stray["repull_command"])
            self.assertEqual(len(list(dp_stray(b0_stray).glob("f0000000041_replay_*.raw"))), 5)

            # (3) Missing frame 40 in dir while verified index=[40, 41], summary=40..41
            # MUST fail closed and preserve b0 originals on device!
            rc_miss, _, rep_miss, man_miss, dp_miss, b0_miss = _run_bidir(
                "cc3300440055", b0_dir_frames=(41,), b0_idx_frames=(40, 41), b0_first=40, b0_last=41,
            )
            self.assertEqual(rc_miss, 1)
            self.assertEqual(man_miss["status"], "failed")
            by_seg_miss = {s["segment"]: s for s in rep_miss["preserved_device_segments"]}
            self.assertIn("b0", by_seg_miss)
            self.assertIn("40", by_seg_miss["b0"]["reason"])
            self.assertEqual(len(list(dp_miss(b0_miss).glob("f0000000041_replay_*.raw"))), 5)

    def test_gi_all_modes_partial_ls_failure_preserves_originals_and_repull_path(self):
        """Lead requirement: --sessions, --human-play, single-frame/probe, and --burst must each
        fail closed, preserve device originals, and record repull path+command on partial ls
        (exit 1 with partial stdout OR exit 0 omitting files/frames)."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"FAKE_SO_ALL_MODES_LS")
            chans = ("t_a0", "l_a0", "g_a1", "g_a2")
            mark = gi_replay.Answered.MARK
            suffix = f"; echo {mark}$?"

            def _assert_preserved_failure(rc, job_dir, expected_seg, rm_list):
                self.assertEqual(rc, 1)
                self.assertEqual(rm_list, [], f"{expected_seg}: device originals were deleted!")
                run_dir = next(job_dir.iterdir())
                rep = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
                man = json.loads((run_dir / capture_run.MANIFEST_FILE).read_text(encoding="utf-8"))
                self.assertNotEqual(man["status"], "completed")
                self.assertIn("preserved_device_dir", rep)
                self.assertIn("adb -s <SERIAL> exec-out", rep.get("repull_command", ""))
                by_seg = {s["segment"]: s for s in rep.get("preserved_device_segments", [])}
                self.assertIn(expected_seg, by_seg, f"missing {expected_seg} in {by_seg}")
                self.assertTrue(by_seg[expected_seg].get("device_dir"))
                self.assertTrue(by_seg[expected_seg].get("repull_dir"))
                self.assertIn("adb -s <SERIAL> exec-out", by_seg[expected_seg].get("repull_command", ""))
                self.assertTrue(by_seg[expected_seg].get("reason"))
                return rep, man

            # ------------------------------------------------------------------
            # 1. --sessions 1: (a) ls partial + exit 1; (b) ls exit 0 omitting a raw;
            #    (c) both strict ls AND tar omit summary.json + index.csv; (d) complete control
            # ------------------------------------------------------------------
            for mode in ("exit1_partial", "exit0_missing_raw", "exit0_both_omit_meta", "ok_control"):
                job_s = root / f"sess_{mode}"
                job_s.mkdir()
                dev_root_s = root / f"dev_sess_{mode}"
                props_s, rm_s = {}, []
                seg_paths = []

                class FakeSessLsDev:
                    def __init__(self, _s):
                        pass
                    def prop(self, name):
                        return props_s.get(name, "")
                    def shell(self, cmd, timeout=30, **_kw):
                        if isinstance(cmd, str) and cmd.endswith(suffix):
                            inner = cmd[:-len(suffix)]
                            if inner.startswith("getprop "):
                                return f"{props_s.get(inner.split(None, 1)[1].strip(), '')}\n{mark}0\n"
                            out = self.shell(inner)
                            code = 1 if (inner.startswith("pidof ") and not str(out).strip()) else 0
                            return f"{out}\n{mark}{code}\n"
                        if "dumpsys package" in cmd:
                            return "versionName=5.0"
                        if "wm size" in cmd:
                            return "Physical size: 1216x2688"
                        if "dumpsys power" in cmd:
                            return "mWakefulness=Awake"
                        if cmd.startswith("pidof "):
                            return "8888" if props_s.get("debug.knobs.framedump") == "1" else ""
                        if cmd == "getprop":
                            return "\n".join(f"[{k}]: [{v}]" for k, v in props_s.items() if v)
                        if "setprop " in cmd:
                            for part in cmd.split(";"):
                                toks = part.strip().split(None, 2)
                                if len(toks) >= 2 and toks[0] == "setprop":
                                    k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                    if v:
                                        props_s[k] = v
                                    else:
                                        props_s.pop(k, None)
                                    if k == "debug.knobs.framedump_go" and v:
                                        rel_seg = f"{props_s['debug.knobs.framedump_dir']}/{v}"
                                        seg_paths.append(rel_seg)
                                        sd = dev_root_s / rel_seg.lstrip("/")
                                        sd.mkdir(parents=True, exist_ok=True)
                                        raws = []
                                        for hh in (16, 32, 64):
                                            for ch in chans:
                                                rn = f"f0000000050_replay_{ch}_{hh * 2}x{hh}.raw"
                                                (sd / rn).write_bytes(_make_gi_raw(hh * 2, hh, 50))
                                                raws.append(rn)
                                        (sd / "replay.json").write_text(
                                            json.dumps({"frame": 50, "fence_ok": True, "files": raws,
                                                        "passes": {"gbuf": True, "light": True, "tone": True}}),
                                            encoding="utf-8",
                                        )
                                        (sd / "summary.json").write_text(
                                            json.dumps({"label": v, "err": "", "first_frame": 50, "last_frame": 50}),
                                            encoding="utf-8",
                                        )
                                        (sd / "index.csv").write_text("frame,t_ns,dt_ns,gap_before\n50,1000,16,0\n", encoding="utf-8")
                        return ""
                    def su(self, cmd, timeout=30, **_kw):
                        if isinstance(cmd, str) and cmd.endswith(suffix):
                            inner = cmd[:-len(suffix)]
                            if inner.startswith("ls -d /data/app/"):
                                return f"/data/app/x/pkg-1/lib/arm64\n{mark}0\n"
                            if inner.startswith("ls /data/app/"):
                                return f"libgenshin.so\n{mark}0\n"
                            if inner.startswith("if [ -e "):
                                target = inner.split("if [ -e ", 1)[1].split(" ]; then", 1)[0].strip().strip("'\"")
                                out = target if (dev_root_s / target.lstrip("/")).exists() else ""
                                return f"{out}\n{mark}0\n"
                            if inner.startswith("ls "):
                                target = inner.split()[1].strip("'\"")
                                sd = dev_root_s / target.lstrip("/")
                                names = sorted(p.name for p in sd.iterdir()) if sd.is_dir() else []
                                if mode == "exit1_partial":
                                    return f"replay.json\n{names[0]}\n{mark}1\n"
                                if mode == "exit0_missing_raw":
                                    omitted = [n for n in names if not n.endswith("_g_a2_32x16.raw")]
                                    return "\n".join(omitted) + f"\n{mark}0\n"
                                if mode == "exit0_both_omit_meta":
                                    omitted = [n for n in names if n not in ("summary.json", "index.csv")]
                                    return "\n".join(omitted) + f"\n{mark}0\n"
                                return "\n".join(names) + f"\n{mark}0\n"
                            return f"\n{mark}0\n"
                        if "&& sha256sum " in cmd:
                            return _fake_sha256sum(cmd, lambda d, n: (dev_root_s / d.lstrip("/") / n).read_bytes())
                        if "test ! -e " in cmd and "echo absent" in cmd:
                            t = cmd.split("test ! -e ", 1)[1].split("&&", 1)[0].strip().strip("'\"")
                            return "" if (dev_root_s / t.lstrip("/")).exists() else "absent"
                        if cmd.startswith("mkdir -p "):
                            (dev_root_s / cmd.split()[-1].strip("'\"").lstrip("/")).mkdir(parents=True, exist_ok=True)
                            return ""
                        if cmd.startswith("rm -rf "):
                            rm_s.append(cmd)
                            t = cmd.split("rm -rf ", 1)[1].strip().strip("'\"")
                            p = dev_root_s / t.lstrip("/")
                            if p.exists():
                                __import__("shutil").rmtree(p)
                            return ""
                        if cmd.startswith("ls "):
                            target = cmd.split()[1].strip("'\"")
                            sd = dev_root_s / target.lstrip("/")
                            return "\n".join(sorted(p.name for p in sd.iterdir())) if sd.is_dir() else ""
                        return ""

                class FakeSessTarProc:
                    def __init__(self, cmd, **_kw):
                        self.cmd = cmd
                        self.stdout = None
                        if isinstance(cmd, list) and cmd[:1] == ["adb"]:
                            sd = dev_root_s / seg_paths[-1].lstrip("/")
                            payload = {
                                p.name: p.read_bytes()
                                for p in sd.iterdir()
                                if not (mode == "exit0_both_omit_meta" and p.name in ("summary.json", "index.csv"))
                            }
                            tf = tempfile.TemporaryFile()
                            tf.write(_make_tar_bytes(payload))
                            tf.seek(0)
                            self.stdout = tf
                    def poll(self):
                        return None
                    def kill(self):
                        pass
                    def wait(self, timeout=None):
                        if not (isinstance(self.cmd, list) and self.cmd[:1] == ["adb"]):
                            props_s.clear()
                        return 0

                def _tar_extract(cmd, *args, **kwargs):
                    if isinstance(cmd, list) and cmd[:1] == ["tar"]:
                        dest_dir = cmd[cmd.index("-C") + 1]
                        with tarfile.open(fileobj=kwargs["stdin"], mode="r:") as tf:
                            tf.extractall(dest_dir)
                        return subprocess.CompletedProcess(cmd, 0)
                    return subprocess.CompletedProcess(cmd, 0)

                class FakeMoverS:
                    def __init__(self, *_a, **_kw):
                        pass
                    def __enter__(self):
                        return self
                    def __exit__(self, *_a):
                        pass

                with mock.patch.object(sys, "argv", [
                    "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                    "--heights", "16,32,64", "--sessions", "1", "--settle", "0", "--move", "none",
                    "--scene", f"sessions_ls_{mode}", "--out", str(job_s),
                ]), \
                     mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                     mock.patch.object(gi_replay.ab, "Dev", FakeSessLsDev), \
                     mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                     mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                     mock.patch.object(gi_replay.subprocess, "Popen", side_effect=FakeSessTarProc), \
                     mock.patch.object(gi_replay.subprocess, "run", side_effect=_tar_extract), \
                     mock.patch.object(gi_replay, "Mover", FakeMoverS), \
                     mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                     mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                     mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                     mock.patch.object(gi_replay.time, "sleep", return_value=None):
                    rc_s = gi_replay.main()
                if mode == "ok_control":
                    self.assertEqual(rc_s, 0)
                    run_ok = next(job_s.iterdir())
                    man_ok = json.loads((run_ok / capture_run.MANIFEST_FILE).read_text(encoding="utf-8"))
                    self.assertEqual(man_ok["status"], "completed")
                    self.assertEqual([f["frame"] for f in man_ok["frames"]], [50])
                    self.assertTrue(any(k.endswith("s0_summary.json") for k in man_ok["files"]))
                    self.assertFalse((dev_root_s / seg_paths[-1].lstrip("/")).exists())
                else:
                    _assert_preserved_failure(rc_s, job_s, "s0", rm_s)
                    self.assertEqual(len(list((dev_root_s / seg_paths[-1].lstrip("/")).glob("*.raw"))), 12)
                    self.assertTrue((dev_root_s / seg_paths[-1].lstrip("/") / "summary.json").is_file())
                    self.assertTrue((dev_root_s / seg_paths[-1].lstrip("/") / "index.csv").is_file())

            # ------------------------------------------------------------------
            # 2. --human-play: (a) ls partial stdout + exit 1; (b) ls exit 0 omitting a raw file
            # ------------------------------------------------------------------
            for mode in ("exit1_partial", "exit0_missing_raw"):
                job_hp = root / f"hp_{mode}"
                job_hp.mkdir()
                dev_root_hp = root / f"dev_hp_{mode}"
                props_hp, rm_hp, seg_hp = {}, [], []

                class FakeHumanPlayDev:
                    def __init__(self, _s):
                        pass
                    def prop(self, name):
                        return props_hp.get(name, "")
                    def shell(self, cmd, timeout=30, **_kw):
                        if isinstance(cmd, str) and cmd.endswith(suffix):
                            inner = cmd[:-len(suffix)]
                            if inner.startswith("getprop "):
                                return f"{props_hp.get(inner.split(None, 1)[1].strip(), '')}\n{mark}0\n"
                            out = self.shell(inner)
                            code = 1 if (inner.startswith("pidof ") and not str(out).strip()) else 0
                            return f"{out}\n{mark}{code}\n"
                        if "dumpsys package" in cmd:
                            return "versionName=5.0"
                        if "wm size" in cmd:
                            return "Physical size: 1216x2688"
                        if "dumpsys power" in cmd:
                            return "mWakefulness=Awake"
                        if cmd.startswith("pidof "):
                            return "7777" if props_hp.get("debug.knobs.framedump") == "1" else ""
                        if cmd == "getprop":
                            return "\n".join(f"[{k}]: [{v}]" for k, v in props_hp.items() if v)
                        if "setprop " in cmd:
                            for part in cmd.split(";"):
                                toks = part.strip().split(None, 2)
                                if len(toks) >= 2 and toks[0] == "setprop":
                                    k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                    if v:
                                        props_hp[k] = v
                                    else:
                                        props_hp.pop(k, None)
                                    if k == "debug.knobs.framedump_go" and v:
                                        rel_seg = f"{props_hp['debug.knobs.framedump_dir']}/{v}"
                                        seg_hp.append(rel_seg)
                                        sd = dev_root_hp / rel_seg.lstrip("/")
                                        sd.mkdir(parents=True, exist_ok=True)
                                        raws = []
                                        for ch in chans:
                                            rn = f"f0000000060_replay_{ch}_32x16.raw"
                                            (sd / rn).write_bytes(_make_gi_raw(32, 16, 60))
                                            raws.append(rn)
                                        (sd / "replay.json").write_text(
                                            json.dumps({"frame": 60, "fence_ok": True, "files": raws,
                                                        "passes": {"gbuf": True, "light": True, "tone": True}}),
                                            encoding="utf-8",
                                        )
                                        (sd / "summary.json").write_text(
                                            json.dumps({"label": v, "err": "", "first_frame": 60, "last_frame": 60}),
                                            encoding="utf-8",
                                        )
                                        (sd / "index.csv").write_text("frame,t_ns,dt_ns,gap_before\n60,1000,16,0\n", encoding="utf-8")
                        return ""
                    def su(self, cmd, timeout=30, **_kw):
                        if isinstance(cmd, str) and cmd.endswith(suffix):
                            inner = cmd[:-len(suffix)]
                            if inner.startswith("ls -d /data/app/"):
                                return f"/data/app/x/pkg-1/lib/arm64\n{mark}0\n"
                            if inner.startswith("ls /data/app/"):
                                return f"libgenshin.so\n{mark}0\n"
                            if inner.startswith("if [ -e "):
                                target = inner.split("if [ -e ", 1)[1].split(" ]; then", 1)[0].strip().strip("'\"")
                                out = target if (dev_root_hp / target.lstrip("/")).exists() else ""
                                return f"{out}\n{mark}0\n"
                            if inner.startswith("ls "):
                                target = inner.split()[1].strip("'\"")
                                sd = dev_root_hp / target.lstrip("/")
                                names = sorted(p.name for p in sd.iterdir()) if sd.is_dir() else []
                                if mode == "exit1_partial":
                                    return f"replay.json\nsummary.json\n{mark}1\n"
                                omitted = [n for n in names if not n.endswith("_g_a2_32x16.raw")]
                                return "\n".join(omitted) + f"\n{mark}0\n"
                            return f"\n{mark}0\n"
                        if "&& sha256sum " in cmd:
                            return _fake_sha256sum(cmd, lambda d, n: (dev_root_hp / d.lstrip("/") / n).read_bytes())
                        if "test ! -e " in cmd and "echo absent" in cmd:
                            t = cmd.split("test ! -e ", 1)[1].split("&&", 1)[0].strip().strip("'\"")
                            return "" if (dev_root_hp / t.lstrip("/")).exists() else "absent"
                        if cmd.startswith("mkdir -p "):
                            (dev_root_hp / cmd.split()[-1].strip("'\"").lstrip("/")).mkdir(parents=True, exist_ok=True)
                            return ""
                        if cmd.startswith("rm -rf "):
                            rm_hp.append(cmd)
                            return ""
                        if cmd.startswith("ls "):
                            target = cmd.split()[1].strip("'\"")
                            sd = dev_root_hp / target.lstrip("/")
                            return "\n".join(sorted(p.name for p in sd.iterdir())) if sd.is_dir() else ""
                        return ""

                class FakeHpProc:
                    def poll(self):
                        return None
                    def wait(self, timeout=None):
                        props_hp.clear()
                        return 0

                with mock.patch.object(sys, "argv", [
                    "gi_replay.py", "TESTSER", "--so", str(fake_so),
                    "--human-play", "--play-seconds", "1", "--interval", "0.5",
                    "--heights", "16", "--settle", "0", "--scene", f"hp_ls_{mode}", "--out", str(job_hp),
                ]), \
                     mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                     mock.patch.object(gi_replay.ab, "Dev", FakeHumanPlayDev), \
                     mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                     mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                     mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                     mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeHpProc()), \
                     mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                     mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                     mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                     mock.patch.object(gi_replay, "pull_bytes", side_effect=lambda _s, rp, timeout=120: (dev_root_hp / rp.lstrip("/")).read_bytes()), \
                     mock.patch.object(gi_replay, "pull_replay_segment", side_effect=lambda _s, seg, _fr, d, **_kw: [
                         (Path(d) / p.name).write_bytes(p.read_bytes()) for p in (dev_root_hp / seg.lstrip("/")).iterdir()
                     ]), \
                     mock.patch.object(gi_replay.time, "sleep", return_value=None):
                    rc_hp = gi_replay.main()
                _assert_preserved_failure(rc_hp, job_hp, "play0001", rm_hp)
                self.assertEqual(len(list((dev_root_hp / seg_hp[-1].lstrip("/")).glob("*.raw"))), 4)

            # ------------------------------------------------------------------
            # 3. Single-frame & --probe: (a) ls exit 1 partial; (b) ls exit 0 missing required file
            # ------------------------------------------------------------------
            for probe_flag, mode, exp_seg in (
                (False, "exit1_partial", "replay"),
                (False, "exit0_missing_raw", "replay"),
                (True, "exit1_partial", "replay_probe"),
                (True, "exit0_missing_beauty", "replay_probe"),
            ):
                job_sp = root / f"sp_{int(probe_flag)}_{mode}"
                job_sp.mkdir()
                dev_root_sp = root / f"dev_sp_{int(probe_flag)}_{mode}"
                props_sp, rm_sp, seg_sp = {}, [], []

                class FakeSingleProbeDev:
                    def __init__(self, _s):
                        pass
                    def prop(self, name):
                        return props_sp.get(name, "")
                    def shell(self, cmd, timeout=30, **_kw):
                        if isinstance(cmd, str) and cmd.endswith(suffix):
                            inner = cmd[:-len(suffix)]
                            if inner.startswith("getprop "):
                                return f"{props_sp.get(inner.split(None, 1)[1].strip(), '')}\n{mark}0\n"
                            out = self.shell(inner)
                            code = 1 if (inner.startswith("pidof ") and not str(out).strip()) else 0
                            return f"{out}\n{mark}{code}\n"
                        if "dumpsys package" in cmd:
                            return "versionName=5.0"
                        if "wm size" in cmd:
                            return "Physical size: 1216x2688"
                        if "dumpsys power" in cmd:
                            return "mWakefulness=Awake"
                        if cmd.startswith("pidof "):
                            return "7777" if props_sp.get("debug.knobs.framedump") == "1" else ""
                        if cmd == "getprop":
                            return "\n".join(f"[{k}]: [{v}]" for k, v in props_sp.items() if v)
                        if "setprop " in cmd:
                            for part in cmd.split(";"):
                                toks = part.strip().split(None, 2)
                                if len(toks) >= 2 and toks[0] == "setprop":
                                    k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                    if v:
                                        props_sp[k] = v
                                    else:
                                        props_sp.pop(k, None)
                                    if k == "debug.knobs.framedump_go" and v:
                                        rel_seg = f"{props_sp['debug.knobs.framedump_dir']}/{v}"
                                        seg_sp.append(rel_seg)
                                        sd = dev_root_sp / rel_seg.lstrip("/")
                                        sd.mkdir(parents=True, exist_ok=True)
                                        if probe_flag:
                                            (sd / "beauty.json").write_text(
                                                json.dumps({"beauty_probe": True, "light_gbuf_hits": 10, "tone_taa_hits": 10}),
                                                encoding="utf-8",
                                            )
                                            (sd / "summary.json").write_text(
                                                json.dumps({"label": v, "err": "", "captured": 1, "first_frame": 70, "last_frame": 70}),
                                                encoding="utf-8",
                                            )
                                            (sd / "index.csv").write_text("frame,t_ns,dt_ns,gap_before\n70,1000,16,0\n", encoding="utf-8")
                                        else:
                                            raws = []
                                            for ch in chans:
                                                rn = f"f0000000070_replay_{ch}_32x16.raw"
                                                (sd / rn).write_bytes(_make_gi_raw(32, 16, 70))
                                                raws.append(rn)
                                            (sd / "replay.json").write_text(
                                                json.dumps({"frame": 70, "fence_ok": True, "files": raws,
                                                            "passes": {"gbuf": True, "light": True, "tone": True}}),
                                                encoding="utf-8",
                                            )
                                            (sd / "summary.json").write_text(
                                                json.dumps({"label": v, "err": "", "first_frame": 70, "last_frame": 70}),
                                                encoding="utf-8",
                                            )
                                            (sd / "index.csv").write_text("frame,t_ns,dt_ns,gap_before\n70,1000,16,0\n", encoding="utf-8")
                        return ""
                    def su(self, cmd, timeout=30, **_kw):
                        if capture_run._SEG_OK_TOKEN in cmd:
                            if mode == "exit1_partial":
                                # Simulate ls -A printing partial output then exiting 1 -> no _SEG_OK_TOKEN echoed
                                return "summary.json\n"
                            def _partial_list(d):
                                sd = dev_root_sp / d.lstrip("/")
                                if not sd.is_dir():
                                    return None
                                names = sorted(p.name for p in sd.iterdir())
                                if mode == "exit0_missing_raw":
                                    return [n for n in names if not n.endswith("_g_a2_32x16.raw")]
                                if mode == "exit0_missing_beauty":
                                    return [n for n in names if n != "beauty.json"]
                                return names
                            return _fake_probe_seg(cmd, _partial_list)
                        if isinstance(cmd, str) and cmd.endswith(suffix):
                            inner = cmd[:-len(suffix)]
                            if inner.startswith("ls -d /data/app/"):
                                return f"/data/app/x/pkg-1/lib/arm64\n{mark}0\n"
                            if inner.startswith("ls /data/app/"):
                                return f"libgenshin.so\n{mark}0\n"
                            if inner.startswith("if [ -e "):
                                target = inner.split("if [ -e ", 1)[1].split(" ]; then", 1)[0].strip().strip("'\"")
                                out = target if (dev_root_sp / target.lstrip("/")).exists() else ""
                                return f"{out}\n{mark}0\n"
                            return f"\n{mark}0\n"
                        if "&& sha256sum " in cmd:
                            return _fake_sha256sum(cmd, lambda d, n: (dev_root_sp / d.lstrip("/") / n).read_bytes())
                        if "test ! -e " in cmd and "echo absent" in cmd:
                            t = cmd.split("test ! -e ", 1)[1].split("&&", 1)[0].strip().strip("'\"")
                            return "" if (dev_root_sp / t.lstrip("/")).exists() else "absent"
                        if cmd.startswith("mkdir -p "):
                            (dev_root_sp / cmd.split()[-1].strip("'\"").lstrip("/")).mkdir(parents=True, exist_ok=True)
                            return ""
                        if cmd.startswith("rm -rf "):
                            rm_sp.append(cmd)
                            return ""
                        if cmd.startswith("ls "):
                            target = cmd.split()[1].strip("'\"")
                            sd = dev_root_sp / target.lstrip("/")
                            return "\n".join(sorted(p.name for p in sd.iterdir())) if sd.is_dir() else ""
                        return ""

                class FakeSpProc:
                    def poll(self):
                        return None
                    def wait(self, timeout=None):
                        props_sp.clear()
                        return 0

                argv_sp = [
                    "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                    *(["--probe"] if probe_flag else ["--heights", "16", "--batch", "1"]),
                    "--settle", "0", "--move", "none",
                    "--scene", f"sp_{int(probe_flag)}_{mode}", "--out", str(job_sp),
                ]
                with mock.patch.object(sys, "argv", argv_sp), \
                     mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                     mock.patch.object(gi_replay.ab, "Dev", FakeSingleProbeDev), \
                     mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                     mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                     mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeSpProc()), \
                     mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                     mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                     mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                     mock.patch.object(gi_replay, "pull_bytes", side_effect=lambda _s, rp, timeout=120: (dev_root_sp / rp.lstrip("/")).read_bytes()), \
                     mock.patch.object(gi_replay.time, "sleep", return_value=None):
                    rc_sp = gi_replay.main()
                _assert_preserved_failure(rc_sp, job_sp, exp_seg, rm_sp)
                self.assertTrue((dev_root_sp / seg_sp[-1].lstrip("/")).is_dir())

            # ------------------------------------------------------------------
            # 4. --burst 2: (a) ls exit 1 partial; (b) ls exit 0 omitting frame 41; (c) control succeeds
            # ------------------------------------------------------------------
            for mode in ("exit1_partial", "exit0_missing_frame", "ok_control"):
                job_bu = root / f"burst_{mode}"
                job_bu.mkdir()
                dev_root_bu = root / f"dev_burst_{mode}"
                props_bu, rm_bu, seg_bu = {}, [], []

                class FakeBurstLsDev:
                    def __init__(self, _s):
                        pass
                    def prop(self, name):
                        return props_bu.get(name, "")
                    def shell(self, cmd, timeout=30, **_kw):
                        if isinstance(cmd, str) and cmd.endswith(suffix):
                            inner = cmd[:-len(suffix)]
                            if inner.startswith("getprop "):
                                return f"{props_bu.get(inner.split(None, 1)[1].strip(), '')}\n{mark}0\n"
                            out = self.shell(inner)
                            code = 1 if (inner.startswith("pidof ") and not str(out).strip()) else 0
                            return f"{out}\n{mark}{code}\n"
                        if "dumpsys package" in cmd:
                            return "versionName=5.0"
                        if "wm size" in cmd:
                            return "Physical size: 1216x2688"
                        if "dumpsys power" in cmd:
                            return "mWakefulness=Awake"
                        if cmd.startswith("pidof "):
                            return "9999" if props_bu.get("debug.knobs.framedump") == "1" else ""
                        if cmd == "getprop":
                            return "\n".join(f"[{k}]: [{v}]" for k, v in props_bu.items() if v)
                        if "setprop " in cmd:
                            for part in cmd.split(";"):
                                toks = part.strip().split(None, 2)
                                if len(toks) >= 2 and toks[0] == "setprop":
                                    k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                    if v:
                                        props_bu[k] = v
                                    else:
                                        props_bu.pop(k, None)
                                    if k == "debug.knobs.framedump_go" and v:
                                        rel_seg = f"{props_bu['debug.knobs.framedump_dir']}/{v}"
                                        seg_bu.append(rel_seg)
                                        sd = dev_root_bu / rel_seg.lstrip("/")
                                        sd.mkdir(parents=True, exist_ok=True)
                                        rows = ["seq,frame,t_ns,dt_ns,gap_before,file,write_us"]
                                        total_bytes = 0
                                        for seq_i, fn in enumerate((40, 41)):
                                            rn = f"f{fn:010d}_replay_t_a0_2x2.raw"
                                            raw_b = bytes([0x20 + seq_i]) * 16
                                            (sd / rn).write_bytes(raw_b)
                                            total_bytes += len(raw_b)
                                            t_ns = 1000 + seq_i * 16
                                            (sd / f"f{fn:010d}.replay.json").write_text(
                                                json.dumps({"frame": fn, "fence_ok": True, "present_ns": t_ns,
                                                            "interval_ns": 16, "files": [rn]}),
                                                encoding="utf-8",
                                            )
                                            rows.append(f"{seq_i},{fn},{t_ns},16,0,f{fn:010d}.replay.json,0")
                                        (sd / "index.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
                                        (sd / "summary.json").write_text(
                                            json.dumps({"captured": 2, "first_frame": 40, "last_frame": 41,
                                                        "replay_bytes_written": total_bytes, "err": ""}),
                                            encoding="utf-8",
                                        )
                        return ""
                    def su(self, cmd, timeout=30, **_kw):
                        if isinstance(cmd, str) and cmd.endswith(suffix):
                            inner = cmd[:-len(suffix)]
                            if inner.startswith("ls -d /data/app/"):
                                return f"/data/app/x/pkg-1/lib/arm64\n{mark}0\n"
                            if inner.startswith("ls /data/app/"):
                                return f"libgenshin.so\n{mark}0\n"
                            if inner.startswith("if [ -e "):
                                target = inner.split("if [ -e ", 1)[1].split(" ]; then", 1)[0].strip().strip("'\"")
                                out = target if (dev_root_bu / target.lstrip("/")).exists() else ""
                                return f"{out}\n{mark}0\n"
                            if inner.startswith("ls "):
                                target = inner.split()[1].strip("'\"")
                                sd = dev_root_bu / target.lstrip("/")
                                names = sorted(p.name for p in sd.iterdir()) if sd.is_dir() else []
                                if mode == "exit1_partial":
                                    return f"summary.json\nf0000000040.replay.json\n{mark}1\n"
                                if mode == "exit0_missing_frame":
                                    omitted = [n for n in names if not n.startswith("f0000000041")]
                                    return "\n".join(omitted) + f"\n{mark}0\n"
                                return "\n".join(names) + f"\n{mark}0\n"
                            return f"\n{mark}0\n"
                        if "&& sha256sum " in cmd:
                            return _fake_sha256sum(cmd, lambda d, n: (dev_root_bu / d.lstrip("/") / n).read_bytes())
                        if "test ! -e " in cmd and "echo absent" in cmd:
                            t = cmd.split("test ! -e ", 1)[1].split("&&", 1)[0].strip().strip("'\"")
                            return "" if (dev_root_bu / t.lstrip("/")).exists() else "absent"
                        if cmd.startswith("mkdir -p "):
                            (dev_root_bu / cmd.split()[-1].strip("'\"").lstrip("/")).mkdir(parents=True, exist_ok=True)
                            return ""
                        if "echo files" in cmd:
                            return "files 2\nsummary.json\ndf /data 100 50 50 50%\nbattery 300"
                        if cmd.startswith("rm -rf "):
                            rm_bu.append(cmd)
                            target = cmd.split("rm -rf ", 1)[1].strip().strip("'\"")
                            p = dev_root_bu / target.lstrip("/")
                            if p.exists():
                                __import__("shutil").rmtree(p)
                            return ""
                        if " && rm -f -- " in cmd:
                            rm_bu.append(cmd)
                            before_rm, after_rm = cmd.split(" && rm -f -- ", 1)
                            seg_t = shlex.split(before_rm)[1]
                            fnames = shlex.split(after_rm.split(" && echo ", 1)[0])
                            for fn in fnames:
                                (dev_root_bu / seg_t.lstrip("/") / fn).unlink(missing_ok=True)
                            return gi_replay._RM_OK_TOKEN + "\n"
                        if cmd.startswith("rmdir "):
                            rm_bu.append(cmd)
                            t = shlex.split(cmd.split(" && echo ", 1)[0])[1]
                            p = dev_root_bu / t.lstrip("/")
                            try:
                                p.rmdir()
                            except OSError as exc:
                                return f"rmdir: {exc}\n"
                            return gi_replay._RM_OK_TOKEN + "\n"
                        if "|| rmdir " in cmd:
                            rm_bu.append(cmd)
                            t = shlex.split(cmd.split("|| rmdir ", 1)[1].split(")", 1)[0])[0]
                            p = dev_root_bu / t.lstrip("/")
                            if p.exists():
                                try:
                                    p.rmdir()
                                except OSError as exc:
                                    return f"rmdir: {exc}\n"
                            return gi_replay._RM_OK_TOKEN + "\n"
                        return ""

                class FakeBurstTarProc2:
                    def __init__(self, cmd, **_kw):
                        self.cmd = cmd
                        self.stdout = None
                        if isinstance(cmd, list) and cmd[:1] == ["adb"]:
                            sd = dev_root_bu / seg_bu[-1].lstrip("/")
                            tf = tempfile.TemporaryFile()
                            tf.write(_make_tar_bytes({p.name: p.read_bytes() for p in sd.iterdir()}))
                            tf.seek(0)
                            self.stdout = tf
                    def __enter__(self):
                        return self
                    def __exit__(self, *_a):
                        if self.stdout is not None:
                            self.stdout.close()
                        return False
                    def poll(self):
                        return None
                    def kill(self):
                        pass
                    def wait(self, timeout=None):
                        if not (isinstance(self.cmd, list) and self.cmd[:1] == ["adb"]):
                            props_bu.clear()
                        return 0

                def _burst_tar_run(cmd, *args, **kwargs):
                    if isinstance(cmd, list) and cmd[:1] == ["tar"]:
                        dest_dir = cmd[cmd.index("-C") + 1]
                        with tarfile.open(fileobj=kwargs["stdin"], mode="r:") as tf:
                            tf.extractall(dest_dir)
                        return subprocess.CompletedProcess(cmd, 0)
                    return subprocess.CompletedProcess(cmd, 0)

                with mock.patch.object(sys, "argv", [
                    "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                    "--heights", "2", "--burst", "2", "--burst-read", "tone",
                    "--burst-pan-lead", "0", "--burst-pan-s", "0.01",
                    "--scene", f"burst_ls_{mode}", "--out", str(job_bu),
                ]), \
                     mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                     mock.patch.object(gi_replay.ab, "Dev", FakeBurstLsDev), \
                     mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                     mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                     mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                     mock.patch.object(gi_replay.subprocess, "Popen", side_effect=FakeBurstTarProc2), \
                     mock.patch.object(gi_replay.subprocess, "run", side_effect=_burst_tar_run), \
                     mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                     mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                     mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                     mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                     mock.patch.object(gi_replay, "pull_bytes", side_effect=lambda _s, rp, timeout=120: (dev_root_bu / rp.lstrip("/")).read_bytes()), \
                     mock.patch.object(gi_replay.time, "sleep", return_value=None):
                    rc_bu = gi_replay.main()
                if mode == "ok_control":
                    self.assertEqual(rc_bu, 0)
                    self.assertFalse((dev_root_bu / seg_bu[-1].lstrip("/")).exists())
                else:
                    _assert_preserved_failure(rc_bu, job_bu, "burst", rm_bu)
                    self.assertEqual(len(list((dev_root_bu / seg_bu[-1].lstrip("/")).glob("*.raw"))), 2)

    def test_gi_capture_and_rd_capture_preserve_originals_on_transfer_failure(self):
        """Finding #1: gi_capture (pull_tar / pull_some / finish / outer cleanup) and rd_capture
        (pull_file / --clean) must fail closed on sender error, never delete originals, and record repull paths."""
        import gi_capture
        import rd_capture
        import types

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mark = capture_run._CMD_DONE_MARK
            suffix = f"; echo {mark}$?"

            # --- Part A: gi_capture.finish (--pull all) & gi_capture.pull_some with real tar ---
            dev_root = root / "gi_cap_dev"
            seg_remote = "/data/data/com.miHoYo.Yuanshen/files/i3dump/sc_native_1"
            seg_fs = dev_root / seg_remote.lstrip("/")
            seg_fs.mkdir(parents=True)
            (seg_fs / "session.json").write_text(json.dumps({"w": 16, "h": 8, "vk_format": 37}), encoding="utf-8")
            (seg_fs / "summary.json").write_text(json.dumps({"captured": 1, "span_s": 1.0, "bytes": 512, "write_us_max": 10}), encoding="utf-8")
            (seg_fs / "index.csv").write_text("seq,frame,t_ns,dt_ns,gap_before,file,write_us\n0,41,1000,16,0,f0000000041.raw,5\n", encoding="utf-8")
            raw41 = b"\xAB" * 512
            (seg_fs / "f0000000041.raw").write_bytes(raw41)

            rm_calls = []

            class FakeGiCapDev:
                def su(self, cmd, timeout=30, **_kw):
                    if isinstance(cmd, str) and cmd.endswith(suffix):
                        inner = cmd[:-len(suffix)]
                        if inner.startswith("ls "):
                            target = inner.split()[1].strip("'\"")
                            p = dev_root / target.lstrip("/")
                            return "\n".join(sorted(x.name for x in p.iterdir())) + f"\n{mark}0\n"
                        return f"\n{mark}0\n"
                    if "&& sha256sum " in cmd:
                        return _fake_sha256sum(cmd, lambda d, n: (dev_root / d.lstrip("/") / n).read_bytes())
                    if cmd.startswith("rm -rf "):
                        rm_calls.append(cmd)
                        target = cmd.split("rm -rf ", 1)[1].strip().strip("'\"")
                        p = dev_root / target.lstrip("/")
                        if p.exists():
                            __import__("shutil").rmtree(p)
                        return ""
                    return ""

            class FakeSenderTarProc:
                def __init__(self, payload_dict, rc):
                    tf = tempfile.TemporaryFile()
                    tf.write(_make_tar_bytes(payload_dict))
                    tf.seek(0)
                    self.stdout = tf
                    self._rc = rc
                    self.returncode = None
                def poll(self):
                    return self.returncode
                def wait(self, timeout=None):
                    self.returncode = self._rc
                    return self._rc
                def kill(self):
                    self.returncode = -9

            meta_only = {n: (seg_fs / n).read_bytes() for n in ("session.json", "summary.json", "index.csv")}
            full_payload = {p.name: p.read_bytes() for p in seg_fs.iterdir()}

            orig_popen = subprocess.Popen

            def _adb_or_real_popen(payload_dict, rc):
                def _side_effect(cmd, *a, **kw):
                    if isinstance(cmd, list) and cmd[:1] == ["adb"]:
                        return FakeSenderTarProc(payload_dict, rc)
                    return orig_popen(cmd, *a, **kw)
                return _side_effect

            # 1) pull_some: sender exits 1 while real local tar exits 0 -> MUST return False
            some_bad_dir = root / "some_bad"
            with mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gi_capture.subprocess, "Popen", side_effect=_adb_or_real_popen(meta_only, 1)):
                self.assertFalse(gi_capture.pull_some("SER", seg_remote, str(some_bad_dir), ["session.json", "summary.json"]))
            # Control: pull_some sender exits 0 -> True
            some_ok_dir = root / "some_ok"
            with mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gi_capture.subprocess, "Popen", side_effect=_adb_or_real_popen(meta_only, 0)):
                self.assertTrue(gi_capture.pull_some("SER", seg_remote, str(some_ok_dir), ["session.json", "summary.json"]))

            # 2) finish(--pull all): sender emits metadata only & exits 1, local tar exits 0
            #    -> MUST raise, pull_ok=False, NOT delete seg, keep frame 41 raw on device, record repull path
            sg_bad = {"label": "sc_native_1", "finished": True}
            a_all = types.SimpleNamespace(serial="SER", pull="all", workers=1, keep_raw=True)
            with mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gi_capture.subprocess, "Popen", side_effect=_adb_or_real_popen(meta_only, 1)):
                with self.assertRaises(RuntimeError):
                    gi_capture.finish(a_all, FakeGiCapDev(), seg_remote, str(root / "fin_bad"), sg_bad, lambda _m: None, "native")
            self.assertFalse(sg_bad["pull_ok"])
            self.assertEqual(sg_bad["preserved_device_dir"], seg_remote)
            self.assertIn("adb -s <SERIAL> exec-out", sg_bad["repull_command"])
            self.assertEqual(rm_calls, [])
            self.assertEqual((seg_fs / "f0000000041.raw").read_bytes(), raw41)

            # 3) Control: finish(--pull all) with complete tar & rc=0 -> pull_ok=True, raw readable locally, seg deleted
            sg_ok = {"label": "sc_native_1", "finished": True}
            fin_ok_dir = root / "fin_ok"
            with mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gi_capture.subprocess, "Popen", side_effect=_adb_or_real_popen(full_payload, 0)), \
                 mock.patch.object(gi_capture.fd_convert, "convert_segment", return_value={"frames": 1, "complete": 1, "motion": {"ok": True}}):
                gi_capture.finish(a_all, FakeGiCapDev(), seg_remote, str(fin_ok_dir), sg_ok, lambda _m: None, "native")
            self.assertTrue(sg_ok["pull_ok"])
            self.assertEqual((fin_ok_dir / "f0000000041.raw").read_bytes(), raw41)
            self.assertFalse(seg_fs.exists())

            # 4) Outer gi_capture.main cleanup: when finish fails, outer finally MUST preserve base (no rm -rf base)
            gi_out = root / "gi_main_out"
            gi_out.mkdir()
            gi_base_dev = root / "gi_main_dev"
            rm_main = []

            class FakeGiMainDev:
                def __init__(self, _s):
                    pass
                def prop(self, name):
                    return ""
                def shell(self, cmd, timeout=30, **_kw):
                    if "dumpsys package" in cmd:
                        return "versionName=5.0"
                    if "wm size" in cmd:
                        return "Physical size: 1216x2688"
                    if "dumpsys power" in cmd:
                        return "mWakefulness=Awake"
                    if "getprop" in cmd:
                        return ""
                    if cmd.startswith("pidof "):
                        return ""
                    return ""
                def su(self, cmd, timeout=30, **_kw):
                    if isinstance(cmd, str) and cmd.endswith(suffix):
                        inner = cmd[:-len(suffix)]
                        if inner.startswith("ls "):
                            target = inner.split()[1].strip("'\"")
                            p = gi_base_dev / target.lstrip("/")
                            return "\n".join(sorted(x.name for x in p.iterdir())) + f"\n{mark}0\n"
                        return f"\n{mark}0\n"
                    if "df -k /data" in cmd:
                        return "/dev/block 1000 500 500 50% /data"
                    if "test ! -e " in cmd and "echo absent" in cmd:
                        t = cmd.split("test ! -e ", 1)[1].split("&&", 1)[0].strip().strip("'\"")
                        return "" if (gi_base_dev / t.lstrip("/")).exists() else "absent"
                    if cmd.startswith("rm -rf "):
                        rm_main.append(cmd)
                        return ""
                    if cmd.startswith("ls ") and "2>/dev/null" in cmd:
                        return "sc_native_1"
                    return ""

            class FakeGiSessProc:
                def poll(self):
                    return None
                def wait(self, timeout=None):
                    return 0

            def _fake_trigger(_dev, base, lab, _frames):
                sd = gi_base_dev / f"{base}/{lab}".lstrip("/")
                sd.mkdir(parents=True, exist_ok=True)
                (sd / "session.json").write_text(json.dumps({"w": 16, "h": 8, "vk_format": 37}), encoding="utf-8")
                (sd / "summary.json").write_text(json.dumps({"captured": 1, "span_s": 1.0}), encoding="utf-8")
                (sd / "index.csv").write_text("seq,frame,t_ns,dt_ns,gap_before,file,write_us\n0,41,1000,16,0,f0000000041.raw,5\n", encoding="utf-8")
                (sd / "f0000000041.raw").write_bytes(raw41)
                return {"finished": True, "capture_wall_s": 0.1}

            def _fake_popen_main(cmd, *a, **kw):
                if isinstance(cmd, list) and cmd[:1] == ["adb"]:
                    return FakeSenderTarProc(meta_only, 1)
                if isinstance(cmd, list) and cmd[:1] == ["tar"]:
                    return orig_popen(cmd, *a, **kw)
                return FakeGiSessProc()

            class FakeMoverNull:
                def __init__(self, *_a, **_kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *_a):
                    pass

            with mock.patch.object(sys, "argv", [
                "gi_capture.py", "TESTSER", "--scene", "sc", "--att", "noui=ac24d328:0", "--tiers", "native", "--frames", "1", "--pull", "all",
            ]), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3", "PF_JOB_OUT": str(gi_out)}, clear=False), \
                 mock.patch.object(gi_capture.ab, "Dev", FakeGiMainDev), \
                 mock.patch.object(gi_capture.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(gi_capture.ab, "session_action", return_value=(0, {})), \
                 mock.patch.object(gi_capture.ab, "layer_absent", return_value=(True, {})), \
                 mock.patch.object(gi_capture.subprocess, "Popen", side_effect=_fake_popen_main), \
                 mock.patch.object(gi_capture, "enter", return_value={"ok": True}), \
                 mock.patch.object(gi_capture, "trigger", side_effect=_fake_trigger), \
                 mock.patch.object(gi_capture, "Mover", FakeMoverNull), \
                 mock.patch.object(gi_capture, "temps", return_value={}), \
                 mock.patch.object(gi_capture.gi_enter, "save_png", return_value=None), \
                 mock.patch.object(gi_capture.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                 mock.patch.object(gi_capture.time, "sleep", return_value=None):
                rc_gi = gi_capture.main()
            self.assertEqual(rc_gi, 1)
            self.assertEqual(rm_main, [], "gi_capture outer cleanup deleted base despite failed pull!")
            gi_rep = json.loads((next(gi_out.iterdir()) / "report.json").read_text(encoding="utf-8"))
            self.assertTrue(gi_rep["restore"]["ok"])
            self.assertIn("preserved_device_dir", gi_rep)
            self.assertTrue(gi_rep.get("preserved_device_segments"))
            self.assertIn("adb -s <SERIAL> exec-out", gi_rep["preserved_device_segments"][0]["repull_command"])

            # --- Part B: rd_capture.pull_file & rd_capture.main(--clean) ---
            class FakeCatProc:
                def __init__(self, data, rc):
                    self.stdout = io.BytesIO(data)
                    self._rc = rc
                    self.returncode = None
                def poll(self):
                    return self.returncode
                def wait(self, timeout=None):
                    self.returncode = self._rc
                    return self._rc
                def kill(self):
                    self.returncode = -9

            # 1) pull_file: adb writes 4 bytes then exits 1 -> MUST raise & remove partial file
            trunc_dst = root / "trunc.rdc"
            with mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(rd_capture.subprocess, "Popen", return_value=FakeCatProc(b"ABCD", 1)):
                with self.assertRaises(RuntimeError):
                    rd_capture.pull_file("SER", "/data/local/tmp/rd/cap0.rdc", str(trunc_dst))
            self.assertFalse(trunc_dst.exists())
            self.assertEqual(list(root.glob("trunc.rdc*")), [])

            # 2) rd_capture.main(--clean): pull_file fails (4 bytes + exit 1) -> MUST preserve RD & game original!
            rd_tool = root / "rdtool"
            rd_lib = root / "libVkLayer_GLES_RenderDoc.so"
            rd_tool.write_bytes(b"TOOL")
            rd_lib.write_bytes(b"LIB")
            rdc_bytes = b"FULL_RDC_CONTENT_1234567890"
            rdc_sha = hashlib.sha256(rdc_bytes).hexdigest()
            info_bytes = json.dumps({"frame": 1}).encode("utf-8")
            info_sha = hashlib.sha256(info_bytes).hexdigest()
            passes_bytes = b'[{"pass":0}]\n'
            passes_sha = hashlib.sha256(passes_bytes).hexdigest()
            preserved_rd_dir_from_fail = None

            for rdc_fail in (True, False):
                rd_out = root / f"rd_out_{int(rdc_fail)}"
                rd_out.mkdir()
                rd_rm = []
                game_up = {"v": False}

                class FakeRdDev:
                    def __init__(self, _s):
                        pass
                    def prop(self, name):
                        return ""
                    def shell(self, cmd, timeout=30, **_kw):
                        if "am force-stop" in cmd:
                            game_up["v"] = False
                            return ""
                        if "dumpsys package" in cmd and "legacyNativeLibraryDir" in cmd:
                            return "/data/app/pkg/lib"
                        if "dumpsys package" in cmd:
                            return "versionName=5.0"
                        if "dumpsys power" in cmd:
                            return "mWakefulness=Awake"
                        if "getprop" in cmd:
                            return ""
                        if cmd.startswith("pidof "):
                            return "4321" if game_up["v"] else ""
                        return ""
                    def su(self, cmd, timeout=30, **_kw):
                        if "grep -c " in cmd:
                            return "0" if "ls /data/app/pkg/lib/arm64" in cmd else "2"
                        if "sha256sum " in cmd and (".rdc" in cmd or "/cap0.rdc" in cmd):
                            target_tok = cmd.split()[-1].strip("'\"")
                            return f"{rdc_sha}  {target_tok}"
                        if "stat -c %s" in cmd:
                            return str(len(rdc_bytes))
                        if "find . -type f -exec sha256sum" in cmd:
                            return f"{info_sha}  ./info.json\n{passes_sha}  ./passes/passes.json\n"
                        if cmd.startswith("rm -rf /data/local/tmp/rd") or cmd.startswith("rm -f /data/user/"):
                            rd_rm.append(cmd)
                            return ""
                        return ""

                def _fake_rd_run(cmd, *args, **kwargs):
                    if isinstance(cmd, list) and cmd[:1] == ["tar"]:
                        dest_dir = cmd[cmd.index("-C") + 1]
                        with tarfile.open(fileobj=kwargs["stdin"], mode="r:") as tf:
                            tf.extractall(dest_dir)
                        return subprocess.CompletedProcess(cmd, 0)
                    if isinstance(cmd, list) and len(cmd) >= 4 and "rdtool cap" in str(cmd[-1]):
                        cap_line = json.dumps({"capture_id": 0, "frame": 1, "path": "/data/user/0/pkg/cap0.rdc"})
                        return subprocess.CompletedProcess(cmd, 0, stdout=cap_line + "\n", stderr="")
                    return subprocess.CompletedProcess(cmd, 0, stdout=b"\x89PNG", stderr=b"")

                def _fake_rd_popen(cmd, **_kw):
                    joined = " ".join(str(x) for x in cmd)
                    if "tar -C" in joined:
                        return FakeSenderTarProc({"info.json": info_bytes, "passes/passes.json": passes_bytes}, 0)
                    if "cat " in joined:
                        return FakeCatProc(b"ABCD", 1) if rdc_fail else FakeCatProc(rdc_bytes, 0)
                    return FakeCatProc(b"", 0)

                with mock.patch.object(sys, "argv", [
                    "rd_capture.py", "TESTSER", "--rdtool", str(rd_tool), "--rdlib", str(rd_lib),
                    "--frames", "1", "--settle", "0", "--clean",
                ]), \
                     mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3", "PF_JOB_OUT": str(rd_out)}, clear=False), \
                     mock.patch.object(rd_capture.ab, "Dev", FakeRdDev), \
                     mock.patch.object(rd_capture.subprocess, "run", side_effect=_fake_rd_run), \
                     mock.patch.object(rd_capture.subprocess, "Popen", side_effect=_fake_rd_popen), \
                     mock.patch.object(rd_capture.gi_enter, "enter_world", side_effect=lambda *_a, **_kw: (game_up.__setitem__("v", True) or (True, 1.0, 0))), \
                     mock.patch.object(rd_capture.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                     mock.patch.object(rd_capture.time, "sleep", return_value=None):
                    rc_rd = rd_capture.main()
                rd_run_dir = next(rd_out.iterdir())
                rd_rep = json.loads((rd_run_dir / "report.json").read_text(encoding="utf-8"))
                rd_dir_used = rd_rep["device_rd_dir"]
                self.assertTrue(rd_dir_used.startswith("/data/local/tmp/rd_"), rd_dir_used)
                self.assertTrue(rd_rep["captures"][0]["pulled"], rd_rep["captures"][0].get("pull_error"))
                if rdc_fail:
                    preserved_rd_dir_from_fail = rd_dir_used
                    self.assertEqual(rc_rd, 1)
                    self.assertFalse(any("rm -rf /data/local/tmp/rd" in c for c in rd_rm), f"deleted RD on fail: {rd_rm}")
                    self.assertFalse(any("/data/user/0/pkg/cap0.rdc" in c for c in rd_rm), f"deleted game rdc on fail: {rd_rm}")
                    self.assertEqual(rd_rep.get("preserved_device_dir"), rd_dir_used)
                    self.assertFalse(rd_rep["captures"][0]["rdc_pulled"]["ok"])
                    self.assertEqual(rd_rep["captures"][0]["preserved_rdc"], f"{rd_dir_used}/cap0.rdc")
                    self.assertIn("rdc_repull_command", rd_rep["captures"][0])
                    self.assertFalse((rd_run_dir / "cap0.rdc").exists())
                else:
                    self.assertEqual(rc_rd, 0)
                    self.assertNotEqual(rd_dir_used, preserved_rd_dir_from_fail)
                    self.assertTrue(any(c == f"rm -rf {rd_dir_used}" for c in rd_rm), rd_rm)
                    self.assertFalse(any(preserved_rd_dir_from_fail in c for c in rd_rm), f"clobbered previous failed RD dir: {rd_rm}")
                    self.assertTrue(any("/data/user/0/pkg/cap0.rdc" in c for c in rd_rm))
                    self.assertEqual((rd_run_dir / "cap0.rdc").read_bytes(), rdc_bytes)

    def test_strict_enumeration_and_answered_require_outer_adb_exit_zero(self):
        """Finding #2: real Dev.su / Dev.shell under list_device_dir and Answered._ask MUST reject
        both (remote 0 + outer adb nonzero) and (remote nonzero + outer adb 0)."""
        gfrc_mod = sys.modules[gi_replay.ab.Dev.__module__]
        mark = capture_run._CMD_DONE_MARK
        real_dev = gi_replay.ab.Dev("TESTSER")

        # (a) Remote echoes __hgamey_done__0, BUT outer adb process exits 1 -> MUST fail!
        with mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
             mock.patch.object(
                 gfrc_mod.subprocess, "run",
                 return_value=subprocess.CompletedProcess(["sh"], 1, stdout=f"summary.json\nreplay.json\n{mark}0\n", stderr="adb transport error"),
             ):
            with self.assertRaises(capture_run.CaptureRunError):
                capture_run.list_device_dir(lambda c: gi_replay._dev_su(real_dev, c, timeout=60), "/data/seg")
            with self.assertRaisesRegex(RuntimeError, "设备没回话"):
                gi_replay.Answered(real_dev).su("ls /data/seg")
            with self.assertRaisesRegex(RuntimeError, "设备没回话"):
                gi_replay.Answered(real_dev).shell("getprop")

        # (b) Remote echoes __hgamey_done__1 while outer adb exits 0 -> list_device_dir & Answered(ok=(0,)) MUST fail,
        #     while Answered.shell(..., ok=(0, 1)) succeeds!
        with mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
             mock.patch.object(
                 gfrc_mod.subprocess, "run",
                 return_value=subprocess.CompletedProcess(["sh"], 0, stdout=f"partial.raw\n{mark}1\n", stderr=""),
             ):
            with self.assertRaises(capture_run.CaptureRunError):
                capture_run.list_device_dir(lambda c: gi_replay._dev_su(real_dev, c, timeout=60), "/data/seg")
            with self.assertRaisesRegex(RuntimeError, "退出码 1"):
                gi_replay.Answered(real_dev).su("ls /data/seg")
            self.assertEqual(gi_replay.Answered(real_dev).shell("pidof pkg", ok=(0, 1)).strip(), "partial.raw")

        # (c) Healthy control: remote 0 + outer adb 0 -> succeeds
        with mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
             mock.patch.object(
                 gfrc_mod.subprocess, "run",
                 return_value=subprocess.CompletedProcess(["sh"], 0, stdout=f"summary.json\nreplay.json\n{mark}0\n", stderr=""),
             ):
            self.assertEqual(
                capture_run.list_device_dir(lambda c: gi_replay._dev_su(real_dev, c, timeout=60), "/data/seg"),
                ["summary.json", "replay.json"],
            )
            self.assertEqual(
                gi_replay.Answered(real_dev).su("ls /data/seg").strip().splitlines(),
                ["summary.json", "replay.json"],
            )

        # (d) End-to-end gi_replay.main() batch with real Dev: strict ls returns __hgamey_done__0
        #     but outer adb exits 1 -> MUST NOT delete segments/base and MUST fail closed!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"FAKE_SO_OUTER_ADB")
            job_dir = root / "dd11ee22ff33"
            job_dir.mkdir()
            dev_fs = root / "dev_outer_adb"
            props, rm_cmds, seg_dirs = {}, [], []
            chans = ("t_a0", "l_a0", "g_a1", "g_a2")

            def _dp(remote):
                return dev_fs / remote.lstrip("/")

            def _fake_gfrc_run(cmd_str, **_kw):
                toks = shlex.split(cmd_str)
                if "shell" not in toks:
                    return subprocess.CompletedProcess(toks, 0, stdout="", stderr="")
                idx = toks.index("shell")
                if len(toks) > idx + 3 and toks[idx + 1] == "su" and toks[idx + 2] == "-c":
                    is_su = True
                    inner = shlex.split(toks[idx + 3])[0]
                else:
                    is_su = False
                    inner = toks[idx + 1]
                has_mark = inner.endswith(f"; echo {mark}$?")
                body = inner[:-len(f"; echo {mark}$?")] if has_mark else inner
                if not is_su:
                    if "dumpsys package" in body:
                        out, rc = "versionName=5.0", 0
                    elif body == "wm size":
                        out, rc = "Physical size: 1216x2688", 0
                    elif "dumpsys power" in body:
                        out, rc = "mWakefulness=Awake", 0
                    elif body.startswith("getprop "):
                        out, rc = props.get(body.split(None, 1)[1].strip(), ""), 0
                    elif body == "getprop":
                        out, rc = "\n".join(f"[{k}]: [{v}]" for k, v in props.items() if v), 0
                    elif body.startswith("pidof "):
                        val = "7777" if props.get("debug.knobs.framedump") == "1" else ""
                        out, rc = val, (0 if val else 1)
                    elif "setprop " in body:
                        for part in body.split(";"):
                            pt = part.strip().split(None, 2)
                            if len(pt) >= 2 and pt[0] == "setprop":
                                k, v = pt[1], (pt[2].strip("'\"") if len(pt) >= 3 else "")
                                if v:
                                    props[k] = v
                                else:
                                    props.pop(k, None)
                                if k == "debug.knobs.framedump_go" and v:
                                    rseg = f"{props['debug.knobs.framedump_dir']}/{v}"
                                    seg_dirs.append(rseg)
                                    sd = _dp(rseg)
                                    sd.mkdir(parents=True, exist_ok=True)
                                    fnum = 40 + len(seg_dirs)
                                    raws = []
                                    for ch in chans:
                                        rn = f"f{fnum:010d}_replay_{ch}_32x16.raw"
                                        (sd / rn).write_bytes(_make_gi_raw(32, 16, fnum))
                                        raws.append(rn)
                                    (sd / "replay.json").write_text(
                                        json.dumps({"frame": fnum, "fence_ok": True, "files": raws,
                                                    "passes": {"gbuf": True, "light": True, "tone": True}}),
                                        encoding="utf-8",
                                    )
                                    (sd / "summary.json").write_text(
                                        json.dumps({"label": v, "err": "", "first_frame": fnum, "last_frame": fnum}),
                                        encoding="utf-8",
                                    )
                                    (sd / "index.csv").write_text(f"frame,t_ns,dt_ns,gap_before\n{fnum},1000,16,0\n", encoding="utf-8")
                        out, rc = "", 0
                    else:
                        out, rc = "", 0
                    if has_mark:
                        return subprocess.CompletedProcess(toks, 0, stdout=f"{out}\n{mark}{rc}\n", stderr="")
                    return subprocess.CompletedProcess(toks, rc, stdout=out, stderr="")
                # su -c ...
                if capture_run._SEG_OK_TOKEN in body:
                    out = _fake_probe_seg(body, lambda d: sorted(p.name for p in _dp(d).iterdir()) if _dp(d).is_dir() else None)
                    return subprocess.CompletedProcess(toks, 0, stdout=out, stderr="")
                if has_mark:
                    if body.startswith("ls -d /data/app/"):
                        return subprocess.CompletedProcess(toks, 0, stdout=f"/data/app/x/pkg-1/lib/arm64\n{mark}0\n", stderr="")
                    if body.startswith("ls /data/app/"):
                        return subprocess.CompletedProcess(toks, 0, stdout=f"libgenshin.so\n{mark}0\n", stderr="")
                    if body.startswith("if [ -e "):
                        t = body.split("if [ -e ", 1)[1].split(" ]; then", 1)[0].strip().strip("'\"")
                        out = t if _dp(t).exists() else ""
                        return subprocess.CompletedProcess(toks, 0, stdout=f"{out}\n{mark}0\n", stderr="")
                    if body.startswith("ls "):
                        # Inject the exact Finding #2 fault: stdout has valid listing + __hgamey_done__0,
                        # BUT outer adb process returns exit code 1!
                        t = body.split()[1].strip("'\"")
                        names = sorted(p.name for p in _dp(t).iterdir()) if _dp(t).is_dir() else []
                        return subprocess.CompletedProcess(toks, 1, stdout="\n".join(names) + f"\n{mark}0\n", stderr="adb error")
                    return subprocess.CompletedProcess(toks, 0, stdout=f"\n{mark}0\n", stderr="")
                if "test ! -e " in body and "echo absent" in body:
                    t = body.split("test ! -e ", 1)[1].split("&&", 1)[0].strip().strip("'\"")
                    return subprocess.CompletedProcess(toks, 0, stdout="" if _dp(t).exists() else "absent", stderr="")
                if body.startswith("mkdir -p "):
                    _dp(body.split()[-1].strip("'\"")).mkdir(parents=True, exist_ok=True)
                    return subprocess.CompletedProcess(toks, 0, stdout="", stderr="")
                if body.startswith("rm -rf "):
                    rm_cmds.append(body)
                    return subprocess.CompletedProcess(toks, 0, stdout="", stderr="")
                if body.startswith("ls "):
                    t = body.split()[1].strip("'\"")
                    names = sorted(p.name for p in _dp(t).iterdir()) if _dp(t).is_dir() else []
                    return subprocess.CompletedProcess(toks, 0, stdout="\n".join(names), stderr="")
                return subprocess.CompletedProcess(toks, 0, stdout="", stderr="")

            class FakeSessP:
                def poll(self):
                    return None
                def wait(self, timeout=None):
                    props.clear()
                    return 0

            with mock.patch.object(sys, "argv", [
                "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                "--heights", "16", "--batch", "2", "--batch-gap", "0", "--settle", "0",
                "--scene", "outer_adb_rc1", "--out", str(job_dir),
            ]), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gfrc_mod.subprocess, "run", side_effect=_fake_gfrc_run), \
                 mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                 mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                 mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeSessP()), \
                 mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                 mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                 mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                 mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                 mock.patch.object(gi_replay, "navigate_between", return_value=None), \
                 mock.patch.object(gi_replay, "pull_bytes", return_value=b""), \
                 mock.patch.object(gi_replay.time, "sleep", return_value=None):
                rc_outer = gi_replay.main()
            self.assertEqual(rc_outer, 1)
            self.assertEqual(rm_cmds, [], "deleted device segment when outer adb exited 1!")
            run_d = next(job_dir.iterdir())
            rep_d = json.loads((run_d / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(sorted(s["segment"] for s in rep_d["preserved_device_segments"]), ["b0", "b1"])
            for rseg in seg_dirs:
                self.assertEqual(len(list(_dp(rseg).glob("*.raw"))), 4)

    def test_human_play_rejects_empty_summary_and_preserves_device_segment(self):
        """Finding #3: --human-play MUST reject empty summary.json ({}) missing label/err/first_frame/last_frame
        and preserve device originals, while accepting complete summary.json."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"FAKE_SO_HP_SUMMARY")
            chans = ("t_a0", "l_a0", "g_a1", "g_a3")
            mark = gi_replay.Answered.MARK
            suffix = f"; echo {mark}$?"

            for empty_summary in (True, False):
                job_hp = root / f"hp_sum_{int(empty_summary)}"
                job_hp.mkdir()
                dev_root = root / f"dev_hp_sum_{int(empty_summary)}"
                props, rm_list, segs = {}, [], []

                class FakeHpSumDev:
                    def __init__(self, _s):
                        pass
                    def prop(self, name):
                        return props.get(name, "")
                    def shell(self, cmd, timeout=30, **_kw):
                        if isinstance(cmd, str) and cmd.endswith(suffix):
                            inner = cmd[:-len(suffix)]
                            if inner.startswith("getprop "):
                                return f"{props.get(inner.split(None, 1)[1].strip(), '')}\n{mark}0\n"
                            out = self.shell(inner)
                            code = 1 if (inner.startswith("pidof ") and not str(out).strip()) else 0
                            return f"{out}\n{mark}{code}\n"
                        if "dumpsys package" in cmd:
                            return "versionName=5.0"
                        if "wm size" in cmd:
                            return "Physical size: 1216x2688"
                        if "dumpsys power" in cmd:
                            return "mWakefulness=Awake"
                        if cmd.startswith("pidof "):
                            return "7777" if props.get("debug.knobs.framedump") == "1" else ""
                        if cmd == "getprop":
                            return "\n".join(f"[{k}]: [{v}]" for k, v in props.items() if v)
                        if "setprop " in cmd:
                            for part in cmd.split(";"):
                                toks = part.strip().split(None, 2)
                                if len(toks) >= 2 and toks[0] == "setprop":
                                    k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                    if v:
                                        props[k] = v
                                    else:
                                        props.pop(k, None)
                                    if k == "debug.knobs.framedump_go" and v:
                                        rseg = f"{props['debug.knobs.framedump_dir']}/{v}"
                                        segs.append(rseg)
                                        sd = dev_root / rseg.lstrip("/")
                                        sd.mkdir(parents=True, exist_ok=True)
                                        raws = []
                                        for ch in chans:
                                            rn = f"f0000000041_replay_{ch}_32x16.raw"
                                            (sd / rn).write_bytes(_make_gi_raw(32, 16, 41))
                                            raws.append(rn)
                                        (sd / "replay.json").write_text(
                                            json.dumps({"frame": 41, "fence_ok": True, "files": raws,
                                                        "passes": {"gbuf": True, "light": True, "tone": True}}),
                                            encoding="utf-8",
                                        )
                                        sum_obj = {} if empty_summary else {"label": v, "err": "", "first_frame": 41, "last_frame": 41}
                                        (sd / "summary.json").write_text(json.dumps(sum_obj), encoding="utf-8")
                                        (sd / "index.csv").write_text("frame,t_ns,dt_ns,gap_before\n41,1000,16,0\n", encoding="utf-8")
                        return ""
                    def su(self, cmd, timeout=30, **_kw):
                        if isinstance(cmd, str) and cmd.endswith(suffix):
                            inner = cmd[:-len(suffix)]
                            if inner.startswith("ls -d /data/app/"):
                                return f"/data/app/x/pkg-1/lib/arm64\n{mark}0\n"
                            if inner.startswith("ls /data/app/"):
                                return f"libgenshin.so\n{mark}0\n"
                            if inner.startswith("if [ -e "):
                                t = inner.split("if [ -e ", 1)[1].split(" ]; then", 1)[0].strip().strip("'\"")
                                out = t if (dev_root / t.lstrip("/")).exists() else ""
                                return f"{out}\n{mark}0\n"
                            if inner.startswith("ls "):
                                t = inner.split()[1].strip("'\"")
                                sd = dev_root / t.lstrip("/")
                                names = sorted(p.name for p in sd.iterdir()) if sd.is_dir() else []
                                return "\n".join(names) + f"\n{mark}0\n"
                            return f"\n{mark}0\n"
                        if "&& sha256sum " in cmd:
                            return _fake_sha256sum(cmd, lambda d, n: (dev_root / d.lstrip("/") / n).read_bytes())
                        if "test ! -e " in cmd and "echo absent" in cmd:
                            t = cmd.split("test ! -e ", 1)[1].split("&&", 1)[0].strip().strip("'\"")
                            return "" if (dev_root / t.lstrip("/")).exists() else "absent"
                        if cmd.startswith("mkdir -p "):
                            (dev_root / cmd.split()[-1].strip("'\"").lstrip("/")).mkdir(parents=True, exist_ok=True)
                            return ""
                        if cmd.startswith("rm -rf "):
                            rm_list.append(cmd)
                            t = cmd.split("rm -rf ", 1)[1].strip().strip("'\"")
                            p = dev_root / t.lstrip("/")
                            if p.exists():
                                __import__("shutil").rmtree(p)
                            return ""
                        if cmd.startswith("ls "):
                            t = cmd.split()[1].strip("'\"")
                            sd = dev_root / t.lstrip("/")
                            return "\n".join(sorted(p.name for p in sd.iterdir())) if sd.is_dir() else ""
                        return ""

                class FakeHpP:
                    def poll(self):
                        return None
                    def wait(self, timeout=None):
                        props.clear()
                        return 0

                with mock.patch.object(sys, "argv", [
                    "gi_replay.py", "TESTSER", "--so", str(fake_so),
                    "--human-play", "--play-seconds", "1", "--interval", "0.5",
                    "--heights", "16", "--settle", "0", "--scene", f"hp_sum_{int(empty_summary)}", "--out", str(job_hp),
                ]), \
                     mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                     mock.patch.object(gi_replay.ab, "Dev", FakeHpSumDev), \
                     mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                     mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                     mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                     mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeHpP()), \
                     mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                     mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                     mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                     mock.patch.object(gi_replay, "pull_bytes", side_effect=lambda _s, rp, timeout=120: (dev_root / rp.lstrip("/")).read_bytes()), \
                     mock.patch.object(gi_replay, "pull_replay_segment", side_effect=lambda _s, seg, _fr, d, **_kw: [
                         (Path(d) / p.name).write_bytes(p.read_bytes()) for p in (dev_root / seg.lstrip("/")).iterdir()
                     ]), \
                     mock.patch.object(gi_replay.time, "sleep", return_value=None):
                    rc_hp = gi_replay.main()
                run_d = next(job_hp.iterdir())
                rep = json.loads((run_d / "report.json").read_text(encoding="utf-8"))
                man = json.loads((run_d / capture_run.MANIFEST_FILE).read_text(encoding="utf-8"))
                if empty_summary:
                    self.assertEqual(rc_hp, 1)
                    self.assertEqual(rm_list, [], "empty summary.json caused device segment deletion!")
                    self.assertNotEqual(man["status"], "completed")
                    self.assertEqual([s["segment"] for s in rep["preserved_device_segments"]], ["play0001"])
                    self.assertIn("summary.json missing required", rep["preserved_device_segments"][0]["reason"])
                    self.assertEqual(len(list((dev_root / segs[-1].lstrip("/")).glob("*.raw"))), 4)
                else:
                    self.assertEqual(rc_hp, 0)
                    self.assertEqual(man["status"], "completed")
                    self.assertEqual([f["frame"] for f in man["frames"]], [41])
                    self.assertFalse((dev_root / segs[-1].lstrip("/")).exists())

    def test_gi_burst_missing_requested_channel_preserves_device_and_matches_release(self):
        """Finding #4: --burst 1 --burst-read tone,mv with device producing only tone MUST fail,
        preserve device originals, and NOT mark completed; control with --burst-read tone passes and publishes."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"FAKE_SO_BURST_CH")
            mark = gi_replay.Answered.MARK
            suffix = f"; echo {mark}$?"

            tpl = root / "tpl.json"
            tpl.write_text(json.dumps({
                "result_id": "gi-burst-ch-test",
                "title": "原神连拍通道校验测试",
                "labels": {"game_id": "com.miHoYo.Yuanshen"},
                "dataset": {"name": "原神连拍测试", "version": "20261215", "purpose": "通道校验回归"},
                "limitations": ["test"],
            }), encoding="utf-8")

            for burst_read, expect_ok in (("tone,mv", False), ("tone", True)):
                job_id = "aa11cc22dd33" if not expect_ok else "bb22dd33ee44"
                job_bu = root / job_id
                job_bu.mkdir()
                dev_root = root / f"dev_bu_{int(expect_ok)}"
                props, rm_list, segs = {}, [], []

                class FakeBurstChDev:
                    def __init__(self, _s):
                        pass
                    def prop(self, name):
                        return props.get(name, "")
                    def shell(self, cmd, timeout=30, **_kw):
                        if isinstance(cmd, str) and cmd.endswith(suffix):
                            inner = cmd[:-len(suffix)]
                            if inner.startswith("getprop "):
                                return f"{props.get(inner.split(None, 1)[1].strip(), '')}\n{mark}0\n"
                            out = self.shell(inner)
                            code = 1 if (inner.startswith("pidof ") and not str(out).strip()) else 0
                            return f"{out}\n{mark}{code}\n"
                        if "dumpsys package" in cmd:
                            return "versionName=5.0"
                        if "wm size" in cmd:
                            return "Physical size: 1216x2688"
                        if "dumpsys power" in cmd:
                            return "mWakefulness=Awake"
                        if cmd.startswith("pidof "):
                            return "9999" if props.get("debug.knobs.framedump") == "1" else ""
                        if cmd == "getprop":
                            return "\n".join(f"[{k}]: [{v}]" for k, v in props.items() if v)
                        if "setprop " in cmd:
                            for part in cmd.split(";"):
                                toks = part.strip().split(None, 2)
                                if len(toks) >= 2 and toks[0] == "setprop":
                                    k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                    if v:
                                        props[k] = v
                                    else:
                                        props.pop(k, None)
                                    if k == "debug.knobs.framedump_go" and v:
                                        rseg = f"{props['debug.knobs.framedump_dir']}/{v}"
                                        segs.append(rseg)
                                        sd = dev_root / rseg.lstrip("/")
                                        sd.mkdir(parents=True, exist_ok=True)
                                        rn = "f0000000040_replay_t_a0_32x16.raw"
                                        raw_b = _make_gi_raw(32, 16, 40)
                                        (sd / rn).write_bytes(raw_b)
                                        (sd / "f0000000040.replay.json").write_text(
                                            json.dumps({"frame": 40, "fence_ok": True, "present_ns": 1000,
                                                        "interval_ns": 16, "files": [rn]}),
                                            encoding="utf-8",
                                        )
                                        (sd / "index.csv").write_text(
                                            "seq,frame,t_ns,dt_ns,gap_before,file,write_us\n0,40,1000,16,0,f0000000040.replay.json,0\n",
                                            encoding="utf-8",
                                        )
                                        (sd / "summary.json").write_text(
                                            json.dumps({"captured": 1, "first_frame": 40, "last_frame": 40,
                                                        "replay_bytes_written": len(raw_b), "err": ""}),
                                            encoding="utf-8",
                                        )
                        return ""
                    def su(self, cmd, timeout=30, **_kw):
                        if isinstance(cmd, str) and cmd.endswith(suffix):
                            inner = cmd[:-len(suffix)]
                            if inner.startswith("ls -d /data/app/"):
                                return f"/data/app/x/pkg-1/lib/arm64\n{mark}0\n"
                            if inner.startswith("ls /data/app/"):
                                return f"libgenshin.so\n{mark}0\n"
                            if inner.startswith("if [ -e "):
                                t = inner.split("if [ -e ", 1)[1].split(" ]; then", 1)[0].strip().strip("'\"")
                                out = t if (dev_root / t.lstrip("/")).exists() else ""
                                return f"{out}\n{mark}0\n"
                            if inner.startswith("ls "):
                                t = inner.split()[1].strip("'\"")
                                sd = dev_root / t.lstrip("/")
                                names = sorted(p.name for p in sd.iterdir()) if sd.is_dir() else []
                                return "\n".join(names) + f"\n{mark}0\n"
                            return f"\n{mark}0\n"
                        if "&& sha256sum " in cmd:
                            return _fake_sha256sum(cmd, lambda d, n: (dev_root / d.lstrip("/") / n).read_bytes())
                        if "test ! -e " in cmd and "echo absent" in cmd:
                            t = cmd.split("test ! -e ", 1)[1].split("&&", 1)[0].strip().strip("'\"")
                            return "" if (dev_root / t.lstrip("/")).exists() else "absent"
                        if cmd.startswith("mkdir -p "):
                            (dev_root / cmd.split()[-1].strip("'\"").lstrip("/")).mkdir(parents=True, exist_ok=True)
                            return ""
                        if "echo files" in cmd:
                            return "files 1\nsummary.json\ndf /data 100 50 50 50%\nbattery 300"
                        if cmd.startswith("rm -rf "):
                            rm_list.append(cmd)
                            t = cmd.split("rm -rf ", 1)[1].strip().strip("'\"")
                            p = dev_root / t.lstrip("/")
                            if p.exists():
                                __import__("shutil").rmtree(p)
                            return ""
                        if " && rm -f -- " in cmd:
                            rm_list.append(cmd)
                            before_rm, after_rm = cmd.split(" && rm -f -- ", 1)
                            seg_t = shlex.split(before_rm)[1]
                            fnames = shlex.split(after_rm.split(" && echo ", 1)[0])
                            for fn in fnames:
                                (dev_root / seg_t.lstrip("/") / fn).unlink(missing_ok=True)
                            return gi_replay._RM_OK_TOKEN + "\n"
                        if cmd.startswith("rmdir "):
                            rm_list.append(cmd)
                            t = shlex.split(cmd.split(" && echo ", 1)[0])[1]
                            p = dev_root / t.lstrip("/")
                            try:
                                p.rmdir()
                            except OSError as exc:
                                return f"rmdir: {exc}\n"
                            return gi_replay._RM_OK_TOKEN + "\n"
                        if "|| rmdir " in cmd:
                            rm_list.append(cmd)
                            t = shlex.split(cmd.split("|| rmdir ", 1)[1].split(")", 1)[0])[0]
                            p = dev_root / t.lstrip("/")
                            if p.exists():
                                try:
                                    p.rmdir()
                                except OSError as exc:
                                    return f"rmdir: {exc}\n"
                            return gi_replay._RM_OK_TOKEN + "\n"
                        return ""

                class FakeBurstChTarProc:
                    def __init__(self, cmd, **_kw):
                        self.cmd = cmd
                        self.stdout = None
                        if isinstance(cmd, list) and cmd[:1] == ["adb"]:
                            sd = dev_root / segs[-1].lstrip("/")
                            tf = tempfile.TemporaryFile()
                            tf.write(_make_tar_bytes({p.name: p.read_bytes() for p in sd.iterdir()}))
                            tf.seek(0)
                            self.stdout = tf
                    def __enter__(self):
                        return self
                    def __exit__(self, *_a):
                        if self.stdout is not None:
                            self.stdout.close()
                        return False
                    def poll(self):
                        return None
                    def kill(self):
                        pass
                    def wait(self, timeout=None):
                        if not (isinstance(self.cmd, list) and self.cmd[:1] == ["adb"]):
                            props.clear()
                        return 0

                def _tar_run_ch(cmd, *args, **kwargs):
                    if isinstance(cmd, list) and cmd[:1] == ["tar"]:
                        dest_dir = cmd[cmd.index("-C") + 1]
                        with tarfile.open(fileobj=kwargs["stdin"], mode="r:") as tf:
                            tf.extractall(dest_dir)
                        return subprocess.CompletedProcess(cmd, 0)
                    return subprocess.CompletedProcess(cmd, 0)

                with mock.patch.object(sys, "argv", [
                    "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                    "--heights", "16", "--burst", "1", "--burst-read", burst_read,
                    "--burst-pan-lead", "0", "--burst-pan-s", "0.01",
                    "--scene", f"burst_ch_{int(expect_ok)}", "--out", str(job_bu),
                ]), \
                     mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                     mock.patch.object(gi_replay.ab, "Dev", FakeBurstChDev), \
                     mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                     mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                     mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                     mock.patch.object(gi_replay.subprocess, "Popen", side_effect=FakeBurstChTarProc), \
                     mock.patch.object(gi_replay.subprocess, "run", side_effect=_tar_run_ch), \
                     mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                     mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                     mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                     mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                     mock.patch.object(gi_replay, "pull_bytes", side_effect=lambda _s, rp, timeout=120: (dev_root / rp.lstrip("/")).read_bytes()), \
                     mock.patch.object(gi_replay.time, "sleep", return_value=None):
                    rc_bu = gi_replay.main()
                run_d = next(job_bu.iterdir())
                rep = json.loads((run_d / "report.json").read_text(encoding="utf-8"))
                man = json.loads((run_d / capture_run.MANIFEST_FILE).read_text(encoding="utf-8"))
                if not expect_ok:
                    self.assertEqual(rc_bu, 1)
                    self.assertEqual(man["status"], "failed")
                    self.assertEqual(rm_list, [], "deleted device burst dir despite missing requested mv channel!")
                    self.assertTrue((dev_root / segs[-1].lstrip("/") / "f0000000040_replay_t_a0_32x16.raw").is_file())
                    self.assertEqual([s["segment"] for s in rep["preserved_device_segments"]], ["burst"])
                    self.assertTrue(any("motion_vectors" in p for p in rep["burst"]["problems"]), rep["burst"]["problems"])
                else:
                    self.assertEqual(rc_bu, 0)
                    self.assertEqual(man["status"], "completed")
                    self.assertFalse((dev_root / segs[-1].lstrip("/")).exists())
                    pub_ok = root / "pub_burst_tone" / "dataset-manifest.json"
                    res_pub = subprocess.run([
                        sys.executable, str(HERE / "release.py"), "manifest",
                        "--template", str(tpl), "--job", str(job_bu), "--include-rejected", "--out", str(pub_ok),
                    ], capture_output=True, text=True)
                    self.assertEqual(res_pub.returncode, 0, res_pub.stderr)
                    doc_pub = json.loads(pub_ok.read_text(encoding="utf-8"))
                    self.assertEqual(len(doc_pub["frames"]), 1)
                    rel = doc_pub["frames"][0]["tiers"]["32x16"]["tonemapped"]["path"].split(":", 2)[2]
                    self.assertTrue((job_bu / rel).is_file())

    def test_gi_capture_index_completeness_and_cross_run_isolation(self):
        """Finding #2 (60247f91): gi_capture --pull all MUST reject missing frame 42 referenced in index.csv
        even when both strict ls and tar exit 0 omitting it, and a subsequent successful run on the same
        device filesystem MUST NOT delete the previous failed run's preserved segment."""
        import gi_capture
        import types

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mark = capture_run._CMD_DONE_MARK
            suffix = f"; echo {mark}$?"
            orig_popen = subprocess.Popen

            # (1) Index completeness: segment & index.csv have frames 41 and 42,
            #     both strict ls and real tar exit 0 omitting frame 42 -> MUST fail & keep frame 42!
            dev_idx = root / "dev_idx"
            seg_r = "/data/data/com.miHoYo.Yuanshen/files/i3dump_test1/sc_native_1"
            seg_fs = dev_idx / seg_r.lstrip("/")
            seg_fs.mkdir(parents=True)
            raw41 = b"\x11" * 512
            raw42 = b"\x22" * 512
            (seg_fs / "session.json").write_text(json.dumps({"w": 16, "h": 8, "vk_format": 37}), encoding="utf-8")
            (seg_fs / "summary.json").write_text(
                json.dumps({"captured": 2, "first_frame": 41, "last_frame": 42, "span_s": 1.0, "bytes": 1024, "write_us_max": 10}),
                encoding="utf-8",
            )
            (seg_fs / "index.csv").write_text(
                "seq,frame,t_ns,dt_ns,gap_before,file,write_us\n"
                "0,41,1000,16,0,f0000000041.raw,5\n"
                "1,42,1016,16,0,f0000000042.raw,5\n",
                encoding="utf-8",
            )
            (seg_fs / "f0000000041.raw").write_bytes(raw41)
            (seg_fs / "f0000000042.raw").write_bytes(raw42)
            rm_idx = []

            class FakeOmit42Dev:
                def su(self, cmd, timeout=30, **_kw):
                    if isinstance(cmd, str) and cmd.endswith(suffix):
                        inner = cmd[:-len(suffix)]
                        if inner.startswith("ls "):
                            t = inner.split()[1].strip("'\"")
                            names = [p.name for p in sorted((dev_idx / t.lstrip("/")).iterdir()) if p.name != "f0000000042.raw"]
                            return "\n".join(names) + f"\n{mark}0\n"
                        return f"\n{mark}0\n"
                    if "&& sha256sum " in cmd:
                        return _fake_sha256sum(cmd, lambda d, n: (dev_idx / d.lstrip("/") / n).read_bytes())
                    if cmd.startswith("rm -rf "):
                        rm_idx.append(cmd)
                        return ""
                    return ""

            class FakeTarStream:
                def __init__(self, payload_dict, rc):
                    tf = tempfile.TemporaryFile()
                    tf.write(_make_tar_bytes(payload_dict))
                    tf.seek(0)
                    self.stdout = tf
                    self._rc = rc
                    self.returncode = None
                def poll(self):
                    return self.returncode
                def wait(self, timeout=None):
                    self.returncode = self._rc
                    return self._rc
                def kill(self):
                    self.returncode = -9

            omit42_payload = {p.name: p.read_bytes() for p in seg_fs.iterdir() if p.name != "f0000000042.raw"}

            def _popen_omit42(cmd, *a, **kw):
                if isinstance(cmd, list) and cmd[:1] == ["adb"]:
                    return FakeTarStream(omit42_payload, 0)
                return orig_popen(cmd, *a, **kw)

            sg_omit = {"label": "sc_native_1", "finished": True}
            a_all = types.SimpleNamespace(serial="SER", pull="all", workers=1, keep_raw=True)
            with mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                 mock.patch.object(gi_capture.subprocess, "Popen", side_effect=_popen_omit42):
                with self.assertRaisesRegex(RuntimeError, "f0000000042.raw"):
                    gi_capture.finish(a_all, FakeOmit42Dev(), seg_r, str(root / "fin_omit42"), sg_omit, lambda _m: None, "native")
            self.assertFalse(sg_omit["pull_ok"])
            self.assertEqual(rm_idx, [])
            self.assertEqual((seg_fs / "f0000000042.raw").read_bytes(), raw42)
            self.assertEqual(sg_omit["preserved_device_dir"], seg_r)
            self.assertIn("adb -s <SERIAL> exec-out", sg_omit["repull_command"])

            # (2) Two consecutive gi_capture.main() runs sharing ONE device filesystem:
            #     Run 1 fails transfer -> preserves Run 1's raw 41;
            #     Run 2 succeeds on different scene -> cleans ONLY Run 2's exclusive base,
            #     Run 1's preserved raw 41 MUST remain intact and byte-identical!
            shared_dev_fs = root / "shared_gi_dev"
            gi_out = root / "shared_gi_out"
            gi_out.mkdir()
            state = {"fail_tar": True, "cur_seg": None, "trigger_timeout": False, "stay_offline": False, "offline": False, "base_dir": None}

            class SharedGiDev:
                def __init__(self, _s):
                    pass
                def prop(self, name):
                    if state["offline"]:
                        raise subprocess.TimeoutExpired(["adb", "shell", f"getprop {name}"], 30)
                    return ""
                def shell(self, cmd, timeout=30, **_kw):
                    if state["offline"]:
                        raise subprocess.TimeoutExpired(["adb", "shell", cmd], 30)
                    if "dumpsys package" in cmd:
                        return "versionName=5.0"
                    if "wm size" in cmd:
                        return "Physical size: 1216x2688"
                    if "dumpsys power" in cmd:
                        return "mWakefulness=Awake"
                    if "getprop" in cmd or cmd.startswith("pidof "):
                        return ""
                    if "setprop " in cmd:
                        for part in cmd.split(";"):
                            toks = part.strip().split(None, 2)
                            if len(toks) >= 2 and toks[0] == "setprop":
                                k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                if k == "debug.knobs.framedump_dir" and v:
                                    state["base_dir"] = v
                                elif k == "debug.knobs.framedump_go" and v and state["trigger_timeout"]:
                                    seg_remote = f"{state['base_dir']}/{v}"
                                    state["cur_seg"] = seg_remote
                                    sd = shared_dev_fs / seg_remote.lstrip("/")
                                    sd.mkdir(parents=True, exist_ok=True)
                                    (sd / "session.json").write_text(json.dumps({"w": 16, "h": 8, "vk_format": 37}), encoding="utf-8")
                                    (sd / "summary.json").write_text(
                                        json.dumps({"captured": 1, "first_frame": 41, "last_frame": 41, "span_s": 1.0, "bytes": 512, "write_us_max": 10}),
                                        encoding="utf-8",
                                    )
                                    (sd / "index.csv").write_text(
                                        "seq,frame,t_ns,dt_ns,gap_before,file,write_us\n0,41,1000,16,0,f0000000041.raw,5\n",
                                        encoding="utf-8",
                                    )
                                    (sd / "f0000000041.raw").write_bytes(raw41)
                                    if state["stay_offline"]:
                                        state["offline"] = True
                                    raise subprocess.TimeoutExpired(["adb", "shell", cmd], 120)
                    return ""
                def su(self, cmd, timeout=30, **_kw):
                    if state["offline"]:
                        raise subprocess.TimeoutExpired(["adb", "shell", "su", "-c", cmd], 30)
                    if isinstance(cmd, str) and cmd.endswith(suffix):
                        inner = cmd[:-len(suffix)]
                        if inner.startswith("ls "):
                            t = inner.split()[1].strip("'\"")
                            p = shared_dev_fs / t.lstrip("/")
                            names = sorted(x.name for x in p.iterdir()) if p.is_dir() else []
                            return "\n".join(names) + f"\n{mark}0\n"
                        return f"\n{mark}0\n"
                    if "&& sha256sum " in cmd:
                        return _fake_sha256sum(cmd, lambda d, n: (shared_dev_fs / d.lstrip("/") / n).read_bytes())
                    if "test ! -e " in cmd and "echo absent" in cmd:
                        t = cmd.split("test ! -e ", 1)[1].split("&&", 1)[0].strip().strip("'\"")
                        return "" if (shared_dev_fs / t.lstrip("/")).exists() else "absent"
                    if "df -k /data" in cmd:
                        return "/dev/block 1000 500 500 50% /data"
                    if cmd.startswith("rm -rf "):
                        t = cmd.split("rm -rf ", 1)[1].strip().strip("'\"")
                        p = shared_dev_fs / t.lstrip("/")
                        if p.exists():
                            __import__("shutil").rmtree(p)
                        return ""
                    if cmd.startswith("ls ") and "2>/dev/null" in cmd:
                        t = cmd.split()[1].strip("'\"")
                        p = shared_dev_fs / t.lstrip("/")
                        return "\n".join(sorted(x.name for x in p.iterdir())) if p.is_dir() else ""
                    return ""

            class FakeSessP2:
                def poll(self):
                    return None
                def wait(self, timeout=None):
                    return 0

            class FakeMover2:
                def __init__(self, *_a, **_kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *_a):
                    pass

            def _shared_trigger(_dev, base, lab, _frames):
                seg_remote = f"{base}/{lab}"
                state["cur_seg"] = seg_remote
                sd = shared_dev_fs / seg_remote.lstrip("/")
                sd.mkdir(parents=True, exist_ok=True)
                raw_data = raw41 if state["fail_tar"] else raw42
                fname = "f0000000041.raw" if state["fail_tar"] else "f0000000042.raw"
                fnum = 41 if state["fail_tar"] else 42
                (sd / "session.json").write_text(json.dumps({"w": 16, "h": 8, "vk_format": 37}), encoding="utf-8")
                (sd / "summary.json").write_text(
                    json.dumps({"captured": 1, "first_frame": fnum, "last_frame": fnum, "span_s": 1.0, "bytes": 512, "write_us_max": 10}),
                    encoding="utf-8",
                )
                (sd / "index.csv").write_text(
                    f"seq,frame,t_ns,dt_ns,gap_before,file,write_us\n0,{fnum},1000,16,0,{fname},5\n",
                    encoding="utf-8",
                )
                (sd / fname).write_bytes(raw_data)
                return {"finished": True, "capture_wall_s": 0.1}

            def _shared_popen(cmd, *a, **kw):
                if isinstance(cmd, list) and cmd[:1] == ["adb"]:
                    sd = shared_dev_fs / state["cur_seg"].lstrip("/")
                    if state["fail_tar"]:
                        payload = {n: (sd / n).read_bytes() for n in ("session.json", "summary.json", "index.csv")}
                        return FakeTarStream(payload, 1)
                    payload = {p.name: p.read_bytes() for p in sd.iterdir()}
                    return FakeTarStream(payload, 0)
                if isinstance(cmd, list) and cmd[:1] == ["tar"]:
                    return orig_popen(cmd, *a, **kw)
                return FakeSessP2()

            def _run_gi_main(scene_name, fail_tar):
                state["fail_tar"] = fail_tar
                before_dirs = set(gi_out.iterdir())
                with mock.patch.object(sys, "argv", [
                    "gi_capture.py", "TESTSER", "--scene", scene_name, "--att", "noui=ac24d328:0",
                    "--tiers", "native", "--frames", "1", "--pull", "all", "--keep-raw",
                ]), \
                     mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3", "PF_JOB_OUT": str(gi_out)}, clear=False), \
                     mock.patch.object(gi_capture.ab, "Dev", SharedGiDev), \
                     mock.patch.object(gi_capture.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                     mock.patch.object(gi_capture.ab, "session_action", return_value=(0, {})), \
                     mock.patch.object(gi_capture.ab, "layer_absent", return_value=(True, {})), \
                     mock.patch.object(gi_capture.subprocess, "Popen", side_effect=_shared_popen), \
                     mock.patch.object(gi_capture, "enter", return_value={"ok": True}), \
                     mock.patch.object(gi_capture, "trigger", side_effect=_shared_trigger), \
                     mock.patch.object(gi_capture, "Mover", FakeMover2), \
                     mock.patch.object(gi_capture, "temps", return_value={}), \
                     mock.patch.object(gi_capture.fd_convert, "convert_segment", return_value={"frames": 1, "complete": 1, "motion": {"ok": True}}), \
                     mock.patch.object(gi_capture.gi_enter, "save_png", return_value=None), \
                     mock.patch.object(gi_capture.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                     mock.patch.object(gi_capture.time, "sleep", return_value=None):
                    rc = gi_capture.main()
                new_dir = next(iter(set(gi_out.iterdir()) - before_dirs))
                return rc, new_dir, json.loads((new_dir / "report.json").read_text(encoding="utf-8"))

            rc1, _dir1, rep1 = _run_gi_main("scene_fail", fail_tar=True)
            self.assertEqual(rc1, 1)
            preserved1_seg = rep1["preserved_device_segments"][0]["device_dir"]
            preserved1_raw = shared_dev_fs / preserved1_seg.lstrip("/") / "f0000000041.raw"
            self.assertEqual(preserved1_raw.read_bytes(), raw41)

            rc2, dir2, rep2 = _run_gi_main("scene_ok", fail_tar=False)
            self.assertEqual(rc2, 0)
            self.assertTrue(rep2["restore"]["ok"])
            self.assertNotEqual(rep1["device_base"], rep2["device_base"])
            self.assertFalse((shared_dev_fs / rep2["device_base"].lstrip("/")).exists())
            self.assertEqual((dir2 / "native" / "f0000000042.raw").read_bytes(), raw42)
            # Run 1's preserved raw MUST STILL exist untouched after Run 2 succeeded!
            self.assertTrue(preserved1_raw.is_file(), "Run 2 deleted Run 1's preserved segment!")
            self.assertEqual(preserved1_raw.read_bytes(), raw41)

            # (3) Real gi_capture.main + real gi_capture.trigger: device writes frame 41 raw + summary + index
            #     on setprop framedump_go, host receives TimeoutExpired, then device responds normally to cleanup ->
            #     MUST return 1, preserve raw/summary/index on device (NOT rm -rf base), and record repull path!
            state["trigger_timeout"] = True
            before_dirs3 = set(gi_out.iterdir())
            with mock.patch.object(sys, "argv", [
                "gi_capture.py", "TESTSER", "--scene", "scene_trig_to", "--att", "noui=ac24d328:0",
                "--tiers", "native", "--frames", "1", "--pull", "all", "--keep-raw",
            ]), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3", "PF_JOB_OUT": str(gi_out)}, clear=False), \
                 mock.patch.object(gi_capture.ab, "Dev", SharedGiDev), \
                 mock.patch.object(gi_capture.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(gi_capture.ab, "session_action", return_value=(0, {})), \
                 mock.patch.object(gi_capture.ab, "layer_absent", return_value=(True, {})), \
                 mock.patch.object(gi_capture.subprocess, "Popen", side_effect=_shared_popen), \
                 mock.patch.object(gi_capture, "enter", return_value={"ok": True}), \
                 mock.patch.object(gi_capture, "Mover", FakeMover2), \
                 mock.patch.object(gi_capture, "temps", return_value={}), \
                 mock.patch.object(gi_capture.gi_enter, "save_png", return_value=None), \
                 mock.patch.object(gi_capture.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                 mock.patch.object(gi_capture.time, "sleep", return_value=None):
                rc3 = gi_capture.main()
            dir3 = next(iter(set(gi_out.iterdir()) - before_dirs3))
            rep3 = json.loads((dir3 / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(rc3, 1)
            self.assertTrue(rep3["restore"]["ok"])
            self.assertEqual(rep3.get("preserved_device_dir"), rep3["device_base"])
            self.assertEqual(len(rep3.get("preserved_device_segments", [])), 1)
            preserved3_seg = rep3["preserved_device_segments"][0]["device_dir"]
            self.assertIn("adb -s <SERIAL> exec-out", rep3["preserved_device_segments"][0]["repull_command"])
            self.assertIn("TimeoutExpired", rep3["preserved_device_segments"][0].get("error", ""))
            preserved3_dir = shared_dev_fs / preserved3_seg.lstrip("/")
            self.assertEqual((preserved3_dir / "f0000000041.raw").read_bytes(), raw41)
            self.assertEqual(json.loads((preserved3_dir / "summary.json").read_text(encoding="utf-8"))["last_frame"], 41)
            self.assertTrue((preserved3_dir / "index.csv").is_file())

            # (4) Same trigger timeout, EXCEPT device stays continuously offline through all cleanup calls
            #     (am force-stop, wm size reset, layer_absent, etc. all raise TimeoutExpired) ->
            #     MUST NOT crash, MUST write preserved_device_segments + repull_command + restore.ok=False
            #     + cleanup_errors while preserving original trigger error and device originals!
            state["trigger_timeout"] = True
            state["stay_offline"] = True
            state["offline"] = False
            before_dirs4 = set(gi_out.iterdir())
            with mock.patch.object(sys, "argv", [
                "gi_capture.py", "TESTSER", "--scene", "scene_stay_off", "--att", "noui=ac24d328:0",
                "--tiers", "native", "--frames", "1", "--pull", "all", "--keep-raw",
            ]), \
                 mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3", "PF_JOB_OUT": str(gi_out)}, clear=False), \
                 mock.patch.object(gi_capture.ab, "Dev", SharedGiDev), \
                 mock.patch.object(gi_capture.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 mock.patch.object(gi_capture.ab, "session_action", side_effect=lambda *_a, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(["pf"], 30)) if state["offline"] else (0, {})), \
                 mock.patch.object(gi_capture.ab, "layer_absent", side_effect=lambda *_a, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(["adb"], 30)) if state["offline"] else (True, {})), \
                 mock.patch.object(gi_capture.subprocess, "Popen", side_effect=_shared_popen), \
                 mock.patch.object(gi_capture, "enter", return_value={"ok": True}), \
                 mock.patch.object(gi_capture, "Mover", FakeMover2), \
                 mock.patch.object(gi_capture, "temps", return_value={}), \
                 mock.patch.object(gi_capture.gi_enter, "save_png", return_value=None), \
                 mock.patch.object(gi_capture.gi_enter, "focus", side_effect=lambda *_a, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(["adb"], 30)) if state["offline"] else "com.miHoYo.Yuanshen"), \
                 mock.patch.object(gi_capture.time, "sleep", return_value=None):
                rc4 = gi_capture.main()
            dir4 = next(iter(set(gi_out.iterdir()) - before_dirs4))
            rep4 = json.loads((dir4 / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(rc4, 2)
            self.assertFalse(rep4["restore"]["ok"])
            self.assertTrue(rep4["restore"].get("error"))
            self.assertIn("TimeoutExpired", rep4["tiers"][0].get("error", ""))
            self.assertIn("TimeoutExpired", rep4["tiers"][0]["segments"][0].get("error", ""))
            self.assertEqual(rep4.get("preserved_device_dir"), rep4["device_base"])
            self.assertIn("adb -s <SERIAL> exec-out", rep4.get("repull_command", ""))
            self.assertEqual(len(rep4.get("preserved_device_segments", [])), 1)
            preserved4_seg = rep4["preserved_device_segments"][0]["device_dir"]
            self.assertIn("adb -s <SERIAL> exec-out", rep4["preserved_device_segments"][0]["repull_command"])
            self.assertTrue(any("force_stop" in e for e in rep4.get("cleanup_errors", [])))
            self.assertTrue(any("wm_size_reset" in e for e in rep4.get("cleanup_errors", [])))
            preserved4_dir = shared_dev_fs / preserved4_seg.lstrip("/")
            self.assertEqual((preserved4_dir / "f0000000041.raw").read_bytes(), raw41)
            self.assertEqual(json.loads((preserved4_dir / "summary.json").read_text(encoding="utf-8"))["last_frame"], 41)
            self.assertTrue((preserved4_dir / "index.csv").is_file())

    def test_gi_burst_duplicate_channel_rejected_and_knob_override_honored(self):
        """Findings #3 & #4 (60247f91): duplicate file entry in burst manifest['files'] MUST fail & preserve
        device originals (not deduplicated away before channel check), and --knob framedump_beauty_read=tone
        overriding --burst-read tone,mv MUST drive both capture acceptance and release publication."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_so = root / "libVkLayer_refknobs.so"
            fake_so.write_bytes(b"FAKE_SO_DUP_KNOB")
            mark = gi_replay.Answered.MARK
            suffix = f"; echo {mark}$?"

            tpl = root / "tpl.json"
            tpl.write_text(json.dumps({
                "result_id": "gi-burst-dup-knob",
                "title": "原神连拍重复与knob覆盖测试",
                "labels": {"game_id": "com.miHoYo.Yuanshen"},
                "dataset": {"name": "原神连拍回归", "version": "20261215", "purpose": "重复与knob回归"},
                "limitations": ["test"],
            }), encoding="utf-8")

            def _run_burst_case(
                job_id, *, burst_read, extra_args, duplicate_entry,
                burst_count=1, summary_err="", extra_device_files=None, tar_omit=(), ls_omit=(),
            ):
                job_bu = root / job_id
                job_bu.mkdir()
                dev_root = root / f"dev_{job_id}"
                props, rm_list, segs = {}, [], []

                class FakeBurstDev3:
                    def __init__(self, _s):
                        pass
                    def prop(self, name):
                        return props.get(name, "")
                    def shell(self, cmd, timeout=30, **_kw):
                        if isinstance(cmd, str) and cmd.endswith(suffix):
                            inner = cmd[:-len(suffix)]
                            if inner.startswith("getprop "):
                                return f"{props.get(inner.split(None, 1)[1].strip(), '')}\n{mark}0\n"
                            out = self.shell(inner)
                            code = 1 if (inner.startswith("pidof ") and not str(out).strip()) else 0
                            return f"{out}\n{mark}{code}\n"
                        if "dumpsys package" in cmd:
                            return "versionName=5.0"
                        if "wm size" in cmd:
                            return "Physical size: 1216x2688"
                        if "dumpsys power" in cmd:
                            return "mWakefulness=Awake"
                        if cmd.startswith("pidof "):
                            return "9999" if props.get("debug.knobs.framedump") == "1" else ""
                        if cmd == "getprop":
                            return "\n".join(f"[{k}]: [{v}]" for k, v in props.items() if v)
                        if "setprop " in cmd:
                            for part in cmd.split(";"):
                                toks = part.strip().split(None, 2)
                                if len(toks) >= 2 and toks[0] == "setprop":
                                    k, v = toks[1], (toks[2].strip("'\"") if len(toks) >= 3 else "")
                                    if v:
                                        props[k] = v
                                    else:
                                        props.pop(k, None)
                                    if k == "debug.knobs.framedump_go" and v:
                                        rseg = f"{props['debug.knobs.framedump_dir']}/{v}"
                                        segs.append(rseg)
                                        sd = dev_root / rseg.lstrip("/")
                                        sd.mkdir(parents=True, exist_ok=True)
                                        rn = "f0000000040_replay_t_a0_32x16.raw"
                                        raw_b = _make_gi_raw(32, 16, 40)
                                        (sd / rn).write_bytes(raw_b)
                                        listed = [rn, rn] if duplicate_entry else [rn]
                                        (sd / "f0000000040.replay.json").write_text(
                                            json.dumps({"frame": 40, "fence_ok": True, "present_ns": 1000,
                                                        "interval_ns": 16, "files": listed}),
                                            encoding="utf-8",
                                        )
                                        (sd / "index.csv").write_text(
                                            "seq,frame,t_ns,dt_ns,gap_before,file,write_us\n0,40,1000,16,0,f0000000040.replay.json,0\n",
                                            encoding="utf-8",
                                        )
                                        (sd / "summary.json").write_text(
                                            json.dumps({"captured": 1, "first_frame": 40, "last_frame": 40,
                                                        "replay_bytes_written": len(raw_b), "err": summary_err}),
                                            encoding="utf-8",
                                        )
                                        for ename, edata in (extra_device_files or {}).items():
                                            (sd / ename).write_bytes(edata)
                        return ""
                    def su(self, cmd, timeout=30, **_kw):
                        if isinstance(cmd, str) and cmd.endswith(suffix):
                            inner = cmd[:-len(suffix)]
                            if inner.startswith("ls -d /data/app/"):
                                return f"/data/app/x/pkg-1/lib/arm64\n{mark}0\n"
                            if inner.startswith("ls /data/app/"):
                                return f"libgenshin.so\n{mark}0\n"
                            if inner.startswith("if [ -e "):
                                t = inner.split("if [ -e ", 1)[1].split(" ]; then", 1)[0].strip().strip("'\"")
                                out = t if (dev_root / t.lstrip("/")).exists() else ""
                                return f"{out}\n{mark}0\n"
                            if inner.startswith("ls "):
                                t = inner.split()[1].strip("'\"")
                                sd = dev_root / t.lstrip("/")
                                names = sorted(p.name for p in sd.iterdir() if p.name not in ls_omit) if sd.is_dir() else []
                                return "\n".join(names) + f"\n{mark}0\n"
                            return f"\n{mark}0\n"
                        if "&& sha256sum " in cmd:
                            return _fake_sha256sum(cmd, lambda d, n: (dev_root / d.lstrip("/") / n).read_bytes())
                        if "test ! -e " in cmd and "echo absent" in cmd:
                            t = cmd.split("test ! -e ", 1)[1].split("&&", 1)[0].strip().strip("'\"")
                            return "" if (dev_root / t.lstrip("/")).exists() else "absent"
                        if cmd.startswith("mkdir -p "):
                            (dev_root / cmd.split()[-1].strip("'\"").lstrip("/")).mkdir(parents=True, exist_ok=True)
                            return ""
                        if "echo files" in cmd:
                            return "files 1\nsummary.json\ndf /data 100 50 50 50%\nbattery 300"
                        if cmd.startswith("rm -rf "):
                            rm_list.append(cmd)
                            t = cmd.split("rm -rf ", 1)[1].strip().strip("'\"")
                            p = dev_root / t.lstrip("/")
                            if p.exists():
                                __import__("shutil").rmtree(p)
                            return ""
                        if " && rm -f -- " in cmd:
                            rm_list.append(cmd)
                            before_rm, after_rm = cmd.split(" && rm -f -- ", 1)
                            seg_t = shlex.split(before_rm)[1]
                            fnames = shlex.split(after_rm.split(" && echo ", 1)[0])
                            for fn in fnames:
                                (dev_root / seg_t.lstrip("/") / fn).unlink(missing_ok=True)
                            return gi_replay._RM_OK_TOKEN + "\n"
                        if cmd.startswith("rmdir "):
                            rm_list.append(cmd)
                            t = shlex.split(cmd.split(" && echo ", 1)[0])[1]
                            p = dev_root / t.lstrip("/")
                            try:
                                p.rmdir()
                            except OSError as exc:
                                return f"rmdir: {exc}\n"
                            return gi_replay._RM_OK_TOKEN + "\n"
                        if "|| rmdir " in cmd:
                            rm_list.append(cmd)
                            t = shlex.split(cmd.split("|| rmdir ", 1)[1].split(")", 1)[0])[0]
                            p = dev_root / t.lstrip("/")
                            if p.exists():
                                try:
                                    p.rmdir()
                                except OSError as exc:
                                    return f"rmdir: {exc}\n"
                            return gi_replay._RM_OK_TOKEN + "\n"
                        return ""

                class FakeBurstTar3:
                    def __init__(self, cmd, **_kw):
                        self.cmd = cmd
                        self.stdout = None
                        if isinstance(cmd, list) and cmd[:1] == ["adb"]:
                            sd = dev_root / segs[-1].lstrip("/")
                            tf = tempfile.TemporaryFile()
                            tf.write(_make_tar_bytes({
                                p.name: p.read_bytes() for p in sd.iterdir() if p.name not in tar_omit
                            }))
                            tf.seek(0)
                            self.stdout = tf
                    def __enter__(self):
                        return self
                    def __exit__(self, *_a):
                        if self.stdout is not None:
                            self.stdout.close()
                        return False
                    def poll(self):
                        return None
                    def kill(self):
                        pass
                    def wait(self, timeout=None):
                        if not (isinstance(self.cmd, list) and self.cmd[:1] == ["adb"]):
                            props.clear()
                        return 0

                def _tar_run3(cmd, *args, **kwargs):
                    if isinstance(cmd, list) and cmd[:1] == ["tar"]:
                        dest_dir = cmd[cmd.index("-C") + 1]
                        with tarfile.open(fileobj=kwargs["stdin"], mode="r:") as tf:
                            tf.extractall(dest_dir)
                        return subprocess.CompletedProcess(cmd, 0)
                    return subprocess.CompletedProcess(cmd, 0)

                argv = [
                    "gi_replay.py", "TESTSER", "--so", str(fake_so), "--beauty",
                    "--heights", "16", "--burst", str(burst_count), "--burst-read", burst_read,
                    "--burst-pan-lead", "0", "--burst-pan-s", "0.01",
                    *extra_args,
                    "--scene", f"burst_{job_id}", "--out", str(job_bu),
                ]
                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3"}, clear=False), \
                     mock.patch.object(gi_replay.ab, "Dev", FakeBurstDev3), \
                     mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                     mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                     mock.patch.object(gi_replay.ab, "batt_temp_c", return_value=30.0), \
                     mock.patch.object(gi_replay.subprocess, "Popen", side_effect=FakeBurstTar3), \
                     mock.patch.object(gi_replay.subprocess, "run", side_effect=_tar_run3), \
                     mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                     mock.patch.object(gi_replay.gi_enter, "save_png", return_value=None), \
                     mock.patch.object(gi_replay.gi_enter, "focus", return_value="com.miHoYo.Yuanshen"), \
                     mock.patch.object(gi_replay, "lenient_in_world", return_value=(True, 4, 80.0)), \
                     mock.patch.object(gi_replay, "pull_bytes", side_effect=lambda _s, rp, timeout=120: (dev_root / rp.lstrip("/")).read_bytes()), \
                     mock.patch.object(gi_replay.time, "sleep", return_value=None):
                    rc = gi_replay.main()
                run_d = next(job_bu.iterdir())
                rep = json.loads((run_d / "report.json").read_text(encoding="utf-8"))
                man = json.loads((run_d / capture_run.MANIFEST_FILE).read_text(encoding="utf-8"))
                return rc, job_bu, rep, man, rm_list, dev_root, segs[-1]

            # (1) Duplicate entry in manifest['files'] MUST fail, NOT mark completed, and preserve device originals!
            rc_dup, _, rep_dup, man_dup, rm_dup, dev_dup, seg_dup = _run_burst_case(
                "112233445566", burst_read="tone", extra_args=[], duplicate_entry=True,
            )
            self.assertEqual(rc_dup, 1)
            self.assertEqual(man_dup["status"], "failed")
            self.assertEqual(rm_dup, [])
            self.assertTrue((dev_dup / seg_dup.lstrip("/") / "f0000000040_replay_t_a0_32x16.raw").is_file())
            self.assertTrue(any("duplicate" in p or "重复" in p for p in rep_dup["burst"]["problems"]), rep_dup["burst"]["problems"])
            self.assertEqual([s["segment"] for s in rep_dup["preserved_device_segments"]], ["burst"])

            # (2) --burst-read tone,mv overridden by --knob framedump_beauty_read=tone MUST succeed & publish!
            rc_kn, job_kn, rep_kn, man_kn, _rm_kn, dev_kn, seg_kn = _run_burst_case(
                "223344556677", burst_read="tone,mv", extra_args=["--knob", "framedump_beauty_read=tone"], duplicate_entry=False,
            )
            self.assertEqual(rc_kn, 0, rep_kn.get("burst", {}).get("problems"))
            self.assertEqual(man_kn["status"], "completed")
            self.assertEqual(rep_kn["props"]["debug.knobs.framedump_beauty_read"], "tone")
            self.assertEqual(rep_kn["burst"]["read"], "tone")
            self.assertFalse((dev_kn / seg_kn.lstrip("/")).exists())
            pub_kn = root / "pub_knob" / "dataset-manifest.json"
            res_kn = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_kn), "--include-rejected", "--out", str(pub_kn),
            ], capture_output=True, text=True)
            self.assertEqual(res_kn.returncode, 0, res_kn.stderr)
            doc_kn = json.loads(pub_kn.read_text(encoding="utf-8"))
            self.assertEqual(len(doc_kn["frames"]), 1)
            rel_kn = doc_kn["frames"][0]["tiers"]["32x16"]["tonemapped"]["path"].split(":", 2)[2]
            self.assertTrue((job_kn / rel_kn).is_file())

            # (3) Early-stopped burst (#86: requested 3 frames, stopped_by_request at 1 verified frame):
            #     CLI still returns 1 and finish_rc=1, ZERO problems, device segment IS removed,
            #     capture_manifest is completed, and verified frame remains publishable!
            rc_early, job_early, rep_early, man_early, _rm_early, dev_early, seg_early = _run_burst_case(
                "334455667788", burst_read="tone", extra_args=[], duplicate_entry=False,
                burst_count=3, summary_err="stopped_by_request",
            )
            self.assertEqual(rc_early, 1)
            self.assertEqual(rep_early["burst"]["finish_rc"], 1)
            self.assertEqual(rep_early["burst"]["problems"], [])
            self.assertEqual(man_early["status"], "completed")
            self.assertFalse((dev_early / seg_early.lstrip("/")).exists())
            pub_early = root / "pub_early" / "dataset-manifest.json"
            res_early = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_early), "--include-rejected", "--out", str(pub_early),
            ], capture_output=True, text=True)
            self.assertEqual(res_early.returncode, 0, res_early.stderr)
            self.assertEqual(len(json.loads(pub_early.read_text(encoding="utf-8"))["frames"]), 1)

            # (4) Unlisted present image `f0000000040.raw` present on device:
            #     (a) When tar exits 0 while omitting `f0000000040.raw`, BOTH full burst AND
            #         `stopped_by_request` early burst MUST fail closed, preserve device originals,
            #         leave capture_manifest `failed`, and be refused by `release.py manifest`!
            present_payload = _make_gi_raw(32, 16, 40)
            for jid_miss, b_cnt, s_err in (
                ("445566778899", 1, ""),
                ("5566778899aa", 3, "stopped_by_request"),
            ):
                rc_m, job_m, rep_m, man_m, rm_m, dev_m, seg_m = _run_burst_case(
                    jid_miss, burst_read="tone", extra_args=[], duplicate_entry=False,
                    burst_count=b_cnt, summary_err=s_err,
                    extra_device_files={"f0000000040.raw": present_payload},
                    tar_omit=("f0000000040.raw",),
                )
                self.assertEqual(rc_m, 1)
                self.assertEqual(man_m["status"], "failed")
                self.assertEqual(rm_m, [], f"must not delete device segment when present image omitted ({jid_miss})")
                self.assertEqual((dev_m / seg_m.lstrip("/") / "f0000000040.raw").read_bytes(), present_payload)
                self.assertTrue(rep_m["burst"]["problems"])
                self.assertEqual([s["segment"] for s in rep_m["preserved_device_segments"]], ["burst"])
                res_m = subprocess.run([
                    sys.executable, str(HERE / "release.py"), "manifest",
                    "--template", str(tpl), "--job", str(job_m), "--include-rejected",
                    "--out", str(root / f"pub_miss_{jid_miss}.json"),
                ], capture_output=True, text=True)
                self.assertNotEqual(res_m.returncode, 0)

            #     (b) Healthy controls with `f0000000040.raw` delivered intact (both full & early stop)
            #         pass full SHA-256 verification, delete device copy, and publish cleanly!
            for jid_ok, b_cnt, s_err, exp_rc in (
                ("66778899aabb", 1, "", 0),
                ("778899aabbcc", 3, "stopped_by_request", 1),
            ):
                rc_ok, job_ok, rep_ok, man_ok, _rm_ok, dev_ok, seg_ok = _run_burst_case(
                    jid_ok, burst_read="tone", extra_args=[], duplicate_entry=False,
                    burst_count=b_cnt, summary_err=s_err,
                    extra_device_files={"f0000000040.raw": present_payload},
                )
                self.assertEqual(rc_ok, exp_rc)
                self.assertEqual(rep_ok["burst"]["problems"], [])
                self.assertEqual(man_ok["status"], "completed")
                self.assertFalse((dev_ok / seg_ok.lstrip("/")).exists())
                res_ok = subprocess.run([
                    sys.executable, str(HERE / "release.py"), "manifest",
                    "--template", str(tpl), "--job", str(job_ok), "--include-rejected",
                    "--out", str(root / f"pub_ok_{jid_ok}.json"),
                ], capture_output=True, text=True)
                self.assertEqual(res_ok.returncode, 0, res_ok.stderr)

            # (5) BOTH `ls` (exit 0 + sentinel) AND `tar` (exit 0) silently omit `f0000000040.raw`:
            #     Because managed burst deletes ONLY verified files (`rm -f`) followed by `rmdir`
            #     (NEVER `rm -rf`), `rmdir` fails on the non-empty device segment, preserving
            #     `f0000000040.raw` intact, marking capture_manifest `failed`, recording repull
            #     instructions, and causing `release.py manifest` to refuse publication (both full
            #     and `stopped_by_request` early-stopped runs)!
            for jid_both, b_cnt, s_err in (
                ("8899aabbccdd", 1, ""),
                ("99aabbccddee", 3, "stopped_by_request"),
            ):
                rc_b, job_b, rep_b, man_b, rm_b, dev_b, seg_b = _run_burst_case(
                    jid_both, burst_read="tone", extra_args=[], duplicate_entry=False,
                    burst_count=b_cnt, summary_err=s_err,
                    extra_device_files={"f0000000040.raw": present_payload},
                    tar_omit=("f0000000040.raw",),
                    ls_omit=("f0000000040.raw",),
                )
                self.assertNotEqual(rc_b, 0)
                self.assertFalse(any(c.startswith("rm -rf ") for c in rm_b), f"must NEVER run rm -rf on burst: {rm_b}")
                self.assertEqual(man_b["status"], "failed")
                self.assertEqual((dev_b / seg_b.lstrip("/") / "f0000000040.raw").read_bytes(), present_payload)
                self.assertEqual([s["segment"] for s in rep_b["preserved_device_segments"]], ["burst"])
                self.assertIn("rmdir", rep_b["burst"].get("verify_error", ""))
                res_b = subprocess.run([
                    sys.executable, str(HERE / "release.py"), "manifest",
                    "--template", str(tpl), "--job", str(job_b), "--include-rejected",
                    "--out", str(root / f"pub_both_{jid_both}.json"),
                ], capture_output=True, text=True)
                self.assertNotEqual(res_b.returncode, 0)

    def test_rd_capture_early_disconnect_timeout_and_partial_frames(self):
        """Findings #1 & #2 (cc73cbbd): rd_capture MUST persist game-dir RDC path & repull command
        before motionevent UP / on rdtool cap TimeoutExpired, and MUST fail & preserve originals when
        rdtool cap returns nonzero / fewer than --frames captures."""
        import rd_capture

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rd_tool = root / "rdtool"
            rd_lib = root / "libVkLayer_GLES_RenderDoc.so"
            rd_tool.write_bytes(b"TOOL")
            rd_lib.write_bytes(b"LIB")
            game_rdc_path = "/data/user/0/com.miHoYo.Yuanshen/files/rd_frame41.rdc"
            rdc_bytes = b"RDC_FRAME_41_PAYLOAD_BYTES_0123456789"
            rdc_sha = hashlib.sha256(rdc_bytes).hexdigest()
            info_bytes = json.dumps({"frame": 41}).encode("utf-8")
            info_sha = hashlib.sha256(info_bytes).hexdigest()
            passes_bytes = b'[{"pass":0}]\n'
            passes_sha = hashlib.sha256(passes_bytes).hexdigest()
            cap_json_line = json.dumps({"capture_id": 0, "frame": 41, "path": game_rdc_path, "bytes": len(rdc_bytes)}) + "\n"

            class FakeTarP:
                def __init__(self, payload_dict, rc=0):
                    tf = tempfile.TemporaryFile()
                    tf.write(_make_tar_bytes(payload_dict))
                    tf.seek(0)
                    self.stdout = tf
                    self._rc = rc
                    self.returncode = None
                def poll(self):
                    return self.returncode
                def wait(self, timeout=None):
                    self.returncode = self._rc
                    return self._rc
                def kill(self):
                    self.returncode = -9

            class FakeCatP:
                def __init__(self, data, rc=0):
                    self.stdout = io.BytesIO(data)
                    self._rc = rc
                    self.returncode = None
                def poll(self):
                    return self.returncode
                def wait(self, timeout=None):
                    self.returncode = self._rc
                    return self._rc
                def kill(self):
                    self.returncode = -9

            for scenario in (
                "up_timeout_offline",
                "cap_timeout_with_stdout",
                "partial_frames_exit5",
                "rdtool_passes_fails",
                "staged_bitflip",
            ):
                rd_out = root / f"rd_{scenario}"
                rd_out.mkdir()
                rd_rm = []
                st = {"game_up": False, "offline": False, "rd_copied": False, "pre_teardown_rep": None}

                def _snapshot_disk_report():
                    dirs = list(rd_out.iterdir())
                    if dirs and (dirs[0] / "report.json").exists():
                        return json.loads((dirs[0] / "report.json").read_text(encoding="utf-8"))
                    return None

                class FakeRdCaseDev:
                    def __init__(self, _s):
                        pass
                    def prop(self, name):
                        if st["offline"]:
                            raise subprocess.TimeoutExpired(["adb", "shell", f"getprop {name}"], 30)
                        return ""
                    def shell(self, cmd, timeout=30, **_kw):
                        if "input motionevent UP" in cmd and st["pre_teardown_rep"] is None:
                            st["pre_teardown_rep"] = _snapshot_disk_report()
                        if st["offline"]:
                            raise subprocess.TimeoutExpired(["adb", "shell", cmd], 30)
                        if scenario == "up_timeout_offline" and "input motionevent UP" in cmd:
                            st["offline"] = True
                            raise subprocess.TimeoutExpired(["adb", "shell", cmd], 30)
                        if "am force-stop" in cmd:
                            st["game_up"] = False
                            return ""
                        if "dumpsys package" in cmd and "legacyNativeLibraryDir" in cmd:
                            return "/data/app/pkg/lib"
                        if "dumpsys package" in cmd:
                            return "versionName=5.0"
                        if "dumpsys power" in cmd:
                            return "mWakefulness=Awake"
                        if "getprop" in cmd:
                            return ""
                        if cmd.startswith("pidof "):
                            return "4321" if st["game_up"] else ""
                        return ""
                    def su(self, cmd, timeout=30, **_kw):
                        if st["offline"]:
                            raise subprocess.TimeoutExpired(["adb", "shell", "su", "-c", cmd], 30)
                        if "./rdtool passes " in cmd:
                            assert "| tail" not in cmd, f"tail pipeline hides rdtool passes exit code: {cmd}"
                            if scenario == "rdtool_passes_fails":
                                raise RuntimeError("rdtool passes exited 1")
                            return "pass 0\n"
                        if "./rdtool info " in cmd:
                            assert "| tail" not in cmd, f"tail pipeline hides rdtool info exit code: {cmd}"
                            return "textures=1\n"
                        if cmd.startswith("cp ") and "/cap0.rdc" in cmd:
                            st["rd_copied"] = True
                            return ""
                        if "grep -c " in cmd:
                            return "0" if "ls /data/app/pkg/lib/arm64" in cmd else "2"
                        if "sha256sum " in cmd and (".rdc" in cmd or "/cap0.rdc" in cmd):
                            target_tok = cmd.split()[-1].strip("'\"")
                            if scenario == "staged_bitflip" and "/cap0.rdc" in target_tok:
                                flipped_sha = hashlib.sha256(b"X" + rdc_bytes[1:]).hexdigest()
                                return f"{flipped_sha}  {target_tok}"
                            return f"{rdc_sha}  {target_tok}"
                        if "stat -c %s" in cmd:
                            return str(len(rdc_bytes))
                        if "find . -type f -exec sha256sum" in cmd:
                            return f"{info_sha}  ./info.json\n{passes_sha}  ./passes/passes.json\n"
                        if cmd.startswith("rm -rf /data/local/tmp/rd") or cmd.startswith("rm -f /data/user/"):
                            rd_rm.append(cmd)
                            return ""
                        return ""

                def _run_side(cmd, *args, **kwargs):
                    if isinstance(cmd, list) and cmd[:1] == ["tar"]:
                        dest_dir = cmd[cmd.index("-C") + 1]
                        with tarfile.open(fileobj=kwargs["stdin"], mode="r:") as tf:
                            tf.extractall(dest_dir)
                        return subprocess.CompletedProcess(cmd, 0)
                    if isinstance(cmd, list) and len(cmd) >= 4 and "rdtool cap" in str(cmd[-1]):
                        if scenario == "cap_timeout_with_stdout":
                            st["offline"] = True
                            # Real CPython subprocess.run(..., text=True) sets TimeoutExpired.stdout to bytes
                            raise subprocess.TimeoutExpired(cmd, 1200, output=cap_json_line.encode("utf-8"), stderr=b"")
                        if scenario == "partial_frames_exit5":
                            return subprocess.CompletedProcess(cmd, 5, stdout=cap_json_line, stderr="partial")
                        return subprocess.CompletedProcess(cmd, 0, stdout=cap_json_line, stderr="")
                    return subprocess.CompletedProcess(cmd, 0, stdout=b"\x89PNG", stderr=b"")

                def _popen_side(cmd, **_kw):
                    joined = " ".join(str(x) for x in cmd)
                    if "tar -C" in joined:
                        return FakeTarP({"info.json": info_bytes, "passes/passes.json": passes_bytes}, 0)
                    if "cat " in joined:
                        return FakeCatP(rdc_bytes, 0)
                    return FakeCatP(b"", 0)

                frames_arg = "2" if scenario == "partial_frames_exit5" else "1"
                with mock.patch.object(sys, "argv", [
                    "rd_capture.py", "TESTSER", "--rdtool", str(rd_tool), "--rdlib", str(rd_lib),
                    "--frames", frames_arg, "--settle", "0", "--clean",
                ]), \
                     mock.patch.dict(os.environ, {"PF_LOCK_FDS": "3", "PF_JOB_OUT": str(rd_out)}, clear=False), \
                     mock.patch.object(rd_capture.ab, "Dev", FakeRdCaseDev), \
                     mock.patch.object(rd_capture.subprocess, "run", side_effect=_run_side), \
                     mock.patch.object(rd_capture.subprocess, "Popen", side_effect=_popen_side), \
                     mock.patch.object(rd_capture.gi_enter, "enter_world", side_effect=lambda *_a, **_kw: (st.__setitem__("game_up", True) or (True, 1.0, 0))), \
                     mock.patch.object(rd_capture.gi_enter, "focus", side_effect=lambda *_a, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(["adb"], 30)) if st["offline"] else "com.miHoYo.Yuanshen"), \
                     mock.patch.object(rd_capture.time, "sleep", return_value=None):
                    rc_rd = rd_capture.main()
                run_dir = next(rd_out.iterdir())
                rep = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
                rd_dir_used = rep["device_rd_dir"]
                self.assertEqual(len(rep["captures"]), 1, scenario)
                cap0 = rep["captures"][0]
                if scenario in ("up_timeout_offline", "cap_timeout_with_stdout"):
                    # Must already be persisted on disk BEFORE motionevent UP / teardown!
                    pre = st["pre_teardown_rep"]
                    self.assertIsNotNone(pre, scenario)
                    self.assertEqual(len(pre["captures"]), 1, scenario)
                    self.assertEqual(pre["captures"][0]["preserved_rdc"], game_rdc_path, scenario)
                    self.assertIn(game_rdc_path, pre["captures"][0].get("rdc_repull_command", ""), scenario)
                    self.assertEqual(rc_rd, 2, scenario)
                    self.assertFalse(rep["restore"]["ok"], scenario)
                    self.assertFalse(st["rd_copied"], scenario)
                    self.assertEqual(rd_rm, [], scenario)
                    self.assertEqual(cap0["path"], game_rdc_path)
                    self.assertEqual(cap0["preserved_game_path"], game_rdc_path)
                    self.assertEqual(cap0["preserved_rdc"], game_rdc_path)
                    self.assertIn(game_rdc_path, cap0.get("rdc_repull_command", ""))
                    self.assertIn(game_rdc_path, rep.get("rdc_repull_command", ""))
                    self.assertEqual(rep["preserved_rdcs"][0]["device_path"], game_rdc_path)
                    self.assertEqual(rep["preserved_rdcs"][0]["bytes"], len(rdc_bytes))
                    self.assertNotIn("preserved_device_dir", rep)
                    self.assertIn("TimeoutExpired", rep.get("error", ""))

                    if scenario == "cap_timeout_with_stdout":
                        # Verify early-disconnect repull command (pre-SHA):
                        # (1) truncated transfer exiting 0 MUST fail & NOT occupy cap0_repull.rdc
                        # (2) same-length bit-flipped transfer exiting 0 MUST fail device sha256sum check
                        # (3) device sha256sum failure MUST fail closed
                        # (4) once device recovers, retrying the EXACT SAME command succeeds and commits cap0_repull.rdc!
                        repull_early = cap0["rdc_repull_command"].replace("<SERIAL>", "TESTSER")
                        self.assertIn(str(len(rdc_bytes)), repull_early)
                        self.assertIn("sha256sum", repull_early)
                        p_trunc = root / "early_trunc.bin"
                        p_corrupt = root / "early_corrupt.bin"
                        p_full = root / "early_full.bin"
                        p_trunc.write_bytes(rdc_bytes[:10])
                        p_corrupt.write_bytes(b"X" + rdc_bytes[1:])
                        p_full.write_bytes(rdc_bytes)
                        for mode_name, cat_file, sha_ok in (
                            ("truncated_exit0", p_trunc, True),
                            ("same_len_corrupt", p_corrupt, True),
                            ("device_sha_fail", p_full, False),
                        ):
                            bdir = root / f"bin_early_{mode_name}"
                            bdir.mkdir()
                            sha_branch = (
                                f'printf "%s  %s\\n" {shlex.quote(rdc_sha)} {shlex.quote(game_rdc_path)}; exit 0'
                                if sha_ok else "exit 1"
                            )
                            (bdir / "adb").write_text(
                                "#!/bin/sh\n"
                                'if [ "$3" = "exec-out" ]; then '
                                f"cat {shlex.quote(str(cat_file))}; exit 0; fi\n"
                                'if [ "$3" = "shell" ]; then '
                                f"{sha_branch}; fi\n"
                                "exit 9\n",
                                encoding="utf-8",
                            )
                            (bdir / "adb").chmod(0o755)
                            env_m = dict(os.environ, PATH=f"{bdir}:{os.environ.get('PATH', '')}")
                            res_m = subprocess.run(["/bin/sh", "-c", repull_early], env=env_m, capture_output=True, text=True)
                            self.assertNotEqual(res_m.returncode, 0, (mode_name, res_m.stdout, res_m.stderr))
                            self.assertFalse((run_dir / "cap0_repull.rdc").exists(), f"{mode_name} occupied final path")
                            self.assertEqual(list(run_dir.glob("cap0_repull.rdc.tmp.*")), [], mode_name)

                        # Direct retry after recovery succeeds cleanly!
                        bdir_ok = root / "bin_early_recover"
                        bdir_ok.mkdir()
                        (bdir_ok / "adb").write_text(
                            "#!/bin/sh\n"
                            'if [ "$3" = "exec-out" ]; then '
                            f"cat {shlex.quote(str(p_full))}; exit 0; fi\n"
                            'if [ "$3" = "shell" ]; then '
                            f'printf "%s  %s\\n" {shlex.quote(rdc_sha)} {shlex.quote(game_rdc_path)}; exit 0; fi\n'
                            "exit 9\n",
                            encoding="utf-8",
                        )
                        (bdir_ok / "adb").chmod(0o755)
                        env_ok_e = dict(os.environ, PATH=f"{bdir_ok}:{os.environ.get('PATH', '')}")
                        res_rec = subprocess.run(["/bin/sh", "-c", repull_early], env=env_ok_e, capture_output=True, text=True)
                        self.assertEqual(res_rec.returncode, 0, (res_rec.stdout, res_rec.stderr))
                        self.assertEqual((run_dir / "cap0_repull.rdc").read_bytes(), rdc_bytes)
                        # Subsequent duplicate run refuses to overwrite!
                        res_dup_e = subprocess.run(["/bin/sh", "-c", repull_early], env=env_ok_e, capture_output=True, text=True)
                        self.assertEqual(res_dup_e.returncode, 2)
                        self.assertEqual((run_dir / "cap0_repull.rdc").read_bytes(), rdc_bytes)
                elif scenario == "partial_frames_exit5":
                    # partial_frames_exit5: cap0 pulled & verified locally, BUT rc=1 & NO --clean deletion!
                    self.assertEqual(rc_rd, 1)
                    self.assertTrue(rep["restore"]["ok"])
                    self.assertEqual(rep["cap_exit"], 5)
                    self.assertIn("1/2", rep.get("error", ""))
                    self.assertTrue(cap0["pulled"])
                    self.assertTrue(cap0["rdc_pulled"]["ok"])
                    self.assertEqual((run_dir / "cap0.rdc").read_bytes(), rdc_bytes)
                    self.assertEqual(rd_rm, [], f"--clean deleted originals on cap_exit=5 partial frames: {rd_rm}")
                    self.assertEqual(rep.get("preserved_device_dir"), rd_dir_used)
                    self.assertEqual(cap0.get("preserved_game_path"), game_rdc_path)

                    # Running the emitted rdc_repull_command when adb fails MUST NOT truncate verified cap0.rdc!
                    repull_cmd = cap0["rdc_repull_command"].replace("<SERIAL>", "TESTSER")
                    bin_fail = root / "bin_adb_fail"
                    bin_fail.mkdir()
                    adb_fail = bin_fail / "adb"
                    adb_fail.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
                    adb_fail.chmod(0o755)
                    env_fail = dict(os.environ, PATH=f"{bin_fail}:{os.environ.get('PATH', '')}")
                    res_fail = subprocess.run(["/bin/sh", "-c", repull_cmd], env=env_fail, capture_output=True, text=True)
                    self.assertNotEqual(res_fail.returncode, 0)
                    self.assertEqual((run_dir / "cap0.rdc").read_bytes(), rdc_bytes, "verified cap0.rdc must not be truncated")
                    self.assertFalse((run_dir / "cap0_repull.rdc").exists())
                    self.assertEqual(list(run_dir.glob("cap0_repull.rdc.tmp.*")), [])

                    # Running the emitted rdc_repull_command with working adb writes to cap0_repull.rdc with sha256 check,
                    # leaving cap0.rdc intact, and a second run refuses to overwrite cap0_repull.rdc!
                    bin_ok = root / "bin_adb_ok"
                    bin_ok.mkdir()
                    payload_file = root / "rdc_payload.bin"
                    payload_file.write_bytes(rdc_bytes)
                    adb_ok = bin_ok / "adb"
                    adb_ok.write_text(f"#!/bin/sh\ncat {shlex.quote(str(payload_file))}\n", encoding="utf-8")
                    adb_ok.chmod(0o755)
                    env_ok = dict(os.environ, PATH=f"{bin_ok}:{os.environ.get('PATH', '')}")
                    res_ok = subprocess.run(["/bin/sh", "-c", repull_cmd], env=env_ok, capture_output=True, text=True)
                    self.assertEqual(res_ok.returncode, 0, res_ok.stderr)
                    self.assertEqual((run_dir / "cap0_repull.rdc").read_bytes(), rdc_bytes)
                    self.assertEqual((run_dir / "cap0.rdc").read_bytes(), rdc_bytes)
                    res_dup = subprocess.run(["/bin/sh", "-c", repull_cmd], env=env_fail, capture_output=True, text=True)
                    self.assertEqual(res_dup.returncode, 2)
                    self.assertEqual((run_dir / "cap0_repull.rdc").read_bytes(), rdc_bytes)
                    self.assertEqual((run_dir / "cap0.rdc").read_bytes(), rdc_bytes)
                elif scenario == "staged_bitflip":
                    # Device cp flips 1 bit in staged copy (same length) -> MUST reject, preserve game original,
                    # keep repull pointing at game original, and NEVER run --clean rm!
                    self.assertEqual(rc_rd, 1)
                    self.assertTrue(rep["restore"]["ok"])
                    self.assertIn("staged RDC mismatch", rep.get("error", ""))
                    self.assertNotIn("phone_path", cap0)
                    self.assertEqual(cap0.get("source_sha256"), rdc_sha)
                    self.assertEqual(cap0.get("preserved_rdc"), game_rdc_path)
                    self.assertIn(game_rdc_path, cap0.get("rdc_repull_command", ""))
                    self.assertIn(rdc_sha, cap0.get("rdc_repull_command", ""))
                    self.assertEqual(rd_rm, [], f"--clean deleted game original after staged bitflip: {rd_rm}")
                else:
                    # rdtool_passes_fails: non-zero exit not masked by tail; rc=1 & originals preserved
                    self.assertEqual(rc_rd, 1)
                    self.assertTrue(rep["restore"]["ok"])
                    self.assertFalse(cap0["pulled"])
                    self.assertIn("rdtool passes exited 1", cap0.get("pull_error", ""))
                    self.assertEqual(rd_rm, [], f"--clean deleted originals on rdtool passes failure: {rd_rm}")
                    self.assertEqual(rep.get("preserved_device_dir"), rd_dir_used)
                    self.assertEqual(cap0.get("preserved_game_path"), game_rdc_path)

    def test_beauty_batch_run_dir_enforces_staged_report_sha256_verification(self):
        import beauty_batch
        import copy
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job_dir = root / "aa11bb22cc77"
            run_dir = job_dir / "gi_replay_staged_qc_test"
            run = capture_run.CaptureRun.open(
                run_dir=str(run_dir),
                prefix="gi_replay",
                script="gi_replay.py",
                package="com.miHoYo.Yuanshen",
            )
            seg_dir = run_dir / "replay" / "b0"
            seg_dir.mkdir(parents=True)
            chans = ("t_a0", "l_a0", "g_a3", "g_a1")
            raw_files = []
            raw_paths = []
            seg_evidence = {}
            for ch in chans:
                name = f"f0000000041_replay_{ch}_32x16.raw"
                data = _make_gi_raw(32, 16, 41)
                p = seg_dir / name
                p.write_bytes(data)
                sha = hashlib.sha256(data).hexdigest()
                raw_files.append(name)
                raw_paths.append(str(p))
                seg_evidence[name] = {"bytes": len(data), "sha256": sha}
            replay_json = json.dumps({
                "frame": 41, "fence_ok": True, "files": raw_files,
                "passes": {"gbuf": True, "light": True, "tone": True},
            }).encode("utf-8")
            rp = seg_dir / "b0_replay.json"
            rp.write_bytes(replay_json)
            run.record_frame(41, segment="b0", replay_path=str(rp), raw_paths=raw_paths)
            report_doc = {
                "run_id": run.run_id,
                "pkg": "com.miHoYo.Yuanshen",
                "scene": "轮次目录双重核验",
                "heights": "16",
                "props": {},
                "batch": {
                    "staged": True,
                    "frames": [{
                        "label": "b0", "frame": 41, "committed": True, "files": seg_evidence,
                    }],
                },
            }
            run.finalize(ok=True)
            report_doc = run.write_report(report_doc)
            run.close()

            # Baseline: passing run_dir directly to beauty_batch.qc_and_manifest succeeds!
            qc_ok = root / "qc_ok"
            beauty_batch.qc_and_manifest(
                str(run_dir), str(qc_ok), "aa11bb22cc77", "轮次目录双重核验",
                "ds-staged-qc-ok", "ds-staged-qc", "v1", expect_tiers=1, make_sheets=False,
            )
            self.assertTrue((qc_ok / "qc_summary.json").is_file())

            # Tamper ONLY report.json's sha256 for one raw in committed segment b0 (capture_manifest.json & raw untouched):
            # Passing run_dir directly MUST fail closed just like replay/ and release_manifest!
            tampered = copy.deepcopy(report_doc)
            first_raw = raw_files[0]
            tampered["batch"]["frames"][0]["files"][first_raw]["sha256"] = "0" * 64
            (run_dir / "report.json").write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx_run:
                beauty_batch.qc_and_manifest(
                    str(run_dir), str(root / "qc_fail_run"), "aa11bb22cc77", "轮次目录双重核验",
                    "ds-staged-qc-fail", "ds-staged-qc", "v1", expect_tiers=1, make_sheets=False,
                )
            self.assertIn("capture digest mismatch", str(ctx_run.exception).lower())
            with self.assertRaises(ValueError):
                beauty_batch.qc_and_manifest(
                    str(run_dir / "replay"), str(root / "qc_fail_replay"), "aa11bb22cc77", "轮次目录双重核验",
                    "ds-staged-qc-fail2", "ds-staged-qc", "v1", expect_tiers=1, make_sheets=False,
                )

    def test_verify_segment_metadata_sorts_index_by_seq_and_rejects_bad_seq(self):
        """Async DROP_SLOT_BUSY rows can appear out of file-line order in index.csv, but seq order is monotonic."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seg = root / "seg_1"
            seg.mkdir()
            (seg / "summary.json").write_text(
                json.dumps({"label": "r1_seg_1", "first_frame": 3320, "last_frame": 3324}),
                encoding="utf-8",
            )
            (seg / "f0000003321_replay_a0_32x16.raw").write_bytes(b"\x00" * 16)
            (seg / "replay.json").write_text(
                json.dumps({"frame": 3321, "fence_ok": True, "files": ["f0000003321_replay_a0_32x16.raw"]}),
                encoding="utf-8",
            )
            # Present thread wrote seq=3 (DROP_SLOT_BUSY) before async writer flushed seq=1,2.
            (seg / "index.csv").write_text(
                "seq,frame,t_ns,dt_ns,gap_before,file,write_us\n"
                "0,3320,1000,33,0,f0000003320.raw,4000\n"
                "3,3323,1100,33,0,DROP_SLOT_BUSY,0\n"
                "1,3321,1033,33,0,f0000003321.raw,3500\n"
                "2,3322,1066,33,0,f0000003322.raw,2000\n"
                "4,3324,1133,33,1,f0000003324.raw,2500\n",
                encoding="utf-8",
            )
            capture_run.verify_segment_metadata(
                seg, "seg_1", 3321, dev_label="r1_seg_1", require_last_frame=False, require_index=True,
                expected_files=["f0000003321_replay_a0_32x16.raw"],
            )

            # Duplicate seq must be rejected.
            (seg / "index.csv").write_text(
                "seq,frame,t_ns,dt_ns,gap_before,file,write_us\n"
                "0,3320,1000,33,0,f0000003320.raw,4000\n"
                "1,3321,1033,33,0,f0000003321.raw,3500\n"
                "1,3322,1066,33,0,f0000003322.raw,2000\n",
                encoding="utf-8",
            )
            with self.assertRaises(capture_run.CaptureRunError) as ctx:
                capture_run.verify_segment_metadata(seg, "seg_1", 3321, dev_label="r1_seg_1", require_last_frame=False, require_index=True)
            self.assertIn("duplicate seq", str(ctx.exception))

            # Negative seq must be rejected.
            (seg / "index.csv").write_text(
                "seq,frame,t_ns,dt_ns,gap_before,file,write_us\n"
                "-1,3320,1000,33,0,f0000003320.raw,4000\n"
                "0,3321,1033,33,0,f0000003321.raw,3500\n",
                encoding="utf-8",
            )
            with self.assertRaises(capture_run.CaptureRunError) as ctx:
                capture_run.verify_segment_metadata(seg, "seg_1", 3321, dev_label="r1_seg_1", require_last_frame=False, require_index=True)
            self.assertIn("negative seq", str(ctx.exception))

            # Missing seq on a valid frame row must be rejected.
            (seg / "index.csv").write_text(
                "seq,frame,t_ns,dt_ns,gap_before,file,write_us\n"
                "0,3320,1000,33,0,f0000003320.raw,4000\n"
                ",3321,1033,33,0,f0000003321.raw,3500\n",
                encoding="utf-8",
            )
            with self.assertRaises(capture_run.CaptureRunError) as ctx:
                capture_run.verify_segment_metadata(seg, "seg_1", 3321, dev_label="r1_seg_1", require_last_frame=False, require_index=True)
            self.assertIn("missing seq", str(ctx.exception))

            # Non-monotonic frames even after sorting by seq must be rejected.
            (seg / "index.csv").write_text(
                "seq,frame,t_ns,dt_ns,gap_before,file,write_us\n"
                "0,3320,1000,33,0,f0000003320.raw,4000\n"
                "1,3322,1033,33,0,f0000003322.raw,3500\n"
                "2,3321,1066,33,0,f0000003321.raw,2000\n",
                encoding="utf-8",
            )
            with self.assertRaises(capture_run.CaptureRunError) as ctx:
                capture_run.verify_segment_metadata(seg, "seg_1", 3321, dev_label="r1_seg_1", require_last_frame=False, require_index=True)
            self.assertIn("not strictly increasing", str(ctx.exception))

            # Without a seq column, out-of-order file rows must still be rejected.
            (seg / "index.csv").write_text(
                "frame,t_ns,dt_ns\n"
                "3320,1000,33\n"
                "3322,1066,33\n"
                "3321,1033,33\n",
                encoding="utf-8",
            )
            with self.assertRaises(capture_run.CaptureRunError) as ctx:
                capture_run.verify_segment_metadata(seg, "seg_1", 3321, dev_label="r1_seg_1", require_last_frame=False, require_index=True)
            self.assertIn("not strictly increasing", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
