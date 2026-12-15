"""Unit and capture-level regression tests for yh_replay.pull_files() staging, verification, chunking, and cleanup."""

import argparse
import hashlib
import json
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import yh_replay


def _make_raw(w, h, *, depth=False, seed=1):
    # Non-constant valid 4-byte/px raw (B10G11R11 or D24S8)
    out = bytearray(w * h * 4)
    for y in range(h):
        for x in range(w):
            v = ((x * 37 + y * 91 + seed * 17) & 0x3FF) + 1
            if depth:
                word = (v << 12) & 0x00FFFFFF
            else:
                # Valid finite B10G11R11 (exp=15 -> 1.0..2.0)
                word = ((15 << 6) | (v & 0x3F)) | (((15 << 6) | ((v + 7) & 0x3F)) << 11) | (((15 << 5) | (v & 0x1F)) << 22)
            struct.pack_into("<I", out, (y * w + x) * 4, word)
    return bytes(out)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class _FakeDeviceFS:
    """Simulated Android device filesystem supporting stat, sha256sum, cp, chmod, rm, ls, cat, test, and adb pull."""

    def __init__(self, root_dir, *, flip_raw_bit=False, fail_cp_enospc=False, fail_stage_rm=False, fail_adb_pull=False,
                 include_present_raw=False, fail_strict_ls_partial=False):
        self.root = Path(root_dir)
        self.flip_raw_bit = flip_raw_bit
        self.fail_cp_enospc = fail_cp_enospc
        self.fail_stage_rm = fail_stage_rm
        self.fail_adb_pull = fail_adb_pull
        self.include_present_raw = include_present_raw
        self.fail_strict_ls_partial = fail_strict_ls_partial
        self.adb_shell_args = []
        self.stage_dirs_seen = []
        self.props = {}
        self.base = None
        self.stopped = False
        self.burst_mode = False
        self.burst_populated = False
        self.seg_populated = {}
        self.raw_digests = {}

    def map_path(self, dev_path):
        rel = dev_path.lstrip("/")
        p = self.root / rel
        return p

    def _populate_burst(self, bdir):
        d = self.map_path(bdir)
        d.mkdir(parents=True, exist_ok=True)
        rows = ["seq,frame,t_ns,dt_ns,gap_before,file,write_us"]
        t0 = 1_000_000_000
        for idx, fnum in enumerate((40, 41)):
            ts = t0 + idx * 33_000_000
            dt = 33_000_000
            rows.append(f"{idx},{fnum},{ts},{dt},0,f{fnum:010d}.replay.json,100")
            files = []
            for h, w in ((16, 32), (32, 64)):
                for att in (0, 4):
                    name = f"f{fnum:010d}_replay_a{att}_{w}x{h}.raw"
                    payload = _make_raw(w, h, depth=(att == 4), seed=fnum + att + h)
                    (d / name).write_bytes(payload)
                    self.raw_digests[f"{bdir}/{name}"] = _sha(payload)
                    files.append(name)
            manifest = {
                "frame": fnum,
                "present_ns": ts,
                "interval_ns": dt,
                "fence_ok": True,
                "files": files,
            }
            (d / f"f{fnum:010d}.replay.json").write_text(json.dumps(manifest), encoding="utf-8")
        (d / "index.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        (d / "summary.json").write_text(json.dumps({
            "label": "burst",
            "planned_presents": 2,
            "captured": 2,
            "dropped_slot_busy": 0,
            "skipped_other": 0,
            "first_frame": 40,
            "last_frame": 41,
            "replay_frames_written": 2,
            "replay_bytes_written": 40960,
            "err": "",
        }), encoding="utf-8")

    def _populate_segment(self, seg_dir, fnum=40):
        d = self.map_path(seg_dir)
        d.mkdir(parents=True, exist_ok=True)
        files = []
        for h, w in ((16, 32), (32, 64)):
            for att in (0, 4):
                name = f"f{fnum:010d}_replay_a{att}_{w}x{h}.raw"
                payload = _make_raw(w, h, depth=(att == 4), seed=fnum + att + h)
                (d / name).write_bytes(payload)
                self.raw_digests[f"{seg_dir}/{name}"] = _sha(payload)
                files.append(name)
        (d / "replay.json").write_text(json.dumps({"frame": fnum, "fence_ok": True, "files": files}), encoding="utf-8")
        (d / "summary.json").write_text(json.dumps({"captured": 1, "err": ""}), encoding="utf-8")
        if self.include_present_raw:
            pname = f"f{fnum:010d}.raw"
            ppayload = _make_raw(32, 16, depth=False, seed=99)
            (d / pname).write_bytes(ppayload)
            self.raw_digests[f"{seg_dir}/{pname}"] = _sha(ppayload)

    def _exec_root_step(self, step):
        tokens = shlex.split(step)
        if not tokens:
            return ""
        op = tokens[0]
        if op == "mkdir":
            for t in tokens[1:]:
                if t == "-p":
                    continue
                if t.startswith("/data/local/tmp/yh_pull_"):
                    self.stage_dirs_seen.append(t)
                self.map_path(t).mkdir(parents=True, exist_ok=True)
            return ""
        if op == "chmod":
            return ""
        if op == "cp":
            if self.fail_cp_enospc:
                raise subprocess.CalledProcessError(1, ["adb"], stderr=b"cp: No space left on device (ENOSPC)")
            args = [t for t in tokens[1:] if t != "-f"]
            dst_dir = self.map_path(args[-1])
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src in args[:-1]:
                sp = self.map_path(src)
                shutil.copy2(sp, dst_dir / sp.name)
            return ""
        if op == "rm":
            targets = [t for t in tokens[1:] if t not in ("-rf", "-f", "-r")]
            for t in targets:
                if self.fail_stage_rm and t.startswith("/data/local/tmp/yh_pull_"):
                    raise subprocess.CalledProcessError(1, ["adb"], stderr=b"rm: Permission denied")
                p = self.map_path(t)
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                elif p.exists():
                    p.unlink()
            return ""
        if op == "test":
            if tokens[1] == "!" and tokens[2] == "-e":
                exists = self.map_path(tokens[3]).exists()
                if exists:
                    raise subprocess.CalledProcessError(1, ["adb"])
                return ""
            if tokens[1] == "-e":
                if not self.map_path(tokens[2]).exists():
                    raise subprocess.CalledProcessError(1, ["adb"])
                return ""
        if op == "echo":
            return " ".join(tokens[1:])
        if op == "cat":
            return self.map_path(tokens[1]).read_text(encoding="utf-8")
        if op == "ls":
            p = self.map_path(tokens[1])
            if not p.is_dir():
                return ""
            entries = sorted(x.name for x in p.iterdir())
            if self.fail_strict_ls_partial and getattr(self, "_in_strict_root", False):
                partial = [n for n in entries if not (n.startswith("f") and n.endswith(".raw") and "_replay_" not in n)]
                raise subprocess.CalledProcessError(
                    1, ["adb"], output=("\n".join(partial)).encode("utf-8"), stderr=b"ls: I/O error"
                )
            return "\n".join(entries)
        if op == "true":
            return ""
        raise AssertionError(f"unsupported fake root op: {step!r}")

    def run_root(self, inner):
        mark_suf = "; echo __hgamey_done__$?"
        has_mark = inner.endswith(mark_suf)
        if has_mark:
            inner = inner[:-len(mark_suf)].strip()
        # Support `cd <dir> && stat -c '%s %n' ...` and `cd <dir> && sha256sum ...`
        if inner.startswith("cd ") and " && " in inner:
            cd_part, rest = inner.split(" && ", 1)
            cwd = self.map_path(shlex.split(cd_part)[1])
            rest_toks = shlex.split(rest)
            if rest_toks[0] == "stat":
                # stat -c '%s %n' f1 f2 ...
                names = rest_toks[3:]
                lines = []
                for n in names:
                    p = cwd / n
                    if not p.is_file():
                        raise subprocess.CalledProcessError(1, ["adb"], stderr=f"stat: {n}: No such file".encode())
                    lines.append(f"{p.stat().st_size} {n}")
                return "\n".join(lines)
            if rest_toks[0] == "sha256sum":
                names = rest_toks[1:]
                lines = []
                for n in names:
                    p = cwd / n
                    if not p.is_file():
                        raise subprocess.CalledProcessError(1, ["adb"], stderr=f"sha256sum: {n}: No such file".encode())
                    lines.append(f"{_sha(p.read_bytes())}  {n}")
                return "\n".join(lines)
        # Support `... || true` fallback (e.g. `test -e .../refused.json && echo yes || true`)
        allow_fail = False
        if "2>/dev/null || true" in inner:
            inner = inner.replace("2>/dev/null || true", "").strip()
            allow_fail = True
        elif inner.endswith(" || true"):
            inner = inner[:-len(" || true")].strip()
            allow_fail = True
        out = ""
        self._in_strict_root = not allow_fail
        try:
            for part in inner.split(" && "):
                out = self._exec_root_step(part.strip())
        except subprocess.CalledProcessError:
            if allow_fail:
                return ""
            raise
        finally:
            self._in_strict_root = False
        if has_mark:
            return f"{out}\n__hgamey_done__0"
        return out

    def fake_adb(self, serial, *args, binary=False, timeout=90):
        if args[:2] == ("exec-out", "screencap -p"):
            return b"\x89PNG\r\n\x1a\n" if binary else ""
        if args[0] == "shell":
            cmd = args[1]
            self.adb_shell_args.append(cmd)
            if cmd.startswith("getprop "):
                return self.props.get(cmd.split()[1], "")
            if cmd.startswith("setprop "):
                for part in cmd.split(" && "):
                    toks = shlex.split(part.strip())
                    if len(toks) >= 3 and toks[0] == "setprop":
                        k, v = toks[1], toks[2]
                        self.props[k] = v
                        if k == "debug.knobs.framedump_dir":
                            self.base = v
                        elif k == "debug.knobs.framedump_go" and v not in ("", "0") and self.base:
                            if v == "burst" or v.endswith("_burst"):
                                self._populate_burst(f"{self.base}/{v}")
                                self.burst_populated = True
                            else:
                                self._populate_segment(f"{self.base}/{v}")
                                self.seg_populated[v] = True
                return ""
            if cmd.startswith("pidof "):
                return "" if self.stopped else "12345"
            if cmd.startswith("wm size"):
                return "Physical size: 1272x2800"
            if cmd.startswith("input "):
                return ""
            if cmd.startswith("su -c "):
                inner = shlex.split(cmd)[2]
                return self.run_root(inner)
        raise AssertionError(f"unexpected adb call: {args!r}")

    def fake_run(self, cmd, **kwargs):
        if len(cmd) >= 3 and cmd[1] == "gray-layer" and cmd[2] == "session-status":
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"state": "ready"}), stderr="")
        if len(cmd) >= 3 and cmd[1] == "gray-layer" and cmd[2] == "session-stop":
            self.stopped = True
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"status": "completed"}), stderr="")
        if cmd[:2] == ["adb", "-s"] and len(cmd) >= 6 and cmd[3] == "pull":
            stage_src, dst = cmd[4], Path(cmd[5])
            if self.fail_adb_pull:
                (dst / "partial.raw").write_bytes(b"TRUNC")
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="protocol fault")
            stage_dir = self.map_path(stage_src[:-2])
            flipped = False
            for src in sorted(stage_dir.iterdir()):
                data = bytearray(src.read_bytes())
                if self.flip_raw_bit and src.name.endswith(".raw") and not flipped:
                    data[0] ^= 0x01  # 1-bit flip, identical length
                    flipped = True
                (dst / src.name).write_bytes(bytes(data))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected subprocess.run: {cmd!r}")


def _capture_args(burst=0, frames=1):
    return argparse.Namespace(
        serial="DEV123",
        so=None,
        scene="测试场景",
        sig="3c1aa2d4cfdfbccc",
        heights=[16, 32],
        atts="0,4",
        probe=False,
        compare_source=False,
        keep_presents=False,
        stay_title=True,
        enter_wait=0,
        enter_tap=None,
        ingame_wait=0,
        frames=frames,
        burst=burst,
        burst_motion="static",
        pre_walk=0,
        interval=0,
        walk=False,
        n=16,
        knob=[],
        session_seconds=60,
    )


class _FakeSessionProc:
    def __init__(self, ctrl_dir, fs):
        self._ctrl = Path(ctrl_dir)
        self._fs = fs
        self.returncode = None

    def poll(self):
        return self.returncode

    def send_signal(self, _sig):
        self.terminate()

    def terminate(self):
        self._fs.stopped = True
        self.returncode = 0
        (self._ctrl / "session-control.json").write_text(
            json.dumps({"recovery": {"status": "reported_complete"}}), encoding="utf-8"
        )

    def wait(self, timeout=None):
        self.terminate()
        return 0

    def kill(self):
        self.terminate()


def _run_capture_with_fs(work, fs, args):
    out_dir = work / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    def fake_popen(cmd, **kwargs):
        ctrl_idx = cmd.index("--out") + 1
        ctrl = Path(cmd[ctrl_idx])
        ctrl.mkdir(parents=True, exist_ok=True)
        (ctrl / "session-control.json").write_text(json.dumps({"state": "ready"}), encoding="utf-8")
        return _FakeSessionProc(ctrl, fs)

    with mock.patch.object(yh_replay, "adb", side_effect=fs.fake_adb), \
         mock.patch.object(yh_replay.subprocess, "run", side_effect=fs.fake_run), \
         mock.patch.object(yh_replay.subprocess, "Popen", side_effect=fake_popen), \
         mock.patch.object(yh_replay.replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
         mock.patch.object(yh_replay.replay, "lock_fds", return_value=()), \
         mock.patch.object(yh_replay.time, "sleep", return_value=None):
        rc = yh_replay.capture(args, out_dir)
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    return rc, report, out_dir


class YhFastPullTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.work = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_burst_bit_flip_detected_and_preserves_original_device_segment(self):
        # Control: clean burst succeeds and removes device originals.
        fs_ok = _FakeDeviceFS(self.work / "dev_ok")
        rc_ok, rep_ok, _ = _run_capture_with_fs(self.work / "run_ok", fs_ok, _capture_args(burst=2))
        self.assertEqual(rc_ok, 0)
        self.assertTrue(rep_ok["restored"])
        self.assertEqual(len(rep_ok["frames"]), 2)
        self.assertNotIn("preserved_device_dir", rep_ok)

        # Bit-flip: 1 bit flipped in a pulled raw (same byte length, adb pull rc=0) -> fail & preserve originals!
        fs_bad = _FakeDeviceFS(self.work / "dev_bad", flip_raw_bit=True)
        rc_bad, rep_bad, _ = _run_capture_with_fs(self.work / "run_bad", fs_bad, _capture_args(burst=2))
        self.assertEqual(rc_bad, 1)
        self.assertIn("sha256 mismatch", rep_bad.get("error", ""))
        preserved = rep_bad.get("preserved_device_dir")
        self.assertTrue(preserved)
        # All original burst raws must still exist on device with original uncorrupted SHA-256
        for dev_path, orig_sha in fs_bad.raw_digests.items():
            p = fs_bad.map_path(dev_path)
            self.assertTrue(p.is_file(), f"missing preserved original {dev_path}")
            self.assertEqual(_sha(p.read_bytes()), orig_sha)

    def test_non_burst_stage_cp_enospc_preserves_device_original_and_reports_path(self):
        fs = _FakeDeviceFS(self.work / "dev_enospc", fail_cp_enospc=True)
        rc, rep, _ = _run_capture_with_fs(self.work / "run_enospc", fs, _capture_args(burst=0, frames=1))
        self.assertEqual(rc, 1)
        self.assertEqual(rep["frames"], [])
        self.assertIn("ENOSPC", rep.get("error", ""))
        preserved = rep.get("preserved_device_dir")
        self.assertTrue(preserved)
        self.assertGreater(len(fs.raw_digests), 0)
        for dev_path, orig_sha in fs.raw_digests.items():
            self.assertTrue(dev_path.startswith(preserved + "/"))
            p = fs.map_path(dev_path)
            self.assertTrue(p.is_file(), f"lost unique device original {dev_path}")
            self.assertEqual(_sha(p.read_bytes()), orig_sha)

    def test_pull_1002_burst_metadata_files_chunks_commands_below_arg_limit(self):
        fs = _FakeDeviceFS(self.work / "dev_1000")
        bdir = "/data/data/com.hottagames.yh.laohu/files/yh_replay_12345/burst"
        d = fs.map_path(bdir)
        d.mkdir(parents=True, exist_ok=True)
        names = ["index.csv", "summary.json"] + [f"f{i:010d}.replay.json" for i in range(1, 1001)]
        expected_sha = {}
        for n in names:
            payload = f'{{"file":"{n}"}}\n'.encode("utf-8")
            (d / n).write_bytes(payload)
            expected_sha[n] = _sha(payload)

        out = self.work / "local_1000"
        with mock.patch.object(yh_replay, "adb", side_effect=fs.fake_adb), \
             mock.patch.object(yh_replay.subprocess, "run", side_effect=fs.fake_run):
            yh_replay.pull_files("DEV123", bdir, out, names)

        # Every single adb shell argument must remain well below Linux MAX_ARG_STRLEN (128 KiB).
        max_arg = max(len(c.encode("utf-8")) for c in fs.adb_shell_args)
        self.assertLess(max_arg, 32768)
        self.assertEqual(len(list(out.iterdir())), 1002)
        for n, want in expected_sha.items():
            self.assertEqual(_sha((out / n).read_bytes()), want)
        # Stage directory must have been cleaned up
        self.assertEqual(len(fs.stage_dirs_seen), 1)
        self.assertFalse(fs.map_path(fs.stage_dirs_seen[0]).exists())

    def test_stage_cleanup_failure_marks_unrestored_and_preserves_primary_error(self):
        # Case A: transfer succeeds, only rm -rf stage fails -> non-zero exit, restored=False, stage_cleanup_errors logged
        fs_rm = _FakeDeviceFS(self.work / "dev_rm", fail_stage_rm=True)
        rc_rm, rep_rm, _ = _run_capture_with_fs(self.work / "run_rm", fs_rm, _capture_args(burst=2))
        self.assertEqual(rc_rm, 1)
        self.assertFalse(rep_rm["restored"])
        self.assertTrue(rep_rm.get("stage_cleanup_errors"))
        self.assertIn("stage_dir", rep_rm["stage_cleanup_errors"][0])
        self.assertIn("failed to clean device stage dir", rep_rm.get("error", ""))

        # Case B: adb pull fails AND rm -rf stage fails -> primary transfer error preserved + stage_cleanup_errors recorded
        fs_both = _FakeDeviceFS(self.work / "dev_both", fail_adb_pull=True, fail_stage_rm=True)
        rc_both, rep_both, _ = _run_capture_with_fs(self.work / "run_both", fs_both, _capture_args(burst=2))
        self.assertEqual(rc_both, 1)
        self.assertFalse(rep_both["restored"])
        self.assertIn("protocol fault", rep_both.get("error", ""))
        self.assertTrue(rep_both.get("stage_cleanup_errors"))
        self.assertTrue(rep_both.get("preserved_device_dir"))

    def test_non_burst_keep_presents_partial_ls_failure_preserves_present_raw(self):
        # Control: --keep-presents succeeds and delivers the present raw f0000000040.raw.
        args_ok = _capture_args(burst=0, frames=1)
        args_ok.keep_presents = True
        fs_ok = _FakeDeviceFS(self.work / "dev_kp_ok", include_present_raw=True)
        rc_ok, rep_ok, out_ok = _run_capture_with_fs(self.work / "run_kp_ok", fs_ok, args_ok)
        self.assertEqual(rc_ok, 0)
        self.assertTrue(rep_ok["restored"])
        self.assertTrue((out_ok / "seg_1" / "f0000000040.raw").is_file())

        # Fault: strict `ls` outputs partial stdout omitting f0000000040.raw and exits 1 -> fail & preserve present raw!
        args_bad = _capture_args(burst=0, frames=1)
        args_bad.keep_presents = True
        fs_bad = _FakeDeviceFS(self.work / "dev_kp_bad", include_present_raw=True, fail_strict_ls_partial=True)
        rc_bad, rep_bad, _ = _run_capture_with_fs(self.work / "run_kp_bad", fs_bad, args_bad)
        self.assertEqual(rc_bad, 1)
        self.assertIn("ls", rep_bad.get("error", ""))
        self.assertIn("I/O error", rep_bad.get("error", ""))
        preserved = rep_bad.get("preserved_device_dir")
        self.assertTrue(preserved)
        preserved_segs = rep_bad.get("preserved_device_segments") or []
        self.assertEqual(len(preserved_segs), 1)
        seg_dir = preserved_segs[0]["device_dir"]
        self.assertTrue(seg_dir.startswith(f"{preserved}/"))
        present_dev = f"{seg_dir}/f0000000040.raw"
        self.assertIn(present_dev, fs_bad.raw_digests)
        p = fs_bad.map_path(present_dev)
        self.assertTrue(p.is_file(), "present raw was lost when strict ls failed with partial stdout")
        self.assertEqual(_sha(p.read_bytes()), fs_bad.raw_digests[present_dev])

    def test_invalid_filenames_rejected_before_touching_device(self):
        with mock.patch.object(yh_replay, "adb") as m_adb:
            for bad in ("", ".", "..", "../a.raw", "sub/a.raw", "a\\b.raw", "-rf"):
                with self.assertRaises(ValueError):
                    yh_replay.pull_files("DEV123", "/data/data/pkg/files/run", self.work / "o", [bad])
            m_adb.assert_not_called()

    def test_empty_names_is_noop(self):
        with mock.patch.object(yh_replay, "adb") as m_adb:
            yh_replay.pull_files("DEV123", "/data/data/pkg/files/run", self.work / "o", [])
            m_adb.assert_not_called()


if __name__ == "__main__":
    unittest.main()
