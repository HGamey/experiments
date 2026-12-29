"""File-only checks for gi_replay: the burst manifest's native-size comparisons and the batch frame check."""

import json
import os
import tempfile
import types
import unittest
from unittest.mock import patch
from pathlib import Path

import gi_replay
from gi_replay import batch_frame_means, native_checks, revive_page, segment_frame


class NativeChecksTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)

    def files(self, frame, ui_bytes):
        (self.work / f"f{frame:010d}.raw").write_bytes(b"present!")
        (self.work / f"f{frame:010d}_replay_u_a0_1x2.raw").write_bytes(ui_bytes)
        return {
            f"f{frame:010d}_replay_T_a0_1x1.raw": {"bytes": 4, "sha256": "aa"},
            f"f{frame:010d}_replay_t_a0_1x1.raw": {"bytes": 4, "sha256": "aa"},
            f"f{frame:010d}_replay_u_a0_1x2.raw": {"bytes": 8, "sha256": "bb"},
            f"f{frame:010d}_replay_u_a0_2x2.raw": {"bytes": 16, "sha256": "cc"},
        }

    def test_present_sized_ui_and_tone_check(self):
        files = self.files(7, b"present!")
        checked = native_checks(str(self.work), {"frame": 7, "passes": {"tone_check": True}}, files)
        self.assertEqual(checked, {"tone_identical": True, "ui_present_identical": True})

    def test_differences_and_frames_without_tone_check(self):
        files = self.files(8, b"present?")
        files["f0000000008_replay_t_a0_1x1.raw"]["sha256"] = "ab"
        self.assertEqual(native_checks(str(self.work), {"frame": 8, "passes": {"tone_check": True}}, files),
                         {"tone_identical": False, "ui_present_identical": False})
        self.assertEqual(native_checks(str(self.work), {"frame": 8, "passes": {}}, files), {"ui_present_identical": False})


if __name__ == "__main__":
    unittest.main()


class BatchFrameMeansTests(unittest.TestCase):
    def test_tone_check_segment_has_the_game_sized_tier_too(self):
        with tempfile.TemporaryDirectory() as work:   # each segment in its own replay/<label>/
            sizes = {("b0", "0000000001"): [(16, 8), (24, 12), (32, 16)], ("b1", "0000000002"): [(16, 8), (32, 16)]}
            for (label, frame), tiers in sizes.items():
                Path(work, label).mkdir()
                for w, h in tiers:
                    for key in ("t_a0", "l_a0", "g_a1", "g_a3"):
                        Path(work, label, f"f{frame}_replay_{key}_{w}x{h}.raw").write_bytes(bytes([90, 90, 90, 255]) * w * h)
            Path(work, "b0", "f0000000001_replay_T_a0_24x12.raw").write_bytes(bytes(24 * 12 * 4))
            records = [{"label": "b0", "frame": "0000000001", "tone_check": True, "committed": True},
                       {"label": "b1", "frame": "0000000002", "committed": True}]
            steps = []
            self.assertTrue(batch_frame_means(records, work, [8, 16], steps.append), steps)
            self.assertEqual(records[1]["rgb_mean"], {"16x8": 90.0, "32x16": 90.0})
            self.assertNotIn("rgb_mean", records[0])
            Path(work, "b1", "f0000000002_replay_t_a0_24x12.raw").write_bytes(bytes(24 * 12 * 4))   # a data frame with a stray tier
            self.assertFalse(batch_frame_means(records, work, [8, 16], steps.append))


META = {"summary.json": b'{"first_frame":40,"last_frame":41}\n',
        "index.csv": b"seq,frame,t_ns,dt_ns,gap_before,file,write_us\n0,40,1,0,0,a,1\n1,41,2,1,0,b,1\n"}


class SegmentFrameTests(unittest.TestCase):
    def test_segment_pairs_are_checked_against_the_device_before_anything_is_deleted(self):
        import hashlib
        import json as jsonlib
        from gi_replay import check_pair_segment

        def run(device, local, pulls=None, sums_fail=()):
            """device: the segment's files on the phone; local: what the kept frame's pull brought back (its record renamed to
            b0_replay.json); pulls: one entry per pull of the previous frame (None = transfer interrupted, else what it brings);
            sums_fail: frames whose sha256sum on the phone exits non-zero."""
            renamed = {"f0000000041.replay.json": "b0_replay.json", "summary.json": "b0_summary.json", "index.csv": "b0_index.csv"}
            device, local = {**META, **device}, {**META, **local}
            with tempfile.TemporaryDirectory() as work:
                for name, data in local.items():
                    Path(work, renamed.get(name, name)).write_bytes(data)
                attempts = iter(pulls or [])

                def sums(serial, seg, frame, manifest=None, extra=()):
                    if frame in sums_fail:
                        raise RuntimeError("设备上 sha256sum 退出码 1")
                    return {n: hashlib.sha256(d).hexdigest() for n, d in device.items() if n.startswith(f"f{frame}") or n in extra}

                def pull(serial, seg, members, directory, timeout):
                    got = next(attempts)
                    if got is None:
                        raise RuntimeError("设备归档失败")
                    for name, data in got.items():
                        Path(directory, name).write_bytes(data)
                with patch("gi_replay.device_sums", side_effect=sums), patch("gi_replay.pull_tar", side_effect=pull):
                    result = check_pair_segment("SERIAL", "/data/seg/b0", "0000000041", "0000000040", work, "b0")
                return result, sorted(p.name for p in Path(work).iterdir())

        def frame(n, mv=2048, number=None, diag=False, lit=2048):
            raws = {f"f00000000{n}_replay_t_a0_32x16.raw": bytes([n]) * 2048, f"f00000000{n}_replay_v_a0_32x16.raw": bytes([n + 1]) * mv,
                    # tone-check segments also read the game's own buffers, in their own formats (8 and 1 bytes a pixel here),
                    # and its lit image (M), compared pixel by pixel with ours: 4 bytes a pixel
                    **({f"f00000000{n}_replay_B2_a0_16x16.raw": bytes([n]) * 2048, f"f00000000{n}_replay_m6_a1_8x4.raw": bytes([n]) * 32,
                        f"f00000000{n}_replay_M_a0_32x16.raw": bytes([n]) * lit} if diag else {})}
            record = jsonlib.dumps({"frame": number or n, "files": sorted(raws)}).encode() + b"\n"
            return {**raws, f"f00000000{n}.replay.json": record}
        prev_files = lambda phone: {n: d for n, d in phone.items() if n.startswith("f0000000040")}
        device = {**frame(40), **frame(41)}
        main = sorted(["b0_replay.json", "b0_summary.json", "b0_index.csv", "f0000000041_replay_t_a0_32x16.raw",
                       "f0000000041_replay_v_a0_32x16.raw"])
        # a pull interrupted once comes back on the next try: paired, verified (the segment may be deleted), digests recorded
        result, files = run(device, frame(41), [None, prev_files(device)])
        self.assertEqual((result["error"], result["broken"], result["verified"]), (None, False, True))
        self.assertEqual(sorted(result["previous_files"]), ["f0000000040_replay_t_a0_32x16.raw", "f0000000040_replay_v_a0_32x16.raw"])
        self.assertEqual(result["files"]["f0000000041_replay_v_a0_32x16.raw"]["bytes"], 2048)
        self.assertIn("b0_prev_replay.json", files)
        # a tone-check segment's extra buffers are not 4 bytes a pixel: checked by sha256, their sizes are what they are
        diag = {**frame(40, diag=True), **frame(41, diag=True)}
        result, files = run(diag, frame(41, diag=True), [prev_files(diag)])
        self.assertEqual((result["error"], result["broken"], result["verified"]), (None, False, True))
        self.assertEqual(result["files"]["f0000000041_replay_B2_a0_16x16.raw"]["bytes"], 2048)
        self.assertEqual(len(result["previous_files"]), 5)
        # interrupted every time, or brought back different bytes: the optional previous frame is dropped, reported as such
        for pulls in ([None, None, None], [prev_files({**frame(40, 12)})] * 3):
            result, files = run(device, frame(41), pulls)
            self.assertTrue(result["error"].startswith("前帧 40 缺失：传输失败 3 次，已丢弃"), result["error"])
            self.assertEqual((result["broken"], result["verified"], files), (False, True, main))
        # the phone's previous frame itself is short or has no record, or cannot be hashed: unpaired and not verified (kept)
        for phone, fail in (({**frame(40, 12), **frame(41)}, ()),
                            ({n: d for n, d in device.items() if n != "f0000000040.replay.json"}, ()),
                            (device, ("0000000040",))):
            result, files = run(phone, frame(41), [prev_files(phone)], fail)
            self.assertEqual((result["broken"], result["verified"], files), (False, False, main))
            self.assertIsNotNone(result["error"])
        # the kept frame: a raw or its record differs from the phone, the phone has it short too, or sha256sum fails on it:
        # broken and kept, whatever happens to the previous frame's pull (which is not even tried)
        for phone, local, fail in ((device, frame(41, 12), ()),
                                   ({**frame(40, diag=True), **frame(41, 12, diag=True)}, frame(41, 12, diag=True), ()),
                                   # the game's lit image short on the phone too: half of it would be compared
                                   ({**frame(40, diag=True), **frame(41, diag=True, lit=1024)}, frame(41, diag=True, lit=1024), ()),
                                   (device, frame(41, number=42), ()),
                                   ({**frame(40), **frame(41, 12)}, frame(41, 12), ()),
                                   (device, frame(41), ("0000000041",))):
            result, _ = run(phone, local, [None, None, None], fail)
            self.assertEqual((result["broken"], result["verified"]), (True, False))
            self.assertIn("收的那一帧", result["error"])

    def test_pair_cleanup_deletes_only_empty_directories(self):
        import re
        import subprocess
        import types
        from gi_replay import KEEP_ROOT, dump_base, pair_cleanup

        class Phone:
            """The phone's directories as {path: set of file names}. down: kinds of command that fail (empty stdout); mv: "ok",
            "fails", "no-receipt" (moved, empty stdout) or "timeout" (moved, then the command times out)."""
            def __init__(self, dirs, down=(), mv="ok"):
                self.dirs, self.down, self.mv = {k: set(v) for k, v in dirs.items()}, set(down), mv

            def has(self, path):
                return path in self.dirs

            def su(self, cmd):
                kind = cmd.lstrip("{ ").split()[0]
                if kind in self.down:
                    return ""
                if kind == "rmdir":
                    path = cmd.split()[1]
                    if path in self.dirs and not self.dirs[path] and not any(d.startswith(path + "/") for d in self.dirs):
                        del self.dirs[path]
                    return ""
                if kind == "[":
                    path = re.search(r"-e (\S+)", cmd).group(1)
                    if path not in self.dirs:
                        return "clean\n"
                    if self.dirs[path] or any(d.startswith(path + "/") for d in self.dirs):
                        return ""
                    del self.dirs[path]
                    return "clean\n"
                if kind == "ls":
                    path = cmd.split()[1]
                    return "\n".join(sorted(d[len(path) + 1:] for d in self.dirs if d.startswith(path + "/")))
                if kind == "mkdir":
                    if self.mv == "fails":
                        return ""
                    src, dst = re.search(r"mv (\S+) (\S+)", cmd).groups()
                    self.dirs = {(dst + k[len(src):] if k == src or k.startswith(src + "/") else k): v for k, v in self.dirs.items()}
                    if self.mv == "timeout":
                        raise subprocess.TimeoutExpired(cmd, 120)
                    return "moved\n" if self.mv == "ok" else ""
                if kind == "if":
                    first, second = re.findall(r"-e (\S+)", cmd)
                    return "kept\n" if self.has(first) else "base\n" if self.has(second) else ""
                raise AssertionError(cmd)

        def clean(phone, bat):
            steps = []
            pair_cleanup(phone, base, bat, steps.append)
            return steps

        base = "/data/data/pkg/files/i3dump-job-1"
        kept = f"{KEEP_ROOT}/i3dump-job-1"
        half = {f"f0000000041_replay_{k}_a0_32x16.raw" for k in "tvgld"}   # five raws, no summary.json: missed, not empty
        # verified segments are gone already; a missed segment with data is kept with the rest, an empty one is removed
        phone = Phone({base: set(), f"{base}/b0": half, f"{base}/b1": set(), f"{base}/b2": {"f0000000061_replay_t_a0_32x16.raw"}})
        bat = {"missed": ["b0", "b1"]}
        steps = clean(phone, bat)
        self.assertEqual(bat["kept_on_device"], {"path": kept, "candidates": [base, kept], "state": "已核实", "segments": ["b0", "b2"]})
        self.assertEqual(phone.dirs, {kept: set(), f"{kept}/b0": half, f"{kept}/b2": {"f0000000061_replay_t_a0_32x16.raw"}})
        self.assertIn(base, steps[0])   # both places are in the report before anything is moved
        self.assertIn(kept, steps[0])
        # all verified and the missed one empty, or the layer never made the directory: clean, nothing kept
        for dirs in ({base: set(), f"{base}/b1": set()}, {}):
            phone, bat = Phone(dirs), {"missed": ["b1"]}
            clean(phone, bat)
            self.assertEqual((phone.dirs, "kept_on_device" in bat), ({}, False))
        # listing fails, the move fails, the move's receipt is lost or times out, or the phone stops answering: nothing is
        # deleted, and the report names where the frame-41 raws are, or both places with the reason when nobody can tell
        layout = {base: set(), f"{base}/b0": half, f"{base}/b1": {"f0000000051_replay_t_a0_32x16.raw"}}
        for down, mv in ((("ls",), "ok"), ((), "fails"), ((), "no-receipt"), ((), "timeout"), (("if",), "no-receipt"),
                         (("if",), "timeout"), (("rmdir", "[", "ls", "mkdir", "if"), "ok")):
            phone, bat = Phone(layout, down, mv), {"missed": ["b0"]}
            clean(phone, bat)
            entry = bat["kept_on_device"]
            where = [d for d in (base, kept) if phone.dirs.get(f"{d}/b0") == half]
            self.assertEqual(len(where), 1)
            self.assertEqual(entry["candidates"], [base, kept])
            if entry["state"] == "已核实":
                self.assertEqual(entry["path"], where[0], (down, mv))
            else:
                self.assertEqual((entry["path"], "if" in down), (None, True), (down, mv))
                self.assertTrue(entry["reason"])
        # each batch or burst run writes into its own directory, which the other captures (they clear i3dump) never touch
        with patch.dict("os.environ", {"PF_JOB_ID": "abc"}):
            for a in (types.SimpleNamespace(pkg="pkg", batch=4, burst=0), types.SimpleNamespace(pkg="pkg", batch=1, burst=240)):
                self.assertTrue(dump_base(a).startswith("/data/data/pkg/files/i3dump-abc-"))
        self.assertEqual(dump_base(types.SimpleNamespace(pkg="pkg", batch=1, burst=0)), "/data/data/pkg/files/i3dump")

    def test_a_phone_that_stays_down_still_gets_a_full_report_naming_where_the_frames_are(self):
        import json as jsonlib
        import subprocess
        import threading
        import types
        from gi_replay import finish_device, keep_dir, note_dump_dirs, restore_check

        base = "/data/data/pkg/files/i3dump-job-1"
        half = {f"f0000000041_replay_{k}_a0_32x16.raw" for k in "tvgld"}   # five raws, no summary.json: never verified

        class Phone:
            """Answers like a phone until `dead`, then every command times out. mv_then_dead: the move happens, its answer
            never comes, and the phone stays down."""
            def __init__(self, dead=False, mv_then_dead=False):
                self.dirs = {base: set(), f"{base}/b0": set(half)}
                self.dead, self.mv_then_dead = dead, mv_then_dead

            def where(self):
                return [d for d in (base, keep_dir(base)) if self.dirs.get(f"{d}/b0") == half]

            def su(self, cmd):
                if self.dead:
                    raise subprocess.TimeoutExpired(cmd, 120)
                if "mv " in cmd:
                    src, dst = base, keep_dir(base)
                    self.dirs = {(dst + k[len(src):] if k == src or k.startswith(src + "/") else k): v for k, v in self.dirs.items()}
                    if self.mv_then_dead:
                        self.dead = True
                        raise subprocess.TimeoutExpired(cmd, 120)
                    return "moved\n"
                if cmd.startswith("ls "):
                    return "b0\n"
                return ""

            shell = su

        a = types.SimpleNamespace(pkg="pkg", serial="SERIAL", segment_pairs=True, human_play=False, fan=False)
        for phone in (Phone(dead=True), Phone(mv_then_dead=True)):   # down from the force-stop on, or right after the move
            with tempfile.TemporaryDirectory() as out:
                rec = {"before": {"wakefulness": "Awake"}, "batch": {"missed": ["b0"]}, "steps": []}

                def step(msg):
                    rec["steps"].append(msg)
                    Path(out, "report.json").write_text(jsonlib.dumps(rec, ensure_ascii=False))

                note_dump_dirs(rec, base, step)
                with patch("gi_replay.time.sleep"):
                    finish_device(a, phone, out, base, rec, step, "/sys/fan")
                    restore_check(a, phone, base, rec, "/sys/fan", threading.Event())
                Path(out, "report.json").write_text(jsonlib.dumps(rec, ensure_ascii=False))
                report = jsonlib.loads(Path(out, "report.json").read_text())
            self.assertIn("TimeoutExpired", report["cleanup_error"] if "cleanup_error" in report else report["restore"]["error"])
            self.assertEqual((report["restore"]["ok"], "TimeoutExpired" in report["restore"]["error"]), (False, True))
            kept = report["batch"].get("kept_on_device")
            places = [kept["path"]] if kept and kept["state"] == "已核实" else report["dump_dirs"]
            self.assertIn(phone.where()[0], places)   # the five raws are at a place the report names

    def test_restore_is_ok_only_when_the_phone_answers(self):
        import re
        import shlex
        import subprocess
        import threading
        import types
        from gi_replay import ab, finish_device, keep_dir, note_dump_dirs, restore_check

        base = "/data/data/pkg/files/i3dump-job-1"

        def run(fail_at):
            """The real Dev over a stand-in adb. fail_at: None (stays online, game stopped, nothing left), "force-stop" (that
            times out, then adb says offline), "mv" (the move goes through, then adb says offline), or "getprop" (online, but
            listing the properties exits 1 while a framedump knob is still set)."""
            state = {"offline": False, "moved": False}

            def adb(cmd, **kw):
                if state["offline"]:
                    return subprocess.CompletedProcess(cmd, 1, "", "adb: device offline\n")
                argv = shlex.split(cmd)   # adb -s SERIAL shell <command>, or adb -s SERIAL shell su -c <quoted command>
                remote = shlex.split(argv[6])[0] if argv[4:6] == ["su", "-c"] else argv[4]
                mark = re.search(r"; echo (\S+)\$\?$", remote)
                if mark:
                    remote = remote[:mark.start()]
                code = 0
                if "force-stop" in remote and fail_at == "force-stop":
                    state["offline"] = True
                    raise subprocess.TimeoutExpired(cmd, 120)
                out = ""
                if "[ ! -e" in remote:
                    out = "" if fail_at else "clean\n"
                elif remote.startswith("ls ") and base in remote and not remote.startswith("ls -d"):
                    out = "b0\n"
                elif " mv " in remote:
                    state.update(moved=True, offline=fail_at == "mv")
                    out = "moved\n"
                elif remote.startswith("ls -d /data/app"):
                    out = "/data/app/x/pkg-1/lib/arm64\n"
                elif remote.startswith("ls /data/app"):
                    out = "libgenshin.so\n"
                elif remote.startswith("pidof "):
                    code = 1   # the game is stopped
                elif remote == "wm size":
                    out = "Physical size: 1216x2688\n"
                elif remote == "getprop":
                    out, code = ("", 1) if fail_at == "getprop" else ("[ro.product.model]: [NX809J]\n", 0)
                return subprocess.CompletedProcess(cmd, code if not mark else 0, out + (f"{mark.group(1)}{code}\n" if mark else ""), "")

            a = types.SimpleNamespace(pkg="pkg", serial="SERIAL", segment_pairs=True, human_play=False, fan=False)
            rec = {"before": {"wakefulness": "Awake"}, "batch": {"missed": []}, "steps": []}
            step = lambda msg: rec["steps"].append(msg)
            dev = ab.Dev("SERIAL")
            with patch("gfrc_ab.subprocess.run", side_effect=adb), patch("gi_replay.gi_enter.focus", return_value=""), \
                    patch("gi_replay.time.sleep"):
                note_dump_dirs(rec, base, step)
                finish_device(a, dev, "/tmp", base, rec, step, "/sys/fan")
                restore_check(a, dev, base, rec, "/sys/fan", threading.Event())
            return rec, state

        rec, _ = run(None)   # online, game stopped, nothing left: restored
        self.assertEqual((rec["restore"]["ok"], "error" in rec["restore"], "cleanup_error" in rec), (True, False, False), rec["restore"])
        for fail_at in ("force-stop", "mv"):   # adb offline (exit 1, empty stdout) is not "nothing left on the phone"
            rec, state = run(fail_at)
            self.assertFalse(rec["restore"]["ok"], fail_at)
            self.assertIn("设备没回话", rec["restore"]["error"])
            kept = rec["batch"].get("kept_on_device")
            self.assertEqual(kept["path"] if kept else rec["dump_dirs"][0], keep_dir(base) if state["moved"] else base)
        rec, _ = run("getprop")   # the phone answers, but the property listing failed: not read, so not restored
        self.assertFalse(rec["restore"]["ok"])
        self.assertIn("getprop 退出码 1", rec["restore"]["error"])

    def test_a_partly_listed_segment_is_not_taken(self):
        import shlex
        import subprocess
        from gi_replay import ab, list_segment

        names = ["index.csv", "summary.json", "f0000000040.replay.json", "f0000000040_replay_t_a0_32x16.raw"]

        def adb(listing, code, marker=True):
            def run(cmd, **kw):
                argv = shlex.split(cmd)
                remote = shlex.split(argv[6])[0]
                mark = remote.rsplit("; echo ", 1)[1].replace("$?", "")
                return subprocess.CompletedProcess(cmd, code, "\n".join(listing) + "\n" + (f"{mark}{code}\n" if marker else ""), "")
            return run
        for listing, code, marker, want in ((names, 0, True, names),   # listed in full
                                            (names, 1, True, None),    # ls printed part of it, then failed
                                            (names, 0, False, None)):  # adb gave back part of the output and no end mark
            with patch("gfrc_ab.subprocess.run", side_effect=adb(listing, code, marker)):
                self.assertEqual(list_segment(ab.Dev("SERIAL"), "/data/seg/b0"), want)

    def test_the_kept_frame_is_the_segment_last_frame_or_the_segment_stays_on_the_phone(self):
        import fnmatch
        import hashlib
        import json as jsonlib
        import types
        from gi_replay import commit_segment, stage_segment

        def frame(n, manifest=None, number=None):
            raws = {f"f{n:010d}_replay_{k}_a0_32x16.raw": bytes([n, i]) * 1024 for i, k in enumerate("tvgld")}
            record = jsonlib.dumps({"frame": number or n, "files": sorted(raws)}).encode() + b"\n"
            return {**raws, manifest or f"f{n:010d}.replay.json": record}

        def index(frames, last=None):
            rows = "".join(f"{i},{n},{i + 1},1,0,f,1\n" for i, n in enumerate(frames))
            return {"summary.json": f'{{"first_frame":{frames[0]},"last_frame":{last or frames[-1]}}}\n'.encode(),
                    "index.csv": b"seq,frame,t_ns,dt_ns,gap_before,file,write_us\n" + rows.encode()}

        def run(device, frame_no, manifest, pairs, segment, present=False, pulled=None):
            """device: the phone's segment; pulled: what the transfer writes when it differs from the phone (name -> bytes,
            None = left out)."""
            removed = []
            dev = types.SimpleNamespace(su=lambda cmd: removed.append(cmd) or "")

            def pull(serial, seg, members, directory, timeout):
                for name, data in device.items():
                    if any(fnmatch.fnmatch(name, m) for m in members.split()):
                        data = (pulled or {}).get(name, data)
                        if data is not None:
                            Path(directory, name).write_bytes(data)

            def sums(serial, seg, f, manifest=None, extra=()):
                if any(n not in device for n in extra):
                    raise RuntimeError("设备上 sha256sum 退出码 1")
                return {n: hashlib.sha256(d).hexdigest() for n, d in device.items()
                        if n.startswith(f"f{f}_replay_") or n == (manifest or f"f{f}.replay.json") or n in extra}
            with tempfile.TemporaryDirectory() as out:
                replay = Path(out, "replay")
                replay.mkdir()
                record, bat = {"label": "b0", "frame": frame_no, "segment": segment}, {}
                a = types.SimpleNamespace(serial="SERIAL", segment_pairs=pairs)
                with patch("gi_replay.pull_tar", side_effect=pull), patch("gi_replay.device_sums", side_effect=sums):
                    check = stage_segment(a, "/data/seg/b0", "b0", f"{frame_no:010d}", manifest, record, out, present, bat,
                                          lambda _m: None)
                    if not check["broken"]:
                        commit_segment(dev, "/data/seg/b0", "b0", record, check, str(replay), out, bat, lambda _m: None)
                kept = sorted(p.name for p in (replay / "b0").iterdir()) if (replay / "b0").exists() else []
                self.assertEqual([p.name for p in replay.iterdir()], ["b0"] if kept else [])   # nothing loose in replay/
                aside = sorted(p.name for p in Path(out, "broken", "b0").iterdir()) if Path(out, "broken").exists() else []
            return record, bat, removed, kept, aside

        def failed(result, why):
            record, bat, removed, kept, aside = result
            self.assertEqual((record.get("broken"), bat.get("broken_frames"), removed, kept), (True, ["b0"], [], []), why)
            self.assertIn("b0_replay.json", aside, why)
            return record

        def taken(result, why):
            record, bat, removed, kept, aside = result
            self.assertEqual((record.get("broken"), removed, aside), (None, ["rm -rf /data/seg/b0"], []), why)
            return record, kept

        phone = {**frame(40), **frame(41), **index([40, 41])}
        # the listing came back with 40 only: 40 is not the segment's last frame (41 in the summary and the index)
        record = failed(run(phone, 40, "f0000000040.replay.json", True, ["0000000040"]), "40 taken for 41")
        self.assertIn("不是这一段的末帧", record["previous_error"])
        # listed in full: 41 with 40 as its previous frame, checked against the phone, then the segment is deleted
        record, kept = taken(run(phone, 41, "f0000000041.replay.json", True, ["0000000040", "0000000041"]), "pair")
        self.assertEqual((record["previous"], len(record["files"]), record["committed"]), ("0000000040", 5, True))
        self.assertIn("b0_prev_replay.json", kept)
        # the listing (complete as far as ls could tell) left 40 out: the index says the segment is 40, 41, so 40 is still
        # pulled and paired, not lost
        record, kept = taken(run(phone, 41, "f0000000041.replay.json", True, ["0000000041"]), "index has 40")
        self.assertEqual((record["previous"], record["segment"]), ("0000000040", ["0000000040", "0000000041"]))
        self.assertIn("b0_prev_replay.json", kept)
        # a record whose frame inside is not its file name's: the kept one fails; a previous one is not paired, and the
        # segment stays on the phone
        failed(run({**phone, **frame(41, number=39)}, 41, "f0000000041.replay.json", True, ["0000000040", "0000000041"]), "main 39")
        record, bat, removed, kept, aside = run({**phone, **frame(40, number=39)}, 41, "f0000000041.replay.json", True,
                                                ["0000000040", "0000000041"])
        self.assertEqual((record.get("broken"), record["previous"], removed), (None, None, []))
        self.assertIn("帧号不对", record["previous_error"])
        # the phone's previous record is not readable ("{"): 41 is delivered unpaired, nothing of 40 is left in replay/
        # (the release would stop on it), and the segment stays on the phone
        record, bat, removed, kept, aside = run({**phone, "f0000000040.replay.json": b"{\n"}, 41, "f0000000041.replay.json", True,
                                                ["0000000040", "0000000041"])
        self.assertEqual((record.get("broken"), record["previous"], removed, aside), (None, None, [], []))
        self.assertEqual(kept, sorted(["b0_replay.json", "b0_summary.json", "b0_index.csv",
                                       *(n for n in phone if n.startswith("f0000000041_replay_"))]))
        # the segment's directory cannot be renamed into replay/ (I/O error): nothing of it is in replay/, the segment is
        # not committed and stays on the phone
        real_rename = os.rename

        def flaky(src, dst):
            if str(dst).endswith("/replay/b0"):
                raise OSError(5, "Input/output error")
            return real_rename(src, dst)
        with patch("gi_replay.os.rename", side_effect=flaky):
            record = failed(run(phone, 41, "f0000000041.replay.json", True, ["0000000040", "0000000041"]), "commit EIO")
        self.assertNotIn("committed", record)
        self.assertIn("没提交成", record["previous_error"])
        # default batch (no --segment-frames): --n presents, the replay is the first hit, not the segment's last present
        window = {**frame(41, "replay.json"), **index(list(range(41, 57)))}
        record, kept = taken(run(window, 41, "replay.json", False, ["0000000041"]), "first hit of 41-56")
        self.assertEqual(len(record["files"]), 5)
        self.assertEqual(record["segment"], ["0000000041"])   # the --n presents of the window are not frames of the segment
        # everything pulled is checked against the phone: the present-sized original (--ui --tone-check), the summary and
        # the index, not only the readbacks and the record
        shown = {**window, "f0000000041.raw": bytes(64)}
        taken(run(shown, 41, "replay.json", False, ["0000000041"], present=True), "with present")
        for name, data, why in (("f0000000041.raw", bytes([1]) + bytes(63), "present flipped"),
                                ("f0000000041.raw", None, "present left out"),
                                ("index.csv", window["index.csv"].replace(b",1,0,f,1", b",9,0,f,1", 1), "index time changed")):
            failed(run(shown, 41, "replay.json", False, ["0000000041"], present=True, pulled={name: data}), why)

    def test_a_burst_is_deleted_on_the_phone_only_after_every_file_matches(self):
        import hashlib
        import json as jsonlib
        import types
        from gi_replay import burst_pull, finish_device

        def burst(raw=2048, gap=0, with_index=True, mv=False, no_mv=(), shift=0, narrow_mv=(), twice_mv=()):
            phone = {"summary.json": b'{"first_frame":500,"last_frame":502}\n'}
            rows = "seq,frame,t_ns,dt_ns,gap_before\n"
            for i, n in enumerate(range(500, 503)):
                v = f"f{n:010d}_replay_v_a0_{30 if n in narrow_mv else 32}x16.raw"
                names = [f"f{n:010d}_replay_t_a0_32x16.raw"] + ([v] if mv and n not in no_mv else [])
                for name in names:
                    phone[name] = bytes([i]) * (raw * 30 // 32 if "_30x16" in name else raw)
                names += [v] if n in twice_mv else []
                phone[f"f{n:010d}.replay.json"] = jsonlib.dumps({"frame": n, "present_ns": 1000 * (i + 1), "interval_ns": 1000,
                                                                 "fence_ok": True, "err": "", "files": names}).encode() + b"\n"
                rows += f"{i},{n},{1000 * (i + 1) + shift},1000,{gap if i == 1 else 0}\n"
            if with_index:
                phone["index.csv"] = rows.encode()
            return phone

        def run(phone, pull="same", device=None, read="tone"):
            """pull: what the transfer brings back ("same" = the phone's files, None = it breaks off); device: the phone's
            sha256 listing ("same" = of its files), or an exception when find/sha256sum does not finish."""
            sums = {n: hashlib.sha256(d).hexdigest() for n, d in phone.items()}
            pull = phone if pull == "same" else pull
            removed = []
            dev = types.SimpleNamespace(su=lambda cmd: removed.append(cmd) or "")

            def tar(serial, seg, members, directory, timeout):
                if pull is None:
                    raise RuntimeError("设备归档失败")
                for name, data in pull.items():
                    Path(directory, name).write_bytes(data)

            def listing(serial, seg, timeout=600):
                if isinstance(device, Exception):
                    raise device
                return device if device is not None else sums
            a = types.SimpleNamespace(serial="SERIAL", burst=3, heights="16", burst_read=read)
            with tempfile.TemporaryDirectory() as out:
                bur = {"seg": "/data/seg/burst", "summary": jsonlib.loads(phone["summary.json"]), "pid_changed": False}
                # the acceptance runs on a capture node with the standard library only: nothing on the way needs NumPy
                blocked = dict.fromkeys(("numpy", "read_frame", "release_manifest"))
                with patch("gi_replay.pull_tar", side_effect=tar), patch("gi_replay.segment_sums", side_effect=listing), \
                        patch.dict("sys.modules", blocked):
                    try:
                        burst_pull(a, dev, out, bur, lambda _m: None)
                        error = None
                    except Exception as exc:
                        error = exc
            return bur, removed, error, sums

        phone = burst()
        bur, removed, error, sums = run(phone)   # everything matches and passes: deleted, the run counts as finished
        self.assertEqual((error, removed, bur["pull_verified_files"], bur["finish_rc"]), (None, ["rm -rf /data/seg/burst"], 8, 0))
        # stopped early (battery at its limit): 2 of 3 frames, each pulled and checked, so the phone's copy goes; the run is
        # still not a full one
        early = {n: d for n, d in phone.items() if not n.startswith("f0000000502")}
        early.update({"summary.json": b'{"first_frame":500,"last_frame":501,"err":"stopped_by_request"}\n',
                      "index.csv": b"\n".join(phone["index.csv"].split(b"\n")[:3]) + b"\n"})
        bur, removed, error, _ = run(early)
        self.assertEqual((error, removed, bur["problems"], bur["finish_rc"]), (None, ["rm -rf /data/seg/burst"], [], 1))
        short = {n: d for n, d in phone.items() if not n.startswith("f0000000502")}
        bent = {**phone, "f0000000501_replay_t_a0_32x16.raw": bytes(2048)}
        cases = [(phone, None, None, "transfer breaks off"), (phone, short, None, "a file did not come back"),
                 (phone, bent, None, "a file came back different"),
                 (phone, "same", RuntimeError("手机上列文件或 sha256sum 退出码 1"), "the phone's listing failed part way"),
                 (phone, "same", {n: s for n, s in sums.items() if "502" not in n}, "the phone listed fewer files"),
                 # the copy is faithful, but what is on the phone does not pass: checked before it is deleted
                 (burst(raw=5), "same", None, "readbacks 5 bytes instead of 2048"),
                 (burst(with_index=False), "same", None, "no index.csv"),
                 (burst(gap=1), "same", None, "index has gap_before=1")]
        for phone_, pull, device, why in cases:
            bur, removed, error, _ = run(phone_, pull, device)
            self.assertIsNotNone(error, why)
            self.assertEqual((removed, bur["finish_rc"]), ([], 1), why)
        # the index says every frame was shown 1 ms later than the frames themselves say; a channel asked for (mv) is
        # missing in one frame: the release would refuse both, so the phone's copy stays
        bur, removed, error, _ = run(burst(shift=1))
        self.assertEqual((removed, bur["finish_rc"]), ([], 1))
        self.assertIn("送显时间和索引对不上", str(error) + str(bur["problems"]))
        bur, removed, error, _ = run(burst(mv=True), read="tone,mv")
        self.assertEqual((error, removed, bur["finish_rc"]), (None, ["rm -rf /data/seg/burst"], 0))
        bur, removed, error, _ = run(burst(mv=True, no_mv=(501,)), read="tone,mv")
        self.assertEqual((removed, bur["finish_rc"]), ([], 1))
        self.assertTrue(any("f501" in p and "motion_vectors" in p for p in bur["problems"]), bur["problems"])
        # tiers are full sizes, as in the release: an mv at 30x16 next to the 32x16 others, or an mv listed twice, is not
        # a complete 16-high tier
        for kw in ({"narrow_mv": (501,)}, {"twice_mv": (501,)}):
            bur, removed, error, _ = run(burst(mv=True, **kw), read="tone,mv")
            self.assertEqual((removed, bur["finish_rc"]), ([], 1), kw)
        # --knob framedump_beauty_read= overrides --burst-read on the phone: the acceptance takes what was set there
        from gi_replay import apply_knobs
        a = types.SimpleNamespace(knob=["framedump_beauty_read=tone"], burst=3, burst_read="tone,mv", heights="16")
        props, rec = {"debug.knobs.framedump_beauty_read": "tone,mv", "debug.knobs.framedump_replay_heights": "16"}, {}
        apply_knobs(a, props, rec)
        self.assertEqual((a.burst_read, props["debug.knobs.framedump_beauty_read"]), ("tone", "tone"))
        bur, removed, error, _ = run(burst(), read=a.burst_read)
        self.assertEqual((error, bur["finish_rc"]), (None, 0))
        # a burst that could not be pulled stays on the phone: the run's directory is moved aside, never rm -rf
        commands = []

        def su(cmd):
            commands.append(cmd)
            return "moved\n" if " mv " in cmd else "burst\n" if cmd.startswith("ls ") else ""
        a = types.SimpleNamespace(pkg="pkg", serial="SERIAL", segment_pairs=False, fan=False)
        rec = {"before": {}, "burst": {"seg": "/data/data/pkg/files/i3dump-abc-1/burst", "summary": {}}, "steps": []}
        with tempfile.TemporaryDirectory() as out, patch("gi_replay.pull_tar", side_effect=RuntimeError("设备归档失败")):
            finish_device(a, types.SimpleNamespace(su=su, shell=su), out, "/data/data/pkg/files/i3dump-abc-1", rec, lambda _m: None, "/sys/fan")
        self.assertIn("设备归档失败", rec["burst"]["pull_error"])
        self.assertFalse([c for c in commands if c.startswith("rm -rf")])
        self.assertEqual(rec["burst"]["kept_on_device"]["state"], "已核实")

    def batch(self, phone, pairs=False, unlisted=(), deliver=False, heights="16"):
        """run_batch over the phone's segments (/data/run/b0, b1, ...: name -> bytes), everything off the phone stubbed;
        the segments in unlisted never list (partial output, exit 1); deliver: a full beauty batch at heights reading what
        --segment-pairs asks for (albedo, depth, light, tone, mv). Returns the exit code, the batch report, what happened
        in order (("phone", command) and ("report", {label: committed}) each time the report is written) and the job dir."""
        import fnmatch
        import hashlib
        import gi_replay
        events = []
        dev = types.SimpleNamespace(shell=lambda cmd: "123" if cmd.startswith("pidof") else "",
                                    su=lambda cmd: events.append(("phone", cmd)) or "")
        listing = lambda dev_, seg: None if seg.rsplit("/", 1)[1] in unlisted else sorted(phone[seg])

        def pull(serial, seg, members, directory, timeout):
            for name, data in phone[seg].items():
                if any(fnmatch.fnmatch(name, m) for m in members.split()):
                    Path(directory, name).write_bytes(data)

        def sums(serial, seg, f, manifest=None, extra=()):
            return {n: hashlib.sha256(d).hexdigest() for n, d in phone[seg].items()
                    if n.startswith(f"f{f}_replay_") or n == (manifest or f"f{f}.replay.json") or n in extra}
        clock = iter(range(0, 10 ** 6, 5))
        a = types.SimpleNamespace(serial="S", pkg="pkg", nav_seed=0, batch=len(phone), batch_gap=0, scene="s", n=16, roam=False,
                                  roam_far=False, segment_pairs=pairs, max_battery_c=99, seg_at=None, revive=False,
                                  tone_check=0, tone_check_at=None, segment_run=False, beauty=deliver, beauty_stage="full",
                                  heights=heights, probe=False)
        rec, out = {"session_pid": "123", "heights": heights,
                    "props": {"debug.knobs.framedump_beauty_read": "albedo,depth,light,tone,mv"}}, tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, out, True)
        step = lambda _m: events.append(("report", {r["label"]: r.get("committed") for r in rec["batch"]["frames"]}))
        with patch("framedump_probe.temps", return_value={}), patch.object(gi_replay.ab, "batt_temp_c", return_value=30), \
                patch.object(gi_replay, "lenient_in_world", return_value=(True, 1, 1.0)), \
                patch.object(gi_replay, "navigate_between"), patch.object(gi_replay.time, "sleep"), \
                patch.object(gi_replay.time, "monotonic", side_effect=lambda: next(clock)), \
                patch.object(gi_replay, "list_segment", side_effect=listing), patch.object(gi_replay, "pull_bytes", return_value=b""), \
                patch("gi_replay.pull_tar", side_effect=pull), patch("gi_replay.device_sums", side_effect=sums):
            rc = gi_replay.run_batch(a, dev, out, "/data/run", step, rec)
        return rc, rec["batch"], events, Path(out)

    @staticmethod
    def pair(prev, main, shade, width=32, keys=("t_a0", "v_a0", "g_a0", "l_a0", "d_a0"), unfenced=(), height=16):
        """A two-frame segment (--segment-frames 2) as the layer leaves it on the phone; the frames in unfenced failed the
        readback fence."""
        files = {}
        for n in (prev, main):
            raws = {f"f{n:010d}_replay_{k}_{width}x{height}.raw": bytes([shade, i + 1]) * width * height * 2 for i, k in enumerate(keys)}
            files.update(raws)
            files[f"f{n:010d}.replay.json"] = json.dumps({"frame": n, "files": sorted(raws), "fence_ok": n not in unfenced}).encode() + b"\n"
        files["summary.json"] = f'{{"last_frame":{main}}}\n'.encode()
        files["index.csv"] = f"seq,frame,t_ns,dt_ns,gap_before,file,write_us\n0,{prev},1,0,0,a,1\n1,{main},2,1,0,b,1\n".encode()
        return files

    def test_each_segment_is_committed_into_its_own_directory_before_the_phone_copy_goes(self):
        phone = {"/data/run/b0": self.pair(40, 41, 1), "/data/run/b1": self.pair(50, 51, 2)}
        rc, bat, events, out = self.batch(phone, pairs=True)
        self.assertEqual((rc, bat.get("broken_frames"), [r.get("committed") for r in bat["frames"]]), (0, None, [True, True]))
        for i, (prev, main) in enumerate(((40, 41), (50, 51))):
            here = out / "replay" / f"b{i}"
            self.assertEqual(sorted(p.name for p in here.iterdir()),
                             sorted([f"b{i}_replay.json", f"b{i}_prev_replay.json", f"b{i}_summary.json", f"b{i}_index.csv",
                                     *(n for n in phone[f"/data/run/b{i}"] if n.endswith(".raw"))]))
            for name in (n for n in phone[f"/data/run/b{i}"] if n.endswith(".raw")):
                self.assertEqual((here / name).read_bytes(), phone[f"/data/run/b{i}"][name])
            # the report on disk says committed before the phone copy is deleted
            deleted = events.index(("phone", f"rm -rf /data/run/b{i}"))
            self.assertTrue(any(kind == "report" and r.get(f"b{i}") for kind, r in events[:deleted]))
        self.assertEqual(sorted(p.name for p in (out / "replay").iterdir()), ["b0", "b1"])

    def test_a_frame_number_two_segments_both_take_fails_the_whole_batch(self):
        # two segments take the same frame number with different bytes: b1's previous frame is b0's kept 41, or b1 is
        # 40/41 again (same file names, or other ones because b1's width differs). Neither copy can be told to be the right
        # one: nothing is committed, every segment stays on the phone, and the pulled copies lie in broken/ as they came off
        # the phone
        for b1, repeated in ((self.pair(41, 42, 2), {"0000000041": ["b0", "b1"]}),
                             (self.pair(40, 41, 2), {"0000000040": ["b0", "b1"], "0000000041": ["b0", "b1"]}),
                             (self.pair(40, 41, 2, width=30), {"0000000040": ["b0", "b1"], "0000000041": ["b0", "b1"]})):
            phone = {"/data/run/b0": self.pair(40, 41, 1), "/data/run/b1": b1, "/data/run/b2": self.pair(50, 51, 3)}
            rc, bat, events, out = self.batch(phone, pairs=True)
            self.assertEqual((rc, bat["repeated_frames"], bat["broken_frames"]), (1, repeated, ["b0", "b1", "b2"]))
            self.assertEqual([e for e in events if e[0] == "phone"], [])
            self.assertEqual((list((out / "replay").iterdir()), [r.get("committed") for r in bat["frames"]]), ([], [None] * 3))
            for label in ("b0", "b1"):
                for name in (n for n in phone[f"/data/run/{label}"] if n.startswith("f0000000041_replay_")):
                    self.assertEqual((out / "broken" / label / name).read_bytes(), phone[f"/data/run/{label}"][name])
                self.assertIn("帧号重复", bat["frames"][int(label[1])]["previous_error"])

    def test_a_frame_that_cannot_be_delivered_is_not_taken_and_stays_on_the_phone(self):
        # the rule the release refuses a frame by (readback fence, the tiers and channels the layer was asked for) is
        # checked before a segment is committed and its phone copy deleted
        keys = ("t_a0", "l_a0", "g_a3", "g_a1", "v_a0")   # tone, light, depth, albedo, mv
        good = {"/data/run/b0": self.pair(40, 41, 1, keys=keys), "/data/run/b1": self.pair(50, 51, 2, keys=keys)}
        removed = lambda events: [cmd for kind, cmd in events if kind == "phone"]
        rc, bat, events, out = self.batch(good, pairs=True, deliver=True)
        self.assertEqual((rc, [r.get("committed") for r in bat["frames"]], removed(events)),
                         (0, [True, True], ["rm -rf /data/run/b0", "rm -rf /data/run/b1"]))
        for why, b0 in (("failed readback fence", self.pair(40, 41, 1, keys=keys, unfenced={41})),
                        ("motion_vectors", self.pair(40, 41, 1, keys=keys[:4]))):   # both frames without the mv asked for
            rc, bat, events, out = self.batch({**good, "/data/run/b0": b0}, pairs=True, deliver=True)
            self.assertEqual((rc, bat["broken_frames"], [r.get("committed") for r in bat["frames"]], removed(events)),
                             (1, ["b0"], [None, True], ["rm -rf /data/run/b1"]), why)
            self.assertIn(why, bat["frames"][0]["previous_error"])
            self.assertEqual(bat["frames"][0]["set_aside"], str(out / "broken" / "b0"))
            self.assertFalse((out / "replay" / "b0").exists())
        # only the previous frame failed its fence: 41 is delivered unpaired, nothing of 40 is kept, b0 stays on the phone
        rc, bat, events, out = self.batch({**good, "/data/run/b0": self.pair(40, 41, 1, keys=keys, unfenced={40})},
                                          pairs=True, deliver=True)
        b0 = bat["frames"][0]
        self.assertEqual((rc, b0.get("committed"), b0["previous"], removed(events)), (0, True, None, ["rm -rf /data/run/b1"]))
        self.assertIn("前一帧不能交付: failed readback fence", b0["previous_error"])
        self.assertEqual(sorted(p.name for p in (out / "replay" / "b0").iterdir() if "0000000040" in p.name or "prev" in p.name), [])

    def test_tiers_set_by_knob_are_what_the_batch_takes_and_reports(self):
        # --heights 16 --knob framedump_replay_heights=32: the phone draws 32, so the acceptance and the report say 32,
        # and the batch delivers as --heights 32 does
        from gi_replay import apply_knobs
        for heights, knob in (("32", []), ("16", ["framedump_replay_heights=32"])):
            a = types.SimpleNamespace(knob=knob, burst=0, heights=heights)
            props, rec = {"debug.knobs.framedump_replay_heights": heights}, {"heights": heights}
            apply_knobs(a, props, rec)
            self.assertEqual((a.heights, rec["heights"], rec["props"]["debug.knobs.framedump_replay_heights"]), ("32", "32", "32"))
        keys = ("t_a0", "l_a0", "g_a3", "g_a1", "v_a0")
        phone = {"/data/run/b0": self.pair(40, 41, 1, keys=keys, height=32), "/data/run/b1": self.pair(50, 51, 2, keys=keys, height=32)}
        rc, bat, events, out = self.batch(phone, pairs=True, deliver=True, heights=rec["heights"])
        self.assertEqual((rc, [r.get("committed") for r in bat["frames"]]), (0, [True, True]))
        rc, bat, events, out = self.batch(phone, pairs=True, deliver=True, heights="16")   # what the report said before
        self.assertEqual((rc, bat["broken_frames"]), (1, ["b0", "b1"]))

    def test_a_segment_whose_listing_never_succeeds_fails_the_batch(self):
        def segment(n):
            raws = {f"f{n:010d}_replay_{k}_a0_32x16.raw": bytes([i]) * 2048 for i, k in enumerate("tvgld")}
            index = f"seq,frame,t_ns,dt_ns,gap_before,file,write_us\n0,{n},1,0,0,a,1\n".encode()
            return {**raws, "replay.json": json.dumps({"frame": n, "files": sorted(raws)}).encode() + b"\n",
                    "summary.json": f'{{"last_frame":{n}}}\n'.encode(), "index.csv": index}
        phone = {"/data/run/b0": segment(41), "/data/run/b1": segment(51)}
        removed = lambda events: [cmd for kind, cmd in events if kind == "phone"]
        rc, bat, events, _ = self.batch(phone)   # both listed: both taken, both deleted after the check
        self.assertEqual((rc, bat.get("broken_frames"), bat["missed"], len(removed(events))), (0, None, [], 2))
        rc, bat, events, _ = self.batch(phone, unlisted={"b0"})   # b0 never listed: not a miss, the batch fails, b0 stays
        self.assertEqual((rc, bat["broken_frames"], bat["missed"], removed(events)), (1, ["b0"], [], ["rm -rf /data/run/b1"]))
        self.assertEqual(bat["frames"][0]["error"], "列目录一直没成功")

    def test_segment_previous_is_the_frame_right_before_or_none(self):
        from gi_replay import segment_previous
        self.assertEqual(segment_previous({"frame": "0000000051", "segment": ["0000000049", "0000000050", "0000000051"]}), "0000000050")
        self.assertIsNone(segment_previous({"frame": "0000000041"}))   # the segment came back with one frame only
        self.assertIsNone(segment_previous({"frame": "0000000051", "segment": ["0000000048", "0000000051"]}))
        self.assertIsNone(segment_previous({"frame": "0000000041", "segment": ["0000000040", "0000000041"], "tone_check": True}))

    def test_single_frame_segment(self):
        names = ["session.json", "f0000000040_replay_t_a0_32x16.raw", "f0000000040.raw", "replay.json", "summary.json",
                 "index.csv"]
        self.assertEqual(segment_frame(names), ("0000000040", "replay.json", ["f0000000040_replay_t_a0_32x16.raw"],
                                                ["0000000040"]))

    def test_two_frame_segment_keeps_the_second(self):
        names = ["summary.json", "index.csv", "f0000000040.replay.json", "f0000000041.replay.json"] + [
            f"f00000000{n}_replay_{k}_32x16.raw" for n in (40, 41) for k in ("t_a0", "g_a3")]
        self.assertEqual(segment_frame(names), ("0000000041", "f0000000041.replay.json",
                                                ["f0000000041_replay_g_a3_32x16.raw", "f0000000041_replay_t_a0_32x16.raw"],
                                                ["0000000040", "0000000041"]))

    def test_unfinished_or_empty_segment(self):
        self.assertIsNone(segment_frame(["f0000000040_replay_t_a0_32x16.raw", "f0000000040.replay.json"]))
        self.assertIsNone(segment_frame(["summary.json", "replay.json"]))


class RevivePageTests(unittest.TestCase):
    def shot(self, revive):
        w, h = 200, 100
        data = bytearray(bytes([40, 120, 50, 255]) * (w * h))   # grass
        for y in range(h):
            for x in range(w):
                red = 0.28 <= x / w <= 0.72 and 0.25 <= y / h <= 0.70
                button = 0.40 <= x / w <= 0.60 and 0.86 <= y / h <= 0.93
                if revive and (red or button):
                    data[(y * w + x) * 4:(y * w + x) * 4 + 3] = bytes([90, 20, 25] if red else [236, 229, 216])
        return w, h, memoryview(bytes(data))

    def test_revive_page_is_recognised_and_the_world_is_not(self):
        self.assertTrue(revive_page(self.shot(True)))
        self.assertFalse(revive_page(self.shot(False)))


class RoamTests(unittest.TestCase):
    def roam(self, state, in_world):
        taps = []
        rng = __import__("random").Random(3)
        with patch.object(gi_replay, "Mover"), patch.object(gi_replay, "cam_turn"), patch.object(gi_replay, "cam_pitch"), \
                patch.object(gi_replay.time, "sleep"), patch.object(gi_replay.gi_enter, "raw_shot", return_value=(1, 1, b"")), \
                patch.object(gi_replay, "climbing", return_value=state == "climbing"), patch.object(gi_replay, "revive_page", return_value=False), \
                patch.object(gi_replay, "swimming", return_value=state == "swimming"), \
                patch.object(gi_replay, "lenient_in_world", return_value=(in_world, 3, 40.0)), \
                patch.object(gi_replay.subprocess, "run", side_effect=lambda cmd, **kw: taps.append(cmd[-1])):
            done = gi_replay.navigate_roam("serial", (2688, 1216), rng)
        return done, taps

    def test_climbing_drops_off_the_wall_and_other_screens_are_not_touched(self):
        done, taps = self.roam("climbing", True)   # after every leg, and once more before the frame is captured
        self.assertEqual(done["drops"], done["legs"] + 1)
        self.assertEqual(taps, [f"input tap {int(gi_replay.ATTACK[0] * 2688)} {int(gi_replay.ATTACK[1] * 1216)}"] * (done["legs"] + 1))
        done, taps = self.roam("climbing", False)   # HUD gone: a dialog or a page, never tapped
        self.assertEqual((done["drops"], [t for t in taps if "ATTACK" in t or str(int(gi_replay.ATTACK[0] * 2688)) in t]), (0, []))
        done, _ = self.roam("normal", True)
        self.assertEqual((done["drops"], done["swims"]), (0, 0))

    def test_swimming_heads_back_to_shore(self):
        done, taps = self.roam("swimming", True)   # after every leg, and once more before the frame is captured
        self.assertEqual((done["swims"], done["drops"], taps), (done["legs"] + 1, 0, []))


class ClimbingTests(unittest.TestCase):
    def shot(self, template):
        """A landscape screen whose attack-button box shows the template's cells as a light icon on a dark background."""
        w, h = 1344, 608
        data = bytearray(bytes([60, 80, 100, 255]) * (w * h))
        x0, y0, x1, y1 = (int(v * s) for v, s in zip(gi_replay.ICON_BOX, (w, h, w, h)))
        for y in range(y0, y1):
            for x in range(x0, x1):
                cell = (y - y0) * 24 // (y1 - y0) * 24 + (x - x0) * 24 // (x1 - x0)
                if template >> (575 - cell) & 1:
                    data[(y * w + x) * 4:(y * w + x) * 4 + 3] = bytes([235, 235, 235])
        return w, h, memoryview(bytes(data))

    def test_the_drop_button_is_climbing_and_the_sword_is_not(self):
        self.assertTrue(gi_replay.climbing(self.shot(gi_replay.TPL_DROP)))
        self.assertFalse(gi_replay.climbing(self.shot(gi_replay.TPL_SWORD)))
        self.assertFalse(gi_replay.climbing(self.shot(0)))


class BurstClimbTests(unittest.TestCase):
    def _run_climb_two_cycles(self, pan, pitch, pan_s):
        import subprocess
        import types

        cmds = []

        class StopAfterTwoCycles:
            def __init__(self, bur):
                self.bur = bur
                self._flag = False

            def set(self):
                self._flag = True

            def is_set(self):
                if self._flag:
                    return True
                return (self.bur.get("climb", {}).get("cycles", 0) >= 2
                        and self.bur.get("climb", {}).get("drops", 0) >= 1
                        and len(cmds) >= 6)

            def wait(self, _s):
                return self.is_set()

        a = types.SimpleNamespace(
            serial="TESTSERIAL",
            nav_seed=7,
            burst_pan=pan,
            burst_pitch=pitch,
            burst_pan_s=pan_s,
        )
        bur = {}
        stop = StopAfterTwoCycles(bur)

        def fake_run(cmd, **kw):
            cmds.append(cmd[-1])
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(gi_replay, "Mover") as mock_mover, \
                patch.object(gi_replay.subprocess, "run", side_effect=fake_run):
            mock_mover.return_value.error = None
            mock_mover.return_value.__enter__.return_value = mock_mover.return_value
            mock_mover.return_value.__exit__.return_value = False
            gi_replay.burst_climb(a, None, bur, stop, "burst", "/tmp")
        return bur, cmds

    def test_burst_climb_cycles_match_exact_requested_amplitude_and_duration(self):
        w_, h_ = gi_replay.LAND
        x_lo, x_hi = int(gi_replay.CAM_X[0] * w_), int(gi_replay.CAM_X[1] * w_)
        y_lo, y_hi = int(gi_replay.CLIMB_Y[0] * h_), int(gi_replay.CLIMB_Y[1] * h_)

        for pan, pitch, pan_s in ((0.28, 0.22, 1.8), (gi_replay.CLIMB_PAN_MAX, gi_replay.CLIMB_PITCH_MAX, gi_replay.CLIMB_SWEEP_MIN_S)):
            bur, cmds = self._run_climb_two_cycles(pan, pitch, pan_s)
            self.assertNotIn("input_error", bur)
            clb = bur["climb"]
            self.assertEqual(clb["cycles"], 2)
            self.assertGreaterEqual(clb["jumps"], 1)
            self.assertGreaterEqual(clb["drops"], 1)
            self.assertGreaterEqual(clb["sweeps"], 4)
            self.assertGreater(clb["climb_up_s"], 0.0)
            exp_dx = int(round(pan * w_))
            exp_dy = int(round(pitch * h_))
            exp_ms = int(round(pan_s * 1000))
            self.assertEqual((clb["dx_px"], clb["dy_px"], clb["sweep_ms"]), (exp_dx, exp_dy, exp_ms))
            swipes = [c for c in cmds if c.startswith("input swipe ")]
            self.assertEqual(len(swipes), clb["sweeps"])
            for sw in swipes:
                _, _, x0, y0, x1, y1, ms = sw.split()
                x0, y0, x1, y1, ms = int(x0), int(y0), int(x1), int(y1), int(ms)
                self.assertTrue(x_lo <= x0 <= x_hi and x_lo <= x1 <= x_hi, sw)
                self.assertTrue(y_lo <= y0 <= y_hi and y_lo <= y1 <= y_hi, sw)
                self.assertEqual(abs(x1 - x0), exp_dx, sw)
                self.assertEqual(abs(y1 - y0), exp_dy, sw)
                self.assertEqual(ms, exp_ms, sw)

    def test_burst_climb_input_failures_fail_closed_in_run_burst(self):
        import json
        import subprocess
        import threading
        import types

        def make_args():
            return types.SimpleNamespace(
                serial="TESTSERIAL",
                pkg="com.miHoYo.Yuanshen",
                burst=5,
                heights="540",
                burst_read="tone,depth,mv",
                burst_pan=0.20,
                burst_pitch=0.18,
                burst_pan_s=1.0,
                burst_pan_lead=0.05,
                nav_seed=0,
                roam_far=False,
                burst_at=0,
                revive=False,
                max_battery_c=40.0,
                burst_pre_run=0,
                burst_pre_angle=180,
                burst_roam=False,
                burst_combat=False,
                burst_climb=True,
                nav_run_prob=0.4,
            )

        # Case 1: non-zero adb returncode during burst_climb stops immediately without incrementing counters
        def run_nonzero(cmd, **kw):
            return subprocess.CompletedProcess(cmd, 1)

        bur1 = {}
        stop1 = threading.Event()
        with patch.object(gi_replay, "Mover") as mock_mover, \
                patch.object(gi_replay.subprocess, "run", side_effect=run_nonzero):
            mock_mover.return_value.error = None
            mock_mover.return_value.__enter__.return_value = mock_mover.return_value
            mock_mover.return_value.__exit__.return_value = False
            stop1.wait = lambda _s: False
            gi_replay.burst_climb(make_args(), None, bur1, stop1, "burst", "/tmp")
        self.assertIn("input_error", bur1)
        self.assertIn("退出码 1", bur1["input_error"])
        self.assertTrue(stop1.is_set())
        self.assertEqual(bur1["climb"]["jumps"], 0)
        self.assertEqual(bur1["climb"]["sweeps"], 0)

        # Case 2: subprocess.TimeoutExpired during burst_climb propagates to run_burst -> sends framedump_stop and returns 1
        shell_calls = []
        go_seen = threading.Event()
        timeout_fired = threading.Event()

        class FakeDev:
            def shell(self, cmd):
                shell_calls.append(cmd)
                if "framedump_go" in cmd:
                    go_seen.set()
                return "12345" if cmd.startswith("pidof ") else ""

        def run_timeout_on_sweep(cmd, **kw):
            if "input swipe" in cmd[-1]:
                go_seen.wait(2.0)
                timeout_fired.set()
                raise subprocess.TimeoutExpired(cmd, 31.0)
            return subprocess.CompletedProcess(cmd, 0)

        sample_calls = {"n": 0}

        def fake_sample(_dev, _seg, _pid):
            sample_calls["n"] += 1
            if sample_calls["n"] == 1:
                return {"files": 0, "data_free": 10_000_000_000, "done": []}
            if sample_calls["n"] == 2:
                self.assertTrue(timeout_fired.wait(2.0), "timeout did not fire in climb thread")
                # Let climb thread finish recording bur["input_error"]
                for _ in range(50):
                    if rec.get("burst", {}).get("input_error"):
                        break
                    gi_replay.time.sleep(0.005)
                return {"files": 2, "data_free": 9_900_000_000, "battery_c": 32.0, "done": []}
            done = ["summary.json"] if any("framedump_stop" in c for c in shell_calls) else []
            return {"files": 2, "data_free": 9_900_000_000, "battery_c": 32.0, "done": done}

        rec = {}
        steps = []
        a = make_args()
        a.burst_pan_lead = 0.0
        orig_event = gi_replay.threading.Event

        class FastEvent(orig_event):
            def wait(self, timeout=None):
                return super().wait(0.0 if timeout else timeout)

        with patch.object(gi_replay, "Mover") as mock_mover, \
                patch.object(gi_replay.ab, "batt_temp_c", return_value=32.0), \
                patch.object(gi_replay, "burst_sample", side_effect=fake_sample), \
                patch.object(gi_replay, "pull_bytes", return_value=json.dumps({"captured": 2, "err": ""}).encode()), \
                patch.object(gi_replay.subprocess, "run", side_effect=run_timeout_on_sweep), \
                patch.object(gi_replay.threading, "Event", FastEvent):
            mock_mover.return_value.error = None
            mock_mover.return_value.__enter__.return_value = mock_mover.return_value
            mock_mover.return_value.__exit__.return_value = False
            rc = gi_replay.run_burst(a, FakeDev(), "/tmp", "/data/data/pkg/files/i3dump", steps.append, rec)

        self.assertEqual(rc, 1)
        self.assertIn("input_error", rec["burst"])
        self.assertIn("TimeoutExpired", rec["burst"]["input_error"])
        self.assertEqual(rec["burst"]["climb"]["sweeps"], 0)
        self.assertNotIn("seg", rec["burst"])
        self.assertTrue(any("framedump_stop" in c for c in shell_calls), shell_calls)

    def test_burst_climb_real_mover_move_failure_and_timeout_release_up_and_fail_closed(self):
        import json
        import subprocess
        import threading
        import types

        def run_case(fail_mode, mid_burst):
            adb_cmds = []
            shell_calls = []
            go_seen = threading.Event()
            move_failed = threading.Event()

            class FakeDev:
                def shell(self, cmd):
                    shell_calls.append(cmd)
                    if "framedump_go" in cmd:
                        go_seen.set()
                    return "12345" if cmd.startswith("pidof ") else ""

            def fake_run(cmd, **kw):
                sh_cmd = cmd[-1]
                adb_cmds.append(sh_cmd)
                if "input motionevent MOVE" in sh_cmd:
                    if mid_burst:
                        go_seen.wait(2.0)
                    move_failed.set()
                    if fail_mode == "nonzero":
                        return subprocess.CompletedProcess(cmd, 1)
                    raise subprocess.TimeoutExpired(cmd, 60.0)
                return subprocess.CompletedProcess(cmd, 0)

            sample_calls = {"n": 0}

            def fake_sample(_dev, _seg, _pid):
                sample_calls["n"] += 1
                if sample_calls["n"] == 1:
                    return {"files": 0, "data_free": 10_000_000_000, "done": []}
                if mid_burst and sample_calls["n"] == 2:
                    self.assertTrue(move_failed.wait(2.0), "MOVE failure did not trigger")
                    for _ in range(50):
                        if rec.get("burst", {}).get("input_error"):
                            break
                        gi_replay.time.sleep(0.005)
                    return {"files": 5, "data_free": 9_900_000_000, "battery_c": 32.0, "done": []}
                done = ["summary.json"] if any("framedump_stop" in c for c in shell_calls) or sample_calls["n"] >= 3 else []
                return {"files": 5, "data_free": 9_900_000_000, "battery_c": 32.0, "done": done}

            a = types.SimpleNamespace(
                serial="TESTSERIAL",
                pkg="com.miHoYo.Yuanshen",
                burst=5,
                heights="540",
                burst_read="tone,depth,mv",
                burst_pan=0.20,
                burst_pitch=0.18,
                burst_pan_s=1.0,
                burst_pan_lead=0.0 if mid_burst else 0.5,
                nav_seed=0,
                roam_far=False,
                burst_at=0,
                revive=False,
                max_battery_c=40.0,
                burst_pre_run=0,
                burst_pre_angle=180,
                burst_roam=False,
                burst_combat=False,
                burst_climb=True,
                nav_run_prob=0.4,
            )
            rec = {}
            steps = []
            # Keep real Mover (do NOT mock Mover); only mock subprocess.run and device queries
            with patch.object(gi_replay.ab, "batt_temp_c", return_value=32.0), \
                    patch.object(gi_replay, "burst_sample", side_effect=fake_sample), \
                    patch.object(gi_replay, "pull_bytes", return_value=json.dumps({"captured": 5, "err": ""}).encode()), \
                    patch.object(subprocess, "run", side_effect=fake_run):
                rc = gi_replay.run_burst(a, FakeDev(), "/tmp", "/data/data/pkg/files/i3dump", steps.append, rec)
            return rc, rec, adb_cmds, shell_calls

        for mode, err_sub in (("nonzero", "退出码 1"), ("timeout", "TimeoutExpired")):
            for mid_burst in (False, True):
                rc, rec, adb_cmds, shell_calls = run_case(mode, mid_burst)
                self.assertEqual(rc, 1, (mode, mid_burst, rec))
                self.assertIn("input_error", rec["burst"], (mode, mid_burst, rec))
                self.assertIn("input motionevent MOVE", rec["burst"]["input_error"], (mode, mid_burst, rec))
                self.assertIn(err_sub, rec["burst"]["input_error"], (mode, mid_burst, rec))
                self.assertNotIn("seg", rec["burst"], (mode, mid_burst, rec))
                self.assertEqual(rec["burst"]["climb"]["climb_up_s"], 0.0, (mode, mid_burst, rec))
                down_idx = next((i for i, c in enumerate(adb_cmds) if c.startswith("input motionevent DOWN ")), None)
                up_idx = next((i for i, c in enumerate(adb_cmds) if c.startswith("input motionevent UP ")), None)
                self.assertIsNotNone(down_idx, (mode, mid_burst, adb_cmds))
                self.assertIsNotNone(up_idx, (mode, mid_burst, adb_cmds))
                self.assertGreater(up_idx, down_idx, (mode, mid_burst, adb_cmds))
                if mid_burst:
                    self.assertTrue(any("framedump_stop" in c for c in shell_calls), (mode, shell_calls))

    def test_burst_climb_waits_for_inflight_move_and_fails_on_late_timeout_or_hang(self):
        import json
        import subprocess
        import threading
        import types

        def make_args():
            return types.SimpleNamespace(
                serial="TESTSERIAL",
                pkg="com.miHoYo.Yuanshen",
                burst=5,
                heights="540",
                burst_read="tone,depth,mv",
                burst_pan=0.20,
                burst_pitch=0.18,
                burst_pan_s=0.8,
                burst_pan_lead=0.0,
                nav_seed=0,
                roam_far=False,
                burst_at=0,
                revive=False,
                max_battery_c=40.0,
                burst_pre_run=0,
                burst_pre_angle=180,
                burst_roam=False,
                burst_combat=False,
                burst_climb=True,
                nav_run_prob=0.4,
            )

        # Subcase A: summary.json completes while MOVE is still in-flight, then MOVE times out and UP is sent
        adb_cmds = []
        move_started = threading.Event()
        summary_returned = threading.Event()

        class FakeDev:
            def shell(self, cmd):
                return "12345" if cmd.startswith("pidof ") else ""

        def fake_run_late_timeout(cmd, **kw):
            sh_cmd = cmd[-1]
            adb_cmds.append(sh_cmd)
            if "input motionevent MOVE" in sh_cmd:
                move_started.set()
                summary_returned.wait(2.0)
                gi_replay.time.sleep(0.08)
                raise subprocess.TimeoutExpired(cmd, 60.0)
            return subprocess.CompletedProcess(cmd, 0)

        sample_n = {"n": 0}

        def fake_sample(_dev, _seg, _pid):
            sample_n["n"] += 1
            if sample_n["n"] == 1:
                return {"files": 0, "data_free": 10_000_000_000, "done": []}
            self.assertTrue(move_started.wait(2.0), "MOVE did not start")
            summary_returned.set()
            return {"files": 5, "data_free": 9_900_000_000, "battery_c": 32.0, "done": ["summary.json"]}

        join_timeouts = []
        orig_join = threading.Thread.join

        def spy_join(self_t, timeout=None):
            join_timeouts.append(timeout)
            return orig_join(self_t, timeout=timeout)

        rec = {}
        steps = []
        with patch.object(gi_replay.ab, "batt_temp_c", return_value=32.0), \
                patch.object(gi_replay, "burst_sample", side_effect=fake_sample), \
                patch.object(gi_replay, "pull_bytes", return_value=json.dumps({"captured": 5, "err": ""}).encode()), \
                patch.object(subprocess, "run", side_effect=fake_run_late_timeout), \
                patch.object(threading.Thread, "join", spy_join):
            rc = gi_replay.run_burst(make_args(), FakeDev(), "/tmp", "/data/data/pkg/files/i3dump", steps.append, rec)

        self.assertEqual(rc, 1)
        self.assertNotIn("seg", rec["burst"])
        self.assertIn("input_error", rec["burst"])
        self.assertIn("TimeoutExpired", rec["burst"]["input_error"])
        self.assertTrue(any(t is not None and t >= 85 for t in join_timeouts), join_timeouts)
        self.assertTrue(any(c.startswith("input motionevent UP ") for c in adb_cmds), adb_cmds)

        # Subcase B: pan thread stays alive past join deadline -> still fails closed and does not set seg
        release_hang = threading.Event()
        self.addCleanup(release_hang.set)
        hang_started = threading.Event()
        started_threads = []
        orig_start = threading.Thread.start

        def track_start(self_t):
            started_threads.append(self_t)
            return orig_start(self_t)

        def fake_run_hang(cmd, **kw):
            sh_cmd = cmd[-1]
            if "input motionevent MOVE" in sh_cmd:
                hang_started.set()
                release_hang.wait(5.0)
            return subprocess.CompletedProcess(cmd, 0)

        sample_b = {"n": 0}

        def fake_sample_b(_dev, _seg, _pid):
            sample_b["n"] += 1
            if sample_b["n"] == 1:
                return {"files": 0, "data_free": 10_000_000_000, "done": []}
            self.assertTrue(hang_started.wait(2.0), "hanging MOVE did not start")
            return {"files": 5, "data_free": 9_900_000_000, "battery_c": 32.0, "done": ["summary.json"]}

        def fast_cap_join(self_t, timeout=None):
            return orig_join(self_t, timeout=min(timeout, 0.08) if timeout is not None else 0.08)

        rec_b = {}
        with patch.object(gi_replay.ab, "batt_temp_c", return_value=32.0), \
                patch.object(gi_replay, "burst_sample", side_effect=fake_sample_b), \
                patch.object(gi_replay, "pull_bytes", return_value=json.dumps({"captured": 5, "err": ""}).encode()), \
                patch.object(subprocess, "run", side_effect=fake_run_hang), \
                patch.object(threading.Thread, "start", track_start), \
                patch.object(threading.Thread, "join", fast_cap_join):
            try:
                rc_b = gi_replay.run_burst(make_args(), FakeDev(), "/tmp", "/data/data/pkg/files/i3dump", lambda _m: None, rec_b)
            finally:
                # Unblock and drain background threads BEFORE leaving subprocess.run patch so real adb is never invoked
                release_hang.set()
                for t in started_threads:
                    orig_join(t, timeout=2.0)

        self.assertFalse(any(t.is_alive() for t in started_threads), started_threads)
        self.assertEqual(rc_b, 1)
        self.assertNotIn("seg", rec_b["burst"])
        self.assertIn("停止超时", rec_b["burst"].get("input_error", ""))

    def test_burst_climb_real_mover_down_timeout_still_attempts_up_and_preserves_error(self):
        import json
        import subprocess
        import types

        class FakeDev:
            def shell(self, cmd):
                return "12345" if cmd.startswith("pidof ") else ""

        for down_mode, expected_err in (("timeout", "TimeoutExpired"), ("signal", "退出码 -15")):
            for up_rc in (0, 1):
                adb_cmds = []

                def fake_run(cmd, **kw):
                    sh_cmd = cmd[-1]
                    adb_cmds.append(sh_cmd)
                    if "input motionevent DOWN" in sh_cmd:
                        if down_mode == "timeout":
                            raise subprocess.TimeoutExpired(cmd, 60.0)
                        return subprocess.CompletedProcess(cmd, -15)
                    if "input motionevent UP" in sh_cmd:
                        return subprocess.CompletedProcess(cmd, up_rc)
                    return subprocess.CompletedProcess(cmd, 0)

                a = types.SimpleNamespace(
                    serial="TESTSERIAL",
                    pkg="com.miHoYo.Yuanshen",
                    burst=5,
                    heights="540",
                    burst_read="tone,depth,mv",
                    burst_pan=0.20,
                    burst_pitch=0.18,
                    burst_pan_s=0.8,
                    burst_pan_lead=0.5,
                    nav_seed=0,
                    roam_far=False,
                    burst_at=0,
                    revive=False,
                    max_battery_c=40.0,
                    burst_pre_run=0,
                    burst_pre_angle=180,
                    burst_roam=False,
                    burst_combat=False,
                    burst_climb=True,
                    nav_run_prob=0.4,
                )
                rec = {}
                with patch.object(gi_replay.ab, "batt_temp_c", return_value=32.0), \
                        patch.object(gi_replay, "burst_sample", return_value={"files": 0, "data_free": 10_000_000_000, "done": []}), \
                        patch.object(gi_replay, "pull_bytes", return_value=json.dumps({"captured": 0, "err": ""}).encode()), \
                        patch.object(subprocess, "run", side_effect=fake_run):
                    rc = gi_replay.run_burst(a, FakeDev(), "/tmp", "/data/data/pkg/files/i3dump", lambda _m: None, rec)

                self.assertEqual(rc, 1, (down_mode, up_rc, rec))
                self.assertNotIn("seg", rec["burst"], (down_mode, up_rc, rec))
                self.assertIn("input motionevent DOWN", rec["burst"]["input_error"], (down_mode, up_rc, rec))
                self.assertIn(expected_err, rec["burst"]["input_error"], (down_mode, up_rc, rec))
                self.assertTrue(any(c.startswith("input motionevent DOWN ") for c in adb_cmds), (down_mode, up_rc, adb_cmds))
                self.assertTrue(any(c.startswith("input motionevent UP ") for c in adb_cmds), (down_mode, up_rc, adb_cmds))

    def test_legacy_mover_recovers_from_transient_nonzero_exit(self):
        import subprocess
        import threading

        for motion, expected_prefix, min_cmds in (
            ("run", "input motionevent MOVE ", 3),   # DOWN(rc=1) + MOVE(0) + MOVE(0) + UP
            ("turn", "input swipe ", 2),             # swipe(rc=1) + swipe(0)
            ("static", "input tap ", 2),             # tap(rc=1) + tap(0)
        ):
            cmds = []
            enough = threading.Event()

            def fake_run(cmd, **kw):
                sh_cmd = cmd[-1]
                cmds.append(sh_cmd)
                if len(cmds) >= min_cmds:
                    enough.set()
                return subprocess.CompletedProcess(cmd, 1 if len(cmds) == 1 else 0)

            orig_event = gi_replay.threading.Event

            class FastWaitEvent(orig_event):
                def wait(self, timeout=None):
                    return super().wait(0.005 if timeout else timeout)

            with patch.object(subprocess, "run", side_effect=fake_run), \
                    patch.object(gi_replay.Mover.__init__.__globals__["threading"], "Event", FastWaitEvent):
                with gi_replay.Mover("TESTSERIAL", motion) as mv:
                    self.assertTrue(enough.wait(2.0), (motion, cmds))
                self.assertIsNone(mv.error, (motion, mv.error))

            matching = [c for c in cmds if c.startswith(expected_prefix)]
            self.assertGreaterEqual(len(matching), 2, (motion, cmds))
            if motion == "run":
                self.assertTrue(any(c.startswith("input motionevent UP ") for c in cmds), cmds)

        # Missing adb executable (OSError) stops legacy Mover after 1 attempt without spinning
        for motion in ("run", "turn", "static"):
            attempts = []

            def fail_launch(cmd, **kw):
                attempts.append(cmd[-1])
                raise FileNotFoundError("adb")

            with patch.object(subprocess, "run", side_effect=fail_launch):
                with gi_replay.Mover("TESTSERIAL", motion) as mv:
                    mv.t.join(timeout=1.0)
                self.assertFalse(mv.t.is_alive(), motion)
            self.assertEqual(len(attempts), 1, (motion, attempts))

    def test_ui_layer_and_segment_pairs_options(self):
        import os
        import subprocess
        import sys

        script = str(Path(gi_replay.__file__).resolve())
        res = subprocess.run([sys.executable, script, "SERIAL", "--so", "/tmp/dummy.so", "--ui-layer"], capture_output=True,
                             text=True, env={**os.environ, "PF_LOCK_FDS": "1"})
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("--ui 要 --beauty", res.stderr)
        res = subprocess.run([sys.executable, script, "SERIAL", "--so", "/tmp/dummy.so", "--beauty", "--batch", "3", "--segment-pairs"],
                             capture_output=True, text=True, env={**os.environ, "PF_LOCK_FDS": "1"})
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("--segment-pairs 要 --segment-frames 2", res.stderr)
        for argv in (["--burst-read", "tone,light,depth,"], ["--knob", "framedump_beauty_read=tone,light,depth,"]):
            res = subprocess.run([sys.executable, script, "SERIAL", "--so", "/tmp/dummy.so", "--beauty", "--burst", "2", *argv],
                                 capture_output=True, text=True, env={**os.environ, "PF_LOCK_FDS": "1"})
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("空项或不认识的通道", res.stderr)

    def test_burst_climb_cli_validation_and_help(self):
        import os
        import subprocess
        import sys

        script = str(Path(gi_replay.__file__).resolve())
        env = {**os.environ, "PF_LOCK_FDS": "1"}
        r_help = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, env=env)
        self.assertEqual(r_help.returncode, 0, r_help.stderr)
        self.assertIn("--burst-climb", r_help.stdout)
        self.assertIn("--burst-pitch", r_help.stdout)
        self.assertIn("0.32", r_help.stdout)
        self.assertIn("0.8", r_help.stdout)

        cases = [
            (["SERIAL", "--so", "/tmp/dummy.so", "--burst-climb"], "--burst-climb 要 --burst"),
            (["SERIAL", "--so", "/tmp/dummy.so", "--beauty", "--burst", "5", "--burst-climb", "--burst-roam"], "互斥"),
            (["SERIAL", "--so", "/tmp/dummy.so", "--beauty", "--burst", "5", "--burst-climb", "--burst-combat"], "互斥"),
            (["SERIAL", "--so", "/tmp/dummy.so", "--beauty", "--burst", "5", "--burst-climb", "--burst-pitch", "0.9"], "--burst-pitch"),
            (["SERIAL", "--so", "/tmp/dummy.so", "--beauty", "--burst", "5", "--burst-climb", "--burst-pan", "0.5"], "--burst-pan"),
            (["SERIAL", "--so", "/tmp/dummy.so", "--beauty", "--burst", "5", "--burst-climb", "--burst-pan-s", "0.2"], "--burst-pan-s"),
            (["SERIAL", "--so", "/tmp/dummy.so", "--beauty", "--burst", "5", "--burst-climb", "--burst-pan", "0", "--burst-pitch", "0"], "不同时为 0"),
        ]
        for argv, expected_err in cases:
            res = subprocess.run([sys.executable, script, *argv], capture_output=True, text=True, env=env)
            self.assertNotEqual(res.returncode, 0, f"expected failure for {argv}")
            self.assertIn(expected_err, res.stderr, f"argv={argv} stderr={res.stderr!r}")

    def test_verify_staged_replay_files_allows_variable_bpp_diag_buffers(self):
        import hashlib
        import tempfile
        from capture_run import CaptureRunError

        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            # 16x16: 4bpp dataset channel (t_a0) + 4bpp game outputs (T_a0, M_a0) + 1bpp & 8bpp diagnostic buffers
            files = {
                "f0000002362_replay_t_a0_16x16.raw": b"\x01" * (16 * 16 * 4),
                "f0000002362_replay_T_a0_16x16.raw": b"\x02" * (16 * 16 * 4),
                "f0000002362_replay_M_a0_16x16.raw": b"\x03" * (16 * 16 * 4),
                "f0000002362_replay_m6_a0_16x16.raw": b"\x04" * (16 * 16 * 1),
                "f0000002362_replay_N8_a0_16x16.raw": b"\x05" * (16 * 16 * 8),
            }
            shas = {}
            for name, data in files.items():
                (stage / name).write_bytes(data)
                shas[name] = hashlib.sha256(data).hexdigest()
            rep = {"frame": 2362, "passes": {"tone_check": True}, "files": list(files)}

            got = gi_replay._verify_staged_replay_files(str(stage), rep, "b0", expected_sha256=shas)
            self.assertEqual(got, list(files))

            # Variable-bpp diagnostic buffer with corrupted SHA-256 is still rejected
            bad_shas = {**shas, "f0000002362_replay_m6_a0_16x16.raw": "0" * 64}
            with self.assertRaises(CaptureRunError):
                gi_replay._verify_staged_replay_files(str(stage), rep, "b0", expected_sha256=bad_shas)

            # Truncated 4bpp game output (M_a0) is rejected even if SHA-256 matches the truncated file
            trunc = b"\x03" * (16 * 16 * 2)
            (stage / "f0000002362_replay_M_a0_16x16.raw").write_bytes(trunc)
            trunc_shas = {**shas, "f0000002362_replay_M_a0_16x16.raw": hashlib.sha256(trunc).hexdigest()}
            with self.assertRaises(CaptureRunError):
                gi_replay._verify_staged_replay_files(str(stage), rep, "b0", expected_sha256=trunc_shas)

    def test_genshin_motion_blur_pref_gate_fail_closed(self):
        import json as jsonlib
        import urllib.parse

        def make_xml(save_items, custom_grades=None):
            gd = {"globalPerfData": jsonlib.dumps({"saveItems": save_items})}
            if custom_grades is not None:
                gd["graphicsData"] = jsonlib.dumps({"customVolatileGrades": custom_grades})
            return f'<map><string name="GENERAL_DATA">{urllib.parse.quote(jsonlib.dumps(gd))}</string></map>'

        ok, info, err = gi_replay.parse_genshin_motion_blur_pref(
            make_xml([{"entryType": 18, "index": 4}, {"entryType": 11, "index": 0}], [{"key": 11, "value": 1}])
        )
        self.assertTrue(ok, err)
        self.assertIsNone(err)
        self.assertEqual(info, {"entry_type": 11, "index": 0, "custom_grade": 1})

        # Non-zero index (e.g. 3=非常高, 1=低) -> fail-closed
        for bad_idx in (1, 2, 3):
            ok, info, err = gi_replay.parse_genshin_motion_blur_pref(
                make_xml([{"entryType": 11, "index": bad_idx}])
            )
            self.assertFalse(ok)
            self.assertEqual(info["index"], bad_idx)
            self.assertIn("动态模糊未关闭", err)

        # Missing entryType=11, empty XML, corrupt XML -> fail-closed
        for xml in ("", "<map></map>", make_xml([{"entryType": 18, "index": 4}]), '<map><string name="GENERAL_DATA">{bad</string></map>'):
            ok, _, err = gi_replay.parse_genshin_motion_blur_pref(xml)
            self.assertFalse(ok, f"expected fail-closed for {xml!r}")
            self.assertTrue(err)

    def test_tonemap_motion_blur_binding_gate_fail_closed(self):
        clean_manifest = {
            "frame": 1850,
            "passes": {"tonemap": [{"w": 2140, "h": 968, "fmt": 37}]},
            "reads": [{
                "height": 540,
                "tonemap": [{"draw": 0, "reads": [
                    {"binding": 0, "w": 1194, "h": 540, "kind": "tier", "fmt": 122},
                    {"binding": 1, "w": 535, "h": 242, "kind": "other", "fmt": 122},
                    {"binding": 2, "w": 4, "h": 4, "kind": "other", "fmt": 43},
                ]}],
            }],
        }
        self.assertIsNone(gi_replay.tonemap_motion_blur_problem(clean_manifest))

        # 1070x484 half-res motion blur binding -> rejected
        blur_manifest = {
            "frame": 1780,
            "passes": {"tonemap": [{"w": 2140, "h": 968, "fmt": 37}]},
            "reads": [{
                "height": 540,
                "tonemap": [{"draw": 0, "reads": [
                    {"binding": 0, "w": 1194, "h": 540, "kind": "tier", "fmt": 122},
                    {"binding": 1, "w": 1070, "h": 484, "kind": "other", "fmt": 122},
                    {"binding": 2, "w": 1070, "h": 484, "kind": "other", "fmt": 9},
                ]}],
            }],
        }
        why = gi_replay.tonemap_motion_blur_problem(blur_manifest)
        self.assertIsNotNone(why)
        self.assertIn("1070x484", why)

        # Generic native half-res B10G11R11/R8 binding (e.g. 1920x1080 -> 960x540) -> rejected
        half_manifest = {
            "frame": 100,
            "passes": {"tonemap": [{"w": 1920, "h": 1080, "fmt": 37}]},
            "reads": [{
                "height": 720,
                "tonemap": [{"draw": 0, "reads": [
                    {"binding": 0, "w": 1280, "h": 720, "kind": "tier", "fmt": 122},
                    {"binding": 1, "w": 960, "h": 540, "kind": "other", "fmt": 9},
                ]}],
            }],
        }
        self.assertIsNotNone(gi_replay.tonemap_motion_blur_problem(half_manifest))

        # 1070x484 fmt=37 (RGBA8 sword-slash refraction/distortion, not B10G11R11/R8 motion blur) -> allowed
        slash_manifest = {
            "frame": 2560,
            "passes": {"tonemap": [{"w": 2140, "h": 968, "fmt": 37}]},
            "reads": [{
                "height": 540,
                "tonemap": [{"draw": 0, "reads": [
                    {"binding": 0, "w": 1070, "h": 484, "kind": "other", "fmt": 37},
                    {"binding": 1, "w": 1194, "h": 540, "kind": "tier", "fmt": 122},
                    {"binding": 2, "w": 535, "h": 242, "kind": "other", "fmt": 122},
                ]}],
            }],
        }
        self.assertIsNone(gi_replay.tonemap_motion_blur_problem(slash_manifest))

        # 2-op half-res post.ops transient sword-slash VFX (no directional blur pass) -> allowed;
        # >=3-op half-res post.ops (directional motion blur ON: 4 half-res ops) -> rejected.
        vfx_2op = {
            "frame": 2696,
            "passes": {
                "tonemap": [{"w": 2140, "h": 968, "fmt": 37}],
                "post": {"ops": ["a:2140x968", "b:1070x484", "c:1070x484", "d:535x242"]},
            },
            "reads": blur_manifest["reads"],
        }
        self.assertIsNone(gi_replay.tonemap_motion_blur_problem(vfx_2op))
        mb_4op = {
            "frame": 1780,
            "passes": {
                "tonemap": [{"w": 2140, "h": 968, "fmt": 37}],
                "post": {"ops": ["a:2140x968", "b:1070x484", "b:1070x484", "c:1070x484", "d:1070x484", "e:535x242"]},
            },
            "reads": blur_manifest["reads"],
        }
        self.assertIsNotNone(gi_replay.tonemap_motion_blur_problem(mb_4op))

        # Missing reads / tonemap -> fail-closed
        self.assertIsNotNone(gi_replay.tonemap_motion_blur_problem({"frame": 1}))
        self.assertIsNotNone(gi_replay.tonemap_motion_blur_problem({"frame": 1, "reads": [{"height": 540}]}))

    def test_keep_composited_ui_cli_requires_ui_layer(self):
        import os
        import subprocess
        import sys

        script = str(Path(gi_replay.__file__).resolve())
        env = {**os.environ, "PF_LOCK_FDS": "1"}
        res = subprocess.run(
            [sys.executable, script, "SERIAL", "--so", "/tmp/dummy.so", "--beauty", "--keep-composited-ui"],
            capture_output=True, text=True, env=env,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("--keep-composited-ui", res.stderr)

    def test_motion_blur_gate_skips_probe_and_light_stage(self):
        import types
        mk = lambda **kw: types.SimpleNamespace(
            **{"pkg": gi_replay.GENSHIN_PKG, "beauty": True, "probe": False, "beauty_stage": "full", "allow_motion_blur": False, **kw}
        )
        self.assertTrue(gi_replay._motion_blur_gate_enabled(mk()))
        self.assertFalse(gi_replay._motion_blur_gate_enabled(mk(probe=True)))
        self.assertFalse(gi_replay._motion_blur_gate_enabled(mk(beauty_stage="light")))
        self.assertFalse(gi_replay._motion_blur_gate_enabled(mk(allow_motion_blur=True)))
        self.assertFalse(gi_replay._motion_blur_gate_enabled(mk(beauty=False)))

    def test_accept_segment_and_burst_finish_enforce_motion_blur_gate(self):
        import hashlib
        import json as jsonlib
        import types

        clean_reads = [{"height": 16, "tonemap": [{"draw": 0, "reads": [
            {"binding": 0, "w": 32, "h": 16, "kind": "tier", "fmt": 122},
            {"binding": 1, "w": 535, "h": 242, "kind": "other", "fmt": 122},
        ]}]}]
        blur_reads = [{"height": 16, "tonemap": [{"draw": 0, "reads": [
            {"binding": 0, "w": 32, "h": 16, "kind": "tier", "fmt": 122},
            {"binding": 1, "w": 1070, "h": 484, "kind": "other", "fmt": 122},
            {"binding": 2, "w": 1070, "h": 484, "kind": "other", "fmt": 9},
        ]}]}]

        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "stage"
            stage.mkdir()
            raw_name = "f0000000100_replay_t_a0_32x16.raw"
            (stage / raw_name).write_bytes(b"\x00" * (32 * 16 * 4))
            base_doc = {
                "frame": 100, "fence_ok": True, "err": "", "files": [raw_name],
                "passes": {"tonemap": [{"w": 2140, "h": 968, "fmt": 37}]},
            }
            (stage / "b0_replay.json").write_text(jsonlib.dumps({**base_doc, "reads": blur_reads}), encoding="utf-8")
            check = {"broken": False, "verified": True}
            bad = gi_replay.accept_segment(str(stage), "b0", check, [16], ["tonemapped"], check_motion_blur=True)
            self.assertTrue(bad["broken"])
            self.assertIn("1070x484", bad["error"])

            (stage / "b0_replay.json").write_text(jsonlib.dumps({**base_doc, "reads": clean_reads}), encoding="utf-8")
            good = gi_replay.accept_segment(str(stage), "b0", check, [16], ["tonemapped"], check_motion_blur=True)
            self.assertFalse(good["broken"])

            # burst_finish with Genshin beauty fails closed on 1070x484 binding, passes on clean reads
            for reads, allow_mb, expect_rc in (
                (blur_reads, False, 1),
                (blur_reads, True, 0),
                (clean_reads, False, 0),
            ):
                broot = Path(tmp) / f"b_{allow_mb}_{expect_rc}"
                bdir = broot / "burst"
                bdir.mkdir(parents=True)
                (bdir / raw_name).write_bytes(b"\x00" * (32 * 16 * 4))
                (bdir / "f0000000100.replay.json").write_text(
                    jsonlib.dumps({**base_doc, "present_ns": 1000, "interval_ns": 1000, "reads": reads}) + "\n",
                    encoding="utf-8",
                )
                (bdir / "index.csv").write_text("seq,frame,t_ns,dt_ns,gap_before\n0,100,1000,1000,0\n", encoding="utf-8")
                (bdir / "summary.json").write_text('{"first_frame":100,"last_frame":100,"err":""}\n', encoding="utf-8")
                a = types.SimpleNamespace(
                    serial="SERIAL", pkg=gi_replay.GENSHIN_PKG, beauty=True,
                    allow_motion_blur=allow_mb, burst=1, heights="16", burst_read="tone",
                )
                bur = {"summary": {"first_frame": 100, "last_frame": 100, "err": ""}, "pid_changed": False}
                rc = gi_replay.burst_finish(a, str(broot), bur, lambda _m: None)
                self.assertEqual(rc, expect_rc, f"reads_blur={reads is blur_reads} allow_mb={allow_mb} problems={bur.get('problems')}")

    def test_burst_finish_motion_blur_gate_isolated_vs_persistent(self):
        import json as jsonlib
        import types

        clean_reads = [{"height": 16, "tonemap": [{"draw": 0, "reads": [
            {"binding": 0, "w": 32, "h": 16, "kind": "tier", "fmt": 122},
            {"binding": 1, "w": 535, "h": 242, "kind": "other", "fmt": 122},
        ]}]}]
        blur_reads = [{"height": 16, "tonemap": [{"draw": 0, "reads": [
            {"binding": 0, "w": 32, "h": 16, "kind": "tier", "fmt": 122},
            {"binding": 1, "w": 1070, "h": 484, "kind": "other", "fmt": 122},
            {"binding": 2, "w": 1070, "h": 484, "kind": "other", "fmt": 9},
        ]}]}]

        def run_case(n_frames, blur_frames=(), missing_reads_frames=()):
            with tempfile.TemporaryDirectory() as tmp:
                broot = Path(tmp) / "run"
                bdir = broot / "burst"
                bdir.mkdir(parents=True)
                rows = ["seq,frame,t_ns,dt_ns,gap_before"]
                for i in range(n_frames):
                    fnum = 100 + i
                    raw_name = f"f{fnum:010d}_replay_t_a0_32x16.raw"
                    (bdir / raw_name).write_bytes(b"\x00" * (32 * 16 * 4))
                    doc = {
                        "frame": fnum, "fence_ok": True, "err": "", "files": [raw_name],
                        "present_ns": 1000 + i * 100, "interval_ns": 100,
                        "passes": {"tonemap": [{"w": 2140, "h": 968, "fmt": 37}]},
                    }
                    if fnum not in missing_reads_frames:
                        doc["reads"] = blur_reads if fnum in blur_frames else clean_reads
                    (bdir / f"f{fnum:010d}.replay.json").write_text(jsonlib.dumps(doc) + "\n", encoding="utf-8")
                    rows.append(f"{i},{fnum},{1000 + i * 100},100,0")
                (bdir / "index.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
                (bdir / "summary.json").write_text(
                    jsonlib.dumps({"first_frame": 100, "last_frame": 100 + n_frames - 1, "err": ""}) + "\n",
                    encoding="utf-8",
                )
                a = types.SimpleNamespace(
                    serial="SERIAL", pkg=gi_replay.GENSHIN_PKG, beauty=True,
                    allow_motion_blur=False, burst=n_frames, heights="16", burst_read="tone",
                )
                bur = {"summary": {"first_frame": 100, "last_frame": 100 + n_frames - 1, "err": ""}, "pid_changed": False}
                rc = gi_replay.burst_finish(a, str(broot), bur, lambda _m: None)
                return rc, bur

        # Isolated 1-2 frame transient VFX in 24 frames (8.3% <= 10%, max_run=2 < 4) -> allowed & recorded
        rc, bur = run_case(24, blur_frames=(105, 106))
        self.assertEqual(rc, 0, bur.get("problems"))
        self.assertEqual(bur.get("tonemap_halfres_mb_frames"), [105, 106])

        # Persistent >=4 consecutive frames in 60 frames (6.7% <= 10%, max_run=4 >= 4) -> fail-closed
        rc, bur = run_case(60, blur_frames=(105, 106, 107, 108))
        self.assertEqual(rc, 1)
        self.assertTrue(any("1070x484" in p for p in bur.get("problems", [])))

        # Short burst <=3 frames with even 1 frame -> fail-closed
        rc, bur = run_case(3, blur_frames=(101,))
        self.assertEqual(rc, 1)
        self.assertTrue(any("1070x484" in p for p in bur.get("problems", [])))

        # Non-consecutive 2 frames in 12 frames (16.7% > 10%) -> fail-closed
        rc, bur = run_case(12, blur_frames=(102, 108))
        self.assertEqual(rc, 1)
        self.assertTrue(any("1070x484" in p for p in bur.get("problems", [])))

        # Even 1 frame missing reads in 12 frames -> always fail-closed
        rc, bur = run_case(12, missing_reads_frames=(105,))
        self.assertEqual(rc, 1)
        self.assertTrue(any("缺少 reads" in p for p in bur.get("problems", [])))

    def test_burst_finish_fails_closed_on_non_first_native_history(self):
        import json as jsonlib
        import types

        clean_reads = [{"height": 16, "tonemap": [{"draw": 0, "reads": [
            {"binding": 0, "w": 32, "h": 16, "kind": "tier", "fmt": 122},
        ]}], "between": []}]
        nh_reads = [{"height": 16, "tonemap": [{"draw": 0, "reads": [
            {"binding": 0, "w": 32, "h": 16, "kind": "tier", "fmt": 122},
        ]}], "between": [{"post": 1, "w": 32, "h": 16, "draws": [{"draw": 0, "reads": [
            {"binding": 1, "w": 2140, "h": 968, "kind": "native", "fmt": 122},
        ]}]}]}]

        def run_nh(nh_frames, allow_nh=False):
            with tempfile.TemporaryDirectory() as tmp:
                broot = Path(tmp) / "run"
                bdir = broot / "burst"
                bdir.mkdir(parents=True)
                rows = ["seq,frame,t_ns,dt_ns,gap_before"]
                for i in range(4):
                    fnum = 200 + i
                    raw_name = f"f{fnum:010d}_replay_t_a0_32x16.raw"
                    (bdir / raw_name).write_bytes(b"\x00" * (32 * 16 * 4))
                    doc = {
                        "frame": fnum, "fence_ok": True, "err": "", "files": [raw_name],
                        "present_ns": 1000 + i * 100, "interval_ns": 100,
                        "passes": {"gbuffer": [{"w": 2140, "h": 968, "fmt": 37}], "tonemap": [{"w": 2140, "h": 968, "fmt": 37}]},
                        "reads": nh_reads if fnum in nh_frames else clean_reads,
                    }
                    (bdir / f"f{fnum:010d}.replay.json").write_text(jsonlib.dumps(doc) + "\n", encoding="utf-8")
                    rows.append(f"{i},{fnum},{1000 + i * 100},100,0")
                (bdir / "index.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
                (bdir / "summary.json").write_text(
                    jsonlib.dumps({"first_frame": 200, "last_frame": 203, "err": ""}) + "\n",
                    encoding="utf-8",
                )
                a = types.SimpleNamespace(
                    serial="SERIAL", pkg=gi_replay.GENSHIN_PKG, beauty=True,
                    allow_motion_blur=False, allow_native_history=allow_nh,
                    burst=4, heights="16", burst_read="tone",
                )
                bur = {"summary": {"first_frame": 200, "last_frame": 203, "err": ""}, "pid_changed": False}
                rc = gi_replay.burst_finish(a, str(broot), bur, lambda _m: None)
                return rc, bur

        # Frame 0 only (segment start before tier history exists) -> allowed
        rc0, bur0 = run_nh((200,))
        self.assertEqual(rc0, 0, bur0.get("problems"))
        self.assertEqual(bur0["non_first_native_history_frames"], 0)

        # Mid-burst frame 202 with native_history (TAA leak!) -> fail-closed rc=1
        rc1, bur1 = run_nh((202,))
        self.assertEqual(rc1, 1)
        self.assertEqual(bur1["non_first_native_history_list"], [202])
        self.assertTrue(any("native_history" in p for p in bur1["problems"]))

        # Explicit opt-in --allow-native-history overrides for diagnostics only
        rc2, bur2 = run_nh((202,), allow_nh=True)
        self.assertEqual(rc2, 0, bur2.get("problems"))

    def test_parse_pre_taps(self):
        self.assertEqual(gi_replay._parse_pre_taps([]), [])
        self.assertEqual(
            gi_replay._parse_pre_taps(["0.903,0.068", "0.50,0.45:3.5"]),
            [(0.903, 0.068, 2.0), (0.5, 0.45, 3.5)],
        )
        for bad in ("0.5", "1.2,0.5", "-0.1,0.5", "0.5,0.5:99", "0.5,0.5:abc", "nan,0.5"):
            with self.assertRaises(ValueError, msg=bad):
                gi_replay._parse_pre_taps([bad])

    def test_main_with_run_pre_taps_default_and_enabled(self):
        import threading
        from unittest import mock

        class FakeProc:
            def poll(self):
                return None

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

            def kill(self):
                pass

        class FakeRun:
            device_base = "/data/data/com.miHoYo.Yuanshen/files/i3d_test"
            resumed_count = 0
            has_deferred_unwritten_segments = False
            has_incomplete_device_segments = False
            should_preserve_device_base = False
            has_new_attempt_frames = False

            def write_report(self, _rec):
                pass

            def reconcile_deferred_unwritten_segments(self, *_args, **_kw):
                pass

            def has_preserved_device_segments(self):
                return False

        class FakeDev:
            def shell(self, cmd, **_kw):
                if "versionName" in cmd:
                    return "versionName=7.3.0"
                if cmd == "wm size":
                    return "Physical size: 1216x2688"
                if "dumpsys power" in cmd:
                    return "mWakefulness=Awake"
                return ""

            def prop(self, _k):
                return ""

            def su(self, cmd, **_kw):
                if "test ! -e" in cmd:
                    return "absent"
                if "ls -d /data/app" in cmd:
                    return "/data/app/x/com.miHoYo.Yuanshen-1/lib/arm64"
                if "rmdir" in cmd:
                    return gi_replay._RM_OK_TOKEN
                return ""

        def invoke(pre_tap_arg):
            with tempfile.TemporaryDirectory() as td:
                a = types.SimpleNamespace(
                    serial="SERIAL", pkg=gi_replay.GENSHIN_PKG, so="/tmp/fake.so",
                    human_play=False, allow_motion_blur=True, fan=False,
                    batch=1, burst=12, sessions=0, enter_timeout=10, settle=0,
                    zoom_in=0, pre_nav=0, probe=False, beauty=True,
                    heights="540", burst_read="tone", burst_check=0, move="none", n=1,
                    qc=False, pre_tap=pre_tap_arg,
                )
                rec = {"steps": []}
                events = []

                def fake_subproc_run(cmd, **_kw):
                    events.append(("tap", cmd))
                    return types.SimpleNamespace(returncode=0)

                def fake_save_png(_serial, path):
                    events.append(("save_png", path))

                def fake_run_burst(*_args, **_kw):
                    events.append(("run_burst",))
                    return 0

                with mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProc()), \
                     mock.patch.object(gi_replay.subprocess, "run", side_effect=fake_subproc_run), \
                     mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                     mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                     mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(True, 1.0, 0)), \
                     mock.patch.object(gi_replay.gi_enter, "save_png", side_effect=fake_save_png), \
                     mock.patch.object(gi_replay.gi_enter, "focus", return_value="QuickstepLauncher"), \
                     mock.patch.object(gi_replay, "run_burst", side_effect=fake_run_burst), \
                     mock.patch.object(gi_replay, "burst_finish", return_value=0), \
                     mock.patch.object(gi_replay, "burst_pull"), \
                     mock.patch.object(gi_replay, "Answered", side_effect=lambda d: d), \
                     mock.patch.object(gi_replay, "lock_fds", return_value=()), \
                     mock.patch.object(gi_replay.time, "sleep"):
                    rc = gi_replay._main_with_run(
                        a, FakeRun(), FakeDev(), td, rec, threading.Event(),
                        lambda base: {"debug.knobs.framedump_dir": base},
                        lambda ok, post_commit=None: None,
                    )
                return rc, rec, events

        # Default empty --pre-tap: no NameError, no tap commands, reaches run_burst cleanly
        rc0, rec0, ev0 = invoke([])
        self.assertEqual(rc0, 0)
        self.assertNotIn("pre_taps", rec0)
        self.assertEqual([e[0] for e in ev0], ["save_png", "run_burst"])

        # Populated --pre-tap: executes normalized taps before save_png & run_burst
        rc1, rec1, ev1 = invoke(["0.903,0.068:0", "0.50,0.45:0"])
        self.assertEqual(rc1, 0)
        self.assertEqual([e[0] for e in ev1], ["tap", "tap", "save_png", "run_burst"])
        self.assertEqual(ev1[0][1], ["adb", "-s", "SERIAL", "shell", "input tap 2427 82"])
        self.assertEqual(ev1[1][1], ["adb", "-s", "SERIAL", "shell", "input tap 1344 547"])
        self.assertEqual(len(rec1["pre_taps"]), 2)


import subprocess as _subprocess
import sys as _sys
import threading as _threading
from unittest import mock as _mock


class HumanPlayManualEntryTests(unittest.TestCase):
    def test_zero_input_dev_guard_blocks_all_input_variants_and_allows_benign(self):
        calls = []

        class InnerDev:
            def adb(self, args, **_kw):
                calls.append(("adb", args))
                return "ok"

            def shell(self, cmd, **_kw):
                calls.append(("shell", cmd))
                return "ok"

            def su(self, cmd, **_kw):
                calls.append(("su", cmd))
                return "ok"

            def prop(self, name):
                calls.append(("prop", name))
                return ""

        guard = gi_replay._ZeroInputDevGuard(InnerDev())
        for bad in (
            "input tap 500 500",
            "   input tap 1 2",
            "input swipe 100 100 200 200 400",
            "input keyevent KEYCODE_WAKEUP; am kill-all",
            "input text abc",
            "/system/bin/input tap 1 2",
            "cmd input keyevent 26",
            "uinput /tmp/u.json",
            "printf '\\x01' > /dev/input/event0",
            "sendevent /dev/input/event0 3 57 0",
            "monkey -p com.miHoYo.Yuanshen -c android.intent.category.LAUNCHER 1",
            "echo ok\ninput tap 1 2",
            "echo ok\n\ncmd input keyevent 26",
        ):
            with self.assertRaises(gi_replay.gi_enter.DeviceInputBlockedError):
                guard.shell(bad)
            with self.assertRaises(gi_replay.gi_enter.DeviceInputBlockedError):
                guard.su(bad)
            with self.assertRaises(gi_replay.gi_enter.DeviceInputBlockedError):
                guard.adb(f"shell {bad}")
            with self.assertRaises(gi_replay.gi_enter.DeviceInputBlockedError):
                guard.adb(["shell", bad])
        for forbidden_attr in ("tap", "swipe", "keyevent", "sendevent"):
            with self.assertRaises(gi_replay.gi_enter.DeviceInputBlockedError):
                getattr(guard, forbidden_attr)
        self.assertEqual(calls, [])

        self.assertEqual(guard.shell("am kill-all"), "ok")
        self.assertEqual(guard.shell("cmd power sleep"), "ok")
        self.assertEqual(guard.shell("dumpsys input | grep 'Input Dispatcher'"), "ok")
        self.assertEqual(guard.shell("command -v input"), "ok")
        self.assertEqual(guard.shell("grep of=/dev/input/event0 /tmp/log"), "ok")
        self.assertEqual(guard.shell("echo '$(input tap 1 2)'"), "ok")
        self.assertEqual(guard.su("echo 1 > /sys/kernel/fan/fan_enable"), "ok")
        self.assertEqual(guard.adb("shell dumpsys battery"), "ok")
        self.assertEqual(len(calls), 8)

    def test_zero_input_guard_preserves_real_ab_dev_ok_and_check_semantics(self):
        """Regression test for Codex P1: wrapping a real ab.Dev must preserve ok=(0,1) and check=False
        through _dev_shell/_dev_su (empty knobs grep exit=1, missing segment ls exit=2), while still
        blocking dev.adb('shell input tap ...') before reaching the subprocess transport."""
        transport_cmds = []

        def fake_ab_run(cmd, **_kw):
            transport_cmds.append(cmd)
            if "getprop | grep" in cmd:
                return _subprocess.CompletedProcess(cmd, 1, "", "")
            if "ls /data/local/tmp/missing_seg" in cmd:
                return _subprocess.CompletedProcess(cmd, 2, "", "No such file or directory")
            if "dumpsys battery" in cmd:
                return _subprocess.CompletedProcess(cmd, 0, "  temperature: 320\n", "")
            return _subprocess.CompletedProcess(cmd, 0, "", "")

        real_dev = gi_replay.ab.Dev("TESTSER", direct_root=True)
        guarded = gi_replay._ZeroInputDevGuard(real_dev)
        self.assertTrue(gi_replay._is_ab_dev(guarded))

        with _mock.patch("gfrc_ab.subprocess.run", side_effect=fake_ab_run):
            # Must NOT raise on exit=1 when ok=(0, 1)
            knobs = gi_replay._dev_shell(guarded, "getprop | grep '^\\[debug.knobs' | grep -v ': \\[\\]'", ok=(0, 1))
            self.assertEqual(knobs, "")
            # Must NOT raise on exit=2 when check=False (polling missing segment dir)
            ls_out = gi_replay._dev_su(guarded, "ls /data/local/tmp/missing_seg 2>/dev/null", check=False)
            self.assertEqual(ls_out, "")
            # Must still block dev.adb(...) before touching subprocess transport
            before_count = len(transport_cmds)
            with self.assertRaises(gi_replay.gi_enter.DeviceInputBlockedError):
                guarded.adb("shell input tap 100 200")
            with self.assertRaises(gi_replay.gi_enter.DeviceInputBlockedError):
                guarded.adb("shell cmd input keyevent 26")
            self.assertEqual(len(transport_cmds), before_count)
        # Independently assert raw transport never saw input/sendevent/monkey
        for raw_cmd in transport_cmds:
            self.assertNotIn("input tap", raw_cmd)
            self.assertNotIn("keyevent", raw_cmd)
            self.assertNotIn("sendevent", raw_cmd)

    def test_human_play_manual_entry_end_to_end_zero_input_commands(self):
        """Full --human-play lifecycle (with real gi_enter.enter_world waiting >20s past first_tap_after,
        silent capture, and cleanup/restore under Awake & Asleep initial states) must emit ZERO
        input/tap/swipe/keyevent/sendevent/monkey calls."""
        import gi_enter as ge

        def make_shot(in_world_flag):
            w, h = 400, 181
            px = bytearray(bytes((20, 50, 85, 255)) * w * h)
            if in_world_flag:
                for y in range(int(0.90 * h), int(0.94 * h)):
                    for x in range(int(0.40 * w), int(0.50 * w)):
                        px[(y * w + x) * 4:(y * w + x) * 4 + 3] = bytes((150, 215, 34))
            return w, h, bytes(px)

        for explicit_manual, initial_wake in ((True, "Awake"), (False, "Asleep")):
            recorded_cmds = []
            now = [0.0]

            class FakeRun:
                device_base = "/data/data/com.miHoYo.Yuanshen/files/i3d_hp_test"
                resumed_count = 0
                has_deferred_unwritten_segments = False
                should_preserve_device_base = False
                has_new_attempt_frames = False

                def write_report(self, _rec):
                    pass

                def reconcile_deferred_unwritten_segments(self, *_a, **_kw):
                    pass

                def remove_empty_device_base(self, *_a, **_kw):
                    return True

            class FakeDev:
                def __init__(self):
                    self.game_running = False

                def prop(self, _name):
                    return ""

                def shell(self, cmd, **_kw):
                    recorded_cmds.append(("dev.shell", cmd))
                    if "wm size" in cmd:
                        return "Physical size: 1216x2688"
                    if "dumpsys power" in cmd:
                        return f"mWakefulness={initial_wake}"
                    if "am force-stop" in cmd:
                        self.game_running = False
                        return ""
                    if "pidof" in cmd:
                        return "4242" if self.game_running else ""
                    if "getprop" in cmd:
                        return ""
                    return ""

                def su(self, cmd, **_kw):
                    recorded_cmds.append(("dev.su", cmd))
                    if "test ! -e" in cmd:
                        return "absent"
                    if "ls -d /data/app" in cmd:
                        return "/data/app/x/com.miHoYo.Yuanshen-1/lib/arm64"
                    if "rmdir" in cmd:
                        return gi_replay._RM_OK_TOKEN
                    return ""

            dev_inst = FakeDev()

            class FakeProc:
                def __init__(self, *_a, **_kw):
                    # phonefarm gray-layer session launches the target game process
                    dev_inst.game_running = True

                def poll(self):
                    return None

                def wait(self, timeout=None):
                    return 0

            class FakeCancelled:
                def is_set(self):
                    return False

                def wait(self, sec=0):
                    now[0] += sec
                    return False

            def fake_subproc_run(cmd, **_kw):
                recorded_cmds.append(("subproc", cmd))
                cstr = " ".join(str(x) for x in cmd)
                if "pidof" in cstr:
                    return types.SimpleNamespace(returncode=0, stdout="4242\n", stderr="")
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")

            # Simulate 3 Picker focus checks + 14 title-screen shots (28s > 20s first_tap_after)
            # before human manually enters world (2 green-HP shots).
            focus_seq = (
                ["mCurrentFocus=Window{PickerActivity}"] * 3
                + [f"mCurrentFocus=Window{{{gi_replay.GENSHIN_PKG}/MainActivity}}"] * 25
            )
            f_idx = [0]

            def fake_focus(_serial):
                i = min(f_idx[0], len(focus_seq) - 1)
                f_idx[0] += 1
                return focus_seq[i]

            shot_calls = [0]

            def fake_raw_shot(_serial):
                shot_calls[0] += 1
                return make_shot(shot_calls[0] > 14)

            def fake_sleep(sec):
                now[0] += sec

            def fake_run_human_play(_a, dev, _out, _base, _step, rec, _cancelled, run=None):
                # Exercise dev through the zero-input guard during silent capture
                dev.shell("pidof com.miHoYo.Yuanshen")
                rec["human_play"]["captured"] = 1
                rec["human_play"]["end_reason"] = "duration"
                return 0

            with tempfile.TemporaryDirectory() as td:
                a = types.SimpleNamespace(
                    serial="TESTSER", pkg=gi_replay.GENSHIN_PKG, so="/tmp/fake.so",
                    human_play=True, manual_entry=explicit_manual,
                    play_seconds=30, interval=10.0, max_battery_c=40.0,
                    allow_motion_blur=True, fan=False,
                    batch=1, burst=0, sessions=0, enter_timeout=120, settle=0,
                    zoom_in=0, pre_nav=0, probe=False, beauty=True,
                    heights="540", burst_read="tone", burst_check=0, move="none", n=1,
                    qc=False, pre_tap=[],
                )
                rec = {"steps": []}
                with _mock.patch.object(gi_replay.subprocess, "Popen", side_effect=FakeProc), \
                     _mock.patch.object(ge.subprocess, "run", side_effect=fake_subproc_run), \
                     _mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                     _mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                     _mock.patch.object(ge, "focus", side_effect=fake_focus), \
                     _mock.patch.object(ge, "raw_shot", side_effect=fake_raw_shot), \
                     _mock.patch.object(ge, "save_png", side_effect=lambda _s, p: p), \
                     _mock.patch.object(ge.time, "time", side_effect=lambda: now[0]), \
                     _mock.patch.object(ge.time, "sleep", side_effect=fake_sleep), \
                     _mock.patch.object(gi_replay, "run_human_play", side_effect=fake_run_human_play), \
                     _mock.patch.object(gi_replay, "Answered", side_effect=lambda d: d), \
                     _mock.patch.object(gi_replay, "lock_fds", return_value=()), \
                     _mock.patch.object(gi_replay.time, "sleep"):
                    rc = gi_replay._main_with_run(
                        a, FakeRun(), dev_inst, td, rec, FakeCancelled(),
                        lambda base: {"debug.knobs.framedump_dir": base},
                        lambda ok, post_commit=None: None,
                    )

                self.assertEqual(rc, 0)
                self.assertGreaterEqual(rec["enter"]["seconds"], 20.0)
                self.assertTrue(rec["manual_entry"])
                self.assertEqual(rec["zero_input_scope"], "full_lifecycle")
                self.assertTrue(rec["enter"]["ok"])
                self.assertEqual(rec["enter"]["taps"], 0)
                self.assertTrue(rec["enter"]["manual_entry"])
                self.assertTrue(rec["human_play"]["zero_ai_input"])
                self.assertTrue(rec["restore"]["ok"])
                for origin, cmd in recorded_cmds:
                    self.assertFalse(
                        ge.contains_device_input(cmd),
                        f"forbidden device input in {origin} (explicit_manual={explicit_manual}, wake={initial_wake}): {cmd!r}",
                    )
                    # Independent raw check (not relying solely on contains_device_input)
                    flat = " ".join(str(x) for x in cmd) if isinstance(cmd, (list, tuple)) else str(cmd)
                    for kw in ("input tap", "input swipe", "keyevent", "sendevent", "monkey", "uinput"):
                        self.assertNotIn(kw, flat.lower(), f"raw command leaked {kw!r}: {flat!r}")
                if initial_wake == "Asleep":
                    self.assertTrue(any(o == "dev.shell" and c == "cmd power sleep" for o, c in recorded_cmds))

    def test_cli_human_play_validation_and_beauty_default_reachable(self):
        """Regression test for P0 indentation fix: --human-play must reject invalid interval/duration/temp/burst
        and default beauty=True (with framedump_replay_beauty=1) for both implicit & explicit --manual-entry."""
        with tempfile.TemporaryDirectory() as td:
            so_path = os.path.join(td, "fake.so")
            with open(so_path, "wb") as f:
                f.write(b"FAKE")
            for bad_flags in (
                ["--pre-tap", "0.5,0.5"],
                ["--zoom-in", "1"],
                ["--roam"],
                ["--revive"],
                ["--burst", "10"],
                ["--interval", "-5"],
                ["--interval", "0"],
                ["--play-seconds", "0"],
                ["--max-battery-c", "nan"],
                ["--play-seconds", "3500", "--enter-timeout", "200"],
            ):
                argv = ["gi_replay.py", "TESTSER", "--so", so_path, "--human-play", *bad_flags]
                with _mock.patch.object(_sys, "argv", argv), self.assertRaises(SystemExit) as cm:
                    gi_replay.main()
                self.assertEqual(cm.exception.code, 2, f"expected argparse error for {bad_flags}")

            with _mock.patch.object(_sys, "argv", ["gi_replay.py", "TESTSER", "--so", so_path, "--sessions", "2", "--manual-entry"]), \
                    self.assertRaises(SystemExit) as cm:
                gi_replay.main()
            self.assertEqual(cm.exception.code, 2)

            # Both implicit and explicit --manual-entry under --human-play must set beauty=True & beauty props
            for extra in ([], ["--manual-entry"]):
                captured = {}

                class _Sentinel(Exception):
                    pass

                def fake_open(**kwargs):
                    captured.update(kwargs)
                    raise _Sentinel()

                argv = [
                    "gi_replay.py", "TESTSER", "--so", so_path, "--human-play", *extra,
                    "--play-seconds", "60", "--interval", "10", "--enter-timeout", "30",
                    "--out", td,
                ]
                with _mock.patch.object(_sys, "argv", argv), \
                     _mock.patch.object(gi_replay.CaptureRun, "open", side_effect=fake_open), \
                     self.assertRaises(_Sentinel):
                    gi_replay.main()
                meta = captured["metadata"]
                self.assertTrue(meta["beauty"], f"expected beauty=True for extra={extra}")
                props = meta["effective_props"]
                self.assertEqual(props.get("debug.knobs.framedump_replay_beauty"), "1")
                self.assertEqual(props.get("debug.knobs.framedump_beauty_stage"), "full")

    def test_standalone_manual_entry_fails_closed_before_pre_tap_when_entry_times_out(self):
        """Regression test for Codex P1: standalone --manual-entry --pre-tap must fail closed if
        enter_world returns ok=False, never falling through to tap on the title screen."""
        subproc_cmds = []

        class FakeRun:
            device_base = "/data/data/com.miHoYo.Yuanshen/files/i3d_me_timeout"
            resumed_count = 0
            has_deferred_unwritten_segments = False
            should_preserve_device_base = False
            has_new_attempt_frames = False

            def write_report(self, _rec):
                pass

            def reconcile_deferred_unwritten_segments(self, *_a, **_kw):
                pass

            def remove_empty_device_base(self, *_a, **_kw):
                return True

        class FakeProc:
            def poll(self):
                return None

            def wait(self, timeout=None):
                return 0

        class FakeDev:
            def prop(self, _name):
                return ""

            def shell(self, cmd, **_kw):
                if "wm size" in cmd:
                    return "Physical size: 1216x2688"
                if "dumpsys power" in cmd:
                    return "mWakefulness=Awake"
                return ""

            def su(self, cmd, **_kw):
                if "test ! -e" in cmd:
                    return "absent"
                if "ls -d /data/app" in cmd:
                    return "/data/app/x/com.miHoYo.Yuanshen-1/lib/arm64"
                if "rmdir" in cmd:
                    return gi_replay._RM_OK_TOKEN
                return ""

        with tempfile.TemporaryDirectory() as td:
            a = types.SimpleNamespace(
                serial="TESTSER", pkg=gi_replay.GENSHIN_PKG, so="/tmp/fake.so",
                human_play=False, manual_entry=True, allow_motion_blur=True, fan=False,
                batch=1, burst=12, sessions=0, enter_timeout=10, settle=0,
                zoom_in=0, pre_nav=0, probe=False, beauty=True,
                heights="540", burst_read="tone", burst_check=0, move="none", n=1,
                qc=False, pre_tap=["0.5,0.5:0"],
            )
            rec = {"steps": []}
            with _mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProc()), \
                 _mock.patch.object(gi_replay.subprocess, "run", side_effect=lambda cmd, **_kw: subproc_cmds.append(cmd)), \
                 _mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 _mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                 _mock.patch.object(gi_replay.gi_enter, "enter_world", return_value=(False, 10.0, 0)), \
                 _mock.patch.object(gi_replay.gi_enter, "focus", return_value=f"mCurrentFocus=Window{{{gi_replay.GENSHIN_PKG}/MainActivity}}"), \
                 _mock.patch.object(gi_replay, "Answered", side_effect=lambda d: d), \
                 _mock.patch.object(gi_replay, "lock_fds", return_value=()), \
                 _mock.patch.object(gi_replay.time, "sleep"):
                rc = gi_replay._main_with_run(
                    a, FakeRun(), FakeDev(), td, rec, _threading.Event(),
                    lambda base: {"debug.knobs.framedump_dir": base},
                    lambda ok, post_commit=None: None,
                )

        self.assertEqual(rc, 1)
        self.assertEqual(rec["zero_input_scope"], "entry_only")
        self.assertEqual(subproc_cmds, [], f"must not execute --pre-tap after failed manual entry: {subproc_cmds!r}")
        self.assertNotIn("pre_taps", rec)

    def test_default_automated_mode_preserves_wakeup_and_enter_world_compat(self):
        """Regression guard: without --human-play or --manual-entry, existing wakeup & enter_world behavior stays intact."""
        dev_cmds = []
        enter_kwargs_seen = []

        class FakeRun:
            device_base = "/data/data/com.miHoYo.Yuanshen/files/i3d_auto_test"
            resumed_count = 0
            has_deferred_unwritten_segments = False
            should_preserve_device_base = False

            def write_report(self, _rec):
                pass

            def reconcile_deferred_unwritten_segments(self, *_a, **_kw):
                pass

            def remove_empty_device_base(self, *_a, **_kw):
                return True

        class FakeProc:
            def poll(self):
                return None

            def wait(self, timeout=None):
                return 0

        class FakeDev:
            def prop(self, _name):
                return ""

            def shell(self, cmd, **_kw):
                dev_cmds.append(cmd)
                if "wm size" in cmd:
                    return "Physical size: 1216x2688"
                if "dumpsys power" in cmd:
                    return "mWakefulness=Awake"
                return ""

            def su(self, cmd, **_kw):
                if "test ! -e" in cmd:
                    return "absent"
                if "ls -d /data/app" in cmd:
                    return "/data/app/x/com.miHoYo.Yuanshen-1/lib/arm64"
                if "rmdir" in cmd:
                    return gi_replay._RM_OK_TOKEN
                return ""

        def fake_enter(*_args, **kwargs):
            enter_kwargs_seen.append(kwargs)
            return True, 1.0, 1

        with tempfile.TemporaryDirectory() as td:
            a = types.SimpleNamespace(
                serial="TESTSER", pkg=gi_replay.GENSHIN_PKG, so="/tmp/fake.so",
                human_play=False, manual_entry=False, allow_motion_blur=True, fan=False,
                batch=1, burst=12, sessions=0, enter_timeout=10, settle=0,
                zoom_in=0, pre_nav=0, probe=False, beauty=True,
                heights="540", burst_read="tone", burst_check=0, move="none", n=1,
                qc=False, pre_tap=[],
            )
            rec = {"steps": []}
            with _mock.patch.object(gi_replay.subprocess, "Popen", return_value=FakeProc()), \
                 _mock.patch.object(gi_replay.ab, "pf_json", return_value=(0, {"phase": "ready"})), \
                 _mock.patch.object(gi_replay.ab, "session_action", return_value=(0, {})), \
                 _mock.patch.object(gi_replay.gi_enter, "enter_world", side_effect=fake_enter), \
                 _mock.patch.object(gi_replay.gi_enter, "save_png"), \
                 _mock.patch.object(gi_replay.gi_enter, "focus", return_value="QuickstepLauncher"), \
                 _mock.patch.object(gi_replay, "run_burst", return_value=0), \
                 _mock.patch.object(gi_replay, "burst_finish", return_value=0), \
                 _mock.patch.object(gi_replay, "burst_pull"), \
                 _mock.patch.object(gi_replay, "Answered", side_effect=lambda d: d), \
                 _mock.patch.object(gi_replay, "lock_fds", return_value=()), \
                 _mock.patch.object(gi_replay.time, "sleep"):
                rc = gi_replay._main_with_run(
                    a, FakeRun(), FakeDev(), td, rec, _threading.Event(),
                    lambda base: {"debug.knobs.framedump_dir": base},
                    lambda ok, post_commit=None: None,
                )

        self.assertEqual(rc, 0)
        self.assertFalse(rec["manual_entry"])
        self.assertIn("input keyevent KEYCODE_WAKEUP; am kill-all", dev_cmds)
        self.assertEqual(len(enter_kwargs_seen), 1)
        self.assertNotIn("allow_input", enter_kwargs_seen[0])
