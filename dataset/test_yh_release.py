"""Tests for YH (UE5 Mobile Deferred, top-first a0=lit_hdr / a4=depth) release pipeline support."""

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import read_frame  # noqa: E402
import release_images  # noqa: E402


def _pack_b10g11r11(r, g, b):
    """Pack simple positive floats (powers of 2 or 0) into B10G11R11_UFLOAT_PACK32."""
    def enc(val, mbits):
        if val <= 0.0:
            return 0
        import math
        m, e = math.frexp(val)  # val = m * 2^e, m in [0.5, 1)
        m *= 2.0
        e -= 1
        exp = max(1, min(30, e + 15))
        mant = int(round((m - 1.0) * (1 << mbits)))
        return (exp << mbits) | min((1 << mbits) - 1, mant)
    return enc(r, 6) | (enc(g, 6) << 11) | (enc(b, 5) << 22)


def _make_top_bright_hdr(w, h):
    """Top half bright (1.0), bottom half dark (0.0) in top-first row order."""
    words = np.zeros((h, w), dtype="<u4")
    words[: h // 2, :] = _pack_b10g11r11(1.0, 0.5, 0.25)
    return words.tobytes()


def _make_top_near_depth(w, h):
    """Top half near (0.8), bottom half far (0.1) in top-first row order (stencil=0)."""
    words = np.zeros((h, w), dtype="<u4")
    words[: h // 2, :] = int(0.8 * 0xFFFFFF)
    words[h // 2 :, :] = int(0.1 * 0xFFFFFF)
    return words.tobytes()


class YhReleasePipelineTests(unittest.TestCase):
    def _write_yh_job(self, root, job_id, legacy_report=False):
        job_dir = root / job_id
        seg = job_dir / "yh_replay" / "seg_1"
        seg.mkdir(parents=True)
        tiers = [(32, 16), (64, 32)]
        replay_files = []
        checks = {}
        file_digests = {}
        for w, h in tiers:
            for att, data in [("0", _make_top_bright_hdr(w, h)), ("4", _make_top_near_depth(w, h))]:
                name = f"f0000000100_replay_a{att}_{w}x{h}.raw"
                (seg / name).write_bytes(data)
                sha = hashlib.sha256(data).hexdigest()
                replay_files.append(name)
                checks[name] = {"w": w, "h": h, "bytes": len(data), "sha256": sha}
                file_digests[name] = {"bytes": len(data), "sha256": sha}
        replay_doc = {"frame": 100, "fence_ok": True, "files": replay_files, "wall_ns": 1797312430580877795}
        (seg / "replay.json").write_text(json.dumps(replay_doc), encoding="utf-8")
        if legacy_report:
            report = {
                "package": "com.hottagames.yh.laohu",
                "sig": "3c1aa2d4cfdfbccc",
                "probe": False,
                "heights": [16, 32],
                "atts": "0,4",
                "frames": [{"segment": "seg_1", "replay": replay_doc, "checks": checks}],
            }
        else:
            report = {
                "package": "com.hottagames.yh.laohu",
                "sig": "3c1aa2d4cfdfbccc",
                "pass_signature": "3c1aa2d4cfdfbccc",
                "samples": 1,
                "row_order": "top_first",
                "attachment_roles": {"0": "lit_hdr", "4": "depth"},
                "height_tiers": [16, 32],
                "heights": [16, 32],
                "atts": "0,4",
                "scene": "新手城",
                "frames": [{"segment": "seg_1", "frame": 100, "replay": replay_doc, "files": file_digests, "checks": checks}],
            }
        (job_dir / "yh_replay" / "report.json").write_text(json.dumps(report), encoding="utf-8")
        return job_dir

    def _template(self, root):
        tpl = root / "template.json"
        tpl.write_text(
            json.dumps({
                "result_id": "yh-test-v1",
                "title": "异环测试",
                "labels": {"game_id": "com.hottagames.yh.laohu"},
                "dataset": {"name": "异环新手城", "version": "20261215", "purpose": "多档原生重渲染"},
                "limitations": ["仅主 3D pass Lit HDR + Depth"],
            }),
            encoding="utf-8",
        )
        return tpl

    def test_yh_manifest_previews_and_top_first_decoding(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                job_dir = self._write_yh_job(root, "2da0bf3214c7", legacy_report=legacy)
                tpl = self._template(root)
                out_dir = root / "pub"
                manifest = out_dir / "dataset-manifest.json"
                cmd = [
                    sys.executable, str(HERE / "release.py"), "manifest",
                    "--template", str(tpl), "--job", str(job_dir), "--out", str(manifest),
                ]
                if legacy:
                    cmd.extend(["--scene", "新手城"])
                subprocess.run(cmd, check=True)
                doc = json.loads(manifest.read_text(encoding="utf-8"))
                self.assertEqual(doc["channels"], {
                    "lit_hdr": "B10G11R11_UFLOAT_PACK32(122)",
                    "depth": "D24_UNORM_S8_UINT(129) depth aspect",
                })
                self.assertEqual(list(doc["tiers"]), ["32x16", "64x32"])
                self.assertIn("top_first", doc["render"]["raw_layout"])
                frame = doc["frames"][0]
                for tier_members in frame["tiers"].values():
                    for ch_item in tier_members.values():
                        self.assertEqual(ch_item["row_order"], "top_first")

                # Verify read_frame.decode respects top_first (top half brighter / nearer than bottom half)
                item_hdr = frame["tiers"]["64x32"]["lit_hdr"]
                rel_hdr = item_hdr["path"].split(":", 2)[2]
                arr_hdr = read_frame.decode("lit_hdr", item_hdr, (job_dir / rel_hdr).read_bytes())
                self.assertGreater(arr_hdr[:16].mean(), arr_hdr[16:].mean() + 0.3)

                item_d = frame["tiers"]["64x32"]["depth"]
                rel_d = item_d["path"].split(":", 2)[2]
                arr_d = read_frame.decode("depth", item_d, (job_dir / rel_d).read_bytes())
                self.assertGreater(arr_d[:16].mean(), arr_d[16:].mean() + 0.5)

                # Verify release.py previews generates top-first display PNGs
                subprocess.run([
                    sys.executable, str(HERE / "release.py"), "previews",
                    "--manifest", str(manifest), "--job", str(job_dir),
                ], check=True)
                prev_hdr = np.asarray(Image.open(out_dir / "frames/2da0bf32-100/64x32.lit_hdr.original.png"))
                self.assertGreater(prev_hdr[:16].mean(), prev_hdr[16:].mean() + 80.0)
                prev_d = np.asarray(Image.open(out_dir / "frames/2da0bf32-100/64x32.depth.original.png"))
                self.assertGreater(prev_d[:16].mean(), prev_d[16:].mean() + 80.0)

                # Verify display() produces identical orientation when given already-decoded arrays (compact path)
                imgs_from_arr = release_images.display(
                    {"64x32": {"lit_hdr": item_hdr, "depth": item_d}},
                    lambda _t, c: arr_hdr if c == "lit_hdr" else arr_d,
                )
                np.testing.assert_array_equal(np.asarray(imgs_from_arr["64x32"]["lit_hdr"]), prev_hdr)
                np.testing.assert_array_equal(np.asarray(imgs_from_arr["64x32"]["depth"]), prev_d)

    def test_yh_dedupe_without_tonemapped(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            j1 = self._write_yh_job(root, "111111111111")
            j2 = self._write_yh_job(root, "222222222222")
            tpl = self._template(root)
            manifest = root / "pub" / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(j1), "--job", str(j2),
                "--dedupe", "10", "--out", str(manifest),
            ], check=True)
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(len(doc["frames"]), 1)

    def test_top_first_motion_vectors_rejected(self):
        import export_compact

        item = {
            "file": "4x2/motion_vectors.raw",
            "size": [4, 2],
            "format": "A2R10G10B10_UNORM(64)",
            "row_order": "top_first",
        }
        raw = bytes(4 * 2 * 4)
        with self.assertRaises(ValueError):
            read_frame.decode("motion_vectors", item, raw)
        with self.assertRaises(ValueError):
            release_images.display({"4x2": {"motion_vectors": item}}, lambda _t, _c: raw)
        with self.assertRaises(export_compact.ExportError):
            export_compact.motion_vectors(item, raw)

    def test_yh_burst_manifest_and_timing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "abcdef012345"
            burst = job_dir / "yh_replay" / "burst"
            burst.mkdir(parents=True)
            tiers = [(32, 16), (64, 32)]
            csv_lines = ["seq,frame,t_ns,dt_ns,gap_before,file,write_us"]
            frames_report = []
            t0 = 1_000_000_000
            dt = 200_000_000
            for idx, fnum in enumerate([500, 501, 502]):
                ts = t0 + idx * dt
                rfiles, digests = [], {}
                for w, h in tiers:
                    for att, data in [("0", _make_top_bright_hdr(w, h)), ("4", _make_top_near_depth(w, h))]:
                        name = f"f{fnum:010d}_replay_a{att}_{w}x{h}.raw"
                        (burst / name).write_bytes(data)
                        rfiles.append(name)
                        digests[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                rdoc = {
                    "frame": fnum,
                    "fence_ok": True,
                    "present_ns": ts,
                    "interval_ns": dt,
                    "wall_ns": 1797330000000000000 + idx * dt,
                    "files": rfiles,
                }
                (burst / f"f{fnum:010d}.replay.json").write_text(json.dumps(rdoc), encoding="utf-8")
                csv_lines.append(f"{idx},{fnum},{ts},{dt},0,f{fnum:010d}.replay.json,0")
                frames_report.append({"frame": fnum, "present_ns": ts, "interval_ns": dt, "files": digests})
            (burst / "index.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
            report = {
                "package": "com.hottagames.yh.laohu",
                "sig": "3c1aa2d4cfdfbccc",
                "pass_signature": "3c1aa2d4cfdfbccc",
                "samples": 1,
                "row_order": "top_first",
                "attachment_roles": {"0": "lit_hdr", "4": "depth"},
                "height_tiers": [16, 32],
                "heights": [16, 32],
                "atts": "0,4",
                "scene": "新手城连拍",
                "burst": 3,
                "restored": True,
                "frames": frames_report,
            }
            (job_dir / "yh_replay" / "report.json").write_text(json.dumps(report), encoding="utf-8")
            tpl = self._template(root)
            manifest = root / "pub" / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir), "--out", str(manifest),
            ], check=True)
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(len(doc["frames"]), 3)
            self.assertIn("timing", doc)
            self.assertEqual(len(doc["segments"]), 1)
            self.assertEqual([f["elapsed_ns"] for f in doc["frames"]], [0, dt, 2 * dt])
            self.assertTrue(all(f["tiers"]["64x32"]["lit_hdr"]["row_order"] == "top_first" for f in doc["frames"]))

    def test_yh_replay_cli_help_runs(self):
        done = subprocess.run([sys.executable, "-I", str(HERE / "yh_replay.py"), "--help"], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("--burst", done.stdout)

    def _run_fake_burst_capture(
        self,
        root,
        *,
        out_dir=None,
        first_frame=500,
        heights=(16, 32),
        atts="0,4",
        burst=2,
        motion="static",
        drop_high_depth=False,
        mismatch_high_depth_width=0,
        gap_before_second=0,
        omit_gap_before_col=False,
        corrupt_hdr_nan=False,
        truncate_first_raw=False,
        fail_motion=False,
        wm_size_delay=0.0,
        input_duration=0.0,
        input_start_delay=0.0,
        trigger_delay=0.0,
        summary_delay=0.0,
        summary_after_setprop=0.0,
        poll_sleep=0.0,
        fail_read_summary=False,
        disconnect_from_summary=False,
        bad_writer_bytes=0,
    ):
        """Drive real yh_replay.capture() against a local fake device directory and return (rc, out_dir, dev_burst_dir, meta)."""
        import argparse
        import shutil
        import time as _time
        import unittest.mock as mock
        import yh_replay

        dev_root = root / "fake_device"
        dev_root.mkdir(exist_ok=True)
        out = out_dir if out_dir is not None else (root / "abcdef012345" / "yh_replay")
        out.mkdir(parents=True, exist_ok=True)
        state = {
            "base": None,
            "burst_label": None,
            "props": {},
            "stopped": False,
            "input_calls": 0,
            "input_windows": [],
            "trigger_t": None,
            "summary_t": None,
            "offline": False,
            "pulled_while_running": False,
        }

        def populate_burst(bdir, label="burst"):
            bdir.mkdir(parents=True, exist_ok=True)
            t0, dt = 1_000_000_000, 200_000_000
            if omit_gap_before_col:
                csv_lines = ["seq,frame,t_ns,dt_ns,file,write_us"]
            else:
                csv_lines = ["seq,frame,t_ns,dt_ns,gap_before,file,write_us"]
            total_bytes = 0
            for idx in range(burst):
                fnum = first_frame + idx
                ts = t0 + idx * dt
                rfiles = []
                for h in heights:
                    for att in (a.strip() for a in atts.split(",") if a.strip()):
                        if drop_high_depth and att == "4" and h == max(heights):
                            continue
                        w = h * 2
                        if mismatch_high_depth_width and att == "4" and h == max(heights):
                            w += mismatch_high_depth_width
                        data = bytearray(_make_top_bright_hdr(w, h) if att == "0" else _make_top_near_depth(w, h))
                        if corrupt_hdr_nan and idx == 0 and att == "0" and h == min(heights):
                            # Set R exponent bits (0x7C0) to all 1s -> nonfinite fp11
                            word = struct.unpack_from("<I", data, 0)[0] | 0x7C0
                            struct.pack_into("<I", data, 0, word)
                        name = f"f{fnum:010d}_replay_a{att}_{w}x{h}.raw"
                        (bdir / name).write_bytes(bytes(data))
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
                gb = gap_before_second if idx == 1 else 0
                if omit_gap_before_col:
                    csv_lines.append(f"{idx},{fnum},{ts},{dt},f{fnum:010d}.replay.json,0")
                else:
                    csv_lines.append(f"{idx},{fnum},{ts},{dt},{gb},f{fnum:010d}.replay.json,0")
            (bdir / "index.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
            summary = {
                "label": label,
                "first_frame": first_frame,
                "last_frame": first_frame + burst - 1,
                "replay_frames_written": burst,
                "replay_bytes_written": total_bytes + bad_writer_bytes,
                "err": "",
            }
            (bdir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

        def map_dev(p):
            rel = p.lstrip("/")
            return dev_root / rel

        real_sleep = _time.sleep

        def fake_adb(_serial, *cmd_args, binary=False, timeout=90):
            if state["offline"]:
                raise subprocess.TimeoutExpired(["adb", *cmd_args], timeout)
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
                            if k == "debug.knobs.framedump_go" and v and v.endswith("_burst"):
                                state["burst_label"] = v
                                if trigger_delay > 0:
                                    real_sleep(trigger_delay)
                                state["trigger_t"] = _time.monotonic()
                                target_bdir = map_dev(state["base"]) / v
                                if summary_after_setprop > 0:
                                    import threading as _threading
                                    def _delayed_write(d=target_bdir, lbl=v, delay=summary_after_setprop):
                                        real_sleep(delay)
                                        populate_burst(d, label=lbl)
                                        state["device_summary_t"] = _time.monotonic()
                                    _threading.Thread(target=_delayed_write, daemon=True).start()
                                else:
                                    if summary_delay > 0:
                                        real_sleep(summary_delay)
                                    populate_burst(target_bdir, label=v)
                                    state["device_summary_t"] = _time.monotonic()
                    return ""
                if cmd == "wm size":
                    if wm_size_delay > 0:
                        real_sleep(wm_size_delay)
                    return "Physical size: 2800x1272"
                if cmd.startswith("pidof "):
                    return "" if state["stopped"] else "12345"
                if cmd.startswith("input "):
                    if fail_motion:
                        raise subprocess.CalledProcessError(1, ["adb", "shell", cmd])
                    if input_start_delay > 0:
                        real_sleep(input_start_delay)
                    t_in0 = _time.monotonic()
                    if input_duration > 0:
                        real_sleep(input_duration)
                    t_in1 = _time.monotonic()
                    state["input_calls"] += 1
                    state["input_windows"].append((t_in0, t_in1))
                    return ""
                if cmd.startswith("su -c "):
                    import shlex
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
                        exists = map_dev(target).exists()
                        if exists and target.endswith("/summary.json") and state["summary_t"] is None:
                            state["summary_t"] = _time.monotonic()
                        return "yes" if exists else ""
                    if inner.startswith("cat "):
                        target = shlex.split(inner)[1]
                        if (fail_read_summary or disconnect_from_summary) and target.endswith("/summary.json"):
                            if disconnect_from_summary:
                                state["offline"] = True
                            raise subprocess.TimeoutExpired(["adb", "shell", cmd], timeout)
                        p = map_dev(target)
                        return p.read_text(encoding="utf-8") if p.exists() else ""
                    if inner.startswith("ls "):
                        mark_suf = "; echo __hgamey_done__$?"
                        has_mark = inner.endswith(mark_suf)
                        ls_cmd = inner[:-len(mark_suf)] if has_mark else inner
                        target = shlex.split(ls_cmd)[1]
                        p = map_dev(target)
                        out_ls = "\n".join(sorted(x.name for x in p.iterdir())) if p.is_dir() else ""
                        if has_mark:
                            return f"{out_ls}\n__hgamey_done__{0 if p.is_dir() else 1}"
                        return out_ls
                    if "&& sha256sum " in inner:
                        head, tail = inner.split("&& sha256sum ", 1)
                        dev_dir = map_dev(shlex.split(head)[1])
                        lines = []
                        for name in shlex.split(tail):
                            fp = dev_dir / name
                            lines.append(f"{hashlib.sha256(fp.read_bytes()).hexdigest()}  {name}")
                        return "\n".join(lines)
                    if inner.startswith("rm -rf "):
                        for target in shlex.split(inner)[2:]:
                            shutil.rmtree(map_dev(target), ignore_errors=True)
                        return ""
                    if inner.startswith("rm -f "):
                        for target in shlex.split(inner)[2:]:
                            map_dev(target).unlink(missing_ok=True)
                        return ""
            return ""

        def fake_pull(_serial, directory, local, names, fast=False):
            if not state["stopped"]:
                state["pulled_while_running"] = True
            src_dir = map_dev(directory)
            for idx_n, name in enumerate(names):
                data = (src_dir / name).read_bytes()
                if truncate_first_raw and name.endswith(".raw") and idx_n == 0:
                    data = data[:-4]
                (local / name).write_bytes(data)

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

        args = argparse.Namespace(
            serial="FAKE",
            so=None,
            scene="新手城连拍",
            sig="3c1aa2d4cfdfbccc",
            heights=heights,
            atts=atts,
            probe=False,
            compare_source=False,
            keep_presents=False,
            stay_title=True,
            enter_wait=0.0,
            enter_tap=(0.5, 0.9),
            ingame_wait=0.0,
            frames=1,
            burst=burst,
            burst_motion=motion,
            pre_walk=0,
            interval=0.0,
            walk=False,
            n=6,
            session_seconds=120,
        )
        def fake_sleep(sec):
            if poll_sleep > 0 and sec == 0.2:
                real_sleep(poll_sleep)

        with (
            mock.patch.object(yh_replay, "adb", side_effect=fake_adb),
            mock.patch.object(yh_replay, "pull_files", side_effect=fake_pull),
            mock.patch.object(yh_replay.subprocess, "Popen", side_effect=lambda cmd, **kw: FakeProc(cmd[cmd.index("--out") + 1])),
            mock.patch.object(yh_replay.replay.ab, "pf_json", return_value=(0, {"phase": "ready"})),
            mock.patch.object(yh_replay.time, "sleep", side_effect=fake_sleep),
        ):
            rc = yh_replay.capture(args, out)
        dev_bdir = (map_dev(state["base"]) / (state["burst_label"] or "burst")) if state["base"] else None
        return rc, out, dev_bdir, state

    def test_capture_burst_end_to_end_and_failure_guards(self):
        # 1. Valid 2-frame burst from real capture() -> real release.py manifest passes, stops game before pull,
        # rejects output dir reuse while preserving digests, and allows a second job dir to publish cleanly.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, dev_bdir, state = self._run_fake_burst_capture(root, first_frame=500, burst=2, motion="static")
            self.assertEqual(rc, 0)
            self.assertFalse(state["pulled_while_running"])
            self.assertFalse(dev_bdir.parent.exists())
            tpl = self._template(root)
            manifest = root / "pub1" / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(manifest),
            ], check=True)
            doc1 = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in doc1["frames"]], [500, 501])
            self.assertEqual(len(doc1["segments"]), 1)
            rep1_before = (out / "report.json").read_text(encoding="utf-8")
            # Reusing the populated output directory must raise CaptureRunError before overwriting report.json
            import yh_replay as _yh_replay
            with self.assertRaises(_yh_replay.CaptureRunError):
                self._run_fake_burst_capture(root, out_dir=out, first_frame=600, burst=1, motion="static")
            self.assertEqual((out / "report.json").read_text(encoding="utf-8"), rep1_before)
            # Capturing into a fresh second job directory must succeed and publish only frame 600
            out2 = root / "bbbbbbbbbbbb" / "yh_replay"
            rc2, _, dev_bdir2, _ = self._run_fake_burst_capture(root, out_dir=out2, first_frame=600, burst=1, motion="static")
            self.assertEqual(rc2, 0)
            self.assertFalse(dev_bdir2.parent.exists())
            manifest2 = root / "pub2" / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out2.parent), "--out", str(manifest2),
            ], check=True)
            doc2 = json.loads(manifest2.read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in doc2["frames"]], [600])

        # 2. Reading summary.json fails after burst wrote raw files -> must preserve all 8 raw files & restore cleanly
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, dev_bdir, _ = self._run_fake_burst_capture(root, burst=2, fail_read_summary=True)
            self.assertNotEqual(rc, 0)
            self.assertTrue(dev_bdir.exists())
            self.assertEqual(len(list(dev_bdir.glob("*.raw"))), 8)
            rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertIn("preserved_device_dir", rep)
            self.assertTrue(rep["restored"])

        # 2b. Persistent ADB disconnect from summary read through recovery must STILL write report.json
        # with preserved_device_dir, original error, recovery_error, and restored=false while keeping all 8 raw files.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, dev_bdir, _ = self._run_fake_burst_capture(root, burst=2, disconnect_from_summary=True)
            self.assertNotEqual(rc, 0)
            self.assertTrue(dev_bdir.exists())
            self.assertEqual(len(list(dev_bdir.glob("*.raw"))), 8)
            rep_path = out / "report.json"
            self.assertTrue(rep_path.exists())
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            self.assertIn("preserved_device_dir", rep)
            self.assertIn("error", rep)
            self.assertIn("recovery_error", rep)
            self.assertFalse(rep["restored"])

        # 3. Truncated raw during pull must fail AND preserve device raw files
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, dev_bdir, _ = self._run_fake_burst_capture(root, burst=2, truncate_first_raw=True)
            self.assertNotEqual(rc, 0)
            self.assertTrue(dev_bdir.exists())
            self.assertTrue(any(p.suffix == ".raw" for p in dev_bdir.iterdir()))
            rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertIn("preserved_device_dir", rep)

        # 4. Writer total bytes mismatch must fail capture AND be rejected by release.py manifest
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, _, _ = self._run_fake_burst_capture(root, burst=2, bad_writer_bytes=4)
            self.assertNotEqual(rc, 0)
            tpl = self._template(root)
            done = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub" / "m.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("refusing to publish failed capture", done.stderr)
            # Also verify a report with restored=false (even without error) is rejected by release.py manifest
            rep_path = out / "report.json"
            rep_doc = json.loads(rep_path.read_text(encoding="utf-8"))
            rep_doc.pop("error", None)
            rep_doc["restored"] = False
            rep_path.write_text(json.dumps(rep_doc), encoding="utf-8")
            done2 = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub" / "m2.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(done2.returncode, 0)
            self.assertIn("restored=true", done2.stderr)

        # 5. Missing attachment channel & mismatched tier width must fail BEFORE deleting device raw files
        with tempfile.TemporaryDirectory() as td:
            rc, _, dev_bdir, _ = self._run_fake_burst_capture(Path(td), burst=2, drop_high_depth=True)
            self.assertNotEqual(rc, 0)
            self.assertTrue(dev_bdir.exists())
            self.assertTrue(any(p.suffix == ".raw" for p in dev_bdir.iterdir()))

        with tempfile.TemporaryDirectory() as td:
            rc, _, dev_bdir, _ = self._run_fake_burst_capture(Path(td), burst=2, mismatch_high_depth_width=4)
            self.assertNotEqual(rc, 0)
            self.assertTrue(dev_bdir.exists())
            self.assertEqual(len(list(dev_bdir.glob("*.raw"))), 8)

        # 6. gap_before=1 discontinuity or missing gap_before column must fail capture & preserve device raw files
        with tempfile.TemporaryDirectory() as td:
            rc, _, dev_bdir, _ = self._run_fake_burst_capture(Path(td), burst=2, gap_before_second=1)
            self.assertNotEqual(rc, 0)
            self.assertTrue(dev_bdir.exists())

        with tempfile.TemporaryDirectory() as td:
            rc, _, dev_bdir, _ = self._run_fake_burst_capture(Path(td), burst=2, omit_gap_before_col=True)
            self.assertNotEqual(rc, 0)
            self.assertTrue(dev_bdir.exists())
            self.assertEqual(len(list(dev_bdir.glob("*.raw"))), 8)

        # 7. Single non-finite HDR pixel must fail burst capture & preserve device raw files
        with tempfile.TemporaryDirectory() as td:
            rc, _, dev_bdir, _ = self._run_fake_burst_capture(Path(td), burst=2, corrupt_hdr_nan=True)
            self.assertNotEqual(rc, 0)
            self.assertTrue(dev_bdir.exists())

        # 8. Requested motion causal window verification:
        # 8a. Positive: delayed wm size, action executes AFTER setprop returns and finishes BEFORE device writes summary.json
        #     (confirmed by a subsequent 'test -e summary.json' probe returning empty) -> capture & manifest pass.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, _, state = self._run_fake_burst_capture(
                root,
                burst=2,
                motion="pan",
                wm_size_delay=0.2,
                input_duration=0.02,
                summary_after_setprop=0.16,
                poll_sleep=0.03,
            )
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(state["input_calls"], 1)
            self.assertTrue(
                any(a0 >= state["trigger_t"] and a1 <= state["device_summary_t"] for a0, a1 in state["input_windows"]),
                f"expected input inside [{state['trigger_t']}, {state['device_summary_t']}], got {state['input_windows']}",
            )
            rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(rep["burst_motion_actions"], 1)
            tpl = self._template(root)
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub" / "m.json"),
            ], check=True)

        # 8b. Negative (trigger/summary completed before any post-setprop action can be confirmed active):
        #     combat with non-zero input_duration=0.02, trigger_delay=0.10, summary_delay=0.04 -> must fail.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, _, _ = self._run_fake_burst_capture(
                root, burst=2, motion="combat", input_duration=0.02, trigger_delay=0.10, summary_delay=0.04
            )
            self.assertNotEqual(rc, 0)
            rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertIn("0 actions confirmed within capture window", rep["error"])

        # 8c. Negative (device finishes summary at +0.06s while host poll waits 0.25s; input runs [+0.10s, +0.12s]
        #     AFTER device wrote summary.json but BEFORE host poll noticed it) -> must fail.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, _, state = self._run_fake_burst_capture(
                root,
                burst=2,
                motion="combat",
                input_start_delay=0.10,
                input_duration=0.02,
                summary_after_setprop=0.06,
                poll_sleep=0.25,
            )
            self.assertNotEqual(rc, 0)
            self.assertTrue(all(a0 > state["device_summary_t"] for a0, _ in state["input_windows"]))
            rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertIn("0 actions confirmed within capture window", rep["error"])

        # 8d. Failing requested motion (pan) must fail capture.
        with tempfile.TemporaryDirectory() as td:
            rc, _, _, _ = self._run_fake_burst_capture(Path(td), burst=2, motion="pan", fail_motion=True, summary_after_setprop=0.15, poll_sleep=0.03)
            self.assertNotEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
