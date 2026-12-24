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


def _make_top_bright_tone(w, h):
    """Top half bright RGBA8 (220, 140, 80, 255), bottom half dark (20, 30, 40, 255) in top-first order."""
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[: h // 2, :, :] = [220, 140, 80, 255]
    arr[h // 2 :, :, :] = [20, 30, 40, 255]
    return arr.tobytes()


def _make_top_dynamic_mv(w, h, *, static_only=False):
    """UE5 R16G16_UNORM SceneVelocity: top half dynamic (u=32768+2048, v=32768-1024), bottom half static (0,0)."""
    arr = np.zeros((h, w, 2), dtype="<u2")
    if not static_only:
        arr[: h // 2, :, 0] = 32768 + 2048
        arr[: h // 2, :, 1] = 32768 - 1024
    return arr.tobytes()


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
        ue5_chain=False,
        chain_mv="",
        chain_taa="",
        chain_tone="",
        knob=(),
        drop_tone=False,
        drop_mv=False,
        corrupt_tone_const=False,
        corrupt_mv_const_nonzero=False,
        static_zero_mv=False,
        initial_props=None,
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
            "props": dict(initial_props or {}),
            "set_history": [],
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
                    eff_tone = chain_tone or ("2a13d474" if ue5_chain else "")
                    eff_mv = chain_mv or ("013c2ea7" if ue5_chain else "")
                    w = h * 2
                    if eff_tone and not (drop_tone and h == max(heights)):
                        if corrupt_tone_const and idx == 0 and h == min(heights):
                            tdata = bytes([42, 42, 42, 255]) * (w * h)
                        else:
                            tdata = _make_top_bright_tone(w, h)
                        tname = f"f{fnum:010d}_replay_t_a0_{w}x{h}.raw"
                        (bdir / tname).write_bytes(tdata)
                        total_bytes += len(tdata)
                        rfiles.append(tname)
                    if eff_mv and not (drop_mv and h == max(heights)):
                        if corrupt_mv_const_nonzero and idx == 0 and h == min(heights):
                            vdata = struct.pack("<HH", 32768, 32768) * (w * h)
                        else:
                            vdata = _make_top_dynamic_mv(w, h, static_only=static_zero_mv)
                        vname = f"f{fnum:010d}_replay_v_a0_{w}x{h}.raw"
                        (bdir / vname).write_bytes(vdata)
                        total_bytes += len(vdata)
                        rfiles.append(vname)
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
                            state["set_history"].append((k, v))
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
            ue5_chain=ue5_chain,
            chain_mv=chain_mv,
            chain_taa=chain_taa,
            chain_tone=chain_tone,
            knob=list(knob),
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

    def test_yh_4channel_burst_capture_manifest_previews_and_compact(self):
        import export_compact

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            init_props = {
                "debug.knobs.framedump_replay_mv": "oldmv",
                "debug.knobs.framedump_replay_tone": "oldtone",
                "debug.knobs.test_flag": "orig",
            }
            rc, out, dev_bdir, state = self._run_fake_burst_capture(
                root,
                first_frame=700,
                burst=2,
                motion="static",
                ue5_chain=True,
                knob=["test_flag=1"],
                initial_props=init_props,
            )
            self.assertEqual(rc, 0)
            self.assertFalse(dev_bdir.parent.exists())
            # Verify chain and custom knobs were applied during capture and restored afterward
            self.assertIn(("debug.knobs.framedump_replay_mv", "013c2ea7"), state["set_history"])
            self.assertIn(("debug.knobs.framedump_replay_taa", "be844f30"), state["set_history"])
            self.assertIn(("debug.knobs.framedump_replay_tone", "2a13d474"), state["set_history"])
            self.assertIn(("debug.knobs.test_flag", "1"), state["set_history"])
            for k, orig in init_props.items():
                self.assertEqual(state["props"][k], orig)

            rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["attachment_roles"], {
                "0": "lit_hdr", "4": "depth", "t0": "tonemapped", "v0": "motion_vectors",
            })
            self.assertEqual(rep["channel_formats"], {
                "lit_hdr": "B10G11R11_UFLOAT_PACK32(122)",
                "depth": "D24_UNORM_S8_UINT(129) depth aspect",
                "tonemapped": "R8G8B8A8_UNORM(37)",
                "motion_vectors": "R16G16_UNORM(77)",
            })
            self.assertEqual(rep["chain"], {"mv": "013c2ea7", "taa": "be844f30", "tone": "2a13d474"})
            self.assertIn("32_tone_rmse", rep["frames"][0]["cross_tier_normalized_rmse"])
            self.assertEqual(rep["frames"][0]["best_grid_offset_xy"]["32_tone"], [0, 0])
            self.assertIn("tone", rep["frames"][1]["adjacent_mae"])
            self.assertAlmostEqual(rep["frames"][0]["mv_dynamic_frac"]["32"], 0.5, places=4)

            # Full release.py manifest + previews pipeline
            tpl = self._template(root)
            out_dir = root / "pub"
            manifest = out_dir / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(manifest),
            ], check=True)
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(doc["channels"], {
                "tonemapped": "R8G8B8A8_UNORM(37)",
                "lit_hdr": "B10G11R11_UFLOAT_PACK32(122)",
                "depth": "D24_UNORM_S8_UINT(129) depth aspect",
                "motion_vectors": "R16G16_UNORM(77)",
            })
            self.assertEqual(doc["render"]["chain"], {"mv": "013c2ea7", "taa": "be844f30", "tone": "2a13d474"})
            frame0 = doc["frames"][0]
            tier64 = frame0["tiers"]["64x32"]
            for ch in ("tonemapped", "lit_hdr", "depth", "motion_vectors"):
                self.assertEqual(tier64[ch]["row_order"], "top_first")
            self.assertIn("UE5 SceneVelocity", tier64["motion_vectors"]["encoding"])

            # Verify previews generation & top-first tonemapped orientation
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "previews",
                "--manifest", str(manifest), "--job", str(out.parent),
            ], check=True)
            prev_tone = np.asarray(Image.open(out_dir / "frames/abcdef01-700/64x32.tonemapped.original.png"))
            self.assertGreater(prev_tone[:16].mean(), prev_tone[16:].mean() + 80.0)
            prev_mv = np.asarray(Image.open(out_dir / "frames/abcdef01-700/64x32.motion_vectors.original.png"))
            self.assertEqual(prev_mv.shape[:2], (32, 64))

            # Verify read_frame & export_compact lossless decode on tonemapped and UE5 MV
            mv_item = {**tier64["motion_vectors"], "file": "64x32/motion_vectors.raw"}
            mv_rel = tier64["motion_vectors"]["path"].split(":", 2)[2]
            mv_raw = (out.parent / mv_rel).read_bytes()
            mv_arr = read_frame.decode("motion_vectors", mv_item, mv_raw)
            self.assertGreater(mv_arr[:16, :, 0].mean(), 3.0)
            self.assertGreater(mv_arr[:16, :, 1].mean(), 0.5)
            np.testing.assert_array_equal(mv_arr[16:], 0.0)
            dyn = read_frame.read_dynamic_mask(mv_item, out.parent / mv_rel)
            self.assertTrue(dyn[:16].all())
            self.assertFalse(dyn[16:].any())
            mv_chans, mv_dtype, _ = export_compact.motion_vectors(mv_item, mv_raw)
            self.assertEqual(mv_dtype, np.float32)
            self.assertEqual(set(mv_chans), {"R", "G", "B"})
            np.testing.assert_array_equal(mv_chans["B"][:16], 1.0)
            np.testing.assert_array_equal(mv_chans["B"][16:], 0.0)

            tone_item = {**tier64["tonemapped"], "file": "64x32/tonemapped.raw"}
            tone_rel = tier64["tonemapped"]["path"].split(":", 2)[2]
            tone_arr, _ = export_compact.rgba8("tonemapped", tone_item, (out.parent / tone_rel).read_bytes())
            self.assertEqual(tone_arr.shape, (32, 64, 3))
            self.assertGreater(tone_arr[:16].mean(), tone_arr[16:].mean() + 80.0)

    def test_yh_4channel_failure_guards_and_static_zero_mv(self):
        # 1. Pure static background (all-zero MV sentinel) is valid
        with tempfile.TemporaryDirectory() as td:
            rc, out, _, _ = self._run_fake_burst_capture(
                Path(td), burst=2, ue5_chain=True, static_zero_mv=True,
            )
            self.assertEqual(rc, 0)
            rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["frames"][0]["mv_dynamic_frac"]["32"], 0.0)

        # 2. Constant non-zero MV must fail & preserve device raw files
        with tempfile.TemporaryDirectory() as td:
            rc, out, dev_bdir, _ = self._run_fake_burst_capture(
                Path(td), burst=2, ue5_chain=True, corrupt_mv_const_nonzero=True,
            )
            self.assertNotEqual(rc, 0)
            self.assertTrue(dev_bdir.exists())
            rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertIn("constant non-zero R16G16_UNORM", rep["error"])

        # 3. Constant tonemapped RGBA8 must fail & preserve device raw files
        with tempfile.TemporaryDirectory() as td:
            rc, out, dev_bdir, _ = self._run_fake_burst_capture(
                Path(td), burst=2, ue5_chain=True, corrupt_tone_const=True,
            )
            self.assertNotEqual(rc, 0)
            self.assertTrue(dev_bdir.exists())
            rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertIn("constant RGBA8 tonemapped", rep["error"])

        # 4. Missing t_a0 or v_a0 at any tier must fail & preserve device raw files
        for kw in ({"drop_tone": True}, {"drop_mv": True}):
            with self.subTest(**kw), tempfile.TemporaryDirectory() as td:
                rc, _, dev_bdir, _ = self._run_fake_burst_capture(Path(td), burst=2, ue5_chain=True, **kw)
                self.assertNotEqual(rc, 0)
                self.assertTrue(dev_bdir.exists())

        # 5. release_manifest rejects bogus channel_formats
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = self._write_yh_job(root, "1234567890ab")
            rep_path = job_dir / "yh_replay" / "report.json"
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            rep["channel_formats"] = {"lit_hdr": "BOGUS_FORMAT(999)"}
            rep_path.write_text(json.dumps(rep), encoding="utf-8")
            tpl = self._template(root)
            done = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir), "--out", str(root / "pub" / "m.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("unsupported format", done.stderr)

        # 6. release_manifest rejects top_first motion_vectors with A2R10G10B10_UNORM format
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, _, _ = self._run_fake_burst_capture(root, burst=1, ue5_chain=True)
            self.assertEqual(rc, 0)
            rep_path = out / "report.json"
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            rep["channel_formats"]["motion_vectors"] = "A2R10G10B10_UNORM(64)"
            rep_path.write_text(json.dumps(rep), encoding="utf-8")
            tpl = self._template(root)
            done = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub" / "m.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("top_first motion_vectors requires R16G16_UNORM", done.stderr)

        # 7. release_manifest honors explicit row_order=bottom_first (rejecting UE5 R16G16_UNORM MV instead of overriding to top_first)
        #    and rejects unrecognized row_order values, while omitted row_order keeps legacy YH top_first default.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, _, _ = self._run_fake_burst_capture(root, burst=1, ue5_chain=True)
            self.assertEqual(rc, 0)
            rep_path = out / "report.json"
            orig_rep = json.loads(rep_path.read_text(encoding="utf-8"))
            tpl = self._template(root)

            bad_order = dict(orig_rep, row_order="bottom_first")
            rep_path.write_text(json.dumps(bad_order), encoding="utf-8")
            done = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub" / "m_bf.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("R16G16_UNORM motion_vectors requires row_order=top_first", done.stderr)

            invalid_order = dict(orig_rep, row_order="diagonal")
            rep_path.write_text(json.dumps(invalid_order), encoding="utf-8")
            done2 = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub" / "m_inv.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(done2.returncode, 0)
            self.assertIn("unsupported row_order", done2.stderr)

            legacy_no_order = dict(orig_rep)
            legacy_no_order.pop("row_order", None)
            rep_path.write_text(json.dumps(legacy_no_order), encoding="utf-8")
            done3 = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub" / "m_leg.json"),
            ], capture_output=True, text=True)
            self.assertEqual(done3.returncode, 0, done3.stderr)
            leg_doc = json.loads((root / "pub" / "m_leg.json").read_text(encoding="utf-8"))
            self.assertEqual(leg_doc["frames"][0]["tiers"]["64x32"]["motion_vectors"]["row_order"], "top_first")

        # 8. --chain-tone without MV + explicit row_order=bottom_first honors bottom_first on t_a0 (no forced top_first)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, _, _ = self._run_fake_burst_capture(root, burst=1, chain_tone="2a13d474")
            self.assertEqual(rc, 0)
            rep_path = out / "report.json"
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            # Flip all raw files vertically so their actual byte layout is bottom-first (bright on bottom rows -> top after decode)
            cm_path = out / "capture_manifest.json"
            cm = json.loads(cm_path.read_text(encoding="utf-8")) if cm_path.exists() else None
            cm_files = cm.get("files") if isinstance(cm, dict) and isinstance(cm.get("files"), dict) else {}
            for name, info in rep["frames"][0]["files"].items():
                p = out / "burst" / name
                _, _, _, rw, rh = __import__("yh_replay").parse_raw_meta(name)
                flipped = np.frombuffer(p.read_bytes(), dtype="<u4").reshape(rh, rw)[::-1].tobytes()
                p.write_bytes(flipped)
                new_sha = hashlib.sha256(flipped).hexdigest()
                info["sha256"] = new_sha
                rel = f"burst/{name}"
                if isinstance(rep.get("run_files"), dict) and rel in rep["run_files"]:
                    rep["run_files"][rel]["sha256"] = new_sha
                if rel in cm_files:
                    cm_files[rel]["sha256"] = new_sha
            if cm is not None:
                cm_path.write_text(json.dumps(cm), encoding="utf-8")
            rep["row_order"] = "bottom_first"
            rep_path.write_text(json.dumps(rep), encoding="utf-8")
            tpl = self._template(root)
            manifest = root / "pub" / "m_tone_bf.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(manifest),
            ], check=True)
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            tone_item = doc["frames"][0]["tiers"]["64x32"]["tonemapped"]
            self.assertNotIn("row_order", tone_item)
            tone_rel = tone_item["path"].split(":", 2)[2]
            arr_tone = read_frame.decode("tonemapped", tone_item, (out.parent / tone_rel).read_bytes())
            self.assertGreater(arr_tone[:16].mean(), arr_tone[16:].mean() + 80.0)

    def test_yh_4channel_non_burst_and_compare_source(self):
        import argparse
        import shlex
        import shutil
        import unittest.mock as mock
        import yh_replay

        def run_non_burst(root, *, compare_source=False, drop_tone=False, drop_src_keys=()):
            dev_root = root / "fake_dev"
            dev_root.mkdir(exist_ok=True)
            out = root / "fedcba987654" / "yh_replay"
            out.mkdir(parents=True, exist_ok=True)
            state = {"base": None, "props": {}}

            def map_dev(p):
                return dev_root / p.lstrip("/")

            def populate_seg(sdir):
                sdir.mkdir(parents=True, exist_ok=True)
                heights = (792,) if compare_source else (16, 32)
                fnum = 900
                rfiles = []
                for h in heights:
                    w = 1736 if h == 792 else h * 2
                    for name, data in [
                        (f"f{fnum:010d}_replay_a0_{w}x{h}.raw", _make_top_bright_hdr(w, h)),
                        (f"f{fnum:010d}_replay_a4_{w}x{h}.raw", _make_top_near_depth(w, h)),
                        (f"f{fnum:010d}_replay_v_a0_{w}x{h}.raw", _make_top_dynamic_mv(w, h)),
                    ]:
                        (sdir / name).write_bytes(data)
                        rfiles.append(name)
                    if not (drop_tone and h == max(heights)):
                        tname = f"f{fnum:010d}_replay_t_a0_{w}x{h}.raw"
                        (sdir / tname).write_bytes(_make_top_bright_tone(w, h))
                        rfiles.append(tname)
                    if compare_source:
                        for skey, sname, data in [
                            ("0", f"f{fnum:010d}_replay_s_a0_{w}x{h}.raw", _make_top_bright_hdr(w, h)),
                            ("t0", f"f{fnum:010d}_replay_T_a0_{w}x{h}.raw", _make_top_bright_tone(w, h)),
                            ("v0", f"f{fnum:010d}_replay_V_a0_{w}x{h}.raw", _make_top_dynamic_mv(w, h)),
                        ]:
                            if skey in drop_src_keys:
                                continue
                            (sdir / sname).write_bytes(data)
                            rfiles.append(sname)
                (sdir / "replay.json").write_text(json.dumps({"frame": fnum, "fence_ok": True, "files": rfiles}), encoding="utf-8")
                (sdir / "summary.json").write_text(json.dumps({"label": sdir.name, "captured": 1}), encoding="utf-8")

            def fake_adb(_serial, *cmd_args, binary=False, timeout=90):
                if cmd_args[:2] == ("exec-out", "screencap -p"):
                    return b"\x89PNG\r\n\x1a\n"
                if cmd_args[0] == "logcat":
                    return ""
                cmd = cmd_args[1]
                if cmd.startswith("getprop "):
                    return state["props"].get(cmd.split()[1], "")
                if cmd.startswith("pidof "):
                    return "" if state.get("stopped") else "12345"
                if cmd.startswith("setprop "):
                    for part in cmd.split("&&"):
                        toks = shlex.split(part.strip())
                        state["props"][toks[1]] = toks[2] if len(toks) > 2 else ""
                        if toks[1] == "debug.knobs.framedump_dir" and state["props"][toks[1]]:
                            state["base"] = state["props"][toks[1]]
                        if toks[1] == "debug.knobs.framedump_go" and toks[2]:
                            populate_seg(map_dev(state["base"]) / toks[2])
                    return ""
                if cmd.startswith("su -c "):
                    inner = shlex.split(cmd)[2]
                    if inner.startswith("test ! -e "):
                        toks = shlex.split(inner)
                        exists = map_dev(toks[3]).exists()
                        if "&& echo absent" in inner:
                            return "" if exists else "absent"
                        if exists:
                            raise subprocess.CalledProcessError(1, ["adb", *cmd_args])
                        return ""
                    if inner.startswith("test -e "):
                        target = shlex.split(inner)[2]
                        return "yes" if map_dev(target).exists() else ""
                    if inner.startswith("ls "):
                        mark_suf = "; echo __hgamey_done__$?"
                        has_mark = inner.endswith(mark_suf)
                        ls_cmd = inner[:-len(mark_suf)] if has_mark else inner
                        p = map_dev(shlex.split(ls_cmd)[1])
                        if not p.exists():
                            if has_mark:
                                return "\n__hgamey_done__1"
                            if "|| true" in inner:
                                return ""
                            raise subprocess.CalledProcessError(1, ["adb", *cmd_args])
                        out_ls = "\n".join(sorted(x.name for x in p.iterdir()))
                        return f"{out_ls}\n__hgamey_done__0" if has_mark else out_ls
                    if "&& sha256sum " in inner:
                        head, tail = inner.split("&& sha256sum ", 1)
                        dev_dir = map_dev(shlex.split(head)[1])
                        return "\n".join(
                            f"{hashlib.sha256((dev_dir / name).read_bytes()).hexdigest()}  {name}"
                            for name in shlex.split(tail)
                        )
                    if inner.startswith("rm -rf "):
                        shutil.rmtree(map_dev(shlex.split(inner)[2]), ignore_errors=True)
                        return ""
                    if inner.startswith("cat "):
                        p = map_dev(shlex.split(inner)[1])
                        return p.read_text(encoding="utf-8") if p.exists() else ""
                return ""

            def fake_pull(_serial, dev_dir, local, names, fast=False):
                for n in names:
                    shutil.copy2(map_dev(dev_dir) / n, local / n)

            class FakeProc:
                def __init__(self, ctrl_dir):
                    self._done = False
                    self.ctrl = Path(ctrl_dir)
                def poll(self):
                    return 0 if self._done else None
                def send_signal(self, _sig):
                    self._done = True
                    state["stopped"] = True
                    self.ctrl.mkdir(parents=True, exist_ok=True)
                    (self.ctrl / "session-control.json").write_text(
                        json.dumps({"recovery": {"status": "reported_complete"}}), encoding="utf-8"
                    )
                def wait(self, timeout=None):
                    self._done = True
                    state["stopped"] = True
                    return 0

            args = argparse.Namespace(
                serial="FAKE", so=None, scene="对照测试", sig="3c1aa2d4cfdfbccc",
                heights=(16, 32), atts="0,4", ue5_chain=True, chain_mv="", chain_taa="", chain_tone="",
                knob=[], probe=False, compare_source=compare_source, keep_presents=False, stay_title=True,
                enter_wait=0.0, enter_tap=(0.5, 0.9), ingame_wait=0.0, frames=1, burst=0,
                burst_motion="static", pre_walk=0, interval=0.0, walk=False, n=6, session_seconds=120,
            )
            with (
                mock.patch.object(yh_replay, "adb", side_effect=fake_adb),
                mock.patch.object(yh_replay, "pull_files", side_effect=fake_pull),
                mock.patch.object(yh_replay.subprocess, "Popen", side_effect=lambda cmd, **kw: FakeProc(cmd[cmd.index("--out") + 1])),
                mock.patch.object(yh_replay.replay.ab, "pf_json", return_value=(0, {"phase": "ready"})),
                mock.patch.object(yh_replay.time, "sleep", return_value=None),
            ):
                rc = yh_replay.capture(args, out)
            return rc, out, map_dev(state["base"]) if state["base"] else None

        # 1. --compare-source with 4 channels checks s_a0, T_a0, V_a0 byte-identical and publishes cleanly
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, dev_base = run_non_burst(root, compare_source=True)
            self.assertEqual(rc, 0)
            self.assertFalse(dev_base.exists())
            rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            f0 = rep["frames"][0]
            self.assertTrue(f0["source_compare"]["byte_identical"])
            self.assertEqual(set(f0["source_compares"]), {"lit_hdr", "tonemapped", "motion_vectors"})
            for ch in ("lit_hdr", "tonemapped", "motion_vectors"):
                self.assertTrue(f0["source_compares"][ch]["byte_identical"])
            tpl = self._template(root)
            manifest = root / "pub" / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(manifest),
            ], check=True)
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(list(doc["tiers"]), ["1736x792"])
            self.assertEqual(set(doc["channels"]), {"tonemapped", "lit_hdr", "depth", "motion_vectors"})

        # 2. Missing tonemapped in non-burst mode must fail & preserve device files
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, _, dev_base = run_non_burst(root, compare_source=False, drop_tone=True)
            self.assertNotEqual(rc, 0)
            self.assertTrue(dev_base.exists())

        # 3. --compare-source missing expected source reference (e.g. s_a0 dropped while T_a0/V_a0 exist)
        #    must fail capture, preserve device segment dir, and be refused by release.py manifest.
        for missing_key in ("0", "t0", "v0"):
            with self.subTest(drop_src=missing_key), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                rc, out, dev_base = run_non_burst(root, compare_source=True, drop_src_keys=(missing_key,))
                self.assertNotEqual(rc, 0)
                self.assertTrue(dev_base.exists())
                rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
                self.assertIn("missing expected source reference", rep["error"])
                tpl = self._template(root)
                done = subprocess.run([
                    sys.executable, str(HERE / "release.py"), "manifest",
                    "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub" / "m.json"),
                ], capture_output=True, text=True)
                self.assertNotEqual(done.returncode, 0)
                self.assertTrue(
                    "refusing to publish failed capture" in done.stderr
                    or "is not completed (status='failed')" in done.stderr,
                    done.stderr,
                )

    def test_yh_cli_chain_and_knob_validation(self):
        script = str(HERE / "yh_replay.py")
        done = subprocess.run([sys.executable, "-I", script, "--help"], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0)
        for flag in ("--ue5-chain", "--chain-mv", "--chain-taa", "--chain-tone", "--knob"):
            self.assertIn(flag, done.stdout)

        bad_cases = [
            (["FAKE", "--knob", "no_equals"], "expected NAME=VALUE"),
            (["FAKE", "--knob", "bad-name=1"], "invalid --knob name"),
            (["FAKE", "--knob", "framedump_replay_mv=abc"], "collides with a managed property"),
            (["FAKE", "--knob", "foo=1", "--knob", "foo=2"], "duplicate --knob"),
            (["FAKE", "--chain-taa", "be844f30"], "--chain-taa requires --chain-tone"),
            (["FAKE", "--chain-mv", "bad;rm"], "invalid --chain-mv"),
            (["FAKE", "--atts", "0,9"], "unsupported attachment index"),
            (["FAKE", "--atts", "", "--ue5-chain"], "--atts must specify at least one attachment"),
        ]
        for extra, expect in bad_cases:
            with self.subTest(args=extra):
                res = subprocess.run([sys.executable, "-I", script, *extra], capture_output=True, text=True)
                self.assertNotEqual(res.returncode, 0)
                self.assertIn(expect, res.stderr)

    def test_yh_tone_draws_guard_capture_and_release(self):
        """Per-frame tone_draws metadata: pass clean stripped/single-draw, reject unstripped UI in capture & release."""
        import argparse
        import shlex
        import shutil
        import unittest.mock as mock
        import yh_replay

        # 1. Unit tests on yh_replay.validate_tone_draws
        self.assertIsNone(yh_replay.validate_tone_draws({"frame": 1}, chain_tone=True, allow_ui=False, label="f1"))
        self.assertEqual(
            yh_replay.validate_tone_draws({"tone_draws": {"kept": 1, "total": 60}}, chain_tone=True, allow_ui=False, label="f1"),
            {"kept": 1, "total": 60},
        )
        self.assertEqual(
            yh_replay.validate_tone_draws({"tone_draws": {"kept": 1, "total": 1}}, chain_tone=True, allow_ui=False, label="f1"),
            {"kept": 1, "total": 1},
        )
        # compare_source / tone_ui=1 allows unstripped tone pass during capture
        self.assertEqual(
            yh_replay.validate_tone_draws(
                {"tone_draws": {"kept": 60, "total": 60, "reason": "compare_source"}},
                chain_tone=True, allow_ui=True, label="f1",
            ),
            {"kept": 60, "total": 60, "reason": "compare_source"},
        )
        for bad_td in (
            None,
            "bad",
            {"kept": True, "total": 1},
            {"kept": 0, "total": 1},
            {"kept": 3, "total": 2},
            {"kept": 60, "total": 60},  # missing reason
            {"kept": 60, "total": 60, "reason": 123},
            {"kept": 60, "total": 60, "reason": "no_scene_draw"},
            {"kept": 60, "total": 60, "reason": "next_subpass"},
            {"kept": 60, "total": 60, "reason": "all_draws_read_scene"},
        ):
            with self.subTest(bad_td=bad_td), self.assertRaises(RuntimeError):
                yh_replay.validate_tone_draws({"tone_draws": bad_td}, chain_tone=True, allow_ui=False, label="f1")

        # 2. End-to-end burst capture -> release with tone_draws={kept:1,total:60} succeeds;
        #    if frame 2 has unstripped tone_draws, capture fails BEFORE deleting frame 1 raw files on device!
        def make_raw(ch, w, h):
            return {
                "lit_hdr": _make_top_bright_hdr,
                "depth": _make_top_near_depth,
                "tonemapped": _make_top_bright_tone,
                "motion_vectors": _make_top_dynamic_mv,
            }[ch](w, h)

        def run_burst_td(root, *, td_by_frame, extra_knobs=()):
            dev = root / "dev"
            dev.mkdir(exist_ok=True)
            job = root / "fedcba987654"
            out = job / "yh_replay"
            out.mkdir(parents=True, exist_ok=True)
            state = {"base": None, "props": {}, "stopped": False}
            dev_base_holder = {}
            removed_cmds = []

            def map_dev(p):
                return dev / p.lstrip("/")

            def populate_burst(bdir, label):
                dev_base_holder["dir"] = bdir
                bdir.mkdir(parents=True, exist_ok=True)
                rows = ["seq,frame,t_ns,dt_ns,gap_before,file,write_us"]
                total_bytes = 0
                for idx, fnum in enumerate((600, 601)):
                    files = []
                    for rkey, ch in (("0", "lit_hdr"), ("4", "depth"), ("t0", "tonemapped"), ("v0", "motion_vectors")):
                        for w, h in ((32, 16), (64, 32)):
                            prefix = {"0": "", "4": "", "t0": "t_", "v0": "v_"}[rkey]
                            att = "0" if rkey in ("0", "t0", "v0") else "4"
                            name = f"f{fnum:010d}_replay_{prefix}a{att}_{w}x{h}.raw"
                            raw = make_raw(ch, w, h)
                            (bdir / name).write_bytes(raw)
                            total_bytes += len(raw)
                            files.append(name)
                    m = {
                        "frame": fnum, "present_ns": 1000000000 + idx * 33000000,
                        "interval_ns": 33000000, "fence_ok": True, "files": files,
                    }
                    if fnum in td_by_frame:
                        m["tone_draws"] = td_by_frame[fnum]
                    (bdir / f"f{fnum:010d}.replay.json").write_text(json.dumps(m), encoding="utf-8")
                    rows.append(f"{idx},{fnum},{1000000000 + idx * 33000000},33000000,0,f{fnum:010d}.replay.json,0")
                (bdir / "index.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
                (bdir / "summary.json").write_text(json.dumps({
                    "label": label, "first_frame": 600, "last_frame": 601,
                    "replay_frames_written": 2, "replay_bytes_written": total_bytes,
                    "dropped_slot_busy": 0, "skipped_other": 0, "err": "",
                }), encoding="utf-8")

            def fake_adb(_serial, *cmd_args, binary=False, timeout=90):
                if cmd_args[:2] == ("exec-out", "screencap -p"):
                    return b"\x89PNG\r\n\x1a\n"
                if cmd_args[0] == "logcat":
                    return ""
                cmd = cmd_args[1]
                if cmd.startswith("getprop "):
                    return state["props"].get(cmd.split()[1], "")
                if cmd.startswith("pidof "):
                    return "" if state["stopped"] else "12345"
                if cmd.startswith("wm size"):
                    return "Physical size: 2800x1272"
                if cmd.startswith("setprop "):
                    for part in cmd.split("&&"):
                        toks = shlex.split(part.strip())
                        state["props"][toks[1]] = toks[2] if len(toks) > 2 else ""
                        if toks[1] == "debug.knobs.framedump_dir" and state["props"][toks[1]]:
                            state["base"] = state["props"][toks[1]]
                        if toks[1] == "debug.knobs.framedump_go" and len(toks) > 2 and toks[2]:
                            populate_burst(map_dev(state["base"]) / toks[2], toks[2])
                    return ""
                if cmd.startswith("su -c "):
                    inner = shlex.split(cmd)[2]
                    if inner.startswith("test ! -e "):
                        toks = shlex.split(inner)
                        exists = map_dev(toks[3]).exists()
                        if "&& echo absent" in inner:
                            return "" if exists else "absent"
                        if exists:
                            raise subprocess.CalledProcessError(1, ["adb", *cmd_args])
                        return ""
                    if inner.startswith("test -e "):
                        target = shlex.split(inner)[2]
                        return "yes" if map_dev(target).exists() else ""
                    if inner.startswith("ls "):
                        mark_suf = "; echo __hgamey_done__$?"
                        has_mark = inner.endswith(mark_suf)
                        ls_cmd = inner[:-len(mark_suf)] if has_mark else inner
                        p = map_dev(shlex.split(ls_cmd)[1])
                        if not p.exists():
                            if has_mark:
                                return "\n__hgamey_done__1"
                            if "|| true" in inner:
                                return ""
                            raise subprocess.CalledProcessError(1, ["adb", *cmd_args])
                        out_ls = "\n".join(sorted(x.name for x in p.iterdir()))
                        return f"{out_ls}\n__hgamey_done__0" if has_mark else out_ls
                    if "&& sha256sum " in inner:
                        head, tail = inner.split("&& sha256sum ", 1)
                        dev_dir = map_dev(shlex.split(head)[1])
                        return "\n".join(
                            f"{hashlib.sha256((dev_dir / name).read_bytes()).hexdigest()}  {name}"
                            for name in shlex.split(tail)
                        )
                    if inner.startswith("rm "):
                        removed_cmds.append(inner)
                        toks = shlex.split(inner)
                        if toks[1] == "-rf":
                            shutil.rmtree(map_dev(toks[2]), ignore_errors=True)
                        else:
                            for tp in toks[2:]:
                                map_dev(tp).unlink(missing_ok=True)
                        return ""
                    if inner.startswith("cat "):
                        p = map_dev(shlex.split(inner)[1])
                        return p.read_text(encoding="utf-8") if p.exists() else ""
                return ""

            def fake_pull_files(_serial, dev_dir, local_dir, names, **_kwargs):
                src = map_dev(dev_dir)
                shas = {}
                for n in names:
                    data = (src / n).read_bytes()
                    (Path(local_dir) / n).write_bytes(data)
                    shas[n] = hashlib.sha256(data).hexdigest()
                return shas

            class FakeProc:
                def __init__(self, ctrl_dir):
                    self._done = False
                    self.ctrl = Path(ctrl_dir)
                def poll(self):
                    return 0 if self._done else None
                def send_signal(self, _sig):
                    self._done = True
                    state["stopped"] = True
                    self.ctrl.mkdir(parents=True, exist_ok=True)
                    (self.ctrl / "session-control.json").write_text(
                        json.dumps({"recovery": {"status": "reported_complete"}}), encoding="utf-8"
                    )
                def wait(self, timeout=None):
                    self._done = True
                    state["stopped"] = True
                    return 0

            args = argparse.Namespace(
                serial="FAKE", so=None, scene="白昼樱花街", sig=yh_replay.DEFAULT_SIG,
                heights=(16, 32), atts="0,4", ue5_chain=True, chain_mv="", chain_taa="", chain_tone="",
                knob=list(extra_knobs), probe=False, compare_source=False, keep_presents=False, stay_title=True,
                enter_wait=0.0, enter_tap=(0.5, 0.5), ingame_wait=0.0, frames=1, burst=2,
                burst_motion="static", pre_walk=0, interval=0.0, walk=False, n=1, session_seconds=30,
            )
            with (
                mock.patch.object(yh_replay, "adb", side_effect=fake_adb),
                mock.patch.object(yh_replay, "pull_files", side_effect=fake_pull_files),
                mock.patch.object(yh_replay.subprocess, "Popen", side_effect=lambda cmd, **kw: FakeProc(cmd[cmd.index("--out") + 1])),
                mock.patch.object(yh_replay.replay.ab, "pf_json", return_value=(0, {"phase": "ready"})),
                mock.patch.object(yh_replay.time, "sleep", return_value=None),
            ):
                rc = yh_replay.capture(args, out)
            return rc, out, dev_base_holder.get("dir"), removed_cmds

        # 2a. Clean stripped tone_draws={kept:1,total:60}: capture + release succeed!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, _, _ = run_burst_td(root, td_by_frame={600: {"kept": 1, "total": 60}, 601: {"kept": 1, "total": 60}})
            self.assertEqual(rc, 0)
            rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertEqual([fr["tone_draws"] for fr in rep["frames"]], [{"kept": 1, "total": 60}, {"kept": 1, "total": 60}])
            tpl = self._template(root)
            pub = root / "pub_ok" / "dataset-manifest.json"
            done = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(pub),
            ], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertTrue(pub.is_file())

            # Tampering report.json tone_draws to differ from f0000000600.replay.json MUST be rejected by release.py!
            bad_rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            bad_rep["frames"][0]["tone_draws"] = {"kept": 2, "total": 60}
            (out / "report.json").write_text(json.dumps(bad_rep), encoding="utf-8")
            done_bad = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub_tamper" / "m.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(done_bad.returncode, 0)
            self.assertIn("tone_draws", done_bad.stderr)

        # 2b. Unstripped frame 601 fails pre-validation BEFORE deleting ANY raw files from device!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, bdir, removed = run_burst_td(
                root,
                td_by_frame={
                    600: {"kept": 1, "total": 60},
                    601: {"kept": 60, "total": 60, "reason": "no_scene_draw"},
                },
            )
            self.assertNotEqual(rc, 0)
            self.assertTrue(bdir.exists())
            # Zero device raw files removed because pre-pass rejected frame 601 before pulling frame 600!
            self.assertEqual([c for c in removed if "_replay_" in c or str(bdir.name) in c], [])
            self.assertEqual(len(list(bdir.glob("*.raw"))), 16)
            rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertIn("unstripped tone pass detected", rep["error"])

        # 2c. Explicit --knob framedump_replay_tone_ui=1 succeeds during capture, but release.py REFUSES to publish it!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, _, _ = run_burst_td(
                root,
                td_by_frame={
                    600: {"kept": 60, "total": 60, "reason": "tone_ui"},
                    601: {"kept": 60, "total": 60, "reason": "tone_ui"},
                },
                extra_knobs=("framedump_replay_tone_ui=1",),
            )
            self.assertEqual(rc, 0)
            tpl = self._template(root)
            done = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub_ui" / "m.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("framedump_replay_tone_ui", done.stderr)

            # Even if extra_knobs were stripped from a legacy report, diagnostic_tone_override still blocks it...
            for fname in ("capture_run.json", "capture_manifest.json"):
                (out / fname).unlink()
            legacy_rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            legacy_rep.pop("extra_knobs", None)
            legacy_rep.pop("capture_run", None)
            legacy_rep.pop("capture_manifest", None)
            legacy_rep.pop("run_id", None)
            (out / "report.json").write_text(json.dumps(legacy_rep), encoding="utf-8")
            done_diag_flag = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub_ui_flag" / "m.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(done_diag_flag.returncode, 0)
            self.assertIn("diagnostic tone override", done_diag_flag.stderr)

            # ...and even if diagnostic_tone_override is also stripped, f*.replay.json tone_draws still blocks it!
            legacy_rep.pop("diagnostic_tone_override", None)
            (out / "report.json").write_text(json.dumps(legacy_rep), encoding="utf-8")
            done_legacy = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub_ui_legacy" / "m.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(done_legacy.returncode, 0)
            self.assertIn("unstripped/UI-contaminated tonemapped frame", done_legacy.stderr)

        # 3. Non-burst segment mode:
        #    (3a) --compare-source with open-world tone_draws={kept:60,total:60,reason:"compare_source"} passes
        #         capture (so 792p byte-exact check works) AND is refused by release.py manifest;
        #    (3b) normal capture with unstripped tone_draws fails BEFORE deleting device segment dir.
        def run_seg_td(root, *, compare_source, td_doc):
            dev = root / "dev"
            dev.mkdir(exist_ok=True)
            job = root / "fedcba987654"
            out = job / "yh_replay"
            out.mkdir(parents=True, exist_ok=True)
            state = {"base": None, "props": {}, "stopped": False}

            def map_dev(p):
                return dev / p.lstrip("/")

            def populate_seg(sdir):
                sdir.mkdir(parents=True, exist_ok=True)
                heights = (792,) if compare_source else (16, 32)
                fnum = 910
                rfiles = []
                for h in heights:
                    w = 1736 if h == 792 else h * 2
                    for prefix, att, ch in (("", "0", "lit_hdr"), ("", "4", "depth"), ("v_", "0", "motion_vectors"), ("t_", "0", "tonemapped")):
                        name = f"f{fnum:010d}_replay_{prefix}a{att}_{w}x{h}.raw"
                        (sdir / name).write_bytes(make_raw(ch, w, h))
                        rfiles.append(name)
                    if compare_source:
                        for prefix, ch in (("s_", "lit_hdr"), ("T_", "tonemapped"), ("V_", "motion_vectors")):
                            name = f"f{fnum:010d}_replay_{prefix}a0_{w}x{h}.raw"
                            (sdir / name).write_bytes(make_raw(ch, w, h))
                            rfiles.append(name)
                (sdir / "replay.json").write_text(
                    json.dumps({"frame": fnum, "fence_ok": True, "files": rfiles, "tone_draws": td_doc}),
                    encoding="utf-8",
                )
                (sdir / "summary.json").write_text(json.dumps({"label": sdir.name, "captured": 1}), encoding="utf-8")

            def fake_adb(_serial, *cmd_args, binary=False, timeout=90):
                if cmd_args[:2] == ("exec-out", "screencap -p"):
                    return b"\x89PNG\r\n\x1a\n"
                if cmd_args[0] == "logcat":
                    return ""
                cmd = cmd_args[1]
                if cmd.startswith("getprop "):
                    return state["props"].get(cmd.split()[1], "")
                if cmd.startswith("pidof "):
                    return "" if state["stopped"] else "12345"
                if cmd.startswith("setprop "):
                    for part in cmd.split("&&"):
                        toks = shlex.split(part.strip())
                        state["props"][toks[1]] = toks[2] if len(toks) > 2 else ""
                        if toks[1] == "debug.knobs.framedump_dir" and state["props"][toks[1]]:
                            state["base"] = state["props"][toks[1]]
                        if toks[1] == "debug.knobs.framedump_go" and len(toks) > 2 and toks[2]:
                            populate_seg(map_dev(state["base"]) / toks[2])
                    return ""
                if cmd.startswith("su -c "):
                    inner = shlex.split(cmd)[2]
                    if inner.startswith("test ! -e "):
                        exists = map_dev(shlex.split(inner)[3]).exists()
                        if "&& echo absent" in inner:
                            return "" if exists else "absent"
                        if exists:
                            raise subprocess.CalledProcessError(1, ["adb", *cmd_args])
                        return ""
                    if inner.startswith("ls "):
                        mark_suf = "; echo __hgamey_done__$?"
                        has_mark = inner.endswith(mark_suf)
                        ls_cmd = inner[:-len(mark_suf)] if has_mark else inner
                        p = map_dev(shlex.split(ls_cmd)[1])
                        if not p.exists():
                            return "\n__hgamey_done__1" if has_mark else ""
                        out_ls = "\n".join(sorted(x.name for x in p.iterdir()))
                        return f"{out_ls}\n__hgamey_done__0" if has_mark else out_ls
                    if "&& sha256sum " in inner:
                        head, tail = inner.split("&& sha256sum ", 1)
                        dev_dir = map_dev(shlex.split(head)[1])
                        return "\n".join(
                            f"{hashlib.sha256((dev_dir / name).read_bytes()).hexdigest()}  {name}"
                            for name in shlex.split(tail)
                        )
                    if inner.startswith("rm -rf "):
                        shutil.rmtree(map_dev(shlex.split(inner)[2]), ignore_errors=True)
                        return ""
                    if inner.startswith("cat "):
                        p = map_dev(shlex.split(inner)[1])
                        return p.read_text(encoding="utf-8") if p.exists() else ""
                return ""

            def fake_pull(_serial, dev_dir, local, names, **_kwargs):
                for n in names:
                    shutil.copy2(map_dev(dev_dir) / n, local / n)

            class FakeProc:
                def __init__(self, ctrl_dir):
                    self._done = False
                    self.ctrl = Path(ctrl_dir)
                def poll(self):
                    return 0 if self._done else None
                def send_signal(self, _sig):
                    self._done = True
                    state["stopped"] = True
                    self.ctrl.mkdir(parents=True, exist_ok=True)
                    (self.ctrl / "session-control.json").write_text(
                        json.dumps({"recovery": {"status": "reported_complete"}}), encoding="utf-8"
                    )
                def wait(self, timeout=None):
                    self._done = True
                    state["stopped"] = True
                    return 0

            args = argparse.Namespace(
                serial="FAKE", so=None, scene="开放世界对照", sig=yh_replay.DEFAULT_SIG,
                heights=(16, 32), atts="0,4", ue5_chain=True, chain_mv="", chain_taa="", chain_tone="",
                knob=[], probe=False, compare_source=compare_source, keep_presents=False, stay_title=True,
                enter_wait=0.0, enter_tap=(0.5, 0.9), ingame_wait=0.0, frames=1, burst=0,
                burst_motion="static", pre_walk=0, interval=0.0, walk=False, n=6, session_seconds=120,
            )
            with (
                mock.patch.object(yh_replay, "adb", side_effect=fake_adb),
                mock.patch.object(yh_replay, "pull_files", side_effect=fake_pull),
                mock.patch.object(yh_replay.subprocess, "Popen", side_effect=lambda cmd, **kw: FakeProc(cmd[cmd.index("--out") + 1])),
                mock.patch.object(yh_replay.replay.ab, "pf_json", return_value=(0, {"phase": "ready"})),
                mock.patch.object(yh_replay.time, "sleep", return_value=None),
            ):
                rc = yh_replay.capture(args, out)
            return rc, out, map_dev(state["base"]) if state["base"] else None

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, dev_base = run_seg_td(
                root, compare_source=True, td_doc={"kept": 60, "total": 60, "reason": "compare_source"}
            )
            self.assertEqual(rc, 0)
            self.assertFalse(dev_base.exists())
            rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["frames"][0]["tone_draws"], {"kept": 60, "total": 60, "reason": "compare_source"})
            self.assertTrue(rep["frames"][0]["source_compares"]["tonemapped"]["byte_identical"])
            tpl = self._template(root)
            done = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub_cmp" / "m.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("unstripped/UI-contaminated tonemapped frame", done.stderr)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, dev_base = run_seg_td(
                root, compare_source=False, td_doc={"kept": 60, "total": 60, "reason": "all_draws_read_scene"}
            )
            self.assertNotEqual(rc, 0)
            self.assertTrue(dev_base.exists())
            rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertIn("unstripped tone pass detected", rep["error"])

        # 4. Manual framedump_replay_tone_max_draws=59 (kept=59/60):
        #    (4a) Normal capture MUST fail before pulling or deleting ANY device raw files;
        #    (4b) Explicit diagnostic capture (with tone_ui=1) marks diagnostic_tone_override=True and
        #         MUST be refused by release.py manifest;
        #    (4c) Even a simulated completed capture with framedump_replay_tone_max_draws=59 and kept=59/60
        #         (without tone_ui=1) MUST be refused by release.py manifest.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, bdir, removed = run_burst_td(
                root,
                td_by_frame={600: {"kept": 59, "total": 60}, 601: {"kept": 59, "total": 60}},
                extra_knobs=("framedump_replay_tone_max_draws=59",),
            )
            self.assertNotEqual(rc, 0)
            self.assertTrue(bdir.exists())
            self.assertEqual([c for c in removed if "_replay_" in c or str(bdir.name) in c], [])
            self.assertEqual(len(list(bdir.glob("*.raw"))), 16)
            rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertTrue(rep.get("diagnostic_tone_override"))
            self.assertIn("framedump_replay_tone_max_draws", rep["error"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, _, _ = run_burst_td(
                root,
                td_by_frame={600: {"kept": 59, "total": 60}, 601: {"kept": 59, "total": 60}},
                extra_knobs=("framedump_replay_tone_max_draws=59", "framedump_replay_tone_ui=1"),
            )
            self.assertEqual(rc, 0)
            rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertTrue(rep.get("diagnostic_tone_override"))
            tpl = self._template(root)
            done = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub_diag" / "m.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("framedump_replay_tone_ui", done.stderr)

            # Simulate a completed capture that only had framedump_replay_tone_max_draws=59 (no tone_ui, no diagnostic flag)
            for fname in ("capture_run.json", "capture_manifest.json"):
                (out / fname).unlink()
            sim_rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            sim_rep.pop("diagnostic_tone_override", None)
            sim_rep["extra_knobs"] = {"framedump_replay_tone_max_draws": "59"}
            for k in ("capture_run", "capture_manifest", "run_id"):
                sim_rep.pop(k, None)
            (out / "report.json").write_text(json.dumps(sim_rep), encoding="utf-8")
            done_sim = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub_cap" / "m.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(done_sim.returncode, 0)
            self.assertIn("framedump_replay_tone_max_draws", done_sim.stderr)

        # 5. Mixed tone_draws coverage in the same batch (frame 600 has 1/60, frame 601 missing tone_draws):
        #    (5a) Burst capture MUST fail BEFORE deleting ANY device raw files;
        #    (5b) Release manifest MUST reject mixed batches whether missing in replay.json or in report.json.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, bdir, removed = run_burst_td(
                root,
                td_by_frame={600: {"kept": 1, "total": 60}},  # frame 601 missing tone_draws!
            )
            self.assertNotEqual(rc, 0)
            self.assertTrue(bdir.exists())
            self.assertEqual([c for c in removed if "_replay_" in c or str(bdir.name) in c], [])
            self.assertEqual(len(list(bdir.glob("*.raw"))), 16)
            rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertIn("inconsistent tone_draws coverage", rep["error"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc, out, _, _ = run_burst_td(root, td_by_frame={600: {"kept": 1, "total": 60}, 601: {"kept": 1, "total": 60}})
            self.assertEqual(rc, 0)
            tpl = self._template(root)

            # 5b-i: Drop tone_draws from frame 601 in report.json only -> release MUST reject.
            rep_drop = json.loads((out / "report.json").read_text(encoding="utf-8"))
            rep_drop["frames"][1].pop("tone_draws", None)
            (out / "report.json").write_text(json.dumps(rep_drop), encoding="utf-8")
            done_rep_drop = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub_mix1" / "m.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(done_rep_drop.returncode, 0)
            self.assertIn("missing tone_draws", done_rep_drop.stderr)

            # 5b-ii: Drop tone_draws from frame 601 in BOTH replay.json and report.json (legacy layout) -> release MUST reject.
            for fname in ("capture_run.json", "capture_manifest.json"):
                (out / fname).unlink()
            for k in ("capture_run", "capture_manifest", "run_id"):
                rep_drop.pop(k, None)
            (out / "report.json").write_text(json.dumps(rep_drop), encoding="utf-8")
            m601_path = out / "burst" / "f0000000601.replay.json"
            m601 = json.loads(m601_path.read_text(encoding="utf-8"))
            m601.pop("tone_draws", None)
            m601_path.write_text(json.dumps(m601), encoding="utf-8")
            done_both_drop = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub_mix2" / "m.json"),
            ], capture_output=True, text=True)
            self.assertNotEqual(done_both_drop.returncode, 0)
            self.assertIn("missing tone_draws in batch", done_both_drop.stderr)

    def test_yh_resume_tone_draws_consistency(self):
        """Resume must cross-check accepted on-disk replay.json tone_draws against prior report.json."""
        import argparse
        import shlex
        import shutil
        import unittest.mock as mock
        import yh_replay

        def make_raw(ch, w, h):
            return {
                "lit_hdr": _make_top_bright_hdr,
                "depth": _make_top_near_depth,
                "tonemapped": _make_top_bright_tone,
                "motion_vectors": _make_top_dynamic_mv,
            }[ch](w, h)

        def run_seg(root, out, *, fnum, td_doc, resume=False, so_path=None):
            dev = root / "dev"
            dev.mkdir(exist_ok=True)
            state = {"base": None, "props": {}, "stopped": False, "popen_calls": 0, "seg_dir": None}

            def map_dev(p):
                return dev / p.lstrip("/")

            def populate_seg(sdir):
                sdir.mkdir(parents=True, exist_ok=True)
                state["seg_dir"] = sdir
                rfiles = []
                for h in (16, 32):
                    w = h * 2
                    for prefix, att, ch in (("", "0", "lit_hdr"), ("", "4", "depth"), ("v_", "0", "motion_vectors"), ("t_", "0", "tonemapped")):
                        name = f"f{fnum:010d}_replay_{prefix}a{att}_{w}x{h}.raw"
                        (sdir / name).write_bytes(make_raw(ch, w, h))
                        rfiles.append(name)
                m = {"frame": fnum, "fence_ok": True, "files": rfiles}
                if td_doc is not None:
                    m["tone_draws"] = td_doc
                (sdir / "replay.json").write_text(json.dumps(m), encoding="utf-8")
                (sdir / "summary.json").write_text(
                    json.dumps({"label": sdir.name, "first_frame": fnum, "last_frame": fnum, "captured": 1}),
                    encoding="utf-8",
                )

            def fake_adb(_serial, *cmd_args, binary=False, timeout=90):
                if cmd_args[:2] == ("exec-out", "screencap -p"):
                    return b"\x89PNG\r\n\x1a\n"
                if cmd_args[0] == "logcat":
                    return ""
                cmd = cmd_args[1]
                if cmd.startswith("getprop "):
                    return state["props"].get(cmd.split()[1], "")
                if cmd.startswith("pidof "):
                    return "" if state["stopped"] else "12345"
                if cmd.startswith("setprop "):
                    for part in cmd.split("&&"):
                        toks = shlex.split(part.strip())
                        state["props"][toks[1]] = toks[2] if len(toks) > 2 else ""
                        if toks[1] == "debug.knobs.framedump_dir" and state["props"][toks[1]]:
                            state["base"] = state["props"][toks[1]]
                        if toks[1] == "debug.knobs.framedump_go" and len(toks) > 2 and toks[2]:
                            populate_seg(map_dev(state["base"]) / toks[2])
                    return ""
                if cmd.startswith("su -c "):
                    inner = shlex.split(cmd)[2]
                    if inner.startswith("test ! -e "):
                        exists = map_dev(shlex.split(inner)[3]).exists()
                        if "&& echo absent" in inner:
                            return "" if exists else "absent"
                        if exists:
                            raise subprocess.CalledProcessError(1, ["adb", *cmd_args])
                        return ""
                    if inner.startswith("ls "):
                        mark_suf = "; echo __hgamey_done__$?"
                        has_mark = inner.endswith(mark_suf)
                        ls_cmd = inner[:-len(mark_suf)] if has_mark else inner
                        p = map_dev(shlex.split(ls_cmd)[1])
                        if not p.exists():
                            return "\n__hgamey_done__1" if has_mark else ""
                        out_ls = "\n".join(sorted(x.name for x in p.iterdir()))
                        return f"{out_ls}\n__hgamey_done__0" if has_mark else out_ls
                    if "&& sha256sum " in inner:
                        head, tail = inner.split("&& sha256sum ", 1)
                        dev_dir = map_dev(shlex.split(head)[1])
                        return "\n".join(
                            f"{hashlib.sha256((dev_dir / name).read_bytes()).hexdigest()}  {name}"
                            for name in shlex.split(tail)
                        )
                    if inner.startswith("rm -rf "):
                        shutil.rmtree(map_dev(shlex.split(inner)[2]), ignore_errors=True)
                        return ""
                    if inner.startswith("cat "):
                        p = map_dev(shlex.split(inner)[1])
                        return p.read_text(encoding="utf-8") if p.exists() else ""
                return ""

            def fake_pull(_serial, dev_dir, local, names, **_kwargs):
                for n in names:
                    shutil.copy2(map_dev(dev_dir) / n, local / n)

            class FakeProc:
                def __init__(self, ctrl_dir):
                    self._done = False
                    self.ctrl = Path(ctrl_dir)
                    state["popen_calls"] += 1
                def poll(self):
                    return 0 if self._done else None
                def send_signal(self, _sig):
                    self._done = True
                    state["stopped"] = True
                    self.ctrl.mkdir(parents=True, exist_ok=True)
                    (self.ctrl / "session-control.json").write_text(
                        json.dumps({"recovery": {"status": "reported_complete"}}), encoding="utf-8"
                    )
                def wait(self, timeout=None):
                    self._done = True
                    state["stopped"] = True
                    return 0

            args = argparse.Namespace(
                serial="FAKE", so=str(so_path) if so_path else None, scene="海特洛续采", sig=yh_replay.DEFAULT_SIG,
                heights=(16, 32), atts="0,4", ue5_chain=True, chain_mv="", chain_taa="", chain_tone="",
                knob=[], probe=False, compare_source=False, keep_presents=False, stay_title=True,
                enter_wait=0.0, enter_tap=(0.5, 0.9), ingame_wait=0.0, frames=1, burst=0,
                burst_motion="static", pre_walk=0, interval=0.0, walk=False, n=6, session_seconds=120,
                resume=str(out) if resume else None,
            )
            with (
                mock.patch.object(yh_replay, "adb", side_effect=fake_adb),
                mock.patch.object(yh_replay, "pull_files", side_effect=fake_pull),
                mock.patch.object(yh_replay.subprocess, "Popen", side_effect=lambda cmd, **kw: FakeProc(cmd[cmd.index("--out") + 1])),
                mock.patch.object(yh_replay.replay.ab, "pf_json", return_value=(0, {"phase": "ready"})),
                mock.patch.object(yh_replay.time, "sleep", return_value=None),
            ):
                rc = yh_replay.capture(args, out)
            return rc, state

        # 1. Normal resume: frame 910 (1/60) -> publish OK -> resume frame 911 (1/60) -> publish 2 frames OK.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            so_file = root / "layer.so"
            so_file.write_bytes(b"FAKE_SO_BYTES")
            out = root / "fedcba987654" / "yh_replay"
            out.mkdir(parents=True)
            rc1, _ = run_seg(root, out, fnum=910, td_doc={"kept": 1, "total": 60}, resume=False, so_path=so_file)
            self.assertEqual(rc1, 0)
            tpl = self._template(root)
            done1 = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub1" / "m.json"),
            ], capture_output=True, text=True)
            self.assertEqual(done1.returncode, 0, done1.stderr)

            rc2, st2 = run_seg(root, out, fnum=911, td_doc={"kept": 1, "total": 60}, resume=True, so_path=so_file)
            self.assertEqual(rc2, 0)
            self.assertEqual(st2["popen_calls"], 1)
            done2 = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub2" / "m.json"),
            ], capture_output=True, text=True)
            self.assertEqual(done2.returncode, 0, done2.stderr)
            m2 = json.loads((root / "pub2" / "m.json").read_text(encoding="utf-8"))
            self.assertEqual(len(m2["frames"]), 2)

        # 2. Tampered prior report.json count (2/60 vs disk 1/60): resume MUST fail before launching game
        #    and preserve prior report.json + capture_manifest.json byte-for-byte.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            so_file = root / "layer.so"
            so_file.write_bytes(b"FAKE_SO_BYTES")
            out = root / "fedcba987654" / "yh_replay"
            out.mkdir(parents=True)
            rc1, _ = run_seg(root, out, fnum=910, td_doc={"kept": 1, "total": 60}, resume=False, so_path=so_file)
            self.assertEqual(rc1, 0)
            rep_doc = json.loads((out / "report.json").read_text(encoding="utf-8"))
            rep_doc["frames"][0]["tone_draws"] = {"kept": 2, "total": 60}
            rep_doc["frames"][0]["replay"]["tone_draws"] = {"kept": 2, "total": 60}
            (out / "report.json").write_text(json.dumps(rep_doc), encoding="utf-8")
            prior_rep_bytes = (out / "report.json").read_bytes()
            prior_mf_bytes = (out / "capture_manifest.json").read_bytes()

            rc2, st2 = run_seg(root, out, fnum=911, td_doc={"kept": 1, "total": 60}, resume=True, so_path=so_file)
            self.assertNotEqual(rc2, 0)
            self.assertEqual(st2["popen_calls"], 0)
            self.assertEqual((out / "report.json").read_bytes(), prior_rep_bytes)
            self.assertEqual((out / "capture_manifest.json").read_bytes(), prior_mf_bytes)

        # 3. Prior report.json stripped both tone_draws fields while disk replay.json has 1/60, then resumed
        #    with a frame missing tone_draws: MUST fail before launching game and preserve prior files byte-for-byte.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            so_file = root / "layer.so"
            so_file.write_bytes(b"FAKE_SO_BYTES")
            out = root / "fedcba987654" / "yh_replay"
            out.mkdir(parents=True)
            rc1, _ = run_seg(root, out, fnum=910, td_doc={"kept": 1, "total": 60}, resume=False, so_path=so_file)
            self.assertEqual(rc1, 0)
            rep_doc = json.loads((out / "report.json").read_text(encoding="utf-8"))
            rep_doc["frames"][0].pop("tone_draws", None)
            rep_doc["frames"][0]["replay"].pop("tone_draws", None)
            (out / "report.json").write_text(json.dumps(rep_doc), encoding="utf-8")
            prior_rep_bytes = (out / "report.json").read_bytes()
            prior_mf_bytes = (out / "capture_manifest.json").read_bytes()

            rc2, st2 = run_seg(root, out, fnum=911, td_doc=None, resume=True, so_path=so_file)
            self.assertNotEqual(rc2, 0)
            self.assertEqual(st2["popen_calls"], 0)
            self.assertEqual((out / "report.json").read_bytes(), prior_rep_bytes)
            self.assertEqual((out / "capture_manifest.json").read_bytes(), prior_mf_bytes)

        # 4. Intact prior frame (1/60) resumed with new frame missing tone_draws: MUST fail, preserve all 8 new
        #    device raw files, and keep prior report.json + capture_manifest.json byte-for-byte intact.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            so_file = root / "layer.so"
            so_file.write_bytes(b"FAKE_SO_BYTES")
            out = root / "fedcba987654" / "yh_replay"
            out.mkdir(parents=True)
            rc1, _ = run_seg(root, out, fnum=910, td_doc={"kept": 1, "total": 60}, resume=False, so_path=so_file)
            self.assertEqual(rc1, 0)
            prior_rep_bytes = (out / "report.json").read_bytes()
            prior_mf_bytes = (out / "capture_manifest.json").read_bytes()

            rc2, st2 = run_seg(root, out, fnum=911, td_doc=None, resume=True, so_path=so_file)
            self.assertNotEqual(rc2, 0)
            self.assertIsNotNone(st2["seg_dir"])
            self.assertTrue(st2["seg_dir"].exists())
            self.assertEqual(len(list(st2["seg_dir"].glob("*.raw"))), 8)
            self.assertEqual((out / "report.json").read_bytes(), prior_rep_bytes)
            self.assertEqual((out / "capture_manifest.json").read_bytes(), prior_mf_bytes)

        # 5. Legacy run (no tone_draws) whose prior report.json dropped frames=[]: resume MUST fail before
        #    launching game so the intact prior frame 910 remains publishable and untouched.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            so_file = root / "layer.so"
            so_file.write_bytes(b"FAKE_SO_BYTES")
            out = root / "fedcba987654" / "yh_replay"
            out.mkdir(parents=True)
            rc1, _ = run_seg(root, out, fnum=910, td_doc=None, resume=False, so_path=so_file)
            self.assertEqual(rc1, 0)
            rep_doc = json.loads((out / "report.json").read_text(encoding="utf-8"))
            rep_doc["frames"] = []
            (out / "report.json").write_text(json.dumps(rep_doc), encoding="utf-8")
            prior_rep_bytes = (out / "report.json").read_bytes()
            prior_mf_bytes = (out / "capture_manifest.json").read_bytes()

            tpl = self._template(root)
            done_pre = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub_pre" / "m.json"),
            ], capture_output=True, text=True)
            self.assertEqual(done_pre.returncode, 0, done_pre.stderr)

            rc2, st2 = run_seg(root, out, fnum=911, td_doc=None, resume=True, so_path=so_file)
            self.assertNotEqual(rc2, 0)
            self.assertEqual(st2["popen_calls"], 0)
            self.assertEqual((out / "report.json").read_bytes(), prior_rep_bytes)
            self.assertEqual((out / "capture_manifest.json").read_bytes(), prior_mf_bytes)
            done_post = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub_post" / "m.json"),
            ], capture_output=True, text=True)
            self.assertEqual(done_post.returncode, 0, done_post.stderr)
            self.assertEqual(len(json.loads((root / "pub_post" / "m.json").read_text(encoding="utf-8"))["frames"]), 1)

        # 6. Legacy run control (no tone_draws) with intact prior report.json: resume succeeds and publishes 2 frames.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            so_file = root / "layer.so"
            so_file.write_bytes(b"FAKE_SO_BYTES")
            out = root / "fedcba987654" / "yh_replay"
            out.mkdir(parents=True)
            rc1, _ = run_seg(root, out, fnum=910, td_doc=None, resume=False, so_path=so_file)
            self.assertEqual(rc1, 0)
            rc2, st2 = run_seg(root, out, fnum=911, td_doc=None, resume=True, so_path=so_file)
            self.assertEqual(rc2, 0)
            self.assertEqual(st2["popen_calls"], 1)
            tpl = self._template(root)
            done2 = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(out.parent), "--out", str(root / "pub_leg2" / "m.json"),
            ], capture_output=True, text=True)
            self.assertEqual(done2.returncode, 0, done2.stderr)
            self.assertEqual(len(json.loads((root / "pub_leg2" / "m.json").read_text(encoding="utf-8"))["frames"]), 2)

    def test_yh_7channel_3pass_deferred_and_compare_source(self):
        """3-pass explicit deferred UE5 chain (--chain-decal/--chain-light + --atts 0,1,2,3,4):
        verifies 7-channel capture, --compare-source with explicit --heights 720, and release manifest encodings."""
        import argparse
        from array import array
        import re
        import shlex
        import shutil
        from unittest.mock import patch
        import yh_replay

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job = root / "abcdef012345"
            out = job / "yh_replay"
            out.mkdir(parents=True)
            dev_root = root / "dev"
            dev_root.mkdir()
            state = {"set_history": [], "props": {}}
            fnum = 420

            def mk_normal10(w, h):
                words = array("I")
                for y in range(h):
                    for x in range(w):
                        r = (x * 1023) // max(1, w - 1)
                        g = (y * 1023) // max(1, h - 1)
                        b = 768
                        words.append((1 << 30) | (b << 20) | (g << 10) | r)
                return words.tobytes()

            def make_7ch_files(seg_dir, heights, *, include_src=False):
                seg_dir.mkdir(parents=True, exist_ok=True)
                files = []
                for h in heights:
                    w = h * 2
                    payloads = {
                        f"f{fnum:010d}_replay_a0_{w}x{h}.raw": _make_top_bright_hdr(w, h),
                        f"f{fnum:010d}_replay_a1_{w}x{h}.raw": mk_normal10(w, h),
                        f"f{fnum:010d}_replay_a2_{w}x{h}.raw": _make_top_bright_tone(w, h),
                        f"f{fnum:010d}_replay_a3_{w}x{h}.raw": _make_top_bright_tone(w, h),
                        f"f{fnum:010d}_replay_a4_{w}x{h}.raw": _make_top_near_depth(w, h),
                        f"f{fnum:010d}_replay_v_a0_{w}x{h}.raw": _make_top_dynamic_mv(w, h),
                        f"f{fnum:010d}_replay_t_a0_{w}x{h}.raw": _make_top_bright_tone(w, h),
                    }
                    if include_src:
                        payloads.update({
                            f"f{fnum:010d}_replay_s_a0_{w}x{h}.raw": payloads[f"f{fnum:010d}_replay_a0_{w}x{h}.raw"],
                            f"f{fnum:010d}_replay_s_a1_{w}x{h}.raw": payloads[f"f{fnum:010d}_replay_a1_{w}x{h}.raw"],
                            f"f{fnum:010d}_replay_s_a2_{w}x{h}.raw": payloads[f"f{fnum:010d}_replay_a2_{w}x{h}.raw"],
                            f"f{fnum:010d}_replay_s_a3_{w}x{h}.raw": payloads[f"f{fnum:010d}_replay_a3_{w}x{h}.raw"],
                            f"f{fnum:010d}_replay_s_a4_{w}x{h}.raw": payloads[f"f{fnum:010d}_replay_a4_{w}x{h}.raw"],
                            f"f{fnum:010d}_replay_V_a0_{w}x{h}.raw": payloads[f"f{fnum:010d}_replay_v_a0_{w}x{h}.raw"],
                            f"f{fnum:010d}_replay_T_a0_{w}x{h}.raw": payloads[f"f{fnum:010d}_replay_t_a0_{w}x{h}.raw"],
                        })
                    for fn, data in payloads.items():
                        (seg_dir / fn).write_bytes(data)
                        files.append(fn)
                (seg_dir / "replay.json").write_text(json.dumps({
                    "frame": fnum, "fence_ok": True, "present_ns": 1000000000, "interval_ns": 16666667,
                    "files": sorted(files), "tone_draws": {"kept": 1, "total": 1},
                }), encoding="utf-8")
                (seg_dir / "summary.json").write_text(json.dumps({"label": seg_dir.name, "err": ""}), encoding="utf-8")
                (seg_dir / "index.csv").write_text(f"frame,present_ns,interval_ns\n{fnum},1000000000,16666667\n", encoding="utf-8")

            def run_case(case_out, heights, *, compare_source=False):
                dev_case = dev_root / ("cmp" if compare_source else "multi")
                dev_case.mkdir(parents=True, exist_ok=True)
                state["set_history"].clear()

                def map_dev(dev_path):
                    return dev_case / dev_path.lstrip("/")

                def fake_adb(_serial, *cmd_args, binary=False, timeout=90):
                    if cmd_args[:2] == ("exec-out", "screencap -p"):
                        return b"\x89PNG\r\n\x1a\n"
                    if cmd_args[0] == "logcat":
                        return ""
                    cmd = cmd_args[1]
                    if cmd.startswith("getprop "):
                        return state["props"].get(cmd.split()[1], "")
                    if cmd.startswith("pidof "):
                        return "" if state.get("stopped") else "54321"
                    if cmd.startswith("setprop "):
                        for part in cmd.split("&&"):
                            toks = shlex.split(part.strip())
                            val = toks[2] if len(toks) > 2 else ""
                            state["props"][toks[1]] = val
                            state["set_history"].append((toks[1], val))
                            if toks[1] == "debug.knobs.framedump_go" and val:
                                base = state["props"]["debug.knobs.framedump_dir"]
                                eff_h = [int(x) for x in state["props"]["debug.knobs.framedump_replay_heights"].split(",")]
                                make_7ch_files(map_dev(base) / val, eff_h, include_src=compare_source)
                        return ""
                    inner = shlex.split(cmd)[2] if cmd.startswith("su -c ") else cmd
                    if inner.startswith("test ! -e "):
                        exists = map_dev(shlex.split(inner)[3]).exists()
                        if "&& echo absent" in inner:
                            return "" if exists else "absent"
                        if exists:
                            raise subprocess.CalledProcessError(1, ["adb", *cmd_args])
                        return ""
                    if inner.startswith("test -e "):
                        return "yes" if map_dev(shlex.split(inner)[2]).exists() else ""
                    if inner.startswith("ls "):
                        mark_suf = "; echo __hgamey_done__$?"
                        has_mark = inner.endswith(mark_suf)
                        ls_cmd = inner[:-len(mark_suf)] if has_mark else inner
                        p = map_dev(shlex.split(ls_cmd)[1])
                        if not p.exists():
                            if has_mark:
                                return "\n__hgamey_done__1"
                            if "|| true" in inner:
                                return ""
                            raise subprocess.CalledProcessError(1, ["adb", *cmd_args])
                        out_ls = "\n".join(sorted(x.name for x in p.iterdir()))
                        return f"{out_ls}\n__hgamey_done__0" if has_mark else out_ls
                    if "&& sha256sum " in inner:
                        head, tail = inner.split("&& sha256sum ", 1)
                        dev_dir = map_dev(shlex.split(head)[1])
                        return "\n".join(
                            f"{hashlib.sha256((dev_dir / name).read_bytes()).hexdigest()}  {name}"
                            for name in shlex.split(tail)
                        )
                    if inner.startswith("rm -rf "):
                        shutil.rmtree(map_dev(shlex.split(inner)[2]), ignore_errors=True)
                        return ""
                    if inner.startswith("cat "):
                        p = map_dev(shlex.split(inner)[1])
                        return p.read_text(encoding="utf-8") if p.exists() else ""
                    return ""

                class FakeProc:
                    def __init__(self, ctrl_dir):
                        self._done = False
                        self.ctrl = Path(ctrl_dir)
                    def poll(self):
                        return 0 if self._done else None
                    def send_signal(self, _sig):
                        self._done = True
                        state["stopped"] = True
                        self.ctrl.mkdir(parents=True, exist_ok=True)
                        (self.ctrl / "session-control.json").write_text(
                            json.dumps({"recovery": {"status": "reported_complete"}}), encoding="utf-8"
                        )
                    def wait(self, timeout=None):
                        self._done = True
                        state["stopped"] = True
                        return 0

                def fake_pull(_s, src, dst, names):
                    Path(dst).mkdir(parents=True, exist_ok=True)
                    src_dir = map_dev(src)
                    for n in names:
                        shutil.copy2(src_dir / n, Path(dst) / n)
                    return []

                state["stopped"] = False

                ns = argparse.Namespace(
                    serial="TESTSER", so=None, scene="序章大道", sig="d300b134",
                    heights=heights, atts="0,1,2,3,4", ue5_chain=True,
                    chain_decal="ff229b60", chain_light="0bf22f90",
                    chain_mv="", chain_taa="", chain_tone="",
                    knob=[], probe=False, compare_source=compare_source,
                    keep_presents=False, stay_title=True, enter_wait=0, enter_tap=(0.5, 0.9),
                    ingame_wait=0, frames=1, burst=0, burst_motion="pan", pre_walk=0,
                    interval=0, walk=False, n=4, session_seconds=60,
                    out=str(case_out), run_dir=None, resume=None,
                )
                with (
                    patch.object(yh_replay, "adb", side_effect=fake_adb),
                    patch.object(yh_replay.adb_root, "root_shell_arg", side_effect=lambda _s, cmd: cmd),
                    patch.object(yh_replay, "pull_files", side_effect=fake_pull),
                    patch.object(yh_replay.subprocess, "Popen", side_effect=lambda cmd, **kw: FakeProc(cmd[cmd.index("--out") + 1])),
                    patch.object(yh_replay.replay.ab, "pf_json", return_value=(0, {"phase": "ready"})),
                    patch.object(yh_replay.time, "sleep", return_value=None),
                ):
                    rc = yh_replay.capture(ns, case_out)
                return rc, json.loads((case_out / "report.json").read_text(encoding="utf-8"))

            # 1. Compare-source with explicit single --heights must honor it and verify all 7 channels
            cmp_out = root / "cmp_out"
            cmp_out.mkdir()
            rc_cmp, rep_cmp = run_case(cmp_out, (16,), compare_source=True)
            self.assertEqual(rc_cmp, 0)
            self.assertEqual(rep_cmp["heights"], [16])
            self.assertEqual(sorted(rep_cmp["frames"][0]["source_compares"].keys()),
                             ["albedo", "depth", "lit_hdr", "material", "motion_vectors", "normal", "tonemapped"])
            self.assertTrue(all(v["byte_identical"] for v in rep_cmp["frames"][0]["source_compares"].values()))
            self.assertIn(("debug.knobs.framedump_replay_decal", "ff229b60"), state["set_history"])
            self.assertIn(("debug.knobs.framedump_replay_light", "0bf22f90"), state["set_history"])

            # 2. Multi-tier 7-channel capture + release.py manifest generation
            rc_m, rep_m = run_case(out, (16, 32), compare_source=False)
            self.assertEqual(rc_m, 0)
            self.assertEqual(rep_m["chain"]["decal"], "ff229b60")
            self.assertEqual(rep_m["chain"]["light"], "0bf22f90")
            tpl = self._template(root)
            mf_path = root / "pub7" / "dataset-manifest.json"
            done = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job), "--out", str(mf_path),
            ], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            doc = json.loads(mf_path.read_text(encoding="utf-8"))
            self.assertEqual(len(doc["frames"]), 1)
            t32 = doc["frames"][0]["tiers"]["64x32"]
            self.assertEqual(set(t32.keys()), {"tonemapped", "lit_hdr", "depth", "motion_vectors", "normal", "material", "albedo"})
            self.assertEqual(t32["normal"]["format"], "A2B10G10R10_UNORM_PACK32(64)")
            self.assertIn("UE5 GBufferA", t32["normal"]["encoding"])
            self.assertIn("UE5 GBufferB", t32["material"]["encoding"])
            self.assertIn("UE5 GBufferC", t32["albedo"]["encoding"])

    def test_ue5_9ch_chain_ui_and_top_first_ui_layer_qc(self):
        """--chain-ui emits u0(ui) + h0(ui_layer) and release_manifest checks top_first ui_layer without Y-flip."""
        import yh_replay
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = root / "deadbeef9012"
            seg = job / "yh_replay" / "seg_1"
            seg.mkdir(parents=True)
            tiers = [(32, 16), (64, 32)]
            fnum = 700
            rfiles, digests = [], {}
            for w, h in tiers:
                # Top-bright vs bottom-dark tonemapped (top_first) so a wrong Y-flip immediately breaks recomposition!
                tm = bytearray(w * h * 4)
                ui = bytearray(w * h * 4)
                lay = bytearray(w * h * 4)
                for y in range(h):
                    bg = 220 if y < h // 2 else 20
                    for x in range(w):
                        o = (y * w + x) * 4
                        tm[o:o + 4] = bytes([bg, bg, bg, 0])
                        if y < h // 2:
                            # 50% translucent UI overlay on top half: premul=(40,50,60), alpha=128
                            a = 128
                            lay[o:o + 4] = bytes([40, 50, 60, a])
                            ui[o:o + 4] = bytes([
                                40 + (bg * (255 - a) + 127) // 255,
                                50 + (bg * (255 - a) + 127) // 255,
                                60 + (bg * (255 - a) + 127) // 255,
                                255,
                            ])
                        else:
                            lay[o:o + 4] = bytes([0, 0, 0, 0])
                            ui[o:o + 4] = bytes([bg, bg, bg, 255])
                payloads = {
                    f"f{fnum:010d}_replay_a0_{w}x{h}.raw": _make_top_bright_hdr(w, h),
                    f"f{fnum:010d}_replay_a1_{w}x{h}.raw": _make_top_bright_hdr(w, h),
                    f"f{fnum:010d}_replay_a2_{w}x{h}.raw": bytes(tm),
                    f"f{fnum:010d}_replay_a3_{w}x{h}.raw": bytes(tm),
                    f"f{fnum:010d}_replay_a4_{w}x{h}.raw": _make_top_near_depth(w, h),
                    f"f{fnum:010d}_replay_v_a0_{w}x{h}.raw": b"\x00" * (w * h * 4),
                    f"f{fnum:010d}_replay_t_a0_{w}x{h}.raw": bytes(tm),
                    f"f{fnum:010d}_replay_u_a0_{w}x{h}.raw": bytes(ui),
                    f"f{fnum:010d}_replay_h_a0_{w}x{h}.raw": bytes(lay),
                }
                for fn, data in payloads.items():
                    (seg / fn).write_bytes(data)
                    rfiles.append(fn)
                    digests[fn] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                    # Verify yh_replay.check_raw accepts both ui and ui_layer cleanly
                    if "_u_a0_" in fn:
                        yh_replay.check_raw(seg / fn, w, h, channel="ui")
                    elif "_h_a0_" in fn:
                        yh_replay.check_raw(seg / fn, w, h, channel="ui_layer")
            rdoc = {
                "frame": fnum,
                "fence_ok": True,
                "files": rfiles,
                "ui_matte": {
                    f"f{fnum:010d}_replay_h_a0_{w}x{h}.raw": {"translucent": w * h // 2, "white_clipped": 0, "from_ui": 0, "fitted": 0}
                    for w, h in tiers
                },
            }
            (seg / "replay.json").write_text(json.dumps(rdoc), encoding="utf-8")
            report = {
                "package": "com.hottagames.yh.laohu",
                "sig": "d300b134e0a16b0f",
                "pass_signature": "d300b134e0a16b0f",
                "samples": 1,
                "row_order": "top_first",
                "attachment_roles": {
                    "0": "lit_hdr", "1": "normal", "2": "material", "3": "albedo", "4": "depth",
                    "v0": "motion_vectors", "t0": "tonemapped", "u0": "ui", "h0": "ui_layer",
                },
                "channel_formats": dict(yh_replay.YH_CHANNEL_FORMATS),
                "height_tiers": [16, 32],
                "heights": [16, 32],
                "atts": "0,1,2,3,4",
                "scene": "通衢越巷9通道",
                "restored": True,
                "frames": [{"segment": "seg_1", "frame": fnum, "files": digests}],
            }
            (job / "yh_replay" / "report.json").write_text(json.dumps(report), encoding="utf-8")
            tpl = self._template(root)
            mf_path = root / "pub9" / "dataset-manifest.json"
            done = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job), "--keep-composited-ui", "--out", str(mf_path),
            ], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            doc = json.loads(mf_path.read_text(encoding="utf-8"))
            t32 = doc["frames"][0]["tiers"]["64x32"]
            self.assertEqual(
                set(t32.keys()),
                {"tonemapped", "lit_hdr", "depth", "motion_vectors", "normal", "material", "albedo", "ui", "ui_layer"},
            )
            self.assertEqual(t32["ui_layer"]["row_order"], "top_first")
            qc_ui = doc["frames"][0]["qc"]["ui_layer"]["64x32"]
            self.assertEqual(qc_ui["translucent_max_diff"], 0)
            self.assertEqual(qc_ui["max_diff"], 0)
            self.assertEqual(qc_ui["no_ui_differs"], 0)
            self.assertEqual(qc_ui["exact"], 64 * 32)
            self.assertEqual(qc_ui["fitted"], 0)
            self.assertTrue(doc["frames"][0]["qc"]["keep"])
            self.assertEqual(doc["frames"][0]["qc"]["reasons"], [])
            self.assertIn("ui_layer", doc)

            # Verify --dedupe and --exclude do not KeyError on non-beauty ui_layer frames
            done_dd = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job), "--keep-composited-ui",
                "--dedupe", "1.0", "--out", str(root / "pub9_dd" / "dataset-manifest.json"),
            ], capture_output=True, text=True)
            self.assertEqual(done_dd.returncode, 0, done_dd.stderr)

            excl_path = root / "exclude.json"
            excl_path.write_text(json.dumps({f"{job.name}:{fnum}": "smoke_exclude"}), encoding="utf-8")
            mf_ex = root / "pub9_ex" / "dataset-manifest.json"
            done_ex = subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job), "--keep-composited-ui",
                "--exclude", str(excl_path), "--include-rejected", "--out", str(mf_ex),
            ], capture_output=True, text=True)
            self.assertEqual(done_ex.returncode, 0, done_ex.stderr)
            doc_ex = json.loads(mf_ex.read_text(encoding="utf-8"))
            self.assertFalse(doc_ex["frames"][0]["qc"]["keep"])
            self.assertIn("excluded: smoke_exclude", doc_ex["frames"][0]["qc"]["reasons"])

    def test_yh_replay_chain_pretone_metadata_and_validation(self):
        import yh_replay
        self.assertIn("framedump_replay_pretone", yh_replay.MANAGED_KNOBS)
        d = yh_replay._chain_dict("013c2ea7", "be844f30", "58dd0f15", "ff229b60", "0bf22f90", "6634766f", "a830d7da")
        self.assertEqual(d["pretone"], "a830d7da")
        d_no = yh_replay._chain_dict("013c2ea7", "be844f30", "2a13d474")
        self.assertNotIn("pretone", d_no)
        # CLI requires --chain-tone when --chain-pretone is set
        done = subprocess.run([
            sys.executable, str(HERE / "yh_replay.py"),
            "FAKE", "--scene", "s", "--out", "/tmp/unused_pretone_test",
            "--chain-pretone", "a830d7da",
        ], capture_output=True, text=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("--chain-pretone requires --chain-tone", done.stderr + done.stdout)

    def test_bgra8_tonemapped_decode_display_and_compact(self):
        import export_compact
        import read_frame
        import release_images

        w, h = 4, 2
        # BGRA raw bytes: pixel (0,0) has B=10, G=20, R=200, A=255 -> RGB=(200, 20, 10)
        bgra = np.zeros((h, w, 4), dtype=np.uint8)
        bgra[..., 3] = 255
        bgra[0, 0] = [10, 20, 200, 255]
        bgra[1, 3] = [30, 40, 210, 255]
        raw_bytes = bgra.tobytes()

        item_top = {"size": [w, h], "format": "B8G8R8A8_SRGB(50)", "row_order": "top_first"}
        rgb_top = read_frame.decode("tonemapped", item_top, raw_bytes)
        self.assertEqual(tuple(rgb_top[0, 0]), (200, 20, 10))
        self.assertEqual(tuple(rgb_top[1, 3]), (210, 40, 30))

        item_bot = {"size": [w, h], "format": "B8G8R8A8_UNORM(44)", "row_order": "bottom_first"}
        rgb_bot = read_frame.decode("tonemapped", item_bot, raw_bytes)
        self.assertEqual(tuple(rgb_bot[1, 0]), (200, 20, 10))
        self.assertEqual(tuple(rgb_bot[0, 3]), (210, 40, 30))

        # release_images.display swaps B<->R for raw BGRA and keeps compact RGB intact
        tiers = {"4x2": {"tonemapped": item_top}}
        disp_raw = release_images.display(tiers, lambda t, c: raw_bytes)["4x2"]["tonemapped"]
        self.assertEqual(disp_raw.getpixel((0, 0)), (200, 20, 10))
        disp_arr = release_images.display(tiers, lambda t, c: rgb_top)["4x2"]["tonemapped"]
        self.assertEqual(disp_arr.getpixel((0, 0)), (200, 20, 10))

        # export_compact._rgba8_with_meta and export_file() full roundtrip (const-255, const-0, bottom_first, varying alpha)
        px, (fmt, _), const_a = export_compact._rgba8_with_meta("tonemapped", item_top, raw_bytes)
        self.assertEqual(fmt, "PNG 8 位 RGB")
        self.assertEqual(const_a, 255)
        self.assertTrue(np.array_equal(px, rgb_top))

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            item_top_file = {**item_top, "file": "4x2/tonemapped.raw"}
            res_top = export_compact.export_file("tonemapped", item_top_file, raw_bytes, out_dir)
            self.assertEqual(res_top["format"], "PNG 8 位 RGB")
            back_top = read_frame.read_file("tonemapped", res_top, out_dir / res_top["file"])
            self.assertTrue(np.array_equal(back_top, rgb_top))

            bgra_a0 = bgra.copy()
            bgra_a0[..., 3] = 0
            item_bot_a0 = {"file": "4x2/tonemapped_bot.raw", "size": [w, h], "format": "B8G8R8A8_UNORM(44)", "row_order": "bottom_first"}
            res_bot = export_compact.export_file("tonemapped", item_bot_a0, bgra_a0.tobytes(), out_dir)
            self.assertEqual(res_bot["format"], "PNG 8 位 RGB")
            self.assertEqual(res_bot["alpha_omitted_constant"], 0)
            back_bot = read_frame.read_file("tonemapped", res_bot, out_dir / res_bot["file"])
            self.assertTrue(np.array_equal(back_bot, rgb_bot))

            bgra_var = bgra.copy()
            bgra_var[0, 0, 3] = 128
            item_var = {**item_top, "file": "4x2/tonemapped_var.raw"}
            res_var = export_compact.export_file("tonemapped", item_var, bgra_var.tobytes(), out_dir)
            self.assertEqual(res_var["format"], "PNG 8 位 RGB")
            self.assertEqual(res_var["alpha_sidecar"], "4x2/tonemapped_var_alpha.png")
            back_var = read_frame.read_file("tonemapped", res_var, out_dir / res_var["file"])
            self.assertTrue(np.array_equal(back_var, rgb_top))

    def test_yh_replay_pre_tap_tone_format_and_rotate_validation(self):
        import yh_replay

        self.assertEqual(
            yh_replay._parse_pre_taps(["0.878,0.067:4.5", "0.5,0.5"]),
            [(0.878, 0.067, 4.5), (0.5, 0.5, 2.0)],
        )
        for bad in ("0.5", "1.2,0.5:1.0", "0.5,0.5:-1", "0.5,0.5:99"):
            with self.assertRaises(ValueError):
                yh_replay._parse_pre_taps([bad])
        self.assertTrue(yh_replay.TONE_FORMAT_RE.fullmatch("B8G8R8A8_SRGB(50)"))
        self.assertFalse(yh_replay.TONE_FORMAT_RE.fullmatch("BOGUS_FMT(99)"))

        # Invalid --tone-format rejected at CLI parse time
        done = subprocess.run([
            sys.executable, str(HERE / "yh_replay.py"),
            "FAKE", "--scene", "s", "--out", "/tmp/unused_tonefmt_test",
            "--tone-format", "BOGUS_FMT(99)",
        ], capture_output=True, text=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("invalid --tone-format", done.stderr + done.stdout)

        # --help lists --tone-format, --lit-format, --pre-tap, and rotate burst motion
        hlp = subprocess.run([sys.executable, str(HERE / "yh_replay.py"), "--help"], capture_output=True, text=True)
        self.assertEqual(hlp.returncode, 0)
        self.assertIn("--tone-format", hlp.stdout)
        self.assertIn("--lit-format", hlp.stdout)
        self.assertIn("--pre-tap", hlp.stdout)
        self.assertIn("rotate", hlp.stdout)

    def test_rgba16f_lit_hdr_full_pipeline_and_yh_replay(self):
        import export_compact
        import read_frame
        import release_images
        import release_manifest as rm
        import yh_replay
        from unittest import mock

        w, h = 4, 2
        rgba16 = np.zeros((h, w, 4), dtype="<f2")
        rgba16[0, 0] = [1.0, 2.0, 0.5, 1.0]
        rgba16[0, 1] = [0.25, 0.75, 4.0, 1.0]
        rgba16[1, 0] = [0.0, 1.5, 0.125, 1.0]
        rgba16[1, 3] = [3.0, 0.5, 2.0, 1.0]
        raw_bytes = rgba16.tobytes()
        expected_top = rgba16[..., :3].astype(np.float32)
        expected_bot = expected_top[::-1].copy()

        item_top = {"size": [w, h], "format": "R16G16B16A16_SFLOAT(97)", "row_order": "top_first"}
        item_bot = {"size": [w, h], "format": "R16G16B16A16_SFLOAT(97)", "row_order": "bottom_first"}
        self.assertTrue(np.array_equal(read_frame.decode("lit_hdr", item_top, raw_bytes), expected_top))
        self.assertTrue(np.array_equal(read_frame.decode("lit_hdr", item_bot, raw_bytes), expected_bot))
        self.assertTrue(np.array_equal(read_frame.decode("right_lit_hdr", item_top, raw_bytes), expected_top))

        # release_images.display matches tonemap_png on decoded RGB
        tiers = {"4x2": {"lit_hdr": item_top}}
        disp_raw = release_images.display(tiers, lambda t, c: raw_bytes)["4x2"]["lit_hdr"]
        disp_arr = release_images.display(tiers, lambda t, c: expected_top)["4x2"]["lit_hdr"]
        self.assertTrue(np.array_equal(np.asarray(disp_raw), np.asarray(disp_arr)))

        # export_compact.lit_hdr yields half EXR channels bit-identical to float16 RGB
        chans, dtype, (fmt_desc, meaning) = export_compact.lit_hdr(item_top, raw_bytes)
        self.assertEqual(dtype, np.float16)
        self.assertIn("half", fmt_desc)
        self.assertIn("R16G16B16A16_SFLOAT", meaning)
        self.assertTrue(np.array_equal(chans["R"], expected_top[..., 0]))
        self.assertTrue(np.array_equal(chans["G"], expected_top[..., 1]))
        self.assertTrue(np.array_equal(chans["B"], expected_top[..., 2]))

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            raw_path = td_path / "f0000000001_replay_a0_4x2.raw"
            raw_path.write_bytes(raw_bytes)

            # read_frame._native_view handles raw R16G16B16A16_SFLOAT cleanly
            nv = read_frame._native_view("lit_hdr", {**item_top, "file": raw_path.name}, raw_path)
            self.assertEqual(nv.shape, (h, w, 3))
            self.assertEqual(nv.dtype, np.uint8)
            self.assertTrue(np.array_equal(nv, np.asarray(disp_raw)))

            # yh_replay check_raw (numpy + pure-Python fallback), preview_grid, _channel_bpp
            self.assertEqual(yh_replay._channel_bpp("lit_hdr", "R16G16B16A16_SFLOAT(97)"), 8)
            self.assertEqual(yh_replay._channel_bpp("lit_hdr", "B10G11R11_UFLOAT_PACK32(122)"), 4)
            self.assertEqual(yh_replay._channel_bpp("albedo", "R8G8B8A8_SRGB(43)"), 4)
            yh_replay.check_raw(raw_path, w, h, channel="lit_hdr", fmt="R16G16B16A16_SFLOAT(97)")
            with mock.patch.dict(sys.modules, {"numpy": None}):
                yh_replay.check_raw(raw_path, w, h, channel="lit_hdr", fmt="R16G16B16A16_SFLOAT(97)")
            grid = yh_replay.preview_grid(raw_path, w, h, channel="lit_hdr", fmt="R16G16B16A16_SFLOAT(97)")
            self.assertEqual(len(grid), 128 * 58 * 3)
            self.assertGreater(max(grid), min(grid))

            # Non-finite rejection (numpy and pure-Python fallback)
            bad_f16 = rgba16.copy()
            bad_f16[0, 0, 0] = np.float16("nan")
            bad_path = td_path / "bad_nan.raw"
            bad_path.write_bytes(bad_f16.tobytes())
            with self.assertRaisesRegex(ValueError, "nonfinite R16G16B16A16_SFLOAT"):
                yh_replay.check_raw(bad_path, w, h, channel="lit_hdr", fmt="R16G16B16A16_SFLOAT(97)")
            with mock.patch.dict(sys.modules, {"numpy": None}):
                with self.assertRaisesRegex(ValueError, "nonfinite R16G16B16A16_SFLOAT"):
                    yh_replay.check_raw(bad_path, w, h, channel="lit_hdr", fmt="R16G16B16A16_SFLOAT(97)")

            # release_manifest.inventory accepts 8-bpp R16G16B16A16_SFLOAT lit_hdr & dedupe decodes it
            replay_json = td_path / "f0000000001_replay.json"
            replay_data = {"frame": 1, "files": [raw_path.name]}
            replay_json.write_text(json.dumps(replay_data), encoding="utf-8")
            tiers_inv, _ = rm.inventory(
                td_path,
                replay_json,
                replay_data,
                ["lit_hdr"],
                [h],
                False,
                None,
                job_id="job1",
                roles={"0": "lit_hdr"},
                top_first=True,
                channel_formats={"lit_hdr": "R16G16B16A16_SFLOAT(97)"},
                package=rm.YH_PACKAGE,
            )
            self.assertEqual(tiers_inv["4x2"]["lit_hdr"]["bytes"], w * h * 8)
            self.assertEqual(tiers_inv["4x2"]["lit_hdr"]["format"], "R16G16B16A16_SFLOAT(97)")
            f1 = {"job": "job1", "frame": 1, "tiers": tiers_inv}
            f2 = {"job": "job1", "frame": 2, "tiers": tiers_inv}
            dropped = rm.near_duplicates([f1, f2], {"job1": td_path}, threshold=1.0)
            self.assertIn(("job1", 2), dropped)

        # Invalid --lit-format rejected at CLI parse time
        done = subprocess.run([
            sys.executable, str(HERE / "yh_replay.py"),
            "FAKE", "--scene", "s", "--out", "/tmp/unused_litfmt_test",
            "--lit-format", "BOGUS_LIT(99)",
        ], capture_output=True, text=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("invalid --lit-format", done.stderr + done.stdout)

    def test_ue5_stereo_cam_delta_full_pipeline_and_yh_replay(self):
        import export_compact
        import read_frame
        import release_images
        import release_manifest as rm
        import yh_replay

        # 1. _validate_cam_delta & CLI validation
        self.assertEqual(yh_replay._validate_cam_delta("0.15, 0, 0, 0, 0, pair"), "0.15,0,0,0,0,pair")
        self.assertEqual(yh_replay._validate_cam_delta("0,0,0,3,0,replace"), "0,0,0,3,0,replace")
        self.assertEqual(yh_replay._validate_cam_delta(""), "")
        for bad in ("0,0,0,0,0,pair", "nan,0,0,0,0,pair", "0.15,bogus", "0.15,pair,replace", "1,2,3,4,5,6"):
            with self.assertRaises(ValueError):
                yh_replay._validate_cam_delta(bad)
        done = subprocess.run([
            sys.executable, str(HERE / "yh_replay.py"),
            "FAKE", "--scene", "s", "--out", "/tmp/unused_cd_test",
            "--probe", "--cam-delta", "0.15,0,0,0,0,pair",
        ], capture_output=True, text=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("--cam-delta cannot be combined with --probe", done.stderr + done.stdout)
        hlp = subprocess.run([sys.executable, str(HERE / "yh_replay.py"), "--help"], capture_output=True, text=True)
        self.assertEqual(hlp.returncode, 0)
        self.assertIn("--cam-delta", hlp.stdout)

        # 2. parse_raw_meta recognizes UE5 stereo q_a0..q_a4 and p_a0
        self.assertEqual(yh_replay.parse_raw_meta("f0000005171_replay_q_a1_1608x720.raw"), (5171, False, "q1", 1608, 720))
        self.assertEqual(yh_replay.parse_raw_meta("f0000005171_replay_p_a0_1608x720.raw"), (5171, False, "p0", 1608, 720))
        self.assertEqual(yh_replay._channel_bpp("right_lit_hdr", "R16G16B16A16_SFLOAT(97)"), 8)
        self.assertEqual(yh_replay._channel_bpp("right_lit_hdr", "B10G11R11_UFLOAT_PACK32(122)"), 4)

        # 3. 10-bit right_normal decode, release_images.display, export_compact.normal_10bit
        w, h = 4, 2
        words = np.zeros((h, w), dtype="<u4")
        words[0, 0] = (1023) | (512 << 10) | (256 << 20) | (2 << 30)
        words[1, 3] = (128) | (1023 << 10) | (768 << 20) | (3 << 30)
        norm_bytes = words.tobytes()
        norm_item = {"size": [w, h], "format": "A2B10G10R10_UNORM_PACK32(64)", "row_order": "top_first"}
        dec_n = read_frame.decode("right_normal", norm_item, norm_bytes)
        self.assertEqual(dec_n.shape, (h, w, 4))
        self.assertEqual(dec_n.dtype, np.float32)
        self.assertAlmostEqual(float(dec_n[0, 0, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(dec_n[0, 0, 3]), 2.0 / 3.0, places=5)
        disp_n = release_images.display({"4x2": {"right_normal": norm_item}}, lambda t, c: norm_bytes)["4x2"]["right_normal"]
        self.assertEqual(disp_n.size, (w, h))
        self.assertEqual(disp_n.getpixel((0, 0))[0], 255)
        exr_ch, exr_dt, (exr_fmt, _) = export_compact.normal_10bit(norm_item, norm_bytes, channel="right_normal")
        self.assertEqual(exr_dt, np.float32)
        self.assertIn("R G B A float32", exr_fmt)
        self.assertTrue(np.array_equal(exr_ch["R"], dec_n[..., 0]))

        # 4. Full 13-channel UE5 stereo inventory + capture_frame (preserves unit_scale & UE5 right_* encodings)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            rgba[0, 0] = [200, 100, 50, 22]
            rgba[1, 3] = [40, 80, 120, 34]
            rgba_bytes = rgba.tobytes()
            lit_words = np.full((h, w), (15 << 6) | (15 << 17) | (15 << 27), dtype="<u4")
            lit_words[1, 3] = (16 << 6) | (14 << 17) | (15 << 27)
            lit_bytes = lit_words.tobytes()
            depth_words = np.full((h, w), 0x100000, dtype="<u4")
            depth_words[1, 3] = 0x800000
            depth_bytes = depth_words.tobytes()
            mv_words = np.zeros((h, w, 2), dtype="<u2")
            mv_words[0, 0] = [32768, 32768]
            mv_bytes = mv_words.tobytes()

            file_map = {
                "f0000000010_replay_a0_4x2.raw": lit_bytes,
                "f0000000010_replay_a1_4x2.raw": norm_bytes,
                "f0000000010_replay_a2_4x2.raw": rgba_bytes,
                "f0000000010_replay_a3_4x2.raw": rgba_bytes,
                "f0000000010_replay_a4_4x2.raw": depth_bytes,
                "f0000000010_replay_v_a0_4x2.raw": mv_bytes,
                "f0000000010_replay_t_a0_4x2.raw": rgba_bytes,
                "f0000000010_replay_q_a0_4x2.raw": lit_bytes,
                "f0000000010_replay_q_a1_4x2.raw": norm_bytes,
                "f0000000010_replay_q_a2_4x2.raw": rgba_bytes,
                "f0000000010_replay_q_a3_4x2.raw": rgba_bytes,
                "f0000000010_replay_q_a4_4x2.raw": depth_bytes,
                "f0000000010_replay_p_a0_4x2.raw": rgba_bytes,
            }
            for fn, blob in file_map.items():
                (td_path / fn).write_bytes(blob)

            roles = {
                "0": "lit_hdr", "1": "normal", "2": "material", "3": "albedo", "4": "depth",
                "v0": "motion_vectors", "t0": "tonemapped",
                "q0": "right_lit_hdr", "q1": "right_normal", "q2": "right_material",
                "q3": "right_albedo", "q4": "right_depth", "p0": "right_tonemapped",
            }
            # check_raw + preview_grid across all 6 right-view raw files
            for fn in ("f0000000010_replay_q_a0_4x2.raw", "f0000000010_replay_q_a1_4x2.raw",
                       "f0000000010_replay_q_a2_4x2.raw", "f0000000010_replay_q_a3_4x2.raw",
                       "f0000000010_replay_q_a4_4x2.raw", "f0000000010_replay_p_a0_4x2.raw"):
                _, _, rk, rw, rh = yh_replay.parse_raw_meta(fn)
                ch = roles[rk]
                yh_replay.check_raw(td_path / fn, rw, rh, channel=ch, fmt=yh_replay.YH_CHANNEL_FORMATS[ch])
                g = yh_replay.preview_grid(td_path / fn, rw, rh, channel=ch, fmt=yh_replay.YH_CHANNEL_FORMATS[ch])
                self.assertGreater(max(g), min(g))

            replay_json = td_path / "f0000000010.replay.json"
            replay_data = {
                "frame": 10,
                "present_ns": 1000,
                "interval_ns": 16,
                "fence_ok": True,
                "files": list(file_map.keys()),
                "cam_delta": {
                    "mode": "pair",
                    "applied": True,
                    "unit_scale": 100,
                    "dx": 0.15,
                    "dy": 0.0,
                    "dz": 0.0,
                    "yaw_deg": 0.0,
                    "pitch_deg": 0.0,
                    "perturbed_view": [1.0 if i % 5 == 0 else 0.0 for i in range(16)],
                    "perturbed_proj": [1.0 if i % 5 == 0 else 0.0 for i in range(16)],
                    "perturbed_vp": [1.0 if i % 5 == 0 else 0.0 for i in range(16)],
                    "perturbed_pos": [15.0, 0.0, 0.0],
                },
            }
            replay_json.write_text(json.dumps(replay_data), encoding="utf-8")
            channels = [c for c in rm.CHANNELS if c in set(roles.values())]
            frame, _ = rm.capture_frame(
                td_path, replay_json, replay_data, {"present_ns": 1000, "interval_ns": 16}, channels, [h],
                False, True, "stereo", {10: (1000, 16)}, 1000,
                job_id="job1", roles=roles, top_first=True,
                channel_formats=dict(rm.YH_CHANNEL_FORMATS), package=rm.YH_PACKAGE,
            )
            self.assertEqual(len(frame["tiers"]["4x2"]), 13)
            self.assertEqual(frame["cam_delta"]["unit_scale"], 100.0)
            self.assertEqual(frame["cam_delta"]["dx"], 0.15)
            self.assertIn("UE5 GBufferB q_a2", frame["tiers"]["4x2"]["right_material"]["encoding"])
            self.assertIn("UE5 GBufferC q_a3", frame["tiers"]["4x2"]["right_albedo"]["encoding"])
            self.assertIn("UE5 GBufferA q_a1", frame["tiers"]["4x2"]["right_normal"]["encoding"])

            # 5. export_compact preserves UE5 right_material / right_albedo meaning across refresh_meanings
            out_dir = td_path / "compact_out"
            frame_dir = out_dir / "f10"
            frame_dir.mkdir(parents=True)
            rmat_item = {**frame["tiers"]["4x2"]["right_material"], "file": "4x2/right_material.raw"}
            res_rmat = export_compact.export_file("right_material", rmat_item, rgba_bytes, frame_dir)
            self.assertIn("UE5 GBufferB q_a2", res_rmat["meaning"])
            (frame_dir / "frame.json").write_text(
                json.dumps({"tiers": {"4x2": {"right_material": res_rmat}}}, ensure_ascii=False),
                encoding="utf-8",
            )
            export_compact.refresh_meanings(out_dir, "f10")
            refreshed = json.loads((frame_dir / "frame.json").read_text(encoding="utf-8"))
            self.assertIn("UE5 GBufferB q_a2", refreshed["tiers"]["4x2"]["right_material"]["meaning"])


if __name__ == "__main__":
    unittest.main()
