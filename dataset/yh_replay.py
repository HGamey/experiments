#!/usr/bin/env python3
"""Capture multi-resolution native replay channels of a logged-in YH session via managed device lease."""
import argparse
from array import array
import csv
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import re
import shlex
import signal
import statistics
import struct
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from capture_run import (
    CaptureRun,
    CaptureRunError,
    confirm_process_stopped,
    device_sha256_files,
    has_device_capture_files,
    list_device_dir,
    probe_device_segment_files,
    verify_pulled_files,
    verify_segment_metadata,
)
import gi_replay as replay

PACKAGE = "com.hottagames.yh.laohu"
DEFAULT_SIG = "3c1aa2d4cfdfbccc"
DEFAULT_HEIGHTS = (540, 720, 1080, 1440)


def adb(serial, *args, binary=False, timeout=90):
    result = subprocess.run(
        ["adb", "-s", serial, *args],
        check=True,
        capture_output=True,
        timeout=timeout,
        pass_fds=replay.lock_fds(),
    )
    return result.stdout if binary else result.stdout.decode(errors="replace").strip()


MAX_STAGE_CMD_BYTES = 28000


class StageCleanupError(RuntimeError):
    def __init__(self, message, stage_cleanup_errors):
        super().__init__(message)
        self.stage_cleanup_errors = list(stage_cleanup_errors)


def _validate_pull_names(names):
    clean = []
    seen = set()
    for name in names:
        if not name or name in (".", "..") or "/" in name or "\\" in name or name.startswith("-"):
            raise ValueError(f"invalid pull filename: {name!r}")
        if name not in seen:
            seen.add(name)
            clean.append(name)
    return clean


def _chunk_names(names, base_overhead, per_item_bytes, max_bytes=MAX_STAGE_CMD_BYTES):
    chunks = []
    cur = []
    cur_len = base_overhead
    for name in names:
        item_len = per_item_bytes(name)
        if cur and cur_len + item_len > max_bytes:
            chunks.append(cur)
            cur = [name]
            cur_len = base_overhead + item_len
        else:
            cur.append(name)
            cur_len += item_len
    if cur:
        chunks.append(cur)
    return chunks


def _parse_stat_sizes(text):
    sizes = {}
    for raw_line in (text or "").replace("\r", "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            raise RuntimeError(f"unexpected stat output line: {raw_line!r}")
        name = parts[1].strip()
        if name.startswith("./"):
            name = name[2:]
        if name in sizes:
            raise RuntimeError(f"duplicate filename in stat output: {name!r}")
        sizes[name] = int(parts[0])
    return sizes


def _parse_sha256sum(text):
    digests = {}
    for raw_line in (text or "").replace("\r", "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise RuntimeError(f"unexpected sha256sum output line: {raw_line!r}")
        digest = parts[0].lower()
        if any(c not in "0123456789abcdef" for c in digest):
            raise RuntimeError(f"invalid sha256 digest in output: {raw_line!r}")
        name = parts[1].strip()
        if name.startswith("*"):
            name = name[1:]
        if name.startswith("./"):
            name = name[2:]
        if name in digests:
            raise RuntimeError(f"duplicate filename in sha256sum output: {name!r}")
        digests[name] = digest
    return digests


def _adb_root_cmd(serial, inner, *, timeout=180, label="device command"):
    try:
        return adb(serial, "shell", "su -c " + shlex.quote(inner), timeout=timeout)
    except subprocess.CalledProcessError as exc:
        err = exc.stderr.decode(errors="replace").strip() if isinstance(exc.stderr, bytes) else (exc.stderr or "").strip()
        raise RuntimeError(f"{label} failed (rc={exc.returncode}): {err or exc}") from exc


def _device_source_digests(serial, directory, clean):
    dir_q = shlex.quote(directory)
    sizes = {}
    shas = {}
    base_overhead = len(f"su -c 'cd {dir_q} && sha256sum '") + 64
    for chunk in _chunk_names(clean, base_overhead, lambda n: len(shlex.quote(n)) + 2):
        stat_cmd = f"cd {dir_q} && stat -c '%s %n' {shlex.join(chunk)}"
        stat_out = _adb_root_cmd(serial, stat_cmd, timeout=180, label="device stat")
        parsed_sizes = _parse_stat_sizes(stat_out)
        if set(parsed_sizes) != set(chunk):
            missing = sorted(set(chunk) - set(parsed_sizes))
            extra = sorted(set(parsed_sizes) - set(chunk))
            raise RuntimeError(f"{directory}: device stat mismatch (missing={missing[:5]}, extra={extra[:5]})")
        sizes.update(parsed_sizes)

        sha_cmd = f"cd {dir_q} && sha256sum {shlex.join(chunk)}"
        sha_out = _adb_root_cmd(serial, sha_cmd, timeout=240, label="device sha256sum")
        parsed_shas = _parse_sha256sum(sha_out)
        if set(parsed_shas) != set(chunk):
            missing = sorted(set(chunk) - set(parsed_shas))
            extra = sorted(set(parsed_shas) - set(chunk))
            raise RuntimeError(f"{directory}: device sha256sum mismatch (missing={missing[:5]}, extra={extra[:5]})")
        shas.update(parsed_shas)
    return sizes, shas


def pull_files(serial, directory, local, names, fast=False):
    clean = _validate_pull_names(names)
    if not clean:
        return {}
    if not directory:
        raise ValueError("empty device directory")
    import tempfile

    local_dir = Path(local)
    local_dir.mkdir(parents=True, exist_ok=True)
    # Query original device sizes & SHA-256 before staging so any corruption across cp/adb pull is caught.
    dev_sizes, dev_shas = _device_source_digests(serial, directory, clean)

    # Stage into /data/local/tmp (fresh inodes with shell-readable SELinux context) in bounded command
    # chunks and transfer via atomic `adb pull` (~35 MB/s vs ~0.6-1.1 MB/s on HONOR `su -c tar`).
    stage = f"/data/local/tmp/yh_pull_{os.getpid()}_{time.time_ns()}"
    src_root = directory.rstrip("/")
    stage_q = shlex.quote(stage)
    stage_attempted = False
    primary_err = None
    try:
        stage_attempted = True
        _adb_root_cmd(serial, f"mkdir -p {stage_q} && chmod 755 {stage_q}", timeout=60, label="stage mkdir")
        cp_overhead = len(f"su -c 'cp -f  {stage_q}/ && chmod 644 '") + 64
        for chunk in _chunk_names(
            clean,
            cp_overhead,
            lambda n: len(shlex.quote(f"{src_root}/{n}")) + len(shlex.quote(f"{stage}/{n}")) + 4,
        ):
            src_paths = [f"{src_root}/{n}" for n in chunk]
            dst_paths = [f"{stage}/{n}" for n in chunk]
            cp_cmd = f"cp -f {shlex.join(src_paths)} {stage_q}/ && chmod 644 {shlex.join(dst_paths)}"
            _adb_root_cmd(serial, cp_cmd, timeout=180, label="stage copy")

        with tempfile.TemporaryDirectory(dir=local_dir, prefix=".yh_pull_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            res = subprocess.run(
                ["adb", "-s", serial, "pull", f"{stage}/.", str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=240,
                pass_fds=replay.lock_fds(),
            )
            if res.returncode != 0:
                detail = (res.stderr or res.stdout or "").strip()
                raise RuntimeError(f"adb pull failed (rc={res.returncode}): {detail}")
            missing = [n for n in clean if (tmp_path / n).is_symlink() or not (tmp_path / n).is_file()]
            if missing:
                raise RuntimeError(f"adb pull missing files: {', '.join(missing[:5])}")
            for name in clean:
                p = tmp_path / name
                got_size = p.stat().st_size
                if got_size != dev_sizes[name]:
                    raise RuntimeError(
                        f"pulled file size mismatch for {name}: device={dev_sizes[name]} local={got_size}"
                    )
                got_sha = sha256_file(p)
                if got_sha != dev_shas[name]:
                    raise RuntimeError(
                        f"pulled file sha256 mismatch for {name}: device={dev_shas[name]} local={got_sha}"
                    )
            for name in clean:
                os.replace(tmp_path / name, local_dir / name)
        return dict(dev_shas)
    except BaseException as exc:
        primary_err = exc
        raise
    finally:
        if stage_attempted:
            try:
                _adb_root_cmd(serial, f"rm -rf {stage_q} && test ! -e {stage_q}", timeout=30, label="stage cleanup")
            except Exception as cleanup_exc:
                err_item = {"stage_dir": stage, "error": str(cleanup_exc)}
                if primary_err is not None:
                    existing = getattr(primary_err, "stage_cleanup_errors", None)
                    if isinstance(existing, list):
                        existing.append(err_item)
                    else:
                        try:
                            setattr(primary_err, "stage_cleanup_errors", [err_item])
                        except Exception:
                            pass
                else:
                    raise StageCleanupError(
                        f"failed to clean device stage dir {stage}: {cleanup_exc}",
                        [err_item],
                    ) from cleanup_exc


def interval_stats(times_ns):
    deltas_ms = [(b - a) / 1e6 for a, b in zip(times_ns, times_ns[1:])]
    if not deltas_ms:
        return None
    s = sorted(deltas_ms)
    span_s = (times_ns[-1] - times_ns[0]) / 1e9
    return {
        "frames": len(times_ns),
        "span_s": round(span_s, 3),
        "fps": round((len(times_ns) - 1) / span_s, 2) if span_s > 0 else 0.0,
        "median_ms": round(statistics.median(s), 2),
        "p95_ms": round(s[min(len(s) - 1, int(0.95 * len(s)))], 2),
        "max_ms": round(s[-1], 2),
    }


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def landscape_size(serial):
    out = adb(serial, "shell", "wm size")
    for line in reversed(out.splitlines()):
        if "size:" in line:
            part = line.split("size:", 1)[1].strip()
            if "x" in part:
                a, b = (int(x) for x in part.split("x", 1))
                return (max(a, b), min(a, b))
    return (2800, 1272)


def check_raw(path, width, height, depth=False):
    pixels = width * height
    if path.stat().st_size != pixels * 4:
        raise ValueError(f"{path.name}: expected {pixels*4} bytes, got {path.stat().st_size}")
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        words = np.fromfile(path, dtype="<u4")
        if words.size != pixels:
            raise ValueError(f"{path.name}: expected {pixels} pixels, got {words.size}")
        if depth:
            d = words & np.uint32(0xFFFFFF)
            if int(d.min()) == int(d.max()):
                raise ValueError(f"{path.name}: constant D24 depth {int(d[0])}")
        else:
            if not np.any(words) or int(words.min()) == int(words.max()):
                raise ValueError(f"{path.name}: constant HDR color")
            nonfinite = int(np.count_nonzero(
                ((words & np.uint32(0x7C0)) == np.uint32(0x7C0))
                | ((words & np.uint32(0x3E0000)) == np.uint32(0x3E0000))
                | ((words & np.uint32(0xF8000000)) == np.uint32(0xF8000000))
            ))
            if nonfinite:
                raise ValueError(f"{path.name}: {nonfinite} nonfinite B10G11R11 HDR pixels")
        return
    words = array("I")
    with path.open("rb") as raw:
        words.fromfile(raw, pixels)
    if sys.byteorder != "little":
        words.byteswap()
    if depth:
        first = words[0] & 0xFFFFFF
        if all((v & 0xFFFFFF) == first for v in words):
            raise ValueError(f"{path.name}: constant D24 depth {first}")
    else:
        if not any(words) or min(words) == max(words):
            raise ValueError(f"{path.name}: constant HDR color")
        if any(
            (v & 0x7C0) == 0x7C0 or (v & 0x3E0000) == 0x3E0000 or (v & 0xF8000000) == 0xF8000000
            for v in words
        ):
            raise ValueError(f"{path.name}: nonfinite B10G11R11 HDR pixel")


def preview_grid(path, width, height, depth=False):
    """Sample a 128x58 normalized pixel grid with Reinhard+sRGB tone mapping for HDR."""
    def tone(bits, mantissa):
        power, frac = bits >> mantissa, bits & ((1 << mantissa) - 1)
        if power == 31:
            return 255
        linear = math.ldexp(int(power != 0) + frac / (1 << mantissa), max(power, 1) - 15)
        x = linear / (1.0 + linear)
        return round(255 * (12.92 * x if x <= 0.0031308 else 1.055 * (x ** (1.0 / 2.4)) - 0.055))

    with path.open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as data:
        values = []
        for j in range(58):
            row = ((2 * j + 1) * height // 116) * width
            for i in range(128):
                pos = 4 * (row + (2 * i + 1) * width // 256)
                pixel = struct.unpack_from("<I", data, pos)[0]
                if depth:
                    values.append((pixel & 0xFFFFFF) / 0xFFFFFF)
                else:
                    values.extend((
                        tone(pixel & 2047, 6),
                        tone((pixel >> 11) & 2047, 6),
                        tone(pixel >> 22, 5),
                    ))
    return values


def best_grid_offset(ref, obs, depth=False):
    def plane(grid):
        if depth:
            return grid
        return [(r + 2 * g + b) / 4.0 for r, g, b in zip(grid[::3], grid[1::3], grid[2::3])]

    a, b = plane(ref), plane(obs)
    stride = 128
    offsets = [(0, 0)] + [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y]
    interior = [y * stride + x for y in range(1, 57) for x in range(1, 127)]
    return min(offsets, key=lambda o: sum(abs(a[p] - b[p + o[1] * stride + o[0]]) for p in interior))


def parse_raw_meta(name):
    # f0000001234_replay_[s_]a0_1184x540.raw -> (frame_num, is_source, att_str, width, height)
    stem = name.rsplit(".", 1)[0]
    parts = stem.split("_")
    if len(parts) < 4 or not parts[0].startswith("f") or parts[1] != "replay":
        raise ValueError(f"unexpected raw filename: {name}")
    fnum = int(parts[0][1:])
    idx = 2
    is_src = False
    if parts[idx] == "s":
        is_src = True
        idx += 1
    if idx + 1 >= len(parts) or not parts[idx].startswith("a"):
        raise ValueError(f"unexpected raw filename: {name}")
    att = parts[idx][1:]
    w, h = (int(x) for x in parts[idx + 1].split("x", 1))
    return fnum, is_src, att, w, h


def parse_raw_dims(name):
    _, _, _, w, h = parse_raw_meta(name)
    return w, h


def _capture_metadata(args):
    heights = (792,) if args.compare_source else args.heights
    so_path = (getattr(args, "so", None) or "").strip() or (os.environ.get("PF_GRAY_LAYER_SO") or "").strip() or None
    so_sha256 = sha256_file(Path(so_path)) if so_path and Path(so_path).is_file() else None
    return {
        "scene": args.scene,
        "heights": list(heights),
        "atts": args.atts,
        "sig": args.sig,
        "so_sha256": so_sha256,
        "mode": "burst" if args.burst else ("probe" if args.probe else "segment"),
        "compare_source": bool(args.compare_source),
    }


def capture(args, out):
    if isinstance(out, CaptureRun):
        run = out
    else:
        run = CaptureRun.open(
            run_dir=Path(out),
            resume=getattr(args, "resume", None),
            prefix="yh_replay",
            script="yh_replay.py",
            package=PACKAGE,
            device_parent=f"/data/data/{PACKAGE}/files",
            device_prefix="yh_replay",
            allow_empty_dir=True,
            metadata=_capture_metadata(args),
            allow_resume=not bool(args.burst),
        )
    out = run.run_dir
    serial = args.serial

    def shell(cmd, timeout=90):
        return adb(serial, "shell", cmd, timeout=timeout)

    def root(cmd, timeout=90):
        return shell("su -c " + shlex.quote(cmd), timeout=timeout)

    base = run.device_base
    heights = (792,) if args.compare_source else args.heights
    ctrl_name = "control" if run.resumed_count == 0 else f"control_r{run.resumed_count}"
    ctrl = str(out / ctrl_name)
    props = {
        "framedump": "1",
        "framedump_dir": base,
        "framedump_n": str(args.burst if args.burst else args.n),
        "framedump_slots": "2",
        "framedump_go": "",
        "framedump_replay": args.sig,
        "framedump_replay_heights": ",".join(map(str, heights)),
        "framedump_replay_atts": args.atts,
        "framedump_replay_probe": "1" if args.probe else "0",
        "framedump_replay_ref": "1" if args.compare_source else "0",
        "framedump_replay_burst": str(args.burst) if args.burst else "0",
        "framedump_replay_beauty": "0",
        "framedump_forward_tone": "0",
        "framedump_att": "",
    }
    props = {"debug.knobs." + k: v for k, v in props.items()}
    originals = {k: shell("getprop " + k) for k in props}

    def apply(values):
        shell(" && ".join(f"setprop {k} {shlex.quote(v)}" for k, v in values.items()))

    att_roles = {}
    for tok in (a.strip() for a in args.atts.split(",") if a.strip()):
        if tok == "0":
            att_roles["0"] = "lit_hdr"
        elif tok == "4":
            att_roles["4"] = "depth"
    prior_frames = []
    prior_steps = []
    if run.resumed_count > 0 and (out / "report.json").is_file():
        prior_report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        if prior_report.get("run_id") == run.run_id:
            prior_frames = list(prior_report.get("frames") or [])
            prior_steps = list(prior_report.get("steps") or [])
    prior_frame_count = len(prior_frames)
    report = {
        "run_id": run.run_id,
        "package": PACKAGE,
        "sig": args.sig,
        "pass_signature": args.sig,
        "samples": 1,
        "row_order": "top_first",
        "attachment_roles": att_roles,
        "probe": args.probe,
        "compare_source": args.compare_source,
        "heights": list(heights),
        "height_tiers": list(heights),
        "atts": args.atts,
        "scene": args.scene,
        "frames": prior_frames,
        "steps": prior_steps,
    }
    if run.metadata and run.metadata.get("so_sha256") is not None:
        report["so_sha256"] = run.metadata["so_sha256"]
    if args.burst:
        report["burst"] = args.burst

    def step(msg):
        report["steps"].append({"t": round(time.time(), 1), "msg": msg})
        print(msg, flush=True)

    proc = None
    created = False
    preserve_device_files = False
    diagnostics_collected = False
    stage_cleanup_errors = []

    def stop_rendering():
        nonlocal diagnostics_collected
        if proc is None:
            return
        if proc.poll() is None:
            if not diagnostics_collected:
                diagnostics_collected = True
                try:
                    for p in (
                        f"/storage/emulated/0/Android/data/{PACKAGE}/files/knobs_layer_out.json",
                        f"/data/data/{PACKAGE}/knobs_layer_out.json",
                    ):
                        marker = root(f"cat {p} 2>/dev/null || true")
                        if marker:
                            (out / "last-marker.json").write_text(marker)
                            break
                    cur_pid = report.get("pid") or shell("pidof " + PACKAGE + " || true")
                    if cur_pid and cur_pid.isdigit():
                        (out / "replay.log").write_text(
                            adb(serial, "logcat", "-d", "--pid=" + cur_pid, "-s", "refknobs:I", "*:S")[-200000:]
                        )
                except (OSError, subprocess.SubprocessError) as exc:
                    report["diagnostics_error"] = str(exc)
            proc.send_signal(signal.SIGINT)
        proc.wait(timeout=125)

    try:
        root("test ! -e " + shlex.quote(base))
        created = True
        apply(props)
        with (out / "control.log").open("w") as log:
            sess_cmd = [
                replay.PF, "gray-layer", "session",
                "--package", PACKAGE,
                "--serial", serial,
                "--mode", "probe",
                "--keep-prop",
                "--out", ctrl,
                "--max-seconds", str(args.session_seconds),
            ]
            if args.so:
                sess_cmd.extend(["--so", args.so])
            proc = subprocess.Popen(
                sess_cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=replay.ab.SESSION_ENV,
                pass_fds=replay.lock_fds(),
            )
        deadline = time.monotonic() + 100
        while time.monotonic() < deadline and proc.poll() is None:
            code, state = replay.ab.pf_json(replay.PF, "gray-layer", "session-status", "--out", ctrl, "--json")
            if code == 0 and state.get("phase") == "ready":
                break
            time.sleep(1)
        else:
            raise RuntimeError("gray session failed to become ready")
        step("session ready")

        # Wait for launch & resource verification to reach title screen.
        time.sleep(args.enter_wait)
        pid = shell("pidof " + PACKAGE)
        if not pid:
            raise RuntimeError("game exited before title screen")
        report["pid"] = pid
        (out / "title.png").write_bytes(adb(serial, "exec-out", "screencap -p", binary=True))
        step(f"title screen captured (pid={pid})")

        if not args.stay_title:
            w, h = landscape_size(serial)
            tx, ty = int(w * args.enter_tap[0]), int(h * args.enter_tap[1])
            shell(f"input tap {tx} {ty}")
            step(f"tapped enter game at ({tx}, {ty}) on {w}x{h}")
            time.sleep(args.ingame_wait)
            if shell("pidof " + PACKAGE) != pid:
                raise RuntimeError("game exited while entering world")
            (out / "ingame.png").write_bytes(adb(serial, "exec-out", "screencap -p", binary=True))
            step("in-game screen captured")

        if args.pre_walk > 0:
            w, h = landscape_size(serial)
            jx, jy = int(w * 0.185), int(h * 0.75)
            for k in range(args.pre_walk):
                shell(f"input swipe {jx} {jy} {jx} {int(h * 0.56)} 900")
                if k % 2 == 1:
                    px, py = int(w * 0.65), int(h * 0.45)
                    shell(f"input swipe {px} {py} {int(px + w * 0.15)} {py} 500")
                time.sleep(0.5)
            step(f"pre-walk completed ({args.pre_walk} steps)")

        if args.burst:
            dev_label = run.device_segment_label("burst")
            bdir = run.device_segment_dir("burst")
            local = run.reserve_segment_dir("burst")
            report["device_segment"] = dev_label
            stop_move = threading.Event()
            motion_ready = threading.Event()
            burst_triggered = threading.Event()
            move_err = []
            action_windows = []
            mw = mh = 0

            def motion_worker():
                try:
                    jx, jy = int(mw * 0.185), int(mh * 0.75)
                    px0, px1, py = int(mw * 0.54), int(mw * 0.80), int(mh * 0.45)
                    motion_ready.set()
                    while not burst_triggered.wait(0.05):
                        if stop_move.is_set():
                            return
                    k = 0
                    while not stop_move.is_set():
                        act_start = time.monotonic()
                        if args.burst_motion == "pan":
                            a, b = (px0, px1) if k % 2 == 0 else (px1, px0)
                            shell(f"input swipe {a} {py} {b} {py} 950", timeout=10)
                        elif args.burst_motion == "walk":
                            if k % 3 == 2:
                                a, b = (px0, px1) if (k // 3) % 2 == 0 else (px1, px0)
                                shell(f"input swipe {a} {py} {b} {py} 700", timeout=10)
                            else:
                                dx = 0.07 if k % 2 == 0 else -0.07
                                shell(f"input swipe {jx} {jy} {int(jx + mw * dx)} {int(mh * 0.57)} 850", timeout=10)
                        elif args.burst_motion == "combat":
                            if k % 4 == 0:
                                shell(f"input tap {int(mw * 0.665)} {int(mh * 0.78)}", timeout=10)
                            elif k % 4 == 2:
                                a, b = (px0, px1) if (k // 4) % 2 == 0 else (px1, px0)
                                shell(f"input swipe {a} {py} {b} {py} 650", timeout=10)
                            else:
                                shell(f"input tap {int(mw * 0.795)} {int(mh * 0.77)}", timeout=10)
                        act_end = time.monotonic()
                        action_windows.append((act_start, act_end))
                        k += 1
                        stop_move.wait(0.25)
                except Exception as exc:
                    move_err.append(str(exc))
                finally:
                    motion_ready.set()

            mover = None
            if args.burst_motion != "static":
                mw, mh = landscape_size(serial)
                mover = threading.Thread(target=motion_worker, daemon=True)
                mover.start()
            setprop_done_t = None
            confirmed_active_t = None
            try:
                if mover is not None:
                    if not motion_ready.wait(timeout=15):
                        raise RuntimeError(f"burst motion '{args.burst_motion}' failed to initialize")
                # Preserve device burst outputs from the moment the trigger can start writing them.
                preserve_device_files = True
                run.mark_device_segment_pending("burst", bdir, local_dir=local)
                shell("setprop debug.knobs.framedump_go " + dev_label)
                # Only release motion AFTER setprop has returned, so every input starts causally after device trigger.
                setprop_done_t = time.monotonic()
                if mover is not None:
                    burst_triggered.set()
                step(f"triggered continuous burst ({args.burst} frames, motion={args.burst_motion})")
                b_deadline = time.monotonic() + max(120, 4 * args.burst)
                while time.monotonic() < b_deadline:
                    if move_err:
                        raise RuntimeError(f"burst motion failed: {move_err[0]}")
                    if root(f"test -e {shlex.quote(bdir)}/refused.json && echo yes || true") == "yes":
                        raise RuntimeError("burst refused: " + root(f"cat {shlex.quote(bdir)}/refused.json"))
                    probe_sent_t = time.monotonic()
                    if root(f"test -e {shlex.quote(bdir)}/summary.json && echo yes || true") == "yes":
                        break
                    # Because test -e was sent at probe_sent_t and observed no summary.json on device,
                    # any input that returned by probe_sent_t is causally guaranteed to have executed before summary write.
                    confirmed_active_t = probe_sent_t
                    if shell("pidof " + PACKAGE + " || true") != pid:
                        raise RuntimeError("game exited during burst")
                    time.sleep(0.2)
                else:
                    raise RuntimeError("burst timed out waiting for summary.json")
            finally:
                stop_move.set()
                burst_triggered.set()
                if mover is not None:
                    mover.join(timeout=15)
            if mover is not None and mover.is_alive():
                raise RuntimeError("burst motion thread did not finish before teardown")
            if move_err:
                raise RuntimeError(f"burst motion failed: {move_err[0]}")
            confirmed_actions = [
                (a0, a1) for (a0, a1) in action_windows
                if setprop_done_t is not None
                and confirmed_active_t is not None
                and a0 >= setprop_done_t
                and a1 <= confirmed_active_t
            ]
            if args.burst_motion != "static" and len(confirmed_actions) < 1:
                raise RuntimeError(
                    f"burst motion '{args.burst_motion}' had 0 actions confirmed within capture window "
                    f"(total_actions={len(action_windows)})"
                )
            report["burst_motion"] = args.burst_motion
            report["burst_motion_actions"] = len(confirmed_actions)

            summary = json.loads(root(f"cat {shlex.quote(bdir)}/summary.json"))
            report["capture_summary"] = summary
            if summary.get("err") or summary["last_frame"] - summary["first_frame"] + 1 != args.burst:
                raise RuntimeError(f"incomplete burst: {summary}")
            step(f"GPU burst completed ({summary['first_frame']}..{summary['last_frame']}, written={summary.get('replay_frames_written')})")
            if shell("pidof " + PACKAGE + " || true") != pid:
                raise RuntimeError("game process changed before burst readback completed")

            # Stop the game and gray-layer session before pulling multi-GB raw files so CPU/USB are idle
            # and the session timeout cannot interrupt transfer.
            stop_rendering()
            step("stopped game before pulling burst raw files")

            all_names = list_device_dir(lambda c: root(c, timeout=60), bdir)
            all_names_set = set(all_names)
            meta_names = [n for n in all_names if n.endswith((".json", ".csv"))]
            if "summary.json" not in meta_names or "index.csv" not in meta_names:
                raise CaptureRunError(f"burst directory listing missing summary.json/index.csv: {all_names[:12]}")
            pulled_meta = pull_files(serial, bdir, local, meta_names)
            meta_sha = (
                pulled_meta
                if isinstance(pulled_meta, dict) and set(meta_names).issubset(pulled_meta)
                else device_sha256_files(lambda c: root(c, timeout=300), bdir, meta_names)
            )
            verify_pulled_files(local, meta_names, expected_sha256=meta_sha)
            run.set_clock(local / "index.csv")
            if (local / "summary.json").is_file():
                run.record_file(local / "summary.json", kind="summary")
            with (local / "index.csv").open(encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames or "gap_before" not in reader.fieldnames:
                    raise RuntimeError("burst index.csv missing required 'gap_before' column")
                rows = sorted(reader, key=lambda r: int(r["frame"]))
            expected_frames = list(range(summary["first_frame"], summary["last_frame"] + 1))
            if [int(r["frame"]) for r in rows] != expected_frames:
                raise RuntimeError("burst index.csv frame numbers have a gap")
            times = [int(r["t_ns"]) for r in rows]
            report["timing"] = interval_stats(times)
            want_atts = {a.strip() for a in args.atts.split(",") if a.strip()}
            want_pairs = {(a, h) for a in want_atts for h in heights}
            previous = {}
            raw_bytes = 0
            min_h = min(heights)
            pull_t0 = time.monotonic()
            for idx, row in enumerate(rows):
                fnum = int(row["frame"])
                ts, dt = int(row["t_ns"]), int(row["dt_ns"])
                gb_raw = row.get("gap_before")
                if gb_raw in (None, "") or int(gb_raw) != 0:
                    raise RuntimeError(f"burst discontinuity (gap_before={gb_raw!r}) at frame {fnum}")
                if idx and (dt <= 0 or dt != ts - times[idx - 1]):
                    raise RuntimeError(f"burst interval mismatch at frame {fnum}: dt={dt}")
                mname = f"f{fnum:010d}.replay.json"
                if mname not in all_names_set:
                    raise CaptureRunError(f"burst directory listing missing replay manifest {mname}")
                mpath = local / mname
                manifest = json.loads(mpath.read_text(encoding="utf-8"))
                if (
                    not manifest.get("fence_ok")
                    or manifest.get("frame") != fnum
                    or manifest.get("present_ns") != ts
                    or manifest.get("interval_ns") != dt
                ):
                    raise RuntimeError(f"invalid burst replay manifest for frame {fnum}: {manifest}")
                raw_files = [n for n in manifest.get("files", []) if n.endswith(".raw")]
                if not raw_files:
                    raise RuntimeError(f"frame {fnum}: replay manifest listed no raw files")
                seen_pairs = set()
                parsed_meta = {}
                tier_widths = {}
                for name in raw_files:
                    rfnum, is_src, ratt, rw, rh = parse_raw_meta(name)
                    if is_src or rfnum != fnum or (ratt, rh) not in want_pairs or (ratt, rh) in seen_pairs:
                        raise RuntimeError(f"frame {fnum}: unexpected or duplicate raw attachment {name}")
                    if rw <= 0 or rh <= 0:
                        raise RuntimeError(f"frame {fnum}: invalid dimensions {rw}x{rh} in {name}")
                    prev_w = tier_widths.get(rh)
                    if prev_w is not None and prev_w != rw:
                        raise RuntimeError(f"frame {fnum}: mismatched width for height {rh}: {prev_w} vs {rw}")
                    tier_widths[rh] = rw
                    seen_pairs.add((ratt, rh))
                    parsed_meta[name] = (ratt, rw, rh)
                if seen_pairs != want_pairs:
                    missing = sorted(want_pairs - seen_pairs)
                    raise RuntimeError(f"frame {fnum}: missing expected attachments {missing}")

                missing_in_dir = [n for n in raw_files if n not in all_names_set]
                if missing_in_dir:
                    raise CaptureRunError(
                        f"frame {fnum}: replay manifest lists raw files missing from device directory listing: {missing_in_dir[:8]}"
                    )
                pulled_raw = pull_files(serial, bdir, local, raw_files)
                expected_sizes = {name: parsed_meta[name][1] * parsed_meta[name][2] * 4 for name in raw_files}
                raw_sha = (
                    pulled_raw
                    if isinstance(pulled_raw, dict) and set(raw_files).issubset(pulled_raw)
                    else device_sha256_files(lambda c: root(c, timeout=300), bdir, raw_files)
                )
                verify_pulled_files(local, raw_files, expected_sizes=expected_sizes, expected_sha256=raw_sha)
                grids = {}
                for name in raw_files:
                    ratt, rw, rh = parsed_meta[name]
                    is_depth = (ratt == "4")
                    p = local / name
                    check_raw(p, rw, rh, depth=is_depth)
                    sz = p.stat().st_size
                    g = preview_grid(p, rw, rh, depth=is_depth)
                    if min(g) == max(g):
                        raise RuntimeError(f"{name}: constant preview grid")
                    grids[(rh, "depth" if is_depth else "hdr")] = g
                    raw_bytes += sz
                file_digests = run.record_frame(
                    fnum,
                    segment="burst",
                    replay_path=mpath,
                    raw_paths=[local / name for name in raw_files],
                )
                run.write_manifest(status="in_progress")
                alignment, offsets, adjacent = {}, {}, {}
                for (rh, ch), g in grids.items():
                    if rh != min_h and (min_h, ch) in grids:
                        ref = grids[(min_h, ch)]
                        peak = 1.0 if ch == "depth" else 255.0
                        rmse = math.sqrt(statistics.mean((a - b) ** 2 for a, b in zip(ref, g))) / peak
                        alignment[f"{rh}_{ch}_rmse"] = round(rmse, 6)
                        offsets[f"{rh}_{ch}"] = list(best_grid_offset(ref, g, depth=(ch == "depth")))
                    elif (rh, ch) in previous:
                        adjacent[ch] = round(statistics.mean(abs(a - b) for a, b in zip(g, previous[(rh, ch)])), 4)
                previous = grids
                # Only remove this frame's source raw files from device AFTER full local verification passed.
                root("rm -f " + " ".join(shlex.quote(f"{bdir}/{n}") for n in raw_files))
                report["frames"].append({
                    "frame": fnum,
                    "present_ns": ts,
                    "interval_ns": dt,
                    "files": file_digests,
                    "adjacent_mae": adjacent,
                    "cross_tier_normalized_rmse": alignment,
                    "best_grid_offset_xy": offsets,
                })
                if idx == 0 or (idx + 1) % 5 == 0 or idx + 1 == len(rows):
                    dt_pull = max(0.001, time.monotonic() - pull_t0)
                    step(
                        f"verified burst {idx + 1}/{len(rows)} "
                        f"(frame {fnum}, {raw_bytes / 1e6:.1f} MB, {raw_bytes / 1e6 / dt_pull:.2f} MB/s)"
                    )
            report["raw_bytes"] = raw_bytes
            if (
                summary.get("replay_frames_written") != args.burst
                or summary.get("replay_bytes_written") != raw_bytes
            ):
                raise RuntimeError(
                    f"burst writer totals differ from verified raw files: summary={summary}, verified={raw_bytes}"
                )
            run.complete_device_segment("burst", lambda: root(f"rm -rf {shlex.quote(bdir)}"))
            preserve_device_files = False
        else:
            existing_seg_nums = [
                int(m.group(1))
                for p in out.iterdir()
                if (m := re.fullmatch(r"seg_(\d+)", p.name))
            ]
            seg_base_idx = max(prior_frame_count, max(existing_seg_nums, default=0))
            for i in range(args.frames):
                if i > 0:
                    if args.walk:
                        w, h = landscape_size(serial)
                        # Alternate joystick movement directions and periodic gentle right-side camera pan
                        # so multi-frame city captures cover diverse viewpoints without walking straight into walls.
                        jx, jy = int(w * 0.185), int(h * 0.75)
                        dirs = [
                            (0.0, -0.18),
                            (0.08, -0.16),
                            (-0.08, -0.16),
                            (0.0, -0.18),
                            (-0.10, -0.14),
                            (0.10, -0.14),
                        ]
                        dx, dy = dirs[(i - 1) % len(dirs)]
                        shell(f"input swipe {jx} {jy} {int(jx + w * dx)} {int(jy + h * dy)} 800")
                        if i % 2 == 0:
                            px, py = int(w * 0.68), int(h * 0.45)
                            pan = 0.14 if (i // 2) % 2 == 1 else -0.12
                            shell(f"input swipe {px} {py} {int(px + w * pan)} {py} 450")
                    time.sleep(args.interval)
                if shell("pidof " + PACKAGE) != pid:
                    raise RuntimeError("game exited before capture segment")

                segment = f"seg_{seg_base_idx + i + 1}"
                dev_label = run.device_segment_label(segment)
                seg_dir = run.device_segment_dir(segment)
                run.mark_device_segment_pending(segment, seg_dir, local_dir=out / segment)
                shell("setprop debug.knobs.framedump_go " + dev_label)
                step(f"triggered {segment} ({dev_label})")

                seg_deadline = time.monotonic() + 90
                files = []
                while time.monotonic() < seg_deadline:
                    files = root(f"ls {shlex.quote(seg_dir)} 2>/dev/null || true").split()
                    if "refused.json" in files:
                        probe_ok, probed = probe_device_segment_files(lambda c: root(c, timeout=60), seg_dir)
                        if probe_ok and not has_device_capture_files(probed) and not has_device_capture_files(files):
                            run.defer_unwritten_device_segment(segment, "refused; awaiting post-stop confirmation")
                        raise RuntimeError(f"{segment} refused: " + root(f"cat {shlex.quote(seg_dir)}/refused.json"))
                    if "summary.json" in files:
                        if not args.probe and "replay.json" not in files:
                            # Wait briefly in case replay.json is finishing flush right after summary.json
                            time.sleep(2)
                        files = list_device_dir(lambda c: root(c, timeout=60), seg_dir)
                        break
                    if shell("pidof " + PACKAGE) != pid:
                        raise RuntimeError(f"game exited during {segment}")
                    time.sleep(1)
                else:
                    raise RuntimeError(f"{segment} timed out; files={files}")

                local = run.reserve_segment_dir(segment)
                if args.probe or args.keep_presents:
                    want_pull = files
                else:
                    want_pull = [
                        f for f in files
                        if not (f.startswith("f") and f.endswith(".raw") and "_replay_" not in f)
                    ]
                pulled_seg = pull_files(serial, seg_dir, local, want_pull)
                summary = json.loads((local / "summary.json").read_text()) if (local / "summary.json").exists() else {}
                entry = {
                    "segment": segment,
                    "device_segment": dev_label,
                    "files": sorted(want_pull),
                    "summary": summary,
                }

                if args.probe:
                    if want_pull:
                        probe_sha = (
                            pulled_seg
                            if isinstance(pulled_seg, dict) and set(want_pull).issubset(pulled_seg)
                            else device_sha256_files(lambda c: root(c, timeout=300), seg_dir, want_pull)
                        )
                        verify_pulled_files(local, want_pull, expected_sha256=probe_sha)
                    for name in sorted(want_pull):
                        p = local / name
                        if p.is_file():
                            run.record_file(p, kind="probe")
                    run.write_manifest(status="in_progress")
                else:
                    if not (local / "replay.json").exists():
                        raise RuntimeError(f"{segment}: missing replay.json; summary={summary}")
                    manifest = json.loads((local / "replay.json").read_text())
                    entry["frame"] = int(manifest["frame"])
                    entry["replay"] = manifest
                    if not manifest.get("fence_ok"):
                        raise RuntimeError(f"{segment}: fence_ok is false: {manifest}")
                    raw_files = [f for f in manifest.get("files", []) if f.endswith(".raw")]
                    if not raw_files:
                        raise RuntimeError(f"{segment}: replay.json listed no raw files: {manifest}")

                    expected_sizes = {name: parse_raw_dims(name)[0] * parse_raw_dims(name)[1] * 4 for name in raw_files}
                    verify_names = list(dict.fromkeys(
                        raw_files + ["replay.json", "summary.json"] + (["index.csv"] if "index.csv" in want_pull else [])
                    ))
                    missing_from_pull = [n for n in verify_names if n not in want_pull]
                    if missing_from_pull:
                        raise CaptureRunError(
                            f"{segment}: replay.json references files missing from device directory listing: {missing_from_pull[:8]}"
                        )
                    seg_sha = (
                        {n: pulled_seg[n] for n in verify_names}
                        if isinstance(pulled_seg, dict) and set(verify_names).issubset(pulled_seg)
                        else device_sha256_files(lambda c: root(c, timeout=300), seg_dir, verify_names)
                    )
                    verify_pulled_files(local, verify_names, expected_sizes=expected_sizes, expected_sha256=seg_sha)
                    verify_segment_metadata(
                        local,
                        segment,
                        entry["frame"],
                        dev_label=dev_label,
                        require_last_frame=False,
                        require_index=(local / "index.csv").is_file(),
                        dir_names=files,
                        expected_files=raw_files,
                    )
                    grids = {}
                    checks = {}
                    for name in raw_files:
                        rw, rh = parse_raw_dims(name)
                        is_depth = "_a4_" in name
                        p = local / name
                        check_raw(p, rw, rh, depth=is_depth)
                        if "_replay_s_" not in name:
                            grids[(rh, "depth" if is_depth else "hdr")] = preview_grid(p, rw, rh, depth=is_depth)
                    summary_path = (local / "summary.json") if (local / "summary.json").is_file() else None
                    file_digests = run.record_frame(
                        entry["frame"],
                        segment=segment,
                        replay_path=local / "replay.json",
                        raw_paths=[local / name for name in raw_files],
                        summary_path=summary_path,
                    )
                    run.write_manifest(status="in_progress")
                    for name in raw_files:
                        rw, rh = parse_raw_dims(name)
                        checks[name] = {"w": rw, "h": rh, **file_digests[name]}
                    entry["checks"] = checks
                    entry["files"] = file_digests

                    if args.compare_source:
                        for name in raw_files:
                            if "_replay_s_" in name:
                                rep = name.replace("_replay_s_", "_replay_")
                                if (local / rep).exists():
                                    b_src = (local / name).read_bytes()
                                    b_rep = (local / rep).read_bytes()
                                    exact = (b_src == b_rep)
                                    g_src = preview_grid(local / name, *parse_raw_dims(name), depth=False)
                                    g_rep = preview_grid(local / rep, *parse_raw_dims(rep), depth=False)
                                    rmse = math.sqrt(statistics.mean((a - b) ** 2 for a, b in zip(g_src, g_rep))) / 255.0
                                    entry["source_compare"] = {
                                        "source": name,
                                        "replay": rep,
                                        "byte_identical": exact,
                                        "normalized_rmse": round(rmse, 6),
                                    }

                    alignment = {}
                    offsets = {}
                    min_h = min(heights)
                    for (rh, ch), g in grids.items():
                        if rh != min_h and (min_h, ch) in grids:
                            ref = grids[(min_h, ch)]
                            peak = 1.0 if ch == "depth" else 255.0
                            rmse = math.sqrt(statistics.mean((a - b) ** 2 for a, b in zip(ref, g))) / peak
                            alignment[f"{rh}_{ch}_rmse"] = round(rmse, 6)
                            offsets[f"{rh}_{ch}"] = list(best_grid_offset(ref, g, depth=(ch == "depth")))
                    entry["cross_tier_normalized_rmse"] = alignment
                    entry["best_grid_offset_xy"] = offsets

                report["frames"].append(entry)
                step(f"{segment} done (files={len(files)})")
                run.complete_device_segment(
                    segment,
                    lambda s=seg_dir: root(f"rm -rf {shlex.quote(s)}"),
                    allow_unrecorded=bool(args.probe),
                )
    except Exception as exc:
        extra_cleanup = getattr(exc, "stage_cleanup_errors", None)
        if extra_cleanup:
            stage_cleanup_errors.extend(extra_cleanup)
        report["error"] = str(exc)
        run.fail_pending_device_segments(str(exc))
        step(f"ERROR: {exc}")
    finally:
        recovery_errors = []
        writer_stopped = False
        try:
            try:
                stop_rendering()
            except Exception as exc:
                recovery_errors.append(f"stop_rendering: {exc}")
            else:
                writer_stopped = (proc is None) or (proc.poll() is not None)
                if writer_stopped and run.has_deferred_unwritten_segments:
                    writer_stopped = confirm_process_stopped(
                        lambda c: shell(c, timeout=30),
                        PACKAGE,
                        force_stop=False,
                    )
            try:
                control = Path(ctrl) / "session-control.json"
                report["recovery"] = json.loads(control.read_text())["recovery"] if control.exists() else None
            except Exception as exc:
                recovery_errors.append(f"read_recovery: {exc}")
                report["recovery"] = None
        finally:
            run.reconcile_deferred_unwritten_segments(
                lambda c: root(c, timeout=60),
                writer_stopped=writer_stopped,
            )
            preserve_base = preserve_device_files or run.should_preserve_device_base
            if created and preserve_base:
                report["preserved_device_dir"] = base
            elif created and not preserve_base:
                try:
                    root("rm -rf " + shlex.quote(base))
                except Exception as exc:
                    recovery_errors.append(f"cleanup_base: {exc}")
            try:
                apply(originals)
            except Exception as exc:
                recovery_errors.append(f"restore_props: {exc}")
            if stage_cleanup_errors:
                report["stage_cleanup_errors"] = stage_cleanup_errors
                recovery_errors.append(f"stage_cleanup: {len(stage_cleanup_errors)} dir(s) uncleaned")
            try:
                base_ok = True if preserve_base else (root("test ! -e " + shlex.quote(base) + " && echo absent") == "absent")
                report["restored"] = (
                    not recovery_errors
                    and all(shell("getprop " + k) == v for k, v in originals.items())
                    and base_ok
                    and not shell("pidof " + PACKAGE + " || true")
                    and (report.get("recovery") or {}).get("status") == "reported_complete"
                )
            except Exception as exc:
                recovery_errors.append(f"verify_restore: {exc}")
                report["restored"] = False
            if recovery_errors:
                report["recovery_error"] = "; ".join(recovery_errors)
                report["restored"] = False
            expected_n = args.burst if args.burst else (prior_frame_count + args.frames)
            ok = bool(report.get("restored") and not report.get("error") and not preserve_base and len(report["frames"]) == expected_n)
            run.finalize(ok=ok)
            report = run.write_report(report)
            run.close()
    print(json.dumps({k: v for k, v in report.items() if k not in ("recovery", "steps")}, ensure_ascii=False), flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("serial")
    ap.add_argument("--so", default=None, help="Path to gray-layer .so (omit to use platform default layer)")
    ap.add_argument("--scene", default="新手城", help="Scene label stored in report.json for dataset release")
    ap.add_argument("--sig", default=DEFAULT_SIG, help="Target render-pass signature prefix or fmt rule")
    ap.add_argument("--heights", default="540,720,1080,1440", help="Comma-separated target heights")
    ap.add_argument("--atts", default="0,4", help="Comma-separated attachment indices to read back (0=Lit HDR, 4=Depth)")
    ap.add_argument("--probe", action="store_true", help="Read-only command-stream probe without injecting replay")
    ap.add_argument("--compare-source", action="store_true", help="Replay at native height and compare with same-frame source HDR")
    ap.add_argument("--keep-presents", action="store_true", help="Also pull raw swapchain present frames per segment")
    ap.add_argument("--stay-title", action="store_true", help="Capture on 3D title screen without tapping Enter Game")
    ap.add_argument("--enter-wait", type=float, default=70.0, help="Seconds to wait for title screen after launch")
    ap.add_argument("--enter-tap", default="0.5,0.896", help="Fractional landscape coordinates x,y for Enter Game button")
    ap.add_argument("--ingame-wait", type=float, default=22.0, help="Seconds to wait after tapping Enter Game")
    ap.add_argument("--frames", type=int, default=1, help="Number of replay segments to capture (non-burst mode)")
    ap.add_argument("--burst", type=int, default=0, help="Capture N consecutive frames in one continuous burst")
    ap.add_argument("--burst-motion", choices=["pan", "walk", "combat", "static"], default="pan", help="Touch motion profile during continuous burst")
    ap.add_argument("--pre-walk", type=int, default=0, help="Joystick walk steps to reposition before capture")
    ap.add_argument("--interval", type=float, default=6.0, help="Seconds between segments")
    ap.add_argument("--walk", action="store_true", help="Short joystick move between segments")
    ap.add_argument("--n", type=int, default=16, help="Framedump segment present budget")
    ap.add_argument("--session-seconds", type=int, default=360, help="Managed gray-layer session timeout")
    ap.add_argument("--out", default=None, help="Parent output directory (default: $PF_JOB_OUT)")
    ap.add_argument("--run-dir", default=None, help="Explicit exclusive run directory (refuses if already exists unless --resume)")
    ap.add_argument("--resume", default=None, help="Resume an existing capture run (run_id or run directory)")
    args = ap.parse_args()

    try:
        args.heights = tuple(int(h) for h in args.heights.split(",") if h)
        tx, ty = (float(v) for v in args.enter_tap.split(",", 1))
        args.enter_tap = (tx, ty)
    except ValueError:
        ap.error("invalid --heights or --enter-tap")
    if not 1 <= len(args.heights) <= 8 or any(not 64 <= h <= 8192 for h in args.heights):
        ap.error("invalid --heights range")
    if not 1 <= args.session_seconds <= 3600 or args.frames < 1:
        ap.error("invalid --session-seconds or --frames")
    if args.burst < 0 or args.burst > 36000:
        ap.error("invalid --burst count")
    if args.burst and (args.probe or args.compare_source):
        ap.error("--burst cannot be combined with --probe or --compare-source")

    if not replay.lock_fds():
        os.execv(
            replay.PF,
            [replay.PF, "lease", "--serial", args.serial, "--", sys.executable, "-I", str(Path(__file__).resolve()), *sys.argv[1:]],
        )

    out_root = args.out or os.environ.get("PF_JOB_OUT")
    try:
        run = CaptureRun.open(
            out_root=out_root,
            prefix="yh_replay",
            script="yh_replay.py",
            package=PACKAGE,
            run_dir=args.run_dir,
            resume=args.resume,
            device_parent=f"/data/data/{PACKAGE}/files",
            device_prefix="yh_replay",
            allow_empty_dir=False,
            metadata=_capture_metadata(args),
            allow_resume=not bool(args.burst),
        )
    except CaptureRunError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    def stop(_signum, _frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        raise RuntimeError("capture interrupted")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    return capture(args, run)


if __name__ == "__main__":
    sys.exit(main())
