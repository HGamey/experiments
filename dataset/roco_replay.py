#!/usr/bin/env python3
"""Capture multi-resolution native GLES replay channels of a logged-in Roco Kingdom World session via managed device lease."""
import argparse
from array import array
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from capture_run import (
    CaptureRun,
    CaptureRunError,
    device_sha256_files,
    list_device_dir,
    sha256_file as _capture_sha256,
    verify_pulled_files,
)
import gi_replay as replay

PACKAGE = "com.tencent.nrc"
GLES_SO_NAME = "libGLES_layer_refknobs.so"
GLES_STATE = "/data/local/tmp/gles_layer_state"
DEFAULT_SIG = "gles_ue4_forward"
DEFAULT_HEIGHTS = (540, 720, 1080, 1440)
ATTACHMENT_ROLES = {"t0": "tonemapped", "l0": "lit_hdr", "g3": "depth"}
REQUIRED_CHANNELS = ("tonemapped", "lit_hdr", "depth")
REQUIRED_COMPARE_KEYS = ("p02_c0", "p02_c1", "p06_c0", "p22_c0")


def adb(serial, *args, binary=False, timeout=90):
    result = subprocess.run(
        ["adb", "-s", serial, *args],
        check=True,
        capture_output=True,
        timeout=timeout,
        pass_fds=replay.lock_fds(),
    )
    return result.stdout if binary else result.stdout.decode(errors="replace").strip()


def pull_files(serial, directory, local, names):
    if not names:
        return set()
    command = shlex.join(["tar", "-cf", "-", "-C", directory, *names]) + " | gzip -1"
    with subprocess.Popen(
        ["adb", "-s", serial, "exec-out", "su -c " + shlex.quote(command)],
        stdout=subprocess.PIPE,
        pass_fds=replay.lock_fds(),
    ) as source:
        try:
            subprocess.run(["tar", "-C", str(local), "-xzf", "-"], stdin=source.stdout, check=True, timeout=240)
            if source.wait(timeout=15):
                raise RuntimeError("device archive failed")
        finally:
            source.stdout.close()
            if source.poll() is None:
                source.kill()
    return {p.name for p in local.iterdir() if p.is_file()}


def landscape_size(serial):
    out = adb(serial, "shell", "wm size")
    for line in reversed(out.splitlines()):
        if "size:" in line:
            part = line.split("size:", 1)[1].strip()
            if "x" in part:
                a, b = (int(x) for x in part.split("x", 1))
                return (max(a, b), min(a, b))
    return (2376, 1080)


def parse_raw_meta(name):
    """Parse f{frame}_replay_{stage}_a{att}_{W}x{H}.raw -> (channel, w, h)."""
    stem = name.rsplit(".", 1)[0]
    parts = stem.split("_")
    wh = parts[-1]
    w, h = (int(x) for x in wh.split("x", 1))
    key = parts[-3] + parts[-2].lstrip("a")
    return ATTACHMENT_ROLES.get(key, key), w, h


def check_raw(path, width, height, channel):
    pixels = width * height
    if path.stat().st_size != pixels * 4:
        raise ValueError(f"{path.name}: expected {pixels * 4} bytes, got {path.stat().st_size}")
    words = array("I")
    with path.open("rb") as raw:
        words.fromfile(raw, pixels)
    if sys.byteorder != "little":
        words.byteswap()
    if channel == "depth":
        first = words[0] & 0xFFFFFF
        if all((v & 0xFFFFFF) == first for v in words):
            raise ValueError(f"{path.name}: constant D24 depth {first}")
        nonzero_stencil = sum(1 for v in words if (v >> 24) != 0)
        if nonzero_stencil:
            raise ValueError(f"{path.name}: {nonzero_stencil} nonzero stencil pixels")
    elif channel == "lit_hdr":
        if not any(words) or min(words) == max(words):
            raise ValueError(f"{path.name}: constant HDR color")
        nonfinite = sum(
            1 for v in words
            if (v & 0x7C0) == 0x7C0 or (v & 0x3E0000) == 0x3E0000 or (v & 0xF8000000) == 0xF8000000
        )
        if nonfinite:
            raise ValueError(f"{path.name}: {nonfinite} nonfinite B10G11R11 HDR pixels")
    elif channel == "tonemapped":
        if not any(words) or min(words) == max(words):
            raise ValueError(f"{path.name}: constant RGBA8 tonemapped color")


def preview_grid(path, width, height, channel):
    """Sample a 128x58 normalized pixel grid for cross-tier alignment QC."""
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
                if channel == "depth":
                    values.append((pixel & 0xFFFFFF) / 0xFFFFFF)
                elif channel == "lit_hdr":
                    values.extend((
                        tone(pixel & 2047, 6),
                        tone((pixel >> 11) & 2047, 6),
                        tone(pixel >> 22, 5),
                    ))
                else:
                    values.extend((pixel & 0xFF, (pixel >> 8) & 0xFF, (pixel >> 16) & 0xFF))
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


def phonefarm_supports_gles_api():
    """Probe whether the installed phonefarm binary accepts --api on gray-layer session."""
    try:
        res = subprocess.run(
            [
                replay.PF, "gray-layer", "session",
                "--api", "invalid_probe_api",
                "--mode", "probe",
                "--package", "com.example.probe",
                "--serial", "PROBE",
                "--out", "/tmp/unused",
            ],
            capture_output=True, text=True, timeout=15,
        )
        combined = (res.stdout or "") + "\n" + (res.stderr or "")
        return "unsupported --api" in combined
    except (OSError, subprocess.SubprocessError):
        return False


TERMINAL_ACTION_STATUSES = ("completed", "failed", "rejected", "not_executed", "unknown")


def run_managed_action(ctrl, req_path, request_id, proc=None, timeout=180.0):
    """Submit a managed phonefarm session-action and poll session-status until terminal."""
    code, rec = replay.ab.pf_json(
        replay.PF, "gray-layer", "session-action", "--out", ctrl, "--request", str(req_path), "--json"
    )
    deadline = time.monotonic() + timeout
    while code == 0 and rec.get("status") not in TERMINAL_ACTION_STATUSES:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"managed session exited while waiting for {request_id} (last={rec})")
        if time.monotonic() >= deadline:
            raise RuntimeError(f"managed action {request_id} timed out (last={rec})")
        time.sleep(1)
        code, rec = replay.ab.pf_json(
            replay.PF, "gray-layer", "session-status", "--out", ctrl, "--request-id", request_id, "--json"
        )
    return code, rec


def validate_segment(segment, local, heights, compare_source, acquired_files=None):
    """Validate replay.json, replay_summary.json, all requested tiers x channels, GL errors, and source compare."""
    if acquired_files is not None:
        for req_meta in ("replay.json", "replay_summary.json"):
            if req_meta not in acquired_files:
                raise RuntimeError(f"{segment}: {req_meta} was not acquired in this run")
    manifest = json.loads((local / "replay.json").read_text())
    summary = json.loads((local / "replay_summary.json").read_text())
    if not manifest.get("fence_ok"):
        raise RuntimeError(f"{segment}: fence_ok is false: {manifest} / {summary}")
    gl_errors = summary.get("gl_errors")
    if gl_errors != 0:
        raise RuntimeError(f"{segment}: replay_summary reported gl_errors={gl_errors!r}")

    raw_files = [f for f in manifest.get("files", []) if f.endswith(".raw")]
    if not raw_files:
        raise RuntimeError(f"{segment}: replay.json listed no raw files")

    grids = {}
    checks = {}
    file_digests = {}
    seen_pairs = set()
    for name in raw_files:
        if acquired_files is not None and name not in acquired_files:
            raise RuntimeError(f"{segment}: listed raw file not acquired in this run: {name}")
        ch, rw, rh = parse_raw_meta(name)
        p = local / name
        if not p.is_file():
            raise RuntimeError(f"{segment}: listed raw file missing on disk: {name}")
        check_raw(p, rw, rh, ch)
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        sz = p.stat().st_size
        checks[name] = {"channel": ch, "w": rw, "h": rh, "bytes": sz, "sha256": sha}
        file_digests[name] = {"bytes": sz, "sha256": sha}
        seen_pairs.add((rh, ch))
        grids[(rh, ch)] = preview_grid(p, rw, rh, ch)

    missing = [(h, ch) for h in heights for ch in REQUIRED_CHANNELS if (h, ch) not in seen_pairs]
    if missing:
        desc = ", ".join(f"{h}p/{ch}" for h, ch in missing)
        raise RuntimeError(f"{segment}: missing requested tier/channel outputs: {desc}")

    if compare_source:
        cmp_obj = summary.get("compare")
        if not isinstance(cmp_obj, dict):
            raise RuntimeError(f"{segment}: --compare-source requested but summary.compare is missing")
        invalid_cmp = [k for k in REQUIRED_COMPARE_KEYS if not (isinstance(cmp_obj.get(k), dict) and cmp_obj[k].get("valid") is True)]
        if invalid_cmp:
            raise RuntimeError(f"{segment}: --compare-source invalid/missing compare entries: {', '.join(invalid_cmp)}")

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

    entry = {
        "segment": segment,
        "frame": int(manifest["frame"]),
        "replay": manifest,
        "summary": summary,
        "checks": checks,
        "files": file_digests,
        "cross_tier_normalized_rmse": alignment,
        "best_grid_offset_xy": offsets,
    }
    if compare_source and "compare" in summary:
        entry["source_compare"] = summary["compare"]
    return entry


def _capture_metadata(args):
    heights = (720,) if args.compare_source else args.heights
    # Match phonefarm::graylayer::gles_layer_so_path_with precedence:
    # explicit --so > job-pinned PF_GRAY_LAYER_SO > host-level PF_GLES_LAYER_SO.
    so_path = (
        (getattr(args, "so", None) or "").strip()
        or (os.environ.get("PF_GRAY_LAYER_SO") or "").strip()
        or (os.environ.get("PF_GLES_LAYER_SO") or "").strip()
        or None
    )
    so_sha256 = _capture_sha256(Path(so_path))[1] if so_path and Path(so_path).is_file() else None
    return {
        "scene": args.scene,
        "heights": list(heights),
        "sig": DEFAULT_SIG,
        "so_sha256": so_sha256,
        "compare_source": bool(args.compare_source),
    }


def capture(args, out):
    if isinstance(out, CaptureRun):
        run = out
    else:
        try:
            run = CaptureRun.open(
                run_dir=Path(out),
                resume=getattr(args, "resume", None),
                prefix="roco_replay",
                script="roco_replay.py",
                package=PACKAGE,
                device_parent=f"/storage/emulated/0/Android/data/{PACKAGE}/files",
                device_prefix="roco_replay",
                allow_empty_dir=True,
                metadata=_capture_metadata(args),
            )
        except CaptureRunError as exc:
            print(
                json.dumps({"error": str(exc), "restored": True}, ensure_ascii=False),
                flush=True,
            )
            return 1
    out = run.run_dir
    use_session = (not args.direct_mount) and phonefarm_supports_gles_api()
    ctrl_name = f"{out.name}_control" if run.resumed_count == 0 else f"{out.name}_control_r{run.resumed_count}"
    ctrl_path = out.parent / ctrl_name
    if use_session and ctrl_path.exists() and any(ctrl_path.iterdir()):
        run.finalize(ok=False)
        run.close()
        print(
            json.dumps(
                {"error": f"control directory already exists and is non-empty: {ctrl_path}", "restored": True},
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 1

    serial = args.serial

    def shell(cmd, timeout=90):
        return adb(serial, "shell", cmd, timeout=timeout)

    def root(cmd, timeout=90):
        return shell("su -c " + shlex.quote(cmd), timeout=timeout)

    base = run.device_base
    heights = (720,) if args.compare_source else args.heights
    ctrl = str(ctrl_path)

    props = {
        "debug.knobs.gles_target": PACKAGE,
        "debug.knobs.gles_replay": "1",
        "debug.knobs.gles_replay_base": base,
        "debug.knobs.gles_replay_go": "",
        "debug.knobs.gles_replay_heights": ",".join(map(str, heights)),
        "debug.knobs.gles_replay_compare": "1" if args.compare_source else "0",
        "debug.knobs.gles_replay_fmt": "platform",
        "debug.knobs.gles_replay_trace": "0",
        "debug.knobs.gles_replay_ext_msaa": "1",
    }
    originals = {}
    orig_gles_layers = None

    def apply(values):
        shell(" && ".join(f"setprop {k} {shlex.quote(v)}" for k, v in values.items()))

    report = {
        "run_id": run.run_id,
        "package": PACKAGE,
        "sig": DEFAULT_SIG,
        "pass_signature": DEFAULT_SIG,
        "api": "gles",
        "samples": 4,
        "row_order": "top_first",
        "attachment_roles": dict(ATTACHMENT_ROLES),
        "compare_source": args.compare_source,
        "heights": list(heights),
        "height_tiers": list(heights),
        "scene": args.scene,
        "frames": [],
        "steps": [],
    }
    if run.metadata and run.metadata.get("so_sha256") is not None:
        report["so_sha256"] = run.metadata["so_sha256"]
    if run.resumed_count > 0 and (out / "report.json").is_file():
        try:
            prev_report = json.loads((out / "report.json").read_text(encoding="utf-8"))
            if isinstance(prev_report.get("frames"), list):
                report["frames"] = list(prev_report["frames"])
        except (OSError, ValueError):
            pass
    prior_frames = len(report["frames"])

    def step(msg):
        report["steps"].append({"t": round(time.time(), 1), "msg": msg})
        print(msg, flush=True)

    proc = None
    session_info = None
    owned_base = False
    owned_installed = None
    owned_staging = None
    owned_props = False
    owned_gles_layers = False
    owned_app_launched = False
    owned_markers = False
    marker_paths = (
        f"/storage/emulated/0/Android/data/{PACKAGE}/files/gles_layer_out.json",
        f"/data/data/{PACKAGE}/gles_layer_out.json",
    )

    def read_marker():
        for p in marker_paths:
            txt = root(f"cat {shlex.quote(p)} 2>/dev/null || true")
            if txt:
                try:
                    return json.loads(txt)
                except ValueError:
                    return None
        return None

    try:
        if use_session:
            ctrl_path.mkdir(parents=True, exist_ok=True)
            with (ctrl_path / "control.log").open("w") as log:
                sess_cmd = [
                    replay.PF, "gray-layer", "session",
                    "--api", "gles",
                    "--package", PACKAGE,
                    "--serial", serial,
                    "--mode", "replay",
                    "--out", ctrl,
                    "--max-seconds", str(args.session_seconds),
                    "--knob", "gles_replay_heights=" + ",".join(map(str, heights)),
                    "--knob", "gles_replay_compare=" + ("1" if args.compare_source else "0"),
                    "--knob", "gles_replay_fmt=platform",
                    "--knob", "gles_replay_trace=0",
                    "--knob", "gles_replay_ext_msaa=1",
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
                    session_info = state
                    break
                time.sleep(1)
            else:
                raise RuntimeError("GLES gray session failed to become ready")
            owned_app_launched = True
            step("session ready (phonefarm --api gles --mode replay)")
        else:
            # Strict fail-closed preflight BEFORE mutating any device state.
            if not args.so or not Path(args.so).is_file():
                raise RuntimeError("direct GLES mount requires --so pointing to libGLES_layer_refknobs.so")
            orig_gles_layers = shell("getprop debug.gles.layers")
            if orig_gles_layers:
                raise RuntimeError(f"debug.gles.layers already set to {orig_gles_layers!r}; refusing overwrite")
            originals = {k: shell("getprop " + k) for k in props}

            dump = shell("dumpsys package " + PACKAGE)
            legacy_dirs = [
                line.strip().split("legacyNativeLibraryDir=", 1)[1]
                for line in dump.splitlines()
                if "legacyNativeLibraryDir=" in line
            ]
            if len(legacy_dirs) != 1 or not legacy_dirs[0].startswith("/"):
                raise RuntimeError("could not resolve legacyNativeLibraryDir for " + PACKAGE)
            ndir = legacy_dirs[0] + "/arm64"
            cand_installed = ndir + "/" + GLES_SO_NAME
            cand_staging = f"/data/local/tmp/roco-gles-{run.device_tag}-{os.getpid()}"
            if root("test ! -e " + shlex.quote(cand_installed) + " && echo absent") != "absent":
                raise RuntimeError(f"target already has {cand_installed}; refusing overwrite")
            if root("test ! -e " + shlex.quote(cand_staging) + " && echo absent") != "absent":
                raise RuntimeError(f"staging path already exists: {cand_staging}")
            if root("test ! -e " + shlex.quote(base) + " && echo absent") != "absent":
                raise RuntimeError(f"replay output directory already exists: {base}")
            for mp in marker_paths:
                if root("test ! -e " + shlex.quote(mp) + " && echo absent") != "absent":
                    raise RuntimeError(f"pre-existing GLES marker {mp}; refusing overwrite")

            resolved = [line.strip() for line in shell("cmd package resolve-activity --brief " + PACKAGE).splitlines() if line.strip()]
            if not resolved or "/" not in resolved[-1]:
                raise RuntimeError("could not resolve launcher activity for " + PACKAGE)
            comp = resolved[-1]

            # Preflight passed; mark each resource owned BEFORE mutating so partial failures still restore.
            owned_base = True
            owned_app_launched = True
            shell("am force-stop " + PACKAGE)
            owned_staging = cand_staging
            shell("mkdir -p " + shlex.quote(cand_staging))
            adb(serial, "push", args.so, f"{cand_staging}/{GLES_SO_NAME}")
            owned_installed = cand_installed
            root(
                f"cp {shlex.quote(cand_staging + '/' + GLES_SO_NAME)} {shlex.quote(cand_installed)} && "
                f"chmod 755 {shlex.quote(cand_installed)} && "
                f"chown system:system {shlex.quote(cand_installed)} && "
                f"chcon u:object_r:apk_data_file:s0 {shlex.quote(cand_installed)}"
            )
            owned_props = True
            apply(props)
            owned_gles_layers = True
            shell(f"setprop debug.gles.layers {shlex.quote(GLES_SO_NAME)}")
            owned_markers = True
            launch_t0 = time.monotonic()
            shell("am start -n " + shlex.quote(comp))
            step(f"direct GLES mount launched {comp}")

            # Wait for frames >= 30 then narrow debug.gles.layers=""
            narrowed = False
            deadline = launch_t0 + max(args.enter_wait, 28.0)
            while time.monotonic() < deadline:
                time.sleep(2)
                m = read_marker()
                if m and m.get("frames", 0) >= 30 and not narrowed:
                    shell("setprop debug.gles.layers ''")
                    narrowed = True
                    step(f"narrowed debug.gles.layers='' at frames={m['frames']}")
                    break
            if not narrowed:
                shell("setprop debug.gles.layers ''")
                raise RuntimeError("GLES layer marker did not reach frames>=30 before timeout")

        # Wait remaining title time and verify alive
        if use_session:
            time.sleep(args.enter_wait)
        else:
            rem = (launch_t0 + args.enter_wait) - time.monotonic()
            time.sleep(max(4.0, rem))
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
            enter_deadline = time.monotonic() + max(args.ingame_wait, 24.0)
            in_world = False
            retapped = False
            t0 = time.monotonic()
            while time.monotonic() < enter_deadline:
                time.sleep(2)
                if shell("pidof " + PACKAGE) != pid:
                    raise RuntimeError("game exited while entering world")
                m = read_marker()
                ld = int((m or {}).get("last_frame_draws", 0))
                if ld >= 120 and (time.monotonic() - t0) >= 8.0:
                    in_world = True
                    step(f"entered 3D world (last_frame_draws={ld})")
                    break
                if not retapped and (time.monotonic() - t0) >= 12.0 and ld < 100:
                    shell(f"input tap {tx} {ty}")
                    retapped = True
            (out / "ingame.png").write_bytes(adb(serial, "exec-out", "screencap -p", binary=True))
            step("in-game screen captured")
            if not in_world:
                raise RuntimeError("failed to confirm 3D scene entry (last_frame_draws never reached 120); saved ingame.png for diagnostics")

        existing_seg_nums = [
            int(m.group(1))
            for p in out.iterdir()
            if (m := re.fullmatch(r"seg_(\d+)", p.name))
        ]
        seg_base_idx = max(prior_frames, max(existing_seg_nums, default=0))

        for i in range(args.frames):
            if i > 0:
                if args.walk:
                    w, h = landscape_size(serial)
                    # Gentle left-stick walk + right-side camera pan in novice area
                    jx, jy = int(w * 0.16), int(h * 0.76)
                    dirs = [
                        (0.0, -0.14),
                        (0.08, -0.10),
                        (-0.08, -0.10),
                        (0.10, 0.0),
                        (-0.10, 0.0),
                        (0.0, -0.12),
                    ]
                    dx, dy = dirs[(i - 1) % len(dirs)]
                    shell(f"input swipe {jx} {jy} {int(jx + w * dx)} {int(jy + h * dy)} 700")
                    if i % 2 == 0:
                        px, py = int(w * 0.68), int(h * 0.45)
                        pan = 0.12 if (i // 2) % 2 == 1 else -0.12
                        shell(f"input swipe {px} {py} {int(px + w * pan)} {py} 400")
                time.sleep(args.interval)
            if shell("pidof " + PACKAGE) != pid:
                raise RuntimeError("game exited before capture segment")

            segment = f"seg_{seg_base_idx + i + 1}"
            dev_label = run.device_segment_label(segment)
            local = run.reserve_segment_dir(segment)
            acquired_files = set()
            if use_session:
                req_path = ctrl_path / f"action_{dev_label}.json"
                request_id = f"replay-{dev_label}"
                ctrl_meta = session_info.get("controller") or {}
                req_doc = {
                    "schema": "phonefarm/gray-control-action@1",
                    "request_id": request_id,
                    "session_id": session_info["session_id"],
                    "actor_id": ctrl_meta.get("actor_id", "agent"),
                    "control_epoch": int(ctrl_meta.get("epoch", 1)),
                    "action": "replay",
                    "params": {
                        "label": dev_label,
                        "heights": list(heights),
                        "timeout_seconds": 60,
                    },
                }
                req_path.write_text(json.dumps(req_doc))
                step(f"triggered {segment} ({dev_label}) via managed session-action")
                act_code, act_res = run_managed_action(ctrl, req_path, request_id, proc=proc, timeout=180.0)
                if act_code != 0 or act_res.get("status") != "completed":
                    raise RuntimeError(f"{segment}: managed replay action failed: code={act_code} res={act_res}")
                art_dir = ctrl_path / "gray-control" / "artifacts" / f"replay-{dev_label}"
                if not art_dir.is_dir():
                    raise RuntimeError(f"{segment}: managed replay artifact directory missing: {art_dir}")
                for item in sorted(art_dir.iterdir()):
                    if item.is_file() and (item.name in ("replay.json", "replay_summary.json") or item.name.endswith(".raw")):
                        dst = local / item.name
                        try:
                            os.link(item, dst)
                        except OSError:
                            shutil.copy2(item, dst)
                        acquired_files.add(item.name)
            else:
                seg_dir = run.device_segment_dir(segment)
                run.mark_device_segment_pending(segment, seg_dir, local_dir=local)
                shell("setprop debug.knobs.gles_replay_go " + dev_label)
                step(f"triggered {segment} ({dev_label})")

                seg_deadline = time.monotonic() + 60
                files = []
                while time.monotonic() < seg_deadline:
                    files = root(f"ls {shlex.quote(seg_dir)} 2>/dev/null || true").split()
                    if "replay.json" in files and "replay_summary.json" in files:
                        files = list_device_dir(lambda c: root(c, timeout=60), seg_dir)
                        break
                    if shell("pidof " + PACKAGE) != pid:
                        raise RuntimeError(f"game exited during {segment}")
                    time.sleep(1)
                else:
                    raise RuntimeError(f"{segment} timed out; files={files}")

                acquired_files = pull_files(serial, seg_dir, local, files)

            entry = validate_segment(segment, local, heights, args.compare_source, acquired_files=acquired_files)
            raw_names = sorted(entry["files"])
            expected_sizes = {n: entry["checks"][n]["w"] * entry["checks"][n]["h"] * 4 for n in raw_names}
            if not use_session:
                verify_names = list(dict.fromkeys(
                    raw_names + [n for n in ("replay.json", "replay_summary.json") if n in files]
                ))
                seg_sha = device_sha256_files(lambda c: root(c, timeout=300), seg_dir, verify_names)
                verify_pulled_files(local, verify_names, expected_sizes=expected_sizes, expected_sha256=seg_sha)
            else:
                verify_pulled_files(local, raw_names, expected_sizes=expected_sizes)
            entry["device_segment"] = dev_label
            entry["files"] = run.record_frame(
                entry["frame"],
                segment=segment,
                replay_path=local / "replay.json",
                raw_paths=[local / name for name in raw_names],
                summary_path=local / "replay_summary.json",
            )
            run.write_manifest(status="in_progress")
            if not use_session:
                run.complete_device_segment(segment, lambda s=seg_dir: root(f"rm -rf {shlex.quote(s)}"))
            report["frames"].append(entry)
            step(f"{segment} done (frame={entry['frame']} files={len(entry['checks'])})")
    except Exception as exc:
        report["error"] = str(exc)
        run.fail_pending_device_segments(str(exc))
        step(f"ERROR: {exc}")
    finally:
        cleanup_errors = []

        def run_cleanup(name, fn):
            try:
                return fn()
            except Exception as exc:
                cleanup_errors.append(f"{name}: {exc}")
                return None

        if owned_app_launched:
            try:
                m = read_marker()
                if m is not None:
                    (out / "last-marker.json").write_text(json.dumps(m, indent=2))
                pid = report.get("pid") or shell("pidof " + PACKAGE + " || true")
                if pid and pid.isdigit():
                    (out / "replay.log").write_text(
                        adb(serial, "logcat", "-d", "--pid=" + pid, "-s", "gles_refknobs:I", "gles_replay:I", "*:S")[-200000:]
                    )
            except (OSError, subprocess.SubprocessError) as exc:
                report["diagnostics_error"] = str(exc)

        if proc:
            def stop_session():
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
                proc.wait(timeout=125)
                control = Path(ctrl) / "session-control.json"
                report["recovery"] = json.loads(control.read_text())["recovery"] if control.exists() else None
            run_cleanup("stop_session", stop_session)
        else:
            if owned_gles_layers:
                run_cleanup("restore_gles_layers", lambda: shell(f"setprop debug.gles.layers {shlex.quote(orig_gles_layers or '')}"))
            if owned_app_launched:
                run_cleanup("force_stop", lambda: shell("am force-stop " + PACKAGE))
            if owned_installed:
                run_cleanup("remove_installed_so", lambda: root("rm -f " + shlex.quote(owned_installed)))
            if owned_staging:
                run_cleanup("remove_staging", lambda: root("rm -rf " + shlex.quote(owned_staging)))

        preserve_base = run.should_preserve_device_base
        if owned_base and not preserve_base:
            run_cleanup("remove_base", lambda: root("rm -rf " + shlex.quote(base)))
        elif owned_base and preserve_base:
            report["preserved_device_dir"] = base
        if owned_markers:
            for idx, mp in enumerate(marker_paths):
                run_cleanup(f"remove_marker_{idx}", lambda p=mp: root("rm -f " + shlex.quote(p)))
        if owned_props:
            for k, v in originals.items():
                run_cleanup(f"restore_prop:{k}", lambda key=k, val=v: shell(f"setprop {key} {shlex.quote(val)}"))

        def verify_restored():
            if cleanup_errors:
                return False
            if proc:
                return (report.get("recovery") or {}).get("status") == "reported_complete"
            if owned_gles_layers and shell("getprop debug.gles.layers") != (orig_gles_layers or ""):
                return False
            if owned_props and not all(shell("getprop " + k) == v for k, v in originals.items()):
                return False
            if owned_base and not preserve_base and root("test ! -e " + shlex.quote(base) + " && echo absent") != "absent":
                return False
            if owned_app_launched and shell("pidof " + PACKAGE + " || true"):
                return False
            if owned_installed and root("test ! -e " + shlex.quote(owned_installed) + " && echo absent") != "absent":
                return False
            if owned_staging and root("test ! -e " + shlex.quote(owned_staging) + " && echo absent") != "absent":
                return False
            if owned_markers and not all(root("test ! -e " + shlex.quote(mp) + " && echo absent") == "absent" for mp in marker_paths):
                return False
            return True

        verified = run_cleanup("verify_restored", verify_restored)
        if cleanup_errors:
            report["cleanup_errors"] = cleanup_errors
        report["restored"] = bool(verified) and not cleanup_errors
        ok = bool(report.get("restored") and not report.get("error") and not preserve_base and len(report["frames"]) >= prior_frames + args.frames)
        run.finalize(ok=ok)
        report = run.write_report(report)
        run.close()

    print(json.dumps({k: v for k, v in report.items() if k not in ("recovery", "steps", "run_files")}, ensure_ascii=False), flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("serial")
    ap.add_argument("--so", default=None, help="Path to libGLES_layer_refknobs.so")
    ap.add_argument("--scene", default="新手湖", help="Scene label stored in report.json for dataset release")
    ap.add_argument("--heights", default="540,720,1080,1440", help="Comma-separated target heights")
    ap.add_argument("--compare-source", action="store_true", help="Replay at native 720p and compare with game output")
    ap.add_argument("--direct-mount", action="store_true", help="Mount GLES layer directly inside lease instead of phonefarm --api gles")
    ap.add_argument("--stay-title", action="store_true", help="Capture on title screen without tapping Enter Game")
    ap.add_argument("--enter-wait", type=float, default=32.0, help="Seconds to wait for title screen after launch")
    ap.add_argument("--enter-tap", default="0.50,0.75", help="Fractional landscape coordinates x,y for Enter Game")
    ap.add_argument("--ingame-wait", type=float, default=20.0, help="Seconds to wait after tapping Enter Game")
    ap.add_argument("--frames", type=int, default=1, help="Number of replay segments to capture")
    ap.add_argument("--interval", type=float, default=4.0, help="Seconds between segments")
    ap.add_argument("--walk", action="store_true", help="Gentle movement/pan between segments in novice area")
    ap.add_argument("--session-seconds", type=int, default=360, help="Managed gray-layer session timeout")
    ap.add_argument("--out", default=None, help="Output root directory (defaults to PF_JOB_OUT); creates exclusive roco_replay_<run_id>")
    ap.add_argument("--run-dir", default=None, help="Explicit exclusive run directory (refused if it already exists unless --resume is set)")
    ap.add_argument("--resume", default=None, help="Explicitly resume an existing owned run by run_id or directory path")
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

    if not replay.lock_fds():
        os.execv(
            replay.PF,
            [replay.PF, "lease", "--serial", args.serial, "--", sys.executable, "-I", str(Path(__file__).resolve()), *sys.argv[1:]],
        )

    out_root = args.out or os.environ.get("PF_JOB_OUT")
    if not out_root and not args.run_dir and not args.resume:
        ap.error("--out, --run-dir, --resume, or PF_JOB_OUT is required")
    try:
        run = CaptureRun.open(
            out_root=out_root,
            prefix="roco_replay",
            script="roco_replay.py",
            package=PACKAGE,
            run_dir=args.run_dir,
            resume=args.resume,
            device_parent=f"/storage/emulated/0/Android/data/{PACKAGE}/files",
            device_prefix="roco_replay",
            allow_empty_dir=False,
            metadata=_capture_metadata(args),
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
