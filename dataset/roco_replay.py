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
import shlex
import signal
import statistics
import struct
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gi_replay as replay

PACKAGE = "com.tencent.nrc"
GLES_SO_NAME = "libGLES_layer_refknobs.so"
GLES_STATE = "/data/local/tmp/gles_layer_state"
DEFAULT_SIG = "gles_ue4_forward"
DEFAULT_HEIGHTS = (540, 720, 1080, 1440)
ATTACHMENT_ROLES = {"t0": "tonemapped", "l0": "lit_hdr", "g3": "depth"}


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
        return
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
    try:
        res = subprocess.run(
            [replay.PF, "gray-layer", "session", "--help"],
            capture_output=True, text=True, timeout=15,
        )
        return "--api" in (res.stdout + res.stderr)
    except (OSError, subprocess.SubprocessError):
        return False


def capture(args, out):
    serial = args.serial

    def shell(cmd):
        return adb(serial, "shell", cmd)

    def root(cmd):
        return shell("su -c " + shlex.quote(cmd))

    label = "roco_replay_" + str(time.time_ns())
    base = f"/storage/emulated/0/Android/data/{PACKAGE}/files/{label}"
    heights = (720,) if args.compare_source else args.heights
    ctrl = str(out / "control")
    use_session = (not args.direct_mount) and phonefarm_supports_gles_api()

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
    originals = {k: shell("getprop " + k) for k in props}
    orig_gles_layers = shell("getprop debug.gles.layers")

    def apply(values):
        shell(" && ".join(f"setprop {k} {shlex.quote(v)}" for k, v in values.items()))

    report = {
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

    def step(msg):
        report["steps"].append({"t": round(time.time(), 1), "msg": msg})
        print(msg, flush=True)

    proc = None
    created = False
    direct_installed = None
    direct_staging = None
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
        root("test ! -e " + shlex.quote(base))
        created = True
        if use_session:
            apply({k: v for k, v in props.items() if k != "debug.knobs.gles_target"})
            with (out / "control.log").open("w") as log:
                sess_cmd = [
                    replay.PF, "gray-layer", "session",
                    "--api", "gles",
                    "--package", PACKAGE,
                    "--serial", serial,
                    "--mode", "probe",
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
                raise RuntimeError("GLES gray session failed to become ready")
            step("session ready (phonefarm --api gles)")
        else:
            if not args.so or not Path(args.so).is_file():
                raise RuntimeError("direct GLES mount requires --so pointing to libGLES_layer_refknobs.so")
            if orig_gles_layers:
                raise RuntimeError(f"debug.gles.layers already set to {orig_gles_layers!r}; refusing overwrite")
            dump = shell("dumpsys package " + PACKAGE)
            legacy_dirs = [
                line.strip().split("legacyNativeLibraryDir=", 1)[1]
                for line in dump.splitlines()
                if "legacyNativeLibraryDir=" in line
            ]
            if len(legacy_dirs) != 1 or not legacy_dirs[0].startswith("/"):
                raise RuntimeError("could not resolve legacyNativeLibraryDir for " + PACKAGE)
            ndir = legacy_dirs[0] + "/arm64"
            direct_installed = ndir + "/" + GLES_SO_NAME
            direct_staging = f"/data/local/tmp/roco-gles-{os.getpid()}"
            comp = shell("cmd package resolve-activity --brief " + PACKAGE).splitlines()[-1].strip()
            shell("am force-stop " + PACKAGE)
            for mp in marker_paths:
                root("rm -f " + shlex.quote(mp))
            shell("mkdir -p " + shlex.quote(direct_staging))
            adb(serial, "push", args.so, f"{direct_staging}/{GLES_SO_NAME}")
            root(
                f"cp {shlex.quote(direct_staging + '/' + GLES_SO_NAME)} {shlex.quote(direct_installed)} && "
                f"chmod 755 {shlex.quote(direct_installed)} && "
                f"chown system:system {shlex.quote(direct_installed)} && "
                f"chcon u:object_r:apk_data_file:s0 {shlex.quote(direct_installed)}"
            )
            apply(props)
            shell(f"setprop debug.gles.layers {shlex.quote(GLES_SO_NAME)}")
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
            if not in_world:
                step("proceeding after ingame_wait (check ingame.png)")
            (out / "ingame.png").write_bytes(adb(serial, "exec-out", "screencap -p", binary=True))
            step("in-game screen captured")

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

            segment = f"seg_{i + 1}"
            seg_dir = base + "/" + segment
            shell("setprop debug.knobs.gles_replay_go " + segment)
            step(f"triggered {segment}")

            seg_deadline = time.monotonic() + 60
            files = []
            while time.monotonic() < seg_deadline:
                files = root(f"ls {shlex.quote(seg_dir)} 2>/dev/null || true").split()
                if "replay.json" in files and "replay_summary.json" in files:
                    break
                if shell("pidof " + PACKAGE) != pid:
                    raise RuntimeError(f"game exited during {segment}")
                time.sleep(1)
            else:
                raise RuntimeError(f"{segment} timed out; files={files}")

            local = out / segment
            local.mkdir(exist_ok=True)
            pull_files(serial, seg_dir, local, files)
            manifest = json.loads((local / "replay.json").read_text())
            summary = json.loads((local / "replay_summary.json").read_text())
            if not manifest.get("fence_ok"):
                raise RuntimeError(f"{segment}: fence_ok is false: {manifest} / {summary}")

            raw_files = [f for f in manifest.get("files", []) if f.endswith(".raw")]
            if not raw_files:
                raise RuntimeError(f"{segment}: replay.json listed no raw files")

            grids = {}
            checks = {}
            file_digests = {}
            for name in raw_files:
                ch, rw, rh = parse_raw_meta(name)
                p = local / name
                check_raw(p, rw, rh, ch)
                sha = hashlib.sha256(p.read_bytes()).hexdigest()
                sz = p.stat().st_size
                checks[name] = {"channel": ch, "w": rw, "h": rh, "bytes": sz, "sha256": sha}
                file_digests[name] = {"bytes": sz, "sha256": sha}
                grids[(rh, ch)] = preview_grid(p, rw, rh, ch)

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
            if args.compare_source and "compare" in summary:
                entry["source_compare"] = summary["compare"]
            report["frames"].append(entry)
            step(f"{segment} done (frame={manifest['frame']} files={len(raw_files)})")
            root(f"rm -rf {shlex.quote(seg_dir)}")
    except Exception as exc:
        report["error"] = str(exc)
        step(f"ERROR: {exc}")
    finally:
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
        try:
            if proc:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
                proc.wait(timeout=125)
                control = Path(ctrl) / "session-control.json"
                report["recovery"] = json.loads(control.read_text())["recovery"] if control.exists() else None
            else:
                shell(f"setprop debug.gles.layers {shlex.quote(orig_gles_layers)}")
                shell("am force-stop " + PACKAGE)
                if direct_installed:
                    root("rm -f " + shlex.quote(direct_installed))
                if direct_staging:
                    root("rm -rf " + shlex.quote(direct_staging))
        finally:
            if created:
                root("rm -rf " + shlex.quote(base))
            apply(originals)
            so_ok = (not direct_installed) or (
                root("test ! -e " + shlex.quote(direct_installed) + " && echo absent") == "absent"
            )
            sess_ok = (not use_session) or ((report.get("recovery") or {}).get("status") == "reported_complete")
            report["restored"] = (
                shell("getprop debug.gles.layers") == orig_gles_layers
                and all(shell("getprop " + k) == v for k, v in originals.items())
                and root("test ! -e " + shlex.quote(base) + " && echo absent") == "absent"
                and not shell("pidof " + PACKAGE + " || true")
                and so_ok
                and sess_ok
            )
            (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))

    print(json.dumps({k: v for k, v in report.items() if k not in ("recovery", "steps")}, ensure_ascii=False), flush=True)
    return 0 if report.get("restored") and not report.get("error") and len(report["frames"]) == args.frames else 1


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
    ap.add_argument("--out", default=None, help="Output root directory (defaults to PF_JOB_OUT)")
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
    if not out_root:
        ap.error("--out or PF_JOB_OUT is required")
    out = Path(out_root) / "roco_replay"
    out.mkdir(parents=True, exist_ok=True)

    def stop(_signum, _frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        raise RuntimeError("capture interrupted")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    return capture(args, out)


if __name__ == "__main__":
    sys.exit(main())
