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
    return (2800, 1272)


def check_raw(path, width, height, depth=False):
    pixels = width * height
    if path.stat().st_size != pixels * 4:
        raise ValueError(f"{path.name}: expected {pixels*4} bytes, got {path.stat().st_size}")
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
        nonfinite = sum(
            1 for v in words
            if (v & 0x7C0) == 0x7C0 or (v & 0x3E0000) == 0x3E0000 or (v & 0xF8000000) == 0xF8000000
        )
        if nonfinite:
            raise ValueError(f"{path.name}: {nonfinite} nonfinite B10G11R11 HDR pixels")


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


def parse_raw_dims(name):
    # f0000001234_replay_[s_]a0_1184x540.raw
    stem = name.rsplit(".", 1)[0]
    wh = stem.rsplit("_", 1)[-1]
    w, h = wh.split("x", 1)
    return int(w), int(h)


def capture(args, out):
    serial = args.serial

    def shell(cmd):
        return adb(serial, "shell", cmd)

    def root(cmd):
        return shell("su -c " + shlex.quote(cmd))

    label = "yh_replay_" + str(time.time_ns())
    base = f"/data/data/{PACKAGE}/files/{label}"
    heights = (792,) if args.compare_source else args.heights
    ctrl = str(out / "control")
    props = {
        "framedump": "1",
        "framedump_dir": base,
        "framedump_n": str(args.n),
        "framedump_slots": "2",
        "framedump_go": "",
        "framedump_replay": args.sig,
        "framedump_replay_heights": ",".join(map(str, heights)),
        "framedump_replay_atts": args.atts,
        "framedump_replay_probe": "1" if args.probe else "0",
        "framedump_replay_ref": "1" if args.compare_source else "0",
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
    report = {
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
        "frames": [],
        "steps": [],
    }

    def step(msg):
        report["steps"].append({"t": round(time.time(), 1), "msg": msg})
        print(msg, flush=True)

    proc = None
    created = False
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

            segment = f"seg_{i + 1}"
            seg_dir = base + "/" + segment
            shell("setprop debug.knobs.framedump_go " + segment)
            step(f"triggered {segment}")

            seg_deadline = time.monotonic() + 90
            files = []
            while time.monotonic() < seg_deadline:
                files = root(f"ls {shlex.quote(seg_dir)} 2>/dev/null || true").split()
                if "refused.json" in files:
                    raise RuntimeError(f"{segment} refused: " + root(f"cat {shlex.quote(seg_dir)}/refused.json"))
                if "summary.json" in files:
                    if args.probe or "replay.json" in files:
                        break
                    # Wait briefly in case replay.json is finishing flush right after summary.json
                    time.sleep(2)
                    files = root(f"ls {shlex.quote(seg_dir)} 2>/dev/null || true").split()
                    break
                if shell("pidof " + PACKAGE) != pid:
                    raise RuntimeError(f"game exited during {segment}")
                time.sleep(1)
            else:
                raise RuntimeError(f"{segment} timed out; files={files}")

            local = out / segment
            local.mkdir(exist_ok=True)
            if args.probe or args.keep_presents:
                want_pull = files
            else:
                want_pull = [
                    f for f in files
                    if not (f.startswith("f") and f.endswith(".raw") and "_replay_" not in f)
                ]
            pull_files(serial, seg_dir, local, want_pull)
            summary = json.loads((local / "summary.json").read_text()) if (local / "summary.json").exists() else {}
            entry = {"segment": segment, "files": sorted(want_pull), "summary": summary}

            if not args.probe:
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

                grids = {}
                checks = {}
                file_digests = {}
                for name in raw_files:
                    rw, rh = parse_raw_dims(name)
                    is_depth = "_a4_" in name
                    p = local / name
                    check_raw(p, rw, rh, depth=is_depth)
                    sha = hashlib.sha256(p.read_bytes()).hexdigest()
                    sz = p.stat().st_size
                    checks[name] = {"w": rw, "h": rh, "bytes": sz, "sha256": sha}
                    file_digests[name] = {"bytes": sz, "sha256": sha}
                    if "_replay_s_" not in name:
                        grids[(rh, "depth" if is_depth else "hdr")] = preview_grid(p, rw, rh, depth=is_depth)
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
            root(f"rm -rf {shlex.quote(seg_dir)}")
    except Exception as exc:
        report["error"] = str(exc)
        step(f"ERROR: {exc}")
    finally:
        try:
            if proc:
                if proc.poll() is None:
                    try:
                        for p in (
                            f"/storage/emulated/0/Android/data/{PACKAGE}/files/knobs_layer_out.json",
                            f"/data/data/{PACKAGE}/knobs_layer_out.json",
                        ):
                            marker = root(f"cat {p} 2>/dev/null || true")
                            if marker:
                                (out / "last-marker.json").write_text(marker)
                                break
                        pid = report.get("pid") or shell("pidof " + PACKAGE + " || true")
                        if pid and pid.isdigit():
                            (out / "replay.log").write_text(
                                adb(serial, "logcat", "-d", "--pid=" + pid, "-s", "refknobs:I", "*:S")[-200000:]
                            )
                    except (OSError, subprocess.SubprocessError) as exc:
                        report["diagnostics_error"] = str(exc)
                    proc.send_signal(signal.SIGINT)
                proc.wait(timeout=125)
            control = Path(ctrl) / "session-control.json"
            report["recovery"] = json.loads(control.read_text())["recovery"] if control.exists() else None
        finally:
            if created:
                root("rm -rf " + shlex.quote(base))
            apply(originals)
            report["restored"] = (
                all(shell("getprop " + k) == v for k, v in originals.items())
                and root("test ! -e " + shlex.quote(base) + " && echo absent") == "absent"
                and not shell("pidof " + PACKAGE + " || true")
                and (report.get("recovery") or {}).get("status") == "reported_complete"
            )
            (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ("recovery", "steps")}, ensure_ascii=False), flush=True)
    return 0 if report.get("restored") and not report.get("error") and len(report["frames"]) == args.frames else 1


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
    ap.add_argument("--frames", type=int, default=1, help="Number of replay segments to capture")
    ap.add_argument("--interval", type=float, default=6.0, help="Seconds between segments")
    ap.add_argument("--walk", action="store_true", help="Short joystick move between segments")
    ap.add_argument("--n", type=int, default=16, help="Framedump segment present budget")
    ap.add_argument("--session-seconds", type=int, default=360, help="Managed gray-layer session timeout")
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

    out = Path(os.environ["PF_JOB_OUT"]) / "yh_replay"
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
