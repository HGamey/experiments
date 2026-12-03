#!/usr/bin/env python3
"""Capture the opaque forward pass of a single Megacity Metro flight with a leased device."""
import argparse
from array import array
import csv
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gi_replay as replay
from gi_enter import raw_shot

PACKAGE = "com.unity.megacity.metro"
HEIGHTS = (540, 720, 1080, 1440)
SIG = "c3a64d53ba8837bb"
TAPS = {"dashboard": (1400, 712), "menu": (580, 610), "guide": (1400, 636)}


def prepare_references(directory, target):
    """Derive signatures locally from the four verified screenshots of a flight."""
    from PIL import Image
    screens = [
        ("dashboard", "1", (1115,500,1680,756), 6),
        ("menu", "2", (396,575,767,822), 5),
        ("guide", "3", (1083,1098,1745,1165), 4),
        ("flight", "ingame-before", (72,68,166,170), 2),
    ]
    refs = {}
    for name, suffix, rect, step in screens:
        with Image.open(directory/f"capture-mc-cap-{suffix}.png") as im:
            rgb = im.convert("RGB")
        x0, y0, x1, y1 = rect
        luma = []
        for y in range(y0, y1, step):
            for x in range(x0, x1, step):
                r, g, b = rgb.getpixel((x,y))
                luma.append((r + 2*g + b)//4)
        refs[name] = {"rect":rect, "step":step, "luma":luma}
    target.write_text(json.dumps(refs,separators=(",",":")))


def adb(serial, *args, binary=False, timeout=60):
    result = subprocess.run(["adb", "-s", serial, *args], check=True, capture_output=True,
                            timeout=timeout, pass_fds=replay.lock_fds())
    return result.stdout if binary else result.stdout.decode(errors="replace").strip()


def screen_match(shot, reference):
    if not shot or shot[:2] != (2800, 1272):
        return 0.0
    width, _, rgba = shot
    x0, y0, x1, y1 = reference["rect"]
    step = reference["step"]
    actual = []
    for y in range(y0, y1, step):
        for x in range(x0, x1, step):
            off = 4 * (y * width + x)
            r, g, b = rgba[off:off+3]
            actual.append((r + 2*g + b)//4)
    expected = reference["luma"]
    ma, me = sum(actual)/len(actual), sum(expected)/len(expected)
    aa = sum((v-ma)**2 for v in actual)
    ee = sum((v-me)**2 for v in expected)
    if not aa or not ee:
        return 0.0
    gain = math.sqrt(aa/ee)
    if gain < .64 or gain > 1.60:
        return 0.0
    return sum((a-ma)*(e-me) for a, e in zip(actual, expected))/math.sqrt(aa*ee)


def enter_flight(serial, refs, out):
    order = [*TAPS, "flight"]
    next_screen = 0
    until = time.monotonic() + 95
    while time.monotonic() < until:
        shot = raw_shot(serial)
        scores = {name: round(screen_match(shot, refs[name]), 3) for name in order}
        state = max(scores, key=scores.get)
        if scores[state] >= .76 and order.index(state) >= next_screen:
            print("recognized", state, scores, flush=True)
            (out / (state + ".png")).write_bytes(adb(serial, "exec-out", "screencap -p", binary=True))
            if state == "flight":
                return
            x, y = TAPS[state]
            adb(serial, "shell", f"input tap {x} {y}")
            next_screen = order.index(state) + 1
            until = time.monotonic() + 65
            time.sleep(2)
        else:
            time.sleep(1.5)
    (out / "unrecognized.png").write_bytes(adb(serial, "exec-out", "screencap -p", binary=True))
    raise RuntimeError(f"unrecognized screen; no further input (scores={scores})")


def move_ship(serial, segment):
    # The left half of the flight view controls aim. The right slider controls throttle.
    turn = (220, 180, -140, 200, -230, -180, 160, -170)
    pitch = (-35, 0, 25, 0, -20, 28, 0, 20)
    i = (segment - 2) % len(turn)
    steps = [(650, 675, 650 + turn[i], 675 + pitch[i], 480)]
    if i in (0, 4):
        steps.append((2630, 947, 2630, 817, 550))
    elif i in (2, 6):
        steps.append((2630, 817, 2630, 947, 550))
    for x, y, end_x, end_y, ms in steps:
        adb(serial, "shell", f"input swipe {x} {y} {end_x} {end_y} {ms}")
    return steps


def pull_frame(serial, directory, local, names):
    command = shlex.join(["tar", "-czf", "-", "-C", directory, *names])
    with subprocess.Popen(["adb", "-s", serial, "exec-out", "su -c " + shlex.quote(command)],
                          stdout=subprocess.PIPE, pass_fds=replay.lock_fds()) as source:
        try:
            subprocess.run(["tar", "-C", str(local), "-xzf", "-"], stdin=source.stdout,
                           check=True, timeout=180)
            if source.wait(timeout=15):
                raise RuntimeError("device frame archive failed")
        finally:
            source.stdout.close()
            if source.poll() is None:
                source.kill()


def check_raw(path, pixels):
    if path.stat().st_size != pixels*4:
        raise ValueError(f"{path.name}: wrong byte count")
    words = array("I")
    with path.open("rb") as raw:
        words.fromfile(raw, pixels)
    if sys.byteorder != "little":
        words.byteswap()
    if "_a0_" in path.name:
        depth = (v & 0xffffff for v in words)
        first = next(depth)
        if all(v == first for v in depth):
            raise ValueError(f"{path.name}: constant D24 depth {first}")
    else:
        if not any(words) or min(words) == max(words):
            raise ValueError(f"{path.name}: constant HDR")
        if any((v & 0x7c0) == 0x7c0 or (v & 0x3e0000) == 0x3e0000 or (v & 0xf8000000) == 0xf8000000 for v in words):
            raise ValueError(f"{path.name}: nonfinite HDR")


def capture(args, out):
    serial = args.serial
    def shell(cmd):
        return adb(serial, "shell", cmd)
    def root(cmd):
        return shell("su -c " + shlex.quote(cmd))
    label = "mc_replay_" + str(time.time_ns())
    base = f"/data/data/{PACKAGE}/files/{label}"
    heights = (909,) if args.compare_source else HEIGHTS
    ctrl = str(out / "control")
    props = {"framedump": "1", "framedump_dir": base, "framedump_n": "5",
             "framedump_slots": "2", "framedump_go": "",
             "framedump_replay_ref": str(int(args.compare_source)), "framedump_replay": SIG, "framedump_replay_heights": ",".join(map(str, heights)),
             "framedump_replay_atts": "0,1", "framedump_replay_probe": "0",
             "framedump_replay_beauty": "0", "framedump_att": ""}
    props = {"debug.knobs." + k: v for k, v in props.items()}
    originals = {k: shell("getprop " + k) for k in props}
    def apply(values):
        shell(" && ".join(f"setprop {k} {shlex.quote(v)}" for k, v in values.items()))
    refs = json.loads(Path(args.references).read_text())
    report = {"package": PACKAGE, "frames": [], "pass_signature": SIG, "source_size": [2000,909],
              "height_tiers": heights, "samples": 4, "outputs": {"a0":"D24_UNORM","a1":"B10G11R11_UFLOAT"}}
    proc = None
    created = False
    try:
        root("test ! -e " + shlex.quote(base))
        created = True
        apply(props)
        with (out / "control.log").open('w') as log:
            proc = subprocess.Popen([replay.PF, "gray-layer", "session", "--package", PACKAGE, "--so", args.so,
                "--serial", serial, "--mode", "probe", "--keep-prop", "--out", ctrl, "--max-seconds", str(args.session_seconds)],
                stdout=log, stderr=subprocess.STDOUT, env=replay.ab.SESSION_ENV, pass_fds=replay.lock_fds())
        deadline = time.monotonic() + 100
        while time.monotonic() < deadline and proc.poll() is None:
            code, state = replay.ab.pf_json(replay.PF, "gray-layer", "session-status", "--out", ctrl, "--json")
            if code == 0 and state.get("phase") == "ready":
                break
            time.sleep(1)
        else:
            raise RuntimeError("gray session failed to become ready")
        enter_flight(serial, refs, out)
        pid = shell("pidof " + PACKAGE)
        if not pid: raise RuntimeError("no flight process")
        report["pid"] = pid
        for i in range(args.frames):
            if shell("pidof " + PACKAGE) != pid: raise RuntimeError("flight process changed")
            movement = []
            if i:
                if args.navigate:
                    movement = move_ship(serial, i+1)
                time.sleep(args.interval)
            segment = f"flight_{i+1}"
            path = base + "/" + segment
            trigger = time.monotonic()
            shell("setprop debug.knobs.framedump_go " + segment)
            deadline = time.monotonic() + 65
            while time.monotonic() < deadline:
                files = root(f"ls {path} 2>/dev/null || true").split()
                if "summary.json" in files and "replay.json" in files: break
                if "summary.json" in files and not any("replay" in f for f in files):
                    raise RuntimeError(f"{segment}: finalized without a replay")
                if shell("pidof " + PACKAGE) != pid: raise RuntimeError("process exited during capture")
                time.sleep(1)
            else: raise RuntimeError(f"{segment}: timed out; files={files}")
            manifest = json.loads(root(f"cat {path}/replay.json"))
            frame = manifest["frame"]
            names = []
            for h in heights:
                w = ((h*2000 + 909//2)//909 + 1) & ~1
                names.extend(f"f{frame:010d}_replay_a{a}_{w}x{h}.raw" for a in (0, 1))
            if args.compare_source:
                names.append(f"f{frame:010d}_replay_s_a1_2000x909.raw")
            if not manifest["fence_ok"] or sorted(manifest["files"]) != sorted(names):
                raise RuntimeError(f"{segment}: incomplete manifest {manifest}")
            local = out / segment
            local.mkdir()
            swap_name = f"f{frame:010d}.raw"
            members = [*names, "index.csv", "summary.json", "replay.json"]
            if swap_name in files:
                members.append(swap_name)
            pull_frame(serial, path, local, members)
            for name in names:
                w, h = map(int, name.split("_")[-1].split(".")[0].split("x"))
                check_raw(local/name, w*h)
            if any(r["frame"] >= frame for r in report["frames"]): raise RuntimeError("frame did not advance")
            entry = {"frame": frame, "pid": pid, "path": segment, "files": names,
                     "navigation_swipes": movement, "trigger_monotonic": trigger}
            # The swapchain can drop a busy readback slot. Only export an exact frame match.
            with (local/"index.csv").open() as index:
                present = next((row["file"] for row in csv.DictReader(index) if int(row["frame"]) == frame), "")
            swap = local/swap_name
            if swap.exists():
                if present == swap_name and swap.stat().st_size == 2000*909*4:
                    filename = f"f{frame:010d}_present_2000x909.rgba8"
                    swap.rename(local/filename)
                    entry["source_present"] = filename
                else:
                    swap.unlink()
            report["frames"].append(entry)
            print("captured", segment, frame, flush=True)
            root(f"rm -r {shlex.quote(path)}")
        if shell("pidof " + PACKAGE) != pid: raise RuntimeError("process changed at capture end")
    except Exception as error:
        report["error"] = str(error)
    finally:
        try:
            if proc:
                if proc.poll() is None:
                    try:
                        for p in [f"/sdcard/Android/data/{PACKAGE}/files/knobs_layer_out.json",f"/data/data/{PACKAGE}/knobs_layer_out.json"]:
                            marker = root(f"cat {p} 2>/dev/null || true")
                            if marker:
                                (out / "last-marker.json").write_text(marker)
                                break
                        pid = report.get("pid") or shell("pidof " + PACKAGE + " || true")
                        if pid and pid.isdigit():
                            (out / "replay.log").write_text(adb(serial,"logcat","-d","--pid="+pid,"-s","refknobs:I","*:S")[-200000:])
                    except (OSError, subprocess.SubprocessError) as exc:
                        report["diagnostics_error"] = str(exc)
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
                proc.wait(timeout=125)
            control = Path(ctrl) / "session-control.json"
            report["recovery"] = json.loads(control.read_text())["recovery"] if control.exists() else None
        finally:
            if created: root("rm -rf " + shlex.quote(base))
            apply(originals)
            report["restored"] = (all(shell("getprop " + k) == v for k,v in originals.items())
                and root("test ! -e " + shlex.quote(base) + " && echo absent") == "absent"
                and not shell("pidof " + PACKAGE + " || true")
                and (report.get("recovery") or {}).get("status") == "reported_complete")
            (out/"report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ("recovery","frames")}), flush=True)
    return 0 if report.get("restored") and not report.get("error") and len(report["frames"])==args.frames else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("serial")
    ap.add_argument("--so", required=True)
    ap.add_argument("--references", required=True, help="Screen signatures from a verified Megacity flight on this display")
    ap.add_argument("--compare-source", action="store_true", help="Compare a source-size replay with the original opaque HDR in the same frame")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--interval", type=float, default=3)
    ap.add_argument("--navigate", action="store_true", help="Move or turn the ship between captures in the same flight")
    ap.add_argument("--session-seconds", type=int, default=560, help="Maximum managed session duration")
    args=ap.parse_args()
    if args.session_seconds < 1: ap.error("session duration must be positive")
    if args.frames < 1 or args.interval < 0: ap.error("invalid capture count or interval")
    if not replay.lock_fds():
        os.execv(replay.PF,[replay.PF,"lease","--serial",args.serial,"--",sys.executable,"-I",str(Path(__file__).resolve()),*sys.argv[1:]])
    out = Path(os.environ["PF_JOB_OUT"]) / "megacity"
    out.mkdir()
    def stop(signum, _):
        signal.signal(signum, signal.SIG_IGN)
        raise RuntimeError("capture interrupted")
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    return capture(args,out)


if __name__ == "__main__":
    if sys.argv[1:2] == ["prepare-references"]:
        parser = argparse.ArgumentParser(description=prepare_references.__doc__)
        parser.add_argument("directory", type=Path)
        parser.add_argument("target", type=Path)
        paths = parser.parse_args(sys.argv[2:])
        prepare_references(paths.directory, paths.target)
    else:
        sys.exit(main())
