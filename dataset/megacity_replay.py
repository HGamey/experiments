#!/usr/bin/env python3
"""Capture forward-rendered channels of a single Megacity Metro flight with a leased device."""
import argparse
from array import array
import csv
import hashlib
import mmap
import statistics
import struct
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
import adb_root  # noqa: E402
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


def pull_frame(serial, directory, local, names, fast=False):
    command = shlex.join(["tar", "-cf" if fast else "-czf", "-", "-C", directory, *names])
    if fast:
        command += " | gzip -1"
    with subprocess.Popen(adb_root.adb_root_argv(serial, "exec-out", command),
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
    if "_replay_t_" in path.name or "_replay_u_" in path.name:
        if min(words) == max(words):
            raise ValueError(f"{path.name}: constant RGBA8")
    elif "_a0_" in path.name:
        depth = (v & 0xffffff for v in words)
        first = next(depth)
        if all(v == first for v in depth):
            raise ValueError(f"{path.name}: constant D24 depth {first}")
    else:
        if not any(words) or min(words) == max(words):
            raise ValueError(f"{path.name}: constant HDR")
        if any((v & 0x7c0) == 0x7c0 or (v & 0x3e0000) == 0x3e0000 or (v & 0xf8000000) == 0xf8000000 for v in words):
            raise ValueError(f"{path.name}: nonfinite HDR")


def interval_stats(times):
    if len(times) < 2:
        raise ValueError("at least two present timestamps are required")
    intervals = sorted((b-a)/1e6 for a,b in zip(times,times[1:]))
    if intervals[0] <= 0:
        raise ValueError("non-increasing present timestamps")
    def percentile(q):
        x=(len(intervals)-1)*q
        return intervals[int(x)] + (intervals[math.ceil(x)]-intervals[int(x)])*(x-int(x))
    return {"frames":len(times), "fps":1000/statistics.mean(intervals),
            "p50_ms":percentile(.50), "p95_ms":percentile(.95), "max_ms":intervals[-1]}


def preview_grid(path, width, height, channel):
    """Same 128x58 normalized pixel centers for every tier; fixed Reinhard+sRGB for HDR."""
    def display(bits, mantissa):
        power, frac = bits >> mantissa, bits & ((1<<mantissa)-1)
        if power == 31: raise ValueError(f"nonfinite HDR in {path.name}")
        linear = math.ldexp((int(power != 0) + frac/(1<<mantissa)), max(power,1)-15)
        x = linear/(1+linear)
        return round(255*(12.92*x if x<=.0031308 else 1.055*x**(1/2.4)-.055))
    with path.open("rb") as src, mmap.mmap(src.fileno(),0,access=mmap.ACCESS_READ) as data:
        values=[]
        for j in range(58):
            row=((2*j+1)*height//116)*width
            for i in range(128):
                pos=4*(row+(2*i+1)*width//256)
                pixel=struct.unpack_from("<I",data,pos)[0]
                if channel=="depth": values.append((pixel&0xffffff)/0xffffff)
                elif channel in ("tone", "ui", "with_ui", "present"): values.extend(data[pos:pos+3])
                else:
                    values.extend((display(pixel&2047,6),display((pixel>>11)&2047,6),display(pixel>>22,5)))
    return values


def best_grid_offset(reference, observed, channel):
    """Search translations of one grid cell in either dimension using the common interior."""
    def plane(grid):
        if channel == "depth":
            return grid
        return [(r + 2*g + b)/4 for r,g,b in zip(grid[::3],grid[1::3],grid[2::3])]
    a, b = plane(reference), plane(observed)
    stride = 128
    offsets = [(0, 0)] + [(x,y) for x in (-1,0,1) for y in (-1,0,1) if x or y]
    interior = [y*stride+x for y in range(1,57) for x in range(1,127)]
    def error(offset):
        shift = offset[1]*stride+offset[0]
        return sum(abs(a[pos]-b[pos+shift]) for pos in interior)
    return min(offsets, key=error)


def replay_outputs(frame, heights, channels):
    entries = {}
    for h in heights:
        w = ((h*2000 + 909//2)//909+1)&~1
        suffix = f"_{w}x{h}.raw"
        prefix = f"f{frame:010d}_replay_"
        for channel in channels:
            key = {"depth": "a0", "hdr": "a1", "tone": "t_a1", "ui": "u_a1"}[channel]
            entries[prefix + key + suffix] = (w, h, channel)
        if "tone" in channels and "ui" not in channels and h == 909:
            entries[prefix + "u_a1" + suffix] = (w, h, "with_ui")
    return entries


def capture_burst(args, out, base, root, shell, report, heights, stop_rendering):
    count = args.burst or args.baseline_presents
    label = "burst" if args.burst else "baseline"
    directory = base+"/"+label
    local = out/label
    local.mkdir()
    # Same short aim/throttle maneuver in each flight, including the no-replay control.
    time.sleep(2)
    report["movement"] = move_ship(args.serial, 2)
    shell("setprop debug.knobs.framedump_go "+label)
    deadline=time.monotonic()+max(75,3*count)
    while time.monotonic()<deadline:
        if root(f"test -e {directory}/summary.json && echo yes || true")=="yes": break
        if root(f"test -e {directory}/refused.json && echo yes || true")=="yes":
            raise RuntimeError(root(f"cat {directory}/refused.json"))
        if shell("pidof "+PACKAGE)!=report["pid"]: raise RuntimeError("flight exited during sequence")
        time.sleep(.4)
    else: raise RuntimeError("sequence summary timed out")
    summary=json.loads(root(f"cat {directory}/summary.json"))
    report["capture_summary"]=summary
    if summary["err"] or summary["last_frame"]-summary["first_frame"]+1!=count:
        raise ValueError(f"incomplete sequence: {summary}")
    print("GPU sequence completed", label, summary["first_frame"], summary["last_frame"], flush=True)
    report["pid_after_sequence"] = shell("pidof " + PACKAGE + " || true")
    if report["pid_after_sequence"] != report["pid"]:
        raise RuntimeError("flight process changed before readback completed")
    stop_rendering()
    names=root(f"ls {directory}").split()
    # Transfer completed, immutable frame files in small groups; do not stage a second archive on the phone.
    metadata=[n for n in names if n.endswith((".csv",".json"))]
    pull_frame(args.serial,directory,local,metadata)
    with (local/"idle.csv").open() as f:
        report["idle_timing"]=interval_stats([int(r["present_ns"]) for r in csv.DictReader(f)])
    with (local/"index.csv").open() as f:
        rows=sorted(csv.DictReader(f),key=lambda r:int(r["frame"]))
    if [int(r["frame"]) for r in rows]!=list(range(summary["first_frame"],summary["last_frame"]+1)):
        raise ValueError("present index has a gap")
    times=[int(r["t_ns"]) for r in rows]
    report["timing"]=interval_stats(times) if len(times)>1 else None
    previous={}; raw_bytes=0
    for i,row in enumerate(rows):
        frame=int(row["frame"])
        prefix=f"f{frame:010d}"
        timestamp=int(row["t_ns"]); delta=int(row["dt_ns"])
        if i and delta!=timestamp-times[i-1]: raise ValueError("present interval mismatch")
        entries={}
        if args.burst:
            manifest=json.loads((local/(prefix+".replay.json")).read_text())
            entries = replay_outputs(frame, heights, args.channels)
            if (not manifest["fence_ok"] or manifest["frame"]!=frame or manifest["present_ns"]!=timestamp
                or manifest["interval_ns"]!=delta or sorted(manifest["files"])!=sorted(entries)):
                raise ValueError(f"invalid replay manifest for {frame}")
        if args.baseline_presents or args.present_reference:
            if row["file"]==prefix+".raw":
                entries[row["file"]]=(2000,909,"present")
            elif args.present_reference: raise ValueError(f"missing present reference {frame}")
        if entries: pull_frame(args.serial,directory,local,list(entries),fast=True)
        checks={}; grids={}
        for name,(w,h,channel) in entries.items():
            file=local/name
            if file.stat().st_size!=w*h*4: raise ValueError(f"{name}: incorrect byte count")
            with file.open("rb") as raw:
                sha=hashlib.sha256()
                for chunk in iter(lambda:raw.read(1<<20),b""): sha.update(chunk)
            grid=preview_grid(file,w,h,channel)
            if min(grid)==max(grid): raise ValueError(f"{name}: constant channel")
            grids[(h,channel)]=grid
            checks[name]={"bytes":w*h*4,"sha256":sha.hexdigest()}
            raw_bytes+=w*h*4
        differences={}; alignment={}; offsets={}
        for (h,c),g in grids.items():
            if h!=min(heights) and c not in ("present", "with_ui"):
                ref=grids[min(heights),c]
                mse=statistics.mean((a-b)**2 for a,b in zip(ref,g))
                peak=1 if c=="depth" else 255
                alignment[f"{h}_{c}_rmse"]=math.sqrt(mse)/peak
                offsets[f"{h}_{c}"]=best_grid_offset(ref,g,c)
            elif (h,c) in previous:
                differences[c]=statistics.mean(abs(a-b) for a,b in zip(g,previous[h,c]))
        previous=grids
        report["frames"].append({"frame":frame,"present_ns":timestamp,"interval_ns":delta,"files":checks,
                                 "adjacent_mae":differences,"cross_tier_normalized_rmse":alignment,
                                 "best_grid_offset_xy":offsets})
        print("verified",label,i+1,"/",count,"frame",frame,flush=True)
    report["raw_bytes"]=raw_bytes
    if args.burst:
        replay_bytes=sum(meta["bytes"] for frame in report["frames"] for name,meta in frame["files"].items()
                         if "_replay_" in name)
        if summary["replay_frames_written"]!=count or summary["replay_bytes_written"]!=replay_bytes:
            raise ValueError("writer totals differ from verified replay files")


def capture(args, out):
    serial = args.serial
    def shell(cmd):
        return adb(serial, "shell", cmd)
    def root(cmd):
        return shell(adb_root.root_shell_arg(serial, cmd))
    label = "mc_replay_" + str(time.time_ns())
    base = f"/data/data/{PACKAGE}/files/{label}"
    heights = (909,) if args.compare_source else args.heights
    atts = tuple({"depth":0, "hdr":1}[c] for c in args.channels if c in ("depth", "hdr"))
    ctrl = str(out / "control")
    props = {"framedump": "1", "framedump_dir": base, "framedump_n": str(args.baseline_presents or 5),
             "framedump_slots": "8" if args.baseline_presents else "2", "framedump_go": "",
             "framedump_replay_ref": str(int(args.compare_source)), "framedump_replay": "" if args.baseline_presents else SIG, "framedump_replay_heights": ",".join(map(str, heights)),
             "framedump_replay_atts": ",".join(map(str,atts)), "framedump_replay_probe": "0",
             "framedump_replay_beauty": "0", "framedump_att": ""}
    if "ui" in args.channels:
        props["framedump_forward_tone"] = "tone,ui" if "tone" in args.channels else "ui"
    else:
        props["framedump_forward_tone"] = str(int("tone" in args.channels))
    if args.burst or args.baseline_presents:
        props.update(framedump_replay_burst=str(args.burst), framedump_idle_times="1",
                     framedump_burst_present=str(int(args.present_reference)))
    props = {"debug.knobs." + k: v for k, v in props.items()}
    originals = {k: shell("getprop " + k) for k in props}
    def apply(values):
        shell(" && ".join(f"setprop {k} {shlex.quote(v)}" for k, v in values.items()))
    refs = json.loads(Path(args.references).read_text())
    report = {"package": PACKAGE, "frames": [], "pass_signature": SIG, "source_size": [2000,909],
              "height_tiers": heights, "samples": 4, "channels":args.channels,
              "burst": args.burst, "baseline_presents":args.baseline_presents,
              "outputs": {"a"+str(a): ("B10G11R11_UFLOAT" if a==1 else "D24_UNORM") for a in atts}}
    if "tone" in args.channels:
        report["outputs"]["t_a1"] = "R8G8B8A8_SRGB, before HUD"
    if "ui" in args.channels:
        report["outputs"]["u_a1"] = "R8G8B8A8_SRGB, with HUD"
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
        sequence = args.burst or args.baseline_presents
        if sequence:
            def stop_rendering():
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=125)
            capture_burst(args,out,base,root,shell,report,heights,stop_rendering)
        for i in range(0 if sequence else args.frames):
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
                    raise RuntimeError(f"{segment}: finalized without a replay: " + root(f"cat {path}/summary.json"))
                if shell("pidof " + PACKAGE) != pid: raise RuntimeError("process exited during capture")
                time.sleep(1)
            else: raise RuntimeError(f"{segment}: timed out; files={files}")
            local = out / segment
            local.mkdir()
            pull_frame(serial, path, local, ["replay.json"])
            manifest = json.loads((local / "replay.json").read_text())
            frame = manifest["frame"]
            names = list(replay_outputs(frame, heights, args.channels))
            if args.compare_source:
                names.append(f"f{frame:010d}_replay_s_a1_2000x909.raw")
                if {"tone", "ui"}.intersection(args.channels):
                    names.extend(f"f{frame:010d}_replay_r_a{a}_2000x909.raw" for a in atts)
            if not manifest["fence_ok"] or sorted(manifest["files"]) != sorted(names):
                raise RuntimeError(f"{segment}: incomplete manifest {manifest}")
            swap_name = f"f{frame:010d}.raw"
            members = [*names, "index.csv", "summary.json"]
            if swap_name in files:
                members.append(swap_name)
            pull_frame(serial, path, local, members)
            for name in names:
                w, h = map(int, name.split("_")[-1].split(".")[0].split("x"))
                check_raw(local/name, w*h)
                if "_replay_r_" in name or "_replay_s_" in name:
                    original = name.replace("_replay_r_", "_replay_").replace("_replay_s_", "_replay_")
                    if (local/name).read_bytes() != (local/original).read_bytes():
                        raise ValueError(f"{segment}: opaque reference mismatch for {name}")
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
            if args.compare_source and {"tone", "ui"}.intersection(args.channels) and "source_present" not in entry:
                raise ValueError(f"{segment}: same-frame presentation reference missing")
            if args.compare_source and "ui" in args.channels:
                ui = local / f"f{frame:010d}_replay_u_a1_2000x909.raw"
                if ui.read_bytes() != (local / entry["source_present"]).read_bytes():
                    raise ValueError(f"{segment}: native HUD differs from same-frame present")
            report["frames"].append(entry)
            print("captured", segment, frame, flush=True)
            root(f"rm -r {shlex.quote(path)}")
        if not sequence and shell("pidof " + PACKAGE) != pid: raise RuntimeError("process changed at capture end")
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
    return 0 if report.get("restored") and not report.get("error") and len(report["frames"])==(args.burst or args.baseline_presents or args.frames) else 1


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
    modes=ap.add_mutually_exclusive_group()
    modes.add_argument("--burst", type=int, default=0, help="Consecutive native replay frames in one flight")
    modes.add_argument("--baseline-presents", type=int, default=0, help="Capture displayed frames with replay disabled")
    ap.add_argument("--heights",default="540,720,1080,1440",help="Comma-separated target heights; widths preserve the flight aspect ratio")
    ap.add_argument("--channels",default="depth,hdr",help="Comma-separated depth,hdr,tone,ui selection (tone excludes HUD, ui includes HUD)")
    ap.add_argument("--present-reference",action="store_true",help="Also save the displayed frame during replay for motion comparison")
    args=ap.parse_args()
    try: args.heights=tuple(int(h) for h in args.heights.split(","))
    except ValueError: ap.error("invalid height list")
    args.channels=tuple(args.channels.split(","))
    if not 1<=len(args.heights)<=8 or len(set(args.heights))!=len(args.heights) or any(not 64<=h<=8192 for h in args.heights): ap.error("invalid heights")
    if not set(args.channels)<={"hdr","depth","tone","ui"} or len(set(args.channels))!=len(args.channels): ap.error("invalid channels")
    if any(n and not 2<=n<=36000 for n in (args.baseline_presents,)) or not 0<=args.burst<=36000: ap.error("invalid sequence length")
    if args.present_reference and not args.burst: ap.error("--present-reference requires --burst")
    if args.compare_source and (args.burst or args.baseline_presents or "hdr" not in args.channels): ap.error("source comparison requires single-frame HDR")
    if not 1 <= args.session_seconds <= 3600: ap.error("managed session duration must be between 1 and 3600 seconds")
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
