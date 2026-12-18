#!/usr/bin/env python3
"""Capture multi-resolution native GLES 3.2 deferred replay channels of a logged-in Genshin Impact session."""
import argparse
import csv
import hashlib
import json
import math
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
import tempfile
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adb_root  # noqa: E402
from capture_run import CaptureRun, CaptureRunError  # noqa: E402
import gi_replay  # noqa: E402
import roco_replay  # noqa: E402

try:
    from PIL import Image
except ImportError:
    Image = None

PACKAGE = "com.miHoYo.Yuanshen"
GLES_SO_NAME = "libGLES_layer_refknobs.so"
DEFAULT_SIG = "gles32_deferred_gbuf_light_mv_post_tone"
DEFAULT_HEIGHTS = (540, 720, 1080, 1440)
DEFAULT_CHANNELS = ("tone", "depth", "mv", "albedo", "normal", "material")

CHANNEL_SPEC = {
    "tone": ("t0", "tonemapped", "R8G8B8A8_UNORM"),
    "hdr": ("l0", "lit_hdr", "B10G11R11_UFLOAT"),
    "mv": ("v0", "motion_vectors", "A2R10G10B10_UNORM"),
    "normal": ("g0", "normal", "R8G8B8A8_UNORM"),
    "albedo": ("g1", "albedo", "R8G8B8A8_SRGB"),
    "material": ("g2", "material", "R8G8B8A8_SRGB"),
    "depth": ("g3", "depth", "D24_UNORM_S8_UINT"),
}
ROLE_TO_CHANNEL = {role: ch for role, ch, _ in CHANNEL_SPEC.values()}
RAW_RE = re.compile(r"^f(\d+)_replay_(t|l|v|g)_a(\d+)_(\d+)x(\d+)\.raw$")
REQUIRED_COMPARE_KEYS = (
    "gi_gbuf_c0",
    "gi_gbuf_c1",
    "gi_gbuf_c2",
    "gi_gbuf_depth",
    "gi_light_c0",
    "gi_mv_c0",
    "gi_post_c0",
    "gi_tone_c0",
)


def parse_heights(text):
    heights = []
    for part in str(text).split(","):
        s = part.strip()
        if not s:
            continue
        v = int(s)
        if v < 64 or v > 4320:
            raise ValueError(f"height out of range: {v}")
        if v not in heights:
            heights.append(v)
    if not heights:
        raise ValueError(f"empty heights list: {text!r}")
    return tuple(sorted(heights))


def parse_channels(text):
    raw = str(text or "").strip().lower()
    if not raw or raw == "default":
        names = list(DEFAULT_CHANNELS)
    elif raw == "all":
        names = ["tone", "hdr", "mv", "normal", "albedo", "material", "depth"]
    else:
        names = []
        for part in raw.split(","):
            key = part.strip()
            if not key:
                raise ValueError(f"empty channel entry in {text!r}")
            if key == "light":
                key = "hdr"
            if key not in CHANNEL_SPEC:
                raise ValueError(f"unknown deferred GLES channel {key!r} (valid: {', '.join(CHANNEL_SPEC)})")
            if key not in names:
                names.append(key)
    if "tone" not in names:
        raise ValueError("channels must include 'tone'")
    roles = {CHANNEL_SPEC[k][0]: CHANNEL_SPEC[k][1] for k in names}
    formats = {CHANNEL_SPEC[k][1]: CHANNEL_SPEC[k][2] for k in names}
    return tuple(names), roles, formats


def parse_raw_name(name):
    m = RAW_RE.fullmatch(name)
    if not m:
        raise ValueError(f"unexpected deferred GLES raw filename: {name!r}")
    frame = int(m.group(1))
    role_key = f"{m.group(2)}{m.group(3)}"
    channel = ROLE_TO_CHANNEL.get(role_key)
    if channel is None:
        raise ValueError(f"unknown attachment role {role_key!r} in {name!r}")
    w, h = int(m.group(4)), int(m.group(5))
    if w <= 0 or h <= 0:
        raise ValueError(f"invalid raw dimensions {w}x{h} in {name!r}")
    return frame, role_key, channel, w, h


def validate_native_compare(summary):
    """Validate 8/8 native-resolution byte-exact self-comparison summary."""
    if not isinstance(summary, dict):
        return False, "replay_summary is not a JSON object"
    if summary.get("gl_errors", 0) != 0:
        return False, f"native compare reported gl_errors={summary.get('gl_errors')}"
    cmp_map = summary.get("compare")
    if not isinstance(cmp_map, dict):
        return False, "replay_summary missing 'compare' object"
    bad = []
    for key in REQUIRED_COMPARE_KEYS:
        entry = cmp_map.get(key)
        if not isinstance(entry, dict) or entry.get("byte_identical") is not True:
            bad.append(f"{key}={entry!r}")
    if bad:
        return False, "native compare failed: " + "; ".join(bad)
    return True, None


def parse_screen_height_pref(xml_text):
    m = re.search(r'name="Screenmanager Resolution Height"[^>]*value="(\d+)"', xml_text or "")
    if m:
        h = int(m.group(1))
        if 240 <= h <= 2160:
            return h
    return None


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_raw_size(path, w, h):
    expected = w * h * 4
    actual = Path(path).stat().st_size
    if actual != expected:
        raise RuntimeError(f"{path}: size {actual} != expected {expected} ({w}x{h}x4)")
    return actual


def sample_preview_grid(path, w, h, channel, grid_w=32, grid_h=16):
    """Fast stdlib 32x16 thumbnail grid for constant-frame & cross-tier alignment checks."""
    data = Path(path).read_bytes()
    vals = []
    for gy in range(grid_h):
        # Bottom-first raw layout -> flip vertically when sampling
        y = h - 1 - min(h - 1, int((gy + 0.5) * h / grid_h))
        row_off = y * w * 4
        for gx in range(grid_w):
            x = min(w - 1, int((gx + 0.5) * w / grid_w))
            off = row_off + x * 4
            if channel == "depth":
                word = struct.unpack_from("<I", data, off)[0] & 0xFFFFFF
                vals.append(word / 16777215.0)
            elif channel == "motion_vectors":
                word = struct.unpack_from("<I", data, off)[0]
                cr = ((word >> 20) & 1023) - 509.0
                cg = ((word >> 10) & 1023) - 509.0
                vals.append(math.hypot(cr, cg) / 511.5)
            elif channel == "lit_hdr":
                word = struct.unpack_from("<I", data, off)[0]
                r = (word & 0x7FF) / 2047.0
                g = ((word >> 11) & 0x7FF) / 2047.0
                b = ((word >> 22) & 0x3FF) / 1023.0
                vals.append((r + g + b) / 3.0)
            else:
                r, g, b = data[off], data[off + 1], data[off + 2]
                vals.append(0.299 * r + 0.587 * g + 0.114 * b)
    return vals


def grid_rmse(ref, cur, channel):
    peak = 1.0 if channel in ("depth", "lit_hdr", "motion_vectors") else 255.0
    return math.sqrt(statistics.mean((a - b) ** 2 for a, b in zip(ref, cur))) / peak


def best_grid_offset(ref, cur, grid_w=32, grid_h=16, max_shift=2):
    best = (1e18, 0, 0)
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            acc = 0.0
            n = 0
            for y in range(max_shift, grid_h - max_shift):
                for x in range(max_shift, grid_w - max_shift):
                    acc += abs(ref[y * grid_w + x] - cur[(y + dy) * grid_w + (x + dx)])
                    n += 1
            mean_err = acc / max(n, 1)
            if mean_err < best[0]:
                best = (mean_err, dx, dy)
    return [best[1], best[2]]


def battery_temp_c(serial):
    out = roco_replay.adb(serial, "shell", "dumpsys battery", timeout=20)
    m = re.search(r"temperature:\s*(\d+)", out)
    return int(m.group(1)) / 10.0 if m else None


def screencap_rgb(serial):
    if Image is None:
        return None
    raw = roco_replay.adb(serial, "exec-out", "screencap", binary=True, timeout=30)
    if len(raw) < 16:
        return None
    w, h = struct.unpack("<II", raw[:8])
    head = len(raw) - w * h * 4
    if head not in (12, 16) or w <= 0 or h <= 0:
        return None
    im = Image.frombytes("RGBA", (w, h), raw[head:]).convert("RGB")
    if h > w:
        im = im.rotate(-90, expand=True)
    return im


def in_world(im):
    """Detect Genshin Impact open-world HUD (HP bar or top-left minimap)."""
    if im is None:
        return False
    w, h = im.size
    px = im.load()
    good = sum(
        (g > 180 and 100 < r < 200 and b < 100) or (r > 220 and g < 130 and b < 130)
        for r, g, b in (
            px[int(fx * (w - 1)), int(0.918 * (h - 1))]
            for fx in (0.405, 0.41, 0.415, 0.42, 0.424, 0.428, 0.43, 0.44, 0.45, 0.46)
        )
    )
    if good >= 3:
        return True
    cx, cy, ra = 0.125 * w, 0.144 * h, 0.03 * h
    step = max(1, int(h / 540))
    n = ring = 0
    for y in range(int(cy - 2 * ra), int(cy + 2 * ra), step):
        for x in range(int(cx - 2 * ra), int(cx + 2 * ra), step):
            r, g, b = px[x, y]
            if r < 80 and g > 180 and b > 225:
                if abs(x - cx) < ra and abs(y - cy) < ra:
                    n += 1
                else:
                    ring += 1
    return (0 if ring * 4 > n else n * step * step) >= 0.1 * (0.03 * h) ** 2


def root_sh(serial, cmd, timeout=30, label="adb root"):
    return roco_replay._adb_root_cmd(serial, cmd, timeout=timeout, label=label)


def read_device_prefs_xml(serial):
    prefs_path = f"/data/data/{PACKAGE}/shared_prefs/{PACKAGE}.v2.playerprefs.xml"
    return root_sh(serial, f"cat {shlex.quote(prefs_path)}", timeout=30, label="read playerprefs")


def clear_gles_knobs(serial):
    props_out = roco_replay.adb(serial, "shell", "getprop", timeout=20)
    for k in re.findall(r"^\[(debug\.knobs\.[^\]]+)\]: \[.+\]$", props_out, re.M):
        roco_replay.adb(serial, "shell", f"setprop {shlex.quote(k)} ''", timeout=15)


def restore_device_clean(serial, device_base=None):
    """Stop game, clean GPU debug layers / residual .so / knobs, and verify clean restore."""
    try:
        roco_replay.adb(serial, "shell", f"am force-stop {PACKAGE}", timeout=20)
    except Exception:
        pass
    base_removed = True
    if device_base:
        try:
            chk_rm = root_sh(
                serial,
                f"rm -rf {shlex.quote(device_base)} && test ! -e {shlex.quote(device_base)} && echo __ABSENT__",
                timeout=30,
                label="rm device_base",
            ).strip()
            base_removed = chk_rm.endswith("__ABSENT__")
        except Exception:
            base_removed = False
    try:
        root_sh(
            serial,
            "settings delete global enable_gpu_debug_layers; "
            "settings delete global gpu_debug_app; "
            "settings delete global gpu_debug_layers_gles",
            timeout=20,
            label="clear gpu debug settings",
        )
    except Exception:
        pass
    try:
        pm_out = roco_replay.adb(serial, "shell", f"pm path {PACKAGE}", timeout=20)
        apk_line = next((l for l in pm_out.splitlines() if l.startswith("package:")), "")
        if apk_line:
            apk_dir = os.path.dirname(apk_line.split(":", 1)[1].strip())
            root_sh(
                serial,
                f"rm -f {shlex.quote(apk_dir + '/lib/arm64/' + GLES_SO_NAME)}",
                timeout=20,
                label="rm residual gles so",
            )
    except Exception:
        pass
    try:
        clear_gles_knobs(serial)
    except Exception:
        pass
    try:
        roco_replay.adb(serial, "shell", "input keyevent KEYCODE_HOME", timeout=15)
    except Exception:
        pass
    time.sleep(1.0)

    left_so = ""
    try:
        pm_out = roco_replay.adb(serial, "shell", f"pm path {PACKAGE}", timeout=20)
        apk_line = next((l for l in pm_out.splitlines() if l.startswith("package:")), "")
        if not apk_line:
            left_so = "pm_path_empty"
        else:
            apk_dir = os.path.dirname(apk_line.split(":", 1)[1].strip())
            arm64_dir = f"{apk_dir}/lib/arm64"
            sentinel = "__GI_GLES_LS_OK__"
            ls_out = root_sh(
                serial,
                f"if [ -d {shlex.quote(arm64_dir)} ]; then ls -1A {shlex.quote(arm64_dir)}; fi && echo {sentinel}",
                timeout=20,
                label="check residual gles so",
            )
            lines = [ln.rstrip("\r") for ln in (ls_out or "").splitlines() if ln.strip()]
            if not lines or lines[-1] != sentinel:
                left_so = "ls_incomplete"
            else:
                hits = [ln for ln in lines[:-1] if "refknobs" in ln]
                left_so = ",".join(hits)
    except Exception as exc:
        left_so = f"check_failed:{exc}"

    left_knobs = []
    try:
        props_out = roco_replay.adb(serial, "shell", "getprop", timeout=20)
        left_knobs = re.findall(r"^\[(debug\.knobs\.[^\]]+)\]: \[.+\]$", props_out, re.M)
    except Exception as exc:
        left_knobs = [f"check_failed:{exc}"]

    gpu_dbg = ""
    try:
        gpu_dbg = roco_replay.adb(serial, "shell", "settings get global enable_gpu_debug_layers", timeout=15).strip()
    except Exception as exc:
        gpu_dbg = f"check_failed:{exc}"

    pid_left = ""
    try:
        pid_left = roco_replay.adb(serial, "shell", f"pidof {PACKAGE} || true", timeout=15).strip()
    except Exception as exc:
        pid_left = f"check_failed:{exc}"

    gpu_dbg_clean = gpu_dbg in ("", "null", "0")
    ok = base_removed and (not left_so) and (not left_knobs) and gpu_dbg_clean and (not pid_left)
    return {
        "base_removed": base_removed,
        "so_left": left_so,
        "knobs_left": left_knobs,
        "enable_gpu_debug_layers": gpu_dbg,
        "game_running": bool(pid_left),
        "ok": ok,
    }


def pf_bin():
    return os.environ.get("PHONEFARM_BIN") or os.path.join(
        os.environ.get("PF_ROOT", "."), "src", "target", "release", "phonefarm"
    )


def session_env():
    return {k: v for k, v in os.environ.items() if k not in ("PF_JOB_ID", "PF_JOB_OUT", "PF_JOB_LEASE_DIR")}


def pf_json(*args):
    r = subprocess.run(
        [pf_bin(), *args],
        capture_output=True,
        text=True,
        timeout=60,
        env=session_env(),
        pass_fds=gi_replay.lock_fds(),
    )
    try:
        return r.returncode, json.loads(r.stdout)
    except Exception:
        return r.returncode, {"raw": r.stdout, "err": r.stderr}


def build_parser():
    ap = argparse.ArgumentParser(
        description="Capture multi-resolution GLES 3.2 deferred replay channels of Genshin Impact."
    )
    ap.add_argument("--serial", required=True, help="Target ADB device serial")
    ap.add_argument("--out", default=None, help="Output root directory (defaults to PF_JOB_OUT)")
    ap.add_argument("--run-dir", default=None, help="Explicit exclusive run directory (refused if already exists)")
    ap.add_argument("--so", required=True, help="GLES layer path or @layer token for phonefarm gray-layer session")
    ap.add_argument("--heights", default="540,720,1080,1440", help="Comma-separated output heights")
    ap.add_argument(
        "--channels",
        default="tone,depth,mv,albedo,normal,material",
        help="Comma-separated deferred channels (or 'all' for 7 channels including hdr)",
    )
    ap.add_argument("--burst", type=int, default=30, help="Continuous burst frame count (>=1)")
    ap.add_argument("--motion", choices=("pan", "roam", "static"), default="pan", help="In-burst camera/character motion")
    ap.add_argument("--scene", default="mondstadt-field", help="Scene label written into report.json")
    ap.add_argument(
        "--compare-native",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run a 1-frame 8/8 byte-exact native self-comparison before burst capture",
    )
    ap.add_argument("--compare-native-height", type=int, default=0, help="Override native height for --compare-native (0=auto)")
    ap.add_argument("--max-battery-c", type=float, default=43.0, help="Refuse capture if battery temp exceeds this °C")
    ap.add_argument("--max-seconds", type=int, default=600, help="Gray-layer session timeout in seconds")
    ap.add_argument("--enter-timeout", type=int, default=180, help="Seconds to wait for entering open world")
    ap.add_argument("--settle", type=float, default=3.0, help="Seconds to settle after entering world")
    ap.add_argument(
        "--allow-motion-blur",
        action="store_true",
        help="Bypass the fail-closed preflight check requiring playerprefs entryType=11 index=0 (diagnostics only)",
    )
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.burst < 1:
        raise SystemExit("--burst must be >= 1")
    if args.burst == 1 and args.motion != "static":
        raise SystemExit("--burst 1 requires --motion static (motion burst needs --burst >= 2)")
    heights = parse_heights(args.heights)
    chan_names, roles, chan_formats = parse_channels(args.channels)

    if argv is None and not gi_replay.lock_fds():
        os.execv(
            pf_bin(),
            [pf_bin(), "lease", "--serial", args.serial, "--", sys.executable, "-I", str(Path(__file__).resolve()), *sys.argv[1:]],
        )

    out_root = args.out or os.environ.get("PF_JOB_OUT")
    if not out_root and not args.run_dir:
        raise SystemExit("--out, --run-dir, or PF_JOB_OUT is required")
    if out_root:
        Path(out_root).mkdir(parents=True, exist_ok=True)
    # Keep session control directory strictly outside --out so remote artifact sync never stalls on session state.
    ctrl_dir = Path(tempfile.mkdtemp(prefix="gi_gles_ctrl_"))
    serial = args.serial
    run = None
    proc = None
    device_base = None
    preserve_device_files = False
    ok_final = False
    t_start = time.monotonic()

    def step(msg):
        print(f"[{time.monotonic() - t_start:6.1f}s] {msg}", flush=True)

    report = {
        "package": PACKAGE,
        "scene": args.scene,
        "height_tiers": list(heights),
        "channels": list(chan_names),
        "attachment_roles": dict(roles),
        "channel_formats": dict(chan_formats),
        "row_order": "bottom_first",
        "samples": 1,
        "pass_signature": DEFAULT_SIG,
        "depth_convention": "standard_z_gles",
        "burst": {"requested": args.burst, "captured": 0},
        "frames": [],
        "restored": False,
        "error": None,
    }

    def stop_session():
        nonlocal proc
        if proc is not None and proc.poll() is None:
            try:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
        proc = None

    try:
        # 1. Pre-flight: battery temp & fail-closed motion-blur prefs check
        temp_c = battery_temp_c(serial)
        report["battery_temp_c_start"] = temp_c
        if temp_c is not None and temp_c > args.max_battery_c:
            raise RuntimeError(f"battery temp {temp_c:.1f}C exceeds --max-battery-c {args.max_battery_c:.1f}C")

        prefs_xml = read_device_prefs_xml(serial)
        mb_ok, mb_info, mb_err = gi_replay.parse_genshin_motion_blur_pref(prefs_xml)
        report["motion_blur_pref"] = mb_info
        if not mb_ok and not args.allow_motion_blur:
            raise RuntimeError(f"motion-blur preflight failed: {mb_err}")
        step(f"preflight ok (temp={temp_c}C, motion_blur={mb_info})")

        native_h = args.compare_native_height or parse_screen_height_pref(prefs_xml) or 860
        run = CaptureRun.open(
            out_root=out_root,
            run_dir=args.run_dir,
            prefix="gi_gles",
            script="gi_gles_replay.py",
            package=PACKAGE,
            device_parent=f"/storage/emulated/0/Android/data/{PACKAGE}/files",
            device_prefix="gg",
            allow_empty_dir=False,
            metadata={"heights": list(heights), "channels": list(chan_names), "motion": args.motion, "scene": args.scene},
        )
        device_base = run.device_base
        report["run_id"] = run.run_id

        roco_replay.adb(serial, "shell", f"am force-stop {PACKAGE}", timeout=20)
        clear_gles_knobs(serial)
        roco_replay.adb(serial, "shell", "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard", timeout=15)

        # 2. Launch managed GLES gray-layer session
        session_cmd = [
            pf_bin(), "gray-layer", "session",
            "--api", "gles", "--mode", "probe", "--package", PACKAGE,
            "--serial", serial, "--out", str(ctrl_dir),
            "--max-seconds", str(args.max_seconds),
            "--so", args.so,
            "--knob", "gles_replay=1",
            "--knob", f"gles_replay_base={device_base}",
            "--knob", "gles_replay_fmt=platform",
            "--knob", "gles_replay_profile=deferred",
            "--knob", "gles_replay_flip_y=0",
            "--knob", "gles_replay_go=",
            "--knob", "gles_replay_stop=",
        ]
        ctrl_log = ctrl_dir / "control.log"
        proc = subprocess.Popen(
            session_cmd,
            stdout=ctrl_log.open("w", encoding="utf-8"),
            stderr=subprocess.STDOUT,
            env=session_env(),
            pass_fds=gi_replay.lock_fds(),
        )
        phase = None
        for _ in range(30):
            time.sleep(2.0)
            if proc.poll() is not None:
                break
            code, st = pf_json("gray-layer", "session-status", "--out", str(ctrl_dir), "--json")
            phase = st.get("phase") if code == 0 else None
            if phase == "ready":
                break
        if phase != "ready":
            log_tail = ctrl_log.read_text(encoding="utf-8", errors="replace")[-1500:] if ctrl_log.is_file() else ""
            raise RuntimeError(f"gray-layer session did not reach ready (phase={phase}): {log_tail}")
        step("GLES gray-layer session ready")

        # 3. Enter open world
        t_enter = time.monotonic()
        seen = 0
        entered = False
        last_tap = 0.0
        while time.monotonic() - t_enter < args.enter_timeout:
            im = screencap_rgb(serial)
            if im is not None:
                if in_world(im):
                    seen += 1
                    if seen >= 2:
                        entered = True
                        break
                else:
                    seen = 0
                    if time.monotonic() - t_enter >= 18.0 and time.monotonic() - last_tap >= 6.0:
                        w, h = im.size
                        roco_replay.adb(serial, "shell", f"input tap {w // 2} {h // 2}", timeout=15)
                        last_tap = time.monotonic()
            time.sleep(2.5)
        if not entered:
            raise RuntimeError(f"did not enter Genshin open world within {args.enter_timeout}s")
        time.sleep(args.settle)
        pid = roco_replay.adb(serial, "shell", f"pidof {PACKAGE} || true", timeout=15).strip()
        if not pid:
            raise RuntimeError("game pid missing after entering world")
        step(f"entered open world (pid={pid})")

        # 4. Optional native 1:1 8/8 self-comparison gate
        if args.compare_native:
            cmp_tag = "cmp_nat"
            cmp_dir = f"{device_base}/{cmp_tag}"
            roco_replay.adb(serial, "shell", f"setprop debug.knobs.gles_replay_heights {native_h}", timeout=15)
            roco_replay.adb(serial, "shell", "setprop debug.knobs.gles_replay_channels all", timeout=15)
            roco_replay.adb(serial, "shell", "setprop debug.knobs.gles_replay_compare 1", timeout=15)
            roco_replay.adb(serial, "shell", "setprop debug.knobs.gles_replay_burst 0", timeout=15)
            roco_replay.adb(serial, "shell", f"setprop debug.knobs.gles_replay_go {cmp_tag}", timeout=15)
            s_cmp = None
            for _ in range(30):
                time.sleep(1.0)
                chk = root_sh(
                    serial, f"[ -f {shlex.quote(cmp_dir + '/replay_summary.json')} ] && echo YES || true", timeout=15
                ).strip()
                if chk == "YES":
                    raw_js = root_sh(
                        serial, f"cat {shlex.quote(cmp_dir + '/replay_summary.json')}", timeout=30
                    )
                    s_cmp = json.loads(raw_js)
                    break
            ok_cmp, cmp_err = validate_native_compare(s_cmp)
            report["native_compare"] = {
                "ok": ok_cmp,
                "error": cmp_err,
                "gl_errors": s_cmp.get("gl_errors") if isinstance(s_cmp, dict) else None,
                "native_size": s_cmp.get("native_size") if isinstance(s_cmp, dict) else None,
                "stages": {
                    k: (s_cmp.get("compare", {}).get(k) or {}).get("byte_identical")
                    for k in REQUIRED_COMPARE_KEYS
                }
                if isinstance(s_cmp, dict)
                else {},
            }
            root_sh(serial, f"rm -rf {shlex.quote(cmp_dir)}", timeout=30)
            if not ok_cmp:
                raise RuntimeError(f"pre-burst native 1:1 compare failed: {cmp_err}")
            step(f"native 1:1 compare 8/8 byte-exact passed ({s_cmp.get('native_size')})")

        # 5. Trigger continuous multi-tier burst with concurrent causal motion
        bdir = f"{device_base}/burst"
        local = run.reserve_segment_dir("burst")
        roco_replay.adb(serial, "shell", f"setprop debug.knobs.gles_replay_heights {','.join(map(str, heights))}", timeout=15)
        roco_replay.adb(serial, "shell", f"setprop debug.knobs.gles_replay_channels {','.join(chan_names)}", timeout=15)
        roco_replay.adb(serial, "shell", "setprop debug.knobs.gles_replay_compare 0", timeout=15)
        roco_replay.adb(serial, "shell", f"setprop debug.knobs.gles_replay_burst {args.burst}", timeout=15)

        action_windows = []
        stop_motion = threading.Event()
        motion_thread = None

        def shell_fn(cmd, timeout=15):
            return roco_replay.adb(serial, "shell", cmd, timeout=timeout)

        if args.motion != "static":
            # Use display landscape size for touch injection
            sw, sh_px = roco_replay.landscape_size(serial)

            def motion_worker():
                time.sleep(0.15)
                turn = 0
                while not stop_motion.is_set():
                    try:
                        if args.motion == "pan":
                            x0, x1 = (int(0.68 * sw), int(0.46 * sw)) if turn % 2 == 0 else (int(0.46 * sw), int(0.68 * sw))
                            y = int(0.50 * sh_px)
                            w0, w1 = roco_replay._timed_device_input(shell_fn, f"input swipe {x0} {y} {x1} {y} 1600", timeout=10)
                            action_windows.append((w0, w1))
                        elif args.motion == "roam":
                            jx, jy = int(0.18 * sw), int(0.76 * sh_px)
                            w0, w1 = roco_replay._timed_device_input(
                                shell_fn, f"input swipe {jx} {jy} {jx} {int(0.56 * sh_px)} 1200", timeout=10
                            )
                            action_windows.append((w0, w1))
                            if stop_motion.is_set():
                                break
                            x0, x1 = (int(0.66 * sw), int(0.48 * sw)) if turn % 2 == 0 else (int(0.48 * sw), int(0.66 * sw))
                            y = int(0.50 * sh_px)
                            w0, w1 = roco_replay._timed_device_input(shell_fn, f"input swipe {x0} {y} {x1} {y} 900", timeout=10)
                            action_windows.append((w0, w1))
                        turn += 1
                    except Exception:
                        break
                    stop_motion.wait(0.2)

            motion_thread = threading.Thread(target=motion_worker, daemon=True)
            motion_thread.start()

        # Mark device segment pending BEFORE arming burst so any mid-burst or pull failure preserves device originals
        run.mark_device_segment_pending("burst", bdir, local_dir=local)
        preserve_device_files = True
        trigger_out = roco_replay.adb(serial, "shell", "setprop debug.knobs.gles_replay_go burst && date +%s%N", timeout=15)
        trigger_wall_ns = roco_replay._parse_single_wall_ns(trigger_out, label="burst trigger wall clock")
        step(f"burst armed (n={args.burst}, heights={heights}, channels={chan_names}, motion={args.motion})")

        summary_ready = False
        refused = False
        t_wait = time.monotonic()
        burst_timeout = max(120.0, args.burst * 3.0 + 60.0)
        while time.monotonic() - t_wait < burst_timeout:
            chk = root_sh(
                serial,
                f"if [ -f {shlex.quote(bdir + '/summary.json')} ]; then echo SUMMARY; "
                f"elif [ -f {shlex.quote(bdir + '/refused.json')} ]; then echo REFUSED; fi",
                timeout=15,
            ).strip()
            if chk == "SUMMARY":
                summary_ready = True
                break
            if chk == "REFUSED":
                refused = True
                break
            if roco_replay.adb(serial, "shell", f"pidof {PACKAGE} || true", timeout=15).strip() != pid:
                raise RuntimeError("game exited during burst capture")
            time.sleep(1.5)

        stop_motion.set()
        if motion_thread is not None:
            motion_thread.join(timeout=15)

        if refused:
            reason_txt = root_sh(serial, f"cat {shlex.quote(bdir + '/refused.json')}", timeout=15)
            raise RuntimeError(f"burst refused by layer: {reason_txt}")
        if not summary_ready:
            raise RuntimeError(f"burst timed out after {burst_timeout:.0f}s waiting for summary.json")

        # Stop game and session BEFORE pulling files so device storage/USB are idle
        stop_session()
        roco_replay.adb(serial, "shell", f"am force-stop {PACKAGE}", timeout=20)
        step("burst finished on device; stopped game before pulling files")

        # 6. Pull & SHA-256 verify summary, index.csv, manifests, and raw files
        roco_replay.pull_files_staged(serial, bdir, local, ["summary.json"])
        summary = json.loads((local / "summary.json").read_text(encoding="utf-8"))
        report["capture_summary"] = summary
        if isinstance(summary.get("native_size"), list) and len(summary["native_size"]) == 2:
            report["source_size"] = summary["native_size"]
        first_f, last_f = summary.get("first_frame"), summary.get("last_frame")
        if (
            summary.get("err")
            or summary.get("gl_errors") != 0
            or not isinstance(first_f, int)
            or isinstance(first_f, bool)
            or not isinstance(last_f, int)
            or isinstance(last_f, bool)
            or summary.get("replay_frames_written") != args.burst
            or last_f - first_f + 1 != args.burst
        ):
            raise RuntimeError(f"incomplete or errored burst: {summary}")

        roco_replay.pull_files_staged(serial, bdir, local, ["index.csv"])
        with (local / "index.csv").open(encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "gap_before" not in reader.fieldnames:
                raise RuntimeError("burst index.csv missing 'gap_before' column")
            rows = sorted(reader, key=lambda r: int(r["frame"]))
        expected_frames = list(range(first_f, last_f + 1))
        if [int(r["frame"]) for r in rows] != expected_frames:
            raise RuntimeError("burst index.csv frame numbers have a gap")
        times = [int(r["t_ns"]) for r in rows]
        report["timing"] = roco_replay.interval_stats(times)

        expected_manifests = [f"f{fn:010d}.replay.json" for fn in expected_frames]
        roco_replay.pull_files_staged(serial, bdir, local, expected_manifests)

        want_pairs = {(role_k, h) for role_k in roles for h in heights}
        parsed_frames = []
        expected_raw_names = set()
        for idx, row in enumerate(rows):
            fnum = int(row["frame"])
            ts, dt = int(row["t_ns"]), int(row["dt_ns"])
            gb = row.get("gap_before")
            if gb in (None, "") or int(gb) != 0:
                raise RuntimeError(f"burst discontinuity (gap_before={gb!r}) at frame {fnum}")
            if idx and (dt <= 0 or dt != ts - times[idx - 1]):
                raise RuntimeError(f"burst interval mismatch at frame {fnum}: dt={dt}")
            mname = f"f{fnum:010d}.replay.json"
            manifest = json.loads((local / mname).read_text(encoding="utf-8"))
            wall_ns = manifest.get("wall_ns")
            if (
                manifest.get("fence_ok") is not True
                or manifest.get("gl_errors", 0) != 0
                or manifest.get("frame") != fnum
                or manifest.get("present_ns") != ts
                or manifest.get("interval_ns") != dt
                or not isinstance(wall_ns, int)
                or isinstance(wall_ns, bool)
                or wall_ns <= 0
            ):
                raise RuntimeError(f"invalid burst replay manifest for frame {fnum}: {manifest}")
            all_listed = manifest.get("files")
            if not isinstance(all_listed, list) or not all_listed or not all(isinstance(n, str) and n.endswith(".raw") for n in all_listed):
                raise RuntimeError(f"frame {fnum}: invalid raw list {all_listed!r}")
            seen_pairs = set()
            parsed_meta = {}
            tier_widths = {}
            for name in all_listed:
                rfnum, rkey, ch, rw, rh = parse_raw_name(name)
                if rfnum != fnum or (rkey, rh) not in want_pairs or (rkey, rh) in seen_pairs:
                    raise RuntimeError(f"frame {fnum}: unexpected or duplicate attachment {name}")
                prev_w = tier_widths.get(rh)
                if prev_w is not None and prev_w != rw:
                    raise RuntimeError(f"frame {fnum}: mismatched width for height {rh}: {prev_w} vs {rw}")
                tier_widths[rh] = rw
                seen_pairs.add((rkey, rh))
                parsed_meta[name] = (ch, rw, rh)
                expected_raw_names.add(name)
            if seen_pairs != want_pairs:
                raise RuntimeError(f"frame {fnum}: missing expected attachments {sorted(want_pairs - seen_pairs)}")
            parsed_frames.append((fnum, ts, dt, wall_ns, list(all_listed), parsed_meta))

        first_wall_ns, last_wall_ns = parsed_frames[0][3], parsed_frames[-1][3]
        confirmed_actions = [
            (a0, a1)
            for (a0, a1) in action_windows
            if a0 >= trigger_wall_ns and a0 < last_wall_ns and a1 > first_wall_ns
        ]
        if args.motion != "static" and len(confirmed_actions) < 1:
            raise RuntimeError(
                f"burst motion '{args.motion}' had 0 actions overlapping frame wall_ns window "
                f"[{first_wall_ns}, {last_wall_ns}] (total_actions={len(action_windows)})"
            )
        report["burst_motion"] = args.motion
        report["burst_motion_actions"] = len(confirmed_actions)

        expected_all_names = {"summary.json", "index.csv", *expected_manifests, *expected_raw_names}
        dev_entries = set(roco_replay._list_device_dir_strict(serial, bdir))
        if dev_entries != expected_all_names:
            raise RuntimeError(
                f"burst device dir mismatch: unexpected={sorted(dev_entries - expected_all_names)[:5]}, "
                f"missing={sorted(expected_all_names - dev_entries)[:5]}"
            )

        run.record_file(local / "summary.json", kind="summary")
        run.set_clock(local / "index.csv")

        raw_bytes = 0
        min_h = min(heights)
        non_const_channels = {"tonemapped", "albedo", "normal", "depth", "lit_hdr"}
        pull_t0 = time.monotonic()
        for idx, (fnum, ts, dt, wall_ns, raw_files, parsed_meta) in enumerate(parsed_frames):
            roco_replay.pull_files_staged(serial, bdir, local, raw_files)
            grids = {}
            for name in raw_files:
                ch, rw, rh = parsed_meta[name]
                p = local / name
                sz = check_raw_size(p, rw, rh)
                g = sample_preview_grid(p, rw, rh, ch)
                if ch in non_const_channels and min(g) == max(g):
                    raise RuntimeError(f"{name}: constant preview grid")
                grids[(rh, ch)] = g
                raw_bytes += sz
            alignment, offsets = {}, {}
            for (rh, ch), g in grids.items():
                if rh != min_h and (min_h, ch) in grids:
                    ref = grids[(min_h, ch)]
                    alignment[f"{rh}_{ch}_rmse"] = round(grid_rmse(ref, g, ch), 6)
                    offsets[f"{rh}_{ch}"] = best_grid_offset(ref, g)
            recorded_digests = run.record_frame(
                fnum,
                segment="burst",
                replay_path=local / f"f{fnum:010d}.replay.json",
                raw_paths=[local / name for name in sorted(raw_files)],
            )
            report["frames"].append({
                "frame": fnum,
                "present_ns": ts,
                "interval_ns": dt,
                "wall_ns": wall_ns,
                "files": recorded_digests,
                "cross_tier_normalized_rmse": alignment,
                "best_grid_offset_xy": offsets,
            })
            if idx == 0 or (idx + 1) % 10 == 0 or idx + 1 == len(parsed_frames):
                elapsed = max(0.001, time.monotonic() - pull_t0)
                step(f"pulled & verified {idx + 1}/{len(parsed_frames)} ({raw_bytes / 1e6:.1f} MB, {raw_bytes / 1e6 / elapsed:.1f} MB/s)")

        if summary.get("replay_bytes_written") != raw_bytes:
            raise RuntimeError(f"burst writer bytes {summary.get('replay_bytes_written')} != pulled {raw_bytes}")
        report["raw_bytes"] = raw_bytes
        report["burst"] = {
            "requested": args.burst,
            "captured": len(parsed_frames),
            "first_frame": first_f,
            "last_frame": last_f,
        }
        run.write_manifest(status="in_progress")

        def _remove_verified_burst():
            roco_replay._rm_device_files_chunked(serial, bdir, sorted(expected_all_names), label="rm verified gi gles burst")
            root_sh(serial, f"rmdir {shlex.quote(bdir)}", timeout=60, label="rmdir burst")

        run.complete_device_segment("burst", _remove_verified_burst)
        preserve_device_files = False
        step(f"capture complete: {len(parsed_frames)} frames, {raw_bytes / 1e9:.2f} GB")
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        if run is not None and preserve_device_files:
            run.fail_device_segment("burst", report["error"])
    finally:
        stop_session()
        preserve_base = preserve_device_files or (run is not None and run.should_preserve_device_base)
        restore_res = restore_device_clean(serial, None if preserve_base else device_base)
        report["restore"] = restore_res
        report["restored"] = bool(restore_res.get("ok"))
        try:
            report["battery_temp_c_end"] = battery_temp_c(serial)
        except Exception:
            report["battery_temp_c_end"] = None
        ok_final = bool(
            report["restored"]
            and not report.get("error")
            and not preserve_base
            and len(report["frames"]) == args.burst
        )
        if run is not None:
            run.finalize(ok=ok_final)
            report = run.write_report(report)
            run.close()
        elif out_root:
            (Path(out_root) / "report.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        shutil.rmtree(ctrl_dir, ignore_errors=True)
        print("RESTORE:", json.dumps(restore_res, ensure_ascii=False), flush=True)
    return 0 if ok_final else 1


if __name__ == "__main__":
    raise SystemExit(main())
