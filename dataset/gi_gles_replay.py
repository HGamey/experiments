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
OHOS_SYS_SO_PATH = f"/system/lib64/{GLES_SO_NAME}"
OHOS_HOST_FILES_DIR = f"/data/app/el2/100/base/{PACKAGE}/haps/entry/files"
OHOS_SANDBOX_FILES_DIR = "/data/storage/el2/base/haps/entry/files"
OHOS_KNOBS_CFG_PATH = f"{OHOS_HOST_FILES_DIR}/gles_knobs.cfg"
OHOS_KNOB_SUFFIXES = (
    "gles_target",
    "target",
    "gles_audit",
    "gles_audit_go",
    "gles_audit_n",
    "gles_replay",
    "gles_replay_go",
    "gles_replay_stop",
    "gles_replay_base",
    "gles_replay_dir",
    "gles_replay_heights",
    "gles_replay_profile",
    "gles_replay_channels",
    "gles_replay_flip_y",
    "gles_replay_compare",
    "gles_replay_burst",
    "gles_replay_fmt",
    "gles_replay_bypass_taa",
    "gles_replay_mid",
    "gles_replay_mid_fullres",
    "gles_replay_csm_scale",
    "gles_replay_ui",
    "gles_replay_uimatte",
    "gles_replay_ext_msaa",
    "gles_replay_cam_delta",
    "gles_replay_trace",
)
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
    "ui": ("u0", "ui", "R8G8B8A8_UNORM"),
    "ui_layer": ("h0", "ui_layer", "R8G8B8A8_UNORM"),
}
DELTA_CHANNEL_SPEC = {
    "tone": ("p0", "right_tonemapped", "R8G8B8A8_UNORM"),
    "hdr": ("k0", "right_lit_hdr", "B10G11R11_UFLOAT"),
    "normal": ("q0", "right_normal", "R8G8B8A8_UNORM"),
    "albedo": ("q1", "right_albedo", "R8G8B8A8_SRGB"),
    "material": ("q2", "right_material", "R8G8B8A8_SRGB"),
    "depth": ("q3", "right_depth", "D24_UNORM_S8_UINT"),
}
ROLE_TO_CHANNEL = {
    **{role: ch for role, ch, _ in CHANNEL_SPEC.values()},
    **{role: ch for role, ch, _ in DELTA_CHANNEL_SPEC.values()},
}
RAW_RE = re.compile(r"^f(\d+)_replay_(t|l|v|g|u|h|p|k|q)_a(\d+)_(\d+)x(\d+)\.raw$")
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
            elif key == "uimatte":
                key = "ui_layer"
            if key not in CHANNEL_SPEC:
                raise ValueError(f"unknown deferred GLES channel {key!r} (valid: {', '.join(CHANNEL_SPEC)})")
            if key not in names:
                names.append(key)
    if "tone" not in names:
        raise ValueError("channels must include 'tone'")
    roles = {CHANNEL_SPEC[k][0]: CHANNEL_SPEC[k][1] for k in names}
    formats = {CHANNEL_SPEC[k][1]: CHANNEL_SPEC[k][2] for k in names}
    return tuple(names), roles, formats


def apply_cam_delta_roles(chan_names, roles, formats, cam_delta):
    """Expand attachment roles & formats for pair-mode frozen-frame delta-V (p/k/q)."""
    spec = str(cam_delta or "").strip()
    if not spec or any(tok.strip() == "replace" for tok in spec.split(",")):
        return dict(roles), dict(formats)
    out_roles = dict(roles)
    out_fmts = dict(formats)
    for k in chan_names:
        if k in DELTA_CHANNEL_SPEC:
            rkey, ch, fmt = DELTA_CHANNEL_SPEC[k]
            out_roles[rkey] = ch
            out_fmts[ch] = fmt
    return out_roles, out_fmts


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
    base_ch = channel.removeprefix("right_")
    data = Path(path).read_bytes()
    vals = []
    for gy in range(grid_h):
        # Offscreen GLES channels are bottom_first (flip Y); ui / ui_layer are emitted top_first
        if base_ch in ("ui", "ui_layer"):
            y = min(h - 1, int((gy + 0.5) * h / grid_h))
        else:
            y = h - 1 - min(h - 1, int((gy + 0.5) * h / grid_h))
        row_off = y * w * 4
        for gx in range(grid_w):
            x = min(w - 1, int((gx + 0.5) * w / grid_w))
            off = row_off + x * 4
            if base_ch == "depth":
                word = struct.unpack_from("<I", data, off)[0] & 0xFFFFFF
                vals.append(word / 16777215.0)
            elif base_ch == "motion_vectors":
                word = struct.unpack_from("<I", data, off)[0]
                cr = ((word >> 20) & 1023) - 509.0
                cg = ((word >> 10) & 1023) - 509.0
                vals.append(math.hypot(cr, cg) / 511.5)
            elif base_ch == "lit_hdr":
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
    base_ch = channel.removeprefix("right_")
    peak = 1.0 if base_ch in ("depth", "lit_hdr", "motion_vectors") else 255.0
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


def is_hdc(serial):
    return str(serial or "").startswith("hdc:")


def hdc_target(serial):
    s = str(serial or "")
    return s[4:] if s.startswith("hdc:") else s


def hdc(serial, *args, timeout=30, binary=False):
    cmd = ["hdc", "-t", hdc_target(serial), *args]
    r = subprocess.run(cmd, capture_output=True, text=not binary, timeout=timeout)
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace") if binary else r.stderr
        raise RuntimeError(f"hdc {' '.join(args[:2])} failed (rc={r.returncode}): {err.strip()}")
    if not binary and len(args) >= 2 and args[0] == "file" and args[1] in ("recv", "send"):
        combined = f"{r.stdout or ''}\n{r.stderr or ''}"
        if "[fail]" in combined.lower():
            raise RuntimeError(f"hdc file {args[1]} failed: {combined.strip()}")
    return r.stdout


_OHOS_PARAM_NOT_FOUND_RE = re.compile(r'^Get parameter\s+"[^"]*"\s+fail!\s*errNum is:\s*106!?$')


def parse_ohos_param_get(raw):
    """Normalize OpenHarmony `param get` output.

    Empty output or errNum=106 (parameter not found / unset) normalizes to "".
    Any non-empty value or other error (e.g. errNum=105) is preserved verbatim
    so callers remain fail-closed.
    """
    s = (raw or "").replace("\r", "").strip()
    if not s or _OHOS_PARAM_NOT_FOUND_RE.match(s):
        return ""
    return s


def dev_shell(serial, cmd, timeout=30):
    if is_hdc(serial):
        return hdc(serial, "shell", cmd, timeout=timeout).replace("\r", "")
    return roco_replay.adb(serial, "shell", cmd, timeout=timeout)


def parse_ohos_motion_blur_pref(text):
    """Fail-closed check that OpenHarmony PlayerPreference.txt has motion blur disabled."""
    if not text or not text.strip():
        return False, {"present": False}, "PlayerPreference.txt is empty or missing"
    general = None
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("{") or "GENERAL_DATA" not in s:
            continue
        try:
            obj = json.loads(s)
            gd_raw = obj.get("GENERAL_DATA")
            if isinstance(gd_raw, str):
                general = json.loads(gd_raw)
                break
        except Exception:
            continue
    if not isinstance(general, dict):
        return False, {"present": False}, "GENERAL_DATA not found in PlayerPreference.txt"

    gpd_raw = general.get("globalPerfData")
    if isinstance(gpd_raw, str):
        try:
            gpd = json.loads(gpd_raw)
        except (ValueError, TypeError) as exc:
            return False, {"present": True}, f"invalid globalPerfData JSON: {exc}"
    else:
        gpd = gpd_raw
    if not isinstance(gpd, dict):
        return False, {"present": False}, "globalPerfData missing in GENERAL_DATA"

    items = gpd.get("saveItems") if isinstance(gpd.get("saveItems"), list) else []
    entry11 = None
    entry18 = None
    for it in items:
        if isinstance(it, dict):
            if it.get("entryType") == 11:
                entry11 = it.get("index")
            elif it.get("entryType") == 18:
                entry18 = it.get("index")

    custom11 = None
    mb_bool = general.get("motionBlur")
    gr_raw = general.get("graphicsData")
    if gr_raw is not None:
        base_info = {
            "present": True,
            "entry11_index": entry11,
            "entry18_index": entry18,
            "custom_grade_11": None,
            "motionBlur_flag": mb_bool,
        }
        if isinstance(gr_raw, str):
            try:
                gr = json.loads(gr_raw)
            except (ValueError, TypeError) as exc:
                return False, base_info, f"invalid graphicsData JSON: {exc}"
        elif isinstance(gr_raw, dict):
            gr = gr_raw
        else:
            return False, base_info, f"unexpected graphicsData type: {type(gr_raw).__name__}"
        if not isinstance(gr, dict):
            return False, base_info, "graphicsData is not a JSON object"
        cv_list = gr.get("customVolatileGrades", [])
        if not isinstance(cv_list, list):
            return False, base_info, "customVolatileGrades is not a list"
        for cv in cv_list:
            if isinstance(cv, dict) and cv.get("key") == 11:
                custom11 = cv.get("value")

    info = {
        "present": True,
        "entry11_index": entry11,
        "entry18_index": entry18,
        "custom_grade_11": custom11,
        "motionBlur_flag": mb_bool,
    }
    if entry11 != 0:
        return False, info, f"entryType=11 motion blur is {entry11!r} (expected 0/OFF)"
    if custom11 is not None and custom11 != 1:
        return False, info, f"customVolatileGrades key=11 is {custom11!r} (expected 1/OFF)"
    return True, info, None


def battery_status(serial):
    """Return (temp_c, capacity_pct) from dumpsys battery (ADB) or hidumper (HDC)."""
    if is_hdc(serial):
        out = dev_shell(serial, "hidumper -s 3302 -a -i", timeout=20)
        mt = re.search(r"temperature:\s*(-?\d+)", out)
        mc = re.search(r"capacity:\s*(\d+)", out)
        temp_c = int(mt.group(1)) / 10.0 if mt else None
        cap = int(mc.group(1)) if mc else None
        return temp_c, cap
    out = roco_replay.adb(serial, "shell", "dumpsys battery", timeout=20)
    mt = re.search(r"temperature:\s*(\d+)", out)
    mc = re.search(r"level:\s*(\d+)", out)
    return (int(mt.group(1)) / 10.0 if mt else None), (int(mc.group(1)) if mc else None)


def battery_temp_c(serial):
    temp_c, _ = battery_status(serial)
    return temp_c


def battery_capacity_pct(serial):
    _, cap = battery_status(serial)
    return cap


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
    if is_hdc(serial):
        return dev_shell(serial, cmd, timeout=timeout)
    return roco_replay._adb_root_cmd(serial, cmd, timeout=timeout, label=label)


def read_device_prefs_xml(serial):
    if is_hdc(serial):
        prefs_path = f"{OHOS_HOST_FILES_DIR}/PlayerPreference.txt"
        return root_sh(serial, f"cat {shlex.quote(prefs_path)}", timeout=30, label="read ohos PlayerPreference.txt")
    prefs_path = f"/data/data/{PACKAGE}/shared_prefs/{PACKAGE}.v2.playerprefs.xml"
    return root_sh(serial, f"cat {shlex.quote(prefs_path)}", timeout=30, label="read playerprefs")


def set_knob(serial, suffix, value, timeout=15):
    if is_hdc(serial):
        key = f"debug.graphic.knobs.{suffix}"
        val = str(value)
        out = dev_shell(
            serial, f"param set {shlex.quote(key)} {shlex.quote(val)}", timeout=timeout
        )
        if "fail!" in (out or "").lower():
            # OpenHarmony `param set` rejects certain keys/values (e.g. errNum is:103 on
            # gles_replay_cam_delta) while still exiting 0; fall back to the sandbox
            # gles_knobs.cfg file supported by gles_platform.h::read_knobs_cfg_cached.
            cfg_q = shlex.quote(OHOS_KNOBS_CFG_PATH)
            line_q = shlex.quote(f"{key}={val}")
            dev_shell(
                serial,
                f"printf '%s\\n' {line_q} >> {cfg_q} && chmod 644 {cfg_q}",
                timeout=timeout,
            )
        return out
    return roco_replay.adb(
        serial, "shell", f"setprop {shlex.quote('debug.knobs.' + suffix)} {shlex.quote(str(value))}", timeout=timeout
    )


def clear_gles_knobs(serial):
    if is_hdc(serial):
        cmds = "; ".join(f"param set debug.graphic.knobs.{k} ''" for k in OHOS_KNOB_SUFFIXES)
        dev_shell(serial, f"{cmds}; rm -f {shlex.quote(OHOS_KNOBS_CFG_PATH)}", timeout=30)
        return
    props_out = roco_replay.adb(serial, "shell", "getprop", timeout=20)
    for k in re.findall(r"^\[(debug\.knobs\.[^\]]+)\]: \[.+\]$", props_out, re.M):
        roco_replay.adb(serial, "shell", f"setprop {shlex.quote(k)} ''", timeout=15)


def list_device_dir_strict(serial, device_dir, timeout=30):
    if not is_hdc(serial):
        return roco_replay._list_device_dir_strict(serial, device_dir)
    sentinel = "__GI_GLES_DIR_OK__"
    out = dev_shell(serial, f"ls -1A {shlex.quote(device_dir)} && echo {sentinel}", timeout=timeout)
    lines = [ln.rstrip("\r") for ln in out.splitlines() if ln.strip()]
    if not lines or lines[-1] != sentinel:
        raise RuntimeError(f"incomplete directory listing on hdc for {device_dir}")
    return lines[:-1]


def pull_files_staged(serial, device_dir, local_dir, names, timeout=120):
    if not is_hdc(serial):
        return roco_replay.pull_files_staged(serial, device_dir, local_dir, names)
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        src = f"{device_dir.rstrip('/')}/{name}"
        dst = local_dir / name
        tmp = local_dir / f".{name}.part"
        if tmp.exists():
            tmp.unlink()
        try:
            out = hdc(serial, "file", "recv", src, str(tmp), timeout=timeout)
            if "[fail]" in (out or "").lower():
                raise RuntimeError(f"hdc file recv failed for {src}: {(out or '').strip()}")
            if not tmp.is_file():
                raise RuntimeError(f"hdc file recv did not create {tmp}")
            os.replace(tmp, dst)
        except Exception:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise


def rm_device_files_chunked(serial, device_dir, names, label="rm device files"):
    if not is_hdc(serial):
        return roco_replay._rm_device_files_chunked(serial, device_dir, names, label=label)
    base = device_dir.rstrip("/")
    for i in range(0, len(names), 40):
        chunk = names[i : i + 40]
        paths = " ".join(shlex.quote(f"{base}/{n}") for n in chunk)
        dev_shell(serial, f"rm -f {paths}", timeout=60)


def landscape_size(serial):
    if not is_hdc(serial):
        return roco_replay.landscape_size(serial)
    try:
        out = dev_shell(serial, "hidumper -s 10 -a -a", timeout=15)
        m = re.search(r"(\d{3,4})\s*[xX*]\s*(\d{3,4})", out)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if min(a, b) >= 480 and max(a, b) >= 800:
                return max(a, b), min(a, b)
    except Exception:
        pass
    return 2848, 1276


def stop_game_app(serial):
    if is_hdc(serial):
        dev_shell(
            serial,
            f"aa force-stop {PACKAGE}; p=$(pidof {PACKAGE} 2>/dev/null || true); [ -n \"$p\" ] && kill -9 $p || true",
            timeout=20,
        )
    else:
        roco_replay.adb(serial, "shell", f"am force-stop {PACKAGE}", timeout=20)


def restore_device_clean(serial, device_base=None):
    """Stop game, clean GPU debug layers / residual .so / knobs, and verify clean restore."""
    if is_hdc(serial):
        try:
            stop_game_app(serial)
        except Exception:
            pass
        base_removed = True
        if device_base:
            try:
                chk_rm = dev_shell(
                    serial,
                    f"rm -rf {shlex.quote(device_base)} && test ! -e {shlex.quote(device_base)} && echo __ABSENT__",
                    timeout=30,
                ).strip()
                base_removed = chk_rm.endswith("__ABSENT__")
            except Exception:
                base_removed = False
        try:
            dev_shell(serial, "param set debug.graphic.debug_hap ''; param set debug.graphic.debug_layer ''", timeout=20)
        except Exception:
            pass
        try:
            clear_gles_knobs(serial)
        except Exception:
            pass
        try:
            dev_shell(serial, f"rm -f {shlex.quote(OHOS_SYS_SO_PATH)}", timeout=20)
        except Exception:
            pass
        try:
            dev_shell(serial, "power-shell suspend", timeout=15)
        except Exception:
            pass
        time.sleep(1.0)

        left_so = ""
        try:
            chk_so = dev_shell(
                serial,
                f"if [ -e {shlex.quote(OHOS_SYS_SO_PATH)} ]; then echo PRESENT; else echo __ABSENT__; fi",
                timeout=15,
            ).strip()
            if chk_so != "__ABSENT__":
                left_so = OHOS_SYS_SO_PATH if chk_so == "PRESENT" else f"check_unexpected:{chk_so}"
        except Exception as exc:
            left_so = f"check_failed:{exc}"

        left_knobs = []
        try:
            chk_cmd = "; ".join(
                f"v=$(param get debug.graphic.knobs.{k} 2>&1); "
                f"echo \"debug.graphic.knobs.{k}=$v\""
                for k in OHOS_KNOB_SUFFIXES
            )
            k_out = dev_shell(serial, f"{chk_cmd}; echo __KNOBS_OK__", timeout=25)
            lines = [ln.strip() for ln in k_out.splitlines() if ln.strip()]
            if not lines or lines[-1] != "__KNOBS_OK__":
                left_knobs = ["check_incomplete"]
            else:
                seen_keys = set()
                for ln in lines[:-1]:
                    if "=" not in ln:
                        left_knobs.append(f"unexpected:{ln}")
                        continue
                    k_full, raw_val = ln.split("=", 1)
                    seen_keys.add(k_full)
                    norm = parse_ohos_param_get(raw_val)
                    if norm:
                        left_knobs.append(f"{k_full}={norm}")
                expected_keys = {f"debug.graphic.knobs.{k}" for k in OHOS_KNOB_SUFFIXES}
                missing_keys = sorted(expected_keys - seen_keys)
                if missing_keys:
                    left_knobs.append(f"missing_keys:{','.join(missing_keys)}")
        except Exception as exc:
            left_knobs = [f"check_failed:{exc}"]

        try:
            chk_cfg = dev_shell(
                serial,
                f"if [ -e {shlex.quote(OHOS_KNOBS_CFG_PATH)} ]; then echo PRESENT; else echo __ABSENT__; fi",
                timeout=15,
            ).strip()
            if chk_cfg != "__ABSENT__":
                left_knobs.append(f"gles_knobs.cfg:{chk_cfg}")
        except Exception as exc:
            left_knobs.append(f"cfg_check_failed:{exc}")

        dbg_layer = ""
        dbg_hap = ""
        try:
            dbg_layer = parse_ohos_param_get(dev_shell(serial, "param get debug.graphic.debug_layer 2>&1", timeout=15))
            dbg_hap = parse_ohos_param_get(dev_shell(serial, "param get debug.graphic.debug_hap 2>&1", timeout=15))
        except Exception as exc:
            dbg_layer = f"check_failed:{exc}"

        pid_left = ""
        try:
            pid_left = dev_shell(serial, f"pidof {PACKAGE} || true", timeout=15).strip()
        except Exception as exc:
            pid_left = f"check_failed:{exc}"

        dbg_clean = (dbg_layer == "") and (dbg_hap == "")
        ok = base_removed and (not left_so) and (not left_knobs) and dbg_clean and (not pid_left)
        return {
            "base_removed": base_removed,
            "so_left": left_so,
            "knobs_left": left_knobs,
            "debug_graphic_layer": dbg_layer,
            "debug_graphic_hap": dbg_hap,
            "game_running": bool(pid_left),
            "ok": ok,
        }

    try:
        stop_game_app(serial)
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
    ap.add_argument("--serial", required=True, help="Target device serial (ADB serial or hdc:<serial> for OpenHarmony)")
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
    ap.add_argument("--motion", choices=("pan", "roam", "explore", "static"), default="pan", help="In-burst camera/character motion")
    ap.add_argument("--scene", default="mondstadt-field", help="Scene label written into report.json")
    ap.add_argument(
        "--compare-native",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run a 1-frame 8/8 byte-exact native self-comparison before burst capture",
    )
    ap.add_argument("--compare-native-height", type=int, default=0, help="Override native height for --compare-native (0=auto)")
    ap.add_argument("--max-battery-c", type=float, default=43.0, help="Refuse capture if battery temp exceeds this °C")
    ap.add_argument(
        "--min-battery-pct",
        type=int,
        default=0,
        help="Minimum battery capacity percent required to start capture (0=auto: 30 on hdc:, 0 on adb)",
    )
    ap.add_argument("--max-seconds", type=int, default=600, help="Gray-layer session timeout in seconds")
    ap.add_argument("--enter-timeout", type=int, default=180, help="Seconds to wait for entering open world")
    ap.add_argument("--settle", type=float, default=3.0, help="Seconds to settle after entering world")
    ap.add_argument(
        "--allow-motion-blur",
        action="store_true",
        help="Bypass the fail-closed preflight check requiring playerprefs entryType=11 index=0 (diagnostics only)",
    )
    ap.add_argument(
        "--cam-delta",
        default=None,
        help="Opt-in: frozen-frame camera delta-V spec (dx,dy,dz,yaw[,pitch][,pair|replace])",
    )
    ap.add_argument(
        "--csm-scale",
        type=int,
        choices=(1, 2, 4),
        default=1,
        help="Opt-in: upscale Deferred depth shadow maps (gles_replay_csm_scale=2|4; default 1=native)",
    )
    ap.add_argument(
        "--mid-fullres",
        action="store_true",
        help="Opt-in: lift Deferred screen-space GiMid passes to full tier resolution (gles_replay_mid_fullres=1)",
    )
    ap.add_argument(
        "--no-mid",
        action="store_true",
        help="Disable Deferred GiMid screen-space pass replay (gles_replay_mid=0; diagnostics only)",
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
    cam_delta = str(args.cam_delta or "").strip()
    if cam_delta:
        roles, chan_formats = apply_cam_delta_roles(chan_names, roles, chan_formats, cam_delta)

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
    if cam_delta:
        report["cam_delta"] = cam_delta
    if args.csm_scale > 1:
        report["csm_scale"] = args.csm_scale
    if args.mid_fullres:
        report["mid_fullres"] = True
    if args.no_mid:
        report["mid_disabled"] = True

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
        # 1. Pre-flight: battery temp/capacity & fail-closed motion-blur prefs check
        temp_c = battery_temp_c(serial)
        report["battery_temp_c_start"] = temp_c
        if temp_c is not None and temp_c > args.max_battery_c:
            raise RuntimeError(f"battery temp {temp_c:.1f}C exceeds --max-battery-c {args.max_battery_c:.1f}C")
        min_bat = args.min_battery_pct if args.min_battery_pct > 0 else (30 if is_hdc(serial) else 0)
        cap_pct = battery_capacity_pct(serial) if (min_bat > 0 or is_hdc(serial)) else None
        report["battery_pct_start"] = cap_pct
        if min_bat > 0 and (cap_pct is None or cap_pct < min_bat):
            raise RuntimeError(f"battery capacity {cap_pct!r}% below minimum {min_bat}%")

        prefs_text = read_device_prefs_xml(serial)
        if is_hdc(serial):
            mb_ok, mb_info, mb_err = parse_ohos_motion_blur_pref(prefs_text)
        else:
            mb_ok, mb_info, mb_err = gi_replay.parse_genshin_motion_blur_pref(prefs_text)
        report["motion_blur_pref"] = mb_info
        if not mb_ok and not args.allow_motion_blur:
            raise RuntimeError(f"motion-blur preflight failed: {mb_err}")
        step(f"preflight ok (temp={temp_c}C, bat={cap_pct}%, motion_blur={mb_info})")

        if args.compare_native_height:
            cmp_heights_spec = str(args.compare_native_height)
        elif is_hdc(serial):
            # OpenHarmony iGraphicsCore.z dynamically switches between 0.8x (688) and 1.0x (860);
            # passing both lets gles_replay auto-match whichever native height is active on that frame.
            cmp_heights_spec = "688,860"
        else:
            cmp_heights_spec = str(parse_screen_height_pref(prefs_text) or 860)

        device_parent = OHOS_HOST_FILES_DIR if is_hdc(serial) else f"/storage/emulated/0/Android/data/{PACKAGE}/files"
        run = CaptureRun.open(
            out_root=out_root,
            run_dir=args.run_dir,
            prefix="gi_gles",
            script="gi_gles_replay.py",
            package=PACKAGE,
            device_parent=device_parent,
            device_prefix="gg",
            allow_empty_dir=False,
            metadata={"heights": list(heights), "channels": list(chan_names), "motion": args.motion, "scene": args.scene},
        )
        device_base = run.device_base
        sandbox_base = f"{OHOS_SANDBOX_FILES_DIR}/{os.path.basename(device_base)}" if is_hdc(serial) else device_base
        report["run_id"] = run.run_id

        stop_game_app(serial)
        clear_gles_knobs(serial)
        if is_hdc(serial):
            dev_shell(serial, f"rm -f {shlex.quote(OHOS_HOST_FILES_DIR + '/gles_layer_out.json')}", timeout=15)
            dev_shell(serial, "power-shell wakeup", timeout=15)
        else:
            roco_replay.adb(serial, "shell", "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard", timeout=15)

        # 2. Launch managed GLES gray-layer session
        session_cmd = [
            pf_bin(), "gray-layer", "session",
            "--api", "gles", "--mode", "probe", "--package", PACKAGE,
            "--serial", serial, "--out", str(ctrl_dir),
            "--max-seconds", str(args.max_seconds),
            "--so", args.so,
            "--knob", "gles_replay=1",
            "--knob", f"gles_replay_base={sandbox_base}",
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
        sw_disp, sh_disp = landscape_size(serial) if is_hdc(serial) else (0, 0)
        while time.monotonic() - t_enter < args.enter_timeout:
            if is_hdc(serial):
                raw_probe = dev_shell(
                    serial,
                    f"cat {shlex.quote(OHOS_HOST_FILES_DIR + '/gles_layer_out.json')} 2>/dev/null || true",
                    timeout=15,
                ).strip()
                world_now = False
                if raw_probe:
                    try:
                        pr = json.loads(raw_probe)
                        if int(pr.get("last_frame_fbo_binds") or 0) >= 25 and int(pr.get("last_frame_draws") or 0) >= 200:
                            world_now = True
                    except Exception:
                        pass
                if world_now:
                    seen += 1
                    if seen >= 2:
                        entered = True
                        break
                else:
                    seen = 0
                    if time.monotonic() - t_enter >= 16.0 and time.monotonic() - last_tap >= 6.0:
                        cx, cy = sw_disp // 2, sh_disp // 2
                        dev_shell(serial, f"uinput -T -c {cx} {cy} >/dev/null 2>&1 || true", timeout=15)
                        dev_shell(serial, f"uinput -T -c {cy} {cx} >/dev/null 2>&1 || true", timeout=15)
                        last_tap = time.monotonic()
            else:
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
        pid = dev_shell(serial, f"pidof {PACKAGE} || true", timeout=15).strip()
        if not pid:
            raise RuntimeError("game pid missing after entering world")
        step(f"entered open world (pid={pid})")

        def apply_shadow_knobs():
            if args.no_mid:
                set_knob(serial, "gles_replay_mid", 0)
            if args.mid_fullres:
                set_knob(serial, "gles_replay_mid_fullres", 1)
            if args.csm_scale > 1:
                set_knob(serial, "gles_replay_csm_scale", args.csm_scale)

        # 4. Optional native 1:1 8/8 self-comparison gate
        if args.compare_native:
            s_cmp = None
            ok_cmp = False
            cmp_err = None
            cur_heights_spec = cmp_heights_spec
            max_cmp_attempts = 2 if not args.compare_native_height else 1
            for attempt in range(max_cmp_attempts):
                cmp_tag = "cmp_nat" if attempt == 0 else f"cmp_nat_{attempt}"
                cmp_dir = f"{device_base}/{cmp_tag}"
                set_knob(serial, "gles_replay_heights", cur_heights_spec)
                set_knob(serial, "gles_replay_channels", "all")
                set_knob(serial, "gles_replay_compare", 1)
                set_knob(serial, "gles_replay_burst", 0)
                apply_shadow_knobs()
                set_knob(serial, "gles_replay_go", cmp_tag)
                s_cmp = None
                for _ in range(30):
                    time.sleep(1.0)
                    chk = root_sh(
                        serial, f"[ -s {shlex.quote(cmp_dir + '/replay_summary.json')} ] && echo YES || true", timeout=15
                    ).strip()
                    if chk == "YES":
                        raw_js = root_sh(
                            serial, f"cat {shlex.quote(cmp_dir + '/replay_summary.json')}", timeout=30
                        )
                        s_cmp = json.loads(raw_js)
                        break
                ok_cmp, cmp_err = validate_native_compare(s_cmp)
                root_sh(serial, f"rm -rf {shlex.quote(cmp_dir)}", timeout=30)
                if ok_cmp:
                    break
                # If auto mode encountered a different dynamic native height (or a transient uncompared
                # stage during resolution switch), adapt to observed native_size[1] and retry once;
                # any actual pixel mismatch (valid=True, byte_identical=False) fails immediately.
                if attempt + 1 < max_cmp_attempts and isinstance(s_cmp, dict):
                    obs_sz = s_cmp.get("native_size")
                    cmp_map = s_cmp.get("compare") or {}
                    has_pixel_diff = any(
                        isinstance(cmp_map.get(k), dict) and cmp_map[k].get("valid") and not cmp_map[k].get("byte_identical")
                        for k in REQUIRED_COMPARE_KEYS
                    )
                    if not has_pixel_diff and isinstance(obs_sz, list) and len(obs_sz) == 2 and int(obs_sz[1]) > 0:
                        obs_h = int(obs_sz[1])
                        cur_heights = {int(x) for x in cur_heights_spec.split(",") if x.isdigit()}
                        cur_heights.add(obs_h)
                        cur_heights_spec = ",".join(str(x) for x in sorted(cur_heights))
                        time.sleep(2.0)
                        continue
                break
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
            if not ok_cmp:
                raise RuntimeError(f"pre-burst native 1:1 compare failed: {cmp_err}")
            step(f"native 1:1 compare 8/8 byte-exact passed ({s_cmp.get('native_size')})")

        # 5. Trigger continuous multi-tier burst with concurrent causal motion
        bdir = f"{device_base}/burst"
        local = run.reserve_segment_dir("burst")
        set_knob(serial, "gles_replay_heights", ",".join(map(str, heights)))
        set_knob(serial, "gles_replay_channels", ",".join(chan_names))
        set_knob(serial, "gles_replay_compare", 0)
        set_knob(serial, "gles_replay_burst", args.burst)
        apply_shadow_knobs()
        if cam_delta:
            set_knob(serial, "gles_replay_cam_delta", cam_delta)

        action_windows = []
        stop_motion = threading.Event()
        motion_thread = None

        def shell_fn(cmd, timeout=15):
            return dev_shell(serial, cmd, timeout=timeout)

        def swipe_cmd(x0, y0, x1, y1, dur_ms):
            if is_hdc(serial):
                return f"uinput -T -m {x0} {y0} {x1} {y1} {dur_ms} >/dev/null"
            return f"input swipe {x0} {y0} {x1} {y1} {dur_ms}"

        if args.motion != "static":
            # Use display landscape size for touch injection
            sw, sh_px = landscape_size(serial)

            def motion_worker():
                time.sleep(0.15)
                turn = 0
                while not stop_motion.is_set():
                    try:
                        if args.motion == "pan":
                            x0, x1 = (int(0.68 * sw), int(0.46 * sw)) if turn % 2 == 0 else (int(0.46 * sw), int(0.68 * sw))
                            y = int(0.50 * sh_px)
                            w0, w1 = roco_replay._timed_device_input(shell_fn, swipe_cmd(x0, y, x1, y, 1600), timeout=10)
                            action_windows.append((w0, w1))
                        elif args.motion == "roam":
                            jx, jy = int(0.18 * sw), int(0.76 * sh_px)
                            w0, w1 = roco_replay._timed_device_input(
                                shell_fn, swipe_cmd(jx, jy, jx, int(0.56 * sh_px), 1200), timeout=10
                            )
                            action_windows.append((w0, w1))
                            if stop_motion.is_set():
                                break
                            x0, x1 = (int(0.66 * sw), int(0.48 * sw)) if turn % 2 == 0 else (int(0.48 * sw), int(0.66 * sw))
                            y = int(0.50 * sh_px)
                            w0, w1 = roco_replay._timed_device_input(shell_fn, swipe_cmd(x0, y, x1, y, 900), timeout=10)
                            action_windows.append((w0, w1))
                        elif args.motion == "explore":
                            # Continuous forward run + smooth unidirectional camera sweep (zero back-and-forth oscillation,
                            # high viewpoint diversity unique_8 >= 6/8 while keeping per-frame yaw smooth for SIFT/G3).
                            jx, jy = int(0.18 * sw), int(0.76 * sh_px)
                            sprint_x, sprint_y = int(0.90 * sw), int(0.84 * sh_px)
                            if turn % 2 == 0:
                                tap_cmd = (
                                    f"uinput -T -c {sprint_x} {sprint_y} >/dev/null 2>&1; "
                                    if is_hdc(serial)
                                    else f"input tap {sprint_x} {sprint_y}; "
                                )
                                w0, w1 = roco_replay._timed_device_input(
                                    shell_fn, tap_cmd + swipe_cmd(jx, jy, jx, int(0.50 * sh_px), 1400), timeout=10
                                )
                                action_windows.append((w0, w1))
                            else:
                                x0, x1 = int(0.68 * sw), int(0.44 * sw)
                                y = int(0.50 * sh_px)
                                w0, w1 = roco_replay._timed_device_input(shell_fn, swipe_cmd(x0, y, x1, y, 1200), timeout=10)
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
        trigger_cmd = (
            "param set debug.graphic.knobs.gles_replay_go burst >/dev/null && date +%s%N"
            if is_hdc(serial)
            else "setprop debug.knobs.gles_replay_go burst && date +%s%N"
        )
        trigger_out = dev_shell(serial, trigger_cmd, timeout=15)
        trigger_wall_ns = roco_replay._parse_single_wall_ns(trigger_out, label="burst trigger wall clock")
        step(f"burst armed (n={args.burst}, heights={heights}, channels={chan_names}, motion={args.motion})")

        summary_ready = False
        refused = False
        t_wait = time.monotonic()
        burst_timeout = max(120.0, args.burst * 3.0 + 60.0)
        while time.monotonic() - t_wait < burst_timeout:
            chk = root_sh(
                serial,
                f"if [ -s {shlex.quote(bdir + '/summary.json')} ]; then echo SUMMARY; "
                f"elif [ -s {shlex.quote(bdir + '/refused.json')} ]; then echo REFUSED; fi",
                timeout=15,
            ).strip()
            if chk == "SUMMARY":
                summary_ready = True
                break
            if chk == "REFUSED":
                refused = True
                break
            if dev_shell(serial, f"pidof {PACKAGE} || true", timeout=15).strip() != pid:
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
        stop_game_app(serial)
        step("burst finished on device; stopped game before pulling files")

        # 6. Pull & SHA-256 verify summary, index.csv, manifests, and raw files
        pull_files_staged(serial, bdir, local, ["summary.json"])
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

        pull_files_staged(serial, bdir, local, ["index.csv"])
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
        pull_files_staged(serial, bdir, local, expected_manifests)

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
        dev_entries = set(list_device_dir_strict(serial, bdir))
        if dev_entries != expected_all_names:
            raise RuntimeError(
                f"burst device dir mismatch: unexpected={sorted(dev_entries - expected_all_names)[:5]}, "
                f"missing={sorted(expected_all_names - dev_entries)[:5]}"
            )

        run.record_file(local / "summary.json", kind="summary")
        run.set_clock(local / "index.csv")

        raw_bytes = 0
        min_h = min(heights)
        non_const_channels = {
            "tonemapped", "albedo", "normal", "depth", "lit_hdr",
            "right_tonemapped", "right_albedo", "right_normal", "right_depth", "right_lit_hdr",
        }
        pull_t0 = time.monotonic()
        for idx, (fnum, ts, dt, wall_ns, raw_files, parsed_meta) in enumerate(parsed_frames):
            pull_files_staged(serial, bdir, local, raw_files)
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
            rm_device_files_chunked(serial, bdir, sorted(expected_all_names), label="rm verified gi gles burst")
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
