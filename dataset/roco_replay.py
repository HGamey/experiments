#!/usr/bin/env python3
"""Capture multi-resolution native GLES replay channels of a logged-in Roco Kingdom World session via managed device lease."""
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
OPTIONAL_ATTACHMENT_ROLES = {
    "u0": "ui",
    "h0": "ui_layer",
    "s0": "dynamic_mask",
    "p0": "right_tonemapped",
    "k0": "right_lit_hdr",
    "q3": "right_depth",
    "z0": "right_dynamic_mask",
}
ALL_ATTACHMENT_ROLES = {**ATTACHMENT_ROLES, **OPTIONAL_ATTACHMENT_ROLES}
REQUIRED_CHANNELS = ("tonemapped", "lit_hdr", "depth")
DEPTH_CHANNELS = ("depth", "right_depth")
HDR_CHANNELS = ("lit_hdr", "right_lit_hdr")
COLOR_CHANNELS = ("tonemapped", "right_tonemapped", "ui")
MASK_CHANNELS = ("dynamic_mask", "right_dynamic_mask")
SCALAR_GRID_CHANNELS = (*DEPTH_CHANNELS, *MASK_CHANNELS)
ALLOW_CONST_CHANNELS = (*MASK_CHANNELS, "ui_layer")
REQUIRED_COMPARE_KEYS = ("p02_c0", "p02_c1", "p06_c0", "p22_c0")
RAW_RE = re.compile(r"^f(\d+)_replay_(t|l|g|u|h|s|p|k|q|z)_a(\d+)_(\d+)x(\d+)\.raw$")


def _cam_delta_spec_is_replace(spec):
    return any(tok.strip() == "replace" for tok in str(spec or "").split(","))


def _parse_cam_delta_specs(raw):
    text = str(raw or "").strip()
    if not text:
        return []
    specs = [part.strip() for part in text.split(";") if part.strip()]
    modes = {_cam_delta_spec_is_replace(s) for s in specs}
    if len(modes) > 1:
        raise ValueError(f"--cam-delta cannot mix pair and replace modes in one run: {raw!r}")
    return specs


def _active_attachment_roles(args):
    roles = dict(ATTACHMENT_ROLES)
    if getattr(args, "ui", False):
        roles["u0"] = "ui"
    if getattr(args, "ui_layer", False):
        roles["h0"] = "ui_layer"
    if getattr(args, "dynamic_mask", False):
        roles["s0"] = "dynamic_mask"
    delta_specs = _parse_cam_delta_specs(getattr(args, "cam_delta", None))
    if delta_specs and not _cam_delta_spec_is_replace(delta_specs[0]):
        roles["p0"] = "right_tonemapped"
        roles["k0"] = "right_lit_hdr"
        roles["q3"] = "right_depth"
        if getattr(args, "dynamic_mask", False):
            roles["z0"] = "right_dynamic_mask"
    return roles


def _opt_in_knobs(args):
    knobs = {}
    if getattr(args, "ui", False):
        knobs["gles_replay_ui"] = "1"
    if getattr(args, "ui_layer", False):
        knobs["gles_replay_uimatte"] = "1"
    if getattr(args, "dynamic_mask", False):
        knobs["gles_replay_char_mask"] = "1"
    if getattr(args, "camera_pose", False):
        knobs["gles_replay_ue4_cam"] = "1"
    delta_specs = _parse_cam_delta_specs(getattr(args, "cam_delta", None))
    if delta_specs:
        knobs["gles_replay_cam_delta"] = delta_specs[0]
    force_samples = int(getattr(args, "force_samples", 0) or 0)
    if force_samples > 0:
        knobs["gles_replay_force_samples"] = str(force_samples)
    return knobs
MAX_STAGE_CMD_BYTES = 28000
# Safe right-half camera pan band: strictly > 0.50w so camera drag registers,
# <= 0.69w so neither endpoint hits the right-edge 4-line quest tracker
# (x >= 0.74w in minimap HUD mode, which triggers Quest Vision and zeroes depth),
# and y = 0.42h to stay clear of top buttons and the interact pill (y >= 0.46h).
PAN_X0_FRAC = 0.51
PAN_X1_FRAC = 0.69
PAN_Y_FRAC = 0.42


def _camera_pan_band(width, height):
    """Return (x0, x1, y) pixel coordinates for safe right-half camera pan swipes."""
    x0 = int(width * PAN_X0_FRAC)
    x1 = int(width * PAN_X1_FRAC)
    y = int(height * PAN_Y_FRAC)
    if x0 <= width // 2:
        x0 = width // 2 + 1
    if x1 <= x0:
        x1 = min(width - 1, x0 + 1)
    return x0, x1, y


class StageCleanupError(RuntimeError):
    def __init__(self, message, stage_cleanup_errors):
        super().__init__(message)
        self.stage_cleanup_errors = list(stage_cleanup_errors)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
        return adb(serial, "shell", adb_root.root_shell_arg(serial, inner), timeout=timeout)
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


def pull_files_staged(serial, directory, local, names):
    """Stage device files into /data/local/tmp and pull atomically with device stat+sha256 verification."""
    clean = _validate_pull_names(names)
    if not clean:
        return set()
    if not directory:
        raise ValueError("empty device directory")
    local_dir = Path(local)
    local_dir.mkdir(parents=True, exist_ok=True)
    dev_sizes, dev_shas = _device_source_digests(serial, directory, clean)

    stage = f"/data/local/tmp/roco_pull_{os.getpid()}_{time.time_ns()}"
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

        with tempfile.TemporaryDirectory(dir=local_dir, prefix=".roco_pull_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            res = subprocess.run(
                ["adb", "-s", serial, "pull", f"{stage}/.", str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=300,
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
        return set(clean)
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


def _list_device_dir_strict(serial, directory):
    """List every entry directly inside directory (excluding . and ..), failing on error or truncation."""
    dir_q = shlex.quote(directory)
    sentinel = "__ROCO_LS_OK__"
    out = _adb_root_cmd(
        serial,
        f"ls -1A {dir_q} && echo {sentinel}",
        timeout=60,
        label="burst dir list",
    )
    lines = [line.rstrip("\r") for line in (out or "").splitlines()]
    while lines and lines[-1] == "":
        lines.pop()
    if not lines or lines[-1] != sentinel:
        raise RuntimeError(f"{directory}: incomplete directory listing (missing sentinel)")
    return sorted(line for line in lines[:-1] if line)


def _rm_device_files_chunked(serial, directory, names, *, label="rm verified device files"):
    clean = _validate_pull_names(names)
    if not clean:
        return
    src_root = directory.rstrip("/")
    base_overhead = len("su -c 'rm -f '") + 64
    for chunk in _chunk_names(
        clean,
        base_overhead,
        lambda n: len(shlex.quote(f"{src_root}/{n}")) + 2,
    ):
        paths = [f"{src_root}/{n}" for n in chunk]
        _adb_root_cmd(serial, "rm -f " + shlex.join(paths), timeout=60, label=label)


def _parse_single_wall_ns(text, label="device wall clock"):
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not lines or not lines[-1].isdigit():
        raise RuntimeError(f"invalid {label} output: {text!r}")
    val = int(lines[-1])
    if val <= 0:
        raise RuntimeError(f"non-positive {label}: {val}")
    return val


def _timed_device_input(shell_fn, input_cmd, timeout=15):
    out = shell_fn(
        f"t0=$(date +%s%N) && {input_cmd} && t1=$(date +%s%N) && printf '%s %s\\n' \"$t0\" \"$t1\"",
        timeout=timeout,
    )
    lines = [line.strip() for line in (out or "").splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"missing device clock output for {input_cmd!r}")
    parts = lines[-1].split()
    if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        raise RuntimeError(f"invalid device clock output for {input_cmd!r}: {lines[-1]!r}")
    t0_ns, t1_ns = int(parts[0]), int(parts[1])
    if t0_ns <= 0 or t1_ns < t0_ns:
        raise RuntimeError(f"non-monotonic device clock ({t0_ns}..{t1_ns}) for {input_cmd!r}")
    return t0_ns, t1_ns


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
        adb_root.adb_root_argv(serial, "exec-out", command),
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


def parse_raw_full(name):
    """Parse f{frame}_replay_{stage}_a{att}_{W}x{H}.raw -> (frame_num, role_key, channel, w, h)."""
    m = RAW_RE.fullmatch(name)
    if not m:
        raise ValueError(f"unexpected Roco raw filename: {name!r}")
    fnum, stage, att, w_s, h_s = m.groups()
    key = stage + att
    if key not in ALL_ATTACHMENT_ROLES:
        raise ValueError(f"unexpected Roco attachment role {key!r} in {name!r}")
    return int(fnum), key, ALL_ATTACHMENT_ROLES[key], int(w_s), int(h_s)


def parse_raw_meta(name):
    """Parse f{frame}_replay_{stage}_a{att}_{W}x{H}.raw -> (channel, w, h)."""
    _, _, ch, w, h = parse_raw_full(name)
    return ch, w, h


def check_raw(path, width, height, channel):
    if width <= 0 or height <= 0:
        raise ValueError(f"{path.name}: invalid dimensions {width}x{height}")
    pixels = width * height
    bpp = 1 if channel in MASK_CHANNELS else 4
    if path.stat().st_size != pixels * bpp:
        raise ValueError(f"{path.name}: expected {pixels * bpp} bytes, got {path.stat().st_size}")
    if channel in ALLOW_CONST_CHANNELS:
        return
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        words = np.fromfile(path, dtype="<u4")
        if words.size != pixels:
            raise ValueError(f"{path.name}: expected {pixels} pixels, got {words.size}")
        if channel in DEPTH_CHANNELS:
            d = words & np.uint32(0xFFFFFF)
            if int(d.min()) == int(d.max()):
                raise ValueError(f"{path.name}: constant D24 depth {int(d[0])}")
            nonzero_stencil = int(np.count_nonzero(words >> np.uint32(24)))
            if nonzero_stencil:
                raise ValueError(f"{path.name}: {nonzero_stencil} nonzero stencil pixels")
        elif channel in HDR_CHANNELS:
            if not np.any(words) or int(words.min()) == int(words.max()):
                raise ValueError(f"{path.name}: constant HDR color")
            nonfinite = int(
                np.count_nonzero(
                    ((words & np.uint32(0x7C0)) == np.uint32(0x7C0))
                    | ((words & np.uint32(0x3E0000)) == np.uint32(0x3E0000))
                    | ((words & np.uint32(0xF8000000)) == np.uint32(0xF8000000))
                )
            )
            if nonfinite:
                raise ValueError(f"{path.name}: {nonfinite} nonfinite B10G11R11 HDR pixels")
        elif channel in COLOR_CHANNELS:
            if not np.any(words) or int(words.min()) == int(words.max()):
                raise ValueError(f"{path.name}: constant RGBA8 {channel} color")
        return

    words = array("I")
    with path.open("rb") as raw:
        words.fromfile(raw, pixels)
    if sys.byteorder != "little":
        words.byteswap()
    if channel in DEPTH_CHANNELS:
        first = words[0] & 0xFFFFFF
        if all((v & 0xFFFFFF) == first for v in words):
            raise ValueError(f"{path.name}: constant D24 depth {first}")
        nonzero_stencil = sum(1 for v in words if (v >> 24) != 0)
        if nonzero_stencil:
            raise ValueError(f"{path.name}: {nonzero_stencil} nonzero stencil pixels")
    elif channel in HDR_CHANNELS:
        if not any(words) or min(words) == max(words):
            raise ValueError(f"{path.name}: constant HDR color")
        nonfinite = sum(
            1 for v in words
            if (v & 0x7C0) == 0x7C0 or (v & 0x3E0000) == 0x3E0000 or (v & 0xF8000000) == 0xF8000000
        )
        if nonfinite:
            raise ValueError(f"{path.name}: {nonfinite} nonfinite B10G11R11 HDR pixels")
    elif channel in COLOR_CHANNELS:
        if not any(words) or min(words) == max(words):
            raise ValueError(f"{path.name}: constant RGBA8 {channel} color")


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
        if channel in MASK_CHANNELS:
            for j in range(58):
                row = ((2 * j + 1) * height // 116) * width
                for i in range(128):
                    values.append(data[row + (2 * i + 1) * width // 256])
            return values
        for j in range(58):
            row = ((2 * j + 1) * height // 116) * width
            for i in range(128):
                pos = 4 * (row + (2 * i + 1) * width // 256)
                pixel = struct.unpack_from("<I", data, pos)[0]
                if channel in DEPTH_CHANNELS:
                    values.append((pixel & 0xFFFFFF) / 0xFFFFFF)
                elif channel in HDR_CHANNELS:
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


def validate_segment(segment, local, heights, compare_source, acquired_files=None, required_channels=None):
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

    req_ch = tuple(required_channels) if required_channels is not None else REQUIRED_CHANNELS
    missing = [(h, ch) for h in heights for ch in req_ch if (h, ch) not in seen_pairs]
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
            peak = 1.0 if ch in DEPTH_CHANNELS else 255.0
            rmse = math.sqrt(statistics.mean((a - b) ** 2 for a, b in zip(ref, g))) / peak
            alignment[f"{rh}_{ch}_rmse"] = round(rmse, 6)
            offsets[f"{rh}_{ch}"] = list(
                best_grid_offset(ref, g, depth=(ch in SCALAR_GRID_CHANNELS))
            )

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
    burst = int(getattr(args, "burst", 0) or 0)
    burst_motion = (getattr(args, "burst_motion", "pan") or "pan") if burst > 0 else None
    meta = {
        "scene": args.scene,
        "heights": list(heights),
        "sig": DEFAULT_SIG,
        "so_sha256": so_sha256,
        "compare_source": bool(args.compare_source),
        "burst": burst,
        "burst_motion": burst_motion,
    }
    for flag in ("ui", "ui_layer", "dynamic_mask", "camera_pose"):
        if getattr(args, flag, False):
            meta[flag] = True
    if getattr(args, "cam_delta", None):
        meta["cam_delta"] = str(args.cam_delta).strip()
    return meta


def capture(args, out):
    burst = int(getattr(args, "burst", 0) or 0)
    burst_motion = getattr(args, "burst_motion", "pan") or "pan"
    pre_walk = int(getattr(args, "pre_walk", 0) or 0)
    if burst == 1 and burst_motion != "static":
        if isinstance(out, CaptureRun):
            out.finalize(ok=False)
            out.close()
        print(
            json.dumps(
                {
                    "error": "--burst 1 requires --burst-motion static (motion burst needs --burst >= 2)",
                    "restored": True,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 1
    if burst > 0 and getattr(args, "compare_source", False):
        if isinstance(out, CaptureRun):
            out.finalize(ok=False)
            out.close()
        print(
            json.dumps(
                {"error": "--burst cannot be combined with --compare-source", "restored": True},
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 1
    if burst > 0 and (getattr(args, "resume", None) or (isinstance(out, CaptureRun) and out.resumed_count > 0)):
        if isinstance(out, CaptureRun):
            out.close()
        print(
            json.dumps(
                {"error": "--burst cannot be combined with --resume", "restored": True},
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 1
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
                device_parent=f"/data/data/{PACKAGE}/files" if burst > 0 else f"/storage/emulated/0/Android/data/{PACKAGE}/files",
                device_prefix="rb" if burst > 0 else "roco_replay",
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
        return shell(adb_root.root_shell_arg(serial, cmd), timeout=timeout)

    base = run.device_base
    heights = (720,) if args.compare_source else args.heights
    ctrl = str(ctrl_path)
    active_roles = _active_attachment_roles(args)
    active_channels = tuple(active_roles.values())
    opt_knobs = _opt_in_knobs(args)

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
    for k, v in opt_knobs.items():
        props["debug.knobs." + k] = v
    if burst > 0:
        props["debug.knobs.gles_replay_burst"] = str(burst)
        props["debug.knobs.gles_replay_stop"] = ""
    originals = {}
    orig_gles_layers = None

    def apply(values):
        shell(" && ".join(f"setprop {k} {shlex.quote(v)}" for k, v in values.items()))

    force_samples = int(getattr(args, "force_samples", 0) or 0)
    report = {
        "run_id": run.run_id,
        "package": PACKAGE,
        "sig": DEFAULT_SIG,
        "pass_signature": DEFAULT_SIG,
        "api": "gles",
        "samples": force_samples if force_samples > 0 else 4,
        "row_order": "top_first",
        "attachment_roles": dict(active_roles),
        "compare_source": args.compare_source,
        "heights": list(heights),
        "height_tiers": list(heights),
        "scene": args.scene,
        "frames": [],
        "steps": [],
    }
    if force_samples > 0:
        report["force_samples"] = force_samples
    if run.metadata and run.metadata.get("so_sha256") is not None:
        report["so_sha256"] = run.metadata["so_sha256"]
    for flag in ("ui", "ui_layer", "dynamic_mask", "camera_pose"):
        if getattr(args, flag, False):
            report[flag] = True
    if getattr(args, "cam_delta", None):
        report["cam_delta"] = str(args.cam_delta).strip()
    if burst > 0:
        report["burst"] = burst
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
    preserve_device_files = False
    diagnostics_collected = False
    rendering_stopped = False
    stage_cleanup_errors = []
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

    def collect_diagnostics():
        nonlocal diagnostics_collected
        if diagnostics_collected or not owned_app_launched:
            return
        diagnostics_collected = True
        try:
            m = read_marker()
            if m is not None:
                (out / "last-marker.json").write_text(json.dumps(m, indent=2))
            cur_pid = report.get("pid") or shell("pidof " + PACKAGE + " || true")
            if cur_pid and cur_pid.isdigit():
                (out / "replay.log").write_text(
                    adb(serial, "logcat", "-d", "--pid=" + cur_pid, "-s", "gles_refknobs:I", "gles_replay:I", "*:S")[-200000:]
                )
        except (OSError, subprocess.SubprocessError) as exc:
            report["diagnostics_error"] = str(exc)

    def stop_rendering():
        nonlocal rendering_stopped
        if rendering_stopped:
            return
        collect_diagnostics()
        if proc is not None:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            proc.wait(timeout=125)
            control = Path(ctrl) / "session-control.json"
            report["recovery"] = json.loads(control.read_text())["recovery"] if control.exists() else None
            rendering_stopped = True
        elif owned_app_launched:
            shell("am force-stop " + PACKAGE)
            rendering_stopped = True
        else:
            rendering_stopped = True

    try:
        if use_session:
            if burst > 0:
                if root("test ! -e " + shlex.quote(base) + " && echo absent") != "absent":
                    raise RuntimeError(f"burst output directory already exists: {base}")
                owned_base = True
            ctrl_path.mkdir(parents=True, exist_ok=True)
            with (ctrl_path / "control.log").open("w") as log:
                if burst > 0:
                    sess_cmd = [
                        replay.PF, "gray-layer", "session",
                        "--api", "gles",
                        "--package", PACKAGE,
                        "--serial", serial,
                        "--mode", "probe",
                        "--keep-prop",
                        "--out", ctrl,
                        "--max-seconds", str(args.session_seconds),
                        "--knob", "gles_replay=1",
                        "--knob", f"gles_replay_base={base}",
                        "--knob", "gles_replay_go=",
                        "--knob", "gles_replay_heights=" + ",".join(map(str, heights)),
                        "--knob", "gles_replay_compare=0",
                        "--knob", "gles_replay_fmt=platform",
                        "--knob", "gles_replay_trace=0",
                        "--knob", "gles_replay_ext_msaa=1",
                        "--knob", f"gles_replay_burst={burst}",
                        "--knob", "gles_replay_stop=",
                    ]
                else:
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
                for k, v in opt_knobs.items():
                    sess_cmd.extend(["--knob", f"{k}={v}"])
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
            mode_str = "probe (burst)" if burst > 0 else "replay"
            step(f"session ready (phonefarm --api gles --mode {mode_str})")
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

        if pre_walk > 0:
            w, h = landscape_size(serial)
            jx, jy = int(w * 0.207), int(h * 0.723)
            px0, px1, py = _camera_pan_band(w, h)
            for k in range(pre_walk):
                shell(f"input swipe {jx} {jy} {jx} {int(h * 0.42)} 900")
                if k % 2 == 1:
                    shell(f"input swipe {px0} {py} {px1} {py} 500")
                time.sleep(0.5)
            step(f"pre-walk completed ({pre_walk} steps)")

        if burst > 0:
            bdir = base + "/burst"
            local = run.reserve_segment_dir("burst")
            stop_move = threading.Event()
            motion_ready = threading.Event()
            burst_triggered = threading.Event()
            move_err = []
            action_windows = []
            mw = mh = 0

            def motion_worker():
                try:
                    jx, jy = int(mw * 0.207), int(mh * 0.723)
                    px0, px1, py = _camera_pan_band(mw, mh)
                    sprint_x, sprint_y = int(mw * 0.865), int(mh * 0.850)
                    motion_ready.set()
                    while not burst_triggered.wait(0.05):
                        if stop_move.is_set():
                            return
                    k = 0
                    while not stop_move.is_set():
                        if burst_motion == "pan":
                            a, b = (px0, px1) if k % 2 == 0 else (px1, px0)
                            cmd = f"input swipe {a} {py} {b} {py} 950"
                        elif burst_motion == "walk":
                            if k % 3 == 2:
                                a, b = (px0, px1) if (k // 3) % 2 == 0 else (px1, px0)
                                cmd = f"input swipe {a} {py} {b} {py} 700"
                            else:
                                dx = 0.05 if k % 2 == 0 else -0.05
                                cmd = f"input swipe {jx} {jy} {int(jx + mw * dx)} {int(mh * 0.42)} 950"
                        elif burst_motion == "run":
                            if k == 0:
                                cmd = f"input tap {sprint_x} {sprint_y} && input swipe {jx} {jy} {jx} {int(mh * 0.40)} 1050"
                            elif k % 4 == 3:
                                a, b = (px0, px1) if (k // 4) % 2 == 0 else (px1, px0)
                                cmd = f"input swipe {a} {py} {b} {py} 650"
                            else:
                                cmd = f"input swipe {jx} {jy} {jx} {int(mh * 0.40)} 1050"
                        elif burst_motion == "orbit":
                            # Unidirectional camera orbit + diagonal walk steps (zero back-and-forth oscillation -> high unique_8)
                            if k % 2 == 0:
                                cmd = f"input swipe {px1} {py} {px0} {py} 850"
                            else:
                                dx = 0.06 if (k // 2) % 2 == 0 else -0.06
                                cmd = f"input swipe {jx} {jy} {int(jx + mw * dx)} {int(mh * 0.44)} 900"
                        act_start_ns, act_end_ns = _timed_device_input(shell, cmd, timeout=15)
                        action_windows.append((act_start_ns, act_end_ns))
                        k += 1
                        stop_move.wait(0.2)
                except Exception as exc:
                    move_err.append(str(exc))
                finally:
                    motion_ready.set()

            mover = None
            if burst_motion != "static":
                mw, mh = landscape_size(serial)
                mover = threading.Thread(target=motion_worker, daemon=True)
                mover.start()
            trigger_wall_ns = None
            burst_refused = False
            try:
                if mover is not None:
                    if not motion_ready.wait(timeout=15):
                        raise RuntimeError(f"burst motion '{burst_motion}' failed to initialize")
                run.mark_device_segment_pending("burst", bdir, local_dir=local)
                preserve_device_files = True
                trigger_out = shell("setprop debug.knobs.gles_replay_go burst && date +%s%N")
                trigger_wall_ns = _parse_single_wall_ns(trigger_out, label="burst trigger wall clock")
                if mover is not None:
                    burst_triggered.set()
                step(f"triggered continuous GLES burst ({burst} frames, motion={burst_motion})")
                b_deadline = time.monotonic() + max(180, 4 * burst)
                while time.monotonic() < b_deadline:
                    if move_err:
                        raise RuntimeError(f"burst motion failed: {move_err[0]}")
                    if root(f"test -e {shlex.quote(bdir)}/refused.json && echo yes || true") == "yes":
                        burst_refused = True
                        break
                    if root(f"test -e {shlex.quote(bdir)}/summary.json && echo yes || true") == "yes":
                        break
                    if shell("pidof " + PACKAGE + " || true") != pid:
                        raise RuntimeError("game exited during burst")
                    time.sleep(0.25)
                else:
                    raise RuntimeError("burst timed out waiting for summary.json")
            finally:
                stop_move.set()
                burst_triggered.set()
                if mover is not None:
                    mover.join(timeout=15)
            if mover is not None and mover.is_alive():
                raise RuntimeError("burst motion thread did not finish before teardown")
            if move_err and not burst_refused:
                raise RuntimeError(f"burst motion failed: {move_err[0]}")

            if burst_refused:
                stop_rendering()
                step("stopped game after burst refusal")
                pull_files_staged(serial, bdir, local, ["refused.json"])
                run.record_file(local / "refused.json", kind="refused")
                reason_txt = (local / "refused.json").read_text(encoding="utf-8").strip()
                try:
                    refusal_entries = _list_device_dir_strict(serial, bdir)
                except Exception:
                    refusal_entries = None
                if refusal_entries == ["refused.json"]:
                    try:
                        def _remove_sole_refusal():
                            _rm_device_files_chunked(serial, bdir, ["refused.json"], label="rm refused.json")
                            _adb_root_cmd(serial, f"rmdir {shlex.quote(bdir)}", timeout=60, label="rmdir refused burst dir")

                        run.complete_device_segment("burst", _remove_sole_refusal, allow_unrecorded=True)
                        preserve_device_files = False
                    except Exception:
                        preserve_device_files = True
                else:
                    preserve_device_files = True
                raise RuntimeError("burst refused: " + reason_txt)

            if shell("pidof " + PACKAGE + " || true") != pid:
                raise RuntimeError("game process changed before burst readback completed")

            # Stop the game and gray-layer session BEFORE inspecting/pulling burst files so the device
            # directory is quiescent, CPU/USB are idle, and session max-seconds cannot interrupt transfer.
            stop_rendering()
            step("stopped game before pulling burst files")

            # Pull & SHA-256 verify summary.json directly by required name (never via ls or unverified cat).
            pull_files_staged(serial, bdir, local, ["summary.json"])
            summary = json.loads((local / "summary.json").read_text(encoding="utf-8"))
            report["capture_summary"] = summary
            first_f = summary.get("first_frame")
            last_f = summary.get("last_frame")
            if (
                summary.get("err")
                or summary.get("gl_errors") != 0
                or not isinstance(first_f, int)
                or isinstance(first_f, bool)
                or not isinstance(last_f, int)
                or isinstance(last_f, bool)
                or summary.get("replay_frames_written") != burst
                or last_f - first_f + 1 != burst
            ):
                raise RuntimeError(f"incomplete or errored burst: {summary}")
            step(
                f"GPU burst completed ({summary['first_frame']}..{summary['last_frame']}, "
                f"written={summary['replay_frames_written']}, peak_inflight={summary.get('peak_frames_inflight')})"
            )

            pull_files_staged(serial, bdir, local, ["index.csv"])
            with (local / "index.csv").open(encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames or "gap_before" not in reader.fieldnames:
                    raise RuntimeError("burst index.csv missing required 'gap_before' column")
                rows = sorted(reader, key=lambda r: int(r["frame"]))
            expected_frames = list(range(first_f, last_f + 1))
            if [int(r["frame"]) for r in rows] != expected_frames:
                raise RuntimeError("burst index.csv frame numbers have a gap")
            times = [int(r["t_ns"]) for r in rows]
            report["timing"] = interval_stats(times)

            expected_manifests = [f"f{fnum:010d}.replay.json" for fnum in expected_frames]
            pull_files_staged(serial, bdir, local, expected_manifests)

            want_pairs = {(role_k, h) for role_k in active_roles for h in heights}
            parsed_frames = []
            expected_raw_names = set()
            for idx, row in enumerate(rows):
                fnum = int(row["frame"])
                ts, dt = int(row["t_ns"]), int(row["dt_ns"])
                gb_raw = row.get("gap_before")
                if gb_raw in (None, "") or int(gb_raw) != 0:
                    raise RuntimeError(f"burst discontinuity (gap_before={gb_raw!r}) at frame {fnum}")
                if idx and (dt <= 0 or dt != ts - times[idx - 1]):
                    raise RuntimeError(f"burst interval mismatch at frame {fnum}: dt={dt}")
                mname = f"f{fnum:010d}.replay.json"
                if row.get("file") and row.get("file") != mname:
                    raise RuntimeError(f"burst index.csv manifest mismatch at frame {fnum}: {row.get('file')!r} != {mname!r}")
                mpath = local / mname
                if not mpath.is_file():
                    raise RuntimeError(f"missing burst manifest {mpath.name}")
                manifest = json.loads(mpath.read_text(encoding="utf-8"))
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
                if (
                    not isinstance(all_listed, list)
                    or not all_listed
                    or not all(isinstance(n, str) and n.endswith(".raw") for n in all_listed)
                ):
                    raise RuntimeError(f"frame {fnum}: replay manifest has invalid raw file list: {all_listed!r}")
                raw_files = list(all_listed)
                seen_pairs = set()
                parsed_meta = {}
                tier_widths = {}
                for name in raw_files:
                    rfnum, rkey, ch, rw, rh = parse_raw_full(name)
                    if rfnum != fnum or (rkey, rh) not in want_pairs or (rkey, rh) in seen_pairs:
                        raise RuntimeError(f"frame {fnum}: unexpected or duplicate raw attachment {name}")
                    if rw <= 0 or rh <= 0:
                        raise RuntimeError(f"frame {fnum}: invalid dimensions {rw}x{rh} in {name}")
                    prev_w = tier_widths.get(rh)
                    if prev_w is not None and prev_w != rw:
                        raise RuntimeError(f"frame {fnum}: mismatched width for height {rh}: {prev_w} vs {rw}")
                    tier_widths[rh] = rw
                    seen_pairs.add((rkey, rh))
                    parsed_meta[name] = (ch, rw, rh)
                    expected_raw_names.add(name)
                if seen_pairs != want_pairs:
                    missing = sorted(want_pairs - seen_pairs)
                    raise RuntimeError(f"frame {fnum}: missing expected attachments {missing}")
                parsed_frames.append((fnum, ts, dt, wall_ns, raw_files, parsed_meta))

            # Confirm causal motion on the SAME device CLOCK_REALTIME window [first_wall_ns, last_wall_ns]
            # (never using summary.json visibility as an upper bound).
            first_wall_ns = parsed_frames[0][3]
            last_wall_ns = parsed_frames[-1][3]
            if last_wall_ns < first_wall_ns or (burst > 1 and last_wall_ns == first_wall_ns):
                raise RuntimeError(f"invalid burst wall_ns span: first={first_wall_ns} last={last_wall_ns}")
            confirmed_actions = [
                (a0, a1) for (a0, a1) in action_windows
                if trigger_wall_ns is not None
                and a0 >= trigger_wall_ns
                and a0 < last_wall_ns
                and a1 > first_wall_ns
                and a1 <= last_wall_ns
            ]
            if burst_motion != "static" and len(confirmed_actions) < 1:
                raise RuntimeError(
                    f"burst motion '{burst_motion}' had 0 actions confirmed within capture frame window "
                    f"(total_actions={len(action_windows)}, trigger_wall_ns={trigger_wall_ns}, "
                    f"frame_wall_ns=[{first_wall_ns}, {last_wall_ns}])"
                )
            report["burst_motion"] = burst_motion
            report["burst_motion_actions"] = len(confirmed_actions)
            report["burst_motion_window_wall_ns"] = {
                "trigger": trigger_wall_ns,
                "first_frame": first_wall_ns,
                "last_frame": last_wall_ns,
            }

            # Strictly verify full device directory coverage BEFORE removing anything from device.
            expected_all_names = {"summary.json", "index.csv", *expected_manifests, *expected_raw_names}
            dev_entries = set(_list_device_dir_strict(serial, bdir))
            unexpected_dev = sorted(dev_entries - expected_all_names)
            missing_dev = sorted(expected_all_names - dev_entries)
            if unexpected_dev or missing_dev:
                raise RuntimeError(
                    f"burst device directory mismatch (unexpected={unexpected_dev[:5]}, missing={missing_dev[:5]})"
                )

            run.record_file(local / "summary.json", kind="summary")
            run.set_clock(local / "index.csv")

            previous = {}
            raw_bytes = 0
            min_h = min(heights)
            pull_t0 = time.monotonic()
            for idx, (fnum, ts, dt, _wall_ns, raw_files, parsed_meta) in enumerate(parsed_frames):
                pull_files_staged(serial, bdir, local, raw_files)
                file_digests = {}
                grids = {}
                for name in raw_files:
                    ch, rw, rh = parsed_meta[name]
                    p = local / name
                    check_raw(p, rw, rh, ch)
                    sz = p.stat().st_size
                    g = preview_grid(p, rw, rh, ch)
                    if ch not in ALLOW_CONST_CHANNELS and min(g) == max(g):
                        raise RuntimeError(f"{name}: constant preview grid")
                    grids[(rh, ch)] = g
                    file_digests[name] = {"bytes": sz, "sha256": sha256_file(p)}
                    raw_bytes += sz
                alignment, offsets, adjacent = {}, {}, {}
                for (rh, ch), g in grids.items():
                    if rh != min_h and (min_h, ch) in grids:
                        ref = grids[(min_h, ch)]
                        peak = 1.0 if ch in DEPTH_CHANNELS else 255.0
                        rmse = math.sqrt(statistics.mean((a - b) ** 2 for a, b in zip(ref, g))) / peak
                        alignment[f"{rh}_{ch}_rmse"] = round(rmse, 6)
                        offsets[f"{rh}_{ch}"] = list(best_grid_offset(ref, g, depth=(ch in SCALAR_GRID_CHANNELS)))
                    elif (rh, ch) in previous:
                        adjacent[ch] = round(statistics.mean(abs(a - b) for a, b in zip(g, previous[(rh, ch)])), 4)
                previous = grids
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
                    "files": recorded_digests,
                    "adjacent_mae": adjacent,
                    "cross_tier_normalized_rmse": alignment,
                    "best_grid_offset_xy": offsets,
                })
                if idx == 0 or (idx + 1) % 10 == 0 or idx + 1 == len(parsed_frames):
                    dt_pull = max(0.001, time.monotonic() - pull_t0)
                    step(
                        f"verified burst {idx + 1}/{len(parsed_frames)} "
                        f"(frame {fnum}, {raw_bytes / 1e6:.1f} MB, {raw_bytes / 1e6 / dt_pull:.2f} MB/s)"
                    )
            report["raw_bytes"] = raw_bytes
            if (
                summary.get("replay_frames_written") != burst
                or summary.get("replay_bytes_written") != raw_bytes
            ):
                raise RuntimeError(
                    f"burst writer totals differ from verified raw files: summary={summary}, verified={raw_bytes}"
                )
            run.write_manifest(status="in_progress")

            # Remove ONLY the exact verified files and remove bdir via rmdir (never rm -rf),
            # so any unverified file—even one silently omitted by ls—prevents deletion and is preserved.
            def _remove_verified_burst():
                _rm_device_files_chunked(serial, bdir, sorted(expected_all_names), label="rm verified burst files")
                _adb_root_cmd(serial, f"rmdir {shlex.quote(bdir)}", timeout=60, label="rmdir burst dir")

            run.complete_device_segment("burst", _remove_verified_burst)
            preserve_device_files = False
        else:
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
                            px0, px1, py = _camera_pan_band(w, h)
                            a, b = (px0, px1) if (i // 2) % 2 == 1 else (px1, px0)
                            shell(f"input swipe {a} {py} {b} {py} 400")
                    time.sleep(args.interval)
                if shell("pidof " + PACKAGE) != pid:
                    raise RuntimeError("game exited before capture segment")

                segment = f"seg_{seg_base_idx + i + 1}"
                dev_label = run.device_segment_label(segment)
                local = run.reserve_segment_dir(segment)
                delta_specs = _parse_cam_delta_specs(getattr(args, "cam_delta", None))
                if delta_specs:
                    seg_delta = delta_specs[i % len(delta_specs)]
                    shell(f"setprop debug.knobs.gles_replay_cam_delta {shlex.quote(seg_delta)}")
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

                entry = validate_segment(
                    segment, local, heights, args.compare_source,
                    acquired_files=acquired_files, required_channels=active_channels,
                )
                raw_names = sorted(entry["files"])
                expected_sizes = {
                    n: entry["checks"][n]["w"] * entry["checks"][n]["h"]
                    * (1 if entry["checks"][n]["channel"] in MASK_CHANNELS else 4)
                    for n in raw_names
                }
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
        extra_cleanup = getattr(exc, "stage_cleanup_errors", None)
        if extra_cleanup:
            stage_cleanup_errors.extend(extra_cleanup)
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

        if burst > 0 and preserve_device_files and not rendering_stopped:
            try:
                shell("setprop debug.knobs.gles_replay_stop burst", timeout=15)
            except Exception:
                pass

        collect_diagnostics()

        if proc:
            run_cleanup("stop_session", stop_rendering)
        else:
            if owned_gles_layers:
                run_cleanup("restore_gles_layers", lambda: shell(f"setprop debug.gles.layers {shlex.quote(orig_gles_layers or '')}"))
            if owned_app_launched and not rendering_stopped:
                run_cleanup("force_stop", lambda: shell("am force-stop " + PACKAGE))
            if owned_installed:
                run_cleanup("remove_installed_so", lambda: root("rm -f " + shlex.quote(owned_installed)))
            if owned_staging:
                run_cleanup("remove_staging", lambda: root("rm -rf " + shlex.quote(owned_staging)))

        preserve_base = preserve_device_files or run.should_preserve_device_base
        if owned_base and preserve_base:
            report["preserved_device_dir"] = base
        elif owned_base:
            if burst > 0:
                run_cleanup(
                    "remove_base",
                    lambda: root(f"if [ -e {shlex.quote(base)} ]; then rmdir {shlex.quote(base)}; fi"),
                )
            else:
                run_cleanup("remove_base", lambda: root("rm -rf " + shlex.quote(base)))
        if owned_markers:
            for idx, mp in enumerate(marker_paths):
                run_cleanup(f"remove_marker_{idx}", lambda p=mp: root("rm -f " + shlex.quote(p)))
        if owned_props:
            for k, v in originals.items():
                run_cleanup(f"restore_prop:{k}", lambda key=k, val=v: shell(f"setprop {key} {shlex.quote(val)}"))
        if stage_cleanup_errors:
            report["stage_cleanup_errors"] = stage_cleanup_errors
            cleanup_errors.append(f"stage_cleanup: {len(stage_cleanup_errors)} dir(s) uncleaned")

        def verify_restored():
            if cleanup_errors:
                return False
            base_ok = True if (not owned_base or preserve_base) else (
                root("test ! -e " + shlex.quote(base) + " && echo absent") == "absent"
            )
            if proc:
                return (report.get("recovery") or {}).get("status") == "reported_complete" and base_ok
            if owned_gles_layers and shell("getprop debug.gles.layers") != (orig_gles_layers or ""):
                return False
            if owned_props and not all(shell("getprop " + k) == v for k, v in originals.items()):
                return False
            if not base_ok:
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
        frames_ok = (len(report["frames"]) == burst) if burst > 0 else (len(report["frames"]) >= prior_frames + args.frames)
        ok = bool(report.get("restored") and not report.get("error") and not preserve_base and frames_ok)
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
    ap.add_argument("--frames", type=int, default=1, help="Number of replay segments to capture (non-burst mode)")
    ap.add_argument("--burst", type=int, default=0, help="Capture N consecutive frames in one continuous zero-drop burst")
    ap.add_argument("--burst-motion", choices=["pan", "walk", "run", "orbit", "static"], default="pan", help="Touch motion profile during continuous burst")
    ap.add_argument("--pre-walk", type=int, default=0, help="Joystick walk steps to reposition before capture")
    ap.add_argument("--interval", type=float, default=4.0, help="Seconds between segments")
    ap.add_argument("--walk", action="store_true", help="Gentle movement/pan between segments in novice area")
    ap.add_argument("--ui", action="store_true", help="Opt-in: capture composited UI channel (u_a0, gles_replay_ui=1)")
    ap.add_argument("--ui-layer", action="store_true", help="Opt-in: capture independent transparent UI matte layer (h_a0, gles_replay_uimatte=1)")
    ap.add_argument("--dynamic-mask", action="store_true", help="Opt-in: capture UE4 skeletal dynamic instance mask (s_a0, R8_UNORM, gles_replay_char_mask=1)")
    ap.add_argument("--camera-pose", action="store_true", help="Opt-in: extract UE4 camera view/proj/vp/pos and engine_time_s (gles_replay_ue4_cam=1)")
    ap.add_argument("--cam-delta", default=None, help="Opt-in: frozen-frame camera delta-V spec(s) (dx,dy,dz,yaw[,pitch][,pair|replace]; semicolon-separated per segment)")
    ap.add_argument("--force-samples", type=int, choices=(0, 1, 2, 4), default=0, help="Opt-in: override P02 MSAA sample count (gles_replay_force_samples; e.g. 1 disables 4x MSAA, 0=native)")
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
    if args.burst < 0 or args.burst > 36000:
        ap.error("invalid --burst count")
    if args.burst and args.compare_source:
        ap.error("--burst cannot be combined with --compare-source")
    if args.burst and args.resume:
        ap.error("--burst cannot be combined with --resume")
    if args.burst == 1 and args.burst_motion != "static":
        ap.error("--burst 1 requires --burst-motion static (motion burst needs --burst >= 2)")
    if args.pre_walk < 0 or args.pre_walk > 100:
        ap.error("invalid --pre-walk count")

    if not replay.lock_fds():
        os.execv(
            replay.PF,
            [replay.PF, "lease", "--serial", args.serial, "--", sys.executable, "-I", str(Path(__file__).resolve()), *sys.argv[1:]],
        )

    out_root = args.out or os.environ.get("PF_JOB_OUT")
    if not out_root and not args.run_dir and not args.resume:
        ap.error("--out, --run-dir, --resume, or PF_JOB_OUT is required")
    is_burst = int(getattr(args, "burst", 0) or 0) > 0
    try:
        run = CaptureRun.open(
            out_root=out_root,
            prefix="roco_replay",
            script="roco_replay.py",
            package=PACKAGE,
            run_dir=args.run_dir,
            resume=args.resume,
            device_parent=f"/data/data/{PACKAGE}/files" if is_burst else f"/storage/emulated/0/Android/data/{PACKAGE}/files",
            device_prefix="rb" if is_burst else "roco_replay",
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
