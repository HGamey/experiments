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
import adb_root  # noqa: E402
from capture_checks import cam_delta_pair_active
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
DEFAULT_CHAIN_DECAL = "ff229b60"
DEFAULT_CHAIN_LIGHT = "0bf22f90"
DEFAULT_CHAIN_MV = "013c2ea7"
DEFAULT_CHAIN_TAA = "be844f30"
DEFAULT_CHAIN_TONE = "2a13d474"
DEFAULT_HEIGHTS = (540, 720, 1080, 1440)
YH_ATT_ROLES = {
    "0": "lit_hdr",
    "1": "normal",
    "2": "material",
    "3": "albedo",
    "4": "depth",
}
YH_CHANNEL_FORMATS = {
    "lit_hdr": "B10G11R11_UFLOAT_PACK32(122)",
    "normal": "A2B10G10R10_UNORM_PACK32(64)",
    "material": "R8G8B8A8_UNORM(37)",
    "albedo": "R8G8B8A8_SRGB(43)",
    "depth": "D24_UNORM_S8_UINT(129) depth aspect",
    "tonemapped": "R8G8B8A8_UNORM(37)",
    "motion_vectors": "R16G16_UNORM(77)",
    "ui": "R8G8B8A8_UNORM(37)",
    "ui_layer": "R8G8B8A8_UNORM(37)",
    "right_lit_hdr": "B10G11R11_UFLOAT_PACK32(122)",
    "right_normal": "A2B10G10R10_UNORM_PACK32(64)",
    "right_material": "R8G8B8A8_UNORM(37)",
    "right_albedo": "R8G8B8A8_SRGB(43)",
    "right_depth": "D24_UNORM_S8_UINT(129) depth aspect",
    "right_tonemapped": "R8G8B8A8_UNORM(37)",
}
GRID_CH_NAMES = {
    "lit_hdr": "hdr",
    "normal": "normal",
    "material": "material",
    "albedo": "albedo",
    "depth": "depth",
    "tonemapped": "tone",
    "ui": "ui",
    "right_lit_hdr": "right_hdr",
    "right_normal": "right_normal",
    "right_material": "right_material",
    "right_albedo": "right_albedo",
    "right_depth": "right_depth",
    "right_tonemapped": "right_tone",
}
RAW_RE = re.compile(r"^f(\d+)_replay_(?:([sVTtvgluhpq])_)?a(\d+)_(\d+)x(\d+)\.raw$")
MANAGED_KNOBS = frozenset({
    "framedump",
    "framedump_dir",
    "framedump_n",
    "framedump_slots",
    "framedump_go",
    "framedump_replay",
    "framedump_replay_heights",
    "framedump_replay_atts",
    "framedump_replay_probe",
    "framedump_replay_ref",
    "framedump_replay_burst",
    "framedump_replay_beauty",
    "framedump_replay_decal",
    "framedump_replay_light",
    "framedump_replay_mv",
    "framedump_replay_taa",
    "framedump_replay_pretone",
    "framedump_replay_tone",
    "framedump_replay_ui",
    "framedump_replay_ui_matte",
    "framedump_replay_ui_passes",
    "framedump_forward_tone",
    "framedump_att",
    "framedump_cam_delta",
})
KNOB_NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")
SIG_VALUE_RE = re.compile(r"^[A-Za-z0-9_:,.-]+$")
TONE_FORMAT_RE = re.compile(r"^(?:R8G8B8A8_|B8G8R8A8_)[A-Za-z0-9_()]+$")
LIT_FORMAT_RE = re.compile(r"^(?:B10G11R11_UFLOAT|R16G16B16A16_SFLOAT)[A-Za-z0-9_()]*$")
DEPTH_FORMAT_RE = re.compile(r"^(?:D24_UNORM_S8_UINT|D32_SFLOAT_S8_UINT|D32_SFLOAT)(?:$|[(\s])[A-Za-z0-9_() ]*$")
BURST_MOTION_CHOICES = ("pan", "pan_right", "pan_left", "orbit", "walk", "combat", "rotate", "static")


def _depth_kind(fmt=""):
    """Classify supported 4-byte raw depth formats or fail closed on unknown formats."""
    s = str(fmt or "").strip()
    if not s or re.match(r"^D24_UNORM_S8_UINT(?:$|[(\s])", s):
        return "d24s8"
    if re.match(r"^D32_SFLOAT(?:_S8_UINT)?(?:$|[(\s])", s):
        return "d32f"
    raise ValueError(f"unsupported depth format {fmt!r} (expected D24_UNORM_S8_UINT, D32_SFLOAT, or D32_SFLOAT_S8_UINT)")


def _burst_motion_cmd(mode, k, mw, mh):
    """Build the adb shell input command for burst motion step k (pure helper for unit tests).

    Unidirectional modes ('pan_right', 'pan_left', 'orbit') never reverse yaw direction,
    preventing back-and-forth viewpoint repetition under G-RT5 / G-RT10 audits.
    """
    jx, jy = int(mw * 0.185), int(mh * 0.75)
    px0, px1, py = int(mw * 0.54), int(mw * 0.80), int(mh * 0.45)
    if mode == "pan":
        a, b = (px0, px1) if k % 2 == 0 else (px1, px0)
        return f"input swipe {a} {py} {b} {py} 950"
    if mode == "pan_right":
        # Drag right-to-left continuously -> smooth unidirectional clockwise (right) camera sweep.
        return f"input swipe {px1} {py} {px0} {py} 950"
    if mode == "pan_left":
        # Drag left-to-right continuously -> smooth unidirectional counter-clockwise (left) camera sweep.
        return f"input swipe {px0} {py} {px1} {py} 950"
    if mode == "orbit":
        # Unidirectional right camera sweep interleaved with forward-diagonal walk (0 yaw reversal).
        if k % 2 == 0:
            return f"input swipe {px1} {py} {px0} {py} 850"
        dx = 0.06 if (k // 2) % 2 == 0 else -0.06
        return f"input swipe {jx} {jy} {int(jx + mw * dx)} {int(mh * 0.57)} 900"
    if mode == "walk":
        if k % 3 == 2:
            a, b = (px0, px1) if (k // 3) % 2 == 0 else (px1, px0)
            return f"input swipe {a} {py} {b} {py} 700"
        dx = 0.07 if k % 2 == 0 else -0.07
        return f"input swipe {jx} {jy} {int(jx + mw * dx)} {int(mh * 0.57)} 850"
    if mode == "combat":
        if k % 4 == 0:
            return f"input tap {int(mw * 0.665)} {int(mh * 0.78)}"
        if k % 4 == 2:
            a, b = (px0, px1) if (k // 4) % 2 == 0 else (px1, px0)
            return f"input swipe {a} {py} {b} {py} 650"
        return f"input tap {int(mw * 0.795)} {int(mh * 0.77)}"
    if mode == "rotate":
        rx0, rx1, ry = int(mw * 0.35), int(mw * 0.55), int(mh * 0.50)
        return f"input swipe {rx0} {ry} {rx1} {ry} 600"
    raise ValueError(f"unsupported burst motion mode: {mode!r}")


def _channel_bpp(channel, fmt=""):
    return 8 if channel in ("lit_hdr", "right_lit_hdr") and (fmt or "").startswith("R16G16B16A16_SFLOAT") else 4


def _validate_cam_delta(spec):
    s = str(spec or "").strip()
    if not s:
        return ""
    tokens = [t.strip() for t in s.split(",") if t.strip()]
    if not tokens:
        raise ValueError(f"invalid --cam-delta value: {spec!r}")
    mode_seen = False
    vals = []
    for tok in tokens:
        if tok in ("pair", "replace"):
            if mode_seen:
                raise ValueError(f"duplicate mode token in --cam-delta: {spec!r}")
            mode_seen = True
            continue
        if len(vals) >= 5:
            raise ValueError(f"too many numeric values in --cam-delta (expected <=5): {spec!r}")
        try:
            v = float(tok)
        except ValueError as exc:
            raise ValueError(f"invalid token {tok!r} in --cam-delta: {spec!r}") from exc
        if not math.isfinite(v):
            raise ValueError(f"non-finite value {tok!r} in --cam-delta: {spec!r}")
        vals.append(v)
    if not vals or sum(abs(v) for v in vals) <= 1.0e-7:
        raise ValueError(f"--cam-delta perturbation must be non-zero: {spec!r}")
    return ",".join(tokens)


def _parse_pre_taps(specs):
    taps = []
    for raw in specs or ():
        s = str(raw).strip()
        if not s:
            continue
        wait = 2.0
        if ":" in s:
            coord_part, wait_part = s.rsplit(":", 1)
            try:
                wait = float(wait_part)
            except ValueError as exc:
                raise ValueError(f"invalid --pre-tap wait in {raw!r}") from exc
        else:
            coord_part = s
        if "," not in coord_part:
            raise ValueError(f"invalid --pre-tap coordinate (expected X,Y[:WAIT]): {raw!r}")
        xs, ys = coord_part.split(",", 1)
        try:
            x, y = float(xs), float(ys)
        except ValueError as exc:
            raise ValueError(f"invalid --pre-tap coordinate in {raw!r}") from exc
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 <= wait <= 60.0):
            raise ValueError(f"--pre-tap out of range (0<=X,Y<=1, 0<=WAIT<=60): {raw!r}")
        taps.append((x, y, wait))
    return taps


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


def _is_truthy_knob(value):
    text = str(value or "").strip().lower()
    return bool(text) and text[0] in ("1", "t", "y")


def _has_manual_tone_max_draws(value):
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    text = str(value).strip()
    if not text:
        return False
    try:
        return int(text) != 0
    except ValueError:
        return True


def validate_tone_draws(manifest, *, chain_tone, allow_ui, manual_tone_cap=False, label):
    """Validate optional per-frame tone_draws metadata emitted by multi-draw Tonemap replay.

    Refuses unstripped multi-draw Tonemap passes (potential merged Slate UI / UID leak)
    and manual framedump_replay_tone_max_draws overrides unless UI retention was explicitly
    permitted for diagnostic/compare_source capture.
    """
    if chain_tone and manual_tone_cap and not allow_ui:
        raise RuntimeError(
            f"{label}: manual framedump_replay_tone_max_draws override is diagnostic-only and lacks UI-strip proof; "
            "pass --knob framedump_replay_tone_ui=1 only for non-publishable diagnostic captures"
        )
    if "tone_draws" not in manifest:
        return None
    td = manifest["tone_draws"]
    if not isinstance(td, dict):
        raise RuntimeError(f"{label}: invalid tone_draws metadata (expected object): {td!r}")
    kept = td.get("kept")
    total = td.get("total")
    if isinstance(kept, bool) or not isinstance(kept, int) or isinstance(total, bool) or not isinstance(total, int):
        raise RuntimeError(f"{label}: invalid tone_draws counts: {td!r}")
    if kept < 0 or total < 0 or kept > total:
        raise RuntimeError(f"{label}: out-of-range tone_draws counts: {td!r}")
    if chain_tone and (total < 1 or kept < 1):
        raise RuntimeError(f"{label}: tone_draws has zero draws with chain_tone enabled: {td!r}")
    reason = td.get("reason", "")
    if not isinstance(reason, str):
        raise RuntimeError(f"{label}: invalid tone_draws reason (expected string): {td!r}")
    if total > 1 and kept >= total and not reason:
        raise RuntimeError(f"{label}: unstripped multi-draw tone_draws missing reason: {td!r}")
    if chain_tone and not allow_ui:
        if reason or (total > 1 and kept >= total):
            raise RuntimeError(
                f"{label}: unstripped tone pass detected (tone_draws={td}); "
                "refusing potentially UI/UID-contaminated tonemapped capture"
            )
    out = {"kept": kept, "total": total}
    if reason:
        out["reason"] = reason
    return out


_MISSING = object()


def _validate_resumed_tone_draws(run, out, prior_frames, *, chain_tone, allow_ui, manual_tone_cap):
    """Cross-check accepted prior frames' on-disk replay.json against prior report.json on resume.

    Verifies bidirectional frame-set equality between capture_manifest.json (run.frames) and
    prior report.json before checking legacy/tone_draws coverage. Returns True if accepted prior
    frames carry tone_draws, False if none do (legacy run), or None if there are no prior
    accepted frames (or chain_tone is disabled). Raises RuntimeError on any mismatch, missing
    report frame, partial coverage, or invalid/unstripped tone_draws before touching the device.
    """
    if not run.frames and not prior_frames:
        return None
    prior_by_frame = {}
    for fr in prior_frames:
        if not isinstance(fr, dict):
            raise RuntimeError(f"prior report.json contains invalid frame entry: {fr!r}")
        fnum = fr.get("frame")
        if fnum is None and isinstance(fr.get("replay"), dict):
            fnum = fr["replay"].get("frame")
        if fnum is None or isinstance(fnum, bool):
            raise RuntimeError(f"prior report.json frame entry missing valid frame number: {fr!r}")
        try:
            fi = int(fnum)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"prior report.json frame entry has non-integer frame {fnum!r}") from exc
        if fi in prior_by_frame:
            raise RuntimeError(f"resumed frame {fi}: duplicate frame entry in prior report.json")
        prior_by_frame[fi] = fr

    manifest_frames = {int(mf["frame"]) for mf in run.frames}
    extra_rep = sorted(set(prior_by_frame) - manifest_frames)
    if extra_rep:
        raise RuntimeError(
            f"prior report.json contains frame(s) {extra_rep[:5]} not present in capture_manifest.json"
        )
    missing_rep = sorted(manifest_frames - set(prior_by_frame))
    if missing_rep:
        raise RuntimeError(
            f"prior report.json is missing accepted frame(s) {missing_rep[:5]} from capture_manifest.json"
        )
    if not chain_tone or not run.frames:
        return None

    checked = []
    any_td = False
    for mf in run.frames:
        fnum = int(mf["frame"])
        rrel = mf.get("replay_json")
        if not rrel:
            raise RuntimeError(f"resumed frame {fnum}: capture_manifest entry missing replay_json")
        rpath = out / rrel
        if not rpath.is_file():
            raise RuntimeError(f"resumed frame {fnum}: accepted replay manifest missing on disk: {rpath}")
        rdoc = json.loads(rpath.read_text(encoding="utf-8"))
        rep_entry = prior_by_frame.get(fnum)
        nested = rep_entry.get("replay") if isinstance(rep_entry, dict) else None
        has_disk = "tone_draws" in rdoc
        has_rep = isinstance(rep_entry, dict) and "tone_draws" in rep_entry
        has_nested = isinstance(nested, dict) and "tone_draws" in nested
        if has_disk or has_rep or has_nested:
            any_td = True
        checked.append((fnum, rpath, rdoc, rep_entry, nested))

    if not any_td:
        return False

    for fnum, rpath, rdoc, rep_entry, nested in checked:
        label = f"resumed frame {fnum} ({rpath.name})"
        td = validate_tone_draws(
            rdoc,
            chain_tone=True,
            allow_ui=allow_ui,
            manual_tone_cap=manual_tone_cap,
            label=label,
        )
        if td is None:
            raise RuntimeError(f"{label}: missing tone_draws on disk while other accepted frames record tone_draws")
        if not isinstance(rep_entry, dict):
            raise RuntimeError(f"{label}: accepted frame missing from prior report.json")
        from_rep = rep_entry.get("tone_draws", _MISSING)
        from_nested = nested.get("tone_draws", _MISSING) if isinstance(nested, dict) else _MISSING
        if from_rep is _MISSING and from_nested is _MISSING:
            raise RuntimeError(f"{label}: prior report.json is missing tone_draws recorded in {rpath.name}")
        if from_rep is _MISSING:
            raise RuntimeError(f"{label}: prior report.json frame entry missing top-level tone_draws")
        rep_td = validate_tone_draws(
            {"tone_draws": from_rep},
            chain_tone=True,
            allow_ui=allow_ui,
            manual_tone_cap=manual_tone_cap,
            label=f"{label} (prior report)",
        )
        if rep_td != td:
            raise RuntimeError(f"{label}: prior report.json tone_draws {from_rep!r} differs from disk {td!r}")
        if isinstance(nested, dict):
            if from_nested is _MISSING:
                raise RuntimeError(f"{label}: prior report.json replay entry missing tone_draws")
            nested_td = validate_tone_draws(
                {"tone_draws": from_nested},
                chain_tone=True,
                allow_ui=allow_ui,
                manual_tone_cap=manual_tone_cap,
                label=f"{label} (prior report.replay)",
            )
            if nested_td != td:
                raise RuntimeError(
                    f"{label}: prior report.json replay.tone_draws {from_nested!r} differs from disk {td!r}"
                )
    return True


def _parse_extra_knobs(items):
    parsed = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"invalid --knob {item!r}: expected NAME=VALUE")
        name, value = item.split("=", 1)
        if not KNOB_NAME_RE.fullmatch(name):
            raise ValueError(f"invalid --knob name {name!r}")
        if name in MANAGED_KNOBS:
            raise ValueError(f"--knob {name!r} collides with a managed property; use its dedicated CLI flag")
        if name in parsed:
            raise ValueError(f"duplicate --knob {name!r}")
        parsed[name] = value
    return parsed


def check_raw(path, width, height, depth=False, channel=None, fmt=""):
    if width <= 0 or height <= 0:
        raise ValueError(f"{path.name}: invalid dimensions {width}x{height}")
    ch = channel or ("depth" if depth else "lit_hdr")
    if ch.startswith("right_"):
        ch = ch[6:]
    is_rgba16f = ch == "lit_hdr" and (fmt or "").startswith("R16G16B16A16_SFLOAT")
    depth_kind = _depth_kind(fmt) if ch == "depth" else None
    bpp = 8 if is_rgba16f else 4
    pixels = width * height
    if path.stat().st_size != pixels * bpp:
        raise ValueError(f"{path.name}: expected {pixels*bpp} bytes, got {path.stat().st_size}")
    try:
        import numpy as np
    except ImportError:
        np = None
    if is_rgba16f:
        if np is not None:
            vals = np.fromfile(path, dtype="<f2")
            if vals.size != pixels * 4:
                raise ValueError(f"{path.name}: expected {pixels * 4} half values, got {vals.size}")
            rgb = vals.reshape(pixels, 4)[:, :3]
            nonfinite = int(np.count_nonzero(~np.isfinite(rgb)))
            if nonfinite:
                raise ValueError(f"{path.name}: {nonfinite} nonfinite R16G16B16A16_SFLOAT HDR pixels")
            if not np.any(rgb) or float(rgb.min()) == float(rgb.max()):
                raise ValueError(f"{path.name}: constant RGBA16F HDR color")
            return
        raw_bytes = path.read_bytes()
        lo = float("inf")
        hi = float("-inf")
        any_nz = False
        for r, g, b, _ in struct.iter_unpack("<eeee", raw_bytes):
            if not (math.isfinite(r) and math.isfinite(g) and math.isfinite(b)):
                raise ValueError(f"{path.name}: nonfinite R16G16B16A16_SFLOAT HDR pixel")
            if r or g or b:
                any_nz = True
            mn = min(r, g, b)
            mx = max(r, g, b)
            if mn < lo:
                lo = mn
            if mx > hi:
                hi = mx
        if not any_nz or lo == hi:
            raise ValueError(f"{path.name}: constant RGBA16F HDR color")
        return
    if ch == "depth":
        dk = _depth_kind(fmt)
        if dk == "d32f":
            if np is not None:
                vals = np.fromfile(path, dtype="<f4")
                if vals.size != pixels:
                    raise ValueError(f"{path.name}: expected {pixels} float32 depth pixels, got {vals.size}")
                nonfinite = int(np.count_nonzero(~np.isfinite(vals)))
                if nonfinite:
                    raise ValueError(f"{path.name}: {nonfinite} nonfinite D32_SFLOAT depth pixels")
                if float(vals.min()) == float(vals.max()):
                    raise ValueError(f"{path.name}: constant D32_SFLOAT depth {float(vals[0])}")
                return
            raw_bytes = path.read_bytes()
            first = None
            varies = False
            for (v,) in struct.iter_unpack("<f", raw_bytes):
                if not math.isfinite(v):
                    raise ValueError(f"{path.name}: nonfinite D32_SFLOAT depth pixel")
                if first is None:
                    first = v
                elif v != first:
                    varies = True
            if not varies:
                raise ValueError(f"{path.name}: constant D32_SFLOAT depth {first}")
            return
    if np is not None:
        words = np.fromfile(path, dtype="<u4")
        if words.size != pixels:
            raise ValueError(f"{path.name}: expected {pixels} pixels, got {words.size}")
        if ch == "depth":
            d = words & np.uint32(0xFFFFFF)
            if int(d.min()) == int(d.max()):
                raise ValueError(f"{path.name}: constant D24 depth {int(d[0])}")
        elif ch in ("tonemapped", "albedo", "material", "ui"):
            rgb = words & np.uint32(0xFFFFFF)
            if not np.any(rgb) or int(rgb.min()) == int(rgb.max()):
                raise ValueError(f"{path.name}: constant RGBA8 {ch} color")
        elif ch == "ui_layer":
            first = int(words[0])
            if first != 0 and int(words.min()) == int(words.max()):
                raise ValueError(f"{path.name}: constant non-zero RGBA8 ui_layer {first:#x}")
        elif ch == "normal":
            rgb10 = words & np.uint32(0x3FFFFFFF)
            if not np.any(rgb10) or int(rgb10.min()) == int(rgb10.max()):
                raise ValueError(f"{path.name}: constant A2B10G10R10 normal")
        elif ch == "motion_vectors":
            first = int(words[0])
            if first != 0 and int(words.min()) == int(words.max()):
                raise ValueError(f"{path.name}: constant non-zero R16G16_UNORM motion vectors {first:#x}")
        elif ch == "lit_hdr":
            if not np.any(words) or int(words.min()) == int(words.max()):
                raise ValueError(f"{path.name}: constant HDR color")
            nonfinite = int(np.count_nonzero(
                ((words & np.uint32(0x7C0)) == np.uint32(0x7C0))
                | ((words & np.uint32(0x3E0000)) == np.uint32(0x3E0000))
                | ((words & np.uint32(0xF8000000)) == np.uint32(0xF8000000))
            ))
            if nonfinite:
                raise ValueError(f"{path.name}: {nonfinite} nonfinite B10G11R11 HDR pixels")
        else:
            raise ValueError(f"{path.name}: unsupported channel {ch!r}")
        return
    words = array("I")
    with path.open("rb") as raw:
        words.fromfile(raw, pixels)
    if sys.byteorder != "little":
        words.byteswap()
    if ch == "depth":
        first = words[0] & 0xFFFFFF
        if all((v & 0xFFFFFF) == first for v in words):
            raise ValueError(f"{path.name}: constant D24 depth {first}")
    elif ch in ("tonemapped", "albedo", "material", "ui"):
        first = words[0] & 0xFFFFFF
        if not any(v & 0xFFFFFF for v in words) or all((v & 0xFFFFFF) == first for v in words):
            raise ValueError(f"{path.name}: constant RGBA8 {ch} color")
    elif ch == "ui_layer":
        first = words[0]
        if first != 0 and all(v == first for v in words):
            raise ValueError(f"{path.name}: constant non-zero RGBA8 ui_layer {first:#x}")
    elif ch == "normal":
        first = words[0] & 0x3FFFFFFF
        if not any(v & 0x3FFFFFFF for v in words) or all((v & 0x3FFFFFFF) == first for v in words):
            raise ValueError(f"{path.name}: constant A2B10G10R10 normal")
    elif ch == "motion_vectors":
        first = words[0]
        if first != 0 and all(v == first for v in words):
            raise ValueError(f"{path.name}: constant non-zero R16G16_UNORM motion vectors {first:#x}")
    elif ch == "lit_hdr":
        if not any(words) or min(words) == max(words):
            raise ValueError(f"{path.name}: constant HDR color")
        if any(
            (v & 0x7C0) == 0x7C0 or (v & 0x3E0000) == 0x3E0000 or (v & 0xF8000000) == 0xF8000000
            for v in words
        ):
            raise ValueError(f"{path.name}: nonfinite B10G11R11 HDR pixel")
    else:
        raise ValueError(f"{path.name}: unsupported channel {ch!r}")


def mv_dynamic_frac(path, width, height):
    """Fraction of pixels with non-sentinel UE5 SceneVelocity ((u > 0) | (v > 0))."""
    pixels = width * height
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        words = np.fromfile(path, dtype="<u4")
        return float(np.count_nonzero(words)) / float(pixels) if pixels else 0.0
    words = array("I")
    with path.open("rb") as raw:
        words.fromfile(raw, pixels)
    return sum(1 for v in words if v) / float(pixels) if pixels else 0.0


def preview_grid(path, width, height, depth=False, channel=None, fmt=""):
    """Sample a 128x58 normalized pixel grid (Reinhard+sRGB for HDR, direct RGB for tonemapped)."""
    ch = channel or ("depth" if depth else "lit_hdr")
    if ch.startswith("right_"):
        ch = ch[6:]
    is_rgba16f = ch == "lit_hdr" and (fmt or "").startswith("R16G16B16A16_SFLOAT")
    depth_kind = _depth_kind(fmt) if ch == "depth" else None

    def tone_f(linear):
        if not math.isfinite(linear):
            return 255
        x = max(0.0, float(linear))
        x = x / (1.0 + x)
        return round(255 * (12.92 * x if x <= 0.0031308 else 1.055 * (x ** (1.0 / 2.4)) - 0.055))

    def tone(bits, mantissa):
        power, frac = bits >> mantissa, bits & ((1 << mantissa) - 1)
        if power == 31:
            return 255
        linear = math.ldexp(int(power != 0) + frac / (1 << mantissa), max(power, 1) - 15)
        return tone_f(linear)

    with path.open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as data:
        values = []
        for j in range(58):
            row = ((2 * j + 1) * height // 116) * width
            for i in range(128):
                if is_rgba16f:
                    pos = 8 * (row + (2 * i + 1) * width // 256)
                    r, g, b = struct.unpack_from("<eee", data, pos)
                    values.extend((tone_f(r), tone_f(g), tone_f(b)))
                    continue
                pos = 4 * (row + (2 * i + 1) * width // 256)
                pixel = struct.unpack_from("<I", data, pos)[0]
                if ch == "depth":
                    if depth_kind == "d32f":
                        val = struct.unpack_from("<f", data, pos)[0]
                        if not math.isfinite(val):
                            raise ValueError(f"{path.name}: nonfinite D32_SFLOAT depth pixel in preview grid")
                        values.append(val)
                    else:
                        values.append((pixel & 0xFFFFFF) / 0xFFFFFF)
                elif ch in ("tonemapped", "albedo", "material", "ui"):
                    values.extend((pixel & 0xFF, (pixel >> 8) & 0xFF, (pixel >> 16) & 0xFF))
                elif ch == "normal":
                    values.extend((
                        round((pixel & 0x3FF) * 255 / 1023),
                        round(((pixel >> 10) & 0x3FF) * 255 / 1023),
                        round(((pixel >> 20) & 0x3FF) * 255 / 1023),
                    ))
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
    # f0000001234_replay_[s|V|T|t|v]_a0_1184x540.raw -> (frame_num, is_source, role_key, width, height)
    m = RAW_RE.fullmatch(name)
    if not m:
        raise ValueError(f"unexpected raw filename: {name}")
    fnum_s, stage, att, w_s, h_s = m.groups()
    is_src = stage in ("s", "V", "T")
    if stage == "s":
        key = att
    elif stage in ("V", "T"):
        key = stage.lower() + att
    else:
        key = (stage or "") + att
    return int(fnum_s), is_src, key, int(w_s), int(h_s)


def parse_raw_dims(name):
    _, _, _, w, h = parse_raw_meta(name)
    return w, h


def _effective_heights(args):
    if args.compare_source:
        return tuple(args.heights) if len(args.heights) == 1 else (792,)
    return tuple(args.heights)


def _chain_dict(chain_mv, chain_taa, chain_tone, chain_decal="", chain_light="", chain_ui="", chain_pretone=""):
    d = {"mv": chain_mv, "taa": chain_taa, "tone": chain_tone}
    if chain_decal:
        d["decal"] = chain_decal
    if chain_light:
        d["light"] = chain_light
    if chain_pretone:
        d["pretone"] = chain_pretone
    if chain_ui:
        d["ui"] = chain_ui
    return d


def _capture_metadata(args):
    heights = _effective_heights(args)
    so_path = (getattr(args, "so", None) or "").strip() or (os.environ.get("PF_GRAY_LAYER_SO") or "").strip() or None
    so_sha256 = sha256_file(Path(so_path)) if so_path and Path(so_path).is_file() else None
    ue5_chain = bool(getattr(args, "ue5_chain", False))
    chain_decal = (getattr(args, "chain_decal", "") or "").strip()
    chain_light = (getattr(args, "chain_light", "") or "").strip()
    chain_mv = (getattr(args, "chain_mv", "") or (DEFAULT_CHAIN_MV if ue5_chain else "")).strip()
    chain_taa = (getattr(args, "chain_taa", "") or (DEFAULT_CHAIN_TAA if ue5_chain else "")).strip()
    chain_pretone = (getattr(args, "chain_pretone", "") or "").strip()
    chain_tone = (getattr(args, "chain_tone", "") or (DEFAULT_CHAIN_TONE if ue5_chain else "")).strip()
    chain_ui = (getattr(args, "chain_ui", "") or "").strip()
    ui_matte = bool(chain_ui) and not bool(getattr(args, "no_ui_matte", False))
    tone_format = (getattr(args, "tone_format", "") or "").strip()
    if tone_format and not TONE_FORMAT_RE.fullmatch(tone_format):
        raise ValueError(f"invalid --tone-format value: {tone_format!r}")
    lit_format = (getattr(args, "lit_format", "") or "").strip()
    if lit_format and not LIT_FORMAT_RE.fullmatch(lit_format):
        raise ValueError(f"invalid --lit-format value: {lit_format!r}")
    depth_format = (getattr(args, "depth_format", "") or "").strip()
    if depth_format and not DEPTH_FORMAT_RE.fullmatch(depth_format):
        raise ValueError(f"invalid --depth-format value: {depth_format!r}")
    cam_delta = _validate_cam_delta(getattr(args, "cam_delta", ""))
    pre_taps = _parse_pre_taps(getattr(args, "pre_tap", []) or [])
    extra_knobs = _parse_extra_knobs(getattr(args, "knob", []) or [])
    meta = {
        "scene": args.scene,
        "heights": list(heights),
        "atts": args.atts,
        "sig": args.sig,
        "so_sha256": so_sha256,
        "mode": "burst" if args.burst else ("probe" if args.probe else "segment"),
        "compare_source": bool(args.compare_source),
        "chain": _chain_dict(chain_mv, chain_taa, chain_tone, chain_decal, chain_light, chain_ui, chain_pretone),
        "extra_knobs": dict(sorted(extra_knobs.items())),
    }
    if chain_ui:
        meta["ui_matte"] = ui_matte
    if depth_format:
        meta["depth_format"] = depth_format
    if cam_delta:
        meta["cam_delta"] = cam_delta
    return meta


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
        return shell(adb_root.root_shell_arg(serial, cmd), timeout=timeout)

    ue5_chain = bool(getattr(args, "ue5_chain", False))
    chain_decal = (getattr(args, "chain_decal", "") or "").strip()
    chain_light = (getattr(args, "chain_light", "") or "").strip()
    chain_mv = (getattr(args, "chain_mv", "") or (DEFAULT_CHAIN_MV if ue5_chain else "")).strip()
    chain_taa = (getattr(args, "chain_taa", "") or (DEFAULT_CHAIN_TAA if ue5_chain else "")).strip()
    chain_pretone = (getattr(args, "chain_pretone", "") or "").strip()
    chain_tone = (getattr(args, "chain_tone", "") or (DEFAULT_CHAIN_TONE if ue5_chain else "")).strip()
    chain_ui = (getattr(args, "chain_ui", "") or "").strip()
    ui_matte = bool(chain_ui) and not bool(getattr(args, "no_ui_matte", False))
    for cname, cval in (
        ("chain-decal", chain_decal),
        ("chain-light", chain_light),
        ("chain-mv", chain_mv),
        ("chain-taa", chain_taa),
        ("chain-pretone", chain_pretone),
        ("chain-tone", chain_tone),
        ("chain-ui", chain_ui),
    ):
        if cval and not SIG_VALUE_RE.fullmatch(cval):
            raise ValueError(f"invalid --{cname} value: {cval!r}")
    if chain_taa and not chain_tone:
        raise ValueError("--chain-taa requires --chain-tone (or --ue5-chain)")
    if chain_pretone and not chain_tone:
        raise ValueError("--chain-pretone requires --chain-tone (or --ue5-chain)")
    if chain_ui and not chain_tone:
        raise ValueError("--chain-ui requires --chain-tone (or --ue5-chain)")
    tone_format = (getattr(args, "tone_format", "") or "").strip()
    if tone_format and not TONE_FORMAT_RE.fullmatch(tone_format):
        raise ValueError(f"invalid --tone-format value: {tone_format!r}")
    lit_format = (getattr(args, "lit_format", "") or "").strip()
    if lit_format and not LIT_FORMAT_RE.fullmatch(lit_format):
        raise ValueError(f"invalid --lit-format value: {lit_format!r}")
    depth_format = (getattr(args, "depth_format", "") or "").strip()
    if depth_format and not DEPTH_FORMAT_RE.fullmatch(depth_format):
        raise ValueError(f"invalid --depth-format value: {depth_format!r}")
    cam_delta = _validate_cam_delta(getattr(args, "cam_delta", ""))
    cam_delta_pair = bool(cam_delta) and cam_delta_pair_active({"debug.knobs.framedump_cam_delta": cam_delta})
    pre_taps = _parse_pre_taps(getattr(args, "pre_tap", []) or [])
    extra_knobs = _parse_extra_knobs(getattr(args, "knob", []) or [])

    att_roles = {}
    att_tokens = [a.strip() for a in args.atts.split(",") if a.strip()]
    if not args.probe and not att_tokens:
        raise ValueError("--atts must specify at least one attachment (0..4)")
    for tok in att_tokens:
        if tok in YH_ATT_ROLES:
            att_roles[tok] = YH_ATT_ROLES[tok]
        elif not args.probe:
            raise ValueError(f"unsupported attachment index in --atts: {tok!r} (expected subset of 0,1,2,3,4)")
    if chain_tone:
        att_roles["t0"] = "tonemapped"
    if chain_mv:
        att_roles["v0"] = "motion_vectors"
    if chain_ui:
        att_roles["u0"] = "ui"
        if ui_matte:
            att_roles["h0"] = "ui_layer"
    if cam_delta_pair:
        for tok in att_tokens:
            if tok in YH_ATT_ROLES:
                att_roles["q" + tok] = "right_" + YH_ATT_ROLES[tok]
        if chain_tone:
            att_roles["p0"] = "right_tonemapped"

    base = run.device_base
    heights = _effective_heights(args)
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
        "framedump_replay_decal": chain_decal,
        "framedump_replay_light": chain_light,
        "framedump_replay_mv": chain_mv,
        "framedump_replay_taa": chain_taa,
        "framedump_replay_pretone": chain_pretone,
        "framedump_replay_tone": chain_tone,
        "framedump_replay_ui": chain_ui,
        "framedump_replay_ui_matte": "1" if ui_matte else "0",
        "framedump_replay_ui_passes": "0",
        "framedump_forward_tone": "0",
        "framedump_att": "",
        "framedump_cam_delta": cam_delta,
    }
    props.update(extra_knobs)
    props.setdefault("framedump_replay_tone_ui", "")
    props.setdefault("framedump_replay_tone_max_draws", "")
    tone_ui_override = _is_truthy_knob(extra_knobs.get("framedump_replay_tone_ui"))
    manual_tone_cap = _has_manual_tone_max_draws(extra_knobs.get("framedump_replay_tone_max_draws"))
    allow_tone_ui = bool(args.compare_source) or tone_ui_override
    diagnostic_tone_override = bool(chain_tone) and (tone_ui_override or manual_tone_cap)
    props = {"debug.knobs." + k: v for k, v in props.items()}
    originals = {k: shell("getprop " + k) for k in props}

    def apply(values):
        shell(" && ".join(f"setprop {k} {shlex.quote(v)}" for k, v in values.items()))

    prior_frames = []
    prior_steps = []
    if run.resumed_count > 0 and (out / "report.json").is_file():
        prior_report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        if prior_report.get("run_id") == run.run_id:
            prior_frames = list(prior_report.get("frames") or [])
            prior_steps = list(prior_report.get("steps") or [])
    prior_frame_count = len(prior_frames)
    channel_formats = {ch: YH_CHANNEL_FORMATS[ch] for ch in att_roles.values() if ch in YH_CHANNEL_FORMATS}
    if tone_format and "tonemapped" in channel_formats:
        channel_formats["tonemapped"] = tone_format
    if tone_format and "right_tonemapped" in channel_formats:
        channel_formats["right_tonemapped"] = tone_format
    if lit_format and "lit_hdr" in channel_formats:
        channel_formats["lit_hdr"] = lit_format
    if lit_format and "right_lit_hdr" in channel_formats:
        channel_formats["right_lit_hdr"] = lit_format
    if depth_format and "depth" in channel_formats:
        channel_formats["depth"] = depth_format
    if depth_format and "right_depth" in channel_formats:
        channel_formats["right_depth"] = depth_format
    report = {
        "run_id": run.run_id,
        "package": PACKAGE,
        "sig": args.sig,
        "pass_signature": args.sig,
        "samples": 1,
        "row_order": "top_first",
        "attachment_roles": att_roles,
        "channel_formats": channel_formats,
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
    if chain_decal or chain_light or chain_mv or chain_taa or chain_pretone or chain_tone or chain_ui:
        report["chain"] = _chain_dict(chain_mv, chain_taa, chain_tone, chain_decal, chain_light, chain_ui, chain_pretone)
    if extra_knobs:
        report["extra_knobs"] = dict(extra_knobs)
    if diagnostic_tone_override:
        report["diagnostic_tone_override"] = True
    if args.burst:
        report["burst"] = args.burst
    if cam_delta:
        report["cam_delta"] = cam_delta

    def step(msg):
        report["steps"].append({"t": round(time.time(), 1), "msg": msg})
        print(msg, flush=True)

    proc = None
    created = False
    props_applied = False
    preserve_device_files = False
    diagnostics_collected = False
    stage_cleanup_errors = []
    prior_has_tone_draws = None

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
        if run.resumed_count > 0 and not args.probe:
            prior_has_tone_draws = _validate_resumed_tone_draws(
                run,
                out,
                prior_frames,
                chain_tone=bool(chain_tone),
                allow_ui=allow_tone_ui,
                manual_tone_cap=manual_tone_cap,
            )
        root("test ! -e " + shlex.quote(base))
        created = True
        props_applied = True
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

        if pre_taps:
            w, h = landscape_size(serial)
            for idx, (txf, tyf, wait_s) in enumerate(pre_taps):
                tx, ty = int(w * txf), int(h * tyf)
                shell(f"input tap {tx} {ty}")
                step(f"pre-tap #{idx + 1} at ({tx}, {ty}) wait={wait_s:.1f}s")
                if wait_s > 0:
                    time.sleep(wait_s)
            (out / "pre_tap.png").write_bytes(adb(serial, "exec-out", "screencap -p", binary=True))
            step("post pre-tap screen captured")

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
                    motion_ready.set()
                    while not burst_triggered.wait(0.05):
                        if stop_move.is_set():
                            return
                    k = 0
                    while not stop_move.is_set():
                        act_start = time.monotonic()
                        cmd = _burst_motion_cmd(args.burst_motion, k, mw, mh)
                        shell(cmd, timeout=10)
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
            want_keys = set(att_roles.keys())
            want_pairs = {(k, h) for k in want_keys for h in heights}

            # Pre-validate ALL per-frame replay manifests (including tone_draws UI-strip check)
            # BEFORE pulling or deleting any raw files on device.
            prepared_frames = []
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
                if cam_delta and not (manifest.get("cam_delta") or {}).get("applied"):
                    raise RuntimeError(f"burst frame {fnum}: cam_delta requested ({cam_delta}) but not applied in manifest")
                tone_draws = validate_tone_draws(
                    manifest,
                    chain_tone=bool(chain_tone),
                    allow_ui=allow_tone_ui,
                    manual_tone_cap=manual_tone_cap,
                    label=f"burst frame {fnum}",
                )
                raw_files = [n for n in manifest.get("files", []) if n.endswith(".raw")]
                if not raw_files:
                    raise RuntimeError(f"frame {fnum}: replay manifest listed no raw files")
                seen_pairs = set()
                parsed_meta = {}
                tier_widths = {}
                for name in raw_files:
                    rfnum, is_src, rkey, rw, rh = parse_raw_meta(name)
                    if is_src or rfnum != fnum or (rkey, rh) not in want_pairs or (rkey, rh) in seen_pairs:
                        raise RuntimeError(f"frame {fnum}: unexpected or duplicate raw attachment {name}")
                    if rw <= 0 or rh <= 0:
                        raise RuntimeError(f"frame {fnum}: invalid dimensions {rw}x{rh} in {name}")
                    prev_w = tier_widths.get(rh)
                    if prev_w is not None and prev_w != rw:
                        raise RuntimeError(f"frame {fnum}: mismatched width for height {rh}: {prev_w} vs {rw}")
                    tier_widths[rh] = rw
                    seen_pairs.add((rkey, rh))
                    parsed_meta[name] = (rkey, rw, rh)
                if seen_pairs != want_pairs:
                    missing = sorted(want_pairs - seen_pairs)
                    raise RuntimeError(f"frame {fnum}: missing expected attachments {missing}")

                missing_in_dir = [n for n in raw_files if n not in all_names_set]
                if missing_in_dir:
                    raise CaptureRunError(
                        f"frame {fnum}: replay manifest lists raw files missing from device directory listing: {missing_in_dir[:8]}"
                    )
                prepared_frames.append((fnum, ts, dt, mpath, raw_files, parsed_meta, tone_draws))

            if chain_tone:
                frames_with_td = [item[0] for item in prepared_frames if item[6] is not None]
                frames_without_td = [item[0] for item in prepared_frames if item[6] is None]
                if frames_with_td and frames_without_td:
                    raise RuntimeError(
                        f"burst inconsistent tone_draws coverage: present on frames {frames_with_td[:5]} "
                        f"but missing on frames {frames_without_td[:5]}"
                    )

            previous = {}
            raw_bytes = 0
            min_h = min(heights)
            pull_t0 = time.monotonic()
            for idx, (fnum, ts, dt, mpath, raw_files, parsed_meta, tone_draws) in enumerate(prepared_frames):
                pulled_raw = pull_files(serial, bdir, local, raw_files)
                expected_sizes = {
                    name: parsed_meta[name][1] * parsed_meta[name][2] * _channel_bpp(
                        att_roles[parsed_meta[name][0]],
                        channel_formats.get(att_roles[parsed_meta[name][0]], ""),
                    )
                    for name in raw_files
                }
                raw_sha = (
                    pulled_raw
                    if isinstance(pulled_raw, dict) and set(raw_files).issubset(pulled_raw)
                    else device_sha256_files(lambda c: root(c, timeout=300), bdir, raw_files)
                )
                verify_pulled_files(local, raw_files, expected_sizes=expected_sizes, expected_sha256=raw_sha)
                grids = {}
                mv_dyn = {}
                for name in raw_files:
                    rkey, rw, rh = parsed_meta[name]
                    ch = att_roles[rkey]
                    ch_fmt = channel_formats.get(ch, "")
                    p = local / name
                    check_raw(p, rw, rh, channel=ch, fmt=ch_fmt)
                    sz = p.stat().st_size
                    if ch in GRID_CH_NAMES:
                        g = preview_grid(p, rw, rh, channel=ch, fmt=ch_fmt)
                        if min(g) == max(g):
                            raise RuntimeError(f"{name}: constant preview grid")
                        grids[(rh, GRID_CH_NAMES[ch])] = g
                    elif ch == "motion_vectors":
                        mv_dyn[str(rh)] = round(mv_dynamic_frac(p, rw, rh), 6)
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
                        is_d = ch in ("depth", "right_depth")
                        peak = 1.0 if is_d else 255.0
                        rmse = math.sqrt(statistics.mean((a - b) ** 2 for a, b in zip(ref, g))) / peak
                        alignment[f"{rh}_{ch}_rmse"] = round(rmse, 6)
                        offsets[f"{rh}_{ch}"] = list(best_grid_offset(ref, g, depth=is_d))
                    elif (rh, ch) in previous:
                        adjacent[ch] = round(statistics.mean(abs(a - b) for a, b in zip(g, previous[(rh, ch)])), 4)
                previous = grids
                # Only remove this frame's source raw files from device AFTER full local verification passed.
                root("rm -f " + " ".join(shlex.quote(f"{bdir}/{n}") for n in raw_files))
                fentry = {
                    "frame": fnum,
                    "present_ns": ts,
                    "interval_ns": dt,
                    "files": file_digests,
                    "adjacent_mae": adjacent,
                    "cross_tier_normalized_rmse": alignment,
                    "best_grid_offset_xy": offsets,
                }
                if mv_dyn:
                    fentry["mv_dynamic_frac"] = mv_dyn
                if tone_draws is not None:
                    fentry["tone_draws"] = tone_draws
                report["frames"].append(fentry)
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
                if not args.probe and chain_tone and manual_tone_cap and not allow_tone_ui:
                    raise RuntimeError(
                        f"{segment}: manual framedump_replay_tone_max_draws override is diagnostic-only and lacks UI-strip proof; "
                        "pass --knob framedump_replay_tone_ui=1 only for non-publishable diagnostic captures"
                    )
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
                    if cam_delta and not (manifest.get("cam_delta") or {}).get("applied"):
                        raise RuntimeError(f"{segment}: cam_delta requested ({cam_delta}) but not applied in manifest")
                    tone_draws = validate_tone_draws(
                        manifest,
                        chain_tone=bool(chain_tone),
                        allow_ui=allow_tone_ui,
                        manual_tone_cap=manual_tone_cap,
                        label=f"{segment} frame {entry['frame']}",
                    )
                    if chain_tone:
                        if prior_has_tone_draws is not None and prior_has_tone_draws != (tone_draws is not None):
                            raise RuntimeError(
                                f"{segment} frame {entry['frame']}: inconsistent tone_draws coverage across segments "
                                f"(prior_has_tone_draws={prior_has_tone_draws}, current_has_tone_draws={tone_draws is not None})"
                            )
                        prior_has_tone_draws = tone_draws is not None
                    if tone_draws is not None:
                        entry["tone_draws"] = tone_draws
                    raw_files = [f for f in manifest.get("files", []) if f.endswith(".raw")]
                    if not raw_files:
                        raise RuntimeError(f"{segment}: replay.json listed no raw files: {manifest}")

                    expected_sizes = {}
                    for name in raw_files:
                        _, _, rkey, rw, rh = parse_raw_meta(name)
                        ch = att_roles.get(rkey, "")
                        expected_sizes[name] = rw * rh * _channel_bpp(ch, channel_formats.get(ch, ""))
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
                    fnum = int(manifest["frame"])
                    want_keys = set(att_roles.keys())
                    want_pairs = {(k, h) for k in want_keys for h in heights}
                    seen_pairs = set()
                    seen_src_pairs = set()
                    tier_widths = {}
                    src_files = {}
                    rep_files = {}
                    grids = {}
                    mv_dyn = {}
                    checks = {}
                    for name in raw_files:
                        rfnum, is_src, rkey, rw, rh = parse_raw_meta(name)
                        if rw <= 0 or rh <= 0 or rfnum != fnum or rkey not in want_keys:
                            raise RuntimeError(f"{segment}: unexpected raw attachment {name}")
                        ch = att_roles[rkey]
                        if is_src:
                            if not args.compare_source or rh not in heights or (rkey, rh) in seen_src_pairs:
                                raise RuntimeError(f"{segment}: unexpected or duplicate source attachment {name}")
                            seen_src_pairs.add((rkey, rh))
                            src_files[(rkey, rh)] = (name, rw, rh)
                        else:
                            if (rkey, rh) not in want_pairs or (rkey, rh) in seen_pairs:
                                raise RuntimeError(f"{segment}: unexpected or duplicate raw attachment {name}")
                            prev_w = tier_widths.get(rh)
                            if prev_w is not None and prev_w != rw:
                                raise RuntimeError(f"{segment}: mismatched width for height {rh}: {prev_w} vs {rw}")
                            tier_widths[rh] = rw
                            seen_pairs.add((rkey, rh))
                            rep_files[(rkey, rh)] = (name, rw, rh)
                        p = local / name
                        ch_fmt = channel_formats.get(ch, "")
                        check_raw(p, rw, rh, channel=ch, fmt=ch_fmt)
                        if not is_src:
                            if ch in GRID_CH_NAMES:
                                g = preview_grid(p, rw, rh, channel=ch, fmt=ch_fmt)
                                if min(g) == max(g):
                                    raise RuntimeError(f"{name}: constant preview grid")
                                grids[(rh, GRID_CH_NAMES[ch])] = g
                            elif ch == "motion_vectors":
                                mv_dyn[str(rh)] = round(mv_dynamic_frac(p, rw, rh), 6)
                    if seen_pairs != want_pairs:
                        missing = sorted(want_pairs - seen_pairs)
                        raise RuntimeError(f"{segment}: missing expected attachments {missing}")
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
                    if mv_dyn:
                        entry["mv_dynamic_frac"] = mv_dyn

                    if args.compare_source:
                        ref_candidates = {"0", "1", "2", "3", "4", "t0", "v0"} if chain_light else {"0", "t0", "v0"}
                        want_src_keys = want_keys & ref_candidates
                        want_src_pairs = {(k, h) for k in want_src_keys for h in heights}
                        missing_src = sorted(want_src_pairs - seen_src_pairs)
                        if missing_src:
                            raise RuntimeError(
                                f"{segment}: --compare-source missing expected source reference(s) {missing_src}"
                            )
                        compares = {}
                        for (rkey, rh), (sname, sw, sh) in sorted(src_files.items()):
                            rep_item = rep_files.get((rkey, rh))
                            if not rep_item:
                                continue
                            rname, rw, rh2 = rep_item
                            ch = att_roles[rkey]
                            b_src = (local / sname).read_bytes()
                            b_rep = (local / rname).read_bytes()
                            exact = (b_src == b_rep)
                            cmp_entry = {"source": sname, "replay": rname, "byte_identical": exact}
                            if ch in GRID_CH_NAMES:
                                ch_fmt = channel_formats.get(ch, "")
                                g_src = preview_grid(local / sname, sw, sh, channel=ch, fmt=ch_fmt)
                                g_rep = preview_grid(local / rname, rw, rh2, channel=ch, fmt=ch_fmt)
                                peak = 1.0 if ch in ("depth", "right_depth") else 255.0
                                rmse = math.sqrt(statistics.mean((a - b) ** 2 for a, b in zip(g_src, g_rep))) / peak
                                cmp_entry["normalized_rmse"] = round(rmse, 6)
                            compares[ch] = cmp_entry
                        if not compares:
                            raise RuntimeError(f"{segment}: --compare-source produced no source reference files")
                        entry["source_compares"] = compares
                        if "lit_hdr" in compares:
                            entry["source_compare"] = compares["lit_hdr"]

                    alignment = {}
                    offsets = {}
                    min_h = min(heights)
                    for (rh, ch), g in grids.items():
                        if rh != min_h and (min_h, ch) in grids:
                            ref = grids[(min_h, ch)]
                            is_d = ch in ("depth", "right_depth")
                            peak = 1.0 if is_d else 255.0
                            rmse = math.sqrt(statistics.mean((a - b) ** 2 for a, b in zip(ref, g))) / peak
                            alignment[f"{rh}_{ch}_rmse"] = round(rmse, 6)
                            offsets[f"{rh}_{ch}"] = list(best_grid_offset(ref, g, depth=is_d))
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
            if props_applied:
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
    ap.add_argument("--atts", default="0,4", help="Comma-separated attachment indices to read back (0=Lit HDR, 1=Normal, 2=Material, 3=Albedo, 4=Depth)")
    ap.add_argument("--ue5-chain", action="store_true", help="Enable standard YH multi-pass chain (Velocity MV + TAA + UI-free Tonemap)")
    ap.add_argument("--chain-decal", default="", help="Optional G-Buffer decal/continuation pass signature prefix (explicit multi-pass deferred)")
    ap.add_argument("--chain-light", default="", help="Optional deferred lighting pass signature prefix (explicit multi-pass deferred)")
    ap.add_argument("--chain-mv", default="", help="Velocity/MV pass signature prefix (outputs v_a0 R16G16_UNORM)")
    ap.add_argument("--chain-taa", default="", help="Intermediate TAA pass signature prefix for multi-pass chain")
    ap.add_argument("--chain-pretone", default="", help="Optional intermediate pre-tonemap / split tonemapper pass signature prefix (e.g. a830d7da before 58dd0f15)")
    ap.add_argument("--chain-tone", default="", help="Tonemap UI-free pass signature prefix (outputs t_a0 R8G8B8A8_UNORM)")
    ap.add_argument("--tone-format", default="", help="Override tonemapped VkFormat label (e.g. B8G8R8A8_SRGB(50) for 3D character menu af0b5498)")
    ap.add_argument("--lit-format", default="", help="Override lit_hdr VkFormat label (e.g. R16G16B16A16_SFLOAT(97) for 3D character menu e257b35c)")
    ap.add_argument("--depth-format", default="", help="Override depth VkFormat label (D24_UNORM_S8_UINT(129), D32_SFLOAT(126), or D32_SFLOAT_S8_UINT(130))")
    ap.add_argument("--chain-ui", default="", help="Optional independent Slate UI pass signature prefix (outputs u_a0 ui and h_a0 ui_layer)")
    ap.add_argument("--no-ui-matte", action="store_true", help="When --chain-ui is set, skip black/white matte h_a0 and emit composited u_a0 only")
    ap.add_argument("--cam-delta", default="", help="Opt-in frozen-frame camera perturbation knob framedump_cam_delta (e.g. 0.15,0,0,0,0,pair for 0.00ms UE5 stereo)")
    ap.add_argument("--knob", action="append", default=[], metavar="NAME=VALUE", help="Extra debug.knobs.<NAME> property (repeatable, restored on exit)")
    ap.add_argument("--probe", action="store_true", help="Read-only command-stream probe without injecting replay")
    ap.add_argument("--compare-source", action="store_true", help="Replay at native height and compare with same-frame source HDR")
    ap.add_argument("--keep-presents", action="store_true", help="Also pull raw swapchain present frames per segment")
    ap.add_argument("--stay-title", action="store_true", help="Capture on 3D title screen without tapping Enter Game")
    ap.add_argument("--enter-wait", type=float, default=70.0, help="Seconds to wait for title screen after launch")
    ap.add_argument("--enter-tap", default="0.5,0.896", help="Fractional landscape coordinates x,y for Enter Game button")
    ap.add_argument("--ingame-wait", type=float, default=22.0, help="Seconds to wait after tapping Enter Game")
    ap.add_argument("--frames", type=int, default=1, help="Number of replay segments to capture (non-burst mode)")
    ap.add_argument("--burst", type=int, default=0, help="Capture N consecutive frames in one continuous burst")
    ap.add_argument("--burst-motion", choices=list(BURST_MOTION_CHOICES), default="pan", help="Touch motion profile during continuous burst (pan_right/pan_left/orbit are unidirectional)")
    ap.add_argument("--pre-tap", action="append", default=[], metavar="X,Y[:WAIT]", help="Fractional landscape tap(s) after entering world (repeatable, e.g. 0.878,0.067:4.5 for 3D character menu)")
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
    if args.cam_delta and args.probe:
        ap.error("--cam-delta cannot be combined with --probe")
    try:
        _parse_extra_knobs(args.knob)
        _parse_pre_taps(args.pre_tap)
        _validate_cam_delta(args.cam_delta)
        if args.tone_format and not TONE_FORMAT_RE.fullmatch(args.tone_format.strip()):
            raise ValueError(f"invalid --tone-format value: {args.tone_format!r}")
        if args.lit_format and not LIT_FORMAT_RE.fullmatch(args.lit_format.strip()):
            raise ValueError(f"invalid --lit-format value: {args.lit_format!r}")
        if args.depth_format and not DEPTH_FORMAT_RE.fullmatch(args.depth_format.strip()):
            raise ValueError(f"invalid --depth-format value: {args.depth_format!r}")
        for cname, cval in (
            ("chain-decal", args.chain_decal),
            ("chain-light", args.chain_light),
            ("chain-mv", args.chain_mv),
            ("chain-taa", args.chain_taa),
            ("chain-pretone", args.chain_pretone),
            ("chain-tone", args.chain_tone),
            ("chain-ui", args.chain_ui),
        ):
            if cval and not SIG_VALUE_RE.fullmatch(cval):
                raise ValueError(f"invalid --{cname} value: {cval!r}")
        eff_mv = args.chain_mv.strip() or (DEFAULT_CHAIN_MV if args.ue5_chain else "")
        eff_taa = args.chain_taa.strip() or (DEFAULT_CHAIN_TAA if args.ue5_chain else "")
        eff_pretone = args.chain_pretone.strip()
        eff_tone = args.chain_tone.strip() or (DEFAULT_CHAIN_TONE if args.ue5_chain else "")
        eff_ui = args.chain_ui.strip()
        if eff_taa and not eff_tone:
            raise ValueError("--chain-taa requires --chain-tone (or --ue5-chain)")
        if eff_pretone and not eff_tone:
            raise ValueError("--chain-pretone requires --chain-tone (or --ue5-chain)")
        if eff_ui and not eff_tone:
            raise ValueError("--chain-ui requires --chain-tone (or --ue5-chain)")
        if not args.probe:
            att_tokens = [a.strip() for a in args.atts.split(",") if a.strip()]
            if not att_tokens:
                raise ValueError("--atts must specify at least one attachment (0..4)")
            bad = [a for a in att_tokens if a not in YH_ATT_ROLES]
            if bad:
                raise ValueError(f"unsupported attachment index in --atts: {bad!r} (expected subset of 0,1,2,3,4)")
    except ValueError as exc:
        ap.error(str(exc))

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
