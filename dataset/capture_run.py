"""Exclusive per-run capture directories, ownership markers, device segment isolation, and SHA-256 file manifests.

Shared by gi_replay.py, yh_replay.py, roco_replay.py, and verified by release_manifest.py so repeated
captures into the same output location can never overwrite prior runs or mix stale files into a release.
"""

import csv
import fcntl
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import tempfile
import time
from pathlib import Path, PurePosixPath

OWNERSHIP_FILE = "capture_run.json"
MANIFEST_FILE = "capture_manifest.json"
LOCK_FILE = ".capture_run.lock"
OWNERSHIP_SCHEMA = "hgamey/capture-run@1"
MANIFEST_SCHEMA = "hgamey/capture-manifest@1"

RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{3,63}\Z")
SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}\Z")
SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")
ANDROID_PROP_MAX = 90  # Android PROP_VALUE_MAX is 92 including NUL.


class CaptureRunError(ValueError):
    """Raised when capture directory ownership, isolation, resume, or manifest verification fails."""


def generate_run_id():
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(4)}"


def _device_tag(run_id):
    tail = run_id.rsplit("-", 1)[-1]
    if re.fullmatch(r"[0-9a-f]{8}", tail):
        return tail
    return hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:8]


def sha256_file(path):
    path = Path(path)
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _save_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _write_json_exclusive(path, value):
    path = Path(path)
    payload = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        try:
            os.unlink(str(path))
        except OSError:
            pass
        raise


def _read_json(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CaptureRunError(f"cannot read {path}: {exc}") from None
    if not isinstance(data, dict):
        raise CaptureRunError(f"{path}: expected JSON object")
    return data


UNWRITTEN_ONLY_DEVICE_FILES = frozenset({"refused.json", "session.json"})
_SEG_ABSENT_TOKEN = "__CAPTURE_SEG_ABSENT__"
_SEG_OK_TOKEN = "__CAPTURE_SEG_OK__"
_PROC_STOPPED_TOKEN = "__CAPTURE_PROC_STOPPED__"
_CMD_DONE_MARK = "__hgamey_done__"


def checked_device_cmd(run_fn, cmd, *, ok=(0,)):
    """Execute a device shell/su command and verify both transport success and remote exit code via sentinel.

    Always raises CaptureRunError if the transport fails, the trailing completion sentinel is missing
    (e.g. adb disconnect or truncated stdout), or the remote exit code is not in ``ok``.
    """
    wrapped = f"{cmd}; echo {_CMD_DONE_MARK}$?"
    try:
        out = run_fn(wrapped)
    except Exception as exc:
        stderr_raw = getattr(exc, "stderr", None)
        stderr_txt = (
            stderr_raw.decode("utf-8", "replace").strip()
            if isinstance(stderr_raw, bytes)
            else (stderr_raw or "").strip()
        )
        detail = f"{type(exc).__name__}: {stderr_txt or exc}"
        raise CaptureRunError(f"device command failed: {cmd} ({detail})") from exc
    head, sep, code = (out or "").replace("\r", "").rstrip().rpartition(_CMD_DONE_MARK)
    if not sep or not code.isdigit():
        raise CaptureRunError(f"device command did not return completion sentinel: {cmd}")
    rc = int(code)
    if rc not in ok:
        raise CaptureRunError(f"device command exited with code {rc}: {cmd}")
    return head


def list_device_dir(run_root_fn, device_dir):
    """Return the verified full file listing of a device directory, raising CaptureRunError on any ls failure."""
    out = checked_device_cmd(run_root_fn, f"ls {shlex.quote(str(device_dir))}")
    return [tok for tok in out.split() if tok]


_GI_RAW_RE = re.compile(r"f(\d+)_replay_(?:(g|l|t|u|v|h)_)?a(\d+)_(\d+)x(\d+)\.raw")
_GI_GAME_TONE_RE = re.compile(r"f\d+_replay_T_a0_\d+x\d+\.raw")
GI_REPLAY_ROLES = {
    "t0": "tonemapped",
    "l0": "lit_hdr",
    "g3": "depth",
    "g1": "albedo",
    "g0": "normal",
    "g2": "material",
    "u0": "ui",
    "h0": "ui_layer",
    "v0": "motion_vectors",
    "1": "lit_hdr",
    "0": "depth",
}
BURST_READ_CHANNELS = {
    "tone": "tonemapped",
    "light": "lit_hdr",
    "depth": "depth",
    "albedo": "albedo",
    "normal": "normal",
    "material": "material",
    "mv": "motion_vectors",
    "ui": "ui",
    "uimatte": "ui_layer",
}


def parse_burst_read_channels(value):
    """Parse --burst-read comma-separated channel tokens into canonical channel names.

    Raises ValueError on empty or unknown tokens so capture and release use identical validation.
    """
    names = str(value).split(",")
    unknown = [n for n in names if n not in BURST_READ_CHANNELS]
    if unknown:
        raise ValueError(f"读回通道串 {value!r} 里有空项或不认识的通道 {unknown}")
    return {BURST_READ_CHANNELS[n] for n in names}


def verify_frame_tiers_and_channels(files, frame, heights, channels, *, roles=None, beauty=True):
    """Verify a frame's replay raw files cover exact requested heights and channels without duplicates.

    Uses full (width, height) keys so mismatched widths or duplicate channels at a tier are rejected.
    Ignores tone-check native game tone files (T_a0) and non-requested UI reference files (u_a0 when
    'ui' is not requested), as well as non-replay files. Returns an error string or None if complete.
    """
    role_map = GI_REPLAY_ROLES if roles is None else roles
    want_heights = sorted(int(h) for h in heights)
    want_channels = set(channels)
    has_tone_check = any(_GI_GAME_TONE_RE.fullmatch(n) for n in files)
    tiers = {}
    for name in files:
        m = _GI_RAW_RE.fullmatch(name)
        if not m:
            continue
        number, stage, att, width, height = m.groups()
        w_i, h_i = int(width), int(height)
        if (has_tone_check and h_i not in want_heights) or (stage == "u" and "ui" not in want_channels):
            continue
        channel = role_map.get((stage or "") + att)
        if channel not in want_channels or (beauty and not stage) or int(number) != int(frame):
            return f"unexpected attachment {name}"
        tier = tiers.setdefault((w_i, h_i), set())
        if channel in tier:
            return f"duplicate {w_i}x{h_i}/{channel}"
        tier.add(channel)
    sizes = sorted(tiers, key=lambda size: size[1])
    if [h for _, h in sizes] != want_heights or any(tiers[size] != want_channels for size in sizes):
        got = {f"{w}x{h}": sorted(tiers[w, h]) for w, h in sizes}
        return f"expected heights {want_heights} and channels {sorted(want_channels)}, got {got}"
    return None


def verify_segment_metadata(
    stage_dir,
    label,
    expected_frame,
    *,
    dev_label=None,
    require_last_frame=False,
    require_summary_fields=False,
    require_index=True,
    expect_previous=None,
    check_previous_present=False,
    dir_names=None,
    expected_files=None,
):
    """Cross-check a pulled segment's frame and files against SHA-256-verified summary.json and index.csv."""
    root = Path(stage_dir)
    sum_path = root / "summary.json"
    try:
        with sum_path.open(encoding="utf-8") as sf:
            sum_doc = json.load(sf)
    except (OSError, ValueError) as exc:
        raise CaptureRunError(f"{label}: failed to parse summary.json: {exc}") from exc
    if not isinstance(sum_doc, dict):
        raise CaptureRunError(f"{label}: summary.json must be a JSON object")
    if require_summary_fields and "err" not in sum_doc:
        raise CaptureRunError(f"{label}: summary.json missing required 'err' field")
    if sum_doc.get("err"):
        raise CaptureRunError(f"{label}: summary.json reports error {sum_doc['err']!r}")
    if dev_label is not None:
        if require_summary_fields and "label" not in sum_doc:
            raise CaptureRunError(f"{label}: summary.json missing required 'label' field")
        if "label" in sum_doc and sum_doc["label"] != dev_label:
            raise CaptureRunError(f"{label}: summary.json label {sum_doc['label']!r} != expected {dev_label!r}")

    sum_first = sum_doc.get("first_frame")
    if sum_first is not None:
        if isinstance(sum_first, bool) or not isinstance(sum_first, int):
            raise CaptureRunError(f"{label}: summary.json invalid first_frame {sum_first!r}")
        if expected_frame < sum_first:
            raise CaptureRunError(f"{label}: picked frame {expected_frame} < summary.json first_frame {sum_first}")
    elif require_summary_fields:
        raise CaptureRunError(f"{label}: summary.json missing required 'first_frame' field")

    sum_last = sum_doc.get("last_frame")
    if sum_last is not None:
        if isinstance(sum_last, bool) or not isinstance(sum_last, int):
            raise CaptureRunError(f"{label}: summary.json invalid last_frame {sum_last!r}")
        if require_last_frame:
            if sum_last != expected_frame:
                raise CaptureRunError(
                    f"{label}: picked frame {expected_frame} != summary.json last_frame {sum_last}"
                )
        elif expected_frame > sum_last:
            raise CaptureRunError(f"{label}: picked frame {expected_frame} > summary.json last_frame {sum_last}")
    elif require_last_frame or require_summary_fields:
        raise CaptureRunError(f"{label}: summary.json missing required last_frame")

    sum_frame = sum_doc.get("frame")
    if sum_frame is not None:
        if isinstance(sum_frame, bool) or not isinstance(sum_frame, int):
            raise CaptureRunError(f"{label}: summary.json invalid frame {sum_frame!r}")
        if sum_frame != expected_frame:
            raise CaptureRunError(f"{label}: picked frame {expected_frame} != summary.json frame {sum_frame}")

    idx_frames = []
    idx_path = root / "index.csv"
    if require_index or idx_path.exists():
        try:
            with idx_path.open(encoding="utf-8", newline="") as cf:
                reader = csv.DictReader(cf)
                if not reader.fieldnames or "frame" not in reader.fieldnames:
                    raise CaptureRunError(f"{label}: index.csv missing 'frame' column")
                has_seq = "seq" in reader.fieldnames
                seq_rows = []
                seen_seqs = set()
                for row in reader:
                    raw_f = (row.get("frame") or "").strip()
                    raw_s = (row.get("seq") or "").strip() if has_seq else ""
                    if not raw_f:
                        if raw_s:
                            raise CaptureRunError(f"{label}: index.csv row has seq {raw_s!r} without frame")
                        continue
                    f_val = int(raw_f)
                    if has_seq:
                        if not raw_s:
                            raise CaptureRunError(f"{label}: index.csv row for frame {f_val} missing seq")
                        s_val = int(raw_s)
                        if s_val < 0:
                            raise CaptureRunError(f"{label}: index.csv has negative seq {s_val}")
                        if s_val in seen_seqs:
                            raise CaptureRunError(f"{label}: index.csv has duplicate seq {s_val}")
                        seen_seqs.add(s_val)
                        seq_rows.append((s_val, f_val))
                    else:
                        idx_frames.append(f_val)
                if has_seq:
                    seq_rows.sort(key=lambda item: item[0])
                    idx_frames = [f_val for _, f_val in seq_rows]
        except CaptureRunError:
            raise
        except (OSError, ValueError, TypeError) as exc:
            raise CaptureRunError(f"{label}: failed to parse index.csv: {exc}") from exc
        if not idx_frames:
            raise CaptureRunError(f"{label}: index.csv has no frame rows")
        if any(a >= b for a, b in zip(idx_frames, idx_frames[1:])):
            raise CaptureRunError(
                f"{label}: index.csv frame numbers are not strictly increasing: {idx_frames[-6:]}"
            )
        if sum_first is not None and idx_frames[0] != sum_first:
            raise CaptureRunError(
                f"{label}: summary.json first_frame {sum_first} != index.csv first frame {idx_frames[0]}"
            )
        if require_last_frame:
            if idx_frames[-1] != expected_frame or max(idx_frames) != expected_frame:
                raise CaptureRunError(
                    f"{label}: picked frame {expected_frame} != index.csv last frame {idx_frames[-1]} (max={max(idx_frames)})"
                )
        elif expected_frame not in idx_frames:
            raise CaptureRunError(f"{label}: picked frame {expected_frame} not present in index.csv")

    if check_previous_present:
        prev_expected = expected_frame - 1
        idx_has_prev = len(idx_frames) >= 2 and idx_frames[-2] == prev_expected
        dir_set = set(dir_names) if dir_names is not None else None
        if dir_set is not None:
            dir_has_prev_json = any(
                (m := re.fullmatch(r"f(\d+)\.replay\.json", n)) is not None and int(m.group(1)) == prev_expected
                for n in dir_set
            )
            dir_has_prev_raw = any(
                (m := re.fullmatch(r"f(\d+)_replay_.*\.raw", n)) is not None and int(m.group(1)) == prev_expected
                for n in dir_set
            )
        else:
            dir_has_prev_json = dir_has_prev_raw = None
        if idx_has_prev:
            if sum_first is not None and sum_first > prev_expected:
                raise CaptureRunError(
                    f"{label}: verified index.csv includes previous frame {prev_expected}, "
                    f"but summary.json first_frame={sum_first}"
                )
            if expect_previous is None or int(expect_previous) != prev_expected:
                raise CaptureRunError(
                    f"{label}: verified index.csv indicates previous frame {prev_expected} exists, "
                    f"but directory listing selected previous={expect_previous!r}"
                )
            if dir_set is not None and not (dir_has_prev_json and dir_has_prev_raw):
                raise CaptureRunError(
                    f"{label}: verified index.csv indicates previous frame {prev_expected} exists, "
                    f"but device directory is missing its replay JSON or raw files"
                )
        else:
            if expect_previous is not None:
                raise CaptureRunError(
                    f"{label}: directory listing selected previous frame {expect_previous!r}, "
                    f"but verified index.csv has no adjacent previous frame {prev_expected} (tail={idx_frames[-4:]})"
                )
            if dir_set is not None and (dir_has_prev_json or dir_has_prev_raw):
                raise CaptureRunError(
                    f"{label}: device directory contains files for frame {prev_expected}, "
                    f"but verified index.csv has no adjacent previous frame {prev_expected} (tail={idx_frames[-4:]})"
                )

    if expected_files is not None:
        if dir_names is not None:
            dir_set = set(dir_names)
            missing_in_dir = [name for name in expected_files if name not in dir_set]
            if missing_in_dir:
                raise CaptureRunError(
                    f"{label}: expected files missing from device directory listing: {missing_in_dir[:8]}"
                )
        missing = []
        for name in expected_files:
            p = root / name
            if p.is_symlink() or not p.is_file():
                missing.append(name)
        if missing:
            raise CaptureRunError(f"{label}: missing expected files in stage: {missing[:8]}")
    return sum_doc, idx_frames


def has_device_capture_files(names):
    """Return True if a device segment directory contains any file beyond refused.json/session.json."""
    return bool({str(n).strip() for n in (names or ()) if str(n).strip()} - UNWRITTEN_ONLY_DEVICE_FILES)


def confirm_process_stopped(run_shell_fn, package, *, force_stop=False):
    """Fail-closed confirmation that package has stopped on device.

    When force_stop=True, runs `am force-stop <pkg>` first and requires exit status 0.
    Then runs `pidof <pkg>` once and returns True ONLY when pidof outputs nothing and exits 1
    (echoing the completion sentinel); ADB/shell errors or running processes return False.
    """
    q_pkg = shlex.quote(str(package))
    check = (
        f"out=$(pidof {q_pkg} 2>&1); rc=$?; "
        f'if [ -z "$out" ] && [ "$rc" -eq 1 ]; then echo {_PROC_STOPPED_TOKEN}; fi'
    )
    cmd = f"am force-stop {q_pkg} >/dev/null 2>&1 && {{ {check}; }}" if force_stop else check
    try:
        out = run_shell_fn(cmd)
    except Exception:
        return False
    lines = [line.strip() for line in (out or "").replace("\r", "").splitlines() if line.strip()]
    return lines == [_PROC_STOPPED_TOKEN]


def probe_device_segment_files(run_root_fn, device_dir):
    """Fail-closed device directory listing returning (confirmed_ok, names).

    Reads each checked directory at most once via `ls -A` and verifies the `ls` exit code
    before deciding absence or emptiness. Only returns confirmed_ok=True when the device
    explicitly echoes an ok sentinel for a readable non-symlink directory, or confirms absence
    from a single successful listing of a readable+traversable parent (or grandparent) where
    `grep -Fx` explicitly returns exit code 1 (not found). Any permission, traversal, or I/O
    error returns (False, []) so callers never treat errors as empty/absent.
    """
    p = PurePosixPath(str(device_dir))
    parent = str(p.parent)
    seg_name = p.name
    grandparent = str(p.parent.parent)
    parent_name = p.parent.name
    q_seg = shlex.quote(str(device_dir))
    q_parent = shlex.quote(parent)
    q_name = shlex.quote(seg_name)
    cmd_parts = [
        (
            f"if [ ! -L {q_seg} ] && [ -d {q_seg} ]; then "
            f'entries=$(ls -A {q_seg}) && {{ [ -n "$entries" ] && printf "%s\\n" "$entries"; echo {_SEG_OK_TOKEN}; }};'
        ),
        (
            f"elif [ -d {q_parent} ] && [ -r {q_parent} ] && [ -x {q_parent} ]; then "
            f"entries=$(ls -A {q_parent}) || exit 1; "
            f'printf "%s\\n" "$entries" | grep -Fx -- {q_name} >/dev/null 2>&1; '
            f'[ "$?" -eq 1 ] && echo {_SEG_ABSENT_TOKEN};'
        ),
    ]
    if parent_name and grandparent != parent:
        q_gp = shlex.quote(grandparent)
        q_pname = shlex.quote(parent_name)
        cmd_parts.append(
            f"elif [ -d {q_gp} ] && [ -r {q_gp} ] && [ -x {q_gp} ]; then "
            f"entries=$(ls -A {q_gp}) || exit 1; "
            f'printf "%s\\n" "$entries" | grep -Fx -- {q_pname} >/dev/null 2>&1; '
            f'[ "$?" -eq 1 ] && echo {_SEG_ABSENT_TOKEN};'
        )
    cmd_parts.append("fi")
    cmd = " ".join(cmd_parts)
    try:
        out = run_root_fn(cmd)
    except Exception:
        return False, []
    lines = [line.strip() for line in (out or "").replace("\r", "").splitlines() if line.strip()]
    if not lines:
        return False, []
    if lines == [_SEG_ABSENT_TOKEN]:
        return True, []
    if lines[-1] == _SEG_OK_TOKEN:
        return True, [n for n in lines[:-1] if n not in (_SEG_ABSENT_TOKEN, _SEG_OK_TOKEN)]
    return False, [n for n in lines if n not in (_SEG_ABSENT_TOKEN, _SEG_OK_TOKEN)]


def format_repull_command(device_dir, *, local_dir=None):
    """Build a copy-pasteable host repull command into a fresh empty directory (never overwrites existing files)."""
    dst = str(local_dir) if local_dir is not None else "./repull"
    parent = str(Path(dst).parent)
    remote = f"cd {shlex.quote(str(device_dir))} && tar -cf - ."
    return (
        f"mkdir -p {shlex.quote(parent)} && "
        f"mkdir {shlex.quote(dst)} && "
        f"adb -s <SERIAL> exec-out {shlex.quote('su -c ' + shlex.quote(remote))} | "
        f"tar -C {shlex.quote(dst)} -xkf -"
    )


def parse_sha256sum_output(text):
    """Parse standard sha256sum output ('<64-hex>  <filename>') into {filename: sha256_hex}."""
    digests = {}
    for raw_line in (text or "").replace("\r", "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", line)
        if not m:
            raise CaptureRunError(f"unexpected sha256sum output line: {raw_line!r}")
        digest = m.group(1).lower()
        name = m.group(2).strip()
        if name.startswith("./"):
            name = name[2:]
        if not name or Path(name).name != name or name in (".", ".."):
            raise CaptureRunError(f"invalid filename in sha256sum output: {name!r}")
        if name in digests:
            raise CaptureRunError(f"duplicate filename in sha256sum output: {name!r}")
        digests[name] = digest
    return digests


def device_sha256_files(run_root_fn, device_dir, filenames, *, chunk_size=128):
    """Compute SHA-256 digests for expected filenames on device in safe chunks before deleting originals."""
    if not isinstance(filenames, (list, tuple, set)) or not filenames:
        raise CaptureRunError(f"{device_dir}: expected non-empty filename list for device sha256")
    ordered = list(dict.fromkeys(filenames))
    if len(ordered) != len(filenames):
        raise CaptureRunError(f"{device_dir}: duplicate filenames for device sha256")
    for name in ordered:
        if not isinstance(name, str) or not name or Path(name).name != name or name in (".", "..") or name.startswith("-"):
            raise CaptureRunError(f"{device_dir}: invalid device filename {name!r}")
    digests = {}
    step = max(1, int(chunk_size))
    for i in range(0, len(ordered), step):
        chunk = ordered[i:i + step]
        cmd = f"cd {shlex.quote(str(device_dir))} && sha256sum {shlex.join(chunk)}"
        out = run_root_fn(cmd)
        parsed = parse_sha256sum_output(out)
        missing = [n for n in chunk if n not in parsed]
        extra = [n for n in parsed if n not in chunk]
        if missing or extra:
            raise CaptureRunError(
                f"{device_dir}: device sha256sum mismatch (missing={missing[:5]}, extra={extra[:5]})"
            )
        for n in chunk:
            digests[n] = parsed[n]
    return digests


def verify_pulled_files(local_dir, expected_files, *, expected_sizes=None, expected_sha256=None):
    """Verify pulled files locally (file count, regular non-symlink files, byte sizes, and SHA-256) before device delete."""
    root = Path(local_dir).resolve()
    if not isinstance(expected_files, (list, tuple, set)) or not expected_files:
        raise CaptureRunError(f"{root}: expected non-empty file list for pull verification")
    ordered = list(dict.fromkeys(expected_files))
    if len(ordered) != len(expected_files):
        raise CaptureRunError(f"{root}: duplicate filenames in expected pull list")
    sizes_map = dict(expected_sizes or {})
    sha_map = None if expected_sha256 is None else dict(expected_sha256)
    verified = {}
    missing = []
    for name in ordered:
        if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
            raise CaptureRunError(f"{root}: invalid pulled filename {name!r}")
        p = root / name
        if p.is_symlink() or not p.is_file():
            missing.append(name)
            continue
        resolved = p.resolve()
        if not resolved.is_relative_to(root):
            raise CaptureRunError(f"{root}: pulled file escapes local directory: {name!r}")
        actual_bytes, actual_sha = sha256_file(resolved)
        if name in sizes_map:
            if actual_bytes != int(sizes_map[name]):
                raise CaptureRunError(
                    f"{root}/{name}: size mismatch (expected {sizes_map[name]} bytes, got {actual_bytes})"
                )
        elif actual_bytes <= 0:
            raise CaptureRunError(f"{root}/{name}: pulled file is empty (0 bytes)")
        if not SHA256_RE.fullmatch(actual_sha):
            raise CaptureRunError(f"{root}/{name}: invalid sha256 digest")
        if sha_map is not None:
            exp_sha = sha_map.get(name)
            if not isinstance(exp_sha, str) or not SHA256_RE.fullmatch(exp_sha.lower()):
                raise CaptureRunError(f"{root}/{name}: missing or invalid expected sha256 digest")
            if actual_sha != exp_sha.lower():
                raise CaptureRunError(
                    f"{root}/{name}: sha256 mismatch (expected {exp_sha.lower()}, got {actual_sha})"
                )
        verified[name] = {"bytes": actual_bytes, "sha256": actual_sha}
    if missing:
        raise CaptureRunError(f"{root}: missing pulled file(s) ({len(missing)}/{len(ordered)}): {missing}")
    if len(verified) != len(ordered):
        raise CaptureRunError(f"{root}: verified file count {len(verified)} differs from expected {len(ordered)}")
    return verified


def verify_burst_clock(csv_path, expected_frames, count):
    """Validate burst index.csv completeness, frame order, gap_before==0, and monotonic intervals."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise CaptureRunError(f"{csv_path}: missing burst clock index.csv")
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"frame", "t_ns", "dt_ns", "gap_before"} <= set(reader.fieldnames):
            raise CaptureRunError(f"{csv_path}: missing required clock columns")
        rows = sorted(reader, key=lambda row: int(row["frame"]))
    numbers = [int(r["frame"]) for r in rows]
    if not rows or numbers != list(expected_frames) or len(rows) != count:
        raise CaptureRunError(f"{csv_path}: incomplete burst")
    times = {}
    for i, (number, row) in enumerate(zip(numbers, rows)):
        ts, dt = int(row["t_ns"]), int(row["dt_ns"])
        if int(row["gap_before"]) or (
            i and (number != numbers[i - 1] + 1 or dt <= 0 or ts - times[numbers[i - 1]][0] != dt)
        ):
            raise CaptureRunError(f"{csv_path}: discontinuity at {number}")
        times[number] = (ts, dt)
    return csv_path, times


def _acquire_run_lock(run_dir):
    lock_path = Path(run_dir).resolve() / LOCK_FILE
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise CaptureRunError(
            f"capture run directory {Path(run_dir).resolve()} is currently locked by another active writer"
        ) from None
    except BaseException:
        os.close(fd)
        raise
    return fd


def _normalize_heights(value):
    if value is None:
        return None
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",") if p.strip()]
        return [int(p) for p in parts]
    if isinstance(value, (list, tuple)):
        return [int(x) for x in value]
    raise CaptureRunError(f"invalid heights value: {value!r}")


def _rel_inside(run_dir, path):
    root = Path(run_dir).resolve()
    target = Path(path)
    if not target.is_absolute():
        cand = root / target
        if cand.exists() or cand.is_symlink():
            target = cand
        elif target.exists() or target.is_symlink():
            target = Path.cwd() / target
        else:
            target = cand
    if target.is_symlink():
        raise CaptureRunError(f"{path}: symlinks are not allowed inside a capture run manifest")
    resolved = target.resolve()
    if not resolved.is_relative_to(root):
        raise CaptureRunError(f"{path}: path escapes capture run directory {root}")
    if not resolved.is_file():
        raise CaptureRunError(f"{path}: expected a regular file inside {root}")
    rel = resolved.relative_to(root).as_posix()
    _validate_rel_path(root, rel)
    return rel, resolved


def _validate_rel_path(run_dir, rel):
    if not isinstance(rel, str) or not rel or rel.startswith("/") or "\x00" in rel:
        raise CaptureRunError(f"invalid manifest relative path: {rel!r}")
    parts = Path(rel).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        raise CaptureRunError(f"invalid manifest relative path: {rel!r}")
    root = Path(run_dir).resolve()
    cur = root
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise CaptureRunError(f"{rel}: symlink not allowed in capture run")
    resolved = cur.resolve()
    if not resolved.is_relative_to(root):
        raise CaptureRunError(f"{rel}: escapes capture run directory")
    return resolved


def _build_device_base(device_parent, device_prefix, run_id, *, attempt=0):
    if not device_parent:
        return None
    parent = str(device_parent).rstrip("/")
    if not parent.startswith("/") or any(c.isspace() for c in parent) or ".." in parent.split("/"):
        raise CaptureRunError(f"invalid device_parent: {device_parent!r}")
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,24}", device_prefix):
        raise CaptureRunError(f"invalid device_prefix: {device_prefix!r}")
    suffix = f"_r{int(attempt)}" if int(attempt) > 0 else ""
    base = f"{parent}/{device_prefix}_{run_id}{suffix}"
    if len(base) > ANDROID_PROP_MAX:
        # Keep the unique tag intact while staying safely under Android's 91-byte setprop limit.
        tag = _device_tag(run_id)
        compact_ts = re.sub(r"[^0-9]", "", run_id.split("-", 1)[0])[-8:] or time.strftime("%H%M%S")
        base = f"{parent}/{device_prefix}_{compact_ts}_{tag}{suffix}"
    if len(base) > ANDROID_PROP_MAX:
        base = f"{parent}/{device_prefix}_{_device_tag(run_id)}{suffix}"
    if len(base) > ANDROID_PROP_MAX:
        raise CaptureRunError(f"device_base exceeds Android setprop limit ({len(base)} > {ANDROID_PROP_MAX}): {base}")
    return base


HEX_JOB_RE = re.compile(r"^[0-9a-f]{12}$")


def is_capture_report_doc(report):
    """Return True if report is a valid replay capture report (managed or legacy)."""
    return isinstance(report, dict) and (
        {"height_tiers", "package"} <= report.keys()
        or {"heights", "pkg"} <= report.keys()
        or {"heights", "package", "sig"} <= report.keys()
    )


def has_capture_run_marker(directory):
    """Return True if directory has managed capture run files or a capture report.json (not a generic job report)."""
    d = Path(directory)
    if (d / OWNERSHIP_FILE).exists() or (d / MANIFEST_FILE).exists():
        return True
    rep_p = d / "report.json"
    if rep_p.is_file():
        try:
            rep_doc = _read_json(rep_p)
        except (OSError, ValueError):
            return False
        if isinstance(rep_doc, dict) and (
            is_capture_report_doc(rep_doc)
            or rep_doc.get("capture_manifest")
            or rep_doc.get("capture_run")
            or rep_doc.get("run_id")
        ):
            return True
    return False


def _assert_no_hidden_run_components(dest_path, out_root=None, *, check_leaf=True):
    """Reject hidden directory components reserved for internal staging/temporary artifacts."""
    if check_leaf and dest_path.name.startswith("."):
        raise CaptureRunError(
            f"refusing hidden capture run directory {dest_path}: hidden directories are reserved for temporary artifacts"
        )
    roots = []
    for raw in (out_root, os.environ.get("PF_JOB_OUT")):
        if not raw:
            continue
        p = Path(raw).resolve()
        if p not in roots:
            roots.append(p)
    cur = dest_path.parent
    while cur != cur.parent:
        if cur.name == "out" and HEX_JOB_RE.fullmatch(cur.parent.name):
            if cur not in roots:
                roots.append(cur)
        elif HEX_JOB_RE.fullmatch(cur.name):
            if cur not in roots:
                roots.append(cur)
        cur = cur.parent
    for base in roots:
        if dest_path == base or not dest_path.is_relative_to(base):
            continue
        rel_parts = dest_path.relative_to(base).parts
        if any(part.startswith(".") for part in rel_parts):
            raise CaptureRunError(
                f"refusing capture run under hidden directory {dest_path}: "
                "hidden directories under a job/output root are reserved for temporary artifacts"
            )


def _assert_no_enclosing_run(dest_path):
    """Refuse to create a new capture run inside any existing managed or legacy capture run directory."""
    for anc in dest_path.parents:
        if anc == anc.parent:
            break
        if (anc / OWNERSHIP_FILE).exists() or (anc / MANIFEST_FILE).exists():
            raise CaptureRunError(
                f"refusing to create capture run {dest_path} inside existing capture run {anc}"
            )
        rep_p = anc / "report.json"
        if rep_p.is_file():
            try:
                rep_doc = _read_json(rep_p)
            except (OSError, ValueError):
                rep_doc = None
            if isinstance(rep_doc, dict) and (
                is_capture_report_doc(rep_doc)
                or rep_doc.get("capture_manifest")
                or rep_doc.get("capture_run")
                or rep_doc.get("run_id")
            ):
                raise CaptureRunError(
                    f"refusing to create capture run {dest_path} inside existing capture run {anc}"
                )


class CaptureRun:
    """Owns one exclusive capture directory on host and matching exclusive segment namespace on device."""

    def __init__(
        self,
        *,
        run_dir,
        run_id,
        prefix,
        script,
        package,
        device_base,
        device_tag,
        created_at,
        resumed_count=0,
        files=None,
        frames=None,
        clock=None,
        metadata=None,
        lock_fd=None,
        prior_status=None,
        dirty=True,
        prior_manifest_bytes=None,
        prior_report_bytes=None,
    ):
        self.run_dir = Path(run_dir).resolve()
        self.run_id = run_id
        self.prefix = prefix
        self.script = script
        self.package = package
        self.device_base = device_base
        self.device_tag = device_tag
        self.created_at = created_at
        self.resumed_count = resumed_count
        self.files = dict(files or {})
        self.frames = list(frames or [])
        self.clock = clock
        self.metadata = dict(metadata) if isinstance(metadata, dict) else None
        self._lock_fd = lock_fd
        self._prior_status = prior_status
        self._dirty = bool(dirty)
        self._prior_manifest_bytes = prior_manifest_bytes
        self._prior_report_bytes = prior_report_bytes
        self._prior_files = set(self.files)
        self._prior_frame_count = len(self.frames)
        self._new_files = []
        self._new_dirs = []
        self._preserved_device_segments = {}
        self._multi_repull_dir = None
        self._salvaged_local_info = None
        self._recorded_segments = {str(f.get("segment")) for f in self.frames if f.get("segment") is not None}
        self._recorded_frames = {int(f["frame"]) for f in self.frames if isinstance(f.get("frame"), int)}

    @property
    def has_new_attempt_frames(self):
        return len(self.frames) > self._prior_frame_count

    def has_frame(self, frame_num):
        return int(frame_num) in self._recorded_frames

    def close(self):
        fd = self._lock_fd
        if fd is not None:
            self._lock_fd = None
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        self.close()
        return False

    def __del__(self):
        self.close()

    @property
    def ownership_path(self):
        return self.run_dir / OWNERSHIP_FILE

    @property
    def manifest_path(self):
        return self.run_dir / MANIFEST_FILE

    @classmethod
    def open(
        cls,
        out_root=None,
        *,
        prefix,
        script,
        package,
        run_dir=None,
        resume=None,
        run_id=None,
        device_parent=None,
        device_prefix="run",
        allow_empty_dir=False,
        metadata=None,
        allow_resume=True,
    ):
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,48}", prefix or ""):
            raise CaptureRunError(f"invalid capture prefix: {prefix!r}")
        if not isinstance(script, str) or not script.strip():
            raise CaptureRunError("script name is required")
        if not isinstance(package, str) or not package.strip():
            raise CaptureRunError("package name is required")
        if run_id is not None and not RUN_ID_RE.fullmatch(str(run_id)):
            raise CaptureRunError(f"invalid run_id: {run_id!r}")
        if metadata is not None and not isinstance(metadata, dict):
            raise CaptureRunError("metadata must be a dict")
        norm_meta = json.loads(json.dumps(metadata, ensure_ascii=False, allow_nan=False)) if metadata is not None else None

        if resume is not None:
            if not allow_resume:
                raise CaptureRunError(
                    f"{script}: this capture mode does not support --resume; start a new run"
                )
            return cls._resume(
                resume=resume,
                out_root=out_root,
                prefix=prefix,
                script=script,
                package=package,
                run_dir=run_dir,
                device_parent=device_parent,
                device_prefix=device_prefix,
                metadata=norm_meta,
            )

        now = time.time()
        if run_dir is not None:
            raw_target = Path(run_dir)
            if raw_target.is_symlink():
                raise CaptureRunError(f"target run_dir must not be a symlink: {raw_target}")
            target = raw_target.resolve()
            _assert_no_hidden_run_components(target, out_root=out_root, check_leaf=True)
            _assert_no_enclosing_run(target)
            rid = str(run_id) if run_id is not None else generate_run_id()
            if target.exists():
                if not target.is_dir():
                    raise CaptureRunError(f"target path exists and is not a directory: {target}")
                if not allow_empty_dir or any(target.iterdir()):
                    raise CaptureRunError(
                        f"target directory already exists and does not belong to this run: {target}; "
                        "pass --resume to continue an existing run"
                    )
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    target.mkdir(exist_ok=False)
                except FileExistsError:
                    raise CaptureRunError(
                        f"target directory already exists and does not belong to this run: {target}; "
                        "pass --resume to continue an existing run"
                    ) from None
        else:
            if out_root is None:
                raise CaptureRunError("either out_root or run_dir is required")
            root = Path(out_root).resolve()
            _assert_no_hidden_run_components(root, out_root=None, check_leaf=False)
            _assert_no_enclosing_run(root)
            if root.exists():
                if not root.is_dir():
                    raise CaptureRunError(f"output root exists and is not a directory: {root}")
                if has_capture_run_marker(root):
                    raise CaptureRunError(
                        f"output path {root} is already a capture run directory; "
                        "pass a parent output directory or --resume"
                    )
            else:
                root.mkdir(parents=True, exist_ok=True)

            target = None
            rid = None
            attempts = 1 if run_id is not None else 16
            for _ in range(attempts):
                cand_id = str(run_id) if run_id is not None else generate_run_id()
                cand_dir = root / f"{prefix}_{cand_id}"
                try:
                    cand_dir.mkdir(exist_ok=False)
                except FileExistsError:
                    if run_id is not None:
                        raise CaptureRunError(
                            f"run directory already exists: {cand_dir}; pass --resume to continue it"
                        ) from None
                    continue
                target, rid = cand_dir.resolve(), cand_id
                break
            if target is None or rid is None:
                raise CaptureRunError(f"failed to allocate unique run directory under {root}")

        lock_fd = _acquire_run_lock(target)
        try:
            tag = _device_tag(rid)
            dev_base = _build_device_base(device_parent, device_prefix, rid)
            owner_doc = {
                "schema": OWNERSHIP_SCHEMA,
                "run_id": rid,
                "prefix": prefix,
                "script": script,
                "package": package,
                "pid": os.getpid(),
                "created_at": now,
                "resumed_count": 0,
                "device_base": dev_base,
                "device_parent": device_parent,
                "device_prefix": device_prefix,
                "device_bases": [dev_base] if dev_base is not None else [],
                "device_tag": tag,
            }
            if norm_meta is not None:
                owner_doc["metadata"] = norm_meta
            try:
                _write_json_exclusive(target / OWNERSHIP_FILE, owner_doc)
            except FileExistsError:
                raise CaptureRunError(
                    f"target directory {target} is already claimed by another run; pass --resume to continue it"
                ) from None

            run = cls(
                run_dir=target,
                run_id=rid,
                prefix=prefix,
                script=script,
                package=package,
                device_base=dev_base,
                device_tag=tag,
                created_at=now,
                resumed_count=0,
                metadata=norm_meta,
                lock_fd=lock_fd,
                prior_status=None,
                dirty=True,
            )
            run.write_manifest(status="in_progress")
            return run
        except BaseException:
            try:
                os.close(lock_fd)
            except OSError:
                pass
            raise

    @classmethod
    def _resume(cls, *, resume, out_root, prefix, script, package, run_dir, device_parent=None, device_prefix="run", metadata=None):
        resume_str = str(resume).strip()
        if not resume_str:
            raise CaptureRunError("--resume requires a run_id or existing run directory")
        candidates = []
        expected_run_id = None
        if run_dir is not None:
            run_dir_path = Path(run_dir)
            candidates.append(run_dir_path)
            resume_path = Path(resume_str)
            if resume_path.is_dir():
                if resume_path.resolve() != run_dir_path.resolve():
                    raise CaptureRunError(
                        f"cannot resume: --run-dir ({run_dir_path}) and --resume ({resume_path}) refer to different directories"
                    )
            elif RUN_ID_RE.fullmatch(resume_str):
                expected_run_id = resume_str
            else:
                raise CaptureRunError(f"cannot resume: invalid --resume value {resume!r}")
        else:
            p = Path(resume_str)
            if p.is_dir():
                candidates.append(p)
            else:
                if out_root is not None:
                    root = Path(out_root).resolve()
                    candidates.append(root / f"{prefix}_{resume_str}")
                    candidates.append(root / resume_str)
                if RUN_ID_RE.fullmatch(resume_str):
                    expected_run_id = resume_str

        target = next((c.resolve() for c in candidates if c.is_dir()), None)
        if target is None and expected_run_id is not None and out_root is not None and run_dir is None:
            root = Path(out_root).resolve()
            if root.is_dir():
                nested_matches = []

                def _scan_nested(parent):
                    for child in sorted(parent.iterdir()):
                        if child.is_symlink() or not child.is_dir() or child.name.startswith("."):
                            continue
                        own = child / OWNERSHIP_FILE
                        if own.is_file():
                            try:
                                doc = _read_json(own)
                                if isinstance(doc, dict) and doc.get("run_id") == expected_run_id:
                                    nested_matches.append(child.resolve())
                            except (OSError, ValueError):
                                pass
                            continue
                        if (child / MANIFEST_FILE).exists():
                            continue
                        _scan_nested(child)

                _scan_nested(root)
                if len(nested_matches) == 1:
                    target = nested_matches[0]
                elif len(nested_matches) > 1:
                    raise CaptureRunError(
                        f"cannot resume: run_id {expected_run_id!r} matched multiple directories under {root}: {nested_matches}"
                    )
        if target is None:
            raise CaptureRunError(f"cannot resume: capture run directory not found for {resume!r}")
        _assert_no_hidden_run_components(target, out_root=out_root, check_leaf=True)
        owner_path = target / OWNERSHIP_FILE
        manifest_path = target / MANIFEST_FILE
        if not owner_path.is_file() or not manifest_path.is_file():
            raise CaptureRunError(
                f"cannot resume {target}: missing {OWNERSHIP_FILE} or {MANIFEST_FILE} ownership marker"
            )
        lock_fd = _acquire_run_lock(target)
        try:
            owner = _read_json(owner_path)
            manifest = _read_json(manifest_path)
            if owner.get("schema") != OWNERSHIP_SCHEMA or manifest.get("schema") != MANIFEST_SCHEMA:
                raise CaptureRunError(f"cannot resume {target}: invalid ownership or manifest schema")
            rid = owner.get("run_id")
            if not isinstance(rid, str) or not RUN_ID_RE.fullmatch(rid) or manifest.get("run_id") != rid:
                raise CaptureRunError(f"cannot resume {target}: ownership and manifest run_id mismatch")
            if expected_run_id is not None and rid != expected_run_id:
                raise CaptureRunError(f"cannot resume {target}: directory belongs to run {rid}, not {expected_run_id}")
            if owner.get("script") != script or owner.get("package") != package:
                raise CaptureRunError(
                    f"cannot resume {target}: directory belongs to {owner.get('script')} ({owner.get('package')}), "
                    f"not {script} ({package})"
                )
            existing_meta = owner.get("metadata")
            manifest_meta = manifest.get("metadata")
            if existing_meta is not None and manifest_meta is not None and existing_meta != manifest_meta:
                raise CaptureRunError(f"cannot resume {target}: ownership and manifest metadata mismatch")
            if isinstance(existing_meta, dict) and "so_sha256" in existing_meta:
                if existing_meta.get("so_sha256") is None or (
                    isinstance(metadata, dict) and metadata.get("so_sha256") is None
                ):
                    raise CaptureRunError(
                        f"cannot resume {target}: gray-layer binary digest could not be confirmed for both runs"
                    )
            if existing_meta is not None and metadata is not None and existing_meta != metadata:
                raise CaptureRunError(
                    f"cannot resume {target}: capture settings differ from original run "
                    f"(existing={existing_meta}, requested={metadata})"
                )
            files = manifest.get("files")
            frames = manifest.get("frames")
            if not isinstance(files, dict) or not isinstance(frames, list):
                raise CaptureRunError(f"cannot resume {target}: malformed manifest files/frames")
            for rel, info in files.items():
                resolved = _validate_rel_path(target, rel)
                if not resolved.is_file() or not isinstance(info, dict):
                    raise CaptureRunError(f"cannot resume {target}: recorded file missing or invalid: {rel}")
                size, sha = sha256_file(resolved)
                if size != info.get("bytes") or sha != info.get("sha256"):
                    raise CaptureRunError(f"cannot resume {target}: digest mismatch for existing file {rel}")

            prior_manifest_bytes = manifest_path.read_bytes()
            report_path = target / "report.json"
            prior_report_bytes = report_path.read_bytes() if report_path.is_file() else None
            resumed_count = int(owner.get("resumed_count", 0)) + 1
            eff_parent = owner.get("device_parent") or device_parent
            eff_prefix = owner.get("device_prefix") or device_prefix
            orig_dev_base = owner.get("device_base")
            if eff_parent:
                attempt_dev_base = _build_device_base(eff_parent, eff_prefix, rid, attempt=resumed_count)
            elif orig_dev_base:
                p_orig = PurePosixPath(str(orig_dev_base))
                attempt_dev_base = _build_device_base(str(p_orig.parent), eff_prefix, rid, attempt=resumed_count)
            else:
                attempt_dev_base = None
            prev_bases = list(owner.get("device_bases") or ([orig_dev_base] if orig_dev_base else []))
            if attempt_dev_base and attempt_dev_base not in prev_bases:
                prev_bases.append(attempt_dev_base)
            updated_owner = {
                **owner,
                "pid": os.getpid(),
                "resumed_count": resumed_count,
                "resumed_at": time.time(),
                "device_base": attempt_dev_base,
                "device_parent": eff_parent,
                "device_prefix": eff_prefix,
                "device_bases": prev_bases,
            }
            _save_json_atomic(owner_path, updated_owner)
            return cls(
                run_dir=target,
                run_id=rid,
                prefix=owner.get("prefix", prefix),
                script=script,
                package=package,
                device_base=attempt_dev_base,
                device_tag=owner.get("device_tag") or _device_tag(rid),
                created_at=owner.get("created_at", time.time()),
                resumed_count=resumed_count,
                files=files,
                frames=frames,
                clock=manifest.get("clock"),
                metadata=existing_meta if existing_meta is not None else metadata,
                lock_fd=lock_fd,
                prior_status=manifest.get("status"),
                dirty=False,
                prior_manifest_bytes=prior_manifest_bytes,
                prior_report_bytes=prior_report_bytes,
            )
        except BaseException:
            try:
                os.close(lock_fd)
            except OSError:
                pass
            raise

    def assert_owned(self):
        if not self.ownership_path.is_file():
            raise CaptureRunError(f"capture run ownership marker missing: {self.ownership_path}")
        owner = _read_json(self.ownership_path)
        if owner.get("schema") != OWNERSHIP_SCHEMA or owner.get("run_id") != self.run_id:
            raise CaptureRunError(
                f"capture run directory {self.run_dir} is owned by {owner.get('run_id')!r}, not {self.run_id!r}"
            )

    def reserve_segment_dir(self, segment):
        self.assert_owned()
        if not isinstance(segment, str) or not SEGMENT_RE.fullmatch(segment):
            raise CaptureRunError(f"invalid segment name: {segment!r}")
        seg_dir = self.run_dir / segment
        try:
            seg_dir.mkdir(exist_ok=False)
        except FileExistsError:
            raise CaptureRunError(f"segment directory already exists in run {self.run_id}: {seg_dir}") from None
        self._new_dirs.append(seg_dir)
        return seg_dir

    def device_segment_label(self, segment):
        if not isinstance(segment, str) or not SEGMENT_RE.fullmatch(segment):
            raise CaptureRunError(f"invalid segment name: {segment!r}")
        prefix = f"r{self.device_tag}" if self.resumed_count == 0 else f"r{self.device_tag}m{self.resumed_count}"
        label = f"{prefix}_{segment}"
        if len(label) > 64:
            raise CaptureRunError(f"device segment label too long: {label!r}")
        return label

    def device_segment_dir(self, segment):
        if not self.device_base:
            raise CaptureRunError("device_base is not configured for this capture run")
        return f"{self.device_base}/{self.device_segment_label(segment)}"

    def _fresh_repull_dir(self, tag):
        """Return a non-existent, attempt-scoped directory inside run_dir so repull never touches accepted files."""
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(tag)).strip("._-") or "seg"
        base_name = f"repull_r{self.resumed_count}_{safe}"
        cand = self.run_dir / base_name
        idx = 2
        while cand.exists() or cand.is_symlink():
            cand = self.run_dir / f"{base_name}_{idx}"
            idx += 1
        return cand

    def mark_device_segment_pending(self, segment, device_dir, *, local_dir=None):
        """Mark a device-side segment as holding unverified originals; device base cannot be deleted until released."""
        key = str(segment)
        repull_dir = self._fresh_repull_dir(key)
        entry = {
            "segment": key,
            "device_dir": str(device_dir),
            "local_dir": str(local_dir) if local_dir is not None else None,
            "repull_dir": str(repull_dir),
            "repull_command": format_repull_command(device_dir, local_dir=repull_dir),
        }
        self._preserved_device_segments[key] = entry
        return entry

    def fail_device_segment(self, segment, reason):
        """Attach a failure reason to a preserved device segment without releasing it."""
        key = str(segment)
        if key in self._preserved_device_segments:
            self._preserved_device_segments[key].pop("_deferred_unwritten", None)
            self._preserved_device_segments[key]["reason"] = str(reason)

    def fail_pending_device_segments(self, reason):
        """Attach a fallback failure reason to any still-preserved device segments."""
        for entry in self._preserved_device_segments.values():
            entry.setdefault("reason", str(reason))

    def defer_unwritten_device_segment(self, segment, reason=None):
        """Mark a triggered-but-empty segment for post-stop re-check before releasing it."""
        key = str(segment)
        if key in self._preserved_device_segments:
            self._preserved_device_segments[key]["_deferred_unwritten"] = True
            if reason is not None:
                self._preserved_device_segments[key]["reason"] = str(reason)

    @property
    def has_deferred_unwritten_segments(self):
        return any(entry.get("_deferred_unwritten") for entry in self._preserved_device_segments.values())

    def reconcile_deferred_unwritten_segments(self, run_root_fn, *, writer_stopped=True):
        """Re-check deferred unwritten segments AFTER the writer is confirmed stopped; release only if still empty."""
        for key in list(self._preserved_device_segments):
            entry = self._preserved_device_segments.get(key)
            if not entry or not entry.get("_deferred_unwritten"):
                continue
            if not writer_stopped:
                entry.pop("_deferred_unwritten", None)
                entry["reason"] = "writer stop could not be confirmed; preserving device segment"
                continue
            probe_ok, names = probe_device_segment_files(run_root_fn, entry["device_dir"])
            if probe_ok and not has_device_capture_files(names):
                self._preserved_device_segments.pop(key, None)
            else:
                entry.pop("_deferred_unwritten", None)
                entry["reason"] = (
                    "post-stop device ls probe failed; preserving segment"
                    if not probe_ok
                    else f"late device files found after writer stopped (ls={names[:12]})"
                )

    def discard_unwritten_device_segment(self, segment):
        """Release a pending segment that never produced capture outputs (e.g. refused.json or empty miss)."""
        self._preserved_device_segments.pop(str(segment), None)

    def complete_device_segment(self, segment, delete_fn=None, *, allow_unrecorded=False):
        """Delete a device segment ONLY after local verification & recording succeeded, then release preservation."""
        key = str(segment)
        if not allow_unrecorded and key not in self._recorded_segments:
            raise CaptureRunError(
                f"refusing to delete device segment {key!r} before its files are verified and recorded"
            )
        if delete_fn is not None:
            delete_fn()
        self._preserved_device_segments.pop(key, None)

    def _fresh_salvage_dir(self):
        """Return a non-existent, attempt-scoped directory inside run_dir for salvaging verified rolled-back frames."""
        base_name = f"failed_resume_r{self.resumed_count}_salvage"
        cand = self.run_dir / base_name
        idx = 2
        while cand.exists() or cand.is_symlink():
            cand = self.run_dir / f"{base_name}_{idx}"
            idx += 1
        return cand

    def preserve_device_base_fallback(self, reason):
        """Ensure device_base is preserved with a repull_command when teardown/restore fails after segments completed."""
        if not self.device_base:
            return
        if not self._preserved_device_segments:
            self.mark_device_segment_pending("base", self.device_base)
            self.fail_device_segment("base", reason)

    @property
    def should_preserve_device_base(self):
        return bool(self._preserved_device_segments)

    def preserved_device_info(self):
        if not self._preserved_device_segments:
            return None
        segs = [{k: v for k, v in entry.items() if not k.startswith("_")} for entry in self._preserved_device_segments.values()]
        primary_dir = segs[0]["device_dir"] if len(segs) == 1 else (self.device_base or segs[0]["device_dir"])
        if len(segs) == 1:
            repull_cmd = segs[0]["repull_command"]
            repull_dir = segs[0]["repull_dir"]
        else:
            if self._multi_repull_dir is None:
                self._multi_repull_dir = self._fresh_repull_dir("all")
            repull_dir = str(self._multi_repull_dir)
            repull_cmd = format_repull_command(primary_dir, local_dir=repull_dir)
        return {
            "preserved_device_dir": self.device_base or primary_dir,
            "preserved_device_segments": segs,
            "repull_dir": repull_dir,
            "repull_command": repull_cmd,
        }

    def track_attempt_file(self, path):
        """Record a non-manifest file created during this attempt so a failed resume can roll it back."""
        rel, _ = _rel_inside(self.run_dir, path)
        if rel not in self._prior_files and rel not in self._new_files:
            self._new_files.append(rel)

    def record_file(self, path, *, kind="artifact"):
        self.assert_owned()
        rel, resolved = _rel_inside(self.run_dir, path)
        size, sha = sha256_file(resolved)
        info = {"bytes": size, "sha256": sha, "kind": kind}
        if rel not in self._prior_files and rel not in self._new_files:
            self._new_files.append(rel)
        self.files[rel] = info
        self._dirty = True
        return {"path": rel, **info}

    def set_clock(self, path):
        recorded = self.record_file(path, kind="clock")
        self.clock = recorded["path"]
        return recorded

    def record_frame(
        self,
        frame_num,
        *,
        segment,
        replay_path,
        raw_paths,
        summary_path=None,
        extra_paths=(),
        diagnostic=False,
        warmup_of=None,
        previous_of=None,
        segment_first=False,
    ):
        self.assert_owned()
        if isinstance(frame_num, bool) or not isinstance(frame_num, int):
            raise CaptureRunError(f"frame number must be an int, got {frame_num!r}")
        if frame_num in self._recorded_frames:
            raise CaptureRunError(f"duplicate frame {frame_num} in capture run {self.run_id}")
        replay_info = self.record_file(replay_path, kind="replay_json")
        raw_rels = []
        by_basename = {}
        for rp in raw_paths:
            info = self.record_file(rp, kind="raw")
            raw_rels.append(info["path"])
            by_basename[Path(info["path"]).name] = {"bytes": info["bytes"], "sha256": info["sha256"]}
        summary_info = self.record_file(summary_path, kind="summary") if summary_path is not None else None
        for ep in extra_paths:
            self.record_file(ep, kind="artifact")
        entry = {
            "frame": frame_num,
            "segment": str(segment),
            "replay_json": replay_info["path"],
            "raw_files": raw_rels,
        }
        if summary_info is not None:
            entry["summary"] = summary_info["path"]
        if diagnostic:
            entry["diagnostic"] = True
        if warmup_of is not None:
            entry["warmup_of"] = str(warmup_of)
        if previous_of is not None:
            entry["previous_of"] = int(previous_of)
            if segment_first:
                entry["segment_first"] = True
        self.frames.append(entry)
        self._recorded_segments.add(str(segment))
        self._recorded_frames.add(frame_num)
        return by_basename

    def _restore_prior_completed(self):
        if self._prior_manifest_bytes is not None:
            fd, tmp_name = tempfile.mkstemp(prefix=f".{MANIFEST_FILE}.", dir=str(self.run_dir))
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(self._prior_manifest_bytes)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.chmod(tmp_name, 0o644)
                os.replace(tmp_name, self.manifest_path)
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        if self._prior_report_bytes is not None:
            target = self.run_dir / "report.json"
            fd, tmp_name = tempfile.mkstemp(prefix=".report.json.", dir=str(self.run_dir))
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(self._prior_report_bytes)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.chmod(tmp_name, 0o644)
                os.replace(tmp_name, target)
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        new_frames = list(self.frames[self._prior_frame_count:])
        salvaged_files = {}
        salvage_errors = {}
        protected_rels = set()
        recorded_new_rels = set()
        if new_frames:
            for fr in new_frames:
                for key_f in ("replay_json", "summary"):
                    if isinstance(fr.get(key_f), str):
                        recorded_new_rels.add(fr[key_f])
                for r_rel in fr.get("raw_files") or ():
                    if isinstance(r_rel, str):
                        recorded_new_rels.add(r_rel)
            ordered_new = list(dict.fromkeys([*self._new_files, *sorted(recorded_new_rels)]))
            salvage_dir = self._fresh_salvage_dir()
            salvage_dir.mkdir(parents=True, exist_ok=False)
            for rel in ordered_new:
                exp = self.files.get(rel)
                src = None
                dst = salvage_dir / rel
                try:
                    src = _validate_rel_path(self.run_dir, rel)
                    if not src.is_file():
                        if rel in recorded_new_rels:
                            salvage_errors[rel] = {
                                "original_path": str(src),
                                "exists": src.exists(),
                                "error": "source file missing during salvage",
                                **({"expected_bytes": exp["bytes"], "expected_sha256": exp["sha256"]} if isinstance(exp, dict) else {}),
                            }
                            protected_rels.add(rel)
                        continue
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(src, dst)
                    sz, sha = sha256_file(dst)
                    if isinstance(exp, dict) and (sz != exp.get("bytes") or sha != exp.get("sha256")):
                        salvage_errors[rel] = {
                            "salvaged_path": str(dst),
                            "exists": dst.is_file(),
                            "bytes": sz,
                            "sha256": sha,
                            "expected_bytes": exp.get("bytes"),
                            "expected_sha256": exp.get("sha256"),
                            "error": "salvaged digest/size mismatch against recorded manifest",
                        }
                        protected_rels.add(rel)
                        continue
                    salvaged_files[rel] = {"path": str(dst), "bytes": sz, "sha256": sha}
                except (CaptureRunError, OSError) as exc:
                    err_entry = {
                        "original_path": str(src if src is not None else (self.run_dir / rel)),
                        "exists": bool(src is not None and src.exists()),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    if dst.exists():
                        err_entry["salvaged_path"] = str(dst)
                    if isinstance(exp, dict):
                        err_entry["expected_bytes"] = exp.get("bytes")
                        err_entry["expected_sha256"] = exp.get("sha256")
                    salvage_errors[rel] = err_entry
                    protected_rels.add(rel)
            complete_frames = []
            incomplete_frames = []
            for fr in new_frames:
                fr_rels = [fr["replay_json"], *(fr.get("raw_files") or ())]
                if fr.get("summary"):
                    fr_rels.append(fr["summary"])
                if all(r in salvaged_files and r not in salvage_errors for r in fr_rels):
                    complete_frames.append(fr)
                else:
                    incomplete_frames.append(fr)
            salvage_manifest_path = salvage_dir / "salvage_manifest.json"
            salvage_manifest_doc = {
                "schema": "hgamey/capture-salvage@1",
                "run_id": self.run_id,
                "resumed_count": self.resumed_count,
                "salvage_dir": str(salvage_dir),
                "frames": complete_frames,
                "files": salvaged_files,
            }
            if incomplete_frames:
                salvage_manifest_doc["incomplete_frames"] = incomplete_frames
            if salvage_errors:
                salvage_manifest_doc["salvage_errors"] = salvage_errors
            _save_json_atomic(salvage_manifest_path, salvage_manifest_doc)
            self._salvaged_local_info = {
                "salvaged_local_dir": str(salvage_dir),
                "salvaged_manifest": str(salvage_manifest_path),
                "salvaged_frames": [f["frame"] for f in complete_frames],
                "salvaged_files": salvaged_files,
            }
            if incomplete_frames:
                self._salvaged_local_info["incomplete_salvage_frames"] = [f["frame"] for f in incomplete_frames]
            if salvage_errors:
                self._salvaged_local_info["salvage_errors"] = salvage_errors
        else:
            for rel in reversed(self._new_files):
                try:
                    p = _validate_rel_path(self.run_dir, rel)
                    if p.is_file():
                        p.unlink()
                except (CaptureRunError, OSError):
                    pass
        self._new_files.clear()
        for seg_dir in reversed(self._new_dirs):
            try:
                seg_resolved = seg_dir.resolve()
                if not seg_resolved.is_relative_to(self.run_dir) or seg_resolved == self.run_dir:
                    continue
                seg_rel = seg_resolved.relative_to(self.run_dir).as_posix()
                if any(r == seg_rel or r.startswith(seg_rel + "/") for r in self._prior_files):
                    continue
                if any(r == seg_rel or r.startswith(seg_rel + "/") for r in protected_rels):
                    continue
                seg_recorded = [r for r in recorded_new_rels if r == seg_rel or r.startswith(seg_rel + "/")]
                if any(r not in salvaged_files for r in seg_recorded):
                    continue
                if seg_resolved.is_dir():
                    shutil.rmtree(seg_resolved, ignore_errors=True)
            except OSError:
                pass
        self._new_dirs.clear()

    def write_manifest(self, *, status="in_progress", extra=None):
        self.assert_owned()
        doc = {
            "schema": MANIFEST_SCHEMA,
            "run_id": self.run_id,
            "prefix": self.prefix,
            "script": self.script,
            "package": self.package,
            "device_base": self.device_base,
            "device_tag": self.device_tag,
            "status": status,
            "created_at": self.created_at,
            "updated_at": time.time(),
            "files": self.files,
            "frames": self.frames,
        }
        if self.metadata is not None:
            doc["metadata"] = self.metadata
        if self.clock is not None:
            doc["clock"] = self.clock
        if extra:
            doc["extra"] = extra
        # When resuming an already-completed run, never overwrite the committed on-disk manifest
        # with an intermediate in_progress snapshot; commit atomically only in finalize(ok=True).
        if status == "in_progress" and self._prior_status == "completed":
            return doc
        _save_json_atomic(self.manifest_path, doc)
        return doc

    def finalize(self, *, ok=True, extra=None):
        if not ok and self._prior_status == "completed":
            self._restore_prior_completed()
            self._preserved_prior = True
            return _read_json(self.manifest_path)
        self._preserved_prior = False
        return self.write_manifest(status="completed" if ok else "failed", extra=extra)

    def write_report(self, report, *, filename="report.json", force=False):
        self.assert_owned()
        target = self.run_dir / filename
        preserved = self.preserved_device_info()
        salvaged = self._salvaged_local_info
        if not force and self._prior_status == "completed" and (
            getattr(self, "_preserved_prior", False)
            or (not self._dirty and target.is_file())
            or (self.manifest_path.is_file() and _read_json(self.manifest_path).get("files") != self.files)
        ):
            if getattr(self, "_preserved_prior", False) and (
                preserved or salvaged or report.get("error") or report.get("cleanup_errors")
            ):
                sidecar = dict(report)
                sidecar["run_id"] = self.run_id
                if preserved:
                    sidecar.update(preserved)
                if salvaged:
                    sidecar.update(salvaged)
                _save_json_atomic(self.run_dir / f"report.resume_r{self.resumed_count}.failed.json", sidecar)
            if target.is_file():
                return _read_json(target)
        doc = dict(report)
        doc["run_id"] = self.run_id
        doc["capture_run"] = OWNERSHIP_FILE
        doc["capture_manifest"] = MANIFEST_FILE
        if self.device_base is not None:
            doc["device_base"] = self.device_base
        if preserved:
            doc.setdefault("preserved_device_dir", preserved["preserved_device_dir"])
            doc["preserved_device_segments"] = preserved["preserved_device_segments"]
            doc["repull_command"] = preserved["repull_command"]
        doc["run_files"] = {
            rel: {"bytes": info["bytes"], "sha256": info["sha256"]}
            for rel, info in self.files.items()
        }
        _save_json_atomic(target, doc)
        return doc


def load_verified_run(run_dir, report=None):
    """Verify capture_run.json + capture_manifest.json and every declared file's SHA-256.

    Returns None ONLY for legacy capture directories that have neither ownership/manifest files
    nor run_id/capture_manifest references in report.json. Otherwise fails closed on any missing,
    mismatched, unfinalized, or tampered file.
    """
    base = Path(run_dir)
    owner_path = base / OWNERSHIP_FILE
    manifest_path = base / MANIFEST_FILE
    report_expects_manifest = isinstance(report, dict) and bool(
        report.get("capture_manifest") or report.get("capture_run") or report.get("run_id")
    )
    if not owner_path.exists() and not manifest_path.exists() and not report_expects_manifest:
        return None

    if not owner_path.is_file():
        raise CaptureRunError(f"{base}: missing required {OWNERSHIP_FILE} ownership marker")
    if not manifest_path.is_file():
        raise CaptureRunError(f"{base}: missing required {MANIFEST_FILE}")

    owner = _read_json(owner_path)
    manifest = _read_json(manifest_path)
    if owner.get("schema") != OWNERSHIP_SCHEMA:
        raise CaptureRunError(f"{owner_path}: unsupported schema {owner.get('schema')!r}")
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise CaptureRunError(f"{manifest_path}: unsupported schema {manifest.get('schema')!r}")

    run_id = owner.get("run_id")
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
        raise CaptureRunError(f"{owner_path}: invalid run_id {run_id!r}")
    if manifest.get("run_id") != run_id:
        raise CaptureRunError(f"{manifest_path}: run_id {manifest.get('run_id')!r} differs from owner {run_id!r}")
    owner_meta = owner.get("metadata")
    manifest_meta = manifest.get("metadata")
    if (owner_meta is not None or manifest_meta is not None) and owner_meta != manifest_meta:
        raise CaptureRunError(f"{manifest_path}: metadata differs from {OWNERSHIP_FILE}")
    if manifest.get("status") != "completed":
        raise CaptureRunError(
            f"{manifest_path}: capture run {run_id} is not completed (status={manifest.get('status')!r})"
        )

    files = manifest.get("files")
    frames = manifest.get("frames")
    if not isinstance(files, dict) or not isinstance(frames, list):
        raise CaptureRunError(f"{manifest_path}: invalid files or frames field")

    verified_files = {}
    for rel, info in files.items():
        if not isinstance(info, dict):
            raise CaptureRunError(f"{manifest_path}: invalid file record for {rel!r}")
        exp_bytes = info.get("bytes")
        exp_sha = info.get("sha256")
        if (
            isinstance(exp_bytes, bool)
            or not isinstance(exp_bytes, int)
            or exp_bytes < 0
            or not isinstance(exp_sha, str)
            or not SHA256_RE.fullmatch(exp_sha)
        ):
            raise CaptureRunError(f"{manifest_path}: invalid size or sha256 for {rel!r}")
        resolved = _validate_rel_path(base, rel)
        if not resolved.is_file():
            raise CaptureRunError(f"{base}: manifest-declared file is missing: {rel}")
        actual_bytes, actual_sha = sha256_file(resolved)
        if actual_bytes != exp_bytes or actual_sha != exp_sha:
            raise CaptureRunError(
                f"{base}: digest/size mismatch for {rel}: expected {exp_bytes}B/{exp_sha[:12]}, "
                f"got {actual_bytes}B/{actual_sha[:12]}"
            )
        verified_files[rel] = {"path": resolved, "bytes": actual_bytes, "sha256": actual_sha, "kind": info.get("kind")}

    verified_frames = []
    seen_frame_nums = set()
    for entry in frames:
        if not isinstance(entry, dict):
            raise CaptureRunError(f"{manifest_path}: frame entry must be an object")
        fnum = entry.get("frame")
        if isinstance(fnum, bool) or not isinstance(fnum, int):
            raise CaptureRunError(f"{manifest_path}: invalid frame number {fnum!r}")
        if fnum in seen_frame_nums:
            raise CaptureRunError(f"{manifest_path}: duplicate frame {fnum}")
        seen_frame_nums.add(fnum)
        replay_rel = entry.get("replay_json")
        if replay_rel not in verified_files:
            raise CaptureRunError(f"{manifest_path}: frame {fnum} replay_json {replay_rel!r} not in manifest files")
        raw_rels = entry.get("raw_files")
        if not isinstance(raw_rels, list):
            raise CaptureRunError(f"{manifest_path}: frame {fnum} raw_files must be a list")
        diagnostic = bool(entry.get("diagnostic"))
        if not diagnostic and not raw_rels:
            raise CaptureRunError(f"{manifest_path}: frame {fnum} lists no raw files")
        for rrel in raw_rels:
            if rrel not in verified_files:
                raise CaptureRunError(f"{manifest_path}: frame {fnum} raw file {rrel!r} not in manifest files")
        prev_of = entry.get("previous_of")
        if prev_of is not None and (isinstance(prev_of, bool) or not isinstance(prev_of, int)):
            raise CaptureRunError(f"{manifest_path}: frame {fnum} invalid previous_of {prev_of!r}")
        is_prev_name = Path(replay_rel).name.endswith("_prev_replay.json")
        if is_prev_name and prev_of is None:
            raise CaptureRunError(f"{manifest_path}: previous replay file {replay_rel!r} is missing previous_of")
        if prev_of is not None and not is_prev_name:
            raise CaptureRunError(
                f"{manifest_path}: frame {fnum} declares previous_of={prev_of} on non-previous replay file {replay_rel!r}"
            )
        verified_frames.append({
            "frame": fnum,
            "segment": entry.get("segment"),
            "replay_rel": replay_rel,
            "replay_path": verified_files[replay_rel]["path"],
            "raw_rels": list(raw_rels),
            "raw_evidence": {
                Path(rrel).name: {"bytes": verified_files[rrel]["bytes"], "sha256": verified_files[rrel]["sha256"]}
                for rrel in raw_rels
            },
            "diagnostic": diagnostic,
            "warmup_of": entry.get("warmup_of"),
            "previous_of": prev_of,
            "segment_first": bool(entry.get("segment_first")),
        })

    by_frame = {vf["frame"]: vf for vf in verified_frames}
    seen_prev_targets = set()
    for vf in verified_frames:
        prev_of = vf["previous_of"]
        if prev_of is None:
            continue
        fnum = vf["frame"]
        if prev_of != fnum + 1:
            raise CaptureRunError(
                f"{manifest_path}: frame {fnum} previous_of={prev_of} is not adjacent (expected {fnum + 1})"
            )
        target = by_frame.get(prev_of)
        if target is None:
            raise CaptureRunError(
                f"{manifest_path}: frame {fnum} references missing previous_of target frame {prev_of}"
            )
        if target["previous_of"] is not None or target["diagnostic"] or target["warmup_of"] is not None:
            raise CaptureRunError(
                f"{manifest_path}: frame {fnum} previous_of target frame {prev_of} is not a primary capture frame"
            )
        if not vf["segment"] or target["segment"] != vf["segment"]:
            raise CaptureRunError(
                f"{manifest_path}: frame {fnum} (segment={vf['segment']!r}) previous_of={prev_of} "
                f"is in different segment {target['segment']!r}"
            )
        if prev_of in seen_prev_targets:
            raise CaptureRunError(f"{manifest_path}: multiple frames declare previous_of={prev_of}")
        seen_prev_targets.add(prev_of)

    clock_rel = manifest.get("clock")
    clock_path = None
    if clock_rel is not None:
        if clock_rel not in verified_files:
            raise CaptureRunError(f"{manifest_path}: clock {clock_rel!r} not in manifest files")
        clock_path = verified_files[clock_rel]["path"]

    if report is not None:
        if not isinstance(report, dict):
            raise CaptureRunError(f"{base}/report.json: expected JSON object")
        if report.get("run_id") != run_id:
            raise CaptureRunError(
                f"{base}/report.json: missing or mismatched run_id {report.get('run_id')!r} (expected {run_id!r})"
            )
        if report.get("capture_run") != OWNERSHIP_FILE or report.get("capture_manifest") != MANIFEST_FILE:
            raise CaptureRunError(f"{base}/report.json: missing or mismatched capture_run/capture_manifest markers")
        rep_pkg = report.get("package", report.get("pkg"))
        if rep_pkg != owner.get("package"):
            raise CaptureRunError(
                f"{base}/report.json: package {rep_pkg!r} differs from owner {owner.get('package')!r}"
            )
        expected_rf = {
            rel: {"bytes": info["bytes"], "sha256": info["sha256"]}
            for rel, info in verified_files.items()
        }
        if report.get("run_files") != expected_rf:
            raise CaptureRunError(f"{base}/report.json: missing or mismatched run_files vs {MANIFEST_FILE}")
        manifest_prev_of = {
            vf["frame"]: (vf["previous_of"], vf["segment"], bool(vf["segment_first"]))
            for vf in verified_frames
            if vf["previous_of"] is not None
        }
        batch_doc = report.get("batch") if isinstance(report.get("batch"), dict) else None
        if batch_doc is not None and batch_doc.get("segment_pairs"):
            expected_prev_of = {}
            for fr in batch_doc.get("frames") or ():
                if not isinstance(fr, dict) or fr.get("broken") or fr.get("previous") is None or fr.get("frame") is None:
                    continue
                try:
                    prev_num = int(fr["previous"])
                    main_num = int(fr["frame"])
                except (TypeError, ValueError) as exc:
                    raise CaptureRunError(f"{base}/report.json: invalid pair frame numbers in {fr!r}") from exc
                expected_prev_of[prev_num] = (main_num, fr.get("label"), bool(fr.get("previous_is_segment_first")))
            if manifest_prev_of != expected_prev_of:
                raise CaptureRunError(
                    f"{manifest_path}: previous_of pairs {manifest_prev_of} differ from report.json {expected_prev_of}"
                )
        elif manifest_prev_of:
            raise CaptureRunError(
                f"{manifest_path}: declares previous_of pairs {manifest_prev_of} but report.json has no segment_pairs"
            )
        if isinstance(owner_meta, dict):
            if "scene" in owner_meta:
                rep_scene = report.get("scene") if "scene" in report else (report.get("batch") or {}).get("scene")
                if rep_scene != owner_meta["scene"]:
                    raise CaptureRunError(
                        f"{base}/report.json: scene {rep_scene!r} differs from capture metadata {owner_meta['scene']!r}"
                    )
            if "heights" in owner_meta:
                rep_heights = _normalize_heights(report.get("height_tiers") or report.get("heights"))
                if rep_heights != _normalize_heights(owner_meta["heights"]):
                    raise CaptureRunError(
                        f"{base}/report.json: heights {rep_heights!r} differs from capture metadata {owner_meta['heights']!r}"
                    )
            if "atts" in owner_meta and str(report.get("atts", "")) != str(owner_meta["atts"]):
                raise CaptureRunError(
                    f"{base}/report.json: atts {report.get('atts')!r} differs from capture metadata {owner_meta['atts']!r}"
                )
            if "so_sha256" in owner_meta and owner_meta["so_sha256"] is not None:
                if report.get("so_sha256") != owner_meta["so_sha256"]:
                    raise CaptureRunError(
                        f"{base}/report.json: so_sha256 {report.get('so_sha256')!r} differs from capture metadata {owner_meta['so_sha256']!r}"
                    )
            if isinstance(owner_meta.get("effective_props"), dict) and isinstance(report.get("props"), dict):
                rep_props = report["props"]
                for k, v in owner_meta["effective_props"].items():
                    if rep_props.get(k) != v:
                        raise CaptureRunError(
                            f"{base}/report.json: prop {k}={rep_props.get(k)!r} differs from capture metadata {v!r}"
                        )
            if "ui" in owner_meta:
                rep_ui = (
                    bool(report.get("ui"))
                    if "ui" in report
                    else ("ui" in (report.get("attachment_roles") or {}).values())
                )
                if rep_ui != bool(owner_meta["ui"]):
                    raise CaptureRunError(
                        f"{base}/report.json: ui {report.get('ui')!r} differs from capture metadata {owner_meta['ui']!r}"
                    )
            if "sig" in owner_meta and report.get("pass_signature", report.get("sig")) != owner_meta["sig"]:
                raise CaptureRunError(
                    f"{base}/report.json: sig {report.get('pass_signature', report.get('sig'))!r} differs from capture metadata {owner_meta['sig']!r}"
                )

    return {
        "run_id": run_id,
        "owner": owner,
        "manifest": manifest,
        "files": verified_files,
        "frames": verified_frames,
        "clock_rel": clock_rel,
        "clock_path": clock_path,
    }
