#!/usr/bin/env python3
"""spatial_proximity_fence.py — Cross-dataset 3D camera spatial proximity fence (G-RT6).

Deterministic pre-registration and catalog-audit fence that catches same-location or
adjacent-zone cross-dataset collisions even when 2D pixel deduplication reads 0%
(e.g. opposite-shore viewpoints or day/night recaptures at the same camera spot):

  - Strict per-game isolation with canonical game_id normalization (never compares across games).
  - Automatic coordinate unit normalization (UE4/UE5 cm -> m vs Unity m, or explicit
    ``camera_meta.meters_per_unit`` / ``camera_meta.coord_units``) and deterministic
    up-axis detection from validated orthonormal ``camera_view`` matrices (Y-up vs Z-up).
  - Validated ``camera_view`` fallback (``-R^T t``) when ``camera_pos`` is absent.
  - Joint 3D-distance and vertical-elevation pair/segment bounds protecting multi-story
    vertical layering (e.g. upper plaza vs lower street separated by >= 12 m vertically)
    and indoor local-origin protection (distinct indoor levels sharing ``(0, 0, 0)``).
  - Illumination-invariant 32x18 3x3 Sobel zero-mean magnitude & signed gradient descriptors
    plus 32-bin HSV histograms so floating-origin engines catch day/night same-spot
    recaptures without cross-region false positives.

Works on both unpacked compact directories and ``.tar`` / ``.tar.gz`` archives.
"""

import argparse
import hashlib
import io
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import delivery_audit as da  # noqa: E402

SPATIAL_INDEX_SCHEMA = "hgamey.spatial_proximity_index.v1"
SPATIAL_HSV_DIM = 32
SPATIAL_SOBEL_Z_DIM = 30 * 16
SPATIAL_GRAD_DIM = 2 * 30 * 16

# Canonical game aliases -> normalized short game key
GAME_ID_ALIASES = {
    "gi": "gi",
    "genshin": "gi",
    "yuanshen": "gi",
    "com.mihoyo.yuanshen": "gi",
    "com.mihoyo.genshinimpact": "gi",
    "roco": "roco",
    "nrc": "roco",
    "com.tencent.nrc": "roco",
    "yh": "yh",
    "nte": "yh",
    "com.hottagames.yh": "yh",
    "com.hottagames.yh.laohu": "yh",
}
KNOWN_GAME_PREFIXES = ("gi", "yh", "roco", "ww", "zzz", "hsr", "naraka")
FLOATING_ORIGIN_GAMES = frozenset({"gi", "roco"})
UE_CM_GAMES = frozenset({"roco"})

ARCHIVE_SUFFIX_RE = re.compile(r"(\.tar\.gz|\.tgz|\.tar)$", re.I)
INDOOR_HINT_RE = re.compile(
    r"(^|[-_/ ])(indoor|interior|tavern|library|bookstore|mart|atrium|cabin|room|lobby|hall|shop|cafe)([-_/ ]|$)",
    re.I,
)
OUTDOOR_OVERRIDE_RE = re.compile(
    r"(^|[-_/ ])(plaza|courtyard|street|square|cliff|coast|beach|harbor|pier|lake|gorge|canyon|ridge|forest|trail|vista|valley|hill|mountain)([-_/ ]|$)",
    re.I,
)

# Default calibrated thresholds (unrounded float64 comparisons everywhere)
DEFAULT_MAX_VISUAL_SAMPLES = 24
DEFAULT_MIN_SEG_FRAMES = 3

# Global-world engine defaults (meters)
DEFAULT_GLOBAL_HARD_MIN_DIST_M = 5.0
DEFAULT_GLOBAL_HARD_SEG_DIST_M = 8.0
DEFAULT_GLOBAL_HARD_MAX_VERT_M = 8.0
DEFAULT_GLOBAL_ZONE_MIN_DIST_M = 20.0
DEFAULT_GLOBAL_ZONE_SEG_DIST_M = 20.0
DEFAULT_GLOBAL_ZONE_MAX_VERT_M = 12.0
DEFAULT_GLOBAL_ZONE_HSV_P90 = 0.95
DEFAULT_GLOBAL_ZONE_SOBEL_Z_P90 = 0.40
DEFAULT_GLOBAL_WARN_MIN_DIST_M = 25.0

# Indoor / local-instance corroboration thresholds
DEFAULT_INDOOR_HSV_P90 = 0.85
DEFAULT_INDOOR_SOBEL_Z_P90 = 0.38
DEFAULT_INDOOR_GRAD_P90 = 0.25

# Floating-origin engine defaults (meters; requires visual/structural corroboration)
DEFAULT_FLOATING_MIN_DIST_M = 0.50
DEFAULT_FLOATING_SEG_DIST_M = 1.00
DEFAULT_FLOATING_SEG_VERT_M = 0.80
DEFAULT_FLOATING_SOBEL_Z_P90 = 0.38
DEFAULT_FLOATING_GRAD_P90 = 0.25
DEFAULT_FLOATING_ZONE_MIN_DIST_M = 20.0
DEFAULT_FLOATING_ZONE_SEG_DIST_M = 20.0
DEFAULT_FLOATING_ZONE_MAX_VERT_M = 8.0
DEFAULT_FLOATING_ZONE_HSV_P90 = 0.95
DEFAULT_FLOATING_ZONE_SOBEL_Z_P90 = 0.40
DEFAULT_FLOATING_ZONE_GRAD_P90 = 0.25


class SpatialFenceError(Exception):
    """Raised when input datasets or index files cannot be read or validated."""


def strip_archive_suffix(name):
    """Strip recognized archive extensions (.tar.gz, .tgz, .tar) from a dataset name."""
    s = str(name or "").strip()
    if not s:
        return ""
    return ARCHIVE_SUFFIX_RE.sub("", s)


def _is_finite_number(v):
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(float(v))
    except (OverflowError, ValueError):
        return False


def parse_valid_rigid_view_matrix(cv):
    """Parse and validate a finite rigid row-major 4x4 camera_view matrix (flat-16 or 4x4).

    Requires bottom row ``[0, 0, 0, 1]`` within ``1e-3`` and orthonormal upper-left 3x3 rotation
    (``||R^T R - I||_max < 1e-2`` and ``||det(R)| - 1| < 1e-2``), rejecting sheared/singular inputs.
    """
    V = None
    if isinstance(cv, (list, tuple)) and len(cv) == 16:
        if all(_is_finite_number(v) for v in cv):
            V = np.asarray(cv, dtype=np.float64).reshape(4, 4)
    elif (
        isinstance(cv, (list, tuple))
        and len(cv) == 4
        and all(isinstance(row, (list, tuple)) and len(row) == 4 for row in cv)
    ):
        flat = [v for row in cv for v in row]
        if all(_is_finite_number(v) for v in flat):
            V = np.asarray(flat, dtype=np.float64).reshape(4, 4)
    if V is None:
        return None
    if float(np.max(np.abs(V[3, :] - np.array([0.0, 0.0, 0.0, 1.0])))) >= 1e-3:
        return None
    R = V[:3, :3]
    ortho_err = float(np.max(np.abs(R.T @ R - np.eye(3, dtype=np.float64))))
    if ortho_err >= 1e-2:
        return None
    det_r = float(np.linalg.det(R))
    if not math.isfinite(det_r) or abs(abs(det_r) - 1.0) >= 1e-2:
        return None
    return V


def extract_camera_pos(meta):
    """Extract finite 3D camera world position from ``camera_pos``, falling back to validated ``camera_view`` (``-R^T t``)."""
    if not isinstance(meta, dict):
        return None
    cp = meta.get("camera_pos")
    if isinstance(cp, (list, tuple)) and len(cp) == 3 and all(_is_finite_number(v) for v in cp):
        return [float(cp[0]), float(cp[1]), float(cp[2])]
    V = parse_valid_rigid_view_matrix(meta.get("camera_view"))
    if V is not None:
        pos = -(V[:3, :3].T @ V[:3, 3])
        if np.all(np.isfinite(pos)):
            return [float(pos[0]), float(pos[1]), float(pos[2])]
    return None


def normalize_game_id(raw):
    """Canonicalize package names and short prefixes to a stable lowercase game key."""
    s = strip_archive_suffix(raw).lower()
    if not s:
        return ""
    if s in GAME_ID_ALIASES:
        return GAME_ID_ALIASES[s]
    for prefix in ("com.mihoyo.yuanshen", "com.mihoyo.genshin"):
        if s.startswith(prefix):
            return "gi"
    if s.startswith("com.tencent.nrc"):
        return "roco"
    if s.startswith("com.hottagames.yh"):
        return "yh"
    return s


def infer_game_id(dataset_id, frames):
    """Infer canonical game_id from frame metadata first, then dataset_id prefix."""
    for f in frames:
        m = f.get("meta") or {}
        for k in ("game_id", "game"):
            v = m.get(k)
            if isinstance(v, str) and v.strip():
                return normalize_game_id(v)
    low = strip_archive_suffix(dataset_id).lower()
    tok = re.split(r"[-_./]", low)[0] if low else ""
    if tok in KNOWN_GAME_PREFIXES:
        return normalize_game_id(tok)
    return ""


def infer_coord_mode(game_id, frames):
    """Determine coordinate space mode: 'global_world', 'floating_origin', or 'local_instance'."""
    for f in frames:
        m = f.get("meta") or {}
        for cm in (m.get("coord_mode"), (m.get("camera_meta") or {}).get("coord_mode")):
            if isinstance(cm, str) and cm.strip().lower() in ("floating_origin", "global_world", "local_instance"):
                return cm.strip().lower()
        if (m.get("camera_meta") or {}).get("local_instance") is True or m.get("local_instance") is True:
            return "local_instance"
    gid = normalize_game_id(game_id)
    if gid in FLOATING_ORIGIN_GAMES:
        return "floating_origin"
    for f in frames:
        m = f.get("meta") or {}
        cm = m.get("camera_meta") or {}
        if (m.get("camera_relative") is True or cm.get("camera_relative") is True) and not m.get("global_world_origin"):
            return "floating_origin"
    return "global_world"


def infer_meters_per_unit(game_id, frames, *, override=None):
    """Determine meters-per-world-unit conversion factor (e.g. 0.01 for UE4/UE5 cm, 1.0 for meters)."""
    if override is not None:
        if isinstance(override, bool) or not _is_finite_number(override) or float(override) <= 0.0:
            raise SpatialFenceError(f"meters_per_unit 必须为正有限数，收到: {override!r}")
        return float(override)
    unit_map = {"m": 1.0, "meter": 1.0, "meters": 1.0, "cm": 0.01, "centimeter": 0.01, "centimeters": 0.01, "mm": 0.001}
    for f in frames:
        m = f.get("meta") or {}
        cm = m.get("camera_meta") or {}
        for holder in (cm, m):
            mpu = holder.get("meters_per_unit")
            if _is_finite_number(mpu) and float(mpu) > 0.0:
                return float(mpu)
            cu = holder.get("coord_units") or holder.get("world_units")
            if isinstance(cu, str) and cu.strip().lower() in unit_map:
                return unit_map[cu.strip().lower()]
        mm = str(cm.get("match_mode") or "").strip().lower()
        if mm.startswith(("ue4", "ue5")):
            return 0.01
    if normalize_game_id(game_id) in UE_CM_GAMES:
        return 0.01
    return 1.0


def infer_up_axis(game_id, frames, *, meters_per_unit=1.0):
    """Detect world vertical up-axis index (1=Y-up, 2=Z-up) from validated orthonormal camera_view row 1."""
    up_votes = []
    for f in frames[:16]:
        m = f.get("meta") or {}
        cm = m.get("camera_meta") or {}
        ua = cm.get("up_axis") if isinstance(cm, dict) else None
        if isinstance(ua, str) and ua.strip().lower() in ("x", "y", "z"):
            return {"x": 0, "y": 1, "z": 2}[ua.strip().lower()]
        if isinstance(ua, int) and not isinstance(ua, bool) and ua in (0, 1, 2):
            return int(ua)
        V = parse_valid_rigid_view_matrix(m.get("camera_view"))
        if V is not None:
            row1 = np.abs(V[1, :3])
            nrm = float(np.linalg.norm(row1))
            if nrm > 1e-6:
                up_votes.append(row1 / nrm)
    if up_votes:
        mean_up = np.mean(up_votes, axis=0)
        axis = int(np.argmax(mean_up))
        if axis in (1, 2):
            return axis
    if normalize_game_id(game_id) in UE_CM_GAMES or meters_per_unit < 0.1:
        return 2
    return 1


def infer_is_indoor(dataset_id, frames):
    """Detect whether a dataset represents an enclosed indoor level/instance."""
    for f in frames:
        m = f.get("meta") or {}
        for k in ("is_indoor", "indoor"):
            if isinstance(m.get(k), bool):
                return bool(m[k])
        tags = m.get("tags")
        if isinstance(tags, (list, tuple)):
            low_tags = {str(t).strip().lower() for t in tags}
            if low_tags & {"indoor", "interior"}:
                return True
            if low_tags & {"outdoor", "exterior", "open_world"}:
                return False
    texts = [strip_archive_suffix(dataset_id)]
    for f in frames[:8]:
        sc = (f.get("meta") or {}).get("scene")
        if isinstance(sc, str) and sc.strip():
            texts.append(sc.strip())
    joined = " ".join(t for t in texts if t)
    if OUTDOOR_OVERRIDE_RE.search(joined):
        return False
    if INDOOR_HINT_RE.search(joined):
        return True
    if re.search(r"(^|[-_/ ])cathedral([-_/ ]|$)", joined, re.I):
        return True
    return False


def _order_frames(frames):
    return sorted(
        frames,
        key=lambda f: (
            str((f.get("meta") or {}).get("segment") or ""),
            str((f.get("meta") or {}).get("job") or ""),
            int((f.get("meta") or {}).get("frame", -1))
            if isinstance((f.get("meta") or {}).get("frame"), int)
            else -1,
            str(f.get("name") or ""),
        ),
    )


def _sample_indices(n, k):
    if n <= 0 or k <= 0:
        return []
    if n <= k:
        return list(range(n))
    if k == 1:
        return [n // 2]
    return sorted(set(int(round(i * (n - 1) / float(k - 1))) for i in range(k)))


def _pick_smallest_tonemapped_rel(meta):
    tiers = meta.get("tiers") or {}
    cands = []
    for tkey, tdict in tiers.items():
        if not isinstance(tdict, dict) or "tonemapped" not in tdict:
            continue
        tm = tdict["tonemapped"]
        if not isinstance(tm, dict) or not tm.get("file"):
            continue
        rel = PurePosixPath(str(tm["file"])).as_posix()
        if not rel.lower().endswith(".png"):
            continue
        sz = tm.get("size")
        area = int(sz[0]) * int(sz[1]) if isinstance(sz, list) and len(sz) == 2 else 0
        if area <= 0 and "x" in str(tkey):
            try:
                tw, th = str(tkey).split("x", 1)
                area = int(tw) * int(th)
            except Exception:
                area = 0
        cands.append((area if area > 0 else 10**12, str(tkey), rel))
    if not cands:
        return None
    cands.sort(key=lambda x: (x[0], x[1]))
    return cands[0][2]


def _load_rgb_pil(frame_rec):
    rel = _pick_smallest_tonemapped_rel(frame_rec.get("meta") or {})
    if not rel:
        return None
    try:
        raw = da._read_member_bytes(frame_rec["source"], rel)
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            if im.mode in ("RGBA", "LA", "PA"):
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
                return Image.alpha_composite(bg, rgba).convert("RGB")
            return im.convert("RGB")
    except Exception:
        return None


def compute_frame_spatial_visual_descriptors(rgb_pil):
    """Compute compact illumination-invariant descriptors from a PIL RGB image:
    - ``hsv``: 32-dim L2-normalized HSV histogram (16 H + 8 S + 8 V), quantized ints in [0, 1000]
    - ``sobel_z``: 480-dim (32x18 -> 30x16) zero-mean unit-norm 3x3 Sobel magnitude, quantized ints in [-1000, 1000]
    - ``grad``: 960-dim (2 x 30x16) unit-norm signed 3x3 Sobel luminance gradient (gx, gy), quantized ints in [-1000, 1000]
    """
    im64 = rgb_pil.resize((64, 36), Image.Resampling.BILINEAR)
    hsv = np.asarray(im64.convert("HSV"), dtype=np.uint8)
    h_h = np.histogram(hsv[..., 0], bins=16, range=(0, 256))[0].astype(np.float64)
    s_h = np.histogram(hsv[..., 1], bins=8, range=(0, 256))[0].astype(np.float64)
    v_h = np.histogram(hsv[..., 2], bins=8, range=(0, 256))[0].astype(np.float64)
    hv = np.concatenate([
        h_h / max(float(h_h.sum()), 1e-9),
        s_h / max(float(s_h.sum()), 1e-9),
        v_h / max(float(v_h.sum()), 1e-9),
    ])
    hv_norm = float(np.linalg.norm(hv))
    hv_q = np.rint((hv / max(hv_norm, 1e-9)) * 1000.0).astype(int).tolist()

    im32 = rgb_pil.resize((32, 18), Image.Resampling.BILINEAR)
    arr = np.asarray(im32, dtype=np.float32) / 255.0
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    lum_std = float(lum.std())
    if lum_std < 1e-4:
        # Constant/flat frame: no usable spatial edges
        zero_sob = [0] * (30 * 16)
        zero_grad = [0] * (2 * 30 * 16)
        return hv_q, zero_sob, zero_grad

    lz = (lum - float(lum.mean())) / (lum_std + 1e-4)
    # True 3x3 Sobel operators (with orthogonal [1, 2, 1] smoothing)
    gx = (
        -lz[:-2, :-2] + lz[:-2, 2:]
        - 2.0 * lz[1:-1, :-2] + 2.0 * lz[1:-1, 2:]
        - lz[2:, :-2] + lz[2:, 2:]
    )
    gy = (
        -lz[:-2, :-2] - 2.0 * lz[:-2, 1:-1] - lz[:-2, 2:]
        + lz[2:, :-2] + 2.0 * lz[2:, 1:-1] + lz[2:, 2:]
    )
    gm = np.hypot(gx, gy).reshape(-1)
    gm = gm - float(gm.mean())
    gm_norm = float(np.linalg.norm(gm))
    sob_q = np.rint((gm / max(gm_norm, 1e-6)) * 1000.0).astype(int).tolist()

    gv = np.concatenate([gx.reshape(-1), gy.reshape(-1)])
    gv_norm = float(np.linalg.norm(gv))
    grad_q = np.rint((gv / max(gv_norm, 1e-6)) * 1000.0).astype(int).tolist()
    return hv_q, sob_q, grad_q


def extract_spatial_visual_bundle(frames, *, max_visual_samples=DEFAULT_MAX_VISUAL_SAMPLES):
    """Extract HSV, zero-mean 3x3 Sobel, and signed gradient descriptor lists on evenly sampled frames."""
    ordered = _order_frames(frames)
    idxs = _sample_indices(len(ordered), max_visual_samples)
    hsv_list, sob_list, grad_list = [], [], []
    for i in idxs:
        im = _load_rgb_pil(ordered[i])
        if im is None:
            continue
        hv_q, sob_q, grad_q = compute_frame_spatial_visual_descriptors(im)
        hsv_list.append(hv_q)
        sob_list.append(sob_q)
        grad_list.append(grad_q)
    return hsv_list, sob_list, grad_list


def compute_spatial_digest(ordered_frames, cam_positions):
    """Shared deterministic digest across spatial_proximity_fence and adversarial_audit (G-RT6).

    Independent of visual descriptor payloads so self-exclusion works seamlessly across
    both standalone spatial indexes and G-RT6 catalog indexes.
    """
    tier_digests = []
    for f in ordered_frames:
        tmap = (f.get("meta") or {}).get("tiers") or {}
        f_digs = []
        for tkey in sorted(tmap):
            for chkey in sorted(tmap[tkey]):
                it = tmap[tkey][chkey]
                f_digs.append([tkey, chkey, it.get("sha256") or it.get("bytes") or it.get("file")])
        tier_digests.append([f["name"], f_digs])
    payload = json.dumps(
        {
            "frame_count": len(ordered_frames),
            "frame_names": [f["name"] for f in ordered_frames],
            "tier_digests": tier_digests,
            "camera_positions": [[round(float(v), 6) for v in p] for p in cam_positions[:32]],
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def extract_spatial_signature(
    frames,
    dataset_id,
    *,
    max_visual_samples=DEFAULT_MAX_VISUAL_SAMPLES,
    meters_per_unit_override=None,
    include_visual_descriptors=True,
):
    """Extract a complete 3D spatial proximity + illumination-invariant structural signature."""
    ordered = _order_frames(frames)
    clean_id = strip_archive_suffix(dataset_id) or str(dataset_id)
    game_id = infer_game_id(clean_id, ordered)
    coord_mode = infer_coord_mode(game_id, ordered)
    meters_per_unit = infer_meters_per_unit(game_id, ordered, override=meters_per_unit_override)
    up_axis = infer_up_axis(game_id, ordered, meters_per_unit=meters_per_unit)
    is_indoor = infer_is_indoor(clean_id, ordered)

    cam_positions = []
    cam_segments = []
    for f in ordered:
        m = f.get("meta") or {}
        cp = extract_camera_pos(m)
        if cp is not None:
            cam_positions.append(cp)
            cam_segments.append(str(m.get("segment") or ""))

    if include_visual_descriptors:
        hsv_list, sob_list, grad_list = extract_spatial_visual_bundle(
            ordered, max_visual_samples=max_visual_samples
        )
    else:
        hsv_list, sob_list, grad_list = [], [], []

    spatial_digest = compute_spatial_digest(ordered, cam_positions)
    return {
        "dataset_id": str(dataset_id),
        "artifact_digest": spatial_digest,
        "spatial_digest": spatial_digest,
        "game_id": game_id,
        "coord_mode": coord_mode,
        "meters_per_unit": meters_per_unit,
        "up_axis": up_axis,
        "is_indoor": is_indoor,
        "frame_count": len(ordered),
        "camera_positions": cam_positions,
        "camera_segments": cam_segments,
        "hsv_descriptors": hsv_list,
        "sobel_z_descriptors": sob_list,
        "grad_descriptors": grad_list,
    }


def _unit_rows(arr_list, expected_dim=None):
    if not isinstance(arr_list, list) or not arr_list:
        return None
    try:
        arr = np.asarray(arr_list, dtype=np.float64)
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape[0] == 0:
        return None
    if expected_dim is not None and arr.shape[1] != expected_dim:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-9
    if not np.any(valid):
        return None
    return arr[valid] / norms[valid]


def _symmetric_cosine_stats(mat_a, mat_b):
    """Bidirectional symmetric (max, p90) cosine similarity across two unit-norm descriptor sets."""
    if mat_a is None or mat_b is None or mat_a.shape[1] != mat_b.shape[1]:
        return None, None
    sim = mat_a @ mat_b.T
    s_max = float(sim.max())
    p90_ab = float(np.percentile(sim.max(axis=1), 90))
    p90_ba = float(np.percentile(sim.max(axis=0), 90))
    return s_max, max(p90_ab, p90_ba)


def _extract_poses_m(sig):
    raw_pos = sig.get("camera_positions")
    if not isinstance(raw_pos, list) or not raw_pos:
        return None, [], 1.0, 1
    pts = []
    segs_in = sig.get("camera_segments") if isinstance(sig.get("camera_segments"), list) else []
    segs = []
    for i, p in enumerate(raw_pos):
        if isinstance(p, (list, tuple)) and len(p) == 3 and all(_is_finite_number(v) for v in p):
            pts.append([float(p[0]), float(p[1]), float(p[2])])
            segs.append(str(segs_in[i]) if i < len(segs_in) else "")
    if not pts:
        return None, [], 1.0, 1
    gid = normalize_game_id(sig.get("game_id"))
    mpu = sig.get("meters_per_unit")
    if not (_is_finite_number(mpu) and float(mpu) > 0.0):
        mpu = 0.01 if gid in UE_CM_GAMES else 1.0
    else:
        mpu = float(mpu)
    ua = sig.get("up_axis")
    if not (isinstance(ua, int) and not isinstance(ua, bool) and ua in (0, 1, 2)):
        ua = 2 if (gid in UE_CM_GAMES or mpu < 0.1) else 1
    return np.asarray(pts, dtype=np.float64) * mpu, segs, mpu, int(ua)


def validate_spatial_index_entry(entry, entry_idx=0):
    """Fail-closed validation of a spatial or G-RT6 catalog index entry.

    Allows valid posed entries, valid pose-less catalog entries (explicit ``camera_positions: []``
    with valid ``frame_count > 0`` + digest), and valid legacy G-RT6 entries (with ``visual_descriptors``
    or ``semantic_embeddings``). Rejects ``null``, ``{}``, missing ``dataset_id``, malformed
    ``camera_positions``, or empty stub entries.
    """
    if not isinstance(entry, dict):
        return False, f"entry[{entry_idx}] is not a JSON object"
    did = entry.get("dataset_id")
    if not isinstance(did, str) or not did.strip():
        return False, f"entry[{entry_idx}] missing non-empty dataset_id"
    has_cam_key = "camera_positions" in entry
    cam_pos = entry.get("camera_positions")
    if has_cam_key:
        if not isinstance(cam_pos, list):
            return False, f"entry[{entry_idx}] ({did}) has non-list camera_positions"
        for pi, p in enumerate(cam_pos):
            if not (isinstance(p, (list, tuple)) and len(p) == 3 and all(_is_finite_number(v) for v in p)):
                return False, f"entry[{entry_idx}] ({did}) has invalid camera_positions[{pi}]"
    mpu = entry.get("meters_per_unit")
    if mpu is not None and (not _is_finite_number(mpu) or float(mpu) <= 0.0):
        return False, f"entry[{entry_idx}] ({did}) has invalid meters_per_unit={mpu!r}"
    ua = entry.get("up_axis")
    if ua is not None and (isinstance(ua, bool) or not isinstance(ua, int) or ua not in (0, 1, 2)):
        return False, f"entry[{entry_idx}] ({did}) has invalid up_axis={ua!r}"

    has_poses = isinstance(cam_pos, list) and len(cam_pos) > 0
    vis = entry.get("visual_descriptors")
    has_vis = False
    if vis is not None:
        if not isinstance(vis, list):
            return False, f"entry[{entry_idx}] ({did}) has non-list visual_descriptors"
        if len(vis) > 0:
            first_len = None
            for ri, row in enumerate(vis):
                if not isinstance(row, list) or len(row) < 3 or not all(_is_finite_number(v) for v in row):
                    return False, f"entry[{entry_idx}] ({did}) has invalid visual_descriptors[{ri}]"
                if first_len is None:
                    first_len = len(row)
                elif len(row) != first_len:
                    return False, f"entry[{entry_idx}] ({did}) has ragged visual_descriptors width"
            dshape = entry.get("descriptor_shape")
            if (
                isinstance(dshape, list)
                and len(dshape) == 3
                and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in dshape)
            ):
                exp_dim = dshape[0] * dshape[1] * dshape[2]
            else:
                exp_dim = 9 * 16 * 3
            if first_len != exp_dim:
                return False, f"entry[{entry_idx}] ({did}) visual_descriptors width {first_len} != {exp_dim}"
            has_vis = True

    sem = entry.get("semantic_embeddings")
    has_sem = False
    if sem is not None:
        if not isinstance(sem, list):
            return False, f"entry[{entry_idx}] ({did}) has non-list semantic_embeddings"
        if len(sem) > 0:
            first_len = None
            for ri, row in enumerate(sem):
                if not isinstance(row, list) or len(row) == 0 or not all(_is_finite_number(v) for v in row):
                    return False, f"entry[{entry_idx}] ({did}) has invalid semantic_embeddings[{ri}]"
                if first_len is None:
                    first_len = len(row)
                elif len(row) != first_len:
                    return False, f"entry[{entry_idx}] ({did}) has ragged semantic_embeddings width"
            has_sem = True

    fc = entry.get("frame_count")
    has_valid_poseless = (
        has_cam_key
        and isinstance(cam_pos, list)
        and len(cam_pos) == 0
        and isinstance(fc, int)
        and not isinstance(fc, bool)
        and fc > 0
        and any(
            isinstance(entry.get(k), str) and len(entry[k].strip()) >= 16
            for k in ("spatial_digest", "artifact_digest")
        )
    )
    if not (has_poses or has_vis or has_sem or has_valid_poseless):
        return False, f"entry[{entry_idx}] ({did}) missing valid camera_positions or comparable signature"
    return True, None


def is_same_dataset_self(cand_sig, ref_sig):
    """Strict self-exclusion: require matching dataset_id (archive-suffix normalized) AND a valid digest."""
    cid = strip_archive_suffix(cand_sig.get("dataset_id"))
    rid = strip_archive_suffix(ref_sig.get("dataset_id"))
    if not cid or cid != rid:
        return False
    for key in ("spatial_digest", "artifact_digest"):
        cd = cand_sig.get(key)
        rd = ref_sig.get(key)
        if isinstance(cd, str) and len(cd.strip()) >= 16 and isinstance(rd, str) and cd == rd:
            return True
    return False


def compare_spatial_proximity(
    sig_a,
    sig_b,
    *,
    min_seg_frames=DEFAULT_MIN_SEG_FRAMES,
    global_hard_min_dist_m=DEFAULT_GLOBAL_HARD_MIN_DIST_M,
    global_hard_seg_dist_m=DEFAULT_GLOBAL_HARD_SEG_DIST_M,
    global_hard_max_vert_m=DEFAULT_GLOBAL_HARD_MAX_VERT_M,
    global_zone_min_dist_m=DEFAULT_GLOBAL_ZONE_MIN_DIST_M,
    global_zone_seg_dist_m=DEFAULT_GLOBAL_ZONE_SEG_DIST_M,
    global_zone_max_vert_m=DEFAULT_GLOBAL_ZONE_MAX_VERT_M,
    global_zone_hsv_p90=DEFAULT_GLOBAL_ZONE_HSV_P90,
    global_zone_sobel_z_p90=DEFAULT_GLOBAL_ZONE_SOBEL_Z_P90,
    global_warn_min_dist_m=DEFAULT_GLOBAL_WARN_MIN_DIST_M,
    indoor_hsv_p90=DEFAULT_INDOOR_HSV_P90,
    indoor_sobel_z_p90=DEFAULT_INDOOR_SOBEL_Z_P90,
    indoor_grad_p90=DEFAULT_INDOOR_GRAD_P90,
    floating_min_dist_m=DEFAULT_FLOATING_MIN_DIST_M,
    floating_seg_dist_m=DEFAULT_FLOATING_SEG_DIST_M,
    floating_seg_vert_m=DEFAULT_FLOATING_SEG_VERT_M,
    floating_sobel_z_p90=DEFAULT_FLOATING_SOBEL_Z_P90,
    floating_grad_p90=DEFAULT_FLOATING_GRAD_P90,
    floating_zone_min_dist_m=DEFAULT_FLOATING_ZONE_MIN_DIST_M,
    floating_zone_seg_dist_m=DEFAULT_FLOATING_ZONE_SEG_DIST_M,
    floating_zone_max_vert_m=DEFAULT_FLOATING_ZONE_MAX_VERT_M,
    floating_zone_hsv_p90=DEFAULT_FLOATING_ZONE_HSV_P90,
    floating_zone_sobel_z_p90=DEFAULT_FLOATING_ZONE_SOBEL_Z_P90,
    floating_zone_grad_p90=DEFAULT_FLOATING_ZONE_GRAD_P90,
    eff_visual_overlap=None,
):
    """Symmetric bidirectional 3D camera spatial proximity comparison between two signatures.

    Returns ``None`` when the two signatures belong to different games or either lacks 3D
    camera positions. Otherwise returns a report dict with ``status`` in
    ``{"PASS", "WARN", "FAIL"}`` and exact unrounded pair-coupled comparisons.
    """
    ga = normalize_game_id(sig_a.get("game_id"))
    gb = normalize_game_id(sig_b.get("game_id"))
    if ga and gb and ga != gb:
        return None  # Strict cross-game isolation

    pa, segs_a, mpu_a, up_a = _extract_poses_m(sig_a)
    pb, segs_b, mpu_b, up_b = _extract_poses_m(sig_b)
    if pa is None or pb is None:
        return None

    cm_a = str(sig_a.get("coord_mode") or ("floating_origin" if ga in FLOATING_ORIGIN_GAMES else "global_world")).lower()
    cm_b = str(sig_b.get("coord_mode") or ("floating_origin" if gb in FLOATING_ORIGIN_GAMES else "global_world")).lower()
    is_floating = (cm_a == "floating_origin") or (cm_b == "floating_origin")
    is_local = (cm_a == "local_instance") or (cm_b == "local_instance")
    both_indoor = bool(sig_a.get("is_indoor")) and bool(sig_b.get("is_indoor"))
    eff_mode = "floating_origin" if is_floating else ("local_instance" if is_local else "global_world")

    # Guard against mixed coordinate basis (e.g. Y-up vs Z-up): never subtract incompatible axes!
    if up_a != up_b:
        return {
            "status": "WARN",
            "game_id": ga or gb,
            "coord_mode": eff_mode,
            "both_indoor": both_indoor,
            "incompatible_up_axis": True,
            "meters_per_unit": [mpu_a, mpu_b],
            "up_axis": [up_a, up_b],
            "min_dist_3d_m": None,
            "median_dist_3d_m": None,
            "centroid_dist_3d_m": None,
            "min_vertical_delta_m": None,
            "qualifying_dist_3d_m": None,
            "qualifying_vertical_delta_m": None,
            "best_segment_dist_3d_m": None,
            "best_segment_vertical_delta_m": None,
            "best_segment_name": None,
            "best_segment_frames": 0,
            "hsv_max": None,
            "hsv_p90": None,
            "sobel_z_max": None,
            "sobel_z_p90": None,
            "grad_max": None,
            "grad_p90": None,
            "reasons": [],
            "warnings": [f"incompatible_up_axis: up_axis mismatch ({up_a} vs {up_b}); skipped raw 3D subtraction"],
        }

    d3 = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2)
    min_d3 = float(d3.min())
    min_a_to_b = d3.min(axis=1)
    min_b_to_a = d3.min(axis=0)
    med_d3 = min(float(np.median(min_a_to_b)), float(np.median(min_b_to_a)))
    cent_d3 = float(np.linalg.norm(pa.mean(axis=0) - pb.mean(axis=0)))

    d_up = np.abs(pa[:, up_a : up_a + 1] - pb[None, :, up_b])
    # Bind vertical delta strictly to the 3D-closest pair(s) (never mix height from distant unrelated frames!)
    min_vert = float(d_up[d3 <= (min_d3 + 1e-9)].min())

    # Symmetric per-segment statistics where every frame's vertical delta is evaluated at its own 3D nearest neighbor(s)
    seg_candidates = []
    for side_poses, side_segs, side_up, other_poses, other_up in (
        (pa, segs_a, up_a, pb, up_b),
        (pb, segs_b, up_b, pa, up_a),
    ):
        grouped = {}
        for idx_p, sname in enumerate(side_segs):
            grouped.setdefault(sname, []).append(idx_p)
        valid_groups = [(sn, idxs) for sn, idxs in grouped.items() if len(idxs) >= min_seg_frames]
        if not valid_groups:
            valid_groups = [("all", list(range(len(side_poses))))]
        for sn, idxs in valid_groups:
            sub = side_poses[idxs]
            sd = np.linalg.norm(sub[:, None, :] - other_poses[None, :, :], axis=2)
            su = np.abs(sub[:, side_up : side_up + 1] - other_poses[None, :, other_up])
            d_min_each = sd.min(axis=1)
            # Vertical delta strictly at each frame's 3D nearest neighbor(s)
            near_mask = sd <= (d_min_each[:, None] + 1e-9)
            v_at_near = np.where(near_mask, su, np.inf).min(axis=1)
            seg_med_3d = float(np.median(d_min_each))
            seg_med_vert = float(np.median(v_at_near))
            seg_candidates.append((seg_med_3d, seg_med_vert, sn or "default", len(idxs)))

    seg_candidates.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
    best_seg_d3, best_seg_vert, best_seg_name, best_seg_frames = seg_candidates[0]

    # Illumination-invariant structural & palette descriptors (bidirectional symmetric)
    hsv_max, hsv_p90 = _symmetric_cosine_stats(
        _unit_rows(sig_a.get("hsv_descriptors"), expected_dim=32),
        _unit_rows(sig_b.get("hsv_descriptors"), expected_dim=32),
    )
    sob_max, sob_p90 = _symmetric_cosine_stats(
        _unit_rows(sig_a.get("sobel_z_descriptors")),
        _unit_rows(sig_b.get("sobel_z_descriptors")),
    )
    grad_max, grad_p90 = _symmetric_cosine_stats(
        _unit_rows(sig_a.get("grad_descriptors")),
        _unit_rows(sig_b.get("grad_descriptors")),
    )

    reasons = []
    warnings = []
    qual_d3 = None
    qual_vert = None
    report_seg_d3, report_seg_vert, report_seg_name, report_seg_frames = (
        best_seg_d3, best_seg_vert, best_seg_name, best_seg_frames
    )

    if is_floating:
        # Floating-origin engines (e.g. Unity chunk-rebasing / UE4 World Origin Rebasing):
        # Tier 1: same-spot recapture (e.g. day/night at the exact same spot) requires joint
        # (3D <= r AND vert <= v) frame pair AND segment, corroborated by Sobel + gradient structure.
        # Tier 2: same-zone opposite-shore / adjacent collision within the same elevation band
        # requires joint triple corroboration (palette HSV + Sobel structure + signed gradient),
        # preventing World-Origin-Rebased unrelated zones (low HSV) and vertical terraces from false-firing.
        joint_float_pair = (d3 <= floating_min_dist_m) & (d_up <= floating_seg_vert_m)
        float_segs = [
            t for t in seg_candidates
            if t[0] <= floating_seg_dist_m and t[1] <= floating_seg_vert_m
        ]
        joint_float_zone_pair = (d3 <= floating_zone_min_dist_m) & (d_up < floating_zone_max_vert_m)
        float_zone_segs = [
            t for t in seg_candidates
            if t[0] <= floating_zone_seg_dist_m and t[1] < floating_zone_max_vert_m
        ]
        if bool(joint_float_pair.any()) and float_segs:
            f_min_d3 = float(d3[joint_float_pair].min())
            f_min_vert = float(d_up[joint_float_pair & (d3 <= (f_min_d3 + 1e-9))].min())
            qual_d3, qual_vert = f_min_d3, f_min_vert
            report_seg_d3, report_seg_vert, report_seg_name, report_seg_frames = float_segs[0]
            if (
                sob_p90 is not None
                and grad_p90 is not None
                and sob_p90 >= floating_sobel_z_p90
                and grad_p90 >= floating_grad_p90
            ):
                reasons.append(
                    f"floating_origin_same_spot_recapture: min3D={f_min_d3:.2f}m <= {floating_min_dist_m}m, "
                    f"seg3D={report_seg_d3:.2f}m <= {floating_seg_dist_m}m, segVert={report_seg_vert:.2f}m <= {floating_seg_vert_m}m, "
                    f"sobelZ_p90={sob_p90:.3f} >= {floating_sobel_z_p90}, grad_p90={grad_p90:.3f} >= {floating_grad_p90}"
                )
            else:
                warnings.append(
                    f"floating_origin_close_orbit: min3D={f_min_d3:.2f}m, seg3D={report_seg_d3:.2f}m, "
                    f"segVert={report_seg_vert:.2f}m (structural edge match below block threshold)"
                )
        if not reasons and bool(joint_float_zone_pair.any()) and float_zone_segs:
            if (
                hsv_p90 is not None
                and sob_p90 is not None
                and grad_p90 is not None
                and hsv_p90 >= floating_zone_hsv_p90
                and sob_p90 >= floating_zone_sobel_z_p90
                and grad_p90 >= floating_zone_grad_p90
            ):
                fz_min_d3 = float(d3[joint_float_zone_pair].min())
                fz_min_vert = float(d_up[joint_float_zone_pair & (d3 <= (fz_min_d3 + 1e-9))].min())
                qual_d3, qual_vert = fz_min_d3, fz_min_vert
                report_seg_d3, report_seg_vert, report_seg_name, report_seg_frames = float_zone_segs[0]
                reasons.append(
                    f"floating_origin_zone_collision: min3D={fz_min_d3:.2f}m <= {floating_zone_min_dist_m}m, "
                    f"seg3D={report_seg_d3:.2f}m <= {floating_zone_seg_dist_m}m, minVert={fz_min_vert:.2f}m < {floating_zone_max_vert_m}m, "
                    f"hsv_p90={hsv_p90:.3f} >= {floating_zone_hsv_p90}, sobelZ_p90={sob_p90:.3f} >= {floating_zone_sobel_z_p90}, "
                    f"grad_p90={grad_p90:.3f} >= {floating_zone_grad_p90}"
                )
    else:
        # Global-world / local-instance coordinates in meters: every tier enforces 3D distance AND
        # vertical separation jointly on the SAME pairs and the SAME segments (prevents distant same-height leakage).
        has_indoor_corrob = (
            (hsv_p90 is not None and hsv_p90 >= indoor_hsv_p90)
            or (sob_p90 is not None and sob_p90 >= indoor_sobel_z_p90)
            or (grad_p90 is not None and grad_p90 >= indoor_grad_p90)
            or (eff_visual_overlap is not None and eff_visual_overlap >= 0.25)
        )
        joint_hard_pair = (d3 <= global_hard_min_dist_m) & (d_up < global_hard_max_vert_m)
        hard_segs = [
            t for t in seg_candidates
            if t[0] <= global_hard_seg_dist_m and t[1] < global_hard_max_vert_m
        ]
        joint_zone_pair = (d3 <= global_zone_min_dist_m) & (d_up < global_zone_max_vert_m)
        zone_segs = [
            t for t in seg_candidates
            if t[0] <= global_zone_seg_dist_m and t[1] < global_zone_max_vert_m
        ]
        joint_warn_pair = (d3 <= global_warn_min_dist_m) & (d_up < global_zone_max_vert_m)

        # Tier 1: direct same-spot 3D overlap (vertical layering protected jointly per pair & segment)
        if bool(joint_hard_pair.any()) and hard_segs:
            h_min_d3 = float(d3[joint_hard_pair].min())
            h_min_vert = float(d_up[joint_hard_pair & (d3 <= (h_min_d3 + 1e-9))].min())
            qual_d3, qual_vert = h_min_d3, h_min_vert
            report_seg_d3, report_seg_vert, report_seg_name, report_seg_frames = hard_segs[0]
            if is_local or both_indoor:
                if has_indoor_corrob:
                    reasons.append(
                        f"local_or_indoor_same_spot_overlap: min3D={h_min_d3:.2f}m <= {global_hard_min_dist_m}m, "
                        f"seg3D={report_seg_d3:.2f}m, vert={h_min_vert:.2f}m with visual/structural corroboration"
                    )
                else:
                    warnings.append(
                        f"local_or_indoor_origin_proximity: min3D={h_min_d3:.2f}m (exempted without visual/structural corroboration)"
                    )
            else:
                reasons.append(
                    f"global_world_same_spot_overlap: min3D={h_min_d3:.2f}m <= {global_hard_min_dist_m}m, "
                    f"seg3D={report_seg_d3:.2f}m <= {global_hard_seg_dist_m}m, minVert={h_min_vert:.2f}m < {global_hard_max_vert_m}m"
                )
        # Tier 2: same-zone proximity + shared palette/structure collision
        elif bool(joint_zone_pair.any()) and zone_segs:
            z_min_d3 = float(d3[joint_zone_pair].min())
            z_min_vert = float(d_up[joint_zone_pair & (d3 <= (z_min_d3 + 1e-9))].min())
            qual_d3, qual_vert = z_min_d3, z_min_vert
            report_seg_d3, report_seg_vert, report_seg_name, report_seg_frames = zone_segs[0]
            corrob_hits = []
            if hsv_p90 is not None and hsv_p90 >= global_zone_hsv_p90:
                corrob_hits.append(f"hsv_p90={hsv_p90:.3f} >= {global_zone_hsv_p90}")
            if sob_p90 is not None and sob_p90 >= global_zone_sobel_z_p90:
                corrob_hits.append(f"sobelZ_p90={sob_p90:.3f} >= {global_zone_sobel_z_p90}")
            if eff_visual_overlap is not None and eff_visual_overlap >= 0.25:
                corrob_hits.append(f"visual_overlap={eff_visual_overlap:.3f} >= 0.25")
            if corrob_hits:
                reasons.append(
                    f"global_world_zone_collision: min3D={z_min_d3:.2f}m <= {global_zone_min_dist_m}m, "
                    f"seg3D={report_seg_d3:.2f}m <= {global_zone_seg_dist_m}m, minVert={z_min_vert:.2f}m < {global_zone_max_vert_m}m "
                    f"({', '.join(corrob_hits)})"
                )
            elif bool(joint_warn_pair.any()):
                warnings.append(
                    f"global_world_adjacent_zone: min3D={z_min_d3:.2f}m, seg3D={report_seg_d3:.2f}m, minVert={z_min_vert:.2f}m"
                )
        elif bool(joint_warn_pair.any()):
            w_min_d3 = float(d3[joint_warn_pair].min())
            w_min_vert = float(d_up[joint_warn_pair & (d3 <= (w_min_d3 + 1e-9))].min())
            qual_d3, qual_vert = w_min_d3, w_min_vert
            warnings.append(
                f"global_world_nearby_zone: min3D={w_min_d3:.2f}m, cent3D={cent_d3:.2f}m, minVert={w_min_vert:.2f}m"
            )

    status = "FAIL" if reasons else ("WARN" if warnings else "PASS")
    return {
        "status": status,
        "game_id": ga or gb,
        "coord_mode": eff_mode,
        "both_indoor": both_indoor,
        "incompatible_up_axis": False,
        "meters_per_unit": [mpu_a, mpu_b],
        "up_axis": [up_a, up_b],
        "min_dist_3d_m": round(min_d3, 4),
        "median_dist_3d_m": round(med_d3, 4),
        "centroid_dist_3d_m": round(cent_d3, 4),
        "min_vertical_delta_m": round(min_vert, 4),
        "qualifying_dist_3d_m": round(qual_d3, 4) if qual_d3 is not None else None,
        "qualifying_vertical_delta_m": round(qual_vert, 4) if qual_vert is not None else None,
        "best_segment_dist_3d_m": round(report_seg_d3, 4),
        "best_segment_vertical_delta_m": round(report_seg_vert, 4),
        "best_segment_name": report_seg_name,
        "best_segment_frames": report_seg_frames,
        "hsv_max": round(hsv_max, 4) if hsv_max is not None else None,
        "hsv_p90": round(hsv_p90, 4) if hsv_p90 is not None else None,
        "sobel_z_max": round(sob_max, 4) if sob_max is not None else None,
        "sobel_z_p90": round(sob_p90, 4) if sob_p90 is not None else None,
        "grad_max": round(grad_max, 4) if grad_max is not None else None,
        "grad_p90": round(grad_p90, 4) if grad_p90 is not None else None,
        "reasons": reasons,
        "warnings": warnings,
    }


def load_spatial_signatures_from_paths(dataset_paths, *, meters_per_unit_override=None):
    """Extract spatial signatures directly from a list of compact dataset directories or tarballs."""
    sigs = []
    for raw in dataset_paths:
        p = Path(raw)
        if not p.exists():
            raise SpatialFenceError(f"参考数据集路径不存在: {p}")
        tmp_dirs = []
        try:
            frames = da.discover_frames([p], tmp_dirs)
            sig = extract_spatial_signature(
                frames,
                dataset_id=strip_archive_suffix(p.resolve().name) or p.resolve().name,
                meters_per_unit_override=meters_per_unit_override,
            )
            sigs.append(sig)
        finally:
            for td in tmp_dirs:
                shutil.rmtree(td, ignore_errors=True)
    return sigs


def build_spatial_index(dataset_paths, out_path=None, *, meters_per_unit_override=None):
    """Build a lightweight 3D spatial proximity index JSON for fast pre-registration checks."""
    entries = load_spatial_signatures_from_paths(
        dataset_paths, meters_per_unit_override=meters_per_unit_override
    )
    doc = {
        "schema": SPATIAL_INDEX_SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "datasets": entries,
    }
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return doc


def load_index_entries(index_path):
    """Load and fail-closed validate dataset entries from a spatial index or G-RT6 catalog index JSON."""
    p = Path(index_path)
    if not p.is_file():
        raise SpatialFenceError(f"索引文件不存在: {p}")
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SpatialFenceError(f"索引 JSON 解析失败 ({p}): {exc}") from exc
    ds = doc.get("datasets") if isinstance(doc, dict) else None
    if not isinstance(ds, list) or len(ds) == 0:
        raise SpatialFenceError(f"索引缺少非空 datasets 列表: {p}")
    for idx, entry in enumerate(ds):
        ok, err = validate_spatial_index_entry(entry, entry_idx=idx)
        if not ok:
            raise SpatialFenceError(f"索引条目无效 ({p}): {err}")
    return ds


def _match_sort_key(m):
    d3 = m.get("min_dist_3d_m")
    sd3 = m.get("best_segment_dist_3d_m")
    return (
        float(d3) if d3 is not None else float("inf"),
        float(sd3) if sd3 is not None else float("inf"),
    )


def evaluate_spatial_fence(
    candidate_sig,
    reference_sigs,
    **compare_kwargs,
):
    """Evaluate one candidate spatial signature against a validated list of reference signatures."""
    if not isinstance(reference_sigs, list) or len(reference_sigs) == 0:
        raise SpatialFenceError("参考签名列表不能为空")
    for idx, ref in enumerate(reference_sigs):
        ok, err = validate_spatial_index_entry(ref, entry_idx=idx)
        if not ok:
            raise SpatialFenceError(f"参考索引条目无效: {err}")

    cand_id = str(candidate_sig.get("dataset_id") or "")
    cand_poses = candidate_sig.get("camera_positions") or []
    if not cand_poses:
        return {
            "verdict": "SKIP",
            "reason": "candidate_missing_camera_positions",
            "dataset_id": cand_id,
            "game_id": candidate_sig.get("game_id") or "",
            "coord_mode": candidate_sig.get("coord_mode") or "global_world",
            "compared_datasets": 0,
            "self_excluded": 0,
            "fail_matches": [],
            "warn_matches": [],
            "closest_matches": [],
        }

    compared = 0
    self_excluded = 0
    fail_matches = []
    warn_matches = []
    all_matches = []

    for ref in reference_sigs:
        rid = str(ref.get("dataset_id") or "").strip()
        if is_same_dataset_self(candidate_sig, ref):
            self_excluded += 1
            continue
        res = compare_spatial_proximity(candidate_sig, ref, **compare_kwargs)
        if res is None:
            continue
        compared += 1
        rec = {"reference_dataset_id": rid, **res}
        all_matches.append(rec)
        if res["status"] == "FAIL":
            fail_matches.append(rec)
        elif res["status"] == "WARN":
            warn_matches.append(rec)

    all_matches.sort(key=_match_sort_key)
    fail_matches.sort(key=_match_sort_key)
    warn_matches.sort(key=_match_sort_key)

    verdict = "FAIL" if fail_matches else ("WARN" if warn_matches else "PASS")
    return {
        "verdict": verdict,
        "dataset_id": cand_id,
        "game_id": candidate_sig.get("game_id") or "",
        "coord_mode": candidate_sig.get("coord_mode") or "global_world",
        "meters_per_unit": candidate_sig.get("meters_per_unit"),
        "up_axis": candidate_sig.get("up_axis"),
        "is_indoor": bool(candidate_sig.get("is_indoor")),
        "pose_frames": len(cand_poses),
        "compared_datasets": compared,
        "self_excluded": self_excluded,
        "fail_count": len(fail_matches),
        "warn_count": len(warn_matches),
        "fail_matches": fail_matches,
        "warn_matches": warn_matches,
        "closest_matches": all_matches[:10],
    }


def audit_spatial_nxn(reference_sigs, **compare_kwargs):
    """Run full N x N 3D spatial proximity audit across all entries in a validated signature list."""
    if not isinstance(reference_sigs, list) or len(reference_sigs) == 0:
        raise SpatialFenceError("参考签名列表不能为空")
    for idx, entry in enumerate(reference_sigs):
        ok, err = validate_spatial_index_entry(entry, entry_idx=idx)
        if not ok:
            raise SpatialFenceError(f"索引条目无效: {err}")

    n = len(reference_sigs)
    pairs_compared = 0
    fail_pairs = []
    warn_pairs = []
    for i in range(n):
        a = reference_sigs[i]
        id_a = str(a["dataset_id"]).strip()
        for j in range(i + 1, n):
            b = reference_sigs[j]
            id_b = str(b["dataset_id"]).strip()
            res = compare_spatial_proximity(a, b, **compare_kwargs)
            if res is None:
                continue
            pairs_compared += 1
            rec = {"dataset_a": id_a, "dataset_b": id_b, **res}
            if res["status"] == "FAIL":
                fail_pairs.append(rec)
            elif res["status"] == "WARN":
                warn_pairs.append(rec)

    fail_pairs.sort(key=_match_sort_key)
    warn_pairs.sort(key=_match_sort_key)
    verdict = "FAIL" if fail_pairs else ("WARN" if warn_pairs else "PASS")
    return {
        "schema": SPATIAL_INDEX_SCHEMA,
        "datasets_total": n,
        "pairs_compared": pairs_compared,
        "fail_pair_count": len(fail_pairs),
        "warn_pair_count": len(warn_pairs),
        "verdict": verdict,
        "fail_pairs": fail_pairs,
        "warn_pairs": warn_pairs,
    }


def _discover_reference_root(root_path):
    root = Path(root_path)
    if not root.is_dir():
        raise SpatialFenceError(f"--reference-root 不是有效目录: {root}")
    found = []
    for child in sorted(root.iterdir()):
        if child.is_dir() or (child.is_file() and child.name.lower().endswith((".tar", ".tar.gz", ".tgz"))):
            found.append(child)
    return found


def _build_arg_parser():
    p = argparse.ArgumentParser(
        description="Cross-dataset 3D camera spatial proximity fence (pre-registration & N x N catalog check)."
    )
    p.add_argument(
        "candidate",
        nargs="?",
        help="Candidate compact dataset directory or .tar/.tar.gz archive (omit with --build-index or --audit-nxn).",
    )
    p.add_argument("--dataset-id", default=None, help="Override candidate dataset_id (defaults to path basename).")
    p.add_argument("--catalog-index", default=None, help="Pre-built spatial or G-RT6 catalog index JSON.")
    p.add_argument(
        "--reference-datasets",
        nargs="+",
        default=None,
        help="One or more reference compact dataset directories or archives to compare against directly.",
    )
    p.add_argument(
        "--reference-root",
        default=None,
        help="Parent directory whose direct child dataset directories/archives are used as references.",
    )
    p.add_argument(
        "--build-index",
        default=None,
        metavar="OUT_JSON",
        help="Build a spatial proximity index JSON from paths passed via --reference-datasets / --reference-root.",
    )
    p.add_argument(
        "--audit-nxn",
        default=None,
        metavar="INDEX_JSON",
        help="Run full N x N spatial proximity matrix over an existing index JSON.",
    )
    p.add_argument(
        "--meters-per-unit",
        type=float,
        default=None,
        help="Override meters-per-unit scale factor (default: auto from metadata/engine).",
    )
    p.add_argument("--fail-on-warn", action="store_true", help="Exit with code 1 when verdict is WARN.")
    p.add_argument("--out", default=None, help="Write full JSON report to this file.")
    p.add_argument("--json", action="store_true", help="Print JSON report to stdout.")
    return p


def main(argv=None):
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.build_index:
            ref_paths = list(args.reference_datasets or [])
            if args.reference_root:
                ref_paths.extend(_discover_reference_root(args.reference_root))
            if args.candidate:
                ref_paths.insert(0, args.candidate)
            if not ref_paths:
                raise SpatialFenceError("--build-index 需要至少一个数据集路径（位置参数、--reference-datasets 或 --reference-root）")
            doc = build_spatial_index(
                ref_paths, out_path=args.build_index, meters_per_unit_override=args.meters_per_unit
            )
            if args.json:
                print(json.dumps({"written": args.build_index, "datasets": len(doc["datasets"])}, ensure_ascii=False))
            else:
                print(f"[spatial-fence] built index: {args.build_index} ({len(doc['datasets'])} datasets)")
            return 0

        if args.audit_nxn:
            entries = load_index_entries(args.audit_nxn)
            rep = audit_spatial_nxn(entries)
            if args.out:
                out_p = Path(args.out)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            if args.json:
                print(json.dumps(rep, ensure_ascii=False, indent=2))
            else:
                print(
                    f"[spatial-fence] N x N verdict={rep['verdict']} datasets={rep['datasets_total']} "
                    f"pairs={rep['pairs_compared']} fail={rep['fail_pair_count']} warn={rep['warn_pair_count']}"
                )
                for fp in rep["fail_pairs"]:
                    print(f"  FAIL: {fp['dataset_a']} <> {fp['dataset_b']} ({'; '.join(fp['reasons'])})")
                for wp in rep["warn_pairs"][:10]:
                    print(f"  WARN: {wp['dataset_a']} <> {wp['dataset_b']} ({'; '.join(wp['warnings'])})")
            if rep["verdict"] == "FAIL" or (args.fail_on_warn and rep["verdict"] == "WARN"):
                return 1
            return 0

        if not args.candidate:
            parser.error("请提供 candidate 数据集路径，或使用 --build-index / --audit-nxn")

        ref_sigs = []
        if args.catalog_index:
            ref_sigs.extend(load_index_entries(args.catalog_index))
        direct_refs = list(args.reference_datasets or [])
        if args.reference_root:
            direct_refs.extend(_discover_reference_root(args.reference_root))
        if direct_refs:
            ref_sigs.extend(
                load_spatial_signatures_from_paths(direct_refs, meters_per_unit_override=args.meters_per_unit)
            )
        if not ref_sigs:
            raise SpatialFenceError("请通过 --catalog-index、--reference-datasets 或 --reference-root 提供至少一个参考数据集")

        cand_p = Path(args.candidate)
        if not cand_p.exists():
            raise SpatialFenceError(f"候选数据集不存在: {cand_p}")
        tmp_dirs = []
        try:
            cand_frames = da.discover_frames([cand_p], tmp_dirs)
            cand_sig = extract_spatial_signature(
                cand_frames,
                dataset_id=args.dataset_id or (strip_archive_suffix(cand_p.resolve().name) or cand_p.resolve().name),
                meters_per_unit_override=args.meters_per_unit,
            )
        finally:
            for td in tmp_dirs:
                shutil.rmtree(td, ignore_errors=True)

        rep = evaluate_spatial_fence(cand_sig, ref_sigs)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if args.json:
            print(json.dumps(rep, ensure_ascii=False, indent=2))
        else:
            print(
                f"[spatial-fence] {rep['dataset_id']} verdict={rep['verdict']} "
                f"game={rep['game_id']} mode={rep['coord_mode']} compared={rep['compared_datasets']} "
                f"fail={rep.get('fail_count', 0)} warn={rep.get('warn_count', 0)}"
            )
            for fm in rep.get("fail_matches", []):
                print(f"  FAIL vs {fm['reference_dataset_id']}: {'; '.join(fm['reasons'])}")
            for wm in rep.get("warn_matches", [])[:5]:
                print(f"  WARN vs {wm['reference_dataset_id']}: {'; '.join(wm['warnings'])}")
        if rep["verdict"] == "FAIL" or (args.fail_on_warn and rep["verdict"] == "WARN"):
            return 1
        return 0
    except (SpatialFenceError, da.AuditError) as exc:
        print(f"[spatial-fence] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
