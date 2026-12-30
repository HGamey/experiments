#!/usr/bin/env python3
"""adversarial_audit.py — 永久零信任对抗红队门禁（10 道不可绕过硬闸 G-RT1..G-RT10）。

面向最终交付落盘的真实 .png / .exr / frame.json / sidecar JSON（目录与 .tar/.tar.gz 一致），严格按消费者视角执行对抗校验：
  G-RT1  PNG Alpha 黑块与局部纯黑洞零容忍闸：除 ui_layer.png 外禁止任何 RGBA/Alpha 通道；ui_layer.png 严查 3D 渗透与全透明退化；严查退化常值 *_alpha.png sidecar 与非天空局部纯黑洞。
  G-RT2  Depth 归一化与方向一致闸：全帧扫描 depth.exr 与 right_depth.exr 值域 [0,1]、零 NaN/Inf、拒绝无证据的 ambiguous 静默放行与跨平台静默反向。
  G-RT3  引擎异常零容忍闸：同时扫描目录与 .tar/.tar.gz 内 sidecar JSON，严格全文件 JSON 解析，native_history != []、post.replay 含 TAA、tonemap 原生读取、gl_errors > 0、restore != ok 一律 FAIL；零证据返回 INCOMPLETE。
  G-RT4  1440p 局部阴影 & 边缘锐度闸：扫描全帧/代表帧中位数及尾分位（防后段 40% 崩坏），检查阴影与外围 10% 边框锐度及阴影马赛克奇偶比。
  G-RT5  帧内去重与信息密度闸：严格段内 adj_MAE + 全帧跨时间感知聚类去重 + 连续冻结段 + 最差 20% 滑窗检测；samples/ 不再豁免 100% 静止废片。
  G-RT6  跨数据集查重闸：训练桶缺索引返回 INCOMPLETE、空索引 FAIL；按 artifact_digest+ID 排除自身、双向对称比较、按 game_id 隔离、Unity 浮动原点 (X,Z) 防跨国误杀 + 平移/亮度鲁棒直方图特征。
  G-RT7  视觉红队对抗审图钩子 + 训练集 vs samples/ 标签校验：强制抽取首/尾/最差锐度/最差贴墙靶心帧与右下角 UID 1:1 裁片；严格响应 schema 校验、硬缺陷布尔一票否决；VLM 503 返回 PENDING_VLM（退出码 2，永不 fail-open）。
  G-RT8  立体真视差零容忍闸：逐帧全档核验左右图与左右深度、强制有限非零 cam_delta、拒绝均匀亮度偏移伪立体与水平视差反号。
  G-RT9  全帧构图/贴墙穿岩/绝对糊帧/死黑死白闸：全帧扫描 lap14、depth dP50/IQR、flatE 平面占比、尾帧崩坏与非天空死黑/过曝死白（38 套零假阳性标定）。
  G-RT10 段完整性与时间单调闸：训练桶零容忍单帧孤段，校验段内 engine_time_s 严格递增与异常大跳变。
"""

import argparse
import base64
import concurrent.futures
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from fractions import Fraction
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import beauty_batch  # noqa: E402
import camera_pose_qc  # noqa: E402
import delivery_audit as da  # noqa: E402
import gi_replay  # noqa: E402
import quality_annotations as qa  # noqa: E402
import spatial_proximity_fence as spf  # noqa: E402
import tarfile  # noqa: E402

try:
    import OpenEXR
except ImportError:
    OpenEXR = None


SCHEMA = "hgamey/adversarial-audit@2"
CATALOG_SCHEMA = "hgamey/redteam-catalog-index@2"
EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_PENDING_VLM = 2

# G-RT1 defaults
ALPHA_EXEMPT_NAMES = frozenset({"ui_layer.png", "right_ui_layer.png"})
DEFAULT_MAX_ALPHA_BLACK_MAE = 0.01
DEFAULT_UI_LAYER_MAX_OPAQUE_FRAC = 0.65
DEFAULT_UI_LAYER_MIN_TRANSPARENT_FRAC = 0.25
DEFAULT_UI_LAYER_MIN_NONZERO_ALPHA_FRAC = 0.0002
DEFAULT_ALBEDO_MAX_BLACK_BLOB_FRAC = 0.10
DEFAULT_ALBEDO_MAX_BLACK_FRAC = 0.25
DEFAULT_TM_MAX_BLACK_BLOB_FRAC = 0.12
DEFAULT_TM_MAX_BLACK_FRAC = 0.35
DEFAULT_DYNAMIC_MASK_MIN_BASELINE_MEDIAN = 0.003
DEFAULT_DYNAMIC_MASK_DROPOUT_REL_RATIO = 0.10
DEFAULT_DYNAMIC_MASK_DROPOUT_MAX_ABS_FRAC = 0.002
DYNAMIC_MASK_NAMES = frozenset({"dynamic_mask.png", "right_dynamic_mask.png"})
MAX_PNG_16BIT_DECODE_BYTES = 512 * 1024 * 1024

# G-RT2 defaults
DEFAULT_EXPECTED_DEPTH_CONVENTION = "reverse_z"
DEPTH_UNIT_TOL = 1e-4
# Unified reverse-Z sky threshold matching exact float32 round-trip 1.0f - float32(1.0 - 1e-4)
# so reverse-Z and inverted standard-Z classify every float32 value identically.
SKY_REV_TOL = float(np.float32(1.0) - np.float32(1.0 - DEPTH_UNIT_TOL))

# G-RT3 TAA regex (matches TAA pass names while ignoring explicit bypass notes)
TAA_PASS_RE = re.compile(r"(?<![a-z0-9])(taa|temporal[_ -]?aa|taa[_ -]?resolve|taa[_ -]?pass)(?![a-z0-9])", re.I)
TAA_BYPASS_RE = re.compile(r"(no[_ -]?taa|taa[_ -]?bypass|bypass[_ -]?taa|without[_ -]?taa|skip[_ -]?taa|disable[_ -]?taa|off)", re.I)
ENGINE_PROVENANCE_KEYS = frozenset({
    "qc", "native_history", "native_history_frames", "gl_errors", "gl_error_count",
    "restore", "passes", "reads", "post", "tone_check", "taa_enabled", "engine_audit",
})

# G-RT4 defaults
DEFAULT_MIN_SHADOW_TM_ALB = 0.25
DEFAULT_MIN_BORDER_TM_ALB = 0.25
DEFAULT_MIN_SHADOW_GAIN = 1.35
DEFAULT_MIN_BORDER_GAIN = 1.35
DEFAULT_MIN_SHADOW_PARITY = 0.35
DEFAULT_BORDER_FRAC = 0.10
DEFAULT_MAX_BAD_FRAME_FRAC = 0.10

# G-RT5 defaults
DEFAULT_MIN_ADJ_MAE_MEDIAN = 0.012
DEFAULT_NEAR_DUP_MAE = 0.015
DEFAULT_MAX_NEAR_DUP_RATIO = 0.20
DEFAULT_UNIQUE8_MAE = 0.045
DEFAULT_MIN_UNIQUE8 = 4
DEFAULT_FULL_CLUSTER_MAE = 8.0 / 255.0
DEFAULT_MIN_FULL_UNIQUE_RATIO = 0.35
DEFAULT_FROZEN_RUN_MAE = 4.0 / 255.0
DEFAULT_MIN_WORST_WINDOW_MAE = 0.012

# G-RT6 defaults
DEFAULT_VISUAL_MATCH_MAE = 0.055
DEFAULT_MAX_VISUAL_OVERLAP = 0.50
DEFAULT_ROBUST_MATCH_DIST = 0.14
DEFAULT_MAX_ROBUST_OVERLAP = 0.65
DEFAULT_CAM_POS_RADIUS = 5.0
DEFAULT_MAX_CAM_OVERLAP = 0.60
DEFAULT_HARD_CAM_OVERLAP = 0.85
DEFAULT_ALTITUDE_RADIUS = 8.0
DEFAULT_SEMANTIC_COS_THRESH = 0.90
FLOATING_ORIGIN_GAMES = spf.FLOATING_ORIGIN_GAMES
KNOWN_GAME_PREFIXES = ("gi", "yh", "roco", "ww", "zzz", "hsr", "naraka")

# G-RT7 defaults (strictly env/CLI configured — no internal endpoints, paths, or model names hardcoded)
SAMPLE_NAME_RE = re.compile(r"(^|[-_/])(sample|samples|pose[-_]?time|stereo|charmenu|diag|probe)([-_/]|$)", re.I)
SAMPLE_TAG_KEYWORDS = frozenset({"sample", "samples", "stereo", "pose_time", "pose-time", "charmenu", "menu", "diag", "probe"})
STATIC_SHOWCASE_TAGS = frozenset({"static_showcase", "static-showcase", "static_single_frame"})
HITSTOP_TAGS = frozenset({"combat", "hitstop", "vfx", "combat_vfx", "combat-vfx"})
DEFAULT_MIN_TRAINING_FRAMES = 12
DEFAULT_QWEN_URL = None
DEFAULT_QWEN_MODEL = None
DEFAULT_QWEN_FALLBACK_MODEL = None
DEFAULT_QWEN_KEY_FILE = None

# G-RT8 defaults (stereo true disparity zero-tolerance gate)
DEFAULT_MIN_STEREO_TM_MAE = 0.5 / 255.0
DEFAULT_MIN_STEREO_DEPTH_MAE = 1e-5
DEFAULT_MIN_STEREO_POSE_DELTA = 1e-5

# G-RT9 defaults (framing/wall-clip/rock-wall/blur/exposure gate)
DEFAULT_GRT9_WALL_DP50_SEVERE = 0.12
DEFAULT_GRT9_WALL_DP50_MOD = 0.06
DEFAULT_GRT9_WALL_FLATE = 0.35
DEFAULT_GRT9_WALL_LAP_MOD = 120.0
DEFAULT_GRT9_WALL_LAP_SEVERE = 150.0
# Only exempt extreme upward pure-sky frames (>= 85% sky, < 15% foreground sliver);
# half-screen boulder/wall clips (sky_frac in [0.50, 0.85)) remain enforced.
DEFAULT_GRT9_WALL_MAX_SKY_SEVERE = 0.85
DEFAULT_GRT9_WALL_PLANE_DP50 = 0.04
DEFAULT_GRT9_WALL_PLANE_FLATD = 0.70
DEFAULT_GRT9_WALL_PLANE_BOT_TOP = 1.80
DEFAULT_GRT9_WALL_PLANE_MAX_SKY = 0.05
DEFAULT_GRT9_WALL_DEPTH_REL_TOL = 0.05
DEFAULT_GRT9_DEPTH_CANON_SHORT_SIDE = 180
DEFAULT_GRT9_MAX_WALL_PLANE_FRAC = 0.04
DEFAULT_GRT9_NEAR_WALL_DEPTH = 0.90
DEFAULT_GRT9_NEAR_WALL_FRAC = 0.55
DEFAULT_GRT9_NEAR_WALL_IQR = 0.08
DEFAULT_GRT9_ABS_DEAD_BLUR_LAP = 25.0
DEFAULT_GRT9_REL_BLUR_RATIO = 0.40
DEFAULT_GRT9_REL_BLUR_CEIL = 150.0
DEFAULT_GRT9_MAX_BLUR_FRAC = 0.03
DEFAULT_GRT9_MAX_WHITE_FRAC = 0.20
DEFAULT_GRT9_MAX_BLACK_FRAC_DARK = 0.35
DEFAULT_GRT9_MAX_BLACK_FRAC_DAY = 0.15
# G-RT9 1px screen-door checkerboard dither fade defaults (0/40 FP calibrated across approved library)
DEFAULT_GRT9_CHECKER_DIFF_THRESH = 12.0
DEFAULT_GRT9_CHECKER_PATCH_DIV = 8
DEFAULT_GRT9_CHECKER_PATCH_PEAK = 0.20
DEFAULT_GRT9_CHECKER_NYQ_RATIO = 0.15

# G-RT10 defaults (segment & engine_time_s integrity)
DEFAULT_GRT10_MAX_DT_JUMP_S = 0.5
DEFAULT_GRT10_MAX_DT_MULT = 3.0


class AdversarialAuditError(Exception):
    pass


# ── Shared helpers ──

def _decode_png_pil(raw_bytes):
    with Image.open(io.BytesIO(raw_bytes)) as im:
        orig_mode = im.mode
        has_tr = "transparency" in im.info
        if orig_mode in ("RGBA", "LA", "PA") or has_tr:
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            return orig_mode, True, rgba
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        return orig_mode, False, rgb


def _rgba_over_black_rgb(arr):
    if arr.ndim == 3 and arr.shape[2] == 4:
        rgb = arr[..., :3].astype(np.float32)
        alpha = arr[..., 3:4].astype(np.float32) / 255.0
        return np.rint(rgb * alpha).astype(np.uint8)
    return arr[..., :3]


def _sample_indices(n, k):
    if n <= 0 or k <= 0:
        return []
    if n <= k:
        return list(range(n))
    if k == 1:
        return [0]
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})


def _order_frames(frames):
    return sorted(
        frames,
        key=lambda f: (
            str(f.get("segment") or ""),
            str(f.get("job") or ""),
            f["frame"] if isinstance(f.get("frame"), int) and not isinstance(f.get("frame"), bool) else -1,
            str(f.get("name") or ""),
        ),
    )


def _pick_tier_by_pref(tiers_dict, *, pref_h=None, highest=True):
    ordered = da._sorted_tiers(tiers_dict)
    if not ordered:
        return None
    if pref_h is not None:
        for t in ordered:
            if da._tier_height(t, tiers_dict[t]) == pref_h:
                return t
    return ordered[-1] if highest else ordered[0]


def _laplacian_energy_masked(gray_f32, mask):
    """Variance of 4-neighbor Laplacian strictly inside boolean mask (avoids border bleed)."""
    h, w = gray_f32.shape
    if h < 3 or w < 3:
        return None
    lap = (
        -4.0 * gray_f32[1:-1, 1:-1]
        + gray_f32[:-2, 1:-1]
        + gray_f32[2:, 1:-1]
        + gray_f32[1:-1, :-2]
        + gray_f32[1:-1, 2:]
    )
    inner_mask = mask[1:-1, 1:-1]
    cnt = int(inner_mask.sum())
    if cnt < 32:
        return None
    vals = lap[inner_mask]
    return float(np.var(vals))


def _rgb_to_luma(rgb_u8):
    a = rgb_u8.astype(np.float32)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def _masked_parity_ratio(gray_f32, mask):
    """Check 2x nearest-neighbor blockiness (even-odd vs odd-even diff ratio) inside mask."""
    h, w = gray_f32.shape
    he, we = (h // 2) * 2, (w // 2) * 2
    if he < 6 or we < 6:
        return None
    g = gray_f32[:he, :we]
    m = mask[:he, :we]

    m_h_eo = m[:, 0::2] & m[:, 1::2]
    m_h_oe = m[:, 1:-1:2] & m[:, 2::2]
    m_v_eo = m[0::2, :] & m[1::2, :]
    m_v_oe = m[1:-1:2, :] & m[2::2, :]
    if m_h_eo.sum() < 16 or m_h_oe.sum() < 16 or m_v_eo.sum() < 16 or m_v_oe.sum() < 16:
        return None

    h_eo = float(np.abs(g[:, 0::2] - g[:, 1::2])[m_h_eo].mean())
    h_oe = float(np.abs(g[:, 1:-1:2] - g[:, 2::2])[m_h_oe].mean())
    v_eo = float(np.abs(g[0::2, :] - g[1::2, :])[m_v_eo].mean())
    v_oe = float(np.abs(g[1:-1:2, :] - g[2::2, :])[m_v_oe].mean())
    h_max, v_max = max(h_eo, h_oe), max(v_eo, v_oe)
    h_ratio = (min(h_eo, h_oe) / h_max) if h_max >= 0.5 else 1.0
    v_ratio = (min(v_eo, v_oe) / v_max) if v_max >= 0.5 else 1.0
    return {
        "h_ratio": round(h_ratio, 4),
        "v_ratio": round(v_ratio, 4),
        "h_max": round(h_max, 4),
        "v_max": round(v_max, 4),
        "min_ratio": round(min(h_ratio, v_ratio), 4),
    }


# ── G-RT1: PNG Alpha Black-Block Zero Tolerance Gate ──

def _tar_unlisted_pngs_by_frame(frames):
    """Map (tar_path, frame_name) -> list of (rel_posix, offset, size) for ALL .png members inside uncompressed tars."""
    tar_paths = {f["source"][1] for f in frames if f["source"][0] == "tar"}
    if not tar_paths:
        return {}
    by_tar = {}
    for tp in tar_paths:
        try:
            with tarfile.open(tp, "r:") as tf:
                members = [m for m in tf.getmembers() if m.isfile()]
            by_tar[tp] = members
        except Exception:
            by_tar[tp] = []
    # Build per-frame lookup keyed by full normalized member parent prefix inside each tar
    # (prevents basename collisions such as ds/job0/0007 vs ds/job1/0007 in uncompressed tars).
    result = {}
    for tp, members in by_tar.items():
        fj_prefixes = {}
        for m in members:
            pp = PurePosixPath(m.name)
            if pp.name == "frame.json":
                prefix = pp.parent.as_posix()
                norm_prefix = "" if prefix in ("", ".") else prefix
                fj_prefixes[norm_prefix] = "" if norm_prefix == "" else f"{norm_prefix}/"
        # Match each PNG to its deepest owning frame.json prefix (longest-prefix match)
        ordered_prefixes = sorted(fj_prefixes.items(), key=lambda kv: len(kv[1]), reverse=True)
        buckets = {norm_prefix: [] for norm_prefix in fj_prefixes}
        for m in members:
            mp = PurePosixPath(m.name).as_posix()
            if not mp.lower().endswith(".png"):
                continue
            for norm_prefix, lead in ordered_prefixes:
                if not lead:
                    buckets[norm_prefix].append((mp, m.offset_data, m.size))
                    break
                if mp.startswith(lead):
                    buckets[norm_prefix].append((mp[len(lead) :], m.offset_data, m.size))
                    break
        for norm_prefix, pngs in buckets.items():
            result[(tp, norm_prefix)] = pngs
    return result


def _largest_blob_frac(mask_2d, grid_max=32):
    """Fraction of image area occupied by the largest 4-connected pure-black block on a coarse grid."""
    h, w = mask_2d.shape
    if h == 0 or w == 0 or not mask_2d.any():
        return 0.0
    gh = min(grid_max, h)
    gw = min(grid_max, w)
    # Partition image into (gh x gw) tiles; a tile is "solid black" if >= 85% of its pixels are True
    ys = np.linspace(0, h, gh + 1, dtype=int)
    xs = np.linspace(0, w, gw + 1, dtype=int)
    grid = np.zeros((gh, gw), dtype=bool)
    for r in range(gh):
        y0, y1 = ys[r], max(ys[r] + 1, ys[r + 1])
        for c in range(gw):
            x0, x1 = xs[c], max(xs[c] + 1, xs[c + 1])
            if float(mask_2d[y0:y1, x0:x1].mean()) >= 0.85:
                grid[r, c] = True
    if not grid.any():
        return 0.0
    visited = np.zeros_like(grid)
    best = 0
    for r in range(gh):
        for c in range(gw):
            if not grid[r, c] or visited[r, c]:
                continue
            stack = [(r, c)]
            visited[r, c] = True
            cnt = 0
            while stack:
                cr, cc = stack.pop()
                cnt += 1
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr < gh and 0 <= nc < gw and grid[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        stack.append((nr, nc))
            if cnt > best:
                best = cnt
    return float(best) / float(gh * gw)


def _non_sky_mask_from_depth(depth):
    """Best-effort foreground (non-sky) mask from a depth array regardless of reverse-Z vs standard-Z."""
    finite = np.isfinite(depth)
    if not finite.any():
        return np.ones(depth.shape, dtype=bool)
    f0 = float((finite & (depth <= 1e-4)).mean())
    f1 = float((finite & (depth >= 1.0 - 1e-4)).mean())
    if f1 > f0 and f1 >= 0.02:
        return finite & (depth < 1.0 - 1e-4)
    if f0 >= 0.02:
        return finite & (depth > 1e-4)
    return finite


def _decode_png_raw_pil(raw_bytes):
    with Image.open(io.BytesIO(raw_bytes)) as im:
        return im.mode, np.asarray(im)


_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_ADAM7_PASSES = (
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
)


def _png_ihdr_info(raw_bytes):
    """Return (width, height, bit_depth, color_type, interlace) if raw_bytes has a valid PNG IHDR, else None."""
    if len(raw_bytes) < 33 or raw_bytes[:8] != _PNG_SIG:
        return None
    clen = int.from_bytes(raw_bytes[8:12], "big")
    if clen != 13 or raw_bytes[12:16] != b"IHDR":
        return None
    w, h, bd, ct, comp, filt, interlace = struct.unpack(">IIBBBBB", raw_bytes[16:29])
    if comp != 0 or filt != 0:
        return None
    return (w, h, bd, ct, interlace)


def _png_unfilter_subimage(buf, offset, w, h, bpp):
    """Unfilter a PNG scanline block of shape (h, w) with ``bpp`` bytes per pixel."""
    row_bytes = w * bpp
    stride = 1 + row_bytes
    end = offset + h * stride
    if end > len(buf):
        raise ValueError("truncated PNG IDAT payload")
    raw = np.frombuffer(buf, dtype=np.uint8, count=h * stride, offset=offset).reshape(h, stride)
    recon = np.empty((h, row_bytes), dtype=np.uint8)
    for y in range(h):
        ftype = int(raw[y, 0])
        scan = raw[y, 1:]
        if ftype == 0:
            recon[y] = scan
        elif ftype == 1:
            recon[y] = (
                (np.cumsum(scan.reshape(w, bpp), axis=0, dtype=np.uint32) & 0xFF)
                .astype(np.uint8)
                .reshape(row_bytes)
            )
        elif ftype == 2:
            if y == 0:
                recon[y] = scan
            else:
                recon[y] = ((scan.astype(np.uint16) + recon[y - 1].astype(np.uint16)) & 0xFF).astype(np.uint8)
        elif ftype == 3:
            row = bytearray(scan.tobytes())
            prev = recon[y - 1].tobytes() if y > 0 else bytes(row_bytes)
            for i in range(row_bytes):
                left = row[i - bpp] if i >= bpp else 0
                up = prev[i]
                row[i] = (row[i] + ((left + up) >> 1)) & 0xFF
            recon[y] = np.frombuffer(row, dtype=np.uint8)
        elif ftype == 4:
            row = bytearray(scan.tobytes())
            prev = recon[y - 1].tobytes() if y > 0 else bytes(row_bytes)
            for i in range(row_bytes):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa = abs(p - a)
                pb = abs(p - b)
                pc = abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
            recon[y] = np.frombuffer(row, dtype=np.uint8)
        else:
            raise ValueError(f"unsupported PNG filter type {ftype}")
    return recon, end


def _expected_png_16bit_decomp_len(w, h, spp, interlace):
    """Return exact expected decompressed byte count for a 16-bit PNG (non-interlaced or Adam7)."""
    bpp = spp * 2
    if interlace == 0:
        return h * (1 + w * bpp)
    total = 0
    for x0, y0, dx, dy in _ADAM7_PASSES:
        pw = (w - x0 + dx - 1) // dx if w > x0 else 0
        ph = (h - y0 + dy - 1) // dy if h > y0 else 0
        if pw > 0 and ph > 0:
            total += ph * (1 + pw * bpp)
    return total


def _check_png_ihdr_budget(raw_bytes, *, max_decode_bytes=MAX_PNG_16BIT_DECODE_BYTES):
    """Validate PNG IHDR dimensions, pixel limit, and decoded byte budget before any pixel decoding.

    Returns ``(w, h, bd, ct, interlace, expected_16bit_len_or_None)`` if ``raw_bytes`` has a valid PNG IHDR,
    or ``None`` if ``raw_bytes`` does not start with a valid PNG IHDR. Raises ``ValueError`` when pixel or
    byte budgets are exceeded.
    """
    info = _png_ihdr_info(raw_bytes)
    if info is None:
        return None
    w, h, bd, ct, interlace = info
    if w <= 0 or h <= 0:
        raise ValueError(f"invalid PNG dimensions {w}x{h}")
    max_pixels = (
        int(Image.MAX_IMAGE_PIXELS)
        if isinstance(Image.MAX_IMAGE_PIXELS, int) and Image.MAX_IMAGE_PIXELS > 0
        else 89_478_485
    )
    total_pixels = w * h
    if total_pixels > max_pixels:
        raise ValueError(f"PNG exceeds pixel budget ({total_pixels} > {max_pixels})")
    budget = int(max_decode_bytes)
    if bd == 16:
        spp_map = {0: 1, 2: 3, 4: 2, 6: 4}
        if ct not in spp_map:
            raise ValueError(f"unsupported 16-bit PNG color_type={ct}")
        if interlace not in (0, 1):
            raise ValueError(f"unsupported PNG interlace={interlace}")
        expected_len = _expected_png_16bit_decomp_len(w, h, spp_map[ct], interlace)
        if expected_len <= 0 or expected_len > budget:
            raise ValueError(f"16-bit PNG exceeds decoded byte budget ({expected_len} > {budget})")
        return (w, h, bd, ct, interlace, expected_len)
    est_bytes = total_pixels * 4
    if est_bytes > budget:
        raise ValueError(f"PNG exceeds decoded byte budget ({est_bytes} > {budget})")
    return (w, h, bd, ct, interlace, None)


def _decode_png_16bit_exact(raw_bytes, *, max_decode_bytes=MAX_PNG_16BIT_DECODE_BYTES):
    """Losslessly decode a 16-bit PNG (color_type 0/2/4/6, interlace 0/1, optional tRNS).

    Enforces per-chunk CRC-32 verification, pixel & byte budgets, and bounded zlib decompression
    before allocating full image arrays. Returns ``(color_type, u16_hwc, trns_bytes)``.
    """
    checked = _check_png_ihdr_budget(raw_bytes, max_decode_bytes=max_decode_bytes)
    if checked is None:
        raise ValueError("invalid PNG IHDR")
    w, h, bd, ct, interlace, expected_len = checked
    if bd != 16:
        raise ValueError(f"expected bit_depth=16, got {bd}")
    spp_map = {0: 1, 2: 3, 4: 2, 6: 4}
    spp = spp_map[ct]

    idat_parts = []
    trns = None
    pos = 8
    n = len(raw_bytes)
    seen_iend = False
    while pos + 12 <= n:
        clen = int.from_bytes(raw_bytes[pos : pos + 4], "big")
        ctype = raw_bytes[pos + 4 : pos + 8]
        data_start = pos + 8
        data_end = data_start + clen
        if data_end + 4 > n:
            raise ValueError(f"truncated PNG chunk {ctype!r}")
        cdata = raw_bytes[data_start:data_end]
        crc_expected = int.from_bytes(raw_bytes[data_end : data_end + 4], "big")
        crc_actual = zlib.crc32(ctype + cdata) & 0xFFFFFFFF
        if crc_actual != crc_expected:
            raise ValueError(
                f"PNG chunk {ctype!r} CRC mismatch (expected {crc_expected:#010x}, got {crc_actual:#010x})"
            )
        if ctype == b"IDAT":
            idat_parts.append(cdata)
        elif ctype == b"tRNS":
            trns = cdata
        elif ctype == b"IEND":
            seen_iend = True
            break
        pos = data_end + 4
    if not seen_iend or not idat_parts:
        raise ValueError("missing PNG IDAT or IEND")

    # Bounded zlib decompression strictly capped at expected_len + 1 before allocating image buffers
    decomp = zlib.decompressobj()
    idat_blob = b"".join(idat_parts)
    raw_decomp = decomp.decompress(idat_blob, expected_len + 1)
    if decomp.unconsumed_tail or len(raw_decomp) > expected_len:
        raise ValueError("16-bit PNG IDAT decompressed output exceeds expected length")
    if not decomp.eof:
        raise ValueError("truncated 16-bit PNG zlib stream (missing EOF)")
    if decomp.unused_data:
        raise ValueError("trailing compressed data in 16-bit PNG IDAT stream")
    if len(raw_decomp) != expected_len:
        raise ValueError(f"16-bit PNG decoded length mismatch (expected {expected_len}, got {len(raw_decomp)})")

    bpp = spp * 2
    if interlace == 0:
        recon, end = _png_unfilter_subimage(raw_decomp, 0, w, h, bpp)
        if end != len(raw_decomp):
            raise ValueError("trailing bytes in PNG IDAT")
        u16 = np.frombuffer(recon.tobytes(), dtype=">u2").reshape(h, w, spp).astype(np.uint16, copy=False)
        return ct, u16, trns

    out = np.zeros((h, w, spp), dtype=np.uint16)
    off = 0
    for x0, y0, dx, dy in _ADAM7_PASSES:
        pw = (w - x0 + dx - 1) // dx if w > x0 else 0
        ph = (h - y0 + dy - 1) // dy if h > y0 else 0
        if pw == 0 or ph == 0:
            continue
        recon, off = _png_unfilter_subimage(raw_decomp, off, pw, ph, bpp)
        sub = np.frombuffer(recon.tobytes(), dtype=">u2").reshape(ph, pw, spp).astype(np.uint16, copy=False)
        out[y0::dy, x0::dx, :] = sub
    if off != len(raw_decomp):
        raise ValueError("trailing bytes in interlaced PNG IDAT")
    return ct, out, trns


def _dynamic_mask_nonzero_mask_16bit(raw_bytes):
    """Compute exact non-zero pixel boolean mask for a 16-bit PNG without 8-bit truncation."""
    ct, u16, trns = _decode_png_16bit_exact(raw_bytes)
    if ct == 0:
        nz = u16[..., 0] > 0
        if trns is not None:
            if len(trns) != 2:
                raise ValueError(f"invalid Gray16 tRNS length {len(trns)}")
            (tg,) = struct.unpack(">H", trns)
            nz = nz & (u16[..., 0] != tg)
        return nz
    if ct == 2:
        nz = np.any(u16 > 0, axis=-1)
        if trns is not None:
            if len(trns) != 6:
                raise ValueError(f"invalid RGB16 tRNS length {len(trns)}")
            tr, tg, tb = struct.unpack(">HHH", trns)
            is_tr = (u16[..., 0] == tr) & (u16[..., 1] == tg) & (u16[..., 2] == tb)
            nz = nz & ~is_tr
        return nz
    if ct == 4:
        g = u16[..., 0].astype(np.uint32)
        a = u16[..., 1].astype(np.uint32)
        return ((g * a + 32767) // 65535) > 0
    if ct == 6:
        rgb = u16[..., :3].astype(np.uint32)
        a = u16[..., 3:4].astype(np.uint32)
        comp = (rgb * a + 32767) // 65535
        return np.any(comp > 0, axis=-1)
    raise ValueError(f"unsupported 16-bit PNG color_type={ct}")


def _iter_dir_frame_pngs(fdir):
    """Return all .png files (case-insensitive) directly owned by frame directory ``fdir``.

    Prunes any nested subdirectory that contains its own ``frame.json`` so child frames are
    never attributed to an enclosing parent frame (matching uncompressed ``.tar`` ownership).
    """
    fdir = Path(fdir)
    found = []
    for dirpath, dirnames, filenames in os.walk(fdir):
        dp = Path(dirpath)
        dirnames[:] = sorted(d for d in dirnames if not (dp / d / "frame.json").is_file())
        for fn in sorted(filenames):
            if fn.lower().endswith(".png"):
                p = dp / fn
                if p.is_file():
                    found.append(p)
    found.sort(key=lambda p: p.relative_to(fdir).as_posix())
    return found


def _build_dir_to_tiers_map(tiers):
    """Map normalized parent directory (relative to frame root) -> set of declared tier names."""
    dmap = {}
    for tier, members in (tiers or {}).items():
        if not isinstance(members, dict):
            continue
        for item in members.values():
            if not isinstance(item, dict) or not item.get("file"):
                continue
            parent = PurePosixPath(str(item["file"])).parent.as_posix()
            parent = "" if parent == "." else parent
            dmap.setdefault(parent, set()).add(tier)
    return dmap


_TIER_WH_RE = re.compile(r"^(\d+)[xX](\d+)$")


def _read_png_header_33(source, rel_posix):
    """Read at most the first 33 bytes (PNG signature + IHDR) of a listed frame member."""
    try:
        if source[0] == "dir":
            p = Path(source[1]) / rel_posix
            with open(p, "rb") as fh:
                return fh.read(33)
        if source[0] == "tar":
            loc = source[2].get(rel_posix)
            if loc is None:
                return b""
            off, sz = loc
            with open(source[1], "rb") as tf:
                tf.seek(off)
                return tf.read(min(33, sz))
    except Exception:
        return b""
    return b""


_AUX_SIZE_EXCLUDED_CHANNELS = frozenset({
    "dynamic_mask",
    "right_dynamic_mask",
    "ui_layer",
    "right_ui_layer",
    "ui",
    "right_ui",
    "thumbnail",
    "thumb",
    "preview",
    "right_thumbnail",
    "right_thumb",
    "right_preview",
})


def _is_dynamic_mask_item(ch, rel):
    ch_l = str(ch or "").lower()
    bname = PurePosixPath(str(rel or "")).name.lower()
    return ch_l in ("dynamic_mask", "right_dynamic_mask") or bname in DYNAMIC_MASK_NAMES


def _is_aux_size_excluded_item(ch, rel, item=None):
    """Return True for auxiliary/sidecar channels that must never override or relax primary render dimensions."""
    ch_l = str(ch or "").lower()
    ch_base = ch_l[6:] if ch_l.startswith("right_") else (ch_l[5:] if ch_l.startswith("left_") else ch_l)
    pp = PurePosixPath(str(rel or ""))
    bname = pp.name.lower()
    stem = pp.stem.lower()
    stem_base = stem[6:] if stem.startswith("right_") else (stem[5:] if stem.startswith("left_") else stem)
    if (
        ch_l in _AUX_SIZE_EXCLUDED_CHANNELS
        or ch_base in _AUX_SIZE_EXCLUDED_CHANNELS
        or stem in _AUX_SIZE_EXCLUDED_CHANNELS
        or stem_base in _AUX_SIZE_EXCLUDED_CHANNELS
    ):
        return True
    if bname in DYNAMIC_MASK_NAMES or bname in ALPHA_EXEMPT_NAMES:
        return True
    if ch_l.endswith("_alpha") or bname.endswith("_alpha.png"):
        return True
    if isinstance(item, dict) and bool(item.get("raw_channel")):
        return True
    return False


def _item_is_right_eye(ch, rel=""):
    ch_l = str(ch or "").lower()
    if ch_l.startswith("right_"):
        return True
    bname = PurePosixPath(str(rel or "")).name.lower() if rel else ""
    return bname.startswith("right_")


def _extract_item_explicit_size(item):
    sz = item.get("size") if isinstance(item, dict) else None
    if isinstance(sz, list) and len(sz) == 2:
        try:
            w, h = int(sz[0]), int(sz[1])
            if w > 0 and h > 0:
                return (w, h)
        except Exception:
            pass
    return None


def _read_png_ihdr_size_cached(source, rel, hdr_cache):
    """Return (w, h) from 33-byte PNG IHDR using per-frame header cache (at most 1 read per file)."""
    if not source or not rel or not rel.lower().endswith(".png"):
        return None
    if rel in hdr_cache:
        return hdr_cache[rel]
    hdr = _read_png_header_33(source, rel)
    info = _png_ihdr_info(hdr)
    res = (info[0], info[1]) if (info is not None and info[0] > 0 and info[1] > 0) else None
    hdr_cache[rel] = res
    return res


def _resolve_frame_tier_eye_sizes(source, members, *, is_right, hdr_cache):
    """Resolve authoritative (w, h) set for one tier on one frame for the requested eye.

    Precedence:
      1. Corresponding-eye canonical primary key ``tonemapped`` (``right_tonemapped`` when ``is_right``):
         explicit manifest ``size`` first, else its readable 33-byte PNG IHDR. Only if the canonical
         key is absent/unusable, fall back to non-auxiliary same-eye items named ``<prim>.png``.
      2. If ``is_right`` and ``right_tonemapped`` is absent/unusable, left ``tonemapped`` with the same rules.
      3. Non-auxiliary core render channels (same-eye preferred; excluding masks, UI, thumbnails,
         previews, and ``*_alpha``/``raw_channel`` sidecars): explicit ``size`` first, else readable PNG IHDR.
    """
    if not isinstance(members, dict):
        return set()

    def _resolve_items_size(items):
        if not items:
            return set()
        exp = {s for _, it in items for s in (_extract_item_explicit_size(it),) if s is not None}
        if exp:
            return exp
        return {s for rel, _ in items for s in (_read_png_ihdr_size_cached(source, rel, hdr_cache),) if s is not None}

    primary_order = ("right_tonemapped", "tonemapped") if is_right else ("tonemapped",)
    for prim_ch in primary_order:
        prim_key_items = []
        prim_fname_items = []
        for ch, item in members.items():
            if not isinstance(item, dict):
                continue
            ch_l = str(ch or "").lower()
            rel = PurePosixPath(str(item.get("file") or "")).as_posix() if item.get("file") else ""
            bname = PurePosixPath(rel).name.lower() if rel else ""
            if ch_l == prim_ch:
                if not item.get("raw_channel") and not bname.endswith("_alpha.png"):
                    prim_key_items.append((rel, item))
                continue
            if _is_aux_size_excluded_item(ch, rel, item):
                continue
            if bname == f"{prim_ch}.png":
                if prim_ch == "tonemapped" and ch_l.startswith("right_"):
                    continue
                if prim_ch == "right_tonemapped" and (ch_l == "tonemapped" or ch_l.startswith("left_")):
                    continue
                prim_fname_items.append((rel, item))
        res = _resolve_items_size(prim_key_items)
        if res:
            return res
        res = _resolve_items_size(prim_fname_items)
        if res:
            return res

    right_core = []
    left_core = []
    for ch, item in members.items():
        if not isinstance(item, dict):
            continue
        rel = PurePosixPath(str(item.get("file") or "")).as_posix() if item.get("file") else ""
        if _is_aux_size_excluded_item(ch, rel, item):
            continue
        if _item_is_right_eye(ch, rel):
            right_core.append((rel, item))
        else:
            left_core.append((rel, item))
    for group in ((right_core, left_core) if is_right else (left_core,)):
        res = _resolve_items_size(group)
        if res:
            return res

    return set()


class _LayeredTierSizes:
    """Zero-copy read-only lookup preferring per-frame tier sizes with O(1) fallback to global tier sizes."""

    __slots__ = ("_frame", "_global")

    def __init__(self, frame_map, global_map):
        self._frame = frame_map
        self._global = global_map

    def get(self, tier, default=None):
        val = self._frame.get(tier)
        if val:
            return val
        return self._global.get(tier, default)

    def __getitem__(self, tier):
        val = self._frame.get(tier)
        if val:
            return val
        return self._global[tier]


def _build_all_tier_sizes(frames):
    """Build per-frame and aggregated global authoritative tier size maps in a single linear pass.

    Returns ``(frame_left_maps, frame_right_maps, global_left_map, global_right_map)`` with zero
    duplicate PNG header reads across frame-level and global-level lookups.
    """
    frame_left_maps = []
    frame_right_maps = []
    global_left = {}
    global_right = {}
    mask_explicit_left = {}
    mask_explicit_right = {}
    all_tiers = set()

    for f in frames or ():
        source = f.get("source")
        tiers = (f.get("meta") or {}).get("tiers") or {}
        hdr_cache = {}
        fl = {}
        fr = {}
        for tier, members in tiers.items():
            all_tiers.add(tier)
            if not isinstance(members, dict):
                continue
            lsz = _resolve_frame_tier_eye_sizes(source, members, is_right=False, hdr_cache=hdr_cache)
            if lsz:
                fl[tier] = lsz
                global_left.setdefault(tier, set()).update(lsz)
            # Only compute separate right-eye map when tier contains any right_* key or filename; otherwise alias lsz
            has_right_member = any(
                _item_is_right_eye(ch, item.get("file") if isinstance(item, dict) else "")
                for ch, item in members.items()
            )
            rsz = _resolve_frame_tier_eye_sizes(source, members, is_right=True, hdr_cache=hdr_cache) if has_right_member else lsz
            if rsz:
                fr[tier] = rsz
                global_right.setdefault(tier, set()).update(rsz)
            for ch, item in members.items():
                if not isinstance(item, dict):
                    continue
                rel = str(item.get("file") or "")
                if not _is_dynamic_mask_item(ch, rel):
                    continue
                msz = _extract_item_explicit_size(item)
                if msz is not None:
                    ch_l = str(ch or "").lower()
                    bname = PurePosixPath(rel).name.lower()
                    if ch_l == "right_dynamic_mask" or bname == "right_dynamic_mask.png":
                        mask_explicit_right.setdefault(tier, set()).add(msz)
                    else:
                        mask_explicit_left.setdefault(tier, set()).add(msz)
        frame_left_maps.append(fl)
        frame_right_maps.append(fr)

    # Priority 2b: unambiguous WxH tier key names for any tier still missing sizes
    for gmap in (global_left, global_right):
        for tier in all_tiers:
            if gmap.get(tier):
                continue
            m = _TIER_WH_RE.match(str(tier).strip())
            if m:
                w, h = int(m.group(1)), int(m.group(2))
                if w > 0 and h > 0:
                    gmap.setdefault(tier, set()).add((w, h))

    # Priority 3: pure-mask legacy tiers only (no primary/core size/PNG and non-WxH key)
    for gmap, mexp, want_right in (
        (global_left, mask_explicit_left, False),
        (global_right, mask_explicit_right, True),
    ):
        missing = {t for t in all_tiers if not gmap.get(t)}
        for tier in list(missing):
            if mexp.get(tier):
                gmap[tier] = set(mexp[tier])
                missing.discard(tier)
        if not missing:
            continue
        for f in frames or ():
            source = f.get("source")
            if not source:
                continue
            tiers = (f.get("meta") or {}).get("tiers") or {}
            for tier, members in tiers.items():
                if tier not in missing or not isinstance(members, dict):
                    continue
                for ch, item in members.items():
                    if not isinstance(item, dict) or not item.get("file"):
                        continue
                    rel = PurePosixPath(str(item["file"])).as_posix()
                    if not rel.lower().endswith(".png") or not _is_dynamic_mask_item(ch, rel):
                        continue
                    ch_l = str(ch or "").lower()
                    bname = PurePosixPath(rel).name.lower()
                    is_r_mask = (ch_l == "right_dynamic_mask" or bname == "right_dynamic_mask.png")
                    if is_r_mask != want_right:
                        continue
                    try:
                        raw_b = da._read_member_bytes(source, rel)
                        ihdr_ok = _check_png_ihdr_budget(raw_b)
                        if ihdr_ok is None:
                            continue
                        if ihdr_ok[2] == 16:
                            _decode_png_16bit_exact(raw_b)
                        else:
                            _decode_png_pil(raw_b)
                        gmap.setdefault(tier, set()).add((ihdr_ok[0], ihdr_ok[1]))
                    except Exception:
                        continue

    return frame_left_maps, frame_right_maps, global_left, global_right


def _narrow_tiers_by_size(candidates, tier_sizes, img_size):
    """Filter candidate tiers to those matching declared (w, h) when img_size is known."""
    if not img_size or not candidates:
        return set(candidates)
    return {t for t in candidates if img_size in tier_sizes.get(t, ())}


def _tier_contradicts_size(tier, tier_sizes, img_size):
    """Return True when ``tier`` has declared reference sizes and ``img_size`` matches none of them."""
    if not img_size:
        return False
    ts = tier_sizes.get(tier)
    return bool(ts) and (img_size not in ts)


def _infer_unlisted_png_tier(
    rel,
    frame_dir_to_tiers,
    global_dir_to_tiers,
    frame_tier_keys,
    global_tier_keys,
    tier_sizes,
    *,
    img_size=None,
):
    """Infer ``(tier, conflict_detail)`` for an unlisted PNG without letting distant ancestors
    override closer/exact directory evidence.

    When ``img_size`` is ``None`` (used for all non-mask channels such as ``ui_layer.png``),
    pure path/directory ownership is preserved without reassigning tiers by image dimensions.
    """
    pp = PurePosixPath(rel)
    parts = pp.parts[:-1]
    fallback = parts[0] if parts else ""
    all_tiers = set(frame_tier_keys) | set(global_tier_keys)
    candidates = set(frame_tier_keys) if frame_tier_keys else set(global_tier_keys)
    # For dynamic_mask (img_size supplied), never let another frame's undeclared tiers
    # hijack global directory/path/subtree/ancestor lookups when this frame declares tiers.
    restrict_global = (img_size is not None) and bool(frame_tier_keys)
    allowed = set(frame_tier_keys) if restrict_global else None

    ancestors = []
    cur = pp.parent
    while True:
        s = cur.as_posix()
        s = "" if s == "." else s
        ancestors.append(s)
        if not s:
            break
        cur = cur.parent

    exact_parent = ancestors[0]

    # 1. Exact parent directory match: frame-local first, then dataset-global (intersected with allowed for masks)
    for is_global, dmap in ((False, frame_dir_to_tiers), (True, global_dir_to_tiers)):
        tset = dmap.get(exact_parent)
        if tset and is_global and allowed is not None:
            tset = tset & allowed
        if tset:
            if len(tset) == 1:
                cand = next(iter(tset))
                if _tier_contradicts_size(cand, tier_sizes, img_size):
                    return cand, f"{rel} 所在目录 {exact_parent!r} 对应档位 {cand!r} 与实际尺寸 {list(img_size)} 冲突"
                return cand, None
            narrowed = _narrow_tiers_by_size(tset, tier_sizes, img_size)
            if len(narrowed) == 1:
                return next(iter(narrowed)), None
            return fallback, f"{rel} 所在目录 {exact_parent!r} 同时包含多个档位 {sorted(tset)}，无法唯一归属"

    # 2. Explicit tier name component in directory path, cross-checked against actual image size
    path_pool = candidates if restrict_global else all_tiers
    unique_path_tiers = sorted({p for p in parts if p in path_pool})
    if len(unique_path_tiers) == 1:
        cand = unique_path_tiers[0]
        if _tier_contradicts_size(cand, tier_sizes, img_size):
            return cand, f"{rel} 路径片段指向档位 {cand!r} 但实际尺寸 {list(img_size)} 与该档位声明尺寸冲突"
        return cand, None
    if len(unique_path_tiers) > 1:
        narrowed = _narrow_tiers_by_size(unique_path_tiers, tier_sizes, img_size)
        if len(narrowed) == 1:
            return next(iter(narrowed)), None
        return fallback, f"{rel} 路径包含多个冲突档位片段 {unique_path_tiers}，无法唯一归属"

    # 3. Direct descendant subtree match under exact_parent (e.g. unlisted in tiers/hi/ while listed in tiers/hi/visual/)
    if exact_parent:
        sub_prefix = exact_parent + "/"
        for is_global, dmap in ((False, frame_dir_to_tiers), (True, global_dir_to_tiers)):
            sub_tiers = set()
            for dpath, tset in dmap.items():
                if dpath.startswith(sub_prefix):
                    sub_tiers.update(tset)
            if is_global and allowed is not None:
                sub_tiers &= allowed
            if len(sub_tiers) == 1:
                cand = next(iter(sub_tiers))
                if not _tier_contradicts_size(cand, tier_sizes, img_size):
                    return cand, None
            elif len(sub_tiers) > 1:
                narrowed = _narrow_tiers_by_size(sub_tiers, tier_sizes, img_size)
                if len(narrowed) == 1:
                    return next(iter(narrowed)), None

    # 4. Level-by-level ancestor walk (closest ancestor first; frame-local then global at each depth)
    for anc in ancestors[1:]:
        for is_global, dmap in ((False, frame_dir_to_tiers), (True, global_dir_to_tiers)):
            tset = dmap.get(anc)
            if tset and is_global and allowed is not None:
                tset = tset & allowed
            if not tset:
                continue
            if len(tset) == 1:
                cand = next(iter(tset))
                if _tier_contradicts_size(cand, tier_sizes, img_size):
                    size_hits = sorted(_narrow_tiers_by_size(candidates, tier_sizes, img_size))
                    if len(size_hits) == 1:
                        return size_hits[0], None
                    return fallback, f"{rel} 祖先目录 {anc!r} 对应档位 {cand!r} 与实际尺寸 {list(img_size)} 冲突"
                return cand, None
            narrowed = _narrow_tiers_by_size(tset, tier_sizes, img_size)
            if len(narrowed) == 1:
                return next(iter(narrowed)), None
            return fallback, f"{rel} 祖先目录 {anc!r} 同时包含多个档位 {sorted(tset)}，无法唯一归属"

    # 5. Partition current frame's declared candidate tiers by size evidence (only when img_size was supplied)
    if img_size:
        matched = sorted(t for t in candidates if tier_sizes.get(t) and img_size in tier_sizes[t])
        unknown = sorted(t for t in candidates if not tier_sizes.get(t))
        if len(matched) == 1:
            return matched[0], None
        if len(matched) >= 2:
            return fallback, f"{rel} 实际尺寸 {list(img_size)} 同时匹配多个档位 {matched}，无法唯一归属"
        if len(unknown) == 1:
            # All other candidate tiers on this frame are ruled out by size; deterministically assign to the sole unknown tier.
            return unknown[0], None
        if not unknown and candidates:
            # Every candidate tier on this frame has known size evidence and none matched -> fail-closed!
            return fallback, f"{rel} 实际尺寸 {list(img_size)} 与当前帧任何已声明档位尺寸均不匹配"

    return fallback, None


def _collect_frame_issues(violations):
    """Build untruncated {frame_name: [kind, ...]} map from a gate's full violations list."""
    issues = {}
    for v in violations:
        if not isinstance(v, dict):
            continue
        kind = str(v.get("kind") or "").strip()
        if not kind:
            continue
        for fname in qa._extract_frame_names_from_violation(v):
            bucket = issues.setdefault(fname, [])
            if kind not in bucket:
                bucket.append(kind)
    return issues


def evaluate_grt1_png_alpha(
    frames,
    *,
    max_alpha_black_mae=DEFAULT_MAX_ALPHA_BLACK_MAE,
    ui_layer_max_opaque_frac=DEFAULT_UI_LAYER_MAX_OPAQUE_FRAC,
    ui_layer_min_transparent_frac=DEFAULT_UI_LAYER_MIN_TRANSPARENT_FRAC,
    ui_layer_min_nonzero_alpha_frac=DEFAULT_UI_LAYER_MIN_NONZERO_ALPHA_FRAC,
    albedo_max_black_blob_frac=DEFAULT_ALBEDO_MAX_BLACK_BLOB_FRAC,
    albedo_max_black_frac=DEFAULT_ALBEDO_MAX_BLACK_FRAC,
    tm_max_black_blob_frac=DEFAULT_TM_MAX_BLACK_BLOB_FRAC,
    tm_max_black_frac=DEFAULT_TM_MAX_BLACK_FRAC,
    dynamic_mask_min_baseline_median=DEFAULT_DYNAMIC_MASK_MIN_BASELINE_MEDIAN,
    dynamic_mask_dropout_rel_ratio=DEFAULT_DYNAMIC_MASK_DROPOUT_REL_RATIO,
    dynamic_mask_dropout_max_abs_frac=DEFAULT_DYNAMIC_MASK_DROPOUT_MAX_ABS_FRAC,
):
    """Zero-tolerance PNG Alpha / ui_layer 3D bleed / degenerate sidecar / non-sky pure-black hole / dynamic_mask dropout gate."""
    checked = 0
    violations = []
    tar_png_map = _tar_unlisted_pngs_by_frame(frames)
    frame_uids = qa.assign_unique_frame_uids(frames) if frames else []
    global_dir_to_tiers = {}
    global_tier_keys = set()
    for f in frames:
        ftiers = f["meta"].get("tiers") or {}
        global_tier_keys.update(ftiers.keys())
        for parent_dir, tset in _build_dir_to_tiers_map(ftiers).items():
            global_dir_to_tiers.setdefault(parent_dir, set()).update(tset)
    frame_left_sizes, frame_right_sizes, global_left_sizes, global_right_sizes = _build_all_tier_sizes(frames)
    dm_groups = {}  # (ch_norm, tier, size_subkey) -> list of exact-fraction records
    dm_checked = 0

    for f_idx, f in enumerate(frames):
        raw_name = f["name"]
        name = f.get("_uid") or frame_uids[f_idx]
        source = f["source"]
        tiers = f["meta"].get("tiers") or {}
        frame_dir_to_tiers = _build_dir_to_tiers_map(tiers)
        frame_tier_keys = set(tiers.keys())
        effective_left_sizes = _LayeredTierSizes(frame_left_sizes[f_idx], global_left_sizes)
        effective_right_sizes = _LayeredTierSizes(frame_right_sizes[f_idx], global_right_sizes)
        seen_rel = set()
        depth_cache = {}  # (tier, dch) -> non_sky_mask or None

        def _get_non_sky(tier_key, is_right):
            dch = "right_depth" if is_right else "depth"
            ck = (tier_key, dch)
            if ck in depth_cache:
                return depth_cache[ck]
            mask = None
            if OpenEXR is not None and tier_key in tiers and dch in tiers[tier_key]:
                drel = PurePosixPath(str(tiers[tier_key][dch].get("file") or "")).as_posix()
                if drel.lower().endswith(".exr"):
                    try:
                        darr = _read_depth_array(source, drel)
                        mask = _non_sky_mask_from_depth(darr)
                    except Exception:
                        mask = None
            depth_cache[ck] = mask
            return mask

        # 1. All PNGs listed in frame.json
        rel_list = []
        for tier, members in tiers.items():
            for ch, item in members.items():
                rel = PurePosixPath(item["file"]).as_posix()
                if rel.lower().endswith(".png"):
                    rel_list.append((tier, ch, rel, None, item))
                    seen_rel.add(rel)

        # 2. Also scan any unlisted PNGs on disk in dir mode or archive members in tar mode (zero-trust parity)
        if source[0] == "dir":
            fdir = Path(source[1])
            for png_p in _iter_dir_frame_pngs(fdir):
                rel = png_p.relative_to(fdir).as_posix()
                if rel not in seen_rel:
                    rel_list.append((None, png_p.stem.lower(), rel, None, None))
                    seen_rel.add(rel)
        elif source[0] == "tar":
            tar_key = f["tar_prefix"] if "tar_prefix" in f else raw_name
            for rel, off, sz in tar_png_map.get((source[1], tar_key), ()):
                if rel not in seen_rel:
                    rel_list.append((None, PurePosixPath(rel).stem.lower(), rel, (source[1], off, sz), None))
                    seen_rel.add(rel)

        for tier, ch, rel, tar_loc, item in rel_list:
            bname = PurePosixPath(rel).name.lower()
            checked += 1
            if tar_loc is not None:
                tp, off, sz = tar_loc
                with open(tp, "rb") as tf:
                    tf.seek(off)
                    raw_bytes = tf.read(sz)
            else:
                raw_bytes = da._read_member_bytes(source, rel)

            ihdr = _png_ihdr_info(raw_bytes)
            img_size = (ihdr[0], ihdr[1]) if (ihdr is not None and ihdr[0] > 0 and ihdr[1] > 0) else None
            is_dm = (ch in ("dynamic_mask", "right_dynamic_mask")) or (bname in DYNAMIC_MASK_NAMES)
            is_right_dm = (ch == "right_dynamic_mask" or bname == "right_dynamic_mask.png")
            eff_sizes_for_eye = effective_right_sizes if is_right_dm else effective_left_sizes
            tier_conflict = None
            if tier is None:
                # Non-mask channels strictly preserve path/directory tier ownership (never reassigned by own size)
                tier, tier_conflict = _infer_unlisted_png_tier(
                    rel,
                    frame_dir_to_tiers,
                    global_dir_to_tiers,
                    frame_tier_keys,
                    global_tier_keys,
                    eff_sizes_for_eye,
                    img_size=(img_size if is_dm else None),
                )
            elif is_dm and _tier_contradicts_size(tier, eff_sizes_for_eye, img_size):
                tier_conflict = f"{rel} 归属档位 {tier!r} 但实际尺寸 {list(img_size)} 与本帧对应眼主图权威尺寸冲突"

            # A. ui_layer.png / right_ui_layer.png: NO unconditional exemption — enforce RGBA & block 3D bleed / empty matte
            if bname in ALPHA_EXEMPT_NAMES:
                orig_mode, has_alpha, arr = _decode_png_pil(raw_bytes)
                if not has_alpha or arr.ndim != 3 or arr.shape[2] != 4:
                    violations.append({
                        "frame": name,
                        "tier": tier,
                        "channel": ch,
                        "file": rel,
                        "kind": "ui_layer_not_rgba",
                        "mode": orig_mode,
                        "detail": f"{rel} ({orig_mode}) 必须为 RGBA PNG",
                    })
                    continue
                alpha = arr[..., 3]
                opaque_frac = float((alpha >= 250).mean())
                trans_frac = float((alpha == 0).mean())
                nonzero_frac = float((alpha > 0).mean())
                if opaque_frac > ui_layer_max_opaque_frac or trans_frac < ui_layer_min_transparent_frac:
                    violations.append({
                        "frame": name,
                        "tier": tier,
                        "channel": ch,
                        "file": rel,
                        "kind": "ui_layer_3d_bleed_excessive_opacity",
                        "opaque_frac": round(opaque_frac, 4),
                        "transparent_frac": round(trans_frac, 4),
                        "detail": (
                            f"{rel} 疑似渗透 3D 场景：不透明占比={opaque_frac*100:.1f}% (>{ui_layer_max_opaque_frac*100:.0f}%) "
                            f"或透明背景占比={trans_frac*100:.1f}% (<{ui_layer_min_transparent_frac*100:.0f}%)"
                        ),
                    })
                elif nonzero_frac < ui_layer_min_nonzero_alpha_frac:
                    violations.append({
                        "frame": name,
                        "tier": tier,
                        "channel": ch,
                        "file": rel,
                        "kind": "ui_layer_all_transparent",
                        "nonzero_alpha_frac": round(nonzero_frac, 6),
                        "detail": f"{rel} Alpha 几乎全透明 (A>0 占比={nonzero_frac*100:.4f}%)",
                    })
                # Dimension consistency vs sibling tonemapped if listed
                sib_tm = (tiers.get(tier) or {}).get("right_tonemapped" if bname.startswith("right_") else "tonemapped")
                if isinstance(sib_tm, dict) and isinstance(sib_tm.get("size"), list) and len(sib_tm["size"]) == 2:
                    exp_w, exp_h = int(sib_tm["size"][0]), int(sib_tm["size"][1])
                    if (arr.shape[1], arr.shape[0]) != (exp_w, exp_h):
                        violations.append({
                            "frame": name,
                            "tier": tier,
                            "channel": ch,
                            "file": rel,
                            "kind": "ui_layer_size_mismatch",
                            "detail": f"{rel} 尺寸 {[arr.shape[1], arr.shape[0]]} 与同档 tonemapped {[exp_w, exp_h]} 不一致",
                        })
                continue

            # B. *_alpha.png sidecar: require 8-bit grayscale L, non-constant (reject all-zero / constant degenerate sidecars)
            is_sidecar = bname.endswith("_alpha.png") or (isinstance(item, dict) and bool(item.get("raw_channel")))
            if is_sidecar:
                raw_mode, raw_arr = _decode_png_raw_pil(raw_bytes)
                if raw_mode != "L" or raw_arr.ndim != 2 or raw_arr.dtype != np.uint8:
                    violations.append({
                        "frame": name,
                        "tier": tier,
                        "channel": ch,
                        "file": rel,
                        "kind": "alpha_sidecar_invalid_mode",
                        "mode": raw_mode,
                        "detail": f"{rel} sidecar 须为 8-bit 灰度 L，实际 mode={raw_mode} shape={list(raw_arr.shape)}",
                    })
                else:
                    amin, amax = int(raw_arr.min()), int(raw_arr.max())
                    if amin == amax and amin in (0, 255):
                        violations.append({
                            "frame": name,
                            "tier": tier,
                            "channel": ch,
                            "file": rel,
                            "kind": "degenerate_constant_alpha_sidecar",
                            "constant_value": amin,
                            "detail": f"{rel} 灰度 sidecar 全图常值 ({amin})，export_compact 绝不会为全 0/255 生成 sidecar，疑似退化/清零损坏",
                        })
                    parent_ch = (item.get("raw_channel") if isinstance(item, dict) else None) or ch[:-6]
                    parent_item = (tiers.get(tier) or {}).get(parent_ch)
                    if isinstance(parent_item, dict) and isinstance(parent_item.get("size"), list) and len(parent_item["size"]) == 2:
                        pw, ph = int(parent_item["size"][0]), int(parent_item["size"][1])
                        if (raw_arr.shape[1], raw_arr.shape[0]) != (pw, ph):
                            violations.append({
                                "frame": name,
                                "tier": tier,
                                "channel": ch,
                                "file": rel,
                                "kind": "alpha_sidecar_size_mismatch",
                                "detail": f"{rel} sidecar 尺寸 {[raw_arr.shape[1], raw_arr.shape[0]]} 与主通道 {[pw, ph]} 不一致",
                            })
                continue

            # C. All other PNGs: strictly forbid RGBA / alpha channel
            if is_dm:
                dm_checked += 1
            if is_dm and tier_conflict:
                violations.append({
                    "frame": name,
                    "tier": tier,
                    "channel": ch,
                    "file": rel,
                    "kind": "dynamic_mask_ambiguous_tier",
                    "detail": tier_conflict,
                })
            if is_dm:
                try:
                    ihdr_checked = _check_png_ihdr_budget(raw_bytes)
                    if ihdr_checked is None:
                        raise ValueError("缺少合法 PNG 签名或 IHDR 块")
                except Exception as exc:
                    dm_err_kind = "dynamic_mask_unreadable_16bit" if (ihdr is not None and ihdr[2] == 16) else "dynamic_mask_corrupt_png"
                    violations.append({
                        "frame": name,
                        "tier": tier,
                        "channel": ch,
                        "file": rel,
                        "kind": dm_err_kind,
                        "detail": f"{rel} 动态掩码非合法 PNG 或超出像素/字节解码预算，拒绝解码: {exc}",
                    })
                    continue
            try:
                orig_mode, has_alpha, arr = _decode_png_pil(raw_bytes)
            except Exception as exc:
                if is_dm:
                    dm_err_kind = "dynamic_mask_unreadable_16bit" if (ihdr is not None and ihdr[2] == 16) else "dynamic_mask_corrupt_png"
                    violations.append({
                        "frame": name,
                        "tier": tier,
                        "channel": ch,
                        "file": rel,
                        "kind": dm_err_kind,
                        "detail": f"{rel} 动态掩码 PNG 损坏或截断，无法解码: {exc}",
                    })
                    continue
                raise
            if has_alpha:
                rgb = arr[..., :3]
                alpha = arr[..., 3]
                a_min = int(alpha.min())
                lt255_frac = float((alpha < 255).mean())
                comp = _rgba_over_black_rgb(arr)
                mae = float(np.abs(comp.astype(np.float32) - rgb.astype(np.float32)).mean() / 255.0)
                if a_min < 255 or mae > max_alpha_black_mae:
                    violations.append({
                        "frame": name,
                        "tier": tier,
                        "channel": ch,
                        "file": rel,
                        "kind": "alpha_blackblock_risk",
                        "mode": orig_mode,
                        "alpha_min": a_min,
                        "alpha_lt255_pct": round(lt255_frac * 100.0, 4),
                        "rgba_over_black_mae": round(mae, 6),
                        "detail": (
                            f"{rel} ({orig_mode}) 存在非 255 Alpha (min={a_min}, "
                            f"A<255占比={lt255_frac*100:.2f}%, 叠黑底MAE={mae:.5f})，普通看图器/下游导入将出现黑块镂空"
                        ),
                    })
                else:
                    violations.append({
                        "frame": name,
                        "tier": tier,
                        "channel": ch,
                        "file": rel,
                        "kind": "forbid_rgba_alpha_channel",
                        "mode": orig_mode,
                        "alpha_min": a_min,
                        "alpha_lt255_pct": 0.0,
                        "rgba_over_black_mae": 0.0,
                        "detail": f"{rel} ({orig_mode}) 禁止携带 Alpha/RGBA 通道（除 ui_layer.png 外一律须为纯 RGB/灰度 PNG）",
                    })

            # D. All-black & non-sky local pure-black hole checks on visual RGB channels
            if ch in ("tonemapped", "right_tonemapped", "albedo", "right_albedo"):
                rgb_vis = _rgba_over_black_rgb(arr)
                if int(rgb_vis.max()) == 0:
                    violations.append({
                        "frame": name,
                        "tier": tier,
                        "channel": ch,
                        "file": rel,
                        "kind": "consumer_all_black",
                        "detail": f"{rel} 按消费者叠黑底渲染后全黑",
                    })
                else:
                    pure_black = (rgb_vis[..., 0] <= 2) & (rgb_vis[..., 1] <= 2) & (rgb_vis[..., 2] <= 2)
                    if pure_black.any():
                        non_sky = _get_non_sky(tier, ch.startswith("right_"))
                        if non_sky is not None and non_sky.shape == pure_black.shape and non_sky.any():
                            eff_black = pure_black & non_sky
                            black_frac = float(eff_black.sum()) / float(non_sky.sum())
                        else:
                            eff_black = pure_black
                            black_frac = float(eff_black.mean())
                        blob_frac = _largest_blob_frac(eff_black) if black_frac >= 0.05 else 0.0
                        if ch in ("albedo", "right_albedo"):
                            if blob_frac >= albedo_max_black_blob_frac or black_frac >= albedo_max_black_frac:
                                violations.append({
                                    "frame": name,
                                    "tier": tier,
                                    "channel": ch,
                                    "file": rel,
                                    "kind": "local_pure_black_hole",
                                    "non_sky_black_frac": round(black_frac, 4),
                                    "max_black_blob_frac": round(blob_frac, 4),
                                    "detail": (
                                        f"{rel} 检出非天空纯黑洞 (RGB<=2 占比={black_frac*100:.1f}%, "
                                        f"最大连通黑块={blob_frac*100:.1f}%)"
                                    ),
                                })
                        else:
                            mean_luma = float(_rgb_to_luma(rgb_vis).mean())
                            if (blob_frac >= tm_max_black_blob_frac and mean_luma >= 25.0) or black_frac >= tm_max_black_frac:
                                violations.append({
                                    "frame": name,
                                    "tier": tier,
                                    "channel": ch,
                                    "file": rel,
                                    "kind": "local_pure_black_hole",
                                    "non_sky_black_frac": round(black_frac, 4),
                                    "max_black_blob_frac": round(blob_frac, 4),
                                    "mean_luma": round(mean_luma, 2),
                                    "detail": (
                                        f"{rel} 检出非天空局部纯黑洞/大面积死黑 (RGB<=2 占比={black_frac*100:.1f}%, "
                                        f"最大连通黑块={blob_frac*100:.1f}%, mean_luma={mean_luma:.1f})"
                                    ),
                                })

            # E. dynamic_mask / right_dynamic_mask: collect exact non-zero fractions for dataset-baseline dropout check
            if is_dm:
                nz_mask = None
                if ihdr is not None and ihdr[2] == 16:
                    try:
                        nz_mask = _dynamic_mask_nonzero_mask_16bit(raw_bytes)
                    except Exception as exc:
                        violations.append({
                            "frame": name,
                            "tier": tier,
                            "channel": ch,
                            "file": rel,
                            "kind": "dynamic_mask_unreadable_16bit",
                            "detail": f"{rel} 16-bit PNG 无损解码失败，拒绝静默降位统计: {exc}",
                        })
                elif has_alpha:
                    vis_dm = _rgba_over_black_rgb(arr)
                    nz_mask = np.any(vis_dm > 0, axis=-1)
                else:
                    try:
                        raw_mode, raw_dm = _decode_png_raw_pil(raw_bytes)
                    except Exception as exc:
                        violations.append({
                            "frame": name,
                            "tier": tier,
                            "channel": ch,
                            "file": rel,
                            "kind": "dynamic_mask_corrupt_png",
                            "detail": f"{rel} 动态掩码 PNG 原始解码失败: {exc}",
                        })
                    else:
                        if raw_mode == "P":
                            nz_mask = np.any(arr > 0, axis=-1)
                        else:
                            nz_mask = (raw_dm > 0) if raw_dm.ndim == 2 else np.any(raw_dm > 0, axis=-1)
                if nz_mask is not None:
                    nz_count = int(nz_mask.sum())
                    tot_px = int(nz_mask.size)
                    if tot_px > 0 and not tier_conflict:
                        # Conflicting records are already flagged as dynamic_mask_ambiguous_tier and MUST NOT pollute baselines.
                        ch_norm = "right_dynamic_mask" if (ch == "right_dynamic_mask" or bname == "right_dynamic_mask.png") else "dynamic_mask"
                        # Structured 3-tuple key: known-size tiers use size_subkey=None; unknown-size tiers use (w, h).
                        # Avoids string-concatenation collisions with literal tier names such as "hi@160x80".
                        size_subkey = (img_size if (not eff_sizes_for_eye.get(tier) and img_size is not None) else None)
                        dm_groups.setdefault((ch_norm, tier, size_subkey), []).append({
                            "frame": name,
                            "tier": tier,
                            "channel": ch,
                            "file": rel,
                            "listed": (item is not None),
                            "nonzero_count": nz_count,
                            "total_pixels": tot_px,
                            "nonzero_frac": Fraction(nz_count, tot_px),
                        })

    # Dataset-wide dynamic_mask all-zero / severe-dropout check (exact rational comparisons, zero IEEE-754 drift).
    # Compute the per-(channel, tier, size_subkey) median over ONE canonical sample per unique frame UID (preferring listed
    # manifest entries) so extra unlisted copies in a frame directory cannot dilute the baseline; then evaluate
    # EVERY mask record (both listed and extra unlisted copies) against that authoritative baseline.
    min_med_exact = Fraction(str(dynamic_mask_min_baseline_median))
    rel_ratio_exact = Fraction(str(dynamic_mask_dropout_rel_ratio))
    max_abs_exact = Fraction(str(dynamic_mask_dropout_max_abs_frac))
    dm_baselines = {}
    for gkey in sorted(dm_groups, key=lambda k: (k[0], k[1], 0 if k[2] is None else 1, k[2] or (0, 0))):
        ch_norm, tier, size_subkey = gkey
        group = dm_groups[gkey]
        by_frame = {}
        for rec in group:
            by_frame.setdefault(rec["frame"], []).append(rec)
        canonical_fracs = []
        for fuid in sorted(by_frame):
            cands = by_frame[fuid]
            cands_sorted = sorted(
                cands,
                key=lambda r: (
                    0 if r["listed"] else 1,
                    0 if r["channel"] == ch_norm else 1,
                    len(PurePosixPath(r["file"]).parts),
                    r["file"],
                ),
            )
            canonical_fracs.append(cands_sorted[0]["nonzero_frac"])
        sorted_fracs = sorted(canonical_fracs)
        m = len(sorted_fracs)
        med_exact = sorted_fracs[m // 2] if (m % 2 == 1) else (sorted_fracs[m // 2 - 1] + sorted_fracs[m // 2]) / 2
        if size_subkey is None:
            base_key = f"{ch_norm}@{tier}" if tier else ch_norm
        else:
            w_s, h_s = size_subkey
            base_key = f"{ch_norm}@{tier}[size={w_s}x{h_s}]" if tier else f"{ch_norm}[size={w_s}x{h_s}]"
        report_key = base_key
        if report_key in dm_baselines:
            suffix = 2
            while f"{base_key}#{suffix}" in dm_baselines:
                suffix += 1
            report_key = f"{base_key}#{suffix}"
        dm_baselines[report_key] = round(float(med_exact), 6)
        if med_exact < min_med_exact:
            continue
        rel_floor_exact = rel_ratio_exact * med_exact
        for rec in group:
            nz_exact = rec["nonzero_frac"]
            if rec["nonzero_count"] == 0:
                violations.append({
                    "frame": rec["frame"],
                    "tier": rec["tier"],
                    "channel": rec["channel"],
                    "file": rec["file"],
                    "kind": "dynamic_mask_all_zero",
                    "nonzero_pixels": 0,
                    "nonzero_frac": 0.0,
                    "baseline_median_frac": round(float(med_exact), 6),
                    "detail": (
                        f"{rec['file']} 动态掩码全零退化 (0.0000%, 同集同档中位基线={float(med_exact)*100:.2f}%)"
                    ),
                })
            elif nz_exact < rel_floor_exact and nz_exact < max_abs_exact:
                violations.append({
                    "frame": rec["frame"],
                    "tier": rec["tier"],
                    "channel": rec["channel"],
                    "file": rec["file"],
                    "kind": "dynamic_mask_severe_dropout",
                    "nonzero_pixels": rec["nonzero_count"],
                    "nonzero_frac": round(float(nz_exact), 6),
                    "baseline_median_frac": round(float(med_exact), 6),
                    "detail": (
                        f"{rec['file']} 动态掩码骤降掉帧 ({float(nz_exact)*100:.4f}% < "
                        f"同集同档中位基线 {float(med_exact)*100:.2f}% 的 {float(rel_ratio_exact)*100:.0f}% "
                        f"且 < {float(max_abs_exact)*100:.2f}%)"
                    ),
                })

    out = {
        "gate": "G-RT1",
        "status": "PASS" if (checked > 0 and not violations) else "FAIL",
        "checked_pngs": checked,
        "dynamic_mask_checked": dm_checked,
        "violation_count": len(violations),
        "violations": violations[:50],
    }
    if dm_baselines:
        out["dynamic_mask_baselines"] = dm_baselines
    fi = _collect_frame_issues(violations)
    if fi:
        out["frame_issues"] = fi
    return out


# ── G-RT2: Depth Normalization & Convention Consistency Gate ──

def _infer_declared_depth_convention(meta, item):
    for raw in (
        (item or {}).get("convention"),
        (item or {}).get("depth_convention"),
        meta.get("depth_convention"),
        (item or {}).get("meaning"),
    ):
        if not isinstance(raw, str):
            continue
        s = raw.lower()
        if "reverse-z" in s or "reverse_z" in s or "reversed-z" in s or "越近越大" in s:
            return "reverse_z"
        if "standard-z" in s or "standard_z" in s or "forward-z" in s or "越远越大" in s:
            return "standard_z"
    return None


def _infer_camera_depth_convention(meta):
    """Cross-check camera_meta.reverse_z and perspective camera_proj ([0,1] clip-space sign) for depth direction."""
    cm = meta.get("camera_meta")
    cm_conv = None
    if isinstance(cm, dict) and isinstance(cm.get("reverse_z"), bool):
        cm_conv = "reverse_z" if cm["reverse_z"] else "standard_z"

    proj_conv = None
    proj = meta.get("camera_proj")
    if proj is not None:
        try:
            P = camera_pose_qc._as_mat4(proj)
            p22, p23, p32, p33 = float(P[2, 2]), float(P[2, 3]), float(P[3, 2]), float(P[3, 3])
            if all(math.isfinite(x) for x in (p22, p23, p32, p33)):
                # Perspective projection with w_clip = -z_eye (P[3,2] ~= -1, P[3,3] ~= 0)
                if abs(p32 + 1.0) < 1e-2 and abs(p33) < 1e-2:
                    if p22 >= -1e-6 and p23 > 1e-5:
                        proj_conv = "reverse_z"
                    elif p22 < -1e-4 and p23 < -1e-5:
                        proj_conv = "standard_z"
        except Exception:
            pass
    return cm_conv, proj_conv


def _infer_empirical_depth_direction(depth):
    """Return ('reverse_z' | 'standard_z' | 'ambiguous', diagnostics)."""
    h, w = depth.shape
    frac_near_0 = float((depth <= 1e-3).mean())
    frac_near_1 = float((depth >= 1.0 - 1e-3).mean())
    p05, p50, p95 = [float(x) for x in np.percentile(depth, [5, 50, 95])]
    top_h = max(1, int(round(h * 0.20)))
    bot_h = max(1, int(round(h * 0.25)))
    top_med = float(np.median(depth[:top_h, :]))
    bot_med = float(np.median(depth[h - bot_h :, :]))

    diag = {
        "min": round(float(depth.min()), 6),
        "max": round(float(depth.max()), 6),
        "p05": round(p05, 5),
        "p50": round(p50, 5),
        "p95": round(p95, 5),
        "frac_near_0": round(frac_near_0, 5),
        "frac_near_1": round(frac_near_1, 5),
        "top_med": round(top_med, 5),
        "bot_med": round(bot_med, 5),
    }

    # 1. Strong far-plane mass indicator (sky / far clip plane)
    if frac_near_1 >= 0.05 and frac_near_0 < 0.005:
        return "standard_z", diag
    if frac_near_0 >= 0.05 and frac_near_1 < 0.005:
        return "reverse_z", diag

    # 2. Strong hyperbolic concentration toward 1.0 or 0.0 (catches skyless indoor/corridor Standard-Z e.g. [0.86, 0.985])
    if p05 >= 0.50 and p50 >= 0.80:
        return "standard_z", diag
    if p95 <= 0.50 and p50 <= 0.20:
        return "reverse_z", diag

    # 3. Directional skew with vertical horizon cue
    if p95 >= 0.985 and p05 >= 0.50 and top_med > bot_med + 0.03:
        return "standard_z", diag
    if p05 <= 0.015 and p95 <= 0.50 and bot_med > top_med + 0.03:
        return "reverse_z", diag

    return "ambiguous", diag


DEPTH_GATE_CHANNELS = ("depth", "right_depth")


def evaluate_grt2_depth(
    frames,
    *,
    expected_convention=DEFAULT_EXPECTED_DEPTH_CONVENTION,
    allow_declared_standard_z=False,
    dataset_role="training",
    max_frames=None,
):
    """Validate depth.exr & right_depth.exr across 100% of frames: [0,1], zero NaN/Inf, explicit/empirical direction."""
    ordered = _order_frames(frames)
    idxs = set(_sample_indices(len(ordered), max_frames) if max_frames and len(ordered) > max_frames else range(len(ordered)))

    checked = 0
    violations = []
    declared_set = set()
    empirical_set = set()
    camera_conv_set = set()
    frame_cam_conv = {}

    # Pass 1: Full-frame metadata consistency across ALL frames (never misses late-frame convention mixing!)
    for f in ordered:
        name = f.get("_uid") or f["name"]
        meta = f["meta"]
        tiers = meta.get("tiers") or {}
        cm_conv, proj_conv = _infer_camera_depth_convention(meta)
        for c in (cm_conv, proj_conv):
            if c is not None:
                camera_conv_set.add(c)
        if cm_conv is not None and proj_conv is not None and cm_conv != proj_conv:
            violations.append({
                "frame": name,
                "kind": "depth_camera_meta_proj_conflict",
                "camera_meta_conv": cm_conv,
                "camera_proj_conv": proj_conv,
                "detail": f"{name}: camera_meta.reverse_z ({cm_conv}) 与 camera_proj ({proj_conv}) 矛盾",
            })

        frame_decls = set()
        for tier in da._sorted_tiers(tiers):
            for dch in DEPTH_GATE_CHANNELS:
                if dch in tiers[tier]:
                    decl = _infer_declared_depth_convention(meta, tiers[tier][dch])
                    if decl is not None:
                        declared_set.add(decl)
                        frame_decls.add(decl)
        if len(frame_decls) > 1:
            violations.append({
                "frame": name,
                "kind": "depth_mixed_conventions_in_frame",
                "declared_set": sorted(frame_decls),
                "detail": f"{name}: 单帧内 depth/right_depth 声明了冲突的深度规范 {sorted(frame_decls)}",
            })
        cam_conv = cm_conv or proj_conv
        frame_cam_conv[name] = cam_conv
        if cam_conv is not None:
            if expected_convention != "explicit":
                target = expected_convention
                if allow_declared_standard_z and (frame_decls == {"standard_z"} or (not frame_decls and cam_conv == "standard_z")):
                    target = "standard_z"
                if cam_conv != target:
                    violations.append({
                        "frame": name,
                        "kind": "depth_camera_convention_mismatch",
                        "expected": target,
                        "camera_conv": cam_conv,
                        "detail": f"{name}: camera_meta/camera_proj 指示深度规范为 {cam_conv}，与交付要求 {target} 不一致",
                    })
            if frame_decls and cam_conv not in frame_decls:
                violations.append({
                    "frame": name,
                    "kind": "depth_declaration_conflicts_camera",
                    "declared": sorted(frame_decls),
                    "camera_conv": cam_conv,
                    "detail": f"{name}: depth 元数据声明 {sorted(frame_decls)} 与 camera_meta/camera_proj ({cam_conv}) 矛盾",
                })

    # Pass 2: Full-frame pixel-level EXR checks on BOTH depth and right_depth (lowest & highest tier)
    if OpenEXR is None:
        out_early = {
            "gate": "G-RT2",
            "status": "SKIP" if not violations else "FAIL",
            "reason": "openexr_not_installed",
            "checked_files": 0,
            "violation_count": len(violations),
            "violations": violations[:50],
        }
        fi_early = _collect_frame_issues(violations)
        if fi_early:
            out_early["frame_issues"] = fi_early
        return out_early

    for idx, f in enumerate(ordered):
        if idx not in idxs:
            continue
        name = f.get("_uid") or f["name"]
        meta = f["meta"]
        source = f["source"]
        tiers = meta.get("tiers") or {}
        if not tiers:
            continue
        cam_conv = frame_cam_conv.get(name)

        for dch in DEPTH_GATE_CHANNELS:
            t_cands = [t for t in da._sorted_tiers(tiers) if dch in tiers[t]]
            if not t_cands:
                continue
            tiers_to_check = sorted({t_cands[0], t_cands[-1]})
            for tier in tiers_to_check:
                item = tiers[tier][dch]
                rel = PurePosixPath(item["file"]).as_posix()
                if not rel.lower().endswith(".exr"):
                    continue
                checked += 1
                try:
                    chans = da._read_exr_from_source(source, rel)
                except Exception as exc:
                    violations.append({
                        "frame": name,
                        "tier": tier,
                        "channel": dch,
                        "file": rel,
                        "kind": "depth_decode_error",
                        "detail": f"{rel} EXR 解码失败: {exc}",
                    })
                    continue
                if "Y" in chans:
                    depth = chans["Y"]
                elif "Z" in chans:
                    depth = chans["Z"]
                else:
                    depth = next(iter(chans.values()))
                depth = np.asarray(depth, dtype=np.float32)

                bad_mask = ~np.isfinite(depth)
                if bad_mask.any():
                    violations.append({
                        "frame": name,
                        "tier": tier,
                        "channel": dch,
                        "file": rel,
                        "kind": "non_finite_depth",
                        "non_finite_count": int(bad_mask.sum()),
                        "detail": f"{rel} 含 {int(bad_mask.sum())} 个 NaN/Inf 像素",
                    })
                    continue

                dmin = float(depth.min())
                dmax = float(depth.max())
                if dmin < -DEPTH_UNIT_TOL or dmax > 1.0 + DEPTH_UNIT_TOL:
                    violations.append({
                        "frame": name,
                        "tier": tier,
                        "channel": dch,
                        "file": rel,
                        "kind": "depth_out_of_range",
                        "min": round(dmin, 6),
                        "max": round(dmax, 6),
                        "detail": f"{rel} 超出归一化范围 [0, 1]: [{dmin:.5f}, {dmax:.5f}]",
                    })
                elif dmax - dmin < 1e-5:
                    violations.append({
                        "frame": name,
                        "tier": tier,
                        "channel": dch,
                        "file": rel,
                        "kind": "depth_constant",
                        "value": round(dmin, 6),
                        "detail": f"{rel} 深度全图常值 ({dmin:.6f})",
                    })

                declared = _infer_declared_depth_convention(meta, item)
                if declared:
                    declared_set.add(declared)
                emp, diag = _infer_empirical_depth_direction(depth)
                if emp != "ambiguous":
                    empirical_set.add(emp)

                if expected_convention == "explicit":
                    if declared is None:
                        violations.append({
                            "frame": name,
                            "tier": tier,
                            "channel": dch,
                            "file": rel,
                            "kind": "depth_convention_undeclared",
                            "detail": f"{rel} 未在 frame.json 中显式声明 depth convention (reverse-Z / standard-Z)",
                        })
                    elif emp != "ambiguous" and emp != declared:
                        violations.append({
                            "frame": name,
                            "tier": tier,
                            "channel": dch,
                            "file": rel,
                            "kind": "depth_direction_contradicts_declaration",
                            "declared": declared,
                            "empirical": emp,
                            "diag": diag,
                            "detail": f"{rel} 声明为 {declared} 但实测深度方向为 {emp}",
                        })
                else:
                    target = expected_convention
                    if allow_declared_standard_z and declared == "standard_z":
                        target = "standard_z"
                    if declared is not None and declared != target:
                        violations.append({
                            "frame": name,
                            "tier": tier,
                            "channel": dch,
                            "file": rel,
                            "kind": "depth_declared_mismatch",
                            "expected": target,
                            "declared": declared,
                            "detail": f"{rel} 声明深度规范 {declared} 与交付要求 {target} 不一致",
                        })
                    if emp != "ambiguous" and emp != target:
                        violations.append({
                            "frame": name,
                            "tier": tier,
                            "channel": dch,
                            "file": rel,
                            "kind": "depth_silent_reversal",
                            "expected": target,
                            "declared": declared,
                            "empirical": emp,
                            "diag": diag,
                            "detail": f"{rel} 检测到静默深度反向：期望 {target}，实测为 {emp} (p05={diag['p05']}, p50={diag['p50']}, p95={diag['p95']})",
                        })
                    elif emp == "ambiguous" and declared is None and cam_conv is None:
                        violations.append({
                            "frame": name,
                            "tier": tier,
                            "channel": dch,
                            "file": rel,
                            "kind": "depth_convention_unverifiable_ambiguous",
                            "expected": target,
                            "diag": diag,
                            "detail": (
                                f"{rel} 深度分布落在无天空/室内模糊区间 (p05={diag['p05']}, p50={diag['p50']}, p95={diag['p95']}) "
                                "且缺少显式 depth_convention / camera_meta.reverse_z / camera_proj 证据，拒绝静默放行"
                            ),
                        })

    # Intra-dataset mixed convention check (across ALL frames' metadata + EXRs)
    if len(declared_set) > 1 or len(empirical_set) > 1 or len(camera_conv_set) > 1:
        violations.append({
            "kind": "depth_mixed_conventions_in_dataset",
            "declared_set": sorted(declared_set),
            "empirical_set": sorted(empirical_set),
            "camera_conv_set": sorted(camera_conv_set),
            "detail": (
                f"同一数据集混用多种深度方向：declared={sorted(declared_set)}, "
                f"empirical={sorted(empirical_set)}, camera={sorted(camera_conv_set)}"
            ),
        })

    if checked == 0 and not violations:
        return {
            "gate": "G-RT2",
            "status": "INCOMPLETE" if dataset_role == "training" else "SKIP",
            "reason": "no_depth_exr_found",
            "checked_files": 0,
            "violation_count": 0,
            "violations": [],
        }

    out = {
        "gate": "G-RT2",
        "status": "PASS" if not violations else "FAIL",
        "checked_files": checked,
        "expected_convention": expected_convention,
        "declared_conventions": sorted(declared_set),
        "empirical_conventions": sorted(empirical_set),
        "camera_conventions": sorted(camera_conv_set),
        "violation_count": len(violations),
        "violations": violations[:50],
    }
    fi = _collect_frame_issues(violations)
    if fi:
        out["frame_issues"] = fi
    return out


# ── G-RT3: Engine Anomaly Zero-Tolerance Gate ──

def _contains_taa_marker(val):
    if isinstance(val, str):
        if TAA_PASS_RE.search(val) and not TAA_BYPASS_RE.search(val):
            return val
        return None
    if isinstance(val, list):
        for item in val:
            hit = _contains_taa_marker(item)
            if hit is not None:
                return hit
        return None
    if isinstance(val, dict):
        # Check explicit enabled flags first
        for k, v in val.items():
            kl = str(k).lower()
            if kl in ("taa", "taa_enabled", "use_taa", "enable_taa") and v is True:
                return f"{k}=True"
            if kl in ("name", "pass", "pass_name", "shader", "stage", "replay", "passes", "post_passes"):
                hit = _contains_taa_marker(v)
                if hit is not None:
                    return hit
        return None
    return None


def _scan_engine_doc(doc, src_label, violations):
    """Recursively inspect a frame.json / f*.replay.json / release-qc.json / report.json document."""
    if not isinstance(doc, dict):
        return

    # 1. Real replay.json manifest inspection: passes is a dict ({gbuffer, tonemap, post, tone_check, ...})
    passes = doc.get("passes")
    if isinstance(passes, dict):
        try:
            mf = beauty_batch.manifest_flag(doc)
        except Exception:
            mf = {}
        nh = mf.get("native_history") or []
        if nh:
            violations.append({
                "source": src_label,
                "kind": "native_history_non_empty",
                "native_history": nh,
                "detail": f"{src_label} replay manifest 检出 native_history={nh}",
            })
        unrep = mf.get("unreplayed") or 0
        if unrep > 0:
            violations.append({
                "source": src_label,
                "kind": "unreplayed_lighting_draws",
                "unreplayed": unrep,
                "detail": f"{src_label} replay manifest 检出 {unrep} 个未重放光照 draw (replayed=false)",
            })
        if mf.get("tone_check"):
            violations.append({
                "source": src_label,
                "kind": "taa_active_flag",
                "detail": f"{src_label} passes.tone_check=True（诊断段读游戏 TAA 输出）",
            })

        # Inspect reads[*].tonemap for hidden native/low-res screen buffers (e.g. 1070x484 fmt=122 kind=native)
        reads = doc.get("reads")
        if isinstance(reads, list) and reads:
            has_tm_reads = any(
                isinstance(te, dict) and isinstance(te.get("tonemap"), list) and len(te["tonemap"]) > 0
                for te in reads
            )
            if has_tm_reads:
                mb_prob = gi_replay.tonemap_motion_blur_problem(doc)
                if mb_prob:
                    violations.append({
                        "source": src_label,
                        "kind": "tonemap_motion_blur_native_read",
                        "detail": f"{src_label}: {mb_prob}",
                    })
                # Also catch ANY screen-proportional native/other buffer read inside reads[*].tonemap
                ref_atts = (passes.get("gbuffer") or []) or (passes.get("tonemap") or [])
                screen_dims = set()
                if ref_atts and isinstance(ref_atts[0], dict):
                    try:
                        aw, ah = int(ref_atts[0].get("w") or 0), int(ref_atts[0].get("h") or 0)
                        if aw >= 4 and ah >= 4:
                            screen_dims = {(aw // k, ah // k) for k in (1, 2, 4, 8)}
                    except (ValueError, TypeError):
                        pass
                screen_dims.add((1070, 484))
                tm_native_hits = set()
                for te in reads:
                    if not isinstance(te, dict):
                        continue
                    for draw in te.get("tonemap") or []:
                        if not isinstance(draw, dict):
                            continue
                        for rd in draw.get("reads") or []:
                            if not isinstance(rd, dict):
                                continue
                            kind = str(rd.get("kind") or "")
                            try:
                                rw, rh = int(rd.get("w") or 0), int(rd.get("h") or 0)
                            except (ValueError, TypeError):
                                continue
                            if kind in ("native", "other") and (rw, rh) in screen_dims:
                                tm_native_hits.add((rw, rh, rd.get("fmt"), kind))
                if tm_native_hits:
                    hits_sorted = sorted(tm_native_hits, key=lambda x: (x[0], x[1], str(x[2]), x[3]))
                    violations.append({
                        "source": src_label,
                        "kind": "tonemap_native_screen_read",
                        "reads": [list(h) for h in hits_sorted],
                        "detail": f"{src_label} reads[*].tonemap 读到游戏原生屏幕比例缓冲: {hits_sorted}",
                    })

    def _walk(obj, path=""):
        if isinstance(obj, dict):
            # native_history != []
            if "native_history" in obj:
                nh = obj["native_history"]
                if isinstance(nh, list) and len(nh) > 0:
                    violations.append({
                        "source": src_label,
                        "path": f"{path}.native_history",
                        "kind": "native_history_non_empty",
                        "value": nh[:10],
                        "detail": f"{src_label} {path}.native_history 非空: {nh[:5]}",
                    })
                elif isinstance(nh, dict) and len(nh) > 0:
                    violations.append({
                        "source": src_label,
                        "path": f"{path}.native_history",
                        "kind": "native_history_non_empty",
                        "value": nh,
                        "detail": f"{src_label} {path}.native_history 非空",
                    })
                elif isinstance(nh, bool) and nh is True:
                    violations.append({
                        "source": src_label,
                        "path": f"{path}.native_history",
                        "kind": "native_history_non_empty",
                        "value": True,
                        "detail": f"{src_label} {path}.native_history=True",
                    })

            if "native_history_frames" in obj:
                nhf = obj["native_history_frames"]
                if isinstance(nhf, (int, float)) and not isinstance(nhf, bool) and nhf > 0:
                    violations.append({
                        "source": src_label,
                        "path": f"{path}.native_history_frames",
                        "kind": "native_history_non_empty",
                        "value": nhf,
                        "detail": f"{src_label} native_history_frames={nhf} > 0",
                    })

            # post.replay contains TAA
            if "post" in obj and isinstance(obj["post"], dict) and "replay" in obj["post"]:
                hit = _contains_taa_marker(obj["post"]["replay"])
                if hit is not None:
                    violations.append({
                        "source": src_label,
                        "path": f"{path}.post.replay",
                        "kind": "post_replay_contains_taa",
                        "match": hit,
                        "detail": f"{src_label} post.replay 包含 TAA: {hit!r}",
                    })
            if "post.replay" in obj:
                hit = _contains_taa_marker(obj["post.replay"])
                if hit is not None:
                    violations.append({
                        "source": src_label,
                        "path": f"{path}.post.replay",
                        "kind": "post_replay_contains_taa",
                        "match": hit,
                        "detail": f"{src_label} post.replay 包含 TAA: {hit!r}",
                    })
            if obj.get("tone_check") is True or obj.get("taa_enabled") is True:
                violations.append({
                    "source": src_label,
                    "path": path or "$",
                    "kind": "taa_active_flag",
                    "detail": f"{src_label} 标记 tone_check/taa_enabled=True（含游戏 TAA 输出）",
                })

            # gl_errors > 0
            for gk in ("gl_errors", "gl_error_count"):
                if gk in obj:
                    gv = obj[gk]
                    if isinstance(gv, (int, float)) and not isinstance(gv, bool) and gv > 0:
                        violations.append({
                            "source": src_label,
                            "path": f"{path}.{gk}",
                            "kind": "gl_errors_nonzero",
                            "value": gv,
                            "detail": f"{src_label} {gk}={gv} > 0",
                        })
                    elif isinstance(gv, list) and len(gv) > 0:
                        violations.append({
                            "source": src_label,
                            "path": f"{path}.{gk}",
                            "kind": "gl_errors_nonzero",
                            "value": gv[:5],
                            "detail": f"{src_label} {gk} 非空 ({len(gv)} 项)",
                        })

            # restore != ok
            if "restore" in obj and obj["restore"] is not None:
                rv = obj["restore"]
                if isinstance(rv, dict):
                    if rv.get("ok") is not True:
                        violations.append({
                            "source": src_label,
                            "path": f"{path}.restore",
                            "kind": "restore_not_ok",
                            "value": rv,
                            "detail": f"{src_label} restore.ok={rv.get('ok')!r} != True",
                        })
                elif isinstance(rv, str):
                    if rv.strip().lower() != "ok":
                        violations.append({
                            "source": src_label,
                            "path": f"{path}.restore",
                            "kind": "restore_not_ok",
                            "value": rv,
                            "detail": f"{src_label} restore={rv!r} != 'ok'",
                        })
                elif rv is False:
                    violations.append({
                        "source": src_label,
                        "path": f"{path}.restore",
                        "kind": "restore_not_ok",
                        "value": False,
                        "detail": f"{src_label} restore=False",
                    })

            for k, v in obj.items():
                if k == "tiers":
                    continue
                _walk(v, f"{path}.{k}" if path else k)
        elif isinstance(obj, list):
            for i, it in enumerate(obj):
                if isinstance(it, (dict, list)):
                    _walk(it, f"{path}[{i}]")

    _walk(doc)


SIDECAR_EXACT_NAMES = frozenset({
    "release-qc.json", "dataset-manifest.json", "replay.json", "report.json", "compact-report.json",
    "release-qc.jsonl", "replay.jsonl", "report.jsonl",
})


def _is_sidecar_filename(name):
    low = PurePosixPath(str(name)).name.lower()
    if low in SIDECAR_EXACT_NAMES:
        return True
    if low.endswith((".json", ".jsonl", ".ndjson")):
        if low.startswith("replay") or low.endswith("replay.json") or low.endswith("replay.jsonl") or low.endswith("_replay.json"):
            return True
    return False


ENGINE_SCALAR_PROVENANCE_KEYS = frozenset({
    "native_history", "native_history_frames", "gl_errors", "gl_error_count",
    "tone_check", "taa_enabled",
})
ENGINE_CONTAINER_PROVENANCE_KEYS = frozenset({
    "qc", "passes", "reads", "post", "engine_audit",
})


def _doc_has_engine_provenance(doc):
    """Return True if doc contains at least one non-empty engine-audit provenance field (rejects empty shells like qc={} or restore=None)."""
    if isinstance(doc, dict):
        for k, v in doc.items():
            if k in ENGINE_SCALAR_PROVENANCE_KEYS and v is not None:
                return True
            if k == "restore" and v is not None:
                if isinstance(v, dict):
                    if len(v) > 0:
                        return True
                elif isinstance(v, str):
                    if v.strip():
                        return True
                else:
                    return True
            if k in ENGINE_CONTAINER_PROVENANCE_KEYS and isinstance(v, (dict, list)) and len(v) > 0:
                if isinstance(v, list):
                    return True
                # Non-empty dict: require at least one substantive (non-None, non-empty-container) entry
                if any(
                    sv is not None and not (isinstance(sv, (dict, str)) and len(sv) == 0)
                    for sv in v.values()
                ):
                    return True
            if k != "tiers" and isinstance(v, (dict, list)) and _doc_has_engine_provenance(v):
                return True
    elif isinstance(doc, list):
        for it in doc:
            if isinstance(it, (dict, list)) and _doc_has_engine_provenance(it):
                return True
    return False


def _discover_sidecar_entries(inputs, extra_paths=None):
    """Discover sidecar JSON/JSONL files from directories AND .tar/.tar.gz archives with full parity.
    For tar archives, inspects ALL versions of duplicate normalized member names and reports duplicates.
    Returns (entries, duplicate_tar_members) where entries is list of (display_name, full_source_label, raw_bytes).
    """
    found = []
    seen_disk = set()
    dup_tar_members = []
    for raw in (inputs or []):
        p = Path(raw)
        if p.is_dir():
            for cand in sorted(p.rglob("*")):
                if not cand.is_file():
                    continue
                if cand.name == "frame.json" or not _is_sidecar_filename(cand.name):
                    continue
                rp = str(cand.resolve())
                if rp not in seen_disk:
                    seen_disk.add(rp)
                    found.append((cand.name, str(cand), cand.read_bytes()))
        elif p.is_file() and tarfile.is_tarfile(p):
            rp_tar = str(p.resolve())
            tar_all_counts = {}
            with tarfile.open(p, "r:*") as tf:
                members = [m for m in tf.getmembers() if m.isfile()]
                for m in members:
                    norm_name = PurePosixPath(m.name).as_posix()
                    while norm_name.startswith("./"):
                        norm_name = norm_name[2:]
                    occ = tar_all_counts.get(norm_name, 0) + 1
                    tar_all_counts[norm_name] = occ
                    if occ == 2:
                        dup_tar_members.append({"archive": rp_tar, "member": norm_name})
                    bname = PurePosixPath(norm_name).name
                    if bname != "frame.json" and _is_sidecar_filename(bname):
                        lbl = f"tar:{rp_tar}::{norm_name}" if occ == 1 else f"tar:{rp_tar}::{norm_name}#{occ}"
                        ef = tf.extractfile(m)
                        if ef is not None:
                            found.append((bname, lbl, ef.read()))
                dup_fj_names = {
                    d["member"] for d in dup_tar_members
                    if d["archive"] == rp_tar and PurePosixPath(d["member"]).name == "frame.json"
                }
                if dup_fj_names:
                    fj_occ = {}
                    for m in members:
                        norm_name = PurePosixPath(m.name).as_posix()
                        while norm_name.startswith("./"):
                            norm_name = norm_name[2:]
                        if norm_name not in dup_fj_names:
                            continue
                        oc = fj_occ.get(norm_name, 0) + 1
                        fj_occ[norm_name] = oc
                        ef = tf.extractfile(m)
                        if ef is not None:
                            found.append(("frame.json", f"tar:{rp_tar}::{norm_name}#{oc}", ef.read()))
    for ep in (extra_paths or []):
        p = Path(ep)
        if not p.is_file():
            raise AdversarialAuditError(f"指定的 sidecar JSON 不存在: {p}")
        rp = str(p.resolve())
        if rp not in seen_disk:
            seen_disk.add(rp)
            found.append((p.name, str(p), p.read_bytes()))
    return found, dup_tar_members


def _parse_sidecar_docs(display_name, raw_bytes):
    """Strictly parse a sidecar JSON (single complete JSON object) or JSONL (every non-empty line strict JSON)."""
    text = raw_bytes.decode("utf-8").strip()
    if not text:
        raise ValueError("empty sidecar JSON")
    low = display_name.lower()
    if low.endswith((".jsonl", ".ndjson")):
        docs = []
        for lineno, line in enumerate(text.splitlines(), 1):
            s = line.strip()
            if not s:
                continue
            try:
                docs.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {lineno}: {exc}") from exc
        if not docs:
            raise ValueError("empty JSONL sidecar")
        return docs
    # Ordinary .json MUST parse strictly as a single complete JSON value (never silently drop trailing lines!)
    return [json.loads(text)]


def evaluate_grt3_engine_anomalies(frames, *, inputs=None, extra_json_paths=None):
    """Zero tolerance for native_history != [], post.replay TAA, tonemap native reads, gl_errors > 0, restore != ok.
    Scans dir + .tar/.tar.gz sidecars identically; rejects malformed/multi-line .json; returns INCOMPLETE on zero provenance.
    """
    violations = []
    checked_docs = 0
    has_provenance = False

    for f in frames:
        checked_docs += 1
        if _doc_has_engine_provenance(f["meta"]):
            has_provenance = True
        fkey = f.get("_uid") or f["name"]
        v_start = len(violations)
        _scan_engine_doc(f["meta"], f"frame:{fkey}/frame.json", violations)
        for v in violations[v_start:]:
            v.setdefault("frame", fkey)

    sidecars, dup_tar_members = _discover_sidecar_entries(inputs or [], extra_json_paths)
    for dup in dup_tar_members:
        violations.append({
            "source": dup["archive"],
            "member": dup["member"],
            "kind": "duplicate_tar_member",
            "detail": f"归档 {dup['archive']} 包含同名重复规范化成员 {dup['member']}（拒绝 tar 覆盖遮蔽绕过）",
        })
    sidecar_names = []
    for display_name, full_label, raw_bytes in sidecars:
        sidecar_names.append(display_name)
        checked_docs += 1
        try:
            docs = _parse_sidecar_docs(display_name, raw_bytes)
        except Exception as exc:
            violations.append({
                "source": full_label,
                "kind": "sidecar_json_parse_error",
                "detail": f"无法严格解析 {full_label}: {exc}",
            })
            continue
        for doc_idx, doc in enumerate(docs):
            if _doc_has_engine_provenance(doc):
                has_provenance = True
            lbl = f"sidecar:{display_name}" if len(docs) == 1 else f"sidecar:{display_name}#L{doc_idx + 1}"
            _scan_engine_doc(doc, lbl, violations)

    if violations:
        status = "FAIL"
        reason = None
    elif not has_provenance:
        status = "INCOMPLETE"
        reason = "missing_engine_provenance_evidence"
    else:
        status = "PASS"
        reason = None

    out = {
        "gate": "G-RT3",
        "status": status,
        "checked_docs": checked_docs,
        "has_engine_provenance": has_provenance,
        "sidecars_checked": sidecar_names,
        "violation_count": len(violations),
        "violations": violations[:50],
    }
    fi = _collect_frame_issues(violations)
    if fi:
        out["frame_issues"] = fi
    if reason:
        out["reason"] = reason
    return out


# ── G-RT4: 1440p Local Shadow & Outer-10% Border Sharpness Gate ──

def _build_spatial_masks(luma_f32, border_frac=DEFAULT_BORDER_FRAC):
    h, w = luma_f32.shape
    bh = max(2, int(round(h * border_frac)))
    bw = max(2, int(round(w * border_frac)))

    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bh, :] = True
    border_mask[h - bh :, :] = True
    border_mask[:, :bw] = True
    border_mask[:, w - bw :] = True

    cy0, cy1 = int(round(h * 0.20)), int(round(h * 0.80))
    cx0, cx1 = int(round(w * 0.20)), int(round(w * 0.80))
    center_mask = np.zeros((h, w), dtype=bool)
    center_mask[cy0:cy1, cx0:cx1] = True

    # Shadow / dark band (8..115 luma); fallback to bottom 30% luminance if sparse
    shadow_core = (luma_f32 >= 8.0) & (luma_f32 <= 115.0)
    if shadow_core.mean() < 0.03:
        thresh = float(np.percentile(luma_f32, 30))
        shadow_core = luma_f32 <= max(thresh, 20.0)
    # 3x3 dilation via numpy shifts so shadow-to-lit boundary edges are included
    shadow_mask = shadow_core.copy()
    shadow_mask[1:, :] |= shadow_core[:-1, :]
    shadow_mask[:-1, :] |= shadow_core[1:, :]
    shadow_mask[:, 1:] |= shadow_core[:, :-1]
    shadow_mask[:, :-1] |= shadow_core[:, 1:]
    return shadow_mask, border_mask, center_mask


def evaluate_grt4_local_sharpness(
    frames,
    *,
    min_shadow_tm_alb=DEFAULT_MIN_SHADOW_TM_ALB,
    min_border_tm_alb=DEFAULT_MIN_BORDER_TM_ALB,
    min_shadow_gain=DEFAULT_MIN_SHADOW_GAIN,
    min_border_gain=DEFAULT_MIN_BORDER_GAIN,
    min_shadow_parity=DEFAULT_MIN_SHADOW_PARITY,
    max_bad_frame_frac=DEFAULT_MAX_BAD_FRAME_FRAC,
    max_frames=None,
):
    """Check local shadow/dark & outer-10% border sharpness across frames (BOTH median AND tail/bad-frame fraction)."""
    ordered = _order_frames(frames)
    idxs = _sample_indices(len(ordered), max_frames) if max_frames and len(ordered) > max_frames else list(range(len(ordered)))

    rows = []
    violations = []

    for idx in idxs:
        f = ordered[idx]
        tiers = f["meta"].get("tiers") or {}
        if not tiers:
            continue
        hi_tier = _pick_tier_by_pref(tiers, pref_h=1440, highest=True)
        lo_tier = _pick_tier_by_pref(tiers, highest=False)
        if not hi_tier or "tonemapped" not in tiers[hi_tier]:
            continue
        hi_rel = PurePosixPath(tiers[hi_tier]["tonemapped"]["file"]).as_posix()
        if not hi_rel.lower().endswith(".png"):
            continue

        _, _, tm_hi_raw = _decode_png_pil(da._read_member_bytes(f["source"], hi_rel))
        tm_hi_rgb = _rgba_over_black_rgb(tm_hi_raw)
        tm_hi_luma = _rgb_to_luma(tm_hi_rgb)
        hi_h, hi_w = tm_hi_luma.shape
        shadow_mask, border_mask, center_mask = _build_spatial_masks(tm_hi_luma)

        e_sh_tm = _laplacian_energy_masked(tm_hi_luma, shadow_mask)
        e_bd_tm = _laplacian_energy_masked(tm_hi_luma, border_mask)
        e_ct_tm = _laplacian_energy_masked(tm_hi_luma, center_mask)

        row = {
            "frame": f.get("_uid") or f["name"],
            "hi_tier": hi_tier,
            "lo_tier": lo_tier,
            "shadow_tm_over_alb": None,
            "border_tm_over_alb": None,
            "shadow_gain_hi_lo": None,
            "border_gain_hi_lo": None,
            "center_gain_hi_lo": None,
            "shadow_parity": _masked_parity_ratio(tm_hi_luma, shadow_mask),
        }

        # 1. tonemapped vs albedo HF ratio on shadow & outer 10% border
        if "albedo" in tiers[hi_tier] and str(tiers[hi_tier]["albedo"].get("file", "")).lower().endswith(".png"):
            alb_rel = PurePosixPath(tiers[hi_tier]["albedo"]["file"]).as_posix()
            _, _, alb_raw = _decode_png_pil(da._read_member_bytes(f["source"], alb_rel))
            alb_luma = _rgb_to_luma(alb_raw[..., :3])
            e_sh_alb = _laplacian_energy_masked(alb_luma, shadow_mask)
            e_bd_alb = _laplacian_energy_masked(alb_luma, border_mask)
            if e_sh_tm is not None and e_sh_alb is not None and e_sh_alb > 10.0:
                row["shadow_tm_over_alb"] = round(e_sh_tm / e_sh_alb, 4)
            if e_bd_tm is not None and e_bd_alb is not None and e_bd_alb > 10.0:
                row["border_tm_over_alb"] = round(e_bd_tm / e_bd_alb, 4)

        # 2. hi-res vs upscaled lo-res sharpness gain on shadow & outer 10% border
        if lo_tier and lo_tier != hi_tier and "tonemapped" in tiers[lo_tier]:
            lo_h_meta = da._tier_height(lo_tier, tiers[lo_tier])
            if lo_h_meta > 0 and hi_h / float(lo_h_meta) >= 1.8:
                lo_rel = PurePosixPath(tiers[lo_tier]["tonemapped"]["file"]).as_posix()
                if lo_rel.lower().endswith(".png"):
                    _, _, tm_lo_raw = _decode_png_pil(da._read_member_bytes(f["source"], lo_rel))
                    tm_lo_rgb = _rgba_over_black_rgb(tm_lo_raw)
                    lo_up = np.asarray(
                        Image.fromarray(tm_lo_rgb, "RGB").resize((hi_w, hi_h), Image.Resampling.BICUBIC),
                        dtype=np.uint8,
                    )
                    lo_up_luma = _rgb_to_luma(lo_up)
                    e_sh_lo = _laplacian_energy_masked(lo_up_luma, shadow_mask)
                    e_bd_lo = _laplacian_energy_masked(lo_up_luma, border_mask)
                    e_ct_lo = _laplacian_energy_masked(lo_up_luma, center_mask)
                    if e_sh_tm is not None and e_sh_lo is not None and e_sh_lo > 1.0:
                        row["shadow_gain_hi_lo"] = round(e_sh_tm / e_sh_lo, 4)
                    if e_bd_tm is not None and e_bd_lo is not None and e_bd_lo > 1.0:
                        row["border_gain_hi_lo"] = round(e_bd_tm / e_bd_lo, 4)
                    if e_ct_tm is not None and e_ct_lo is not None and e_ct_lo > 1.0:
                        row["center_gain_hi_lo"] = round(e_ct_tm / e_ct_lo, 4)

        rows.append(row)

    if not rows:
        return {"gate": "G-RT4", "status": "SKIP", "reason": "no_tonemapped_pngs", "checked_frames": 0, "violations": []}

    def _stats(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        if not vals:
            return None, None, []
        return round(float(np.median(vals)), 4), round(float(np.percentile(vals, 10)), 4), vals

    med_sh_ta, p10_sh_ta, _ = _stats("shadow_tm_over_alb")
    med_bd_ta, p10_bd_ta, _ = _stats("border_tm_over_alb")
    med_sh_gain, p10_sh_gain, _ = _stats("shadow_gain_hi_lo")
    med_bd_gain, p10_bd_gain, _ = _stats("border_gain_hi_lo")
    med_ct_gain, _, _ = _stats("center_gain_hi_lo")

    frame_issues_g4 = {}

    def _add_g4_issue(fname, kind):
        b = frame_issues_g4.setdefault(fname, [])
        if kind not in b:
            b.append(kind)

    def _check_metric(key, threshold, med_kind, tail_kind, label_zh):
        valid = [(r["frame"], r[key]) for r in rows if r.get(key) is not None]
        if not valid:
            return
        vals = [v for _, v in valid]
        med = round(float(np.median(vals)), 4)
        bad = [(fn, v) for fn, v in valid if v < threshold]
        if med < threshold:
            violations.append({
                "kind": med_kind,
                "median": med,
                "threshold": threshold,
                "detail": f"{label_zh}中位数 {med} < {threshold}",
            })
            for fn, _ in bad:
                _add_g4_issue(fn, med_kind)
        bad_frac = len(bad) / float(len(valid))
        tail_bad = valid[-1][1] < threshold
        if (bad_frac > max_bad_frame_frac and len(bad) >= 2) or (tail_bad and len(valid) >= 4 and bad_frac >= 0.05):
            violations.append({
                "kind": tail_kind,
                "bad_frames": len(bad),
                "total_frames": len(valid),
                "bad_frac": round(bad_frac, 4),
                "p10": round(float(np.percentile(vals, 10)), 4),
                "tail_frame": valid[-1][0],
                "tail_value": valid[-1][1],
                "threshold": threshold,
                "sample_bad_frames": [fn for fn, _ in bad[:10]],
                "detail": (
                    f"{label_zh}坏帧占比 {bad_frac*100:.1f}% ({len(bad)}/{len(valid)}, "
                    f"p10={float(np.percentile(vals, 10)):.4f}, 尾帧={valid[-1][1]}) 低于阈值 {threshold}（拦截后段/局部塌陷）"
                ),
            })
            for fn, _ in bad:
                _add_g4_issue(fn, tail_kind)

    _check_metric("shadow_tm_over_alb", min_shadow_tm_alb, "shadow_low_tm_over_albedo", "shadow_tail_blur_tm_over_albedo", "阴影/暗部区 tonemapped/albedo 高频比")
    _check_metric("border_tm_over_alb", min_border_tm_alb, "border_low_tm_over_albedo", "border_tail_blur_tm_over_albedo", "外围 10% 边框 tonemapped/albedo 高频比")
    _check_metric("shadow_gain_hi_lo", min_shadow_gain, "shadow_low_hilo_sharpness_gain", "shadow_tail_blur_hilo_gain", "阴影/暗部区 1440p/低档 清晰度增益")
    _check_metric("border_gain_hi_lo", min_border_gain, "border_low_hilo_sharpness_gain", "border_tail_blur_hilo_gain", "外围 10% 边框 1440p/低档 清晰度增益")

    # Shadow nearest-neighbor mosaic check
    sh_parities = [r["shadow_parity"]["min_ratio"] for r in rows if r.get("shadow_parity") is not None]
    min_sh_par = round(float(min(sh_parities)), 4) if sh_parities else None
    if min_sh_par is not None and min_sh_par < min_shadow_parity:
        violations.append({
            "kind": "shadow_blocky_mosaic_parity",
            "min_parity_ratio": min_sh_par,
            "threshold": min_shadow_parity,
            "detail": f"阴影区检出 2x 最近邻马赛克奇偶比 {min_sh_par} < {min_shadow_parity}",
        })
        for r in rows:
            sp = r.get("shadow_parity")
            if sp is not None and sp["min_ratio"] < min_shadow_parity:
                _add_g4_issue(r["frame"], "shadow_blocky_mosaic_parity")

    out_g4 = {
        "gate": "G-RT4",
        "status": "PASS" if not violations else "FAIL",
        "checked_frames": len(rows),
        "summary": {
            "shadow_tm_over_alb_median": med_sh_ta,
            "shadow_tm_over_alb_p10": p10_sh_ta,
            "border_tm_over_alb_median": med_bd_ta,
            "border_tm_over_alb_p10": p10_bd_ta,
            "shadow_gain_hi_lo_median": med_sh_gain,
            "shadow_gain_hi_lo_p10": p10_sh_gain,
            "border_gain_hi_lo_median": med_bd_gain,
            "border_gain_hi_lo_p10": p10_bd_gain,
            "center_gain_hi_lo_median": med_ct_gain,
            "shadow_parity_min": min_sh_par,
        },
        "violation_count": len(violations),
        "violations": violations,
    }
    if frame_issues_g4:
        out_g4["frame_issues"] = frame_issues_g4
    return out_g4


# ── G-RT5: Intra-Dataset Deduplication & Information Density Gate ──

def _load_frame_thumb(frame_rec, size=(160, 90)):
    tiers = frame_rec["meta"].get("tiers") or {}
    t = _pick_tier_by_pref(tiers, highest=False)
    if not t or "tonemapped" not in tiers[t]:
        return None
    rel = PurePosixPath(tiers[t]["tonemapped"]["file"]).as_posix()
    if not rel.lower().endswith(".png"):
        return None
    _, _, raw = _decode_png_pil(da._read_member_bytes(frame_rec["source"], rel))
    rgb = _rgba_over_black_rgb(raw)
    im = Image.fromarray(rgb, "RGB").resize(size, Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def _has_static_showcase_contract(frames, inputs=None):
    for f in frames:
        m = f["meta"]
        if m.get("static_showcase") is True:
            return True
        for tg in (m.get("tags") or []):
            if isinstance(tg, str) and tg.lower() in STATIC_SHOWCASE_TAGS:
                return True
    for raw in (inputs or []):
        p = Path(raw)
        mp = p / "dataset-manifest.json" if p.is_dir() else None
        if mp and mp.is_file():
            try:
                mdoc = json.loads(mp.read_text(encoding="utf-8"))
                if mdoc.get("static_showcase") is True:
                    return True
                for tg in (mdoc.get("tags") or []):
                    if isinstance(tg, str) and tg.lower() in STATIC_SHOWCASE_TAGS:
                        return True
            except Exception:
                pass
    return False


def evaluate_grt5_intradataset_dedup(
    frames,
    *,
    dataset_role="training",
    inputs=None,
    min_adj_mae_median=DEFAULT_MIN_ADJ_MAE_MEDIAN,
    near_dup_mae=DEFAULT_NEAR_DUP_MAE,
    max_near_dup_ratio=DEFAULT_MAX_NEAR_DUP_RATIO,
    unique8_mae=DEFAULT_UNIQUE8_MAE,
    min_unique8=DEFAULT_MIN_UNIQUE8,
    full_cluster_mae=DEFAULT_FULL_CLUSTER_MAE,
    min_full_unique_ratio=DEFAULT_MIN_FULL_UNIQUE_RATIO,
    frozen_run_mae=DEFAULT_FROZEN_RUN_MAE,
    min_worst_window_mae=DEFAULT_MIN_WORST_WINDOW_MAE,
):
    """Intra-segment adj_MAE + full-frame cross-time clustering + consecutive frozen run + worst-20% window gate."""
    ordered = _order_frames(frames)
    uids = qa.assign_unique_frame_uids(ordered)
    items = []
    for idx, f in enumerate(ordered):
        th = _load_frame_thumb(f, size=(160, 90))
        if th is not None:
            uid = str(f.get("_uid") or uids[idx]).strip()
            items.append((f, uid, th))

    n = len(items)
    if n < 2:
        return {
            "gate": "G-RT5",
            "status": "SKIP" if dataset_role == "sample" else "FAIL",
            "frames_checked": n,
            "near_dup_count": 0,
            "near_dup_frames": [],
            "violations": [] if dataset_role == "sample" else [{"kind": "too_few_frames", "detail": f"有效帧数仅 {n} 帧"}],
        }

    thumbs = [th for _, _, th in items]
    max_allowed_frozen_run = max(5, int(round(0.08 * n)))

    # 1. Strictly intra-segment adj_MAE, grouped per contiguous (segment, job) run
    #    (never compute adj_MAE, frozen runs, or sliding windows across segment/job boundaries)
    seg_pair_runs = []
    cur_seg_pairs = []
    adj_maes = []
    near_dup_frames = []
    near_dup_seen = set()
    frozen_run_frames = []
    frozen_run_seen = set()

    def _flush_frozen_run(run_uids):
        if len(run_uids) > max_allowed_frozen_run:
            for u in run_uids:
                if u not in frozen_run_seen:
                    frozen_run_seen.add(u)
                    frozen_run_frames.append(u)

    cur_run_uids = []
    max_frozen_run = 0
    for i in range(1, n):
        f_prev, _uid_prev, th_prev = items[i - 1]
        f_curr, uid_curr, th_curr = items[i]
        same_seg = (
            str(f_curr.get("segment") or "") == str(f_prev.get("segment") or "")
            and str(f_curr.get("job") or "") == str(f_prev.get("job") or "")
        )
        if not same_seg:
            if cur_seg_pairs:
                seg_pair_runs.append(cur_seg_pairs)
                cur_seg_pairs = []
            _flush_frozen_run(cur_run_uids)
            cur_run_uids = []
            continue
        m = float(np.abs(th_curr - th_prev).mean())
        adj_maes.append(m)
        cur_seg_pairs.append((m, uid_curr))
        if m < near_dup_mae and uid_curr not in near_dup_seen:
            near_dup_seen.add(uid_curr)
            near_dup_frames.append(uid_curr)
        if m < frozen_run_mae:
            cur_run_uids.append(uid_curr)
            if len(cur_run_uids) > max_frozen_run:
                max_frozen_run = len(cur_run_uids)
        else:
            _flush_frozen_run(cur_run_uids)
            cur_run_uids = []
    if cur_seg_pairs:
        seg_pair_runs.append(cur_seg_pairs)
    _flush_frozen_run(cur_run_uids)

    if adj_maes:
        adj_med = float(np.median(adj_maes))
        adj_mean = float(np.mean(adj_maes))
        adj_min = float(np.min(adj_maes))
        near_dup_cnt = sum(1 for m in adj_maes if m < near_dup_mae)
        near_dup_ratio = near_dup_cnt / float(len(adj_maes))
    else:
        adj_med = None
        adj_mean = None
        adj_min = None
        near_dup_cnt = 0
        near_dup_ratio = 0.0

    # Worst 20% contiguous sliding window mean adj_MAE evaluated strictly within each (segment, job) run
    worst_window_mae = None
    low_motion_window_frames = []
    seen_lw = set()
    for seg_pairs in seg_pair_runs:
        if len(seg_pairs) < 5:
            continue
        seg_maes = [m for m, _ in seg_pairs]
        seg_uids = [u for _, u in seg_pairs]
        win = max(2, int(round(0.20 * len(seg_maes))))
        csum = np.cumsum(np.concatenate([[0.0], np.asarray(seg_maes, dtype=np.float64)]))
        win_means = (csum[win:] - csum[:-win]) / float(win)
        seg_worst = float(win_means.min())
        if worst_window_mae is None or seg_worst < worst_window_mae:
            worst_window_mae = seg_worst
        if seg_worst < min_worst_window_mae:
            failing_pair_idxs = set()
            for k_win, wm in enumerate(win_means):
                if float(wm) < min_worst_window_mae:
                    failing_pair_idxs.update(range(k_win, k_win + win))
            low_idxs = [idx_p for idx_p in sorted(failing_pair_idxs) if seg_maes[idx_p] < near_dup_mae]
            if not low_idxs:
                low_idxs = sorted(failing_pair_idxs)
            for idx_p in low_idxs:
                u = seg_uids[idx_p]
                if u not in seen_lw:
                    seen_lw.add(u)
                    low_motion_window_frames.append(u)

    # 2. unique_8: greedy independent viewpoint clustering across up to 8 evenly-spaced frames
    u8_idxs = _sample_indices(n, 8)
    clusters_u8 = []
    for i in u8_idxs:
        vec = thumbs[i]
        if all(float(np.abs(vec - c).mean()) >= unique8_mae for c in clusters_u8):
            clusters_u8.append(vec)
    unique_8 = len(clusters_u8)

    # 3. Full-frame cross-time perceptual clustering across ALL N frames (catches 4-frame loops & interleaved repeats!)
    flat_thumbs = np.stack([t.reshape(-1) for t in thumbs], axis=0)  # (N, D)
    full_centers = []
    exact_hashes = set()
    cross_time_dup_frames = []
    for i in range(n):
        v = flat_thumbs[i]
        exact_hashes.add(hashlib.blake2b(np.rint(v * 255.0).astype(np.uint8).tobytes(), digest_size=16).hexdigest())
        if not full_centers:
            full_centers.append(v)
        else:
            centers_arr = np.asarray(full_centers, dtype=np.float32)
            dists = np.abs(centers_arr - v[None, :]).mean(axis=1)
            if float(dists.min()) >= full_cluster_mae:
                full_centers.append(v)
            else:
                cross_time_dup_frames.append(items[i][1])
    full_unique_count = len(full_centers)
    full_unique_ratio = full_unique_count / float(n)
    exact_unique_count = len(exact_hashes)

    static_showcase = _has_static_showcase_contract(ordered, inputs=inputs)

    violations = []
    if dataset_role == "sample":
        # Samples are NO LONGER unconditionally exempted from 100%-static trash unless explicitly declared static_showcase
        eff_sample_med = (
            adj_med
            if adj_med is not None
            else float(np.median([float(np.abs(thumbs[i] - thumbs[i - 1]).mean()) for i in range(1, n)]))
        )
        if not static_showcase and eff_sample_med < 0.002 and full_unique_count <= 1:
            violations.append({
                "kind": "sample_100pct_static_trash",
                "adj_mae_median": round(eff_sample_med, 5),
                "full_unique_count": full_unique_count,
                "detail": "samples/ 数据集 100% 完全静止重复且未声明 static_showcase 合同",
            })
    else:
        if adj_med is not None and adj_med < min_adj_mae_median:
            violations.append({
                "kind": "static_or_near_static",
                "adj_mae_median": round(adj_med, 5),
                "threshold": min_adj_mae_median,
                "detail": f"段内相邻帧 adj_MAE 中位数 {adj_med:.5f} < {min_adj_mae_median}（静止/近静止灌水）",
            })
        if adj_maes and near_dup_ratio > max_near_dup_ratio:
            violations.append({
                "kind": "excessive_near_duplicates",
                "near_dup_count": near_dup_cnt,
                "near_dup_ratio": round(near_dup_ratio, 4),
                "threshold": max_near_dup_ratio,
                "detail": f"段内近重复帧占比 {near_dup_ratio*100:.1f}% > {max_near_dup_ratio*100:.1f}% (MAE<{near_dup_mae})",
            })
        if n >= 8 and unique_8 < min_unique8:
            violations.append({
                "kind": "low_unique8_diversity",
                "unique_8": unique_8,
                "threshold": min_unique8,
                "detail": f"8 格均匀抽样独立视角聚类数 unique_8={unique_8} < {min_unique8}（信息密度过低）",
            })
        if n >= 6 and full_unique_ratio < min_full_unique_ratio:
            violations.append({
                "kind": "excessive_cross_time_duplicates",
                "full_unique_count": full_unique_count,
                "exact_unique_count": exact_unique_count,
                "frames_checked": n,
                "full_unique_ratio": round(full_unique_ratio, 4),
                "threshold": min_full_unique_ratio,
                "detail": (
                    f"全帧跨时间感知聚类仅 {full_unique_count}/{n} 个独立画面 "
                    f"({full_unique_ratio*100:.1f}% < {min_full_unique_ratio*100:.0f}%)，检出跨时间循环/交错重复灌水"
                ),
            })
        if max_frozen_run > max_allowed_frozen_run:
            violations.append({
                "kind": "frozen_frame_run",
                "max_consecutive_low_mae_run": max_frozen_run,
                "threshold": max_allowed_frozen_run,
                "detail": f"检出连续 {max_frozen_run} 对冻结/极低运动帧 (MAE<{frozen_run_mae:.4f}) > 上限 {max_allowed_frozen_run}",
            })
        if worst_window_mae is not None and worst_window_mae < min_worst_window_mae:
            violations.append({
                "kind": "low_motion_window",
                "worst_20pct_window_mae": round(worst_window_mae, 5),
                "threshold": min_worst_window_mae,
                "detail": f"最差 20% 连续窗口平均 adj_MAE={worst_window_mae:.5f} < {min_worst_window_mae}（尾段/局部冻结灌水）",
            })

    frame_issues_g5 = {}

    def _add_g5_issue(fname, kind):
        b = frame_issues_g5.setdefault(fname, [])
        if kind not in b:
            b.append(kind)

    triggered_g5 = {v["kind"] for v in violations}
    if "excessive_near_duplicates" in triggered_g5:
        for u in near_dup_frames:
            _add_g5_issue(u, "excessive_near_duplicates")
    if "frozen_frame_run" in triggered_g5:
        for u in frozen_run_frames:
            _add_g5_issue(u, "frozen_frame_run")
    if "excessive_cross_time_duplicates" in triggered_g5:
        for u in cross_time_dup_frames:
            _add_g5_issue(u, "excessive_cross_time_duplicates")
    if "low_motion_window" in triggered_g5:
        for u in low_motion_window_frames:
            _add_g5_issue(u, "low_motion_window")
    if "sample_100pct_static_trash" in triggered_g5:
        static_trash_set = set(near_dup_frames) | set(cross_time_dup_frames)
        for _f, u, _th in items:
            if u in static_trash_set:
                _add_g5_issue(u, "sample_100pct_static_trash")

    out_g5 = {
        "gate": "G-RT5",
        "status": "PASS" if not violations else "FAIL",
        "dataset_role": dataset_role,
        "frames_checked": n,
        "intra_segment_pairs": len(adj_maes),
        "adj_mae_min": round(adj_min, 5) if adj_min is not None else None,
        "adj_mae_median": round(adj_med, 5) if adj_med is not None else None,
        "adj_mae_mean": round(adj_mean, 5) if adj_mean is not None else None,
        "near_dup_count": near_dup_cnt,
        "near_dup_ratio": round(near_dup_ratio, 4),
        "near_dup_frames": near_dup_frames,
        "unique_8": unique_8,
        "unique_8_sampled": len(u8_idxs),
        "full_unique_count": full_unique_count,
        "exact_unique_count": exact_unique_count,
        "full_unique_ratio": round(full_unique_ratio, 4),
        "max_consecutive_low_mae_run": max_frozen_run,
        "worst_20pct_window_mae": round(worst_window_mae, 5) if worst_window_mae is not None else None,
        "violation_count": len(violations),
        "violations": violations,
    }
    if frame_issues_g5:
        out_g5["frame_issues"] = frame_issues_g5
    return out_g5


# ── G-RT6: Cross-Dataset Deduplication Gate ──

def _infer_game_id(dataset_id, frames):
    return spf.infer_game_id(dataset_id, frames)


def _infer_coord_mode(game_id, frames):
    return spf.infer_coord_mode(game_id, frames)


def _robust_frame_descriptor(frame_rec):
    """48-dim translation- & additive-brightness-invariant descriptor:
    16-bin (R-G) chrominance + 16-bin (G-B) chrominance + 16-bin z-scored Sobel orientation histogram.
    """
    th = _load_frame_thumb(frame_rec, size=(64, 36))
    if th is None:
        return None
    rg = th[..., 0] - th[..., 1]  # [-1, 1], invariant to uniform RGB brightness offset
    gb = th[..., 1] - th[..., 2]  # [-1, 1]
    h_rg, _ = np.histogram(rg, bins=16, range=(-1.0, 1.0))
    h_gb, _ = np.histogram(gb, bins=16, range=(-1.0, 1.0))
    h_rg = h_rg.astype(np.float64) / max(1.0, float(h_rg.sum()))
    h_gb = h_gb.astype(np.float64) / max(1.0, float(h_gb.sum()))

    luma = 0.299 * th[..., 0] + 0.587 * th[..., 1] + 0.114 * th[..., 2]
    luma_z = (luma - float(luma.mean())) / (float(luma.std()) + 1e-4)
    gx = (
        -luma_z[:-2, :-2] + luma_z[:-2, 2:]
        - 2.0 * luma_z[1:-1, :-2] + 2.0 * luma_z[1:-1, 2:]
        - luma_z[2:, :-2] + luma_z[2:, 2:]
    )
    gy = (
        -luma_z[:-2, :-2] - 2.0 * luma_z[:-2, 1:-1] - luma_z[:-2, 2:]
        + luma_z[2:, :-2] + 2.0 * luma_z[2:, 1:-1] + luma_z[2:, 2:]
    )
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), math.pi)
    h_ori, _ = np.histogram(ang, bins=16, range=(0.0, math.pi), weights=mag)
    ori_sum = float(h_ori.sum())
    h_ori = (h_ori.astype(np.float64) / ori_sum) if ori_sum > 1e-6 else np.full(16, 1.0 / 16.0, dtype=np.float64)

    vec = np.concatenate([h_rg, h_gb, h_ori])
    return [round(float(x), 5) for x in vec]


def _shift_centered_vis_dists(vis_a, vis_b):
    """Pairwise shift- & brightness-invariant MAE on 16x9 RGB descriptors (tests dx in [-2..2], dy in [-1..1])."""
    na = vis_a.shape[0]
    nb = vis_b.shape[0]
    if vis_a.shape[1] != 9 * 16 * 3 or vis_b.shape[1] != 9 * 16 * 3:
        return None
    a = vis_a.reshape(na, 9, 16, 3)
    b = vis_b.reshape(nb, 9, 16, 3)
    # Remove per-frame per-channel mean -> invariant to additive brightness shifts
    ac = a - a.mean(axis=(1, 2), keepdims=True)
    bc = b - b.mean(axis=(1, 2), keepdims=True)
    best = np.full((na, nb), np.inf, dtype=np.float32)
    for dy in (-1, 0, 1):
        ay0, ay1 = (max(0, dy), 9 + min(0, dy))
        by0, by1 = (max(0, -dy), 9 + min(0, -dy))
        for dx in (-2, -1, 0, 1, 2):
            ax0, ax1 = (max(0, dx), 16 + min(0, dx))
            bx0, bx1 = (max(0, -dx), 16 + min(0, -dx))
            sub_a = ac[:, ay0:ay1, ax0:ax1, :].reshape(na, -1)
            sub_b = bc[:, by0:by1, bx0:bx1, :].reshape(nb, -1)
            d = np.abs(sub_a[:, None, :] - sub_b[None, :, :]).mean(axis=-1)
            best = np.minimum(best, d)
    return best


def _robust_hist_dists(rob_a, rob_b):
    """Pairwise mean TV distance over 3x16 histograms (R-G, G-B, Sobel orientation) in [0, 1]."""
    diff = np.abs(rob_a[:, None, :] - rob_b[None, :, :])
    tv_rg = 0.5 * diff[..., 0:16].sum(axis=-1)
    tv_gb = 0.5 * diff[..., 16:32].sum(axis=-1)
    tv_ori = 0.5 * diff[..., 32:48].sum(axis=-1)
    return (tv_rg + tv_gb + tv_ori) / 3.0


def extract_dataset_signature(frames, dataset_id, *, max_visual_samples=12):
    """Extract visual descriptors (16x9 RGB), shift/brightness-robust descriptors, 3D camera_pos, game_id, coord_mode & artifact_digest."""
    ordered = _order_frames(frames)
    idxs = _sample_indices(len(ordered), max_visual_samples)
    descriptors = []
    robust_descriptors = []
    for i in idxs:
        th = _load_frame_thumb(ordered[i], size=(16, 9))
        if th is not None:
            descriptors.append(np.rint(th.reshape(-1) * 255.0).astype(int).tolist())
        rd = _robust_frame_descriptor(ordered[i])
        if rd is not None:
            robust_descriptors.append(rd)

    cam_positions = []
    cam_segments = []
    for f in ordered:
        cp = spf.extract_camera_pos(f["meta"])
        if cp is not None:
            cam_positions.append(cp)
            cam_segments.append(str(f["meta"].get("segment") or ""))

    clean_id = spf.strip_archive_suffix(dataset_id) or str(dataset_id)
    game_id = _infer_game_id(clean_id, ordered)
    coord_mode = _infer_coord_mode(game_id, ordered)
    meters_per_unit = spf.infer_meters_per_unit(game_id, ordered)
    up_axis = spf.infer_up_axis(game_id, ordered, meters_per_unit=meters_per_unit)
    is_indoor = spf.infer_is_indoor(clean_id, ordered)
    hsv_descriptors, sobel_z_descriptors, grad_descriptors = spf.extract_spatial_visual_bundle(
        ordered, max_visual_samples=spf.DEFAULT_MAX_VISUAL_SAMPLES
    )
    tier_digests = []
    for f in ordered:
        tmap = f["meta"].get("tiers") or {}
        f_digs = []
        for tkey in sorted(tmap):
            for chkey in sorted(tmap[tkey]):
                it = tmap[tkey][chkey]
                f_digs.append([tkey, chkey, it.get("sha256") or it.get("bytes") or it.get("file")])
        tier_digests.append([f["name"], f_digs])
    digest_payload = json.dumps(
        {
            "frame_count": len(ordered),
            "frame_names": [f["name"] for f in ordered],
            "tier_digests": tier_digests,
            "visual_descriptors": descriptors,
            "camera_positions": [[round(float(v), 4) for v in p] for p in cam_positions[:32]],
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    artifact_digest = hashlib.sha256(digest_payload).hexdigest()
    spatial_digest = spf.compute_spatial_digest(ordered, cam_positions)

    return {
        "dataset_id": dataset_id,
        "artifact_digest": artifact_digest,
        "spatial_digest": spatial_digest,
        "game_id": game_id,
        "coord_mode": coord_mode,
        "meters_per_unit": meters_per_unit,
        "up_axis": up_axis,
        "is_indoor": is_indoor,
        "frame_count": len(ordered),
        "descriptor_shape": [9, 16, 3],
        "visual_descriptors": descriptors,
        "robust_descriptors": robust_descriptors,
        "camera_positions": cam_positions,
        "camera_segments": cam_segments,
        "hsv_descriptors": hsv_descriptors,
        "sobel_z_descriptors": sobel_z_descriptors,
        "grad_descriptors": grad_descriptors,
        "semantic_embeddings": None,
    }


def build_catalog_index(dataset_paths, out_path=None):
    """Build a cross-dataset signature index from one or more compact dataset paths."""
    entries = []
    for raw in dataset_paths:
        p = Path(raw)
        tmp_dirs = []
        try:
            frames = da.discover_frames([p], tmp_dirs)
            sig = extract_dataset_signature(frames, dataset_id=p.resolve().name)
            entries.append(sig)
        finally:
            for td in tmp_dirs:
                shutil.rmtree(td, ignore_errors=True)
    doc = {
        "schema": CATALOG_SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "datasets": entries,
    }
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return doc


def _compare_signature_pair(
    sig_a,
    sig_b,
    *,
    visual_match_mae=DEFAULT_VISUAL_MATCH_MAE,
    max_visual_overlap=DEFAULT_MAX_VISUAL_OVERLAP,
    robust_match_dist=DEFAULT_ROBUST_MATCH_DIST,
    max_robust_overlap=DEFAULT_MAX_ROBUST_OVERLAP,
    cam_pos_radius=DEFAULT_CAM_POS_RADIUS,
    max_cam_overlap=DEFAULT_MAX_CAM_OVERLAP,
    hard_cam_overlap=DEFAULT_HARD_CAM_OVERLAP,
    altitude_radius=DEFAULT_ALTITUDE_RADIUS,
    semantic_cos_thresh=DEFAULT_SEMANTIC_COS_THRESH,
):
    """Symmetric bidirectional comparison between two dataset signatures with game_id, unit-aware 3D spatial fence & floating-origin awareness."""
    ga = spf.normalize_game_id(sig_a.get("game_id"))
    gb = spf.normalize_game_id(sig_b.get("game_id"))
    if ga and gb and ga != gb:
        return None  # Cross-game isolation

    vis_a = np.asarray(sig_a["visual_descriptors"], dtype=np.float32) / 255.0 if sig_a.get("visual_descriptors") else None
    vis_b = np.asarray(sig_b["visual_descriptors"], dtype=np.float32) / 255.0 if sig_b.get("visual_descriptors") else None
    vis_ov = 0.0
    vis_min_mae = None
    shift_vis_ov = 0.0
    shift_vis_min_mae = None
    if vis_a is not None and vis_b is not None and len(vis_a) > 0 and len(vis_b) > 0 and vis_a.shape[1] == vis_b.shape[1]:
        dists = np.abs(vis_a[:, None, :] - vis_b[None, :, :]).mean(axis=-1)
        ov_ab = float((dists.min(axis=1) <= visual_match_mae).mean())
        ov_ba = float((dists.min(axis=0) <= visual_match_mae).mean())
        vis_ov = max(ov_ab, ov_ba)
        vis_min_mae = round(float(dists.min()), 5)

        sdists = _shift_centered_vis_dists(vis_a, vis_b)
        if sdists is not None:
            s_thresh = max(0.035, visual_match_mae * 0.85)
            s_ab = float((sdists.min(axis=1) <= s_thresh).mean())
            s_ba = float((sdists.min(axis=0) <= s_thresh).mean())
            shift_vis_ov = max(s_ab, s_ba)
            shift_vis_min_mae = round(float(sdists.min()), 5)

    # Shift/brightness-invariant chrominance+Sobel histogram overlap
    rob_a = np.asarray(sig_a["robust_descriptors"], dtype=np.float64) if sig_a.get("robust_descriptors") else None
    rob_b = np.asarray(sig_b["robust_descriptors"], dtype=np.float64) if sig_b.get("robust_descriptors") else None
    rob_ov = None
    rob_min_dist = None
    if rob_a is not None and rob_b is not None and len(rob_a) > 0 and len(rob_b) > 0 and rob_a.shape[1] == rob_b.shape[1] == 48:
        rdists = _robust_hist_dists(rob_a, rob_b)
        r_ab = float((rdists.min(axis=1) <= robust_match_dist).mean())
        r_ba = float((rdists.min(axis=0) <= robust_match_dist).mean())
        rob_ov = max(r_ab, r_ba)
        rob_min_dist = round(float(rdists.min()), 5)

    # Optional external semantic embeddings (e.g. DINOv2)
    sem_ov = None
    emb_a = sig_a.get("semantic_embeddings")
    emb_b = sig_b.get("semantic_embeddings")
    if emb_a and emb_b:
        ea = np.asarray(emb_a, dtype=np.float32)
        eb = np.asarray(emb_b, dtype=np.float32)
        if ea.ndim == 2 and eb.ndim == 2 and ea.shape[1] == eb.shape[1] and len(ea) > 0 and len(eb) > 0:
            ea = ea / np.maximum(np.linalg.norm(ea, axis=1, keepdims=True), 1e-8)
            eb = eb / np.maximum(np.linalg.norm(eb, axis=1, keepdims=True), 1e-8)
            cos = ea @ eb.T
            sem_ov = max(float((cos.max(axis=1) >= semantic_cos_thresh).mean()), float((cos.max(axis=0) >= semantic_cos_thresh).mean()))

    # Camera coordinate overlap: unit-normalized (meters) with floating-origin & indoor local-origin protection
    cm_a = str(sig_a.get("coord_mode") or ("floating_origin" if ga in FLOATING_ORIGIN_GAMES else "global_world")).lower()
    cm_b = str(sig_b.get("coord_mode") or ("floating_origin" if gb in FLOATING_ORIGIN_GAMES else "global_world")).lower()
    is_floating = (cm_a == "floating_origin") or (cm_b == "floating_origin")
    is_local = (cm_a == "local_instance") or (cm_b == "local_instance")
    both_indoor = bool(sig_a.get("is_indoor")) and bool(sig_b.get("is_indoor"))

    cam_a, _, _, up_a = spf._extract_poses_m(sig_a)
    cam_b, _, _, up_b = spf._extract_poses_m(sig_b)
    cam_ov = None
    cam_min_dist = None
    alt_ov = None
    if cam_a is not None and cam_b is not None and len(cam_a) > 0 and len(cam_b) > 0 and up_a == up_b:
        ydists = np.abs(cam_a[:, up_a : up_a + 1] - cam_b[None, :, up_b])
        alt_ov = max(float((ydists.min(axis=1) <= altitude_radius).mean()), float((ydists.min(axis=0) <= altitude_radius).mean()))
        if not is_floating:
            cdists = np.linalg.norm(cam_a[:, None, :] - cam_b[None, :, :], axis=-1)
            c_ab = float((cdists.min(axis=1) <= cam_pos_radius).mean())
            c_ba = float((cdists.min(axis=0) <= cam_pos_radius).mean())
            cam_ov = max(c_ab, c_ba)
            cam_min_dist = round(float(cdists.min()), 4)

    eff_vis_ov = max(vis_ov, shift_vis_ov)
    # Gate shift-centered 16x9 overlap by robust histogram (prevents two unrelated low-frequency scenes
    # from aliasing to ~0 after channel mean subtraction and falsely corroborating indoor/zone proximity)
    spatial_vis_ov = max(vis_ov, shift_vis_ov if (rob_ov is None or rob_ov >= 0.40) else 0.0)
    spatial_res = spf.compare_spatial_proximity(sig_a, sig_b, eff_visual_overlap=spatial_vis_ov)
    reasons = []
    if vis_ov >= max_visual_overlap:
        reasons.append(f"visual_overlap={vis_ov:.2f} >= {max_visual_overlap}")
    elif shift_vis_ov >= max_visual_overlap and (rob_ov is None or rob_ov >= 0.40):
        reasons.append(f"shift_brightness_visual_overlap={shift_vis_ov:.2f} >= {max_visual_overlap}")
    elif rob_ov is not None and rob_ov >= max_robust_overlap and shift_vis_ov >= 0.30:
        reasons.append(f"robust_hist_overlap={rob_ov:.2f} >= {max_robust_overlap} & shift_vis={shift_vis_ov:.2f}")

    if sem_ov is not None and sem_ov >= max_visual_overlap:
        reasons.append(f"semantic_overlap={sem_ov:.2f} >= {max_visual_overlap}")

    if not is_floating and not is_local and not both_indoor and cam_ov is not None:
        if cam_ov >= hard_cam_overlap:
            reasons.append(f"camera_pos_overlap={cam_ov:.2f} >= {hard_cam_overlap} (r={cam_pos_radius}m)")
        elif cam_ov >= max_cam_overlap and eff_vis_ov >= 0.25:
            reasons.append(f"camera_pos_overlap={cam_ov:.2f} >= {max_cam_overlap} & visual_overlap={eff_vis_ov:.2f} >= 0.25")
    elif is_floating and alt_ov is not None:
        # Floating-origin games: NEVER trigger on (X,Z) alone; use global altitude Y ONLY with visual corroboration
        if alt_ov >= 0.60 and (eff_vis_ov >= 0.35 or (rob_ov is not None and rob_ov >= 0.70 and eff_vis_ov >= 0.20)):
            reasons.append(f"altitude_y_overlap={alt_ov:.2f} & visual_overlap={eff_vis_ov:.2f}")

    if spatial_res is not None and spatial_res["status"] == "FAIL":
        reasons.extend(spatial_res["reasons"])

    spatial_compared = (
        isinstance(spatial_res, dict)
        and not spatial_res.get("incompatible_up_axis")
        and (
            spatial_res.get("status") == "FAIL"
            or (
                spatial_res.get("min_dist_3d_m") is not None
                and (
                    not is_floating
                    or (
                        spatial_res.get("sobel_z_p90") is not None
                        and spatial_res.get("grad_p90") is not None
                    )
                )
            )
        )
    )
    computed_any = (
        (vis_min_mae is not None)
        or (rob_min_dist is not None)
        or (sem_ov is not None)
        or (not is_floating and cam_min_dist is not None)
        or spatial_compared
    )
    if not computed_any:
        return None  # No real comparable distance was computed (e.g. descriptor dimension mismatch)

    return {
        "visual_overlap_ratio": round(vis_ov, 4),
        "shift_visual_overlap_ratio": round(shift_vis_ov, 4),
        "visual_min_mae": vis_min_mae,
        "shift_visual_min_mae": shift_vis_min_mae,
        "robust_overlap_ratio": round(rob_ov, 4) if rob_ov is not None else None,
        "robust_min_dist": rob_min_dist,
        "semantic_overlap_ratio": round(sem_ov, 4) if sem_ov is not None else None,
        "coord_mode": "floating_origin" if is_floating else ("local_instance" if is_local else "global_world"),
        "cam_pos_overlap_ratio": round(cam_ov, 4) if cam_ov is not None else None,
        "cam_pos_min_dist": cam_min_dist,
        "altitude_y_overlap_ratio": round(alt_ov, 4) if alt_ov is not None else None,
        "spatial_proximity": spatial_res,
        "reasons": reasons,
    }


def _validate_finite_matrix(mat, *, min_width=1, exact_width=None):
    """Return (is_nonempty_valid, err_reason) for an optional 2D numeric descriptor matrix."""
    if mat is None:
        return False, None
    if not isinstance(mat, list):
        return False, "not_list"
    if len(mat) == 0:
        return False, None
    first_len = None
    for row in mat:
        if not isinstance(row, list) or len(row) < min_width:
            return False, "invalid_row"
        if exact_width is not None and len(row) != exact_width:
            return False, f"width_mismatch:{len(row)}!={exact_width}"
        if first_len is None:
            first_len = len(row)
        elif len(row) != first_len:
            return False, "ragged_matrix"
        if not all(qa._is_finite_number(v) for v in row):
            return False, "non_finite_value"
    return True, None


def _validate_catalog_entry(entry, *, expected_vis_dim=None):
    """Validate that a catalog index entry has a non-empty dataset_id and at least one real comparable
    visual, semantic, or corroborated 3D spatial signature (rejecting stubs, ragged/bad dims & non-finite values)."""
    if not isinstance(entry, dict):
        return False, "entry_not_object"
    oid = entry.get("dataset_id")
    if not isinstance(oid, str) or not oid.strip():
        return False, "missing_dataset_id"
    vis = entry.get("visual_descriptors")
    has_vis = False
    if vis is not None:
        ok_vis, vis_err = _validate_finite_matrix(vis, min_width=3)
        if vis_err is not None:
            return False, f"invalid_visual_descriptors:{vis_err}"
        if ok_vis:
            first_len = len(vis[0])
            dshape = entry.get("descriptor_shape")
            if isinstance(dshape, list) and len(dshape) == 3 and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in dshape):
                shape_dim = dshape[0] * dshape[1] * dshape[2]
                if first_len != shape_dim:
                    return False, f"descriptor_shape_mismatch:{first_len}!={shape_dim}"
            req_dim = expected_vis_dim if expected_vis_dim is not None else (9 * 16 * 3)
            if first_len != req_dim:
                return False, f"visual_descriptor_dim_mismatch:{first_len}!={req_dim}"
            has_vis = True

    sem = entry.get("semantic_embeddings")
    has_sem = False
    if sem is not None:
        ok_sem, sem_err = _validate_finite_matrix(sem, min_width=1)
        if sem_err is not None:
            return False, f"invalid_semantic_embeddings:{sem_err}"
        has_sem = ok_sem

    # Validate optional spatial + structural descriptors (allows spf.build_spatial_index entries without visual_descriptors)
    has_spatial = False
    sob_raw = entry.get("sobel_z_descriptors")
    grad_raw = entry.get("grad_descriptors")
    ok_sob, sob_err = _validate_finite_matrix(sob_raw, min_width=spf.SPATIAL_SOBEL_Z_DIM, exact_width=spf.SPATIAL_SOBEL_Z_DIM)
    if sob_err is not None:
        return False, f"invalid_sobel_z_descriptors:{sob_err}"
    ok_grad, grad_err = _validate_finite_matrix(grad_raw, min_width=spf.SPATIAL_GRAD_DIM, exact_width=spf.SPATIAL_GRAD_DIM)
    if grad_err is not None:
        return False, f"invalid_grad_descriptors:{grad_err}"
    _ok_hsv, hsv_err = _validate_finite_matrix(entry.get("hsv_descriptors"), min_width=spf.SPATIAL_HSV_DIM, exact_width=spf.SPATIAL_HSV_DIM)
    if hsv_err is not None:
        return False, f"invalid_hsv_descriptors:{hsv_err}"

    cam_pos = entry.get("camera_positions")
    if isinstance(cam_pos, list) and len(cam_pos) > 0:
        ok_sp, sp_err = spf.validate_spatial_index_entry(entry)
        if not ok_sp:
            return False, f"invalid_spatial_entry:{sp_err}"
        gid = spf.normalize_game_id(entry.get("game_id"))
        cm = str(entry.get("coord_mode") or ("floating_origin" if gid in FLOATING_ORIGIN_GAMES else "global_world")).lower()
        if cm == "floating_origin" or gid in FLOATING_ORIGIN_GAMES:
            has_spatial = (
                ok_sob
                and ok_grad
                and (spf._unit_rows(sob_raw, expected_dim=spf.SPATIAL_SOBEL_Z_DIM) is not None)
                and (spf._unit_rows(grad_raw, expected_dim=spf.SPATIAL_GRAD_DIM) is not None)
            )
        else:
            has_spatial = True
    elif cam_pos is not None and not isinstance(cam_pos, list):
        return False, "invalid_camera_positions"

    if not (has_vis or has_sem or has_spatial):
        return False, "missing_comparable_signature"
    return True, None


def evaluate_grt6_cross_dataset_dedup(
    frames,
    *,
    dataset_id,
    dataset_role="training",
    catalog_index_path=None,
    reference_datasets=None,
    require_catalog_index=False,
    visual_match_mae=DEFAULT_VISUAL_MATCH_MAE,
    max_visual_overlap=DEFAULT_MAX_VISUAL_OVERLAP,
    robust_match_dist=DEFAULT_ROBUST_MATCH_DIST,
    max_robust_overlap=DEFAULT_MAX_ROBUST_OVERLAP,
    cam_pos_radius=DEFAULT_CAM_POS_RADIUS,
    max_cam_overlap=DEFAULT_MAX_CAM_OVERLAP,
    hard_cam_overlap=DEFAULT_HARD_CAM_OVERLAP,
):
    """Compare candidate dataset against an existing delivery catalog index and/or opt-in --reference-datasets."""
    ref_list = list(reference_datasets or [])
    # Enforce mandatory --catalog-index BEFORE handling opt-in direct --reference-datasets
    if require_catalog_index and not catalog_index_path:
        return {
            "gate": "G-RT6",
            "status": "FAIL",
            "violation_count": 1,
            "violations": [{"kind": "missing_catalog_index", "detail": "强制要求 --catalog-index 但未提供"}],
        }
    if not catalog_index_path and not ref_list:
        if dataset_role == "training":
            return {
                "gate": "G-RT6",
                "status": "INCOMPLETE",
                "reason": "missing_catalog_index_for_training",
                "violation_count": 0,
                "violations": [],
            }
        return {
            "gate": "G-RT6",
            "status": "SKIP",
            "reason": "catalog_index_not_provided",
            "violation_count": 0,
            "violations": [],
        }

    tagged_others = []
    if catalog_index_path:
        cat_p = Path(catalog_index_path)
        if not cat_p.is_file():
            raise AdversarialAuditError(f"catalog index 不存在: {cat_p}")
        try:
            cat_doc = json.loads(cat_p.read_text(encoding="utf-8"))
        except Exception as exc:
            return {
                "gate": "G-RT6",
                "status": "FAIL",
                "violation_count": 1,
                "violations": [{"kind": "empty_or_invalid_catalog_index", "detail": f"catalog index JSON 解析失败: {exc}"}],
            }
        cat_entries = cat_doc.get("datasets") if isinstance(cat_doc, dict) else None
        if not isinstance(cat_entries, list) or len(cat_entries) == 0:
            return {
                "gate": "G-RT6",
                "status": "FAIL",
                "compared_datasets": 0,
                "violation_count": 1,
                "violations": [{"kind": "empty_or_invalid_catalog_index", "detail": "catalog index 为空或缺少非空 datasets 列表，拒绝空索引绕过"}],
            }
        for entry in cat_entries:
            tagged_others.append((True, entry))

    if ref_list:
        for raw_ref in ref_list:
            rp = Path(raw_ref)
            if not rp.exists():
                raise AdversarialAuditError(f"参考数据集路径不存在: {rp}")
            tmp_ref = []
            try:
                rframes = da.discover_frames([rp], tmp_ref)
                ref_id = spf.strip_archive_suffix(rp.resolve().name) or rp.resolve().name
                tagged_others.append((False, extract_dataset_signature(rframes, dataset_id=ref_id)))
            finally:
                for td in tmp_ref:
                    shutil.rmtree(td, ignore_errors=True)

    cand = extract_dataset_signature(frames, dataset_id=dataset_id)
    cand_digest = cand["artifact_digest"]
    cand_vis_dim = len(cand["visual_descriptors"][0]) if cand.get("visual_descriptors") else None

    matches = []
    spatial_warnings = []
    violations = []
    compared = 0
    catalog_compared = 0
    valid_entries = 0
    valid_catalog_entries = 0
    self_excluded = 0

    for entry_idx, (from_catalog, other) in enumerate(tagged_others):
        ok_entry, err_reason = _validate_catalog_entry(other, expected_vis_dim=cand_vis_dim)
        if not ok_entry:
            violations.append({
                "entry_index": entry_idx,
                "kind": "invalid_catalog_index_entry",
                "reason": err_reason,
                "detail": f"catalog index 第 {entry_idx} 项无效 ({err_reason})，拒绝占位/畸形索引条目绕过",
            })
            continue
        valid_entries += 1
        if from_catalog:
            valid_catalog_entries += 1
        oid = str(other["dataset_id"]).strip()
        # Exclude self ONLY when BOTH dataset_id AND real digest (artifact_digest or spatial_digest) match
        if spf.is_same_dataset_self(cand, other):
            self_excluded += 1
            continue

        res = _compare_signature_pair(
            cand,
            other,
            visual_match_mae=visual_match_mae,
            max_visual_overlap=max_visual_overlap,
            robust_match_dist=robust_match_dist,
            max_robust_overlap=max_robust_overlap,
            cam_pos_radius=cam_pos_radius,
            max_cam_overlap=max_cam_overlap,
            hard_cam_overlap=hard_cam_overlap,
        )
        if res is None:
            continue
        compared += 1
        if from_catalog:
            catalog_compared += 1
        rec = {"other_dataset_id": oid, **{k: v for k, v in res.items() if k != "reasons"}}
        sp_info = res.get("spatial_proximity")
        if (
            max(res["visual_overlap_ratio"], res["shift_visual_overlap_ratio"]) > 0.10
            or (res["cam_pos_overlap_ratio"] is not None and res["cam_pos_overlap_ratio"] > 0.15)
            or (isinstance(sp_info, dict) and sp_info.get("status") in ("WARN", "FAIL"))
        ):
            matches.append(rec)
        if isinstance(sp_info, dict) and sp_info.get("status") == "WARN":
            spatial_warnings.append({"other_dataset_id": oid, **sp_info})
        if res["reasons"]:
            violations.append({
                **rec,
                "kind": "cross_dataset_duplicate",
                "reasons": res["reasons"],
                "detail": f"与已有交付集 {oid} 高度重合: {'; '.join(res['reasons'])}",
            })

    if valid_entries == 0:
        violations.append({
            "kind": "empty_or_invalid_catalog_index",
            "detail": "catalog index 不含任何可比较的有效数据集签名",
        })

    status = "PASS"
    reason = None
    if violations:
        status = "FAIL"
    elif require_catalog_index and catalog_compared == 0:
        violations.append({
            "kind": "no_comparable_catalog_entries",
            "self_excluded": self_excluded,
            "valid_catalog_entries": valid_catalog_entries,
            "catalog_compared": catalog_compared,
            "detail": (
                f"强制跨集查重模式下有效同游戏 catalog 对比数为 0 "
                f"(valid_catalog_entries={valid_catalog_entries}, self_excluded={self_excluded})，拒绝零对比放行"
            ),
        })
        status = "FAIL"
    elif compared == 0:
        if dataset_role == "training":
            status = "INCOMPLETE"
            reason = "no_comparable_catalog_entries"

    matches.sort(key=lambda m: (-max(m["visual_overlap_ratio"], m["shift_visual_overlap_ratio"]), -(m["cam_pos_overlap_ratio"] or 0.0)))
    out = {
        "gate": "G-RT6",
        "status": status,
        "coord_mode": cand["coord_mode"],
        "game_id": cand["game_id"],
        "artifact_digest": cand_digest,
        "spatial_digest": cand["spatial_digest"],
        "valid_catalog_entries": valid_entries,
        "self_excluded": self_excluded,
        "compared_datasets": compared,
        "catalog_compared_datasets": catalog_compared,
        "top_overlaps": matches[:10],
        "spatial_warnings": spatial_warnings[:10],
        "violation_count": len(violations),
        "violations": violations,
    }
    if reason:
        out["reason"] = reason
    return out


def audit_catalog_nxn(
    catalog_index_path,
    *,
    visual_match_mae=DEFAULT_VISUAL_MATCH_MAE,
    max_visual_overlap=DEFAULT_MAX_VISUAL_OVERLAP,
    robust_match_dist=DEFAULT_ROBUST_MATCH_DIST,
    max_robust_overlap=DEFAULT_MAX_ROBUST_OVERLAP,
    cam_pos_radius=DEFAULT_CAM_POS_RADIUS,
    max_cam_overlap=DEFAULT_MAX_CAM_OVERLAP,
    hard_cam_overlap=DEFAULT_HARD_CAM_OVERLAP,
):
    """Run full N x N cross-dataset duplicate matrix over a catalog index JSON (game_id & floating-origin safe)."""
    cat_p = Path(catalog_index_path)
    if not cat_p.is_file():
        raise AdversarialAuditError(f"catalog index 不存在: {cat_p}")
    cat_doc = json.loads(cat_p.read_text(encoding="utf-8"))
    raw_datasets = cat_doc.get("datasets") if isinstance(cat_doc, dict) else None
    if not isinstance(raw_datasets, list) or len(raw_datasets) == 0:
        return {
            "schema": CATALOG_SCHEMA,
            "catalog_index": str(cat_p),
            "datasets_total": 0,
            "pairs_compared": 0,
            "duplicate_pair_count": 0,
            "invalid_entries": [{"entry_index": -1, "reason": "empty_or_missing_datasets"}],
            "verdict": "FAIL",
            "duplicate_pairs": [],
        }

    datasets = []
    invalid_entries = []
    for idx, entry in enumerate(raw_datasets):
        ok_e, err_r = _validate_catalog_entry(entry)
        if not ok_e:
            invalid_entries.append({"entry_index": idx, "reason": err_r})
        else:
            datasets.append(entry)

    duplicate_pairs = []
    n = len(datasets)
    pairs_compared = 0
    for i in range(n):
        ds_a = datasets[i]
        id_a = str(ds_a.get("dataset_id") or "")
        for j in range(i + 1, n):
            ds_b = datasets[j]
            id_b = str(ds_b.get("dataset_id") or "")
            res = _compare_signature_pair(
                ds_a,
                ds_b,
                visual_match_mae=visual_match_mae,
                max_visual_overlap=max_visual_overlap,
                robust_match_dist=robust_match_dist,
                max_robust_overlap=max_robust_overlap,
                cam_pos_radius=cam_pos_radius,
                max_cam_overlap=max_cam_overlap,
                hard_cam_overlap=hard_cam_overlap,
            )
            if res is None:
                continue
            pairs_compared += 1
            if res["reasons"]:
                duplicate_pairs.append({
                    "dataset_a": id_a,
                    "dataset_b": id_b,
                    **res,
                })

    duplicate_pairs.sort(key=lambda r: (-max(r["visual_overlap_ratio"], r["shift_visual_overlap_ratio"]), -(r["cam_pos_overlap_ratio"] or 0.0)))
    return {
        "schema": CATALOG_SCHEMA,
        "catalog_index": str(cat_p),
        "datasets_total": n,
        "pairs_compared": pairs_compared,
        "duplicate_pair_count": len(duplicate_pairs),
        "invalid_entries": invalid_entries,
        "verdict": "PASS" if (not duplicate_pairs and not invalid_entries) else "FAIL",
        "duplicate_pairs": duplicate_pairs,
    }


# ── G-RT7: Training vs samples/ Label Validation + Qwen4 Adversarial Vision Red-Team Hook ──

QWEN_PROMPT_CONSUMER = (
    "你是严苛的客户验收对抗红队审图官。假设这份真实交付 PNG 数据存在缺陷，必须尽力挑刺！\n"
    "这是【消费者视角多通道拼图】（RGBA 已叠纯黑底渲染），数据集：{dataset_id}，通道：{channels}。\n"
    "严查：1) black_blocks（albedo/normal/material/tonemapped 是否有纯黑块或 Alpha 镂空发黑）；"
    "2) channel_corrupt（通道错乱/全黑/不对齐/花屏）；3) ui_leak（无 UI 通道漏出 HUD）；"
    "4) uid_or_popup（任何子图露出数字 UID 或弹窗）；5) bad_composition（菜单/卡墙/废片）。\n"
    '仅输出合法 JSON：{{"verdict":"REJECT|CONDITIONAL|PASS","black_blocks":false,"channel_corrupt":false,'
    '"ui_leak":false,"uid_or_popup":false,"defects":["[通道-位置] 缺陷"],"summary":"一句中文判词"}}'
)

QWEN_PROMPT_FILMSTRIP = (
    "你是严苛的客户验收对抗红队审图官。假设这份数据集存在静止灌水或重复废片，必须尽力挑刺！\n"
    "这是真实交付 PNG 的【全集均匀抽样胶片条】（{n_shown} 格，原集共 {total_frames} 帧），数据集：{dataset_id}。\n"
    "严查静止/近重复灌水（≥50% 近重复或独立视角 ≤3 必判 REJECT）、卡墙贴岩、单调菜单、黑屏/花屏/UI 闪现、运动模糊。\n"
    '仅输出合法 JSON：{{"verdict":"REJECT|CONDITIONAL|PASS","static_or_duplicate":false,'
    '"distinct_views_est":8,"duplicate_ratio_est":0.1,"defects":["[#帧号] 缺陷"],"summary":"一句中文判词"}}'
)

QWEN_REQUIRED_BOOL_KEYS = {
    "consumer": ("black_blocks", "channel_corrupt", "ui_leak", "uid_or_popup"),
    "filmstrip": ("static_or_duplicate",),
    "detail": ("shadow_blur_mosaic", "edge_ghosting_blur", "overall_blur"),
}

QWEN_PROMPT_DETAIL = (
    "你是严苛的客户验收对抗红队审图官。假设这张 1440p 原图存在阴影糊化、外缘重影、整体发糊或右下角 UID 漏出，必须尽力挑刺！\n"
    "这是 1440p tonemapped.png 的 1:1 无缩放 512x512 四联裁片（左上外缘、右下角 UID 区域、中心、暗部阴影区），数据集：{dataset_id}。\n"
    "严查阴影低分辨率马赛克/糊化、外缘双影/重影/径向模糊、整体发糊/运动模糊/伪高清，以及右下角是否露出数字 UID，有明显缺陷必判 REJECT！\n"
    '仅输出合法 JSON：{{"verdict":"REJECT|CONDITIONAL|PASS","shadow_blur_mosaic":false,'
    '"edge_ghosting_blur":false,"overall_blur":false,"defects":["[区块] 缺陷"],"summary":"一句中文判词"}}'
)


def _find_shadow_crop_xy(rgb_arr, crop_size=512):
    h, w, _ = rgb_arr.shape
    cs = min(crop_size, h, w)
    ds = max(1, min(8, cs // 16))
    lum = _rgb_to_luma(rgb_arr[::ds, ::ds])
    hs, ws = lum.shape
    cs_s = max(2, cs // ds)
    step = max(1, cs_s // 4)
    best_score, best_xy = -1.0, (max(0, (w - cs) // 2), max(0, h - cs))
    for y in range(0, max(1, hs - cs_s + 1), step):
        for x in range(0, max(1, ws - cs_s + 1), step):
            patch = lum[y : y + cs_s, x : x + cs_s]
            std = float(patch.std())
            if std < 3.0:
                continue
            sh_f = float(((patch >= 8.0) & (patch <= 115.0)).mean())
            lt_f = float((patch > 115.0).mean())
            score = min(sh_f, 0.72) * min(lt_f, 0.45) * std
            if score > best_score:
                best_score = score
                best_xy = (min(x * ds, w - cs), min(y * ds, h - cs))
    return best_xy


def _tile_with_label(im, label, target_w=None):
    if target_w is not None and im.width != target_w:
        nh = max(1, int(round(im.height * target_w / float(im.width))))
        im = im.resize((target_w, nh), Image.Resampling.LANCZOS)
    bar_h = 22
    out = Image.new("RGB", (im.width, im.height + bar_h), (24, 24, 28))
    draw = ImageDraw.Draw(out)
    draw.text((6, 4), label, fill=(240, 240, 245), font=ImageFont.load_default())
    out.paste(im, (0, bar_h))
    return out


def _compose_collage(tiles, cols, title, pad=4):
    rows = (len(tiles) + cols - 1) // cols
    tw = max(t.width for t in tiles)
    th = max(t.height for t in tiles)
    title_h = 28
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, title_h + rows * th + (rows + 1) * pad), (14, 14, 18))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), title, fill=(255, 220, 120), font=ImageFont.load_default())
    for idx, t in enumerate(tiles):
        r, c = divmod(idx, cols)
        canvas.paste(t, (pad + c * (tw + pad), title_h + pad + r * (th + pad)))
    return canvas


def generate_redteam_collages(frames, out_dir, dataset_id, *, target_frame_indices=None):
    """Generate the 3 zero-trust adversarial collages from final compact PNGs.
    Always includes adversarial target frames (first, last, worst lap14, worst wall-clip) and 1:1 bottom-right UID crop.
    """
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    ordered = _order_frames(frames)
    n = len(ordered)
    mid_idx = n // 2
    adv_targets = []
    if target_frame_indices:
        for t in target_frame_indices:
            if isinstance(t, int) and 0 <= t < n and t not in adv_targets:
                adv_targets.append(t)
    # Pick worst adversarial target frame for detail_crops if provided, else mid_idx
    detail_idx = adv_targets[0] if adv_targets else mid_idx
    mid = ordered[mid_idx]
    detail_fr = ordered[detail_idx]

    tiers = mid["meta"].get("tiers") or {}
    hi_tier = _pick_tier_by_pref(tiers, highest=True)
    detail_tiers = detail_fr["meta"].get("tiers") or {}
    tier_1440 = _pick_tier_by_pref(detail_tiers, pref_h=1440, highest=True)
    strip_tier = _pick_tier_by_pref(tiers, pref_h=720, highest=False)

    paths = {}
    channels_present = []

    # 1. consumer_channels.jpg (RGBA-over-black)
    ch_tiles = []
    for ch, lbl in (
        ("tonemapped", "tonemapped [NO-UI]"),
        ("albedo", "albedo"),
        ("normal", "normal"),
        ("material", "material"),
        ("ui", "ui [HUD: check UID only]"),
    ):
        item = (tiers.get(hi_tier) or {}).get(ch)
        if item and str(item.get("file", "")).lower().endswith(".png"):
            rel = PurePosixPath(item["file"]).as_posix()
            mode, _, arr = _decode_png_pil(da._read_member_bytes(mid["source"], rel))
            im = Image.fromarray(_rgba_over_black_rgb(arr), "RGB")
            channels_present.append(ch)
            ch_tiles.append((f"{lbl} ({im.width}x{im.height} {mode})", im))
    if ch_tiles:
        cols = 1 if len(ch_tiles) == 1 else 2
        tw = min(1440, ch_tiles[0][1].width) if cols == 1 else min(960, max(x[1].width for x in ch_tiles))
        tiles = [_tile_with_label(im, lbl, target_w=tw) for lbl, im in ch_tiles]
        p1 = out_p / "consumer_channels.jpg"
        _compose_collage(tiles, cols, f"{dataset_id} | {mid['name']} ({hi_tier}) | RGBA-over-BLACK").save(
            p1, "JPEG", quality=90, subsampling=0
        )
        paths["consumer"] = p1

    # 2. filmstrip.jpg (up to 12 frames, ALWAYS including first, last, and adversarial target frames)
    mandatory = {0, n - 1, mid_idx}
    for t in adv_targets:
        mandatory.add(t)
    base_idxs = set(_sample_indices(n, 12))
    merged = sorted(mandatory | base_idxs)
    if len(merged) > 12:
        # Keep all mandatory indices, fill remaining slots evenly from base_idxs
        keep = set(mandatory)
        rem_slots = max(0, 12 - len(keep))
        extras = [i for i in sorted(base_idxs) if i not in keep]
        if rem_slots > 0 and extras:
            for pick in _sample_indices(len(extras), rem_slots):
                keep.add(extras[pick])
        idxs = sorted(keep)
    else:
        idxs = merged

    strip_tiles = []
    for idx in idxs:
        fr = ordered[idx]
        ft = fr["meta"].get("tiers") or {}
        t_use = strip_tier if strip_tier in ft and "tonemapped" in ft[strip_tier] else _pick_tier_by_pref(ft, highest=False)
        item = (ft.get(t_use) or {}).get("tonemapped") if t_use else None
        if item and str(item.get("file", "")).lower().endswith(".png"):
            _, _, arr = _decode_png_pil(da._read_member_bytes(fr["source"], PurePosixPath(item["file"]).as_posix()))
            im = Image.fromarray(_rgba_over_black_rgb(arr), "RGB")
            tag = " [ADV]" if idx in adv_targets else (" [TAIL]" if idx == n - 1 else "")
            strip_tiles.append(_tile_with_label(im, f"#{idx}/{n} {fr['name']}{tag}", target_w=min(480, im.width)))
    if strip_tiles:
        p2 = out_p / "filmstrip.jpg"
        _compose_collage(strip_tiles, min(4, len(strip_tiles)), f"{dataset_id} | filmstrip ({n} frames)").save(
            p2, "JPEG", quality=88
        )
        paths["filmstrip"] = p2

    # 3. detail_crops.jpg (4 x 512x512 1:1 UNSCALED, explicitly including BOTTOM-RIGHT UID ZONE)
    item1440 = (detail_tiers.get(tier_1440) or {}).get("tonemapped") if tier_1440 else None
    if item1440 and str(item1440.get("file", "")).lower().endswith(".png"):
        _, _, arr = _decode_png_pil(da._read_member_bytes(detail_fr["source"], PurePosixPath(item1440["file"]).as_posix()))
        rgb = _rgba_over_black_rgb(arr)
        im = Image.fromarray(rgb, "RGB")
        h, w, _ = rgb.shape
        cs = min(512, h, w)
        cx, cy = (w - cs) // 2, (h - cs) // 2
        sx, sy = _find_shadow_crop_xy(rgb, crop_size=cs)
        crop_tiles = [
            _tile_with_label(im.crop((0, 0, cs, cs)), f"TOP-LEFT EDGE {cs}x{cs} 1:1"),
            _tile_with_label(im.crop((w - cs, h - cs, w, h)), f"BOTTOM-RIGHT (UID ZONE) {cs}x{cs} 1:1"),
            _tile_with_label(im.crop((cx, cy, cx + cs, cy + cs)), f"CENTER {cs}x{cs} 1:1"),
            _tile_with_label(im.crop((sx, sy, sx + cs, sy + cs)), f"SHADOW/DARK ({sx},{sy}) 1:1"),
        ]
        p3 = out_p / "detail_crops.jpg"
        _compose_collage(crop_tiles, 2, f"{dataset_id} | {detail_fr['name']} ({tier_1440}) | 1:1 UNSCALED").save(
            p3, "JPEG", quality=95, subsampling=0
        )
        paths["detail"] = p3

    return {
        "paths": paths,
        "channels_present": channels_present,
        "n_shown": len(strip_tiles),
        "total_frames": n,
        "tier_1440": tier_1440,
        "filmstrip_indices": idxs,
        "detail_frame": detail_fr["name"],
    }


def _validate_vlm_schema(parsed, kind):
    """Strictly validate required VLM JSON response fields (never default missing booleans to False)."""
    if not isinstance(parsed, dict):
        return False, "response_not_json_object", []
    verdict = str(parsed.get("verdict") or "").strip().upper()
    if verdict not in ("REJECT", "CONDITIONAL", "PASS"):
        return False, f"invalid_verdict:{verdict!r}", []
    req_keys = QWEN_REQUIRED_BOOL_KEYS.get(kind, ())
    missing_or_bad = []
    true_defects = []
    for k in req_keys:
        if k not in parsed or not isinstance(parsed[k], bool):
            missing_or_bad.append(k)
        elif parsed[k] is True:
            true_defects.append(k)
    if missing_or_bad:
        return False, f"missing_or_nonbool_fields:{missing_or_bad}", true_defects
    return True, None, true_defects


def _call_qwen_vision(
    img_path,
    prompt,
    *,
    url,
    api_key,
    model,
    fallback_model=None,
    collage_kind="consumer",
    timeout_s=120.0,
    max_retries=4,
):
    b64 = base64.b64encode(Path(img_path).read_bytes()).decode("ascii")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _try_model(mdl, retries):
        body = {
            "model": mdl,
            "max_tokens": 1800,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        if "qwen" in mdl.lower():
            body["reasoning_effort"] = "low"
        else:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        payload = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        last_err = None
        last_kind = "schema_error"
        for attempt in range(retries):
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            try:
                with opener.open(req, timeout=timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                txt = (raw["choices"][0]["message"].get("content") or "").strip()
                parsed = da._extract_json_object(txt)
                if isinstance(parsed, dict) and "verdict" not in parsed and len(parsed) == 1:
                    inner = next(iter(parsed.values()))
                    if isinstance(inner, dict) and "verdict" in inner:
                        parsed = inner
                ok_schema, err_msg, _ = _validate_vlm_schema(parsed, collage_kind)
                if ok_schema:
                    parsed["verdict"] = str(parsed["verdict"]).strip().upper()
                    return {"ok": True, "model": mdl, "data": parsed}
                last_err = err_msg
                last_kind = "schema_error"
            except urllib.error.HTTPError as exc:
                last_err = f"HTTP {exc.code}"
                if exc.code in (429, 500, 502, 503, 504, 529):
                    last_kind = "service_unavailable"
                    time.sleep(min(20.0, (2.0 ** attempt) + random.uniform(0.1, 0.8)))
                    continue
                last_kind = "http_error"
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                last_kind = "service_unavailable"
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                last_kind = "schema_error"
            if attempt + 1 < retries:
                time.sleep(min(10.0, 1.0 + attempt))
        return {"ok": False, "model": mdl, "error": last_err, "error_kind": last_kind}

    res = _try_model(model, max_retries)
    if res["ok"] or not fallback_model:
        return res
    fb = _try_model(fallback_model, 2)
    if fb["ok"]:
        fb["fallback_from"] = res.get("error")
        return fb
    err_kind = "service_unavailable" if (
        res.get("error_kind") == "service_unavailable" or fb.get("error_kind") == "service_unavailable"
    ) else "schema_error"
    return {
        "ok": False,
        "model": f"{model}->{fallback_model}",
        "error": f"{res.get('error')} | {fb.get('error')}",
        "error_kind": err_kind,
    }


def evaluate_grt7_qwen_and_role(
    frames,
    *,
    dataset_id,
    inputs=None,
    dataset_role="auto",
    min_training_frames=DEFAULT_MIN_TRAINING_FRAMES,
    qwen_redteam=False,
    qwen_url=DEFAULT_QWEN_URL,
    qwen_model=DEFAULT_QWEN_MODEL,
    qwen_fallback_model=DEFAULT_QWEN_FALLBACK_MODEL,
    qwen_api_key=None,
    qwen_key_file=DEFAULT_QWEN_KEY_FILE,
    qwen_strict_conditional=True,
    collage_dir=None,
    target_frame_indices=None,
):
    """Sub-check 7A: training vs samples/ label & bucket separation. Sub-check 7B: --qwen-redteam 3-collage vision hook."""
    violations = []

    # ── 7A: Training vs samples/ label validation ──
    manifest_role = None
    manifest_tags = set()
    in_samples_dir = False
    for raw in (inputs or []):
        p_str = str(raw)
        if "/samples/" in f"/{p_str}/" or "\\samples\\" in p_str:
            in_samples_dir = True
        mp = Path(raw) / "dataset-manifest.json" if Path(raw).is_dir() else None
        if mp and mp.is_file():
            try:
                mdoc = json.loads(mp.read_text(encoding="utf-8"))
                manifest_role = mdoc.get("role") or mdoc.get("delivery_bucket") or manifest_role
                for tg in (mdoc.get("tags") or []):
                    if isinstance(tg, str):
                        manifest_tags.add(tg.lower())
            except Exception:
                pass
    for f in frames:
        for tg in (f["meta"].get("tags") or []):
            if isinstance(tg, str):
                manifest_tags.add(tg.lower())

    sample_signals = []
    if SAMPLE_NAME_RE.search(dataset_id):
        sample_signals.append(f"name_matches_sample_pattern:{dataset_id}")
    hit_tags = sorted(manifest_tags & SAMPLE_TAG_KEYWORDS)
    if hit_tags:
        sample_signals.append(f"sample_tags:{hit_tags}")
    if len(frames) < min_training_frames:
        sample_signals.append(f"frame_count={len(frames)}<{min_training_frames}")

    eff_role = dataset_role
    if eff_role == "auto":
        if in_samples_dir or (isinstance(manifest_role, str) and "sample" in manifest_role.lower()):
            eff_role = "sample"
        else:
            eff_role = "training"

    if eff_role == "training" and sample_signals:
        violations.append({
            "kind": "sample_leaked_into_training_bucket",
            "effective_role": eff_role,
            "sample_signals": sample_signals,
            "detail": f"疑似样张/特殊采集集混入训练集目录（应移入 samples/ 并标明 sample）: {', '.join(sample_signals)}",
        })
    if eff_role == "sample" and isinstance(manifest_role, str) and manifest_role.lower() == "training":
        violations.append({
            "kind": "sample_manifest_role_mismatch",
            "manifest_role": manifest_role,
            "detail": "位于 samples/ 或声明为 sample，但 dataset-manifest.json 仍标注 role='training'",
        })

    role_check = {
        "effective_role": eff_role,
        "in_samples_dir": in_samples_dir,
        "manifest_role": manifest_role,
        "sample_signals": sample_signals,
        "status": "PASS" if not violations else "FAIL",
    }

    # ── 7B: Optional Vision Red-Team 3-collage audit (strictly CLI/env configured, fail-closed, PENDING_VLM on 503) ──
    qwen_block = {"status": "SKIP", "reason": "qwen_redteam_disabled"}
    vlm_pending = False
    if qwen_redteam:
        resolved_url = (
            qwen_url
            or os.environ.get("QWEN_API_URL")
            or os.environ.get("VISION_API_URL")
        )
        if not resolved_url:
            base = os.environ.get("VISION_API_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
            if base:
                resolved_url = f"{base.rstrip('/')}/chat/completions"
        resolved_model = (
            qwen_model
            or os.environ.get("QWEN_MODEL")
            or os.environ.get("VISION_MODEL")
        )
        resolved_fallback = (
            qwen_fallback_model
            or os.environ.get("QWEN_FALLBACK_MODEL")
            or os.environ.get("VISION_FALLBACK_MODEL")
        )
        if not resolved_url or not resolved_model:
            raise AdversarialAuditError(
                "--qwen-redteam 必须显式配置视觉 API 端点与模型名（通过 --qwen-url/--qwen-model "
                "或环境变量 QWEN_API_URL/VISION_API_URL 与 QWEN_MODEL/VISION_MODEL）"
            )

        key = (
            qwen_api_key
            or os.environ.get("QWEN_API_KEY")
            or os.environ.get("VISION_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        key_file = qwen_key_file or os.environ.get("QWEN_API_KEY_FILE") or os.environ.get("VISION_API_KEY_FILE")
        if not key and key_file:
            kf = Path(key_file)
            if not kf.is_file():
                raise AdversarialAuditError(f"指定的视觉 API Key 文件不存在: {kf}")
            key = kf.read_text(encoding="utf-8").strip()

        tmp_cdir = None
        use_dir = Path(collage_dir) if collage_dir else None
        if use_dir is None:
            tmp_cdir = Path(tempfile.mkdtemp(prefix="adv_audit_qwen_"))
            use_dir = tmp_cdir
        try:
            col = generate_redteam_collages(frames, use_dir, dataset_id, target_frame_indices=target_frame_indices)
            prompts = {
                "consumer": QWEN_PROMPT_CONSUMER.format(
                    dataset_id=dataset_id, channels=", ".join(col["channels_present"]) or "unknown"
                ),
                "filmstrip": QWEN_PROMPT_FILMSTRIP.format(
                    dataset_id=dataset_id, n_shown=col["n_shown"], total_frames=col["total_frames"]
                ),
                "detail": QWEN_PROMPT_DETAIL.format(dataset_id=dataset_id),
            }
            q_results = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
                futs = {
                    ex.submit(
                        _call_qwen_vision,
                        path,
                        prompts[kind],
                        url=resolved_url,
                        api_key=key,
                        model=resolved_model,
                        fallback_model=resolved_fallback,
                        collage_kind=kind,
                    ): kind
                    for kind, path in col["paths"].items()
                }
                for fut in concurrent.futures.as_completed(futs):
                    kind = futs[fut]
                    q_results[kind] = fut.result()

            q_failed = []
            q_pending = []
            for kind, res in sorted(q_results.items()):
                if not res.get("ok"):
                    if res.get("error_kind") == "service_unavailable":
                        q_pending.append({
                            "collage": kind,
                            "kind": "vlm_service_unavailable",
                            "detail": f"视觉服务暂不可用 [{kind}]: {res.get('error')}（严禁 fail-open，进入 PENDING_VLM 队列）",
                        })
                    else:
                        q_failed.append({"collage": kind, "kind": "qwen_api_error", "detail": str(res.get("error"))})
                else:
                    data = res.get("data")
                    ok_schema, err_msg, true_defects = _validate_vlm_schema(data, kind)
                    if not ok_schema:
                        q_failed.append({
                            "collage": kind,
                            "kind": "vlm_invalid_response_schema",
                            "detail": f"视觉模型返回字段不完整/非法 [{kind}]: {err_msg}",
                        })
                        continue
                    verdict = str(data["verdict"]).strip().upper()
                    if true_defects:
                        q_failed.append({
                            "collage": kind,
                            "kind": "qwen_redteam_hard_defect",
                            "verdict": verdict,
                            "hard_defects": true_defects,
                            "summary": data.get("summary"),
                            "defects": data.get("defects"),
                            "detail": f"视觉对抗审图 [{kind}] 命中硬缺陷布尔项 {true_defects} (verdict={verdict})，一票否决 FAIL",
                        })
                    elif verdict == "REJECT" or (qwen_strict_conditional and verdict == "CONDITIONAL"):
                        q_failed.append({
                            "collage": kind,
                            "kind": f"qwen_redteam_{verdict.lower()}",
                            "verdict": verdict,
                            "summary": data.get("summary"),
                            "defects": data.get("defects"),
                            "detail": f"视觉对抗审图 [{kind}] 判 {verdict}: {data.get('summary', '')}",
                        })
            violations.extend(q_failed)
            if q_pending and not q_failed:
                vlm_pending = True
                qwen_status = "PENDING_VLM"
            elif q_failed:
                qwen_status = "FAIL"
            else:
                qwen_status = "PASS"
            qwen_block = {
                "status": qwen_status,
                "collages": {k: str(v) for k, v in col["paths"].items()} if collage_dir else list(col["paths"].keys()),
                "detail_frame": col.get("detail_frame"),
                "filmstrip_indices": col.get("filmstrip_indices"),
                "pending_errors": q_pending,
                "results": q_results,
            }
        finally:
            if tmp_cdir is not None:
                shutil.rmtree(tmp_cdir, ignore_errors=True)

    if violations:
        g7_status = "FAIL"
    elif vlm_pending:
        g7_status = "PENDING_VLM"
    else:
        g7_status = "PASS"

    return {
        "gate": "G-RT7",
        "status": g7_status,
        "role_check": role_check,
        "qwen_redteam": qwen_block,
        "violation_count": len(violations),
        "violations": violations,
    }


# ── G-RT8: Stereo True Disparity Zero-Tolerance Gate ──

def _read_depth_array(source, rel):
    chans = da._read_exr_from_source(source, rel)
    if "Y" in chans:
        return np.asarray(chans["Y"], dtype=np.float32)
    if "Z" in chans:
        return np.asarray(chans["Z"], dtype=np.float32)
    return np.asarray(next(iter(chans.values())), dtype=np.float32)


def _all_finite_array(val):
    try:
        arr = np.asarray(val, dtype=np.float64)
        return bool(arr.size > 0 and np.all(np.isfinite(arr)))
    except Exception:
        return False


def _check_stereo_cam_delta(meta, *, min_pose_delta=DEFAULT_MIN_STEREO_POSE_DELTA):
    """Strictly verify finite, non-zero left-vs-right camera pose offset on a stereo frame (fail-closed!)."""
    cd = meta.get("cam_delta")
    info = {}

    if isinstance(cd, dict):
        if cd.get("applied") is False:
            return False, "cam_delta.applied=False（右视角外参微扰未生效）", info
        scalars = {}
        for k in ("dx", "dy", "dz", "yaw_deg", "pitch_deg"):
            if k in cd and cd[k] is not None:
                v = cd[k]
                if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
                    return False, f"cam_delta.{k}={v!r} 非有限数值", info
                scalars[k] = float(v)
        if scalars:
            info["scalars"] = scalars
            max_scalar = max(abs(v) for v in scalars.values())
            if max_scalar <= min_pose_delta:
                return False, f"cam_delta 位移/旋转量全为 0 ({scalars})", info

        has_measured_pose = False
        pos_l = meta.get("camera_pos")
        pos_r = cd.get("perturbed_pos")
        if pos_l is not None and not _all_finite_array(pos_l):
            return False, "camera_pos 含 NaN/Inf", info
        if pos_r is not None and not _all_finite_array(pos_r):
            return False, "cam_delta.perturbed_pos 含 NaN/Inf", info
        if (
            isinstance(pos_l, (list, tuple)) and len(pos_l) == 3
            and isinstance(pos_r, (list, tuple)) and len(pos_r) == 3
        ):
            has_measured_pose = True
            dist = float(np.linalg.norm(np.asarray(pos_r, dtype=np.float64) - np.asarray(pos_l, dtype=np.float64)))
            info["pos_dist"] = round(dist, 6)
            has_rot = abs(scalars.get("yaw_deg", 0.0)) > min_pose_delta or abs(scalars.get("pitch_deg", 0.0)) > min_pose_delta
            if dist <= min_pose_delta and not has_rot:
                return False, f"cam_delta.perturbed_pos 与 camera_pos 重合 (dist={dist:.6g})", info

        v_l = meta.get("camera_view")
        v_r = cd.get("perturbed_view")
        if v_l is not None and not _all_finite_array(v_l):
            return False, "camera_view 含 NaN/Inf", info
        if v_r is not None and not _all_finite_array(v_r):
            return False, "cam_delta.perturbed_view 含 NaN/Inf", info
        if v_l is not None and v_r is not None:
            has_measured_pose = True
            diff_v = float(np.max(np.abs(np.asarray(v_r, dtype=np.float64) - np.asarray(v_l, dtype=np.float64))))
            info["view_max_diff"] = round(diff_v, 6)
            if diff_v <= min_pose_delta:
                return False, f"cam_delta.perturbed_view 与 camera_view 完全相同 (max_diff={diff_v:.6g})", info

        vp_l = meta.get("camera_vp")
        vp_r = cd.get("perturbed_vp")
        if vp_l is not None and not _all_finite_array(vp_l):
            return False, "camera_vp 含 NaN/Inf", info
        if vp_r is not None and not _all_finite_array(vp_r):
            return False, "cam_delta.perturbed_vp 含 NaN/Inf", info
        if vp_l is not None and vp_r is not None:
            has_measured_pose = True
            diff_vp = float(np.max(np.abs(np.asarray(vp_r, dtype=np.float64) - np.asarray(vp_l, dtype=np.float64))))
            info["vp_max_diff"] = round(diff_vp, 6)
            if diff_vp <= min_pose_delta:
                return False, f"cam_delta.perturbed_vp 与 camera_vp 完全相同 (max_diff={diff_vp:.6g})", info

        if has_measured_pose:
            return True, None, info
        return False, "cam_delta 缺少实测左右眼相机位姿对照 (camera_pos/perturbed_pos 或 camera_view/perturbed_view)", info

    # Fallback: right_camera_pos / right_camera_view
    pos_l, pos_r = meta.get("camera_pos"), meta.get("right_camera_pos")
    v_l, v_r = meta.get("camera_view"), meta.get("right_camera_view")
    if pos_l is not None and pos_r is not None:
        if not (_all_finite_array(pos_l) and _all_finite_array(pos_r)):
            return False, "camera_pos/right_camera_pos 含 NaN/Inf", info
        dist = float(np.linalg.norm(np.asarray(pos_r, dtype=np.float64) - np.asarray(pos_l, dtype=np.float64)))
        info["pos_dist"] = round(dist, 6)
        if dist <= min_pose_delta:
            return False, f"right_camera_pos 与 camera_pos 重合 (dist={dist:.6g})", info
        return True, None, info
    if v_l is not None and v_r is not None:
        if not (_all_finite_array(v_l) and _all_finite_array(v_r)):
            return False, "camera_view/right_camera_view 含 NaN/Inf", info
        diff_v = float(np.max(np.abs(np.asarray(v_r, dtype=np.float64) - np.asarray(v_l, dtype=np.float64))))
        info["view_max_diff"] = round(diff_v, 6)
        if diff_v <= min_pose_delta:
            return False, f"right_camera_view 与 camera_view 完全相同 (max_diff={diff_v:.6g})", info
        return True, None, info

    # Fail-closed: NEVER pass a stereo frame lacking measurable left/right camera pose metadata!
    return False, "立体帧缺少 cam_delta / right_camera_* 左右眼相机位姿偏移元数据（fail-closed）", info


def _estimate_horizontal_disparity_shift(l_rgb_f32, r_rgb_f32, max_shift=16):
    """Estimate dominant horizontal shift s minimizing mean(|roll(L, s, axis=1) - R|) on interior.
    For a pure right-eye translation dx > 0, scene pixels shift LEFT in right eye (R[x] ≈ L[x + d]),
    which matches roll(L, -d, axis=1) => best shift s < 0 (s * dx < 0).
    """
    h, w = l_rgb_f32.shape[:2]
    ms = min(max_shift, max(2, w // 6))
    if w < 2 * ms + 8 or h < 4:
        return None
    l_g = 0.299 * l_rgb_f32[..., 0] + 0.587 * l_rgb_f32[..., 1] + 0.114 * l_rgb_f32[..., 2]
    r_g = 0.299 * r_rgb_f32[..., 0] + 0.587 * r_rgb_f32[..., 1] + 0.114 * r_rgb_f32[..., 2]
    # Center-mean normalize so global exposure differences don't distort shift search
    l_g = l_g - float(l_g.mean())
    r_g = r_g - float(r_g.mean())
    r_crop = r_g[:, ms : w - ms]
    maes = {}
    for s in range(-ms, ms + 1):
        # roll(L, s) at column x is L[x - s]; interior slice [ms : w - ms] reads L[ms - s : w - ms - s]
        l_slice = l_g[:, ms - s : w - ms - s]
        maes[s] = float(np.abs(l_slice - r_crop).mean())
    best_s = min(maes, key=lambda k: maes[k])
    return {
        "best_shift_px": best_s,
        "best_mae": round(maes[best_s], 4),
        "zero_mae": round(maes[0], 4),
        "opp_mae": round(maes.get(-best_s, maes[0]), 4),
    }


def evaluate_grt8_stereo_disparity(
    frames,
    *,
    min_tm_mae=DEFAULT_MIN_STEREO_TM_MAE,
    min_depth_mae=DEFAULT_MIN_STEREO_DEPTH_MAE,
    min_pose_delta=DEFAULT_MIN_STEREO_POSE_DELTA,
):
    """For any dataset containing right_* stereo channels, strictly validate EVERY frame & tier:
    - Every tier with tonemapped MUST have right_tonemapped; every tier with depth MUST have right_depth.
    - Non-uniform structural RGB disparity (rejects R = L + c uniform brightness offset fake stereo).
    - True depth disparity (depth_pairs_checked > 0 required when OpenEXR available).
    - Finite non-zero left/right pose baseline (fail-closed).
    - Correct horizontal disparity sign when pure horizontal baseline dx != 0 is active.
    """
    ordered = _order_frames(frames)

    def _frame_has_right(f):
        if isinstance(f["meta"].get("cam_delta"), dict):
            return True
        for members in (f["meta"].get("tiers") or {}).values():
            if any(str(ch).startswith("right_") for ch in members):
                return True
        return False

    stereo_frames = [f for f in ordered if _frame_has_right(f)]
    if not stereo_frames:
        return {
            "gate": "G-RT8",
            "status": "SKIP",
            "reason": "no_stereo_right_channels",
            "checked_frames": 0,
            "violations": [],
        }

    violations = []
    tm_pairs_checked = 0
    depth_pairs_checked = 0
    min_tm_mae_seen = None
    min_depth_mae_seen = None

    for f in ordered:
        name = f.get("_uid") or f["name"]
        meta = f["meta"]
        source = f["source"]
        tiers = meta.get("tiers") or {}

        frame_has_right_ch = any(
            str(ch).startswith("right_") for members in tiers.values() for ch in members
        )
        if not frame_has_right_ch:
            violations.append({
                "frame": name,
                "kind": "stereo_missing_right_channels",
                "detail": f"{name} 在立体数据集中缺少 right_* 右眼通道",
            })
            continue

        # 1. Camera pose offset check (strict fail-closed)
        pose_ok, pose_err, pose_info = _check_stereo_cam_delta(meta, min_pose_delta=min_pose_delta)
        if not pose_ok:
            violations.append({
                "frame": name,
                "kind": "stereo_invalid_or_zero_cam_delta",
                "pose_info": pose_info,
                "detail": f"{name}: {pose_err}",
            })

        scalars = pose_info.get("scalars") or {}
        pure_dx = None
        if (
            abs(scalars.get("dx", 0.0)) > 1e-4
            and abs(scalars.get("dy", 0.0)) < 1e-4
            and abs(scalars.get("dz", 0.0)) < 1e-4
            and abs(scalars.get("yaw_deg", 0.0)) < 1e-3
            and abs(scalars.get("pitch_deg", 0.0)) < 1e-3
        ):
            pure_dx = scalars["dx"]

        # 2. Every tier MUST have BOTH complete RGB pair (tonemapped + right_tonemapped) AND complete depth pair (depth + right_depth)
        frame_tm_checked = 0
        frame_depth_checked = 0
        sorted_tier_keys = da._sorted_tiers(tiers)
        if not sorted_tier_keys:
            violations.append({
                "frame": name,
                "kind": "stereo_missing_tiers",
                "detail": f"{name}: 立体帧缺少 tiers",
            })
        for tier in sorted_tier_keys:
            members = tiers[tier]
            if "tonemapped" not in members or "right_tonemapped" not in members:
                violations.append({
                    "frame": name,
                    "tier": tier,
                    "kind": "stereo_missing_right_tonemapped_tier",
                    "detail": f"{name}/{tier}: 缺少完整左右眼 tonemapped / right_tonemapped 对",
                })
            else:
                l_rel = PurePosixPath(str(members["tonemapped"].get("file") or "")).as_posix()
                r_rel = PurePosixPath(str(members["right_tonemapped"].get("file") or "")).as_posix()
                if not (l_rel.lower().endswith(".png") and r_rel.lower().endswith(".png")):
                    violations.append({
                        "frame": name,
                        "tier": tier,
                        "kind": "stereo_invalid_rgb_channel",
                        "detail": f"{name}/{tier}: 左右眼 tonemapped 非 .png ({l_rel}, {r_rel})",
                    })
                else:
                    try:
                        _, _, l_raw = _decode_png_pil(da._read_member_bytes(source, l_rel))
                        _, _, r_raw = _decode_png_pil(da._read_member_bytes(source, r_rel))
                    except Exception as exc:
                        violations.append({
                            "frame": name,
                            "tier": tier,
                            "kind": "stereo_rgb_decode_error",
                            "detail": f"{name}/{tier}: 左右眼 tonemapped 解码失败: {exc}",
                        })
                        l_raw = r_raw = None
                    if l_raw is not None and r_raw is not None:
                        l_rgb = _rgba_over_black_rgb(l_raw).astype(np.float32)
                        r_rgb = _rgba_over_black_rgb(r_raw).astype(np.float32)
                        tm_pairs_checked += 1
                        frame_tm_checked += 1
                        if l_rgb.shape != r_rgb.shape:
                            violations.append({
                                "frame": name,
                                "tier": tier,
                                "kind": "stereo_tm_shape_mismatch",
                                "detail": f"{name}/{tier}: L={list(l_rgb.shape)} vs R={list(r_rgb.shape)}",
                            })
                        else:
                            diff = r_rgb - l_rgb
                            tm_mae = float(np.abs(diff).mean() / 255.0)
                            centered_mae = float(np.abs(diff - diff.mean(axis=(0, 1), keepdims=True)).mean() / 255.0)
                            diff_std = float(diff.std() / 255.0)
                            min_tm_mae_seen = tm_mae if min_tm_mae_seen is None else min(min_tm_mae_seen, tm_mae)
                            if tm_mae <= min_tm_mae:
                                violations.append({
                                    "frame": name,
                                    "tier": tier,
                                    "kind": "stereo_zero_rgb_disparity",
                                    "tm_mae": round(tm_mae, 7),
                                    "tm_mae_255": round(tm_mae * 255.0, 5),
                                    "threshold_255": round(min_tm_mae * 255.0, 4),
                                    "detail": (
                                        f"{name}/{tier}: 左右眼 tonemapped 雷同/无真视差 "
                                        f"(MAE={tm_mae*255.0:.4f}/255 <= {min_tm_mae*255.0:.4f}/255，疑似 UBO 命中旧相机)"
                                    ),
                                })
                            elif centered_mae <= min_tm_mae or diff_std <= min_tm_mae:
                                violations.append({
                                    "frame": name,
                                    "tier": tier,
                                    "kind": "stereo_uniform_offset_fake_disparity",
                                    "tm_mae_255": round(tm_mae * 255.0, 5),
                                    "centered_mae_255": round(centered_mae * 255.0, 5),
                                    "diff_std_255": round(diff_std * 255.0, 5),
                                    "detail": (
                                        f"{name}/{tier}: 左右眼差异为均匀亮度偏移/伪立体 "
                                        f"(raw_MAE={tm_mae*255.0:.4f}, centered_MAE={centered_mae*255.0:.4f}, std={diff_std*255.0:.4f})"
                                    ),
                                })
                            elif pure_dx is not None:
                                shift_est = _estimate_horizontal_disparity_shift(l_rgb, r_rgb)
                                if shift_est is not None:
                                    bs = shift_est["best_shift_px"]
                                    # Expected: bs * pure_dx < 0 (camera right -> scene shifts left in right eye)
                                    if (
                                        bs != 0
                                        and (bs * pure_dx > 0)
                                        and shift_est["best_mae"] < 0.85 * shift_est["opp_mae"]
                                        and shift_est["best_mae"] < 0.90 * shift_est["zero_mae"]
                                    ):
                                        violations.append({
                                            "frame": name,
                                            "tier": tier,
                                            "kind": "stereo_reversed_disparity_sign",
                                            "dx": pure_dx,
                                            **shift_est,
                                            "detail": (
                                                f"{name}/{tier}: 水平立体视差反号！dx={pure_dx:+.4f} 预期右眼像素左移 (s<0)，"
                                                f"实测最佳位移 s={bs:+d}px (mae={shift_est['best_mae']} vs opp={shift_est['opp_mae']})"
                                            ),
                                        })

            if "depth" not in members or "right_depth" not in members:
                violations.append({
                    "frame": name,
                    "tier": tier,
                    "kind": "stereo_missing_right_depth_tier",
                    "detail": f"{name}/{tier}: 立体档位缺少完整左右眼 depth / right_depth 对",
                })
            else:
                ld_rel = PurePosixPath(str(members["depth"].get("file") or "")).as_posix()
                rd_rel = PurePosixPath(str(members["right_depth"].get("file") or "")).as_posix()
                if not (ld_rel.lower().endswith(".exr") and rd_rel.lower().endswith(".exr")):
                    violations.append({
                        "frame": name,
                        "tier": tier,
                        "kind": "stereo_invalid_depth_channel",
                        "detail": f"{name}/{tier}: 左右眼 depth 非 .exr ({ld_rel}, {rd_rel})",
                    })
                elif OpenEXR is None:
                    violations.append({
                        "frame": name,
                        "tier": tier,
                        "kind": "stereo_depth_unverifiable_no_openexr",
                        "detail": f"{name}/{tier}: 未安装 OpenEXR 无法核验左右眼深度视差（拒绝跳过放行）",
                    })
                else:
                    try:
                        l_d = _read_depth_array(source, ld_rel)
                        r_d = _read_depth_array(source, rd_rel)
                    except Exception as exc:
                        violations.append({
                            "frame": name,
                            "tier": tier,
                            "kind": "stereo_depth_decode_error",
                            "detail": f"{name}/{tier}: 左右眼 depth 解码失败: {exc}",
                        })
                        l_d = r_d = None
                    if l_d is not None and r_d is not None:
                        depth_pairs_checked += 1
                        frame_depth_checked += 1
                        if l_d.shape != r_d.shape:
                            violations.append({
                                "frame": name,
                                "tier": tier,
                                "kind": "stereo_depth_shape_mismatch",
                                "detail": f"{name}/{tier}: L_depth={list(l_d.shape)} vs R_depth={list(r_d.shape)}",
                            })
                        else:
                            finite = np.isfinite(l_d) & np.isfinite(r_d)
                            if not finite.any():
                                violations.append({
                                    "frame": name,
                                    "tier": tier,
                                    "kind": "stereo_depth_nonfinite",
                                    "detail": f"{name}/{tier}: 左右眼深度无有效有限像素",
                                })
                            else:
                                d_mae = float(np.abs(l_d[finite] - r_d[finite]).mean())
                                min_depth_mae_seen = d_mae if min_depth_mae_seen is None else min(min_depth_mae_seen, d_mae)
                                if d_mae <= min_depth_mae:
                                    violations.append({
                                        "frame": name,
                                        "tier": tier,
                                        "kind": "stereo_zero_depth_disparity",
                                        "depth_mae": round(d_mae, 8),
                                        "threshold": min_depth_mae,
                                        "detail": (
                                            f"{name}/{tier}: 左右眼 depth 雷同/无真视差 "
                                            f"(MAE={d_mae:.7f} <= {min_depth_mae:.1e}，疑似 UBO 命中旧相机)"
                                        ),
                                    })

        if frame_tm_checked == 0:
            violations.append({
                "frame": name,
                "kind": "stereo_missing_right_tonemapped",
                "detail": f"{name} 含 right_* 通道但未找到可比对的 tonemapped / right_tonemapped 对",
            })
        if frame_depth_checked == 0:
            violations.append({
                "frame": name,
                "kind": "stereo_missing_depth_pairs",
                "detail": f"{name} 立体帧缺少可校验的 depth / right_depth 对（拒绝无深度双目假通过）",
            })

    out = {
        "gate": "G-RT8",
        "status": "PASS" if (tm_pairs_checked > 0 and depth_pairs_checked > 0 and not violations) else "FAIL",
        "checked_frames": len(ordered),
        "tm_pairs_checked": tm_pairs_checked,
        "depth_pairs_checked": depth_pairs_checked,
        "min_tm_mae_255": round(min_tm_mae_seen * 255.0, 5) if min_tm_mae_seen is not None else None,
        "min_depth_mae": round(min_depth_mae_seen, 8) if min_depth_mae_seen is not None else None,
        "violation_count": len(violations),
        "violations": violations[:50],
    }
    fi = _collect_frame_issues(violations)
    if fi:
        out["frame_issues"] = fi
    return out


# ── G-RT9: Full-Frame Framing / Wall-Clip / Absolute Blur / Tail Collapse / Exposure Gate ──

def _eroded_flat_fraction(luma_f32, range_thresh=8.0):
    """Fraction of interior pixels whose 3x3 local luma range < range_thresh after 1px morphological erosion."""
    h, w = luma_f32.shape
    if h < 5 or w < 5:
        return 0.0
    # 3x3 max - min via vectorized slices
    slices = [
        luma_f32[dy : h - 2 + dy, dx : w - 2 + dx]
        for dy in range(3)
        for dx in range(3)
    ]
    lmax = np.maximum.reduce(slices)
    lmin = np.minimum.reduce(slices)
    flat = (lmax - lmin) < range_thresh
    # 1px erosion (3x3 all-True) removes isolated accidental flat pixels
    fh, fw = flat.shape
    eroded = (
        flat[0 : fh - 2, 0 : fw - 2] & flat[0 : fh - 2, 1 : fw - 1] & flat[0 : fh - 2, 2:fw]
        & flat[1 : fh - 1, 0 : fw - 2] & flat[1 : fh - 1, 1 : fw - 1] & flat[1 : fh - 1, 2:fw]
        & flat[2:fh, 0 : fw - 2] & flat[2:fh, 1 : fw - 1] & flat[2:fh, 2:fw]
    )
    return float(eroded.mean())


def _area_pool_1d(arr, target_len, axis):
    """Exact continuous-coordinate area-average resampling along one axis via piecewise-linear prefix integral.

    Mathematically invariant (to float64 machine precision) under arbitrary integer k-times
    nearest-neighbor upsampling for any input length and target length.
    """
    n = arr.shape[axis]
    if n == target_len:
        return arr.astype(np.float64, copy=False)
    pad_shape = list(arr.shape)
    pad_shape[axis] = 1
    cs = np.concatenate(
        [np.zeros(pad_shape, dtype=np.float64), np.cumsum(arr, axis=axis, dtype=np.float64)],
        axis=axis,
    )
    coords = np.linspace(0.0, float(n), target_len + 1, dtype=np.float64)
    idx0 = np.clip(np.floor(coords).astype(np.intp), 0, n - 1)
    frac = coords - idx0
    f0 = np.take(cs, idx0, axis=axis)
    f1 = np.take(cs, idx0 + 1, axis=axis)
    bshape = [1] * arr.ndim
    bshape[axis] = target_len + 1
    F = f0 + (f1 - f0) * frac.reshape(bshape)
    sl_hi = [slice(None)] * arr.ndim
    sl_lo = [slice(None)] * arr.ndim
    sl_hi[axis] = slice(1, target_len + 1)
    sl_lo[axis] = slice(0, target_len)
    return (F[tuple(sl_hi)] - F[tuple(sl_lo)]) / (float(n) / float(target_len))


def _area_pool_2d(arr, th, tw):
    return _area_pool_1d(_area_pool_1d(arr, tw, axis=1), th, axis=0)


def _eroded_flat_depth_fraction(
    d_rev,
    rel_thresh=DEFAULT_GRT9_WALL_DEPTH_REL_TOL,
    sky_tol=SKY_REV_TOL,
    non_sky_mask=None,
    canon_short_side=DEFAULT_GRT9_DEPTH_CANON_SHORT_SIDE,
):
    """Fraction of interior pixels belonging to a locally smooth non-sky depth surface.

    Area-pools inputs larger than ``canon_short_side`` (default 180 = GCD(540, 720, 1080, 1440, 2160))
    via exact continuous-coordinate box averaging onto a fixed canonical angular grid before applying
    fixed 3x3 relative-gradient smoothness + 3x3 erosion, guaranteeing exact invariance under arbitrary
    k-times nearest-neighbor resolution scaling.
    """
    h, w = d_rev.shape
    if h < 5 or w < 5:
        return 0.0
    if non_sky_mask is not None and non_sky_mask.shape == (h, w):
        ns = np.asarray(non_sky_mask, dtype=bool)
    else:
        ns = np.isfinite(d_rev) & (d_rev > sky_tol)
    safe = np.where(ns, d_rev, np.float32(0.0))

    short_side = min(h, w)
    if short_side > canon_short_side:
        scale = float(canon_short_side) / float(short_side)
        th = max(5, int(round(h * scale)))
        tw = max(5, int(round(w * scale)))
        safe_f64 = safe.astype(np.float64, copy=False)
        d_c = _area_pool_2d(safe_f64, th, tw)
        d2_c = _area_pool_2d(safe_f64 * safe_f64, th, tw)
        sub_std = np.sqrt(np.maximum(0.0, d2_c - d_c * d_c))
        sub_smooth = (2.0 * sub_std) <= (rel_thresh * np.maximum(d_c, sky_tol))
        ns_c = (_area_pool_2d(ns.astype(np.float64), th, tw) >= (1.0 - 1e-9)) & sub_smooth
    else:
        d_c = safe.astype(np.float64, copy=False)
        ns_c = ns
        th, tw = h, w

    slices = [d_c[dy : th - 2 + dy, dx : tw - 2 + dx] for dy in range(3) for dx in range(3)]
    ns_slices = [ns_c[dy : th - 2 + dy, dx : tw - 2 + dx] for dy in range(3) for dx in range(3)]
    all_ns = np.logical_and.reduce(ns_slices)
    dmax = np.maximum.reduce(slices)
    dmin = np.minimum.reduce(slices)
    center = 0.5 * (dmin + dmax)
    smooth = all_ns & ((dmax - dmin) <= rel_thresh * np.maximum(center, sky_tol))
    sh, sw = smooth.shape
    eroded = (
        smooth[0 : sh - 2, 0 : sw - 2] & smooth[0 : sh - 2, 1 : sw - 1] & smooth[0 : sh - 2, 2:sw]
        & smooth[1 : sh - 1, 0 : sw - 2] & smooth[1 : sh - 1, 1 : sw - 1] & smooth[1 : sh - 1, 2:sw]
        & smooth[2:sh, 0 : sw - 2] & smooth[2:sh, 1 : sw - 1] & smooth[2:sh, 2:sw]
    )
    return float(eroded.mean())


def _eval_nyq_exact_on_coords(rgb_u8, ys, xs, ph, pw, *, nyq_thresh=DEFAULT_GRT9_CHECKER_NYQ_RATIO):
    """Exact 2x2 symmetric sub-tile Parseval Nyquist energy ratio on window origins (ys, xs).

    Returns ``(best_nyq_f64, best_exceeds_exact)``:
    - Uses exact integer luma weights ``299*R + 587*G + 114*B`` in ``int64`` centered at the ROI
      channel minimum, guaranteeing exact shift invariance (``rgb + c``), exact H/V mirror
      invariance (even or odd ``ph``/``pw``), and O(ROI) vectorized speed.
    - For any candidate falling within ``1e-9`` of ``nyq_thresh``, verifies the strict inequality
      using Python arbitrary-precision integers against ``Fraction(str(float(nyq_thresh)))``,
      eliminating IEEE-754 1-ULP rounding flips on exact rational boundary ratios (e.g. ``3/20``).
    """
    n_pts = int(len(ys))
    if n_pts == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool)

    hh = ph // 2
    hw = pw // 2
    if hh < 2 or hw < 2:
        return np.zeros(n_pts, dtype=np.float64), np.zeros(n_pts, dtype=bool)

    y_min = int(ys.min())
    y_max = int(ys.max())
    x_min = int(xs.min())
    x_max = int(xs.max())
    roi_h = (y_max - y_min) + ph
    roi_w = (x_max - x_min) + pw
    ly = ys - y_min
    lx = xs - x_min

    roi_rgb = rgb_u8[y_min : y_min + roi_h, x_min : x_min + roi_w]
    r_roi = roi_rgb[..., 0].astype(np.int64)
    g_roi = roi_rgb[..., 1].astype(np.int64)
    b_roi = roi_rgb[..., 2].astype(np.int64)
    if np.array_equal(r_roi, g_roi) and np.array_equal(r_roi, b_roi):
        # Grayscale: R == G == B and luma == 1000*R have identical Parseval Nyquist ratios
        channels = (r_roi,)
    else:
        l_roi = 299 * r_roi + 587 * g_roi + 114 * b_roi
        channels = (l_roi, r_roi, g_roi, b_roi)

    # Symmetric 4-corner sub-tiles (all 4 share identical area n_sub = hh * hw; mirror-symmetric even for odd ph/pw)
    sub_boxes = (
        (0, hh, 0, hw),
        (0, hh, pw - hw, pw),
        (ph - hh, ph, 0, hw),
        (ph - hh, ph, pw - hw, pw),
    )
    n_sub = int(hh * hw)
    nyq_f = float(nyq_thresh)
    nyq_frac = Fraction(str(nyq_f)) if math.isfinite(nyq_f) else None
    num_f = nyq_frac.numerator if nyq_frac is not None else 0
    den_f = nyq_frac.denominator if nyq_frac is not None else 1

    carrier = np.where(
        (
            (np.arange(y_min, y_min + roi_h, dtype=np.int64)[:, None]
             + np.arange(x_min, x_min + roi_w, dtype=np.int64)[None, :]) & 1
        ) == 0,
        1,
        -1,
    )
    csc = np.zeros((roi_h + 1, roi_w + 1), dtype=np.int64)
    csc[1:, 1:] = carrier.cumsum(axis=0).cumsum(axis=1)

    win_h = y_max - y_min + 1
    win_w = x_max - x_min + 1
    use_dense_2d = (n_pts * 4 >= win_h * win_w)

    best_nyq = np.zeros(n_pts, dtype=np.float64)
    best_exceeds = np.zeros(n_pts, dtype=bool)
    for ch_raw in channels:
        ch = ch_raw - int(ch_raw.min())
        cs1 = np.zeros((roi_h + 1, roi_w + 1), dtype=np.int64)
        cs1[1:, 1:] = ch.cumsum(axis=0).cumsum(axis=1)
        cs2 = np.zeros((roi_h + 1, roi_w + 1), dtype=np.int64)
        cs2[1:, 1:] = (ch * ch).cumsum(axis=0).cumsum(axis=1)
        csm = np.zeros((roi_h + 1, roi_w + 1), dtype=np.int64)
        csm[1:, 1:] = (ch * carrier).cumsum(axis=0).cumsum(axis=1)

        if use_dense_2d:
            total_ac = np.zeros((win_h, win_w), dtype=np.float64)
            total_nyq = np.zeros((win_h, win_w), dtype=np.float64)
            area_i = n_sub
            area = float(area_i)
            for dy0, dy1, dx0, dx1 in sub_boxes:
                s1 = (
                    cs1[dy1 : dy1 + win_h, dx1 : dx1 + win_w]
                    - cs1[dy0 : dy0 + win_h, dx1 : dx1 + win_w]
                    - cs1[dy1 : dy1 + win_h, dx0 : dx0 + win_w]
                    + cs1[dy0 : dy0 + win_h, dx0 : dx0 + win_w]
                )
                s2 = (
                    cs2[dy1 : dy1 + win_h, dx1 : dx1 + win_w]
                    - cs2[dy0 : dy0 + win_h, dx1 : dx1 + win_w]
                    - cs2[dy1 : dy1 + win_h, dx0 : dx0 + win_w]
                    + cs2[dy0 : dy0 + win_h, dx0 : dx0 + win_w]
                )
                sm = (
                    csm[dy1 : dy1 + win_h, dx1 : dx1 + win_w]
                    - csm[dy0 : dy0 + win_h, dx1 : dx1 + win_w]
                    - csm[dy1 : dy1 + win_h, dx0 : dx0 + win_w]
                    + csm[dy0 : dy0 + win_h, dx0 : dx0 + win_w]
                )
                sc = (
                    csc[dy1 : dy1 + win_h, dx1 : dx1 + win_w]
                    - csc[dy0 : dy0 + win_h, dx1 : dx1 + win_w]
                    - csc[dy1 : dy1 + win_h, dx0 : dx0 + win_w]
                    + csc[dy0 : dy0 + win_h, dx0 : dx0 + win_w]
                )
                # Exact int64 mean-centered variance & carrier projection (zero float cancellation):
                # s1 = q*area_i + r => sum((x - mean)^2) = (s2 - q*(s1 + r)) - r^2 / area
                q = s1 // area_i
                r = s1 - q * area_i
                ac = (s2 - q * (s1 + r)).astype(np.float64) - (r * r).astype(np.float64) / area
                valid = ac > 1e-6
                amp = np.where(
                    valid,
                    (sm - q * sc).astype(np.float64) - (r * sc).astype(np.float64) / area,
                    0.0,
                )
                total_nyq += np.where(valid, (amp * amp) / area, 0.0)
                total_ac += np.where(valid, ac, 0.0)
            t_ac = total_ac[ly, lx]
            t_nyq = total_nyq[ly, lx]
        else:
            total_ac = np.zeros(n_pts, dtype=np.float64)
            total_nyq = np.zeros(n_pts, dtype=np.float64)
            area_i = n_sub
            area = float(area_i)
            for dy0, dy1, dx0, dx1 in sub_boxes:
                by0, by1 = ly + dy0, ly + dy1
                bx0, bx1 = lx + dx0, lx + dx1
                s1 = cs1[by1, bx1] - cs1[by0, bx1] - cs1[by1, bx0] + cs1[by0, bx0]
                s2 = cs2[by1, bx1] - cs2[by0, bx1] - cs2[by1, bx0] + cs2[by0, bx0]
                sm = csm[by1, bx1] - csm[by0, bx1] - csm[by1, bx0] + csm[by0, bx0]
                sc = csc[by1, bx1] - csc[by0, bx1] - csc[by1, bx0] + csc[by0, bx0]
                q = s1 // area_i
                r = s1 - q * area_i
                ac = (s2 - q * (s1 + r)).astype(np.float64) - (r * r).astype(np.float64) / area
                valid = ac > 1e-6
                if np.any(valid):
                    amp = (
                        (sm[valid] - q[valid] * sc[valid]).astype(np.float64)
                        - (r[valid] * sc[valid]).astype(np.float64) / area
                    )
                    total_nyq[valid] += (amp * amp) / area
                    total_ac[valid] += ac[valid]
            t_ac, t_nyq = total_ac, total_nyq

        ratio = np.zeros(n_pts, dtype=np.float64)
        nz = t_ac > 1e-6
        ratio[nz] = t_nyq[nz] / t_ac[nz]

        if nyq_frac is not None:
            exceeds_ch = nz & (ratio > (nyq_f + 1e-9))
            near_idx = np.flatnonzero(nz & (np.abs(ratio - nyq_f) <= 1e-9))
            if near_idx.size > 0:
                ny_b = ly[near_idx]
                nx_b = lx[near_idx]
                num_sum = np.zeros(near_idx.size, dtype=object)
                den_sum = np.zeros(near_idx.size, dtype=object)
                for dy0, dy1, dx0, dx1 in sub_boxes:
                    by0, by1 = ny_b + dy0, ny_b + dy1
                    bx0, bx1 = nx_b + dx0, nx_b + dx1
                    s1_o = (cs1[by1, bx1] - cs1[by0, bx1] - cs1[by1, bx0] + cs1[by0, bx0]).astype(object)
                    s2_o = (cs2[by1, bx1] - cs2[by0, bx1] - cs2[by1, bx0] + cs2[by0, bx0]).astype(object)
                    sm_o = (csm[by1, bx1] - csm[by0, bx1] - csm[by1, bx0] + csm[by0, bx0]).astype(object)
                    sc_o = (csc[by1, bx1] - csc[by0, bx1] - csc[by1, bx0] + csc[by0, bx0]).astype(object)
                    ac_num = n_sub * s2_o - s1_o * s1_o
                    pos = ac_num > 0
                    if np.any(pos):
                        amp_num = n_sub * sm_o[pos] - s1_o[pos] * sc_o[pos]
                        num_sum[pos] = num_sum[pos] + (amp_num * amp_num)
                        den_sum[pos] = den_sum[pos] + ac_num[pos]
                exact_gt = np.zeros(near_idx.size, dtype=bool)
                exact_pos = den_sum > 0
                if np.any(exact_pos):
                    lhs = den_f * num_sum[exact_pos]
                    rhs = (num_f * n_sub * n_sub) * den_sum[exact_pos]
                    exact_gt[exact_pos] = (lhs > rhs).astype(bool)
                exceeds_ch[near_idx] = exact_gt
                not_gt = near_idx[~exact_gt]
                if not_gt.size > 0:
                    ratio[not_gt] = np.minimum(ratio[not_gt], nyq_f)
        else:
            exceeds_ch = nz & (ratio > nyq_f)

        best_exceeds |= exceeds_ch
        np.maximum(best_nyq, ratio, out=best_nyq)
    return best_nyq, best_exceeds


def _checkerboard_dither_metrics(
    rgb_u8,
    *,
    diff_thresh=DEFAULT_GRT9_CHECKER_DIFF_THRESH,
    patch_div=DEFAULT_GRT9_CHECKER_PATCH_DIV,
    peak_thresh=DEFAULT_GRT9_CHECKER_PATCH_PEAK,
    nyq_thresh=DEFAULT_GRT9_CHECKER_NYQ_RATIO,
):
    """Detect phase-locked 1px screen-door checkerboard fade artifacts (e.g. near-camera dither).

    Returns ``(global_coh_frac, selected_patch_coh_frac, selected_patch_nyq_ratio, exceeds_exact)``:
    - Evaluates exact Parseval Nyquist ``(pi, pi)`` energy across ALL candidate sliding angular windows
      strictly exceeding ``peak_thresh`` (exact rational integer bound) and uses exact arbitrary-precision
      integer cross-multiplication near ``nyq_thresh``, eliminating ``argmax`` tie bias and IEEE-754
      1-ULP boundary flips while guaranteeing strict H/V mirror and shift invariance.
    - If any window jointly satisfies ``patch_coh > peak_thresh`` AND ``nyq > nyq_thresh`` (exact),
      returns the maximum ``(patch_coh, nyq)`` among violating windows with ``exceeds_exact=True``;
      otherwise returns the maximum ``(patch_coh, nyq)`` across tied peak windows with ``exceeds_exact=False``.
    """
    arr = rgb_u8.astype(np.float32)
    h, w = arr.shape[:2]
    if h < 6 or w < 6:
        return 0.0, 0.0, 0.0, False

    A = arr[:-1, :-1, :]
    B = arr[:-1, 1:, :]
    C = arr[1:, :-1, :]
    D = arr[1:, 1:, :]
    pos_c = (np.minimum(A, D) - np.maximum(B, C)) >= diff_thresh
    neg_c = (np.minimum(B, C) - np.maximum(A, D)) >= diff_thresh
    coh_c = (
        (pos_c[:-1, :-1, :] & neg_c[:-1, 1:, :] & neg_c[1:, :-1, :] & pos_c[1:, 1:, :])
        | (neg_c[:-1, :-1, :] & pos_c[:-1, 1:, :] & pos_c[1:, :-1, :] & neg_c[1:, 1:, :])
    )
    coh_rgb = coh_c.any(axis=2)
    global_coh = float(coh_rgb.mean())

    ch, cw = coh_rgb.shape
    wh = min(ch, max(4, int(round(ch / float(patch_div)))))
    ww = min(cw, max(4, int(round(cw / float(patch_div)))))
    cs = np.zeros((ch + 1, cw + 1), dtype=np.int64)
    cs[1:, 1:] = coh_rgb.astype(np.int64).cumsum(axis=0).cumsum(axis=1)
    win = cs[wh:, ww:] - cs[:-wh, ww:] - cs[wh:, :-ww] + cs[:-wh, :-ww]
    max_cnt = int(win.max())
    if max_cnt <= 0:
        return global_coh, 0.0, 0.0, False

    area_i = int(wh * ww)
    area = float(area_i)
    ph, pw = wh + 2, ww + 2
    peak_f = float(peak_thresh)
    if math.isfinite(peak_f):
        peak_frac = Fraction(str(peak_f))
        min_win_cnt = (peak_frac.numerator * area_i) // peak_frac.denominator + 1
        cand_ys, cand_xs = np.nonzero(win >= min_win_cnt)
    else:
        cand_ys, cand_xs = np.nonzero(win > (peak_f * area))
    if cand_ys.size > 0:
        nyqs, viol = _eval_nyq_exact_on_coords(
            rgb_u8, cand_ys, cand_xs, ph, pw, nyq_thresh=nyq_thresh
        )
        if np.any(viol):
            v_peaks = win[cand_ys[viol], cand_xs[viol]].astype(np.float64) / area
            v_nyqs = nyqs[viol]
            max_vp = float(v_peaks.max())
            best_nyq = float(v_nyqs[v_peaks == max_vp].max())
            return global_coh, max_vp, best_nyq, True
        top_mask = win[cand_ys, cand_xs] == max_cnt
        return global_coh, float(max_cnt) / area, float(nyqs[top_mask].max()), False

    top_ys, top_xs = np.nonzero(win == max_cnt)
    nyqs, _ = _eval_nyq_exact_on_coords(rgb_u8, top_ys, top_xs, ph, pw, nyq_thresh=nyq_thresh)
    return global_coh, float(max_cnt) / area, float(nyqs.max()), False


def evaluate_grt9_framing_wall_blur(
    frames,
    *,
    dataset_role="training",
    wall_dp50_severe=DEFAULT_GRT9_WALL_DP50_SEVERE,
    wall_dp50_mod=DEFAULT_GRT9_WALL_DP50_MOD,
    wall_flate=DEFAULT_GRT9_WALL_FLATE,
    wall_lap_mod=DEFAULT_GRT9_WALL_LAP_MOD,
    wall_lap_severe=DEFAULT_GRT9_WALL_LAP_SEVERE,
    wall_max_sky_severe=DEFAULT_GRT9_WALL_MAX_SKY_SEVERE,
    wall_plane_dp50=DEFAULT_GRT9_WALL_PLANE_DP50,
    wall_plane_flatd=DEFAULT_GRT9_WALL_PLANE_FLATD,
    wall_plane_bot_top=DEFAULT_GRT9_WALL_PLANE_BOT_TOP,
    wall_plane_max_sky=DEFAULT_GRT9_WALL_PLANE_MAX_SKY,
    wall_depth_rel_tol=DEFAULT_GRT9_WALL_DEPTH_REL_TOL,
    max_wall_plane_frac=DEFAULT_GRT9_MAX_WALL_PLANE_FRAC,
    near_wall_depth=DEFAULT_GRT9_NEAR_WALL_DEPTH,
    near_wall_frac_thresh=DEFAULT_GRT9_NEAR_WALL_FRAC,
    near_wall_iqr_thresh=DEFAULT_GRT9_NEAR_WALL_IQR,
    abs_dead_blur_lap=DEFAULT_GRT9_ABS_DEAD_BLUR_LAP,
    rel_blur_ratio=DEFAULT_GRT9_REL_BLUR_RATIO,
    rel_blur_ceil=DEFAULT_GRT9_REL_BLUR_CEIL,
    max_blur_frac=DEFAULT_GRT9_MAX_BLUR_FRAC,
    max_white_frac=DEFAULT_GRT9_MAX_WHITE_FRAC,
    max_black_frac_dark=DEFAULT_GRT9_MAX_BLACK_FRAC_DARK,
    max_black_frac_day=DEFAULT_GRT9_MAX_BLACK_FRAC_DAY,
    checker_diff_thresh=DEFAULT_GRT9_CHECKER_DIFF_THRESH,
    checker_patch_div=DEFAULT_GRT9_CHECKER_PATCH_DIV,
    checker_patch_peak_thresh=DEFAULT_GRT9_CHECKER_PATCH_PEAK,
    checker_nyq_thresh=DEFAULT_GRT9_CHECKER_NYQ_RATIO,
):
    """Full-frame framing/wall-clip/near-plane-wall/checkerboard-dither/blur/tail-collapse/dead-exposure gate."""
    ordered = _order_frames(frames)
    rows = []

    for idx, f in enumerate(ordered):
        tiers = f["meta"].get("tiers") or {}
        if not tiers:
            continue
        hi_tier = _pick_tier_by_pref(tiers, pref_h=1440, highest=True)
        if not hi_tier or "tonemapped" not in tiers[hi_tier]:
            continue
        tm_rel = PurePosixPath(tiers[hi_tier]["tonemapped"]["file"]).as_posix()
        if not tm_rel.lower().endswith(".png"):
            continue

        _, _, raw_tm = _decode_png_pil(da._read_member_bytes(f["source"], tm_rel))
        rgb = _rgba_over_black_rgb(raw_tm)
        luma = _rgb_to_luma(rgb)
        h, w = luma.shape
        lap14 = beauty_batch.sharp(rgb)
        flat_e = _eroded_flat_fraction(luma)
        mean_luma = float(luma.mean())
        checker_frac, checker_patch_peak, checker_nyq_ratio, checker_dither_exceeds = _checkerboard_dither_metrics(
            rgb,
            diff_thresh=checker_diff_thresh,
            patch_div=checker_patch_div,
            peak_thresh=checker_patch_peak_thresh,
            nyq_thresh=checker_nyq_thresh,
        )

        d_p50_all = None
        d_p50_ns = None
        sky_frac = None
        bot_top = None
        flat_e_depth = None
        near_wall_frac = None
        depth_iqr = None
        non_sky = None
        if OpenEXR is not None:
            d_tier = hi_tier if "depth" in tiers[hi_tier] else _pick_tier_by_pref(
                {t: m for t, m in tiers.items() if "depth" in m}, highest=True
            )
            if d_tier and "depth" in tiers[d_tier]:
                d_item = tiers[d_tier]["depth"]
                d_rel = PurePosixPath(str(d_item.get("file") or "")).as_posix()
                if d_rel.lower().endswith(".exr"):
                    try:
                        d_arr = _read_depth_array(f["source"], d_rel)
                        finite = np.isfinite(d_arr)
                        if finite.any():
                            # Normalize to reverse-Z view if explicitly standard-Z so near=large, far=0.
                            # Both conventions share the exact unified SKY_REV_TOL = float32(1.0) - float32(1.0 - 1e-4)
                            # threshold on d_rev, guaranteeing bit-exact agreement on every float32 round-trip value.
                            decl = _infer_declared_depth_convention(f["meta"], d_item)
                            cm_c, proj_c = _infer_camera_depth_convention(f["meta"])
                            is_std_z = (decl == "standard_z") or (decl is None and (cm_c == "standard_z" or proj_c == "standard_z"))
                            d_rev = (np.float32(1.0) - d_arr) if is_std_z else d_arr
                            non_sky_full = finite & (d_rev > SKY_REV_TOL)
                            dv = d_rev[finite]
                            p25, p50_all, p75 = [float(x) for x in np.percentile(dv, [25, 50, 75])]
                            d_p50_all = p50_all
                            depth_iqr = p75 - p25
                            sky_frac = float((~non_sky_full[finite]).mean())
                            ns = d_rev[non_sky_full]
                            # Strictly exclude sky from foreground median depth; all-sky -> None
                            d_p50_ns = float(np.median(ns)) if ns.size > 0 else None
                            near_wall_frac = float((dv > near_wall_depth).mean())
                            dh = d_rev.shape[0]
                            band_h = max(1, dh // 3)
                            t_ns = d_rev[:band_h, :][non_sky_full[:band_h, :]]
                            b_ns = d_rev[dh - band_h :, :][non_sky_full[dh - band_h :, :]]
                            if t_ns.size > 0 and b_ns.size > 0:
                                bot_top = float(np.median(b_ns) / max(1e-6, float(np.median(t_ns))))
                            flat_e_depth = _eroded_flat_depth_fraction(
                                d_rev,
                                rel_thresh=wall_depth_rel_tol,
                                non_sky_mask=non_sky_full,
                            )
                            if d_rev.shape == (h, w):
                                non_sky = non_sky_full
                    except Exception:
                        pass

        pure_black = (rgb[..., 0] <= 2) & (rgb[..., 1] <= 2) & (rgb[..., 2] <= 2)
        blown_white = (rgb[..., 0] >= 253) & (rgb[..., 1] >= 253) & (rgb[..., 2] >= 253)
        if non_sky is not None and non_sky.any():
            black_frac = float((pure_black & non_sky).sum()) / float(non_sky.sum())
            white_frac = float((blown_white & non_sky).sum()) / float(non_sky.sum())
        else:
            black_frac = float(pure_black.mean())
            white_frac = float(blown_white.mean())

        # Keep unrounded raw floats in `rows` so every hard-gate comparison uses full precision;
        # round only when formatting serialized report fields via `_fmt_row`.
        rows.append({
            "idx": idx,
            "frame": f.get("_uid") or f["name"],
            "lap14": float(lap14),
            "flatE_frac": float(flat_e),
            "flatE_depth_frac": float(flat_e_depth) if flat_e_depth is not None else None,
            "dP50": float(d_p50_ns) if d_p50_ns is not None else None,
            "dP50_nonsky": float(d_p50_ns) if d_p50_ns is not None else None,
            "dP50_all": float(d_p50_all) if d_p50_all is not None else None,
            "sky_frac": float(sky_frac) if sky_frac is not None else None,
            "bot_top": float(bot_top) if bot_top is not None else None,
            "near_wall_frac": float(near_wall_frac) if near_wall_frac is not None else None,
            "depth_iqr": float(depth_iqr) if depth_iqr is not None else None,
            "mean_luma": float(mean_luma),
            "black_frac": float(black_frac),
            "white_frac": float(white_frac),
            "checker_frac": float(checker_frac),
            "checker_patch_peak": float(checker_patch_peak),
            "checker_nyq_ratio": float(checker_nyq_ratio),
            "checker_dither_exceeds": bool(checker_dither_exceeds),
        })

    def _fmt_row(r):
        return {
            "idx": r["idx"],
            "frame": r["frame"],
            "lap14": round(r["lap14"], 3),
            "flatE_frac": round(r["flatE_frac"], 4),
            "flatE_depth_frac": round(r["flatE_depth_frac"], 4) if r["flatE_depth_frac"] is not None else None,
            "dP50": round(r["dP50_nonsky"], 5) if r["dP50_nonsky"] is not None else None,
            "dP50_nonsky": round(r["dP50_nonsky"], 5) if r["dP50_nonsky"] is not None else None,
            "dP50_all": round(r["dP50_all"], 5) if r["dP50_all"] is not None else None,
            "sky_frac": round(r["sky_frac"], 4) if r["sky_frac"] is not None else None,
            "bot_top": round(r["bot_top"], 3) if r["bot_top"] is not None else None,
            "near_wall_frac": round(r["near_wall_frac"], 4) if r["near_wall_frac"] is not None else None,
            "depth_iqr": round(r["depth_iqr"], 5) if r["depth_iqr"] is not None else None,
            "mean_luma": round(r["mean_luma"], 2),
            "black_frac": round(r["black_frac"], 4),
            "white_frac": round(r["white_frac"], 4),
            "checker_frac": round(r["checker_frac"], 5),
            "checker_patch_peak": round(r["checker_patch_peak"], 4),
            "checker_nyq_ratio": round(r["checker_nyq_ratio"], 4),
        }

    if not rows:
        return {
            "gate": "G-RT9",
            "status": "SKIP",
            "reason": "no_tonemapped_pngs",
            "checked_frames": 0,
            "adversarial_target_indices": [],
            "violations": [],
        }

    laps = [r["lap14"] for r in rows]
    med_lap14 = float(np.median(laps))
    min_lap14 = float(min(laps))

    # Pick adversarial target indices for G-RT7 collages: worst lap14, worst wall/flatE, worst checkerboard, tail frame
    worst_lap_row = min(rows, key=lambda r: r["lap14"])
    worst_wall_row = max(
        rows,
        key=lambda r: ((r["dP50_nonsky"] or 0.0) * 2.0 + r["flatE_frac"] + (r["flatE_depth_frac"] or 0.0) * 0.5),
    )
    tail_row = rows[-1]

    def _is_checker_dither(r):
        return bool(r["checker_dither_exceeds"])

    # Prioritize genuine violating checkerboard frames over high-peak/low-Nyquist non-violating frames
    worst_checker_row = max(
        rows,
        key=lambda r: (1 if _is_checker_dither(r) else 0, r["checker_patch_peak"], r["checker_nyq_ratio"]),
    )
    adv_target_indices = []
    cand_indices = [worst_lap_row["idx"], worst_wall_row["idx"], tail_row["idx"]]
    if _is_checker_dither(worst_checker_row) or worst_checker_row["checker_patch_peak"] > 0.05:
        cand_indices.insert(2, worst_checker_row["idx"])
    for cand_idx in cand_indices:
        if cand_idx not in adv_target_indices:
            adv_target_indices.append(cand_idx)

    violations = []
    wall_severe_frames = []
    wall_mod_frames = []
    near_wall_plane_frames = []
    checker_dither_frames = []
    abs_blur_frames = []
    rel_blur_frames = []
    exposure_bad_frames = []

    def _is_wall_severe(r):
        if (
            r["dP50_nonsky"] is not None
            and r["dP50_nonsky"] > wall_dp50_severe
            and (r["sky_frac"] is None or r["sky_frac"] < wall_max_sky_severe)
            and (
                r["lap14"] < wall_lap_severe
                or r["flatE_frac"] > wall_flate
                or (r["flatE_depth_frac"] is not None and r["flatE_depth_frac"] > wall_plane_flatd)
            )
        ):
            return True
        if (
            r["near_wall_frac"] is not None
            and r["depth_iqr"] is not None
            and r["near_wall_frac"] > near_wall_frac_thresh
            and r["depth_iqr"] < near_wall_iqr_thresh
        ):
            return True
        return False

    def _is_wall_mod(r):
        return (
            r["dP50_nonsky"] is not None
            and r["dP50_nonsky"] > wall_dp50_mod
            and (r["sky_frac"] is None or r["sky_frac"] < wall_max_sky_severe)
            and r["flatE_frac"] > wall_flate
            and r["lap14"] < wall_lap_mod
        )

    def _is_near_wall_dead_end(r):
        # Geometric near-plane / vertical rock-wall dead-end detector (texture/lap14 invariant):
        # close non-sky foreground depth + screen-filling smooth depth surface + flat vertical ratio + no open sky.
        return (
            r["dP50_nonsky"] is not None
            and r["flatE_depth_frac"] is not None
            and r["bot_top"] is not None
            and r["sky_frac"] is not None
            and r["dP50_nonsky"] > wall_plane_dp50
            and r["flatE_depth_frac"] > wall_plane_flatd
            and r["bot_top"] < wall_plane_bot_top
            and r["sky_frac"] < wall_plane_max_sky
        )

    def _is_rel_blur(r):
        return r["lap14"] < (rel_blur_ratio * med_lap14) and r["lap14"] < rel_blur_ceil

    for r in rows:
        if _is_wall_severe(r):
            wall_severe_frames.append(r)
        elif _is_wall_mod(r):
            wall_mod_frames.append(r)
        if _is_near_wall_dead_end(r):
            near_wall_plane_frames.append(r)
        if _is_checker_dither(r):
            checker_dither_frames.append(r)

        if r["lap14"] < abs_dead_blur_lap:
            abs_blur_frames.append(r)
        elif _is_rel_blur(r):
            rel_blur_frames.append(r)

        if r["white_frac"] > max_white_frac:
            exposure_bad_frames.append(("blown_white", r))
        elif dataset_role != "sample":
            if r["black_frac"] > max_black_frac_dark or (r["mean_luma"] > 90.0 and r["black_frac"] > max_black_frac_day):
                exposure_bad_frames.append(("dead_black", r))

    # 9A. Wall-clip / rock-face / near-plane vertical wall dead-end
    if wall_severe_frames:
        worst_sev = max(wall_severe_frames, key=lambda r: (r["dP50_nonsky"] or 0.0, r["near_wall_frac"] or 0.0))
        worst_sev_fmt = _fmt_row(worst_sev)
        violations.append({
            "kind": "wall_clip_or_rock_face",
            "count": len(wall_severe_frames),
            "frames": [r["frame"] for r in wall_severe_frames[:10]],
            "worst": worst_sev_fmt,
            "detail": (
                f"检出 {len(wall_severe_frames)} 帧严重穿岩/贴墙死面 "
                f"(如 {worst_sev_fmt['frame']}: dP50_nonsky={worst_sev_fmt['dP50_nonsky']}, "
                f"dP50_all={worst_sev_fmt['dP50_all']}, sky={worst_sev_fmt['sky_frac']}, "
                f"flatE={worst_sev_fmt['flatE_frac']}, flatE_depth={worst_sev_fmt['flatE_depth_frac']}, "
                f"lap14={worst_sev_fmt['lap14']})"
            ),
        })
    if wall_mod_frames and (len(wall_mod_frames) / float(len(rows)) > max_blur_frac or _is_wall_mod(tail_row)):
        violations.append({
            "kind": "wall_hug_flat_surface",
            "count": len(wall_mod_frames),
            "frac": round(len(wall_mod_frames) / float(len(rows)), 4),
            "frames": [r["frame"] for r in wall_mod_frames[:10]],
            "detail": f"检出 {len(wall_mod_frames)}/{len(rows)} 帧贴墙/面壁低纹理画面 (dP50_nonsky>{wall_dp50_mod}, flatE>{wall_flate}, lap14<{wall_lap_mod})",
        })
    if near_wall_plane_frames:
        plane_frac = len(near_wall_plane_frames) / float(len(rows))
        if (
            (dataset_role != "sample" and (plane_frac > max_wall_plane_frac or _is_near_wall_dead_end(tail_row)))
            or (dataset_role == "sample" and plane_frac > 0.50)
        ):
            worst_plane = max(
                near_wall_plane_frames,
                key=lambda r: ((r["flatE_depth_frac"] or 0.0) + (r["dP50_nonsky"] or 0.0)),
            )
            worst_plane_fmt = _fmt_row(worst_plane)
            violations.append({
                "kind": "near_plane_wall_dead_end",
                "count": len(near_wall_plane_frames),
                "frac": round(plane_frac, 4),
                "frames": [r["frame"] for r in near_wall_plane_frames[:10]],
                "worst": worst_plane_fmt,
                "detail": (
                    f"检出 {len(near_wall_plane_frames)}/{len(rows)} 帧大面积近平面/岩壁死角 "
                    f"(如 {worst_plane_fmt['frame']}: dP50_nonsky={worst_plane_fmt['dP50_nonsky']}, "
                    f"flatE_depth={worst_plane_fmt['flatE_depth_frac']}, bot_top={worst_plane_fmt['bot_top']}, "
                    f"sky={worst_plane_fmt['sky_frac']}, lap14={worst_plane_fmt['lap14']})"
                ),
            })

    # 9B. Absolute dead blur (zero tolerance) & relative cliff collapse
    if abs_blur_frames:
        violations.append({
            "kind": "absolute_dead_blur_frame",
            "count": len(abs_blur_frames),
            "threshold": abs_dead_blur_lap,
            "frames": [r["frame"] for r in abs_blur_frames[:10]],
            "worst_lap14": round(min(r["lap14"] for r in abs_blur_frames), 3),
            "detail": f"检出 {len(abs_blur_frames)} 帧绝对死糊/无纹理画面 (lap14 < {abs_dead_blur_lap}, min={min_lap14:.2f})",
        })
    if dataset_role != "sample" and rel_blur_frames:
        rel_frac = len(rel_blur_frames) / float(len(rows))
        min_cnt = 2 if len(rows) < 35 else 1
        if rel_frac > max_blur_frac and len(rel_blur_frames) >= min_cnt:
            violations.append({
                "kind": "relative_sharpness_cliff_collapse",
                "count": len(rel_blur_frames),
                "frac": round(rel_frac, 4),
                "median_lap14": round(med_lap14, 3),
                "frames": [r["frame"] for r in rel_blur_frames[:10]],
                "detail": (
                    f"检出 {len(rel_blur_frames)}/{len(rows)} 帧锐度断崖塌陷 "
                    f"(lap14 < {rel_blur_ratio}*median({med_lap14:.1f}) 且 < {rel_blur_ceil})"
                ),
            })

    # 9C. Tail-frame collapse protection
    tail_is_wall_plane = (dataset_role != "sample" and _is_near_wall_dead_end(tail_row))
    if len(rows) >= 3 and (
        _is_wall_severe(tail_row)
        or _is_wall_mod(tail_row)
        or tail_is_wall_plane
        or _is_checker_dither(tail_row)
        or _is_rel_blur(tail_row)
        or tail_row["lap14"] < abs_dead_blur_lap
    ):
        tail_fmt = _fmt_row(tail_row)
        violations.append({
            "kind": "tail_frame_collapse",
            "tail_frame": tail_fmt["frame"],
            "tail_metrics": tail_fmt,
            "median_lap14": round(med_lap14, 3),
            "detail": (
                f"尾帧 {tail_fmt['frame']} 发生崩坏/贴墙/糊化 "
                f"(lap14={tail_fmt['lap14']}, median={med_lap14:.1f}, "
                f"dP50_nonsky={tail_fmt['dP50_nonsky']}, flatE={tail_fmt['flatE_frac']}, "
                f"flatE_depth={tail_fmt['flatE_depth_frac']})"
            ),
        })

    # 9D. Non-sky dead black / blown white
    if exposure_bad_frames:
        kinds_exp = sorted({k for k, _ in exposure_bad_frames})
        violations.append({
            "kind": "dead_black_or_blown_white",
            "exposure_kinds": kinds_exp,
            "count": len(exposure_bad_frames),
            "frames": [r["frame"] for _, r in exposure_bad_frames[:10]],
            "detail": f"检出 {len(exposure_bad_frames)} 帧非天空死黑或过曝死白 ({kinds_exp})",
        })

    # 9E. 1px screen-door checkerboard dither fade (zero tolerance across training & sample)
    if checker_dither_frames:
        worst_chk = max(checker_dither_frames, key=lambda r: (r["checker_patch_peak"], r["checker_nyq_ratio"]))
        worst_chk_fmt = _fmt_row(worst_chk)
        violations.append({
            "kind": "checkerboard_dither_fade",
            "count": len(checker_dither_frames),
            "frames": [r["frame"] for r in checker_dither_frames[:10]],
            "worst": worst_chk_fmt,
            "detail": (
                f"检出 {len(checker_dither_frames)} 帧 1px 棋盘格近距淡出伪影 "
                f"(如 {worst_chk_fmt['frame']}: checker_patch_peak={worst_chk_fmt['checker_patch_peak']}, "
                f"checker_nyq_ratio={worst_chk_fmt['checker_nyq_ratio']}, "
                f"checker_frac={worst_chk_fmt['checker_frac']}, lap14={worst_chk_fmt['lap14']})"
            ),
        })

    dp50_ns_vals = [r["dP50_nonsky"] for r in rows if r["dP50_nonsky"] is not None]
    dp50_all_vals = [r["dP50_all"] for r in rows if r["dP50_all"] is not None]
    flatd_vals = [r["flatE_depth_frac"] for r in rows if r["flatE_depth_frac"] is not None]
    bt_vals = [r["bot_top"] for r in rows if r["bot_top"] is not None]
    sky_vals = [r["sky_frac"] for r in rows if r["sky_frac"] is not None]

    frame_issues_g9 = {}

    def _add_g9_issues(frame_rows, kind):
        for r_item in frame_rows:
            fn = r_item["frame"]
            b = frame_issues_g9.setdefault(fn, [])
            if kind not in b:
                b.append(kind)

    triggered_kinds_g9 = {v["kind"] for v in violations}
    if "wall_clip_or_rock_face" in triggered_kinds_g9:
        _add_g9_issues(wall_severe_frames, "wall_clip_or_rock_face")
    if "wall_hug_flat_surface" in triggered_kinds_g9:
        _add_g9_issues(wall_mod_frames, "wall_hug_flat_surface")
    if "near_plane_wall_dead_end" in triggered_kinds_g9:
        _add_g9_issues(near_wall_plane_frames, "near_plane_wall_dead_end")
    if "absolute_dead_blur_frame" in triggered_kinds_g9:
        _add_g9_issues(abs_blur_frames, "absolute_dead_blur_frame")
    if "relative_sharpness_cliff_collapse" in triggered_kinds_g9:
        _add_g9_issues(rel_blur_frames, "relative_sharpness_cliff_collapse")
    if "tail_frame_collapse" in triggered_kinds_g9:
        _add_g9_issues([tail_row], "tail_frame_collapse")
    if "dead_black_or_blown_white" in triggered_kinds_g9:
        _add_g9_issues([r for _, r in exposure_bad_frames], "dead_black_or_blown_white")
    if "checkerboard_dither_fade" in triggered_kinds_g9:
        _add_g9_issues(checker_dither_frames, "checkerboard_dither_fade")

    out_g9 = {
        "gate": "G-RT9",
        "status": "PASS" if not violations else "FAIL",
        "checked_frames": len(rows),
        "summary": {
            "lap14_min": round(min_lap14, 3),
            "lap14_median": round(med_lap14, 3),
            "max_flatE_frac": round(max(r["flatE_frac"] for r in rows), 4),
            "max_flatE_depth_frac": round(max(flatd_vals), 4) if flatd_vals else None,
            "max_dP50": round(max(dp50_ns_vals), 5) if dp50_ns_vals else None,
            "max_dP50_nonsky": round(max(dp50_ns_vals), 5) if dp50_ns_vals else None,
            "max_dP50_all": round(max(dp50_all_vals), 5) if dp50_all_vals else None,
            "min_bot_top": round(min(bt_vals), 3) if bt_vals else None,
            "min_sky_frac": round(min(sky_vals), 4) if sky_vals else None,
            "max_checker_frac": round(max(r["checker_frac"] for r in rows), 5),
            "max_checker_patch_peak": round(max(r["checker_patch_peak"] for r in rows), 4),
            "max_checker_nyq_ratio": round(max(r["checker_nyq_ratio"] for r in rows), 4),
        },
        "adversarial_target_indices": adv_target_indices,
        "violation_count": len(violations),
        "violations": violations[:50],
    }
    if frame_issues_g9:
        out_g9["frame_issues"] = frame_issues_g9
    return out_g9


# ── G-RT10: Segment Continuity & Engine Time Integrity Gate ──

def _has_hitstop_tag(dataset_id, frames, inputs=None):
    low_id = str(dataset_id or "").lower()
    if any(tok in low_id for tok in ("combat", "hitstop")):
        return True
    for f in frames:
        for tg in (f["meta"].get("tags") or []):
            if isinstance(tg, str) and tg.lower() in HITSTOP_TAGS:
                return True
    for raw in (inputs or []):
        p = Path(raw)
        mp = p / "dataset-manifest.json" if p.is_dir() else None
        if mp and mp.is_file():
            try:
                mdoc = json.loads(mp.read_text(encoding="utf-8"))
                for tg in (mdoc.get("tags") or []):
                    if isinstance(tg, str) and tg.lower() in HITSTOP_TAGS:
                        return True
            except Exception:
                pass
    return False


def evaluate_grt10_segment_time_integrity(
    frames,
    *,
    dataset_id="",
    dataset_role="training",
    inputs=None,
    max_dt_jump_s=DEFAULT_GRT10_MAX_DT_JUMP_S,
    max_dt_mult=DEFAULT_GRT10_MAX_DT_MULT,
):
    """Forbid orphan single-frame segments on training sets; verify intra-segment engine_time_s monotonicity & no abnormal jumps."""
    ordered = _order_frames(frames)
    if len(ordered) < 2:
        return {
            "gate": "G-RT10",
            "status": "SKIP" if dataset_role == "sample" else "PASS",
            "segments_checked": len(ordered),
            "time_pairs_checked": 0,
            "violation_count": 0,
            "violations": [],
        }

    groups = {}
    for f in ordered:
        key = (str(f.get("segment") or "default"), str(f.get("job") or ""))
        groups.setdefault(key, []).append(f)

    violations = []
    orphan_segments = []
    if dataset_role != "sample":
        for (seg, job), seg_frames in sorted(groups.items()):
            if len(seg_frames) == 1:
                orphan_segments.append({"segment": seg, "job": job, "frame": seg_frames[0].get("_uid") or seg_frames[0]["name"]})
        if orphan_segments:
            violations.append({
                "kind": "orphan_single_frame_segment",
                "count": len(orphan_segments),
                "orphans": orphan_segments[:20],
                "detail": f"训练桶存在 {len(orphan_segments)} 个单帧孤段: {[o['segment'] + '/' + o['frame'] for o in orphan_segments[:5]]}",
            })

    # Intra-segment adjacent-observation engine_time_s monotonicity (bridges missing timestamps) & step-scaled jump check
    allow_hitstop = _has_hitstop_tag(dataset_id, ordered, inputs=inputs)
    time_pairs = []
    pos_per_frame_dts = []
    segments_missing_timestamps = []
    for (seg, job), seg_frames in sorted(groups.items()):
        # 1. Verify frame numbers strictly increase across all observed frames in the segment
        for prev, cur in zip(seg_frames, seg_frames[1:]):
            pf, cf = prev.get("frame"), cur.get("frame")
            if isinstance(pf, int) and not isinstance(pf, bool) and isinstance(cf, int) and not isinstance(cf, bool):
                if cf <= pf:
                    violations.append({
                        "kind": "duplicate_or_unsorted_frame_number",
                        "segment": seg,
                        "prev": prev.get("_uid") or prev["name"],
                        "curr": cur.get("_uid") or cur["name"],
                        "prev_frame": pf,
                        "curr_frame": cf,
                        "detail": f"段 {seg} 内帧号非严格递增 ({pf} -> {cf})",
                    })

        # 2. Compare ALL consecutive frames that have valid finite engine_time_s (bridging any missing-timestamp gaps!)
        timed_frames = []
        for fr in seg_frames:
            fno = fr.get("frame")
            if "engine_time_s" in fr["meta"]:
                ts = fr["meta"].get("engine_time_s")
                if not qa._is_finite_number(ts):
                    violations.append({
                        "kind": "invalid_engine_time_s",
                        "segment": seg,
                        "frame": fr.get("_uid") or fr["name"],
                        "value": repr(ts),
                        "detail": f"段 {seg} 帧 {fr.get('_uid') or fr['name']} 的 engine_time_s={ts!r} 非有效有限数值",
                    })
                    continue
                if isinstance(fno, int) and not isinstance(fno, bool):
                    timed_frames.append((fr, fno, float(ts)))

        seg_pairs = 0
        for (prev, pf, t0), (cur, cf, t1) in zip(timed_frames, timed_frames[1:]):
            step = cf - pf
            if step <= 0:
                continue
            dt = t1 - t0
            time_pairs.append((seg, job, prev.get("_uid") or prev["name"], cur.get("_uid") or cur["name"], step, dt))
            seg_pairs += 1
            if dt > 1e-6:
                pos_per_frame_dts.append(dt / float(step))
        if len(seg_frames) >= 2 and seg_pairs == 0:
            segments_missing_timestamps.append(f"{seg}/{job}" if job else seg)

    med_dt = float(np.median(pos_per_frame_dts)) if pos_per_frame_dts else None
    per_frame_jump_limit = max(max_dt_jump_s, max_dt_mult * med_dt) if med_dt is not None else max_dt_jump_s

    regressions = []
    stalls = []
    non_unit_stalls = []
    jumps = []
    for seg, job, f0, f1, step, dt in time_pairs:
        if dt < -1e-6:
            regressions.append({"segment": seg, "prev": f0, "curr": f1, "frame_step": step, "dt_s": round(dt, 6)})
        elif dt <= 1e-6:
            rec = {"segment": seg, "prev": f0, "curr": f1, "frame_step": step, "dt_s": round(dt, 6)}
            if step == 1:
                stalls.append(rec)
            else:
                non_unit_stalls.append(rec)
        else:
            pair_limit = per_frame_jump_limit * float(step)
            if dt > pair_limit:
                jumps.append({
                    "segment": seg,
                    "prev": f0,
                    "curr": f1,
                    "frame_step": step,
                    "dt_s": round(dt, 6),
                    "limit_s": round(pair_limit, 6),
                })

    if regressions:
        violations.append({
            "kind": "engine_time_regression",
            "count": len(regressions),
            "samples": regressions[:10],
            "detail": f"段内 engine_time_s 倒退 ({len(regressions)} 处)",
        })
    max_allowed_stalls = 1 if allow_hitstop else 0
    if len(stalls) > max_allowed_stalls or non_unit_stalls:
        all_stalls = non_unit_stalls + stalls
        violations.append({
            "kind": "engine_time_stall",
            "count": len(all_stalls),
            "allowed": max_allowed_stalls,
            "samples": all_stalls[:10],
            "detail": f"段内 engine_time_s 停滞 dt<=0 ({len(all_stalls)} 处 > 允许上限 {max_allowed_stalls})",
        })
    if jumps:
        violations.append({
            "kind": "engine_time_jump",
            "count": len(jumps),
            "median_per_frame_dt_s": round(med_dt, 6) if med_dt is not None else None,
            "per_frame_jump_limit_s": round(per_frame_jump_limit, 6),
            "samples": jumps[:10],
            "detail": f"段内 engine_time_s 异常大跳变 ({len(jumps)} 处，超过步长缩放上限 {per_frame_jump_limit:.3f}s/frame)",
        })

    multi_frame_segments = sum(1 for seg_frames in groups.values() if len(seg_frames) >= 2)
    reason = None
    if violations:
        status = "FAIL"
    elif dataset_role == "sample" and not time_pairs:
        status = "SKIP"
    elif dataset_role != "sample" and multi_frame_segments > 0 and segments_missing_timestamps:
        status = "INCOMPLETE"
        reason = "missing_engine_time_s_in_training_segments"
    else:
        status = "PASS"

    frame_issues_g10 = _collect_frame_issues(violations)
    triggered_g10 = {v["kind"] for v in violations}

    def _add_g10(fname, kind):
        b = frame_issues_g10.setdefault(fname, [])
        if kind not in b:
            b.append(kind)

    if "orphan_single_frame_segment" in triggered_g10:
        for o in orphan_segments:
            _add_g10(o["frame"], "orphan_single_frame_segment")
    if "engine_time_regression" in triggered_g10:
        for r_item in regressions:
            _add_g10(r_item["curr"], "engine_time_regression")
    if "engine_time_stall" in triggered_g10:
        for s_item in (non_unit_stalls + stalls):
            _add_g10(s_item["curr"], "engine_time_stall")
    if "engine_time_jump" in triggered_g10:
        for j_item in jumps:
            _add_g10(j_item["curr"], "engine_time_jump")

    out = {
        "gate": "G-RT10",
        "status": status,
        "segments_checked": len(groups),
        "orphan_segments": len(orphan_segments),
        "time_pairs_checked": len(time_pairs),
        "segments_missing_timestamps": segments_missing_timestamps,
        "median_dt_s": round(med_dt, 6) if med_dt is not None else None,
        "hitstop_allowed": allow_hitstop,
        "violation_count": len(violations),
        "violations": violations[:50],
    }
    if frame_issues_g10:
        out["frame_issues"] = frame_issues_g10
    if reason:
        out["reason"] = reason
    return out


# ── Main Orchestrator ──

_MAX_MANIFEST_JSON_BYTES = 64 * 1024 * 1024


def _extract_mc_from_discovered_doc(doc, label, *, is_qa_sidecar=False, strict_manifest_mc=False):
    if not isinstance(doc, dict):
        return {}
    mc = doc.get("missing_channels")
    if mc is None and isinstance(doc.get("dataset"), dict):
        mc = doc["dataset"].get("missing_channels")
    if mc is None:
        return {}
    # Explicit validation (strict_manifest_mc=True or quality_annotations.json sidecar) enforces the full
    # STANDARD_BASELINE_CHANNELS whitelist fail-closed. Ambient legacy manifest.json discovery without new
    # options stays backward-compatible on legacy shapes (e.g. [] or non-baseline custom keys).
    if not is_qa_sidecar and not strict_manifest_mc:
        if not isinstance(mc, dict):
            return {}
        out = {}
        for k, v in mc.items():
            if isinstance(k, str) and k in qa.STANDARD_BASELINE_CHANNEL_SET and isinstance(v, str):
                try:
                    cleaned = qa._validate_reason_text(k, v, allow_empty=True)
                except qa.QualityAnnotationError:
                    continue
                if cleaned:
                    out[k] = cleaned
        return out
    try:
        validated = qa.validate_missing_channel_reasons(mc, allow_empty=True)
    except qa.QualityAnnotationError as exc:
        raise AdversarialAuditError(f"{label}: {exc}") from None
    return {k: v for k, v in validated.items() if v}


def _discover_input_missing_channel_reasons(inputs, *, strict_manifest_mc=False):
    """Read declared ``missing_channels`` from top-level manifest/annotations JSON inside input dirs or tars.

    Dir and tar/.tar.gz modes enforce identical fail-closed handling for corrupt JSON and path traversal.
    """
    merged = {}
    cand_names = ("dataset-manifest.json", "manifest.json", "quality_annotations.json")
    for raw_inp in inputs:
        p = Path(raw_inp)
        if p.is_dir():
            for cname in cand_names:
                cp = p / cname
                if cp.is_file():
                    if cp.stat().st_size > _MAX_MANIFEST_JSON_BYTES:
                        raise AdversarialAuditError(f"{cp}: JSON 文件超过大小上限 {_MAX_MANIFEST_JSON_BYTES} 字节")
                    try:
                        doc = json.loads(cp.read_text(encoding="utf-8"))
                    except Exception as exc:
                        raise AdversarialAuditError(f"{cp}: JSON 解析失败: {exc}") from None
                    merged.update(
                        _extract_mc_from_discovered_doc(
                            doc, str(cp), is_qa_sidecar=(cname == "quality_annotations.json"), strict_manifest_mc=strict_manifest_mc
                        )
                    )
        elif p.is_file() and (p.name.endswith(".tar") or p.name.endswith(".tar.gz") or p.name.endswith(".tgz")):
            try:
                tf_ctx = tarfile.open(p, "r:*")
            except (tarfile.TarError, OSError) as exc:
                raise AdversarialAuditError(f"{p}: 无法读取归档: {exc}") from None
            with tf_ctx as tf:
                for m in tf.getmembers():
                    raw_parts = PurePosixPath(m.name).parts
                    if m.name.startswith("/") or ".." in raw_parts:
                        raise AdversarialAuditError(f"{p}: 非法归档成员路径 {m.name!r}")
                    if not m.isfile():
                        continue
                    norm = PurePosixPath(m.name.lstrip("./")).as_posix()
                    parts = [seg for seg in norm.split("/") if seg and seg != "."]
                    if parts and parts[-1] in cand_names and len(parts) <= 2:
                        if m.size > _MAX_MANIFEST_JSON_BYTES:
                            raise AdversarialAuditError(f"{p}:{norm}: JSON 成员超过大小上限 {_MAX_MANIFEST_JSON_BYTES} 字节")
                        fobj = tf.extractfile(m)
                        if fobj is None:
                            raise AdversarialAuditError(f"{p}:{norm}: 无法读取归档成员")
                        try:
                            doc = json.loads(fobj.read().decode("utf-8"))
                        except Exception as exc:
                            raise AdversarialAuditError(f"{p}:{norm}: JSON 解析失败: {exc}") from None
                        merged.update(
                            _extract_mc_from_discovered_doc(
                                doc, f"{p}:{norm}", is_qa_sidecar=(parts[-1] == "quality_annotations.json"), strict_manifest_mc=strict_manifest_mc
                            )
                        )
    return merged


def run_adversarial_audit(
    inputs,
    *,
    dataset_id=None,
    dataset_role="auto",
    expected_depth_convention=DEFAULT_EXPECTED_DEPTH_CONVENTION,
    allow_declared_standard_z=False,
    extra_json_paths=None,
    catalog_index_path=None,
    reference_datasets=None,
    require_catalog_index=False,
    qwen_redteam=False,
    qwen_url=DEFAULT_QWEN_URL,
    qwen_model=DEFAULT_QWEN_MODEL,
    qwen_fallback_model=DEFAULT_QWEN_FALLBACK_MODEL,
    qwen_api_key=None,
    qwen_key_file=DEFAULT_QWEN_KEY_FILE,
    qwen_strict_conditional=True,
    collage_dir=None,
    write_annotations_path=None,
    missing_channel_reasons=None,
    require_missing_channel_reasons=False,
    cfg_overrides=None,
):
    t0 = time.monotonic()
    cfg = {
        "max_alpha_black_mae": DEFAULT_MAX_ALPHA_BLACK_MAE,
        "min_shadow_tm_alb": DEFAULT_MIN_SHADOW_TM_ALB,
        "min_border_tm_alb": DEFAULT_MIN_BORDER_TM_ALB,
        "min_shadow_gain": DEFAULT_MIN_SHADOW_GAIN,
        "min_border_gain": DEFAULT_MIN_BORDER_GAIN,
        "min_shadow_parity": DEFAULT_MIN_SHADOW_PARITY,
        "max_bad_frame_frac": DEFAULT_MAX_BAD_FRAME_FRAC,
        "min_adj_mae_median": DEFAULT_MIN_ADJ_MAE_MEDIAN,
        "near_dup_mae": DEFAULT_NEAR_DUP_MAE,
        "max_near_dup_ratio": DEFAULT_MAX_NEAR_DUP_RATIO,
        "unique8_mae": DEFAULT_UNIQUE8_MAE,
        "min_unique8": DEFAULT_MIN_UNIQUE8,
        "full_cluster_mae": DEFAULT_FULL_CLUSTER_MAE,
        "min_full_unique_ratio": DEFAULT_MIN_FULL_UNIQUE_RATIO,
        "frozen_run_mae": DEFAULT_FROZEN_RUN_MAE,
        "min_worst_window_mae": DEFAULT_MIN_WORST_WINDOW_MAE,
        "visual_match_mae": DEFAULT_VISUAL_MATCH_MAE,
        "max_visual_overlap": DEFAULT_MAX_VISUAL_OVERLAP,
        "robust_match_dist": DEFAULT_ROBUST_MATCH_DIST,
        "max_robust_overlap": DEFAULT_MAX_ROBUST_OVERLAP,
        "cam_pos_radius": DEFAULT_CAM_POS_RADIUS,
        "max_cam_overlap": DEFAULT_MAX_CAM_OVERLAP,
        "hard_cam_overlap": DEFAULT_HARD_CAM_OVERLAP,
        "min_training_frames": DEFAULT_MIN_TRAINING_FRAMES,
        "min_stereo_tm_mae": DEFAULT_MIN_STEREO_TM_MAE,
        "min_stereo_depth_mae": DEFAULT_MIN_STEREO_DEPTH_MAE,
        "min_stereo_pose_delta": DEFAULT_MIN_STEREO_POSE_DELTA,
    }
    if cfg_overrides:
        cfg.update(cfg_overrides)

    ds_id = dataset_id or Path(inputs[0]).resolve().name
    tmp_dirs = []
    try:
        frames = da.discover_frames(inputs, tmp_dirs)
        # Assign deterministic collision-free per-frame UIDs before evaluating any gate
        # (protects multi-batch dirs / nested subdirs / tar archives sharing folder basenames).
        for fr_rec, uid in zip(frames, qa.assign_unique_frame_uids(frames)):
            fr_rec["_uid"] = uid
        # Step 1: Role resolution (without calling VLM yet so we can pass G-RT9 adversarial target indices to G-RT7!)
        g7_role = evaluate_grt7_qwen_and_role(
            frames,
            dataset_id=ds_id,
            inputs=inputs,
            dataset_role=dataset_role,
            min_training_frames=cfg["min_training_frames"],
            qwen_redteam=False,
        )
        eff_role = g7_role["role_check"]["effective_role"]

        g1 = evaluate_grt1_png_alpha(frames, max_alpha_black_mae=cfg["max_alpha_black_mae"])
        g2 = evaluate_grt2_depth(
            frames,
            expected_convention=expected_depth_convention,
            allow_declared_standard_z=allow_declared_standard_z,
            dataset_role=eff_role,
        )
        g3 = evaluate_grt3_engine_anomalies(frames, inputs=inputs, extra_json_paths=extra_json_paths)
        g4 = evaluate_grt4_local_sharpness(
            frames,
            min_shadow_tm_alb=cfg["min_shadow_tm_alb"],
            min_border_tm_alb=cfg["min_border_tm_alb"],
            min_shadow_gain=cfg["min_shadow_gain"],
            min_border_gain=cfg["min_border_gain"],
            min_shadow_parity=cfg["min_shadow_parity"],
            max_bad_frame_frac=cfg["max_bad_frame_frac"],
        )
        g5 = evaluate_grt5_intradataset_dedup(
            frames,
            dataset_role=eff_role,
            inputs=inputs,
            min_adj_mae_median=cfg["min_adj_mae_median"],
            near_dup_mae=cfg["near_dup_mae"],
            max_near_dup_ratio=cfg["max_near_dup_ratio"],
            unique8_mae=cfg["unique8_mae"],
            min_unique8=cfg["min_unique8"],
            full_cluster_mae=cfg["full_cluster_mae"],
            min_full_unique_ratio=cfg["min_full_unique_ratio"],
            frozen_run_mae=cfg["frozen_run_mae"],
            min_worst_window_mae=cfg["min_worst_window_mae"],
        )
        g6 = evaluate_grt6_cross_dataset_dedup(
            frames,
            dataset_id=ds_id,
            dataset_role=eff_role,
            catalog_index_path=catalog_index_path,
            reference_datasets=reference_datasets,
            require_catalog_index=require_catalog_index,
            visual_match_mae=cfg["visual_match_mae"],
            max_visual_overlap=cfg["max_visual_overlap"],
            robust_match_dist=cfg["robust_match_dist"],
            max_robust_overlap=cfg["max_robust_overlap"],
            cam_pos_radius=cfg["cam_pos_radius"],
            max_cam_overlap=cfg["max_cam_overlap"],
            hard_cam_overlap=cfg["hard_cam_overlap"],
        )
        g8 = evaluate_grt8_stereo_disparity(
            frames,
            min_tm_mae=cfg["min_stereo_tm_mae"],
            min_depth_mae=cfg["min_stereo_depth_mae"],
            min_pose_delta=cfg["min_stereo_pose_delta"],
        )
        g9 = evaluate_grt9_framing_wall_blur(frames, dataset_role=eff_role)
        g10 = evaluate_grt10_segment_time_integrity(
            frames,
            dataset_id=ds_id,
            dataset_role=eff_role,
            inputs=inputs,
        )

        if qwen_redteam:
            g7 = evaluate_grt7_qwen_and_role(
                frames,
                dataset_id=ds_id,
                inputs=inputs,
                dataset_role=dataset_role,
                min_training_frames=cfg["min_training_frames"],
                qwen_redteam=True,
                qwen_url=qwen_url,
                qwen_model=qwen_model,
                qwen_fallback_model=qwen_fallback_model,
                qwen_api_key=qwen_api_key,
                qwen_key_file=qwen_key_file,
                qwen_strict_conditional=qwen_strict_conditional,
                collage_dir=collage_dir,
                target_frame_indices=g9.get("adversarial_target_indices"),
            )
        else:
            g7 = g7_role
    finally:
        for td in tmp_dirs:
            shutil.rmtree(td, ignore_errors=True)

    gates = {
        "G-RT1_png_alpha_blackblock": g1,
        "G-RT2_depth_convention": g2,
        "G-RT3_engine_anomalies": g3,
        "G-RT4_local_shadow_edge_sharpness": g4,
        "G-RT5_intradataset_dedup_density": g5,
        "G-RT6_cross_dataset_dedup": g6,
        "G-RT7_qwen_redteam_and_role_check": g7,
        "G-RT8_stereo_true_disparity": g8,
        "G-RT9_framing_wall_blur": g9,
        "G-RT10_segment_time_integrity": g10,
    }
    failed_gates = [name for name, g in gates.items() if g["status"] == "FAIL"]
    incomplete_gates = [name for name, g in gates.items() if g["status"] == "INCOMPLETE"]
    pending_vlm_gates = [name for name, g in gates.items() if g["status"] == "PENDING_VLM"]
    if failed_gates:
        verdict = "FAIL"
    elif incomplete_gates:
        verdict = "INCOMPLETE"
    elif pending_vlm_gates:
        verdict = "PENDING_VLM"
    else:
        verdict = "PASS"
    elapsed = max(time.monotonic() - t0, 1e-6)
    ordered_frames = _order_frames(frames)
    discovered_mc = _discover_input_missing_channel_reasons(
        inputs,
        strict_manifest_mc=bool(require_missing_channel_reasons),
    )
    if missing_channel_reasons is not None:
        override_mc = qa.load_missing_channel_reasons(missing_channel_reasons)
        for k, v in override_mc.items():
            if v:
                discovered_mc[k] = v
            elif k not in discovered_mc:
                discovered_mc[k] = ""
    quality_ann = qa.build_quality_annotations(
        gates,
        ordered_frames,
        dataset_id=ds_id,
        verdict=verdict,
        failed_gates=failed_gates,
        incomplete_gates=incomplete_gates,
        pending_vlm_gates=pending_vlm_gates,
        missing_channel_reasons=discovered_mc,
    )
    unexplained_mc = list(quality_ann["dataset"]["unexplained_missing_channels"])
    if require_missing_channel_reasons and unexplained_mc:
        if "CHANNEL_BASELINE" not in failed_gates:
            failed_gates = [*failed_gates, "CHANNEL_BASELINE"]
        verdict = "FAIL"
        quality_ann["dataset"]["verdict"] = "FAIL"
        if "CHANNEL_BASELINE" not in quality_ann["dataset"]["failed_gates"]:
            quality_ann["dataset"]["failed_gates"] = sorted([*quality_ann["dataset"]["failed_gates"], "CHANNEL_BASELINE"])
        cur_sum = str(quality_ann["dataset"].get("summary_zh") or "")
        if cur_sum.startswith("需补充缺失通道原因（"):
            quality_ann["dataset"]["summary_zh"] = "不通过（" + cur_sum[len("需补充缺失通道原因（"):]
    if write_annotations_path is not None:
        qa.write_quality_annotations(write_annotations_path, quality_ann)

    return {
        "schema": SCHEMA,
        "dataset_id": ds_id,
        "inputs": [str(p) for p in inputs],
        "frames": len(frames),
        "elapsed_s": round(elapsed, 3),
        "verdict": verdict,
        "overall_pass": verdict == "PASS",
        "failed_gates": failed_gates,
        "incomplete_gates": incomplete_gates,
        "pending_vlm_gates": pending_vlm_gates,
        "missing_channels": quality_ann["dataset"]["missing_channels"],
        "unexplained_missing_channels": unexplained_mc,
        "gates": gates,
        "quality_annotations": quality_ann,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="永久零信任对抗红队门禁（G-RT1..G-RT10：Alpha黑块与黑洞/全帧Depth/dir+tar引擎异常/1440p阴影边缘/全帧跨时去重/跨集查重/视觉对抗/立体真视差/构图穿墙糊帧/段与时间完整）"
    )
    ap.add_argument("inputs", nargs="*", help="compact 目录、帧目录或 .tar/.tar.gz 归档")
    ap.add_argument("--dataset-id", default=None, help="显式指定数据集 ID（默认取首个输入目录名）")
    ap.add_argument("--dataset-role", choices=("auto", "training", "sample"), default="auto", help="交付桶角色（training 或 sample）")
    ap.add_argument(
        "--expected-depth-convention",
        choices=("reverse_z", "standard_z", "explicit"),
        default=DEFAULT_EXPECTED_DEPTH_CONVENTION,
        help="Depth 方向硬性规范（默认 reverse_z）",
    )
    ap.add_argument("--allow-declared-standard-z", action="store_true", help="允许显式声明 standard-Z 的数据通过 G-RT2")
    ap.add_argument("--replay-json", action="append", default=[], help="额外传入 replay.json / release-qc.json / report.json 供 G-RT3 审计")
    ap.add_argument("--catalog-index", default=None, help="现有交付目录特征索引 JSON（供 G-RT6 跨数据集查重）")
    ap.add_argument("--reference-datasets", nargs="+", default=None, help="可选：直接传入 1 个或多个参考 compact 数据集目录/归档供 G-RT6 与 3D 空间邻近度围栏对比")
    ap.add_argument("--require-catalog-index", action="store_true", help="强制要求提供 --catalog-index（缺失即 FAIL）")
    ap.add_argument("--build-catalog-index", type=Path, default=None, help="仅构建并保存跨数据集特征索引 JSON，不跑门禁")
    ap.add_argument("--audit-catalog-nxn", type=Path, default=None, help="对已有 catalog index 执行全库 N×N 跨数据集查重矩阵")
    ap.add_argument("--qwen-redteam", action="store_true", help="开启 G-RT7：生成 3 联对抗拼图并调用视觉模型对抗判定")
    ap.add_argument("--qwen-url", default=DEFAULT_QWEN_URL, help="视觉模型 OpenAI 兼容 /chat/completions URL（或设 QWEN_API_URL / VISION_API_URL）")
    ap.add_argument("--qwen-model", default=DEFAULT_QWEN_MODEL, help="视觉主模型名（或设 QWEN_MODEL / VISION_MODEL）")
    ap.add_argument("--qwen-fallback-model", default=DEFAULT_QWEN_FALLBACK_MODEL, help="主模型失败时的备用视觉模型名（或设 QWEN_FALLBACK_MODEL）")
    ap.add_argument("--qwen-key-file", default=DEFAULT_QWEN_KEY_FILE, help="视觉 API Key 文件路径（或设 QWEN_API_KEY / QWEN_API_KEY_FILE）")
    ap.add_argument("--qwen-strict-conditional", dest="qwen_strict_conditional", action="store_true", default=True, help="视觉判定 CONDITIONAL 视作 FAIL（默认开启）")
    ap.add_argument("--allow-qwen-conditional", dest="qwen_strict_conditional", action="store_false", help="允许无硬缺陷布尔项的 CONDITIONAL 通过 G-RT7")
    ap.add_argument("--collage-dir", type=Path, default=None, help="保留 3 联对抗拼图的输出目录（默认临时目录用完即删）")
    ap.add_argument("--write-annotations", type=Path, default=None, help="导出非破坏性逐帧与数据集级质量标注 JSON（hgamey/quality-annotations@1），不删帧不挖洞")
    ap.add_argument("--missing-channel-reasons", default=None, help="可选：基准 8 通道缺失原因 JSON 文件路径或内联 JSON 对象（{\"<channel>\": \"<简明中文技术原因>\"}）")
    ap.add_argument("--require-missing-channel-reasons", action="store_true", help="严格要求任意缺失的基准 8 通道均提供非空技术原因，否则判 FAIL")
    ap.add_argument("--annotate-only", action="store_true", help="将不通过降级为结构化标签（保留整组与完整连续帧，输出质量标注并以退出码 0 返回；不传时保持既有门禁退出码）")
    ap.add_argument("--json", dest="json_out", type=Path, default=None, help="输出完整结构化 JSON 报告路径")
    a = ap.parse_args(argv)

    if a.audit_catalog_nxn is not None:
        rep_nxn = audit_catalog_nxn(a.audit_catalog_nxn)
        if a.json_out is not None:
            a.json_out.parent.mkdir(parents=True, exist_ok=True)
            a.json_out.write_text(json.dumps(rep_nxn, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            f"[adversarial_audit] catalog_nxn verdict={rep_nxn['verdict']} "
            f"datasets={rep_nxn['datasets_total']} pairs={rep_nxn['pairs_compared']} "
            f"duplicates={rep_nxn['duplicate_pair_count']}"
        )
        return EXIT_PASS if rep_nxn["verdict"] == "PASS" else EXIT_FAIL

    if not a.inputs:
        ap.error("需要至少一个输入路径（除非指定 --audit-catalog-nxn）")

    if a.build_catalog_index is not None:
        doc = build_catalog_index(a.inputs, out_path=a.build_catalog_index)
        print(f"[adversarial_audit] built catalog index with {len(doc['datasets'])} datasets -> {a.build_catalog_index}")
        return EXIT_PASS

    report = run_adversarial_audit(
        a.inputs,
        dataset_id=a.dataset_id,
        dataset_role=a.dataset_role,
        expected_depth_convention=a.expected_depth_convention,
        allow_declared_standard_z=a.allow_declared_standard_z,
        extra_json_paths=a.replay_json,
        catalog_index_path=a.catalog_index,
        reference_datasets=a.reference_datasets,
        require_catalog_index=a.require_catalog_index,
        qwen_redteam=a.qwen_redteam,
        qwen_url=a.qwen_url,
        qwen_model=a.qwen_model,
        qwen_fallback_model=a.qwen_fallback_model,
        qwen_key_file=a.qwen_key_file,
        qwen_strict_conditional=a.qwen_strict_conditional,
        collage_dir=a.collage_dir,
        write_annotations_path=a.write_annotations,
        missing_channel_reasons=a.missing_channel_reasons,
        require_missing_channel_reasons=a.require_missing_channel_reasons,
    )

    if a.json_out is not None:
        a.json_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = a.json_out.with_name(f".{a.json_out.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, a.json_out)

    print(
        f"[adversarial_audit] verdict={report['verdict']} dataset={report['dataset_id']} "
        f"frames={report['frames']} elapsed={report['elapsed_s']}s"
    )
    for k, v in report["gates"].items():
        print(f"  - {k:34s}: {v['status']}")
    ann_ds = report["quality_annotations"]["dataset"]
    if not ann_ds["passed"]:
        print(f"  QUALITY_SUMMARY: {ann_ds['summary_zh']}")
    if a.annotate_only:
        if report["pending_vlm_gates"]:
            print(f"  PENDING_VLM_GATES: {', '.join(report['pending_vlm_gates'])}", file=sys.stderr)
            return EXIT_PENDING_VLM
        return EXIT_PASS
    if report["failed_gates"]:
        print(f"  FAILED_GATES: {', '.join(report['failed_gates'])}", file=sys.stderr)
        return EXIT_FAIL
    if report["incomplete_gates"]:
        print(f"  INCOMPLETE_GATES: {', '.join(report['incomplete_gates'])}", file=sys.stderr)
        return EXIT_FAIL
    if report["pending_vlm_gates"]:
        print(f"  PENDING_VLM_GATES: {', '.join(report['pending_vlm_gates'])}", file=sys.stderr)
        return EXIT_PENDING_VLM
    return EXIT_PASS


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (AdversarialAuditError, qa.QualityAnnotationError, da.AuditError, ValueError, OSError) as exc:
        sys.exit(f"adversarial_audit: {exc}")
