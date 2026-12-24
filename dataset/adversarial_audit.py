#!/usr/bin/env python3
"""adversarial_audit.py — 永久零信任对抗红队门禁（8 道不可绕过硬闸）。

面向最终交付落盘的真实 .png / .exr / frame.json / sidecar JSON，严格按消费者视角执行对抗校验：
  G-RT1  PNG Alpha 黑块零容忍闸：除 ui_layer.png 外，ALL PNG（含 tonemapped/ui/albedo/normal/material/right_*）一律禁止 RGBA/含 Alpha 通道或任何 A<255 / 叠黑底 MAE>0.01，违者一律 FAIL。
  G-RT2  Depth 归一化与方向一致闸：检查 depth.exr 值域 [0,1]、零 NaN/Inf 及与统一规范（Reverse-Z 或显式声明）严格一致，拒绝静默跨平台反向。
  G-RT3  引擎异常零容忍闸：检查 frame.json / replay / release-qc，native_history != []、post.replay 含 TAA、gl_errors > 0、restore != ok 一律 FAIL。
  G-RT4  1440p 局部阴影 & 边缘锐度闸：检查阴影/暗部区与外围 10% 边框的 tonemapped vs albedo 高频比、1440p/540p 清晰度增益及阴影马赛克奇偶比。
  G-RT5  帧内去重与信息密度闸：检查 adj_MAE、近重复帧占比、unique_8 独立视角聚类数，拦截静止/近静止/低信息灌水集。
  G-RT6  跨数据集查重闸：传入 --catalog-index 对比视觉相似度 + 3D camera_pos 重合度，高重合直接 REJECT（附 --build-catalog-index 构建工具）。
  G-RT7  Qwen4 对抗视觉审图钩子 + 训练集 vs samples/ 标签校验：始终校验训练/样本桶标签分离；开启 --qwen-redteam 生成 3 联对抗拼图并调用 Qwen4 视觉判定。
  G-RT8  立体真视差零容忍闸：凡含 right_* 通道的立体数据集，逐帧全档强制校验 mean(|L_tm - R_tm|) > 0.5/255、mean(|L_depth - R_depth|) > 1e-5 且左右眼相机位姿确有非零 cam_delta 偏移，任意 1 帧雷同即 FAIL。
"""

import argparse
import base64
import concurrent.futures
import io
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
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
import tarfile  # noqa: E402

try:
    import OpenEXR
except ImportError:
    OpenEXR = None


SCHEMA = "hgamey/adversarial-audit@1"
CATALOG_SCHEMA = "hgamey/redteam-catalog-index@1"

# G-RT1 defaults
ALPHA_EXEMPT_NAMES = frozenset({"ui_layer.png", "right_ui_layer.png"})
DEFAULT_MAX_ALPHA_BLACK_MAE = 0.01

# G-RT2 defaults
DEFAULT_EXPECTED_DEPTH_CONVENTION = "reverse_z"
DEPTH_UNIT_TOL = 1e-4

# G-RT3 TAA regex (matches TAA pass names while ignoring explicit bypass notes)
TAA_PASS_RE = re.compile(r"(?<![a-z0-9])(taa|temporal[_ -]?aa|taa[_ -]?resolve|taa[_ -]?pass)(?![a-z0-9])", re.I)
TAA_BYPASS_RE = re.compile(r"(no[_ -]?taa|taa[_ -]?bypass|bypass[_ -]?taa|without[_ -]?taa|skip[_ -]?taa|disable[_ -]?taa|off)", re.I)

# G-RT4 defaults
DEFAULT_MIN_SHADOW_TM_ALB = 0.25
DEFAULT_MIN_BORDER_TM_ALB = 0.25
DEFAULT_MIN_SHADOW_GAIN = 1.35
DEFAULT_MIN_BORDER_GAIN = 1.35
DEFAULT_MIN_SHADOW_PARITY = 0.35
DEFAULT_BORDER_FRAC = 0.10

# G-RT5 defaults
DEFAULT_MIN_ADJ_MAE_MEDIAN = 0.012
DEFAULT_NEAR_DUP_MAE = 0.015
DEFAULT_MAX_NEAR_DUP_RATIO = 0.40
DEFAULT_UNIQUE8_MAE = 0.045
DEFAULT_MIN_UNIQUE8 = 4

# G-RT6 defaults
DEFAULT_VISUAL_MATCH_MAE = 0.055
DEFAULT_MAX_VISUAL_OVERLAP = 0.50
DEFAULT_CAM_POS_RADIUS = 5.0
DEFAULT_MAX_CAM_OVERLAP = 0.60
DEFAULT_HARD_CAM_OVERLAP = 0.85

# G-RT7 defaults (strictly env/CLI configured — no internal endpoints, paths, or model names hardcoded)
SAMPLE_NAME_RE = re.compile(r"(^|[-_/])(sample|samples|pose[-_]?time|stereo|charmenu|diag|probe)([-_/]|$)", re.I)
SAMPLE_TAG_KEYWORDS = frozenset({"sample", "samples", "stereo", "pose_time", "pose-time", "charmenu", "menu", "diag", "probe"})
DEFAULT_MIN_TRAINING_FRAMES = 12
DEFAULT_QWEN_URL = None
DEFAULT_QWEN_MODEL = None
DEFAULT_QWEN_FALLBACK_MODEL = None
DEFAULT_QWEN_KEY_FILE = None

# G-RT8 defaults (stereo true disparity zero-tolerance gate)
DEFAULT_MIN_STEREO_TM_MAE = 0.5 / 255.0
DEFAULT_MIN_STEREO_DEPTH_MAE = 1e-5
DEFAULT_MIN_STEREO_POSE_DELTA = 1e-5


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
    # Build per-frame lookup using frame.json directory prefixes inside each tar
    result = {}
    for tp, members in by_tar.items():
        fj_prefixes = {}
        for m in members:
            pp = PurePosixPath(m.name)
            if pp.name == "frame.json":
                prefix = pp.parent.as_posix()
                fname = pp.parent.name if prefix not in ("", ".") else Path(tp).stem
                fj_prefixes[fname] = "" if prefix in ("", ".") else f"{prefix}/"
        for fname, lead in fj_prefixes.items():
            pngs = []
            for m in members:
                mp = PurePosixPath(m.name).as_posix()
                if not mp.lower().endswith(".png"):
                    continue
                if lead:
                    if mp.startswith(lead):
                        rel = mp[len(lead) :]
                        pngs.append((rel, m.offset_data, m.size))
                else:
                    pngs.append((mp, m.offset_data, m.size))
            result[(tp, fname)] = pngs
    return result


def evaluate_grt1_png_alpha(frames, *, max_alpha_black_mae=DEFAULT_MAX_ALPHA_BLACK_MAE):
    """Scan every final PNG (except ui_layer.png). Any RGBA/alpha channel OR A<255 OR RGBA-over-black MAE > threshold FAILs."""
    checked = 0
    violations = []
    tar_png_map = _tar_unlisted_pngs_by_frame(frames)

    for f in frames:
        name = f["name"]
        source = f["source"]
        tiers = f["meta"].get("tiers") or {}
        seen_rel = set()

        # 1. All PNGs listed in frame.json
        rel_list = []
        for tier, members in tiers.items():
            for ch, item in members.items():
                rel = PurePosixPath(item["file"]).as_posix()
                if rel.lower().endswith(".png"):
                    rel_list.append((tier, ch, rel, None))
                    seen_rel.add(rel)

        # 2. Also scan any unlisted PNGs on disk in dir mode or archive members in tar mode (zero-trust parity)
        if source[0] == "dir":
            fdir = Path(source[1])
            for png_p in sorted(fdir.rglob("*.png")):
                rel = png_p.relative_to(fdir).as_posix()
                if rel not in seen_rel:
                    parts = PurePosixPath(rel).parts
                    tier_guess = parts[0] if len(parts) > 1 else ""
                    rel_list.append((tier_guess, png_p.stem, rel, None))
                    seen_rel.add(rel)
        elif source[0] == "tar":
            for rel, off, sz in tar_png_map.get((source[1], name), ()):
                if rel not in seen_rel:
                    parts = PurePosixPath(rel).parts
                    tier_guess = parts[0] if len(parts) > 1 else ""
                    rel_list.append((tier_guess, PurePosixPath(rel).stem, rel, (source[1], off, sz)))
                    seen_rel.add(rel)

        for tier, ch, rel, tar_loc in rel_list:
            bname = PurePosixPath(rel).name.lower()
            if bname in ALPHA_EXEMPT_NAMES:
                continue
            checked += 1
            if tar_loc is not None:
                tp, off, sz = tar_loc
                with open(tp, "rb") as tf:
                    tf.seek(off)
                    raw_bytes = tf.read(sz)
            else:
                raw_bytes = da._read_member_bytes(source, rel)
            orig_mode, has_alpha, arr = _decode_png_pil(raw_bytes)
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
            if ch in ("tonemapped", "right_tonemapped"):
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

    return {
        "gate": "G-RT1",
        "status": "PASS" if (checked > 0 and not violations) else "FAIL",
        "checked_pngs": checked,
        "violation_count": len(violations),
        "violations": violations[:50],
    }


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
    max_frames=32,
):
    """Validate depth.exr & right_depth.exr range [0,1], zero NaN/Inf, full-frame metadata consistency, and strict direction."""
    ordered = _order_frames(frames)
    idxs = set(_sample_indices(len(ordered), max_frames) if max_frames and len(ordered) > max_frames else range(len(ordered)))

    checked = 0
    violations = []
    declared_set = set()
    empirical_set = set()
    camera_conv_set = set()

    # Pass 1: Full-frame metadata consistency across ALL frames (never misses late-frame convention mixing!)
    for f in ordered:
        name = f["name"]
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

    # Pass 2: Pixel-level EXR checks on BOTH depth and right_depth (lowest & highest tier)
    for idx, f in enumerate(ordered):
        if idx not in idxs:
            continue
        name = f["name"]
        meta = f["meta"]
        source = f["source"]
        tiers = meta.get("tiers") or {}
        if not tiers:
            continue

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
                chans = da._read_exr_from_source(source, rel)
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

    # Intra-dataset mixed convention check (across ALL frames' metadata + sampled EXRs)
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
            "status": "SKIP",
            "reason": "no_depth_exr_found",
            "checked_files": 0,
            "violations": [],
        }

    return {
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


def _discover_sidecar_jsons(inputs, extra_paths=None):
    found = []
    seen = set()
    sidecar_names = ("release-qc.json", "dataset-manifest.json", "replay.json", "report.json", "compact-report.json")
    replay_globs = ("*replay.json", "*/*replay.json", "replay*.json", "*/replay*.json")
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            for name in sidecar_names:
                cand = p / name
                if cand.is_file():
                    rp = str(cand.resolve())
                    if rp not in seen:
                        seen.add(rp)
                        found.append(cand)
            # Match f*.replay.json, *_replay.json, replay*.json in both root and frame subdirs
            for pat in replay_globs:
                for rp_file in sorted(p.glob(pat)):
                    if not rp_file.is_file():
                        continue
                    rp = str(rp_file.resolve())
                    if rp not in seen:
                        seen.add(rp)
                        found.append(rp_file)
    for ep in (extra_paths or []):
        p = Path(ep)
        if not p.is_file():
            raise AdversarialAuditError(f"指定的 sidecar JSON 不存在: {p}")
        rp = str(p.resolve())
        if rp not in seen:
            seen.add(rp)
            found.append(p)
    return found


def _load_json_or_first_line(path):
    raw = Path(path).read_text(encoding="utf-8").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        first_line = raw.splitlines()[0] if raw else ""
        return json.loads(first_line)


def evaluate_grt3_engine_anomalies(frames, *, inputs=None, extra_json_paths=None):
    """Zero tolerance for native_history != [], post.replay TAA, tonemap native reads, gl_errors > 0, restore != ok."""
    violations = []
    checked_docs = 0

    for f in frames:
        checked_docs += 1
        _scan_engine_doc(f["meta"], f"frame:{f['name']}/frame.json", violations)

    sidecars = _discover_sidecar_jsons(inputs or [], extra_json_paths)
    for sc in sidecars:
        checked_docs += 1
        try:
            doc = _load_json_or_first_line(sc)
        except Exception as exc:
            violations.append({
                "source": str(sc),
                "kind": "sidecar_json_parse_error",
                "detail": f"无法解析 {sc}: {exc}",
            })
            continue
        _scan_engine_doc(doc, f"sidecar:{sc.name}", violations)

    return {
        "gate": "G-RT3",
        "status": "PASS" if not violations else "FAIL",
        "checked_docs": checked_docs,
        "sidecars_checked": [sc.name for sc in sidecars],
        "violation_count": len(violations),
        "violations": violations[:50],
    }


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
    max_frames=12,
):
    """Check local shadow/dark & outer-10% border sharpness via tm/albedo ratio, hi/lo gain, and shadow parity."""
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
            "frame": f["name"],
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

    def _med(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(float(np.median(vals)), 4) if vals else None

    med_sh_ta = _med("shadow_tm_over_alb")
    med_bd_ta = _med("border_tm_over_alb")
    med_sh_gain = _med("shadow_gain_hi_lo")
    med_bd_gain = _med("border_gain_hi_lo")
    med_ct_gain = _med("center_gain_hi_lo")

    if med_sh_ta is not None and med_sh_ta < min_shadow_tm_alb:
        violations.append({
            "kind": "shadow_low_tm_over_albedo",
            "median": med_sh_ta,
            "threshold": min_shadow_tm_alb,
            "detail": f"阴影/暗部区 tonemapped/albedo 高频比中位数 {med_sh_ta} < {min_shadow_tm_alb}（阴影糊化）",
        })
    if med_bd_ta is not None and med_bd_ta < min_border_tm_alb:
        violations.append({
            "kind": "border_low_tm_over_albedo",
            "median": med_bd_ta,
            "threshold": min_border_tm_alb,
            "detail": f"外围 10% 边框 tonemapped/albedo 高频比中位数 {med_bd_ta} < {min_border_tm_alb}（边缘发糊/重影）",
        })
    if med_sh_gain is not None and med_sh_gain < min_shadow_gain:
        violations.append({
            "kind": "shadow_low_hilo_sharpness_gain",
            "median": med_sh_gain,
            "threshold": min_shadow_gain,
            "detail": f"阴影/暗部区 1440p/低档 清晰度增益中位数 {med_sh_gain} < {min_shadow_gain}（低分辨率阴影缓冲）",
        })
    if med_bd_gain is not None and med_bd_gain < min_border_gain:
        violations.append({
            "kind": "border_low_hilo_sharpness_gain",
            "median": med_bd_gain,
            "threshold": min_border_gain,
            "detail": f"外围 10% 边框 1440p/低档 清晰度增益中位数 {med_bd_gain} < {min_border_gain}（边缘虚化/重影）",
        })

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

    return {
        "gate": "G-RT4",
        "status": "PASS" if not violations else "FAIL",
        "checked_frames": len(rows),
        "summary": {
            "shadow_tm_over_alb_median": med_sh_ta,
            "border_tm_over_alb_median": med_bd_ta,
            "shadow_gain_hi_lo_median": med_sh_gain,
            "border_gain_hi_lo_median": med_bd_gain,
            "center_gain_hi_lo_median": med_ct_gain,
            "shadow_parity_min": min_sh_par,
        },
        "violation_count": len(violations),
        "violations": violations,
    }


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


def evaluate_grt5_intradataset_dedup(
    frames,
    *,
    dataset_role="training",
    min_adj_mae_median=DEFAULT_MIN_ADJ_MAE_MEDIAN,
    near_dup_mae=DEFAULT_NEAR_DUP_MAE,
    max_near_dup_ratio=DEFAULT_MAX_NEAR_DUP_RATIO,
    unique8_mae=DEFAULT_UNIQUE8_MAE,
    min_unique8=DEFAULT_MIN_UNIQUE8,
):
    """Measure adj_MAE, near-duplicate ratio, and unique_8 viewpoint clusters to reject static/padded sets."""
    ordered = _order_frames(frames)
    thumbs = []
    for f in ordered:
        th = _load_frame_thumb(f, size=(160, 90))
        if th is not None:
            thumbs.append(th)

    n = len(thumbs)
    if n < 2:
        return {
            "gate": "G-RT5",
            "status": "SKIP" if dataset_role == "sample" else "FAIL",
            "frames_checked": n,
            "violations": [] if dataset_role == "sample" else [{"kind": "too_few_frames", "detail": f"有效帧数仅 {n} 帧"}],
        }

    adj_maes = [float(np.abs(thumbs[i] - thumbs[i - 1]).mean()) for i in range(1, n)]
    adj_med = float(np.median(adj_maes))
    adj_mean = float(np.mean(adj_maes))
    adj_min = float(np.min(adj_maes))
    near_dup_cnt = sum(1 for m in adj_maes if m < near_dup_mae)
    near_dup_ratio = near_dup_cnt / float(len(adj_maes))

    # unique_8: greedy independent viewpoint clustering across up to 8 evenly-spaced frames
    u8_idxs = _sample_indices(n, 8)
    clusters = []
    for i in u8_idxs:
        vec = thumbs[i]
        if all(float(np.abs(vec - c).mean()) >= unique8_mae for c in clusters):
            clusters.append(vec)
    unique_8 = len(clusters)

    violations = []
    if dataset_role != "sample":
        if adj_med < min_adj_mae_median:
            violations.append({
                "kind": "static_or_near_static",
                "adj_mae_median": round(adj_med, 5),
                "threshold": min_adj_mae_median,
                "detail": f"相邻帧 adj_MAE 中位数 {adj_med:.5f} < {min_adj_mae_median}（静止/近静止灌水）",
            })
        if near_dup_ratio > max_near_dup_ratio:
            violations.append({
                "kind": "excessive_near_duplicates",
                "near_dup_ratio": round(near_dup_ratio, 4),
                "threshold": max_near_dup_ratio,
                "detail": f"近重复帧占比 {near_dup_ratio*100:.1f}% > {max_near_dup_ratio*100:.1f}% (MAE<{near_dup_mae})",
            })
        if n >= 8 and unique_8 < min_unique8:
            violations.append({
                "kind": "low_unique8_diversity",
                "unique_8": unique_8,
                "threshold": min_unique8,
                "detail": f"8 格均匀抽样独立视角聚类数 unique_8={unique_8} < {min_unique8}（信息密度过低）",
            })

    return {
        "gate": "G-RT5",
        "status": "PASS" if not violations else "FAIL",
        "dataset_role": dataset_role,
        "frames_checked": n,
        "adj_mae_min": round(adj_min, 5),
        "adj_mae_median": round(adj_med, 5),
        "adj_mae_mean": round(adj_mean, 5),
        "near_dup_ratio": round(near_dup_ratio, 4),
        "unique_8": unique_8,
        "unique_8_sampled": len(u8_idxs),
        "violation_count": len(violations),
        "violations": violations,
    }


# ── G-RT6: Cross-Dataset Deduplication Gate ──

def extract_dataset_signature(frames, dataset_id, *, max_visual_samples=12):
    """Extract compact visual descriptors (16x9 RGB) + 3D camera_pos trajectory for catalog indexing."""
    ordered = _order_frames(frames)
    idxs = _sample_indices(len(ordered), max_visual_samples)
    descriptors = []
    for i in idxs:
        th = _load_frame_thumb(ordered[i], size=(16, 9))
        if th is not None:
            descriptors.append(np.rint(th.reshape(-1) * 255.0).astype(int).tolist())

    cam_positions = []
    for f in ordered:
        cp = f["meta"].get("camera_pos")
        if isinstance(cp, (list, tuple)) and len(cp) == 3 and all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in cp):
            cam_positions.append([round(float(v), 4) for v in cp])

    return {
        "dataset_id": dataset_id,
        "frame_count": len(ordered),
        "descriptor_shape": [9, 16, 3],
        "visual_descriptors": descriptors,
        "camera_positions": cam_positions,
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


def evaluate_grt6_cross_dataset_dedup(
    frames,
    *,
    dataset_id,
    catalog_index_path=None,
    require_catalog_index=False,
    visual_match_mae=DEFAULT_VISUAL_MATCH_MAE,
    max_visual_overlap=DEFAULT_MAX_VISUAL_OVERLAP,
    cam_pos_radius=DEFAULT_CAM_POS_RADIUS,
    max_cam_overlap=DEFAULT_MAX_CAM_OVERLAP,
    hard_cam_overlap=DEFAULT_HARD_CAM_OVERLAP,
):
    """Compare candidate dataset against an existing delivery catalog index (visual + 3D camera_pos overlap)."""
    if not catalog_index_path:
        if require_catalog_index:
            return {
                "gate": "G-RT6",
                "status": "FAIL",
                "violations": [{"kind": "missing_catalog_index", "detail": "强制要求 --catalog-index 但未提供"}],
            }
        return {
            "gate": "G-RT6",
            "status": "SKIP",
            "reason": "catalog_index_not_provided",
            "violations": [],
        }

    cat_p = Path(catalog_index_path)
    if not cat_p.is_file():
        raise AdversarialAuditError(f"catalog index 不存在: {cat_p}")
    cat_doc = json.loads(cat_p.read_text(encoding="utf-8"))
    others = cat_doc.get("datasets") or []

    cand = extract_dataset_signature(frames, dataset_id=dataset_id)
    cand_vis = np.asarray(cand["visual_descriptors"], dtype=np.float32) / 255.0 if cand["visual_descriptors"] else None
    cand_cam = np.asarray(cand["camera_positions"], dtype=np.float64) if cand["camera_positions"] else None

    matches = []
    violations = []

    for other in others:
        oid = str(other.get("dataset_id") or "")
        if oid == dataset_id:
            continue

        vis_overlap = 0.0
        vis_min_mae = None
        if cand_vis is not None and len(cand_vis) > 0 and other.get("visual_descriptors"):
            o_vis = np.asarray(other["visual_descriptors"], dtype=np.float32) / 255.0
            if o_vis.ndim == 2 and o_vis.shape[1] == cand_vis.shape[1]:
                # Pairwise L1 MAE: (N_cand, N_other)
                dists = np.abs(cand_vis[:, None, :] - o_vis[None, :, :]).mean(axis=-1)
                min_per_cand = dists.min(axis=1)
                vis_overlap = float((min_per_cand <= visual_match_mae).mean())
                vis_min_mae = round(float(min_per_cand.min()), 5)

        cam_overlap = None
        cam_min_dist = None
        if cand_cam is not None and len(cand_cam) > 0 and other.get("camera_positions"):
            o_cam = np.asarray(other["camera_positions"], dtype=np.float64)
            if o_cam.ndim == 2 and o_cam.shape[1] == 3:
                cdists = np.linalg.norm(cand_cam[:, None, :] - o_cam[None, :, :], axis=-1)
                cmin = cdists.min(axis=1)
                cam_overlap = float((cmin <= cam_pos_radius).mean())
                cam_min_dist = round(float(cmin.min()), 4)

        hit_reasons = []
        if vis_overlap >= max_visual_overlap:
            hit_reasons.append(f"visual_overlap={vis_overlap:.2f} >= {max_visual_overlap}")
        if cam_overlap is not None:
            if cam_overlap >= hard_cam_overlap:
                hit_reasons.append(f"camera_pos_overlap={cam_overlap:.2f} >= {hard_cam_overlap} (r={cam_pos_radius})")
            elif cam_overlap >= max_cam_overlap and vis_overlap >= 0.25:
                hit_reasons.append(
                    f"camera_pos_overlap={cam_overlap:.2f} >= {max_cam_overlap} & visual_overlap={vis_overlap:.2f} >= 0.25"
                )

        rec = {
            "other_dataset_id": oid,
            "visual_overlap_ratio": round(vis_overlap, 4),
            "visual_min_mae": vis_min_mae,
            "cam_pos_overlap_ratio": round(cam_overlap, 4) if cam_overlap is not None else None,
            "cam_pos_min_dist": cam_min_dist,
        }
        if vis_overlap > 0.10 or (cam_overlap is not None and cam_overlap > 0.15):
            matches.append(rec)
        if hit_reasons:
            violations.append({
                **rec,
                "kind": "cross_dataset_duplicate",
                "reasons": hit_reasons,
                "detail": f"与已有交付集 {oid} 高度重合: {'; '.join(hit_reasons)}",
            })

    matches.sort(key=lambda m: (-m["visual_overlap_ratio"], -(m["cam_pos_overlap_ratio"] or 0.0)))
    return {
        "gate": "G-RT6",
        "status": "PASS" if not violations else "FAIL",
        "compared_datasets": sum(1 for o in others if str(o.get("dataset_id") or "") != dataset_id),
        "top_overlaps": matches[:10],
        "violation_count": len(violations),
        "violations": violations,
    }


def audit_catalog_nxn(
    catalog_index_path,
    *,
    visual_match_mae=DEFAULT_VISUAL_MATCH_MAE,
    max_visual_overlap=DEFAULT_MAX_VISUAL_OVERLAP,
    cam_pos_radius=DEFAULT_CAM_POS_RADIUS,
    max_cam_overlap=DEFAULT_MAX_CAM_OVERLAP,
    hard_cam_overlap=DEFAULT_HARD_CAM_OVERLAP,
):
    """Run full N x N cross-dataset duplicate matrix over a catalog index JSON."""
    cat_p = Path(catalog_index_path)
    if not cat_p.is_file():
        raise AdversarialAuditError(f"catalog index 不存在: {cat_p}")
    cat_doc = json.loads(cat_p.read_text(encoding="utf-8"))
    datasets = cat_doc.get("datasets") or []

    parsed = []
    for ds in datasets:
        vis = np.asarray(ds["visual_descriptors"], dtype=np.float32) / 255.0 if ds.get("visual_descriptors") else None
        cam = np.asarray(ds["camera_positions"], dtype=np.float64) if ds.get("camera_positions") else None
        parsed.append((str(ds.get("dataset_id") or ""), vis, cam))

    duplicate_pairs = []
    n = len(parsed)
    for i in range(n):
        id_a, vis_a, cam_a = parsed[i]
        for j in range(i + 1, n):
            id_b, vis_b, cam_b = parsed[j]
            vis_ov = 0.0
            vis_min_mae = None
            if vis_a is not None and vis_b is not None and len(vis_a) > 0 and len(vis_b) > 0 and vis_a.shape[1] == vis_b.shape[1]:
                dists = np.abs(vis_a[:, None, :] - vis_b[None, :, :]).mean(axis=-1)
                ov_ab = float((dists.min(axis=1) <= visual_match_mae).mean())
                ov_ba = float((dists.min(axis=0) <= visual_match_mae).mean())
                vis_ov = max(ov_ab, ov_ba)
                vis_min_mae = round(float(dists.min()), 5)

            cam_ov = None
            cam_min_dist = None
            if cam_a is not None and cam_b is not None and len(cam_a) > 0 and len(cam_b) > 0:
                cdists = np.linalg.norm(cam_a[:, None, :] - cam_b[None, :, :], axis=-1)
                c_ab = float((cdists.min(axis=1) <= cam_pos_radius).mean())
                c_ba = float((cdists.min(axis=0) <= cam_pos_radius).mean())
                cam_ov = max(c_ab, c_ba)
                cam_min_dist = round(float(cdists.min()), 4)

            reasons = []
            if vis_ov >= max_visual_overlap:
                reasons.append(f"visual_overlap={vis_ov:.2f} >= {max_visual_overlap}")
            if cam_ov is not None:
                if cam_ov >= hard_cam_overlap:
                    reasons.append(f"camera_pos_overlap={cam_ov:.2f} >= {hard_cam_overlap}")
                elif cam_ov >= max_cam_overlap and vis_ov >= 0.25:
                    reasons.append(f"camera_pos_overlap={cam_ov:.2f} >= {max_cam_overlap} & visual_overlap={vis_ov:.2f} >= 0.25")

            if reasons:
                duplicate_pairs.append({
                    "dataset_a": id_a,
                    "dataset_b": id_b,
                    "visual_overlap_ratio": round(vis_ov, 4),
                    "visual_min_mae": vis_min_mae,
                    "cam_pos_overlap_ratio": round(cam_ov, 4) if cam_ov is not None else None,
                    "cam_pos_min_dist": cam_min_dist,
                    "reasons": reasons,
                })

    duplicate_pairs.sort(key=lambda r: (-r["visual_overlap_ratio"], -(r["cam_pos_overlap_ratio"] or 0.0)))
    return {
        "schema": CATALOG_SCHEMA,
        "catalog_index": str(cat_p),
        "datasets_total": n,
        "pairs_compared": n * (n - 1) // 2,
        "duplicate_pair_count": len(duplicate_pairs),
        "verdict": "PASS" if not duplicate_pairs else "FAIL",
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

QWEN_PROMPT_DETAIL = (
    "你是严苛的客户验收对抗红队审图官。假设这张 1440p 原图存在阴影糊化、外缘重影或整体发糊，必须尽力挑刺！\n"
    "这是 1440p tonemapped.png 的 1:1 无缩放 512x512 四联裁片（左上/右上外缘、中心、暗部阴影区），数据集：{dataset_id}。\n"
    "严查阴影低分辨率马赛克/糊化、外缘双影/重影/径向模糊、整体发糊/运动模糊/伪高清，有明显缺陷必判 REJECT！\n"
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


def generate_redteam_collages(frames, out_dir, dataset_id):
    """Generate the 3 zero-trust adversarial collages from final compact PNGs."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    ordered = _order_frames(frames)
    mid = ordered[len(ordered) // 2]
    tiers = mid["meta"].get("tiers") or {}
    hi_tier = _pick_tier_by_pref(tiers, highest=True)
    tier_1440 = _pick_tier_by_pref(tiers, pref_h=1440, highest=True)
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

    # 2. filmstrip.jpg (12 frames, 4x3)
    idxs = _sample_indices(len(ordered), 12)
    strip_tiles = []
    for idx in idxs:
        fr = ordered[idx]
        ft = fr["meta"].get("tiers") or {}
        t_use = strip_tier if strip_tier in ft and "tonemapped" in ft[strip_tier] else _pick_tier_by_pref(ft, highest=False)
        item = (ft.get(t_use) or {}).get("tonemapped") if t_use else None
        if item and str(item.get("file", "")).lower().endswith(".png"):
            _, _, arr = _decode_png_pil(da._read_member_bytes(fr["source"], PurePosixPath(item["file"]).as_posix()))
            im = Image.fromarray(_rgba_over_black_rgb(arr), "RGB")
            strip_tiles.append(_tile_with_label(im, f"#{idx}/{len(ordered)} {fr['name']}", target_w=min(480, im.width)))
    if strip_tiles:
        p2 = out_p / "filmstrip.jpg"
        _compose_collage(strip_tiles, min(4, len(strip_tiles)), f"{dataset_id} | filmstrip ({len(ordered)} frames)").save(
            p2, "JPEG", quality=88
        )
        paths["filmstrip"] = p2

    # 3. detail_crops.jpg (4 x 512x512 1:1 UNSCALED)
    item1440 = (tiers.get(tier_1440) or {}).get("tonemapped") if tier_1440 else None
    if item1440 and str(item1440.get("file", "")).lower().endswith(".png"):
        _, _, arr = _decode_png_pil(da._read_member_bytes(mid["source"], PurePosixPath(item1440["file"]).as_posix()))
        rgb = _rgba_over_black_rgb(arr)
        im = Image.fromarray(rgb, "RGB")
        h, w, _ = rgb.shape
        cs = min(512, h, w)
        cx, cy = (w - cs) // 2, (h - cs) // 2
        sx, sy = _find_shadow_crop_xy(rgb, crop_size=cs)
        crop_tiles = [
            _tile_with_label(im.crop((0, 0, cs, cs)), f"TOP-LEFT EDGE {cs}x{cs} 1:1"),
            _tile_with_label(im.crop((w - cs, 0, w, cs)), f"TOP-RIGHT EDGE {cs}x{cs} 1:1"),
            _tile_with_label(im.crop((cx, cy, cx + cs, cy + cs)), f"CENTER {cs}x{cs} 1:1"),
            _tile_with_label(im.crop((sx, sy, sx + cs, sy + cs)), f"SHADOW/DARK ({sx},{sy}) 1:1"),
        ]
        p3 = out_p / "detail_crops.jpg"
        _compose_collage(crop_tiles, 2, f"{dataset_id} | {mid['name']} ({tier_1440}) | 1:1 UNSCALED").save(
            p3, "JPEG", quality=95, subsampling=0
        )
        paths["detail"] = p3

    return {
        "paths": paths,
        "channels_present": channels_present,
        "n_shown": len(strip_tiles),
        "total_frames": len(ordered),
        "tier_1440": tier_1440,
    }


def _call_qwen_vision(img_path, prompt, *, url, api_key, model, fallback_model=None, timeout_s=120.0, max_retries=4):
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
                verdict = str(parsed.get("verdict") or "").strip().upper()
                if verdict in ("REJECT", "CONDITIONAL", "PASS"):
                    parsed["verdict"] = verdict
                    return {"ok": True, "model": mdl, "data": parsed}
                last_err = f"invalid_verdict:{verdict!r}"
            except urllib.error.HTTPError as exc:
                last_err = f"HTTP {exc.code}"
                if exc.code in (429, 502, 503, 504, 529):
                    time.sleep(min(20.0, (2.0 ** attempt) + random.uniform(0.1, 0.8)))
                    continue
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(min(10.0, 1.0 + attempt))
        return {"ok": False, "model": mdl, "error": last_err}

    res = _try_model(model, max_retries)
    if res["ok"] or not fallback_model:
        return res
    fb = _try_model(fallback_model, 2)
    if fb["ok"]:
        fb["fallback_from"] = res.get("error")
        return fb
    return {"ok": False, "model": f"{model}->{fallback_model}", "error": f"{res.get('error')} | {fb.get('error')}"}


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
    qwen_strict_conditional=False,
    collage_dir=None,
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

    # ── 7B: Optional Vision Red-Team 3-collage audit (strictly CLI/env configured, fail-closed) ──
    qwen_block = {"status": "SKIP", "reason": "qwen_redteam_disabled"}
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
            col = generate_redteam_collages(frames, use_dir, dataset_id)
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
                    ): kind
                    for kind, path in col["paths"].items()
                }
                for fut in concurrent.futures.as_completed(futs):
                    kind = futs[fut]
                    q_results[kind] = fut.result()

            q_failed = []
            for kind, res in sorted(q_results.items()):
                if not res.get("ok"):
                    q_failed.append({"collage": kind, "kind": "qwen_api_error", "detail": str(res.get("error"))})
                else:
                    verdict = res["data"]["verdict"]
                    if verdict == "REJECT" or (qwen_strict_conditional and verdict == "CONDITIONAL"):
                        q_failed.append({
                            "collage": kind,
                            "kind": f"qwen_redteam_{verdict.lower()}",
                            "verdict": verdict,
                            "summary": res["data"].get("summary"),
                            "defects": res["data"].get("defects"),
                            "detail": f"Qwen4 对抗审图 [{kind}] 判 {verdict}: {res['data'].get('summary', '')}",
                        })
            violations.extend(q_failed)
            qwen_block = {
                "status": "PASS" if not q_failed else "FAIL",
                "collages": {k: str(v) for k, v in col["paths"].items()} if collage_dir else list(col["paths"].keys()),
                "results": q_results,
            }
        finally:
            if tmp_cdir is not None:
                shutil.rmtree(tmp_cdir, ignore_errors=True)

    return {
        "gate": "G-RT7",
        "status": "PASS" if not violations else "FAIL",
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


def _check_stereo_cam_delta(meta, *, min_pose_delta=DEFAULT_MIN_STEREO_POSE_DELTA):
    """Verify non-zero left-vs-right camera pose offset on a stereo frame. Returns (ok, detail, info)."""
    cd = meta.get("cam_delta")
    info = {}
    has_left_pose = ("camera_view" in meta) or ("camera_pos" in meta) or ("camera_vp" in meta)

    if isinstance(cd, dict):
        if cd.get("applied") is False:
            return False, "cam_delta.applied=False（右视角外参微扰未生效）", info
        # Check scalar perturbation deltas (dx, dy, dz, yaw_deg, pitch_deg)
        scalars = {}
        for k in ("dx", "dy", "dz", "yaw_deg", "pitch_deg"):
            v = cd.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                scalars[k] = float(v)
        if scalars:
            info["scalars"] = scalars
            max_scalar = max(abs(v) for v in scalars.values())
            if max_scalar <= min_pose_delta:
                return False, f"cam_delta 位移/旋转量全为 0 ({scalars})", info

        # Check perturbed_pos vs camera_pos
        pos_l = meta.get("camera_pos")
        pos_r = cd.get("perturbed_pos")
        if (
            isinstance(pos_l, (list, tuple)) and len(pos_l) == 3
            and isinstance(pos_r, (list, tuple)) and len(pos_r) == 3
        ):
            dist = float(np.linalg.norm(np.asarray(pos_r, dtype=np.float64) - np.asarray(pos_l, dtype=np.float64)))
            info["pos_dist"] = round(dist, 6)
            has_rot = abs(scalars.get("yaw_deg", 0.0)) > min_pose_delta or abs(scalars.get("pitch_deg", 0.0)) > min_pose_delta
            if dist <= min_pose_delta and not has_rot:
                return False, f"cam_delta.perturbed_pos 与 camera_pos 重合 (dist={dist:.6g})", info

        # Check perturbed_view vs camera_view
        v_l = meta.get("camera_view")
        v_r = cd.get("perturbed_view")
        if v_l is not None and v_r is not None:
            diff_v = float(np.max(np.abs(np.asarray(v_r, dtype=np.float64) - np.asarray(v_l, dtype=np.float64))))
            info["view_max_diff"] = round(diff_v, 6)
            if diff_v <= min_pose_delta:
                return False, f"cam_delta.perturbed_view 与 camera_view 完全相同 (max_diff={diff_v:.6g})", info

        # Check perturbed_vp vs camera_vp
        vp_l = meta.get("camera_vp")
        vp_r = cd.get("perturbed_vp")
        if vp_l is not None and vp_r is not None:
            diff_vp = float(np.max(np.abs(np.asarray(vp_r, dtype=np.float64) - np.asarray(vp_l, dtype=np.float64))))
            info["vp_max_diff"] = round(diff_vp, 6)
            if diff_vp <= min_pose_delta:
                return False, f"cam_delta.perturbed_vp 与 camera_vp 完全相同 (max_diff={diff_vp:.6g})", info

        if scalars or "pos_dist" in info or "view_max_diff" in info or "vp_max_diff" in info:
            return True, None, info
        return False, "cam_delta 字典缺少有效偏移量与右眼矩阵字段", info

    # Fallback: right_camera_pos / right_camera_view
    pos_l, pos_r = meta.get("camera_pos"), meta.get("right_camera_pos")
    v_l, v_r = meta.get("camera_view"), meta.get("right_camera_view")
    if pos_l is not None and pos_r is not None:
        dist = float(np.linalg.norm(np.asarray(pos_r, dtype=np.float64) - np.asarray(pos_l, dtype=np.float64)))
        info["pos_dist"] = round(dist, 6)
        if dist <= min_pose_delta:
            return False, f"right_camera_pos 与 camera_pos 重合 (dist={dist:.6g})", info
        return True, None, info
    if v_l is not None and v_r is not None:
        diff_v = float(np.max(np.abs(np.asarray(v_r, dtype=np.float64) - np.asarray(v_l, dtype=np.float64))))
        info["view_max_diff"] = round(diff_v, 6)
        if diff_v <= min_pose_delta:
            return False, f"right_camera_view 与 camera_view 完全相同 (max_diff={diff_v:.6g})", info
        return True, None, info

    if has_left_pose:
        return False, "立体帧缺少 cam_delta / right_camera_* 右眼相机位姿偏移元数据", info
    return True, None, info


def evaluate_grt8_stereo_disparity(
    frames,
    *,
    min_tm_mae=DEFAULT_MIN_STEREO_TM_MAE,
    min_depth_mae=DEFAULT_MIN_STEREO_DEPTH_MAE,
    min_pose_delta=DEFAULT_MIN_STEREO_POSE_DELTA,
):
    """For any dataset containing right_* stereo channels, check EVERY frame & tier for true RGB/depth disparity + cam_delta."""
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
        name = f["name"]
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

        # 1. Camera pose offset check
        pose_ok, pose_err, pose_info = _check_stereo_cam_delta(meta, min_pose_delta=min_pose_delta)
        if not pose_ok:
            violations.append({
                "frame": name,
                "kind": "stereo_invalid_or_zero_cam_delta",
                "pose_info": pose_info,
                "detail": f"{name}: {pose_err}",
            })

        # 2. Every tier: tonemapped vs right_tonemapped, depth vs right_depth
        frame_tm_checked = 0
        for tier in da._sorted_tiers(tiers):
            members = tiers[tier]
            if "tonemapped" in members and "right_tonemapped" in members:
                l_rel = PurePosixPath(members["tonemapped"]["file"]).as_posix()
                r_rel = PurePosixPath(members["right_tonemapped"]["file"]).as_posix()
                if l_rel.lower().endswith(".png") and r_rel.lower().endswith(".png"):
                    _, _, l_raw = _decode_png_pil(da._read_member_bytes(source, l_rel))
                    _, _, r_raw = _decode_png_pil(da._read_member_bytes(source, r_rel))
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
                        tm_mae = float(np.abs(l_rgb - r_rgb).mean() / 255.0)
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

            if "depth" in members and "right_depth" in members:
                ld_rel = PurePosixPath(members["depth"]["file"]).as_posix()
                rd_rel = PurePosixPath(members["right_depth"]["file"]).as_posix()
                if ld_rel.lower().endswith(".exr") and rd_rel.lower().endswith(".exr"):
                    l_d = _read_depth_array(source, ld_rel)
                    r_d = _read_depth_array(source, rd_rel)
                    depth_pairs_checked += 1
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

    return {
        "gate": "G-RT8",
        "status": "PASS" if (tm_pairs_checked > 0 and not violations) else "FAIL",
        "checked_frames": len(ordered),
        "tm_pairs_checked": tm_pairs_checked,
        "depth_pairs_checked": depth_pairs_checked,
        "min_tm_mae_255": round(min_tm_mae_seen * 255.0, 5) if min_tm_mae_seen is not None else None,
        "min_depth_mae": round(min_depth_mae_seen, 8) if min_depth_mae_seen is not None else None,
        "violation_count": len(violations),
        "violations": violations[:50],
    }


# ── Main Orchestrator ──

def run_adversarial_audit(
    inputs,
    *,
    dataset_id=None,
    dataset_role="auto",
    expected_depth_convention=DEFAULT_EXPECTED_DEPTH_CONVENTION,
    allow_declared_standard_z=False,
    extra_json_paths=None,
    catalog_index_path=None,
    require_catalog_index=False,
    qwen_redteam=False,
    qwen_url=DEFAULT_QWEN_URL,
    qwen_model=DEFAULT_QWEN_MODEL,
    qwen_fallback_model=DEFAULT_QWEN_FALLBACK_MODEL,
    qwen_api_key=None,
    qwen_key_file=DEFAULT_QWEN_KEY_FILE,
    qwen_strict_conditional=False,
    collage_dir=None,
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
        "min_adj_mae_median": DEFAULT_MIN_ADJ_MAE_MEDIAN,
        "near_dup_mae": DEFAULT_NEAR_DUP_MAE,
        "max_near_dup_ratio": DEFAULT_MAX_NEAR_DUP_RATIO,
        "unique8_mae": DEFAULT_UNIQUE8_MAE,
        "min_unique8": DEFAULT_MIN_UNIQUE8,
        "visual_match_mae": DEFAULT_VISUAL_MATCH_MAE,
        "max_visual_overlap": DEFAULT_MAX_VISUAL_OVERLAP,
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
        g7 = evaluate_grt7_qwen_and_role(
            frames,
            dataset_id=ds_id,
            inputs=inputs,
            dataset_role=dataset_role,
            min_training_frames=cfg["min_training_frames"],
            qwen_redteam=qwen_redteam,
            qwen_url=qwen_url,
            qwen_model=qwen_model,
            qwen_fallback_model=qwen_fallback_model,
            qwen_api_key=qwen_api_key,
            qwen_key_file=qwen_key_file,
            qwen_strict_conditional=qwen_strict_conditional,
            collage_dir=collage_dir,
        )
        eff_role = g7["role_check"]["effective_role"]

        g1 = evaluate_grt1_png_alpha(frames, max_alpha_black_mae=cfg["max_alpha_black_mae"])
        g2 = evaluate_grt2_depth(
            frames,
            expected_convention=expected_depth_convention,
            allow_declared_standard_z=allow_declared_standard_z,
        )
        g3 = evaluate_grt3_engine_anomalies(frames, inputs=inputs, extra_json_paths=extra_json_paths)
        g4 = evaluate_grt4_local_sharpness(
            frames,
            min_shadow_tm_alb=cfg["min_shadow_tm_alb"],
            min_border_tm_alb=cfg["min_border_tm_alb"],
            min_shadow_gain=cfg["min_shadow_gain"],
            min_border_gain=cfg["min_border_gain"],
            min_shadow_parity=cfg["min_shadow_parity"],
        )
        g5 = evaluate_grt5_intradataset_dedup(
            frames,
            dataset_role=eff_role,
            min_adj_mae_median=cfg["min_adj_mae_median"],
            near_dup_mae=cfg["near_dup_mae"],
            max_near_dup_ratio=cfg["max_near_dup_ratio"],
            unique8_mae=cfg["unique8_mae"],
            min_unique8=cfg["min_unique8"],
        )
        g6 = evaluate_grt6_cross_dataset_dedup(
            frames,
            dataset_id=ds_id,
            catalog_index_path=catalog_index_path,
            require_catalog_index=require_catalog_index,
            visual_match_mae=cfg["visual_match_mae"],
            max_visual_overlap=cfg["max_visual_overlap"],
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
    }
    failed_gates = [name for name, g in gates.items() if g["status"] == "FAIL"]
    elapsed = max(time.monotonic() - t0, 1e-6)

    return {
        "schema": SCHEMA,
        "dataset_id": ds_id,
        "inputs": [str(p) for p in inputs],
        "frames": len(frames),
        "elapsed_s": round(elapsed, 3),
        "verdict": "PASS" if not failed_gates else "FAIL",
        "overall_pass": not failed_gates,
        "failed_gates": failed_gates,
        "gates": gates,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="永久零信任对抗红队门禁（G-RT1..G-RT8：Alpha黑块/Depth方向/引擎异常/1440p阴影边缘/帧内去重/跨集查重/Qwen4视觉对抗与samples标签/立体真视差）"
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
    ap.add_argument("--require-catalog-index", action="store_true", help="强制要求提供 --catalog-index（缺失即 FAIL）")
    ap.add_argument("--build-catalog-index", type=Path, default=None, help="仅构建并保存跨数据集特征索引 JSON，不跑门禁")
    ap.add_argument("--audit-catalog-nxn", type=Path, default=None, help="对已有 catalog index 执行全库 N×N 跨数据集查重矩阵")
    ap.add_argument("--qwen-redteam", action="store_true", help="开启 G-RT7：生成 3 联对抗拼图并调用视觉模型对抗判定")
    ap.add_argument("--qwen-url", default=DEFAULT_QWEN_URL, help="视觉模型 OpenAI 兼容 /chat/completions URL（或设 QWEN_API_URL / VISION_API_URL）")
    ap.add_argument("--qwen-model", default=DEFAULT_QWEN_MODEL, help="视觉主模型名（或设 QWEN_MODEL / VISION_MODEL）")
    ap.add_argument("--qwen-fallback-model", default=DEFAULT_QWEN_FALLBACK_MODEL, help="主模型失败时的备用视觉模型名（或设 QWEN_FALLBACK_MODEL）")
    ap.add_argument("--qwen-key-file", default=DEFAULT_QWEN_KEY_FILE, help="视觉 API Key 文件路径（或设 QWEN_API_KEY / QWEN_API_KEY_FILE）")
    ap.add_argument("--qwen-strict-conditional", action="store_true", help="视觉判定 CONDITIONAL 也视作 FAIL")
    ap.add_argument("--collage-dir", type=Path, default=None, help="保留 3 联对抗拼图的输出目录（默认临时目录用完即删）")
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
        return 0 if rep_nxn["verdict"] == "PASS" else 1

    if not a.inputs:
        ap.error("需要至少一个输入路径（除非指定 --audit-catalog-nxn）")

    if a.build_catalog_index is not None:
        doc = build_catalog_index(a.inputs, out_path=a.build_catalog_index)
        print(f"[adversarial_audit] built catalog index with {len(doc['datasets'])} datasets -> {a.build_catalog_index}")
        return 0

    report = run_adversarial_audit(
        a.inputs,
        dataset_id=a.dataset_id,
        dataset_role=a.dataset_role,
        expected_depth_convention=a.expected_depth_convention,
        allow_declared_standard_z=a.allow_declared_standard_z,
        extra_json_paths=a.replay_json,
        catalog_index_path=a.catalog_index,
        require_catalog_index=a.require_catalog_index,
        qwen_redteam=a.qwen_redteam,
        qwen_url=a.qwen_url,
        qwen_model=a.qwen_model,
        qwen_fallback_model=a.qwen_fallback_model,
        qwen_key_file=a.qwen_key_file,
        qwen_strict_conditional=a.qwen_strict_conditional,
        collage_dir=a.collage_dir,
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
    if report["failed_gates"]:
        print(f"  FAILED_GATES: {', '.join(report['failed_gates'])}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (AdversarialAuditError, da.AuditError, ValueError, OSError) as exc:
        sys.exit(f"adversarial_audit: {exc}")
