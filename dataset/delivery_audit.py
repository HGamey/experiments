#!/usr/bin/env python3
"""delivery_audit.py — 交付前全帧硬质检（多进程并行，支持 compact 目录与 tar）。

四大硬闸（任一 FAIL 即整体 FAIL 并以退出码 1 返回）：
  1. png_channel_blackscreen  PNG 通道与黑屏闸：
     扫描全部 tonemapped.png / ui.png，禁止 RGBA 且 A 恒为 0、禁止全黑或常值废帧，
     核对 alpha_omitted_constant / format / bytes / sha256 元数据一致性。
  2. time_proj_consistency    engine_time_s & camera_proj_params 时间/投影单调一致性闸：
     同段相邻帧 engine_time_s 严格递增（0 倒退、0 停滞、0 异常大跳变）；
     camera_proj_params[0] 符号与 camera_proj[1][1] 100% 一致，且 V/P/VP 满足 SE(3) 代数校验。
  3. camera_reproj_vs_mv      全帧相机重投影 vs MV（+ 可选 OpenCV SIFT/ORB 抽检）闸：
     复用 camera_pose_qc 按 P[1,1]<0（Vulkan NDC）/ P[1,1]>0（OpenGL NDC）逐对核验
     med_err、corr_x、corr_y，同时输出反向 y_flip 作为诊断对照；若安装 cv2，抽帧用 SIFT/ORB
     静态特征匹配交叉核验 MV 与相机重投影。
  4. first_frame_sharpness    首帧 vs 稳态 1440p 锐度闸（防冷 TAA 历史 / 运动模糊）：
     逐段对比 f0/f1/f2 与稳态 f5+ 的最高档 lap_var、tm/albedo 比与高/低档原生清晰度比，
     拦截段首锐度跳水与整段非原生发糊。
"""

import argparse
import base64
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import beauty_batch  # noqa: E402
import camera_pose_qc  # noqa: E402
import mv_dt_qc  # noqa: E402

try:
    import OpenEXR
except ImportError:
    OpenEXR = None

try:
    import cv2
except ImportError:
    cv2 = None


SCHEMA = "hgamey/delivery-audit@1"
PNG_GATE_CHANNELS = ("tonemapped", "ui")
DEFAULT_MIN_RGB_STD = 1.0
DEFAULT_MAX_JUMP_S = mv_dt_qc.ENGINE_TIME_MAX_JUMP_S
DEFAULT_REL_INTERVAL_MULT = mv_dt_qc.ENGINE_TIME_REL_INTERVAL_MULT
DEFAULT_MAX_REPROJ_MED_PX = 0.75
DEFAULT_MAX_REPROJ_REL_ERR = 0.10
DEFAULT_MAX_REPROJ_LARGE_MED_PX = 1.5
DEFAULT_MIN_REPROJ_CORR = 0.85
DEFAULT_SIFT_SAMPLES = 5
DEFAULT_MAX_SIFT_MED_PX = 2.5
DEFAULT_MIN_SIFT_MATCHES = 15
DEFAULT_MIN_FIRST_TM_ALB_RATIO = 0.55
DEFAULT_MIN_FIRST_LAP_RATIO = 0.50
DEFAULT_MIN_FIRST_NATIVE_REL = 0.65
DEFAULT_MIN_ABS_NATIVE_RATIO = 2.0
DEFAULT_MIN_PARITY_RATIO = 0.35
DEFAULT_PARITY_MIN_EDGE_MAE = 0.5
DEFAULT_VISION_CONCURRENCY = 4
DEFAULT_VISION_TIMEOUT_S = 60.0


class AuditError(Exception):
    pass


# ── Input discovery (dir / uncompressed tar / compressed tar) ──

def _read_member_bytes(source, rel_posix):
    kind = source[0]
    if kind == "dir":
        path = Path(source[1]) / PurePosixPath(rel_posix)
        if not path.is_file():
            raise AuditError(f"缺少文件: {path}")
        return path.read_bytes()
    if kind == "tar":
        tar_path, offsets = source[1], source[2]
        entry = offsets.get(rel_posix)
        if entry is None:
            raise AuditError(f"{tar_path}: tar 中缺少成员 {rel_posix}")
        off, size = entry
        with open(tar_path, "rb") as f:
            f.seek(off)
            return f.read(size)
    raise AuditError(f"未知数据源类型: {kind!r}")


def _manifest_lookup(doc):
    """从 dataset-manifest.json 提取按 (job, frame) 或 frame 索引的 segment/job/timing 补充字段。"""
    by_jf = {}
    by_f = {}
    for f in doc.get("frames") or []:
        if not isinstance(f, dict) or "frame" not in f:
            continue
        fno = f.get("frame")
        info = {
            k: f[k]
            for k in ("job", "segment", "scene", "engine_time_s", "engine_dt_s", "interval_ns", "present_ns")
            if k in f
        }
        if f.get("job") is not None:
            by_jf[(str(f["job"]), int(fno))] = info
        by_f.setdefault(int(fno), info)
    return by_jf, by_f


def _merge_manifest_meta(meta, by_jf, by_f):
    if "frame" not in meta:
        return meta
    fno = int(meta["frame"])
    extra = None
    if meta.get("job") is not None:
        extra = by_jf.get((str(meta["job"]), fno))
    if extra is None:
        extra = by_f.get(fno)
    if not extra:
        return meta
    merged = dict(meta)
    for k, v in extra.items():
        if merged.get(k) is None and v is not None:
            merged[k] = v
    return merged


def _discover_from_dir(root, by_jf, by_f):
    root = Path(root)
    if (root / "dataset-manifest.json").is_file():
        m_jf, m_f = _manifest_lookup(json.loads((root / "dataset-manifest.json").read_text(encoding="utf-8")))
        by_jf = {**m_jf, **by_jf}
        by_f = {**m_f, **by_f}
    if root.is_file() and root.name == "frame.json":
        folders = [root.parent]
    elif (root / "frame.json").is_file():
        folders = [root]
    else:
        folders = sorted(p.parent for p in root.rglob("frame.json"))
    frames = []
    for folder in folders:
        meta = json.loads((folder / "frame.json").read_text(encoding="utf-8"))
        meta = _merge_manifest_meta(meta, by_jf, by_f)
        rel_dir = folder.relative_to(root).as_posix() if root.is_dir() and folder != root else folder.resolve().name
        frames.append({
            "name": folder.resolve().name,
            "rel_path": rel_dir,
            "frame": meta.get("frame"),
            "job": meta.get("job"),
            "segment": meta.get("segment"),
            "meta": meta,
            "source": ("dir", str(folder.resolve())),
        })
    return frames


def _discover_from_tar(tar_path, tmp_dirs):
    tar_path = Path(tar_path)
    # Try fast uncompressed random-access tar first; if compressed, extract into a managed temp dir
    try:
        with tarfile.open(tar_path, "r:") as tar:
            members = [m for m in tar.getmembers() if m.isfile()]
            by_name = {PurePosixPath(m.name).as_posix(): m for m in members}
            by_jf, by_f = {}, {}
            for name, m in by_name.items():
                if PurePosixPath(name).name == "dataset-manifest.json":
                    m_jf, m_f = _manifest_lookup(json.load(tar.extractfile(m)))
                    by_jf.update(m_jf)
                    by_f.update(m_f)
            frame_jsons = sorted(n for n in by_name if PurePosixPath(n).name == "frame.json")
            frames = []
            for fj_name in frame_jsons:
                prefix = PurePosixPath(fj_name).parent.as_posix()
                lead = "" if prefix in ("", ".") else f"{prefix}/"
                meta = json.load(tar.extractfile(by_name[fj_name]))
                meta = _merge_manifest_meta(meta, by_jf, by_f)
                offsets = {}
                for members_map in (meta.get("tiers") or {}).values():
                    for item in members_map.values():
                        rel = PurePosixPath(item["file"]).as_posix()
                        m = by_name.get(lead + rel)
                        if m is not None:
                            offsets[rel] = (m.offset_data, m.size)
                fname = PurePosixPath(prefix).name if prefix not in ("", ".") else tar_path.stem
                rel_dir = prefix if prefix not in ("", ".") else fname
                tar_prefix = "" if prefix in ("", ".") else prefix
                frames.append({
                    "name": fname,
                    "rel_path": rel_dir,
                    "tar_prefix": tar_prefix,
                    "frame": meta.get("frame"),
                    "job": meta.get("job"),
                    "segment": meta.get("segment"),
                    "meta": meta,
                    "source": ("tar", str(tar_path.resolve()), offsets),
                })
            return frames
    except tarfile.ReadError:
        td = Path(tempfile.mkdtemp(prefix="delivery_audit_tar_"))
        tmp_dirs.append(td)
        with tarfile.open(tar_path, "r:*") as tar:
            # Safe extraction (prevent path traversal)
            for m in tar.getmembers():
                parts = PurePosixPath(m.name).parts
                if m.name.startswith("/") or ".." in parts:
                    raise AuditError(f"{tar_path}: 非法归档成员路径 {m.name!r}")
            try:
                tar.extractall(td, filter="data")
            except TypeError:
                tar.extractall(td)
        return _discover_from_dir(td, {}, {})


def discover_frames(inputs, tmp_dirs):
    all_frames = []
    for raw in inputs:
        p = Path(raw)
        if not p.exists():
            raise AuditError(f"输入路径不存在: {p}")
        if p.is_file() and p.name != "frame.json" and tarfile.is_tarfile(p):
            found = _discover_from_tar(p, tmp_dirs)
        else:
            found = _discover_from_dir(p, {}, {})
        if not found:
            raise AuditError(f"{p}: 未找到任何包含 frame.json 的 compact 帧目录")
        all_frames.extend(found)
    return all_frames


# ── Helpers for tier selection and image/EXR decoding ──

def _tier_height(tier_key, members):
    for item in members.values():
        sz = item.get("size")
        if isinstance(sz, list) and len(sz) == 2:
            return int(sz[1])
    if "x" in tier_key:
        try:
            return int(tier_key.split("x", 1)[1])
        except ValueError:
            pass
    return 0


def _sorted_tiers(tiers_dict):
    return sorted(tiers_dict.keys(), key=lambda t: (_tier_height(t, tiers_dict[t]), t))


def _read_exr_channels(raw_bytes):
    if OpenEXR is None:
        raise AuditError("读取 .exr 需要安装 OpenEXR (pip install OpenEXR)")
    with tempfile.NamedTemporaryFile(suffix=".exr", delete=False) as tf:
        tf.write(raw_bytes)
        tmp_name = tf.name
    try:
        with OpenEXR.File(tmp_name, separate_channels=True) as f:
            return {k: np.array(c.pixels, dtype=np.float32, copy=True) for k, c in f.channels().items()}
    finally:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass


def _read_exr_from_source(source, rel_posix):
    if source[0] == "dir":
        if OpenEXR is None:
            raise AuditError("读取 .exr 需要安装 OpenEXR (pip install OpenEXR)")
        path = Path(source[1]) / PurePosixPath(rel_posix)
        with OpenEXR.File(str(path), separate_channels=True) as f:
            return {k: np.array(c.pixels, dtype=np.float32, copy=True) for k, c in f.channels().items()}
    return _read_exr_channels(_read_member_bytes(source, rel_posix))


def _decode_png_bytes(raw_bytes):
    with Image.open(io.BytesIO(raw_bytes)) as im:
        mode = im.mode
        arr = np.asarray(im)
    return mode, arr


def _adjacent_parity_metrics(rgb):
    """检测最高档图像的 2× 最近邻放大伪影（如 720p nearest-sampled 到 1440p 时 even-odd≈0、odd-even>0）。

    对水平和垂直方向分别计算偶数→奇数邻像素与奇数→偶数邻像素的平均绝对差，并取
    min(eo, oe) / max(eo, oe)（自动兼容 1px 相位偏移）。真原生高分辨率图的奇偶比接近 1.0；
    2× 最近邻块（即便叠加微弱抖动/噪点）会显著跌破 0.35，避免骗过 3×3 Laplacian 方差检测。
    """
    h, w = rgb.shape[:2]
    h_even = (h // 2) * 2
    w_even = (w // 2) * 2
    if h_even < 4 or w_even < 4:
        return None
    a = rgb[:h_even, :w_even].astype(np.float32)
    h_eo = float(np.abs(a[:, 0::2] - a[:, 1::2]).mean())
    h_oe = float(np.abs(a[:, 1:-1:2] - a[:, 2::2]).mean())
    v_eo = float(np.abs(a[0::2, :] - a[1::2, :]).mean())
    v_oe = float(np.abs(a[1:-1:2, :] - a[2::2, :]).mean())
    h_max = max(h_eo, h_oe)
    v_max = max(v_eo, v_oe)
    h_ratio = (min(h_eo, h_oe) / h_max) if h_max > 1e-6 else 1.0
    v_ratio = (min(v_eo, v_oe) / v_max) if v_max > 1e-6 else 1.0
    return {
        "h_eo": round(h_eo, 4),
        "h_oe": round(h_oe, 4),
        "h_max": round(h_max, 4),
        "h_ratio": round(h_ratio, 4),
        "v_eo": round(v_eo, 4),
        "v_oe": round(v_oe, 4),
        "v_max": round(v_max, 4),
        "v_ratio": round(v_ratio, 4),
    }


# ── Gate 1 & Gate 4 per-frame worker ──

def _audit_single_frame(task):
    frame_rec, cfg = task
    name = frame_rec["name"]
    meta = frame_rec["meta"]
    source = frame_rec["source"]
    tiers = meta.get("tiers") or {}
    verify_sha = cfg["verify_sha256"]
    min_rgb_std = cfg["min_rgb_std"]

    png_checked = 0
    png_violations = []
    rgb_cache = {}  # (tier, channel) -> uint8 (H, W, 3)

    ordered_tiers = _sorted_tiers(tiers)
    lo_tier = ordered_tiers[0] if ordered_tiers else None
    hi_tier = ordered_tiers[-1] if ordered_tiers else None
    need_sharpness_keys = set()
    if hi_tier is not None:
        need_sharpness_keys.add((hi_tier, "tonemapped"))
        need_sharpness_keys.add((hi_tier, "albedo"))
    if lo_tier is not None and lo_tier != hi_tier:
        need_sharpness_keys.add((lo_tier, "tonemapped"))

    for tier, members in tiers.items():
        for channel, item in members.items():
            rel = PurePosixPath(item["file"]).as_posix()
            is_png_gate = channel in PNG_GATE_CHANNELS and rel.lower().endswith(".png")
            has_aoc = "alpha_omitted_constant" in item
            has_sidecar = bool(item.get("alpha_sidecar")) and rel.lower().endswith(".png")
            need_sharp = (tier, channel) in need_sharpness_keys and rel.lower().endswith(".png")
            if not (is_png_gate or has_aoc or has_sidecar or need_sharp):
                continue

            raw_bytes = _read_member_bytes(source, rel)
            if "bytes" in item and len(raw_bytes) != int(item["bytes"]):
                png_violations.append({
                    "frame": name,
                    "tier": tier,
                    "channel": channel,
                    "kind": "size_mismatch",
                    "detail": f"actual={len(raw_bytes)} expected={item['bytes']}",
                })
            if verify_sha:
                if not item.get("sha256"):
                    png_violations.append({
                        "frame": name,
                        "tier": tier,
                        "channel": channel,
                        "kind": "missing_sha256",
                        "detail": f"{rel} 缺少 sha256 摘要（verify_sha256=True 时禁止跳过）",
                    })
                else:
                    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
                    if actual_sha != item["sha256"]:
                        png_violations.append({
                            "frame": name,
                            "tier": tier,
                            "channel": channel,
                            "kind": "sha256_mismatch",
                            "detail": f"actual={actual_sha[:12]} expected={str(item['sha256'])[:12]}",
                        })

            mode, arr = _decode_png_bytes(raw_bytes)

            if is_png_gate or has_aoc or has_sidecar:
                png_checked += 1
                fmt_str = str(item.get("format") or "")
                is_rgba = (arr.ndim == 3 and arr.shape[2] == 4)
                is_rgb = (arr.ndim == 3 and arr.shape[2] == 3)

                # 1a. Forbid RGBA with all-zero alpha on tonemapped / ui
                if is_png_gate and is_rgba and (arr[..., 3] == 0).all():
                    png_violations.append({
                        "frame": name,
                        "tier": tier,
                        "channel": channel,
                        "kind": "rgba_all_zero_alpha",
                        "detail": f"mode={mode} shape={list(arr.shape)} alpha全为0（看图软件黑屏/透明）",
                    })

                # 1b. Forbid all-black or constant-color tonemapped/ui frames
                if is_png_gate and arr.ndim == 3 and arr.shape[2] >= 3:
                    rgb = arr[..., :3]
                    rgb_max = int(rgb.max())
                    rgb_min = int(rgb.min())
                    rgb_std = float(rgb.std())
                    if rgb_max == 0:
                        png_violations.append({
                            "frame": name,
                            "tier": tier,
                            "channel": channel,
                            "kind": "all_black",
                            "detail": "RGB像素全为0",
                        })
                    elif rgb_max == rgb_min or rgb_std < min_rgb_std:
                        png_violations.append({
                            "frame": name,
                            "tier": tier,
                            "channel": channel,
                            "kind": "constant_image",
                            "detail": f"RGB常值/无对比度 (min={rgb_min}, max={rgb_max}, std={rgb_std:.4f} < {min_rgb_std})",
                        })

                # 1c. Metadata consistency: format & alpha_omitted_constant
                if fmt_str == "PNG 8 位 RGB" and not is_rgb:
                    png_violations.append({
                        "frame": name,
                        "tier": tier,
                        "channel": channel,
                        "kind": "format_mode_mismatch",
                        "detail": f"frame.json format={fmt_str!r} 但磁盘 PNG mode={mode} shape={list(arr.shape)}",
                    })
                elif fmt_str == "PNG 8 位 RGBA" and not is_rgba:
                    png_violations.append({
                        "frame": name,
                        "tier": tier,
                        "channel": channel,
                        "kind": "format_mode_mismatch",
                        "detail": f"frame.json format={fmt_str!r} 但磁盘 PNG mode={mode} shape={list(arr.shape)}",
                    })

                if has_aoc:
                    aoc = item.get("alpha_omitted_constant")
                    if aoc not in (0, 255) or isinstance(aoc, bool):
                        png_violations.append({
                            "frame": name,
                            "tier": tier,
                            "channel": channel,
                            "kind": "alpha_omitted_constant_invalid",
                            "detail": f"alpha_omitted_constant={aoc!r} 非法（仅允许 0 或 255）",
                        })
                    elif not is_rgb:
                        png_violations.append({
                            "frame": name,
                            "tier": tier,
                            "channel": channel,
                            "kind": "alpha_omitted_constant_mismatch",
                            "detail": f"声明了 alpha_omitted_constant={aoc} 但 PNG mode={mode} 不是 RGB",
                        })
                    elif aoc == 0 and "alpha 全是 255" in str(item.get("meaning") or ""):
                        png_violations.append({
                            "frame": name,
                            "tier": tier,
                            "channel": channel,
                            "kind": "alpha_omitted_meaning_mismatch",
                            "detail": "alpha_omitted_constant=0 但 meaning 仍声称 alpha 全是 255",
                        })

                if has_sidecar:
                    if not is_rgb:
                        png_violations.append({
                            "frame": name,
                            "tier": tier,
                            "channel": channel,
                            "kind": "alpha_sidecar_parent_not_rgb",
                            "detail": f"声明了 alpha_sidecar={item.get('alpha_sidecar')!r} 但主图 mode={mode} 不是 RGB",
                        })
                    sc_rel = PurePosixPath(str(item["alpha_sidecar"])).as_posix()
                    try:
                        sc_bytes = _read_member_bytes(source, sc_rel)
                        sc_ch_name = item.get("alpha_sidecar_channel") or f"{channel}_alpha"
                        sc_meta = members.get(sc_ch_name) if isinstance(members, dict) else None
                        if verify_sha and isinstance(sc_meta, dict):
                            exp_sc_bytes = sc_meta.get("bytes")
                            exp_sc_sha = sc_meta.get("sha256")
                            if exp_sc_bytes is not None and len(sc_bytes) != int(exp_sc_bytes):
                                png_violations.append({
                                    "frame": name,
                                    "tier": tier,
                                    "channel": sc_ch_name,
                                    "kind": "alpha_sidecar_bytes_mismatch",
                                    "detail": f"sidecar {sc_rel} 实际 {len(sc_bytes)} B 与 manifest {exp_sc_bytes} B 不一致",
                                })
                            if not exp_sc_sha:
                                png_violations.append({
                                    "frame": name,
                                    "tier": tier,
                                    "channel": sc_ch_name,
                                    "kind": "alpha_sidecar_missing_sha256",
                                    "detail": f"sidecar {sc_rel} 缺少 sha256 摘要（verify_sha256=True 时禁止跳过）",
                                })
                            elif hashlib.sha256(sc_bytes).hexdigest() != exp_sc_sha:
                                png_violations.append({
                                    "frame": name,
                                    "tier": tier,
                                    "channel": sc_ch_name,
                                    "kind": "alpha_sidecar_sha256_mismatch",
                                    "detail": f"sidecar {sc_rel} sha256 与 manifest 不一致",
                                })
                        sc_mode, sc_arr = _decode_png_bytes(sc_bytes)
                        if sc_mode != "L" or sc_arr.dtype != np.uint8 or sc_arr.ndim != 2 or sc_arr.shape != arr.shape[:2]:
                            png_violations.append({
                                "frame": name,
                                "tier": tier,
                                "channel": channel,
                                "kind": "alpha_sidecar_shape_mismatch",
                                "detail": f"sidecar {sc_rel} mode={sc_mode} dtype={sc_arr.dtype} shape={list(sc_arr.shape)} 预期 L/uint8/{list(arr.shape[:2])}",
                            })
                    except Exception as exc:
                        png_violations.append({
                            "frame": name,
                            "tier": tier,
                            "channel": channel,
                            "kind": "alpha_sidecar_missing_or_corrupt",
                            "detail": f"sidecar {sc_rel} 读取失败: {exc}",
                        })

            if need_sharp and arr.ndim == 3 and arr.shape[2] >= 3:
                rgb_cache[(tier, channel)] = np.ascontiguousarray(arr[..., :3])

    sharp = {
        "name": name,
        "frame": frame_rec["frame"],
        "job": frame_rec["job"],
        "segment": frame_rec["segment"],
        "hi_tier": hi_tier,
        "lo_tier": lo_tier,
        "hi_height": _tier_height(hi_tier, tiers[hi_tier]) if hi_tier else 0,
        "lo_height": _tier_height(lo_tier, tiers[lo_tier]) if lo_tier else 0,
        "lap_tm_hi": None,
        "lap_alb_hi": None,
        "tm_over_alb": None,
        "hi_over_up_lo": None,
        "tm_hi_parity": None,
    }
    if hi_tier and (hi_tier, "tonemapped") in rgb_cache:
        tm_hi = rgb_cache[(hi_tier, "tonemapped")]
        lap_tm = beauty_batch.lap_var(tm_hi)
        sharp["lap_tm_hi"] = round(lap_tm, 4)
        sharp["tm_hi_parity"] = _adjacent_parity_metrics(tm_hi)
        if (hi_tier, "albedo") in rgb_cache:
            lap_alb = beauty_batch.lap_var(rgb_cache[(hi_tier, "albedo")])
            sharp["lap_alb_hi"] = round(lap_alb, 4)
            if lap_alb > 1e-6:
                sharp["tm_over_alb"] = round(lap_tm / lap_alb, 5)
        if lo_tier and lo_tier != hi_tier and (lo_tier, "tonemapped") in rgb_cache:
            sharp["hi_over_up_lo"] = beauty_batch.native_ratio(tm_hi, rgb_cache[(lo_tier, "tonemapped")])

    return {
        "png_checked": png_checked,
        "png_violations": png_violations,
        "sharp": sharp,
    }


# ── Gate 2: engine_time_s monotonicity & camera_proj_params sign/algebra ──

def _evaluate_gate2_time_proj(frames, *, max_jump_s, rel_interval_mult):
    records = []
    for f in frames:
        m = f["meta"]
        records.append({
            "frame": f["frame"],
            "job": f["job"],
            "segment": f["segment"],
            "engine_time_s": m.get("engine_time_s"),
            "engine_dt_s": m.get("engine_dt_s"),
            "interval_ns": m.get("interval_ns"),
        })
    mono = mv_dt_qc.check_engine_time_monotonicity(
        records, max_jump_s=max_jump_s, rel_interval_mult=rel_interval_mult
    )
    # Also enforce strict increase (delta > 1e-6) within same (segment, job) adjacent frames
    extracted = []
    for rec in records:
        info = mv_dt_qc._extract_frame_timing_fields(rec)
        if isinstance(info["frame"], int) and not isinstance(info["frame"], bool):
            extracted.append(info)
    extracted.sort(key=lambda x: (str(x["segment"] or ""), str(x["job"] or ""), x["frame"]))
    stalls = []
    for prev, cur in zip(extracted, extracted[1:]):
        if cur["segment"] != prev["segment"] or cur["job"] != prev["job"]:
            continue
        if cur["frame"] != prev["frame"] + 1:
            continue
        if prev["engine_time_s"] is None or cur["engine_time_s"] is None:
            continue
        delta = cur["engine_time_s"] - prev["engine_time_s"]
        if -1e-6 <= delta <= 1e-6:
            stalls.append({
                "kind": "non_increasing",
                "prev_frame": prev["frame"],
                "frame": cur["frame"],
                "segment": cur["segment"],
                "job": cur["job"],
                "prev_engine_time_s": round(prev["engine_time_s"], 6),
                "engine_time_s": round(cur["engine_time_s"], 6),
                "delta_engine_time_s": round(delta, 6),
            })

    mono = dict(mono)
    mono["non_increasing"] = len(stalls)
    if stalls:
        mono["anomalies"] = list(mono["anomalies"]) + stalls
        mono["ok"] = False

    proj_checked = 0
    proj_mismatches = []
    algebra_checked = 0
    algebra_failures = []

    for f in frames:
        m = f["meta"]
        name = f["name"]
        has_proj = "camera_proj" in m
        has_view = "camera_view" in m
        has_params = "camera_proj_params" in m

        if has_view and has_proj:
            tiers = m.get("tiers") or {}
            w, h = None, None
            if tiers:
                t0 = _sorted_tiers(tiers)[0]
                first_item = next(iter(tiers[t0].values()))
                if isinstance(first_item.get("size"), list) and len(first_item["size"]) == 2:
                    w, h = int(first_item["size"][0]), int(first_item["size"][1])
            try:
                alg = camera_pose_qc.check_pose_algebra(m, width=w, height=h)
            except Exception as exc:
                alg = {"ok": False, "error": str(exc)}
            algebra_checked += 1
            if not alg.get("ok"):
                algebra_failures.append({"frame": name, "algebra": alg})

        if has_params and has_proj:
            proj_checked += 1
            params = m.get("camera_proj_params")
            proj = m.get("camera_proj")
            try:
                if not (isinstance(params, (list, tuple)) and len(params) >= 1):
                    raise ValueError(f"camera_proj_params 格式非法: {params!r}")
                px = float(params[0])
                P = camera_pose_qc._as_mat4(proj)
                p11 = float(P[1, 1])
                if not math.isfinite(px) or abs(abs(px) - 1.0) > 1e-3:
                    raise ValueError(f"camera_proj_params[0]={px} 非 ±1.0")
                if not math.isfinite(p11) or abs(p11) < 1e-6:
                    raise ValueError(f"camera_proj[1][1]={p11} 接近 0 或非有限")
                if (px < 0.0) != (p11 < 0.0):
                    proj_mismatches.append({
                        "frame": name,
                        "camera_proj_params_0": round(px, 6),
                        "camera_proj_1_1": round(p11, 6),
                        "detail": "camera_proj_params[0] 与 camera_proj[1][1] 符号不一致",
                    })
            except Exception as exc:
                proj_mismatches.append({"frame": name, "detail": str(exc)})

    has_any = mono["checked_pairs"] > 0 or proj_checked > 0 or algebra_checked > 0
    if not has_any:
        status = "SKIP"
    elif mono["ok"] and not proj_mismatches and not algebra_failures:
        status = "PASS"
    else:
        status = "FAIL"

    return {
        "status": status,
        "engine_time_monotonicity": mono,
        "proj_sign_checked": proj_checked,
        "proj_sign_mismatches": proj_mismatches,
        "pose_algebra_checked": algebra_checked,
        "pose_algebra_failures": algebra_failures,
    }


# ── Gate 3: full-frame camera reprojection vs MV (+ optional OpenCV SIFT/ORB) ──

def _sift_orb_crosscheck(
    prev_rgb,
    curr_rgb,
    mv_curr,
    mv_pred,
    dyn_mask,
    depth_curr,
    *,
    min_matches,
    source_channel="tonemapped",
    max_pred_span_px=2.5,
):
    """使用 OpenCV SIFT（无 SIFT 时降级 ORB）在静态平滑不透明像素上交叉核验 MV 与相机重投影。

    采用双向 Lowe 比率互检（剔除大位移重复纹理单向误匹配）、动态掩码形态学膨胀
    （剔除动态角色轮廓）以及连续重投影光流 5×5 跳变过滤（剔除前景/背景深度边缘骑跨点）。
    """
    if cv2 is None:
        return {"status": "SKIP", "reason": "cv2_not_installed", "source_channel": source_channel}
    g_prev = cv2.cvtColor(prev_rgb, cv2.COLOR_RGB2GRAY)
    g_curr = cv2.cvtColor(curr_rgb, cv2.COLOR_RGB2GRAY)
    if hasattr(cv2, "SIFT_create"):
        det = cv2.SIFT_create(nfeatures=3000)
        norm = cv2.NORM_L2
        method = "SIFT"
    else:
        det = cv2.ORB_create(nfeatures=3000)
        norm = cv2.NORM_HAMMING
        method = "ORB"
    kp_p, des_p = det.detectAndCompute(g_prev, None)
    kp_c, des_c = det.detectAndCompute(g_curr, None)
    if des_p is None or des_c is None or len(kp_p) < min_matches or len(kp_c) < min_matches:
        return {
            "status": "SKIP",
            "method": method,
            "source_channel": source_channel,
            "reason": "too_few_keypoints",
        }

    bf = cv2.BFMatcher(norm)
    fwd_matches = bf.knnMatch(des_c, des_p, k=2)
    rev_matches = bf.knnMatch(des_p, des_c, k=2)
    rev_best = {}
    for pair in rev_matches:
        if len(pair) >= 2 and pair[0].distance < 0.75 * pair[1].distance:
            rev_best[pair[0].queryIdx] = pair[0].trainIdx

    H, W = depth_curr.shape
    dyn_dil = cv2.dilate(dyn_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    k5 = np.ones((5, 5), np.uint8)
    pred_f32 = np.ascontiguousarray(mv_pred, dtype=np.float32)
    px_span = cv2.dilate(pred_f32[..., 0], k5) - cv2.erode(pred_f32[..., 0], k5)
    py_span = cv2.dilate(pred_f32[..., 1], k5) - cv2.erode(pred_f32[..., 1], k5)
    pred_span5 = np.hypot(px_span, py_span)

    obs_flows = []
    mv_flows = []
    pred_flows = []
    for pair in fwd_matches:
        if len(pair) < 2:
            continue
        m1, m2 = pair[0], pair[1]
        if m1.distance >= 0.75 * m2.distance:
            continue
        qi, ti = m1.queryIdx, m1.trainIdx
        if rev_best.get(ti) != qi:
            continue
        uc, vc = kp_c[qi].pt
        up, vp = kp_p[ti].pt
        ix, iy = int(round(uc)), int(round(vc))
        if not (4 <= ix < W - 4 and 4 <= iy < H - 4):
            continue
        if dyn_dil[iy, ix] or depth_curr[iy, ix] <= 1e-4 or depth_curr[iy, ix] >= 0.9999:
            continue
        if not math.isfinite(float(pred_span5[iy, ix])) or float(pred_span5[iy, ix]) >= max_pred_span_px:
            continue
        obs_flows.append((uc - up, vc - vp))
        mv_flows.append((float(mv_curr[iy, ix, 0]), float(mv_curr[iy, ix, 1])))
        pred_flows.append((float(mv_pred[iy, ix, 0]), float(mv_pred[iy, ix, 1])))

    if len(obs_flows) < min_matches:
        return {
            "status": "SKIP",
            "method": method,
            "source_channel": source_channel,
            "n_matches": len(obs_flows),
            "reason": "too_few_static_matches",
        }

    obs = np.asarray(obs_flows, dtype=np.float64)
    mv_a = np.asarray(mv_flows, dtype=np.float64)
    pr_a = np.asarray(pred_flows, dtype=np.float64)
    err_mv = np.hypot(obs[:, 0] - mv_a[:, 0], obs[:, 1] - mv_a[:, 1])
    err_pr = np.hypot(obs[:, 0] - pr_a[:, 0], obs[:, 1] - pr_a[:, 1])
    return {
        "status": "OK",
        "method": method,
        "source_channel": source_channel,
        "n_matches": len(obs_flows),
        "sift_vs_mv_med_px": round(float(np.median(err_mv)), 4),
        "sift_vs_reproj_med_px": round(float(np.median(err_pr)), 4),
    }


def _evaluate_reproj_pair_worker(task):
    prev_rec, curr_rec, tier, run_sift, cfg = task
    pm, cm = prev_rec["meta"], curr_rec["meta"]
    ct = cm["tiers"][tier]
    d_ch = _read_exr_from_source(curr_rec["source"], PurePosixPath(ct["depth"]["file"]).as_posix())
    depth_curr = d_ch["Y"] if "Y" in d_ch else next(iter(d_ch.values()))
    mv_meta = ct["motion_vectors"]
    raw_mv_fmt = ((mv_meta.get("raw") or {}).get("format") or "")
    mv_meaning = mv_meta.get("meaning") or ""
    ue5_dynamic_only_mv = raw_mv_fmt.startswith("R16G16_UNORM") or ("SceneVelocity" in mv_meaning)
    mv_ch = _read_exr_from_source(curr_rec["source"], PurePosixPath(mv_meta["file"]).as_posix())
    mv_curr = np.dstack([mv_ch["R"], mv_ch["G"]]).astype(np.float32)
    if "B" in mv_ch:
        dyn_mask = mv_ch["B"] >= 0.5
    else:
        dyn_mask = np.zeros(depth_curr.shape, dtype=bool)

    V_curr = camera_pose_qc._as_mat4(cm["camera_view"])
    P_curr = camera_pose_qc._as_mat4(cm["camera_proj"])
    V_prev = camera_pose_qc._as_mat4(pm["camera_view"])
    P_prev = camera_pose_qc._as_mat4(pm["camera_proj"])
    border = min(16, max(1, min(depth_curr.shape) // 8))
    ev = camera_pose_qc.evaluate_pair(
        depth_curr,
        mv_curr,
        dyn_mask,
        V_curr,
        P_curr,
        V_prev,
        P_prev,
        zbuffer_params=cm.get("camera_zbuffer_params"),
        border=border,
    )
    arrays = ev.pop("_arrays", None)

    reasons = []
    if ue5_dynamic_only_mv:
        # UE5 SceneVelocity (R16G16_UNORM) writes (0,0) sentinel on static background pixels by engine design;
        # verify finite depth+camera static reprojection coverage and (when cv2 is available) SIFT vs reprojection.
        ev["mv_mode"] = "ue5_dynamic_only"
        if ev.get("n_static_px", 0) < 50:
            reasons.append(ev.get("reason", "reproj_eval_failed"))
    else:
        if not ev.get("ok"):
            med = ev.get("err_med_px")
            rel = ev.get("rel_err")
            if med is None:
                reasons.append(ev.get("reason", "reproj_eval_failed"))
            else:
                ok_custom = (med < cfg["max_reproj_med_px"]) or (
                    rel is not None and rel < cfg["max_reproj_rel_err"] and med < cfg["max_reproj_large_med_px"]
                )
                if not ok_custom:
                    reasons.append(f"err_med_px={med} rel_err={rel}")
        else:
            med = ev.get("err_med_px")
            rel = ev.get("rel_err")
            ok_custom = (med < cfg["max_reproj_med_px"]) or (
                rel is not None and rel < cfg["max_reproj_rel_err"] and med < cfg["max_reproj_large_med_px"]
            )
            if not ok_custom:
                reasons.append(f"err_med_px={med} rel_err={rel}")

        # Check axis correlation when there is real pixel flow variance on that axis
        if arrays is not None:
            mv_c, mv_p, _, smask = arrays
            if float(np.std(mv_c[smask, 0])) > 0.5 and ev.get("corr_x") is not None:
                if ev["corr_x"] < cfg["min_reproj_corr"]:
                    reasons.append(f"corr_x={ev['corr_x']} < {cfg['min_reproj_corr']}")
            if float(np.std(mv_c[smask, 1])) > 0.5 and ev.get("corr_y") is not None:
                if ev["corr_y"] < cfg["min_reproj_corr"]:
                    reasons.append(f"corr_y={ev['corr_y']} < {cfg['min_reproj_corr']}")

        alt_med = ev.get("alt_y_flip_err_med_px")
        med_err = ev.get("err_med_px")
        if alt_med is not None and med_err is not None and med_err > 1.0 and alt_med < 0.5 * med_err:
            reasons.append(f"ndc_y_flip_suspected(canonical={med_err}, alt={alt_med})")

    sift_res = None
    if run_sift and arrays is not None:
        pt = (pm.get("tiers") or {}).get(tier) or {}
        # 优先采用不透明 G-buffer albedo（与 depth/motion_vectors 共享同一不透明表面，避免
        # 前向半透明物体/发光特效/雾气未写深度导致的大视差 SIFT 误报）；无 albedo 时回退 tonemapped。
        sift_ch = None
        for cand_ch in ("albedo", "tonemapped"):
            p_item = pt.get(cand_ch)
            c_item = ct.get(cand_ch)
            if (
                isinstance(p_item, dict) and isinstance(c_item, dict)
                and str(p_item.get("file", "")).lower().endswith(".png")
                and str(c_item.get("file", "")).lower().endswith(".png")
            ):
                sift_ch = cand_ch
                break
        if sift_ch is not None:
            _, prev_arr = _decode_png_bytes(_read_member_bytes(prev_rec["source"], PurePosixPath(pt[sift_ch]["file"]).as_posix()))
            _, curr_arr = _decode_png_bytes(_read_member_bytes(curr_rec["source"], PurePosixPath(ct[sift_ch]["file"]).as_posix()))
            sift_res = _sift_orb_crosscheck(
                np.ascontiguousarray(prev_arr[..., :3]),
                np.ascontiguousarray(curr_arr[..., :3]),
                arrays[0],
                arrays[1],
                dyn_mask,
                depth_curr,
                min_matches=cfg["min_sift_matches"],
                source_channel=sift_ch,
            )
            if sift_res.get("status") == "OK":
                if not ue5_dynamic_only_mv and sift_res["sift_vs_mv_med_px"] > cfg["max_sift_med_px"]:
                    reasons.append(f"sift_vs_mv_med_px={sift_res['sift_vs_mv_med_px']} > {cfg['max_sift_med_px']}")
                if sift_res["sift_vs_reproj_med_px"] > cfg["max_sift_med_px"]:
                    reasons.append(f"sift_vs_reproj_med_px={sift_res['sift_vs_reproj_med_px']} > {cfg['max_sift_med_px']}")

    ev["frame_prev"] = prev_rec["frame"]
    ev["frame_curr"] = curr_rec["frame"]
    ev["segment"] = curr_rec["segment"]
    ev["job"] = curr_rec["job"]
    ev["tier"] = tier
    ev["ok"] = (len(reasons) == 0)
    if reasons:
        ev["fail_reasons"] = reasons
    if sift_res is not None:
        ev["sift_check"] = sift_res
    return ev


def _evaluate_gate3_camera_mv(frames, *, tier_override, workers, cfg):
    eligible = [
        f for f in frames
        if isinstance(f.get("frame"), int) and not isinstance(f.get("frame"), bool)
        and "camera_view" in f["meta"] and "camera_proj" in f["meta"]
    ]
    eligible.sort(key=lambda f: (str(f.get("segment") or ""), str(f.get("job") or ""), f["frame"]))
    pairs = []
    for prev, cur in zip(eligible, eligible[1:]):
        if cur["segment"] != prev["segment"] or cur["job"] != prev["job"]:
            continue
        if cur["frame"] != prev["frame"] + 1:
            continue
        ctiers = cur["meta"].get("tiers") or {}
        if tier_override:
            if tier_override not in ctiers:
                continue
            tier = tier_override
        else:
            cand = [t for t in _sorted_tiers(ctiers) if "depth" in ctiers[t] and "motion_vectors" in ctiers[t]]
            if not cand:
                continue
            tier = cand[0]
        if "depth" not in ctiers[tier] or "motion_vectors" not in ctiers[tier]:
            continue
        pairs.append((prev, cur, tier))

    if not pairs:
        return {
            "status": "SKIP",
            "reason": "no_adjacent_camera_mv_pairs",
            "pairs_evaluated": 0,
            "pairs_failed": 0,
            "sift_available": cv2 is not None,
        }

    # Evenly pick up to cfg["sift_samples"] indices for optional SIFT/ORB cross-check
    sift_indices = set()
    n_sift = cfg["sift_samples"] if cv2 is not None else 0
    if n_sift > 0 and len(pairs) > 0:
        step = max(1, len(pairs) // min(n_sift, len(pairs)))
        sift_indices = set(range(0, len(pairs), step)[:n_sift])

    tasks = [(p, c, t, idx in sift_indices, cfg) for idx, (p, c, t) in enumerate(pairs)]
    n_workers = min(workers, len(tasks))
    if n_workers <= 1:
        results = [_evaluate_reproj_pair_worker(t) for t in tasks]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_evaluate_reproj_pair_worker, t) for t in tasks]
            try:
                for fut in as_completed(futs):
                    results.append(fut.result())
            finally:
                pool.shutdown(cancel_futures=True)
    results.sort(key=lambda r: (str(r.get("segment") or ""), str(r.get("job") or ""), r["frame_curr"]))

    failed = [r for r in results if not r["ok"]]
    med_errs = [r["err_med_px"] for r in results if r.get("err_med_px") is not None]
    alt_errs = [r["alt_y_flip_err_med_px"] for r in results if r.get("alt_y_flip_err_med_px") is not None]
    rxs = [r["corr_x"] for r in results if r.get("corr_x") is not None]
    rys = [r["corr_y"] for r in results if r.get("corr_y") is not None]
    sift_runs = [r["sift_check"] for r in results if "sift_check" in r]
    fail_frac = len(failed) / len(results)
    passed = fail_frac <= cfg["max_reproj_fail_frac"]

    return {
        "status": "PASS" if passed else "FAIL",
        "pairs_evaluated": len(results),
        "pairs_passed": len(results) - len(failed),
        "pairs_failed": len(failed),
        "fail_frac": round(fail_frac, 5),
        "err_med_px_median": round(float(np.median(med_errs)), 4) if med_errs else None,
        "err_med_px_max": round(float(np.max(med_errs)), 4) if med_errs else None,
        "alt_y_flip_err_med_px_median": round(float(np.median(alt_errs)), 4) if alt_errs else None,
        "corr_x_min": round(float(np.min(rxs)), 6) if rxs else None,
        "corr_y_min": round(float(np.min(rys)), 6) if rys else None,
        "sift_available": cv2 is not None,
        "sift_checks": sift_runs,
        "failed_pairs": failed[:20],
    }


# ── Gate 4: first-3 frames vs steady-state (f5+) 1440p sharpness ──

def _evaluate_gate4_sharpness(sharp_rows, cfg):
    valid_rows = [r for r in sharp_rows if r.get("lap_tm_hi") is not None]
    if not valid_rows:
        return {"status": "SKIP", "reason": "no_tonemapped_frames", "segments": [], "violations": []}

    groups = {}
    for idx, r in enumerate(valid_rows):
        key = (str(r.get("segment") or "default"), str(r.get("job") or ""))
        order_key = r["frame"] if isinstance(r.get("frame"), int) and not isinstance(r.get("frame"), bool) else idx
        groups.setdefault(key, []).append((order_key, r))

    seg_reports = []
    violations = []
    for (seg, job), items in sorted(groups.items()):
        items.sort(key=lambda x: x[0])
        rows = [r for _, r in items]
        seg_rep = {
            "segment": seg,
            "job": job,
            "frames": len(rows),
            "hi_tier": rows[0]["hi_tier"],
            "lo_tier": rows[0]["lo_tier"],
            "first3": [],
            "steady_summary": None,
            "status": "PASS",
        }

        # Check absolute native sharpness floor on multi-tier (>=2x height ratio)
        if rows[0]["lo_height"] > 0 and rows[0]["hi_height"] / rows[0]["lo_height"] >= 2.0:
            nat_vals = [r["hi_over_up_lo"] for r in rows if r["hi_over_up_lo"] is not None]
            if nat_vals:
                nat_med = float(np.median(nat_vals))
                seg_rep["native_ratio_median"] = round(nat_med, 3)
                if nat_med < cfg["min_abs_native_ratio"]:
                    seg_rep["status"] = "FAIL"
                    violations.append({
                        "segment": seg,
                        "job": job,
                        "kind": "whole_segment_low_native_sharpness",
                        "native_ratio_median": round(nat_med, 3),
                        "threshold": cfg["min_abs_native_ratio"],
                    })

        # Check adjacent-pixel even/odd parity on highest-tier tonemapped (catches 2x nearest-neighbor upscaling
        # that fools 3x3 Laplacian variance with step edges where even-odd ~= 0 and odd-even > 0)
        parity_rows = [r for r in rows if r.get("tm_hi_parity") is not None]
        if parity_rows:
            h_ratios = [r["tm_hi_parity"]["h_ratio"] for r in parity_rows]
            v_ratios = [r["tm_hi_parity"]["v_ratio"] for r in parity_rows]
            seg_rep["parity_h_ratio_min"] = round(float(min(h_ratios)), 4)
            seg_rep["parity_v_ratio_min"] = round(float(min(v_ratios)), 4)
            min_pr = cfg["min_parity_ratio"]
            min_edge = cfg["parity_min_edge_mae"]
            for r in parity_rows:
                pm = r["tm_hi_parity"]
                bad_h = pm["h_max"] >= min_edge and pm["h_ratio"] < min_pr
                bad_v = pm["v_max"] >= min_edge and pm["v_ratio"] < min_pr
                if bad_h or bad_v:
                    seg_rep["status"] = "FAIL"
                    violations.append({
                        "segment": seg,
                        "job": job,
                        "kind": "nearest_neighbor_upscale",
                        "frame": r["frame"],
                        "name": r["name"],
                        "hi_tier": r["hi_tier"],
                        "parity": pm,
                        "threshold": min_pr,
                    })

        if len(rows) >= 6:
            steady = rows[5:]
            st_laps = [r["lap_tm_hi"] for r in steady if r["lap_tm_hi"] is not None]
            st_tm_alb = [r["tm_over_alb"] for r in steady if r["tm_over_alb"] is not None]
            st_nat = [r["hi_over_up_lo"] for r in steady if r["hi_over_up_lo"] is not None]

            med_lap = float(np.median(st_laps)) if st_laps else 0.0
            med_tm_alb = float(np.median(st_tm_alb)) if st_tm_alb else None
            med_nat = float(np.median(st_nat)) if st_nat else None
            seg_rep["steady_summary"] = {
                "count": len(steady),
                "lap_tm_median": round(med_lap, 4),
                "tm_over_alb_median": round(med_tm_alb, 5) if med_tm_alb is not None else None,
                "hi_over_up_lo_median": round(med_nat, 3) if med_nat is not None else None,
            }

            for k in range(3):
                r = rows[k]
                lap_ratio = (r["lap_tm_hi"] / med_lap) if med_lap > 1e-6 else None
                tm_alb_ratio = (
                    (r["tm_over_alb"] / med_tm_alb)
                    if (r["tm_over_alb"] is not None and med_tm_alb is not None and med_tm_alb > 1e-6)
                    else None
                )
                nat_rel = (
                    (r["hi_over_up_lo"] / med_nat)
                    if (r["hi_over_up_lo"] is not None and med_nat is not None and med_nat > 1e-6)
                    else None
                )
                f_info = {
                    "index": k,
                    "frame": r["frame"],
                    "name": r["name"],
                    "lap_tm_hi": r["lap_tm_hi"],
                    "tm_over_alb": r["tm_over_alb"],
                    "hi_over_up_lo": r["hi_over_up_lo"],
                    "lap_ratio_vs_steady": round(lap_ratio, 4) if lap_ratio is not None else None,
                    "tm_alb_ratio_vs_steady": round(tm_alb_ratio, 4) if tm_alb_ratio is not None else None,
                    "native_ratio_vs_steady": round(nat_rel, 4) if nat_rel is not None else None,
                }
                seg_rep["first3"].append(f_info)

                reasons = []
                if tm_alb_ratio is not None:
                    if tm_alb_ratio < cfg["min_first_tm_alb_ratio"]:
                        reasons.append(f"tm_alb_ratio={tm_alb_ratio:.3f} < {cfg['min_first_tm_alb_ratio']}")
                    if lap_ratio is not None and nat_rel is not None:
                        if lap_ratio < cfg["min_first_lap_ratio"] and nat_rel < cfg["min_first_native_rel"]:
                            reasons.append(
                                f"lap_ratio={lap_ratio:.3f}<{cfg['min_first_lap_ratio']} & native_rel={nat_rel:.3f}<{cfg['min_first_native_rel']}"
                            )
                else:
                    if lap_ratio is not None:
                        if nat_rel is not None:
                            if (lap_ratio < cfg["min_first_lap_ratio"] and nat_rel < cfg["min_first_native_rel"]) or lap_ratio < 0.35:
                                reasons.append(f"lap_ratio={lap_ratio:.3f}, native_rel={nat_rel:.3f}")
                        elif lap_ratio < cfg["min_first_lap_ratio"]:
                            reasons.append(f"lap_ratio={lap_ratio:.3f} < {cfg['min_first_lap_ratio']}")

                if reasons:
                    seg_rep["status"] = "FAIL"
                    violations.append({
                        "segment": seg,
                        "job": job,
                        "kind": "cold_start_blur",
                        "index": k,
                        "frame": r["frame"],
                        "name": r["name"],
                        "reasons": reasons,
                        **f_info,
                    })
        else:
            seg_rep["steady_note"] = f"segment_len={len(rows)} < 6 (cold-start comparison skipped)"

        seg_reports.append(seg_rep)

    return {
        "status": "FAIL" if violations else "PASS",
        "segments_checked": len(seg_reports),
        "violations": violations,
        "segments": seg_reports,
    }


# ── Optional Gate 5: concurrent OpenAI-compatible VLM visual spot-check ──

VISION_PROMPT = (
    "You are auditing a 3D game rendering dataset frame (image 1: full frame, image 2: 1:1 center crop of highest resolution). "
    "Check strictly for four defects: "
    "(1) ui_leak: visible HUD/UI/minimap/UID/text overlay/watermark in a clean scene render; "
    "(2) black_or_corrupt: black screen, corrupted tiles, rainbow artifacts, or NaN blocks; "
    "(3) severe_blur_or_ghosting: unmistakable cold-TAA smear, heavy motion blur, or severe upscaling blur in the 1:1 crop; "
    "(4) popup_or_glitch: modal dialog, security warning popup, loading overlay, or severe clipping glitch. "
    'Respond with ONLY valid JSON: {"pass": bool, "ui_leak": bool, "black_or_corrupt": bool, '
    '"severe_blur_or_ghosting": bool, "popup_or_glitch": bool, "reason": "short summary"}.'
)


def _encode_jpeg_b64(img_pil, quality=88):
    buf = io.BytesIO()
    img_pil.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_object(text):
    text = (text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2:
            text = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    lo, hi = text.find("{"), text.rfind("}")
    if lo != -1 and hi > lo:
        obj = json.loads(text[lo : hi + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"无法解析视觉模型返回的 JSON: {text[:200]!r}")


def _sample_segment_indices(n, k):
    if n <= 0 or k <= 0:
        return []
    if n <= k:
        return list(range(n))
    if k == 1:
        return [0]
    # Evenly spaced endpoints ALWAYS guarantee both first (0) and tail (n - 1) frames are included
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})


def _as_bool(val, *, default=False):
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no"):
            return False
    return default


def _call_vision_once(sample_item, *, base_url, api_key, model, timeout_s):
    frame_rec, tier = sample_item
    rel = PurePosixPath(frame_rec["meta"]["tiers"][tier]["tonemapped"]["file"]).as_posix()
    _, arr = _decode_png_bytes(_read_member_bytes(frame_rec["source"], rel))
    rgb = np.ascontiguousarray(arr[..., :3])
    full_im = Image.fromarray(rgb, "RGB")
    w, h = full_im.size
    if w > 768:
        nh = max(1, int(round(h * 768.0 / w)))
        overview = full_im.resize((768, nh), Image.LANCZOS)
    else:
        overview = full_im
    crop_s = min(512, w, h)
    x0, y0 = (w - crop_s) // 2, (h - crop_s) // 2
    crop = full_im.crop((x0, y0, x0 + crop_s, y0 + crop_s))

    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VISION_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_encode_jpeg_b64(overview)}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_encode_jpeg_b64(crop)}"}},
                ],
            }
        ],
    }
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw_resp = json.loads(resp.read().decode("utf-8"))
    content = raw_resp["choices"][0]["message"]["content"]
    verdict = _extract_json_object(content)
    required_bool_keys = ("pass", "ui_leak", "black_or_corrupt", "severe_blur_or_ghosting", "popup_or_glitch")
    bad_keys = [k for k in required_bool_keys if k not in verdict or not isinstance(verdict[k], bool)]
    if bad_keys:
        raise ValueError(f"视觉模型返回缺少或非布尔必填字段: {bad_keys}")
    ok = verdict["pass"] and not any(
        verdict[flag]
        for flag in ("ui_leak", "black_or_corrupt", "severe_blur_or_ghosting", "popup_or_glitch")
    )
    return {
        "frame": frame_rec["frame"],
        "name": frame_rec["name"],
        "segment": frame_rec["segment"],
        "tier": tier,
        "ok": ok,
        "verdict": verdict,
    }


def _evaluate_gate5_vision(frames, *, vision_sample, base_url, api_key, model, concurrency, timeout_s):
    if vision_sample <= 0:
        return {"status": "SKIP", "reason": "vision_sample=0", "checked": 0}
    if not base_url:
        raise AuditError("--vision-sample > 0 需要配置 --vision-base-url 或环境变量 VISION_API_BASE_URL / OPENAI_BASE_URL")

    groups = {}
    for idx, f in enumerate(frames):
        tiers = f["meta"].get("tiers") or {}
        cand = [t for t in _sorted_tiers(tiers) if "tonemapped" in tiers[t] and str(tiers[t]["tonemapped"].get("file", "")).lower().endswith(".png")]
        if not cand:
            continue
        key = (str(f.get("segment") or "default"), str(f.get("job") or ""))
        order_key = f["frame"] if isinstance(f.get("frame"), int) and not isinstance(f.get("frame"), bool) else idx
        groups.setdefault(key, []).append((order_key, f, cand[-1]))

    samples = []
    for key in sorted(groups):
        items = sorted(groups[key], key=lambda x: x[0])
        for sidx in _sample_segment_indices(len(items), vision_sample):
            _, f, hi_tier = items[sidx]
            samples.append((f, hi_tier))

    if not samples:
        return {"status": "SKIP", "reason": "no_tonemapped_pngs_for_vision", "checked": 0}

    conc = max(1, min(16, int(concurrency), len(samples)))
    results = []
    errors = []
    with ThreadPoolExecutor(max_workers=conc) as pool:
        futs = {
            pool.submit(
                _call_vision_once,
                item,
                base_url=base_url,
                api_key=api_key,
                model=model,
                timeout_s=timeout_s,
            ): item
            for item in samples
        }
        for fut in as_completed(futs):
            item = futs[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                errors.append({"name": item[0]["name"], "frame": item[0]["frame"], "error": str(exc)})

    results.sort(key=lambda r: (str(r.get("segment") or ""), str(r.get("name") or "")))
    failed = [r for r in results if not r["ok"]]
    return {
        "status": "PASS" if (not failed and not errors) else "FAIL",
        "checked": len(results),
        "failed_count": len(failed),
        "error_count": len(errors),
        "failed_samples": failed,
        "errors": errors,
        "samples": results,
    }


# ── Main orchestrator ──

def run_audit(
    inputs,
    *,
    workers=None,
    tier=None,
    verify_sha256=True,
    vision_sample=0,
    vision_base_url=None,
    vision_api_key=None,
    vision_model=None,
    vision_concurrency=DEFAULT_VISION_CONCURRENCY,
    adversarial=False,
    adversarial_kwargs=None,
    cfg_overrides=None,
):
    t0 = time.monotonic()
    cpu_cnt = os.cpu_count() or 1
    workers = int(workers) if workers is not None else min(64, cpu_cnt)
    if workers < 1:
        raise AuditError(f"--workers 必须 >= 1，收到 {workers}")

    cfg = {
        "verify_sha256": bool(verify_sha256),
        "min_rgb_std": DEFAULT_MIN_RGB_STD,
        "max_jump_s": DEFAULT_MAX_JUMP_S,
        "rel_interval_mult": DEFAULT_REL_INTERVAL_MULT,
        "max_reproj_med_px": DEFAULT_MAX_REPROJ_MED_PX,
        "max_reproj_rel_err": DEFAULT_MAX_REPROJ_REL_ERR,
        "max_reproj_large_med_px": DEFAULT_MAX_REPROJ_LARGE_MED_PX,
        "min_reproj_corr": DEFAULT_MIN_REPROJ_CORR,
        "max_reproj_fail_frac": 0.0,
        "sift_samples": DEFAULT_SIFT_SAMPLES,
        "max_sift_med_px": DEFAULT_MAX_SIFT_MED_PX,
        "min_sift_matches": DEFAULT_MIN_SIFT_MATCHES,
        "min_first_tm_alb_ratio": DEFAULT_MIN_FIRST_TM_ALB_RATIO,
        "min_first_lap_ratio": DEFAULT_MIN_FIRST_LAP_RATIO,
        "min_first_native_rel": DEFAULT_MIN_FIRST_NATIVE_REL,
        "min_abs_native_ratio": DEFAULT_MIN_ABS_NATIVE_RATIO,
        "min_parity_ratio": DEFAULT_MIN_PARITY_RATIO,
        "parity_min_edge_mae": DEFAULT_PARITY_MIN_EDGE_MAE,
    }
    if cfg_overrides:
        cfg.update(cfg_overrides)

    tmp_dirs = []
    try:
        frames = discover_frames(inputs, tmp_dirs)
        n_workers = min(workers, max(1, len(frames)))
        tasks = [(f, cfg) for f in frames]
        if n_workers <= 1:
            per_frame = [_audit_single_frame(t) for t in tasks]
        else:
            per_frame = []
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                futs = [pool.submit(_audit_single_frame, t) for t in tasks]
                try:
                    for fut in as_completed(futs):
                        per_frame.append(fut.result())
                finally:
                    pool.shutdown(cancel_futures=True)

        png_checked = sum(r["png_checked"] for r in per_frame)
        png_violations = [v for r in per_frame for v in r["png_violations"]]
        sharp_rows = [r["sharp"] for r in per_frame]

        gate1 = {
            "status": "PASS" if (png_checked > 0 and not png_violations) else "FAIL",
            "checked_files": png_checked,
            "violation_count": len(png_violations),
            "violations": png_violations[:50],
        }
        gate2 = _evaluate_gate2_time_proj(
            frames, max_jump_s=cfg["max_jump_s"], rel_interval_mult=cfg["rel_interval_mult"]
        )
        gate3 = _evaluate_gate3_camera_mv(frames, tier_override=tier, workers=workers, cfg=cfg)
        gate4 = _evaluate_gate4_sharpness(sharp_rows, cfg)
        gate5 = _evaluate_gate5_vision(
            frames,
            vision_sample=int(vision_sample or 0),
            base_url=vision_base_url or os.environ.get("VISION_API_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
            api_key=vision_api_key or os.environ.get("VISION_API_KEY") or os.environ.get("OPENAI_API_KEY"),
            model=vision_model or os.environ.get("VISION_MODEL") or "qwen-vl",
            concurrency=vision_concurrency,
            timeout_s=DEFAULT_VISION_TIMEOUT_S,
        )
    finally:
        for td in tmp_dirs:
            shutil.rmtree(td, ignore_errors=True)

    gates = {
        "png_channel_blackscreen": gate1,
        "time_proj_consistency": gate2,
        "camera_reproj_vs_mv": gate3,
        "first_frame_sharpness": gate4,
        "vision_visual_check": gate5,
    }
    if adversarial:
        import adversarial_audit as adv_audit

        adv_rep = adv_audit.run_adversarial_audit(inputs, **(adversarial_kwargs or {}))
        for gname, gval in adv_rep["gates"].items():
            gates[gname] = gval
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

    return {
        "schema": SCHEMA,
        "inputs": [str(p) for p in inputs],
        "frames": len(frames),
        "workers": workers,
        "elapsed_s": round(elapsed, 3),
        "frames_per_sec": round(len(frames) / elapsed, 2),
        "verdict": verdict,
        "overall_pass": verdict == "PASS",
        "failed_gates": failed_gates,
        "incomplete_gates": incomplete_gates,
        "pending_vlm_gates": pending_vlm_gates,
        "gates": gates,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="交付前全帧硬质检（PNG黑屏/RGBA A=0、时间与投影符号、相机重投影 vs MV + SIFT、首帧 vs 稳态 1440p 锐度）"
    )
    ap.add_argument("inputs", nargs="+", help="compact 目录、帧目录或 .tar/.tar.gz 归档")
    ap.add_argument("--workers", type=int, default=min(64, os.cpu_count() or 1), help="并行进程数")
    ap.add_argument("--tier", default=None, help="相机重投影与 MV 核验指定档位（默认自动选最低分辨率档）")
    ap.add_argument("--no-sha256", action="store_true", help="跳过 PNG sha256 校验（仍校验字节数）")
    ap.add_argument("--sift-samples", type=int, default=DEFAULT_SIFT_SAMPLES, help="OpenCV SIFT/ORB 抽检帧对数（0 禁用）")
    ap.add_argument("--vision-sample", type=int, default=0, help="每段并发调用 OpenAI 兼容视觉模型抽检帧数（默认 0 离线跳过）")
    ap.add_argument("--vision-base-url", default=None, help="视觉模型 OpenAI 兼容 API Base URL（默认读 VISION_API_BASE_URL / OPENAI_BASE_URL）")
    ap.add_argument("--vision-api-key", default=None, help="视觉模型 API Key（默认读 VISION_API_KEY / OPENAI_API_KEY）")
    ap.add_argument("--vision-model", default=None, help="视觉模型名称（默认读 VISION_MODEL）")
    ap.add_argument("--vision-concurrency", type=int, default=DEFAULT_VISION_CONCURRENCY, help="视觉模型并发数（1..16，默认 4）")
    ap.add_argument("--adversarial", action="store_true", help="同时运行永久零信任对抗红队 10 道硬闸（dataset/adversarial_audit.py G-RT1..G-RT10）")
    ap.add_argument("--catalog-index", default=None, help="配合 --adversarial：现有交付目录特征索引 JSON（供 G-RT6 跨集查重）")
    ap.add_argument("--require-catalog-index", action="store_true", help="配合 --adversarial：强制要求提供 --catalog-index（缺失即 FAIL）")
    ap.add_argument("--replay-json", action="append", default=[], help="配合 --adversarial：额外传入 replay/release-qc/report JSON 供 G-RT3 审计")
    ap.add_argument("--dataset-role", choices=("auto", "training", "sample"), default="auto", help="配合 --adversarial：交付桶角色（training 或 sample）")
    ap.add_argument("--qwen-redteam", action="store_true", help="配合 --adversarial：开启 G-RT7 三联拼图视觉对抗审图")
    ap.add_argument("--qwen-url", default=None, help="配合 --adversarial --qwen-redteam：视觉模型 OpenAI 兼容 /chat/completions URL")
    ap.add_argument("--qwen-model", default=None, help="配合 --adversarial --qwen-redteam：视觉主模型名")
    ap.add_argument("--qwen-fallback-model", default=None, help="配合 --adversarial --qwen-redteam：备用视觉模型名")
    ap.add_argument("--qwen-key-file", default=None, help="配合 --adversarial --qwen-redteam：视觉 API Key 文件路径")
    ap.add_argument("--qwen-strict-conditional", dest="qwen_strict_conditional", action="store_true", default=True, help="配合 --adversarial --qwen-redteam：CONDITIONAL 视作 FAIL（默认开启）")
    ap.add_argument("--allow-qwen-conditional", dest="qwen_strict_conditional", action="store_false", help="配合 --adversarial --qwen-redteam：允许无硬缺陷布尔项的 CONDITIONAL")
    ap.add_argument("--json", dest="json_out", type=Path, default=None, help="输出完整结构化 JSON 报告路径")
    a = ap.parse_args(argv)

    adv_kwargs = {
        "catalog_index_path": a.catalog_index,
        "require_catalog_index": a.require_catalog_index,
        "extra_json_paths": a.replay_json,
        "dataset_role": a.dataset_role,
        "qwen_redteam": a.qwen_redteam,
        "qwen_url": a.qwen_url,
        "qwen_model": a.qwen_model,
        "qwen_fallback_model": a.qwen_fallback_model,
        "qwen_key_file": a.qwen_key_file,
        "qwen_strict_conditional": a.qwen_strict_conditional,
    }
    report = run_audit(
        a.inputs,
        workers=a.workers,
        tier=a.tier,
        verify_sha256=not a.no_sha256,
        vision_sample=a.vision_sample,
        vision_base_url=a.vision_base_url,
        vision_api_key=a.vision_api_key,
        vision_model=a.vision_model,
        vision_concurrency=a.vision_concurrency,
        adversarial=a.adversarial,
        adversarial_kwargs=adv_kwargs,
        cfg_overrides={"sift_samples": a.sift_samples},
    )
    if a.json_out is not None:
        a.json_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = a.json_out.with_name(f".{a.json_out.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, a.json_out)

    g = report["gates"]
    print(
        f"[delivery_audit] verdict={report['verdict']} frames={report['frames']} "
        f"workers={report['workers']} elapsed={report['elapsed_s']}s ({report['frames_per_sec']} fps)"
    )
    for k, v in g.items():
        print(f"  - {k:24s}: {v['status']}")
    if report["failed_gates"]:
        print(f"  FAILED_GATES: {', '.join(report['failed_gates'])}", file=sys.stderr)
        return 1
    if report["incomplete_gates"]:
        print(f"  INCOMPLETE_GATES: {', '.join(report['incomplete_gates'])}", file=sys.stderr)
        return 1
    if report["pending_vlm_gates"]:
        print(f"  PENDING_VLM_GATES: {', '.join(report['pending_vlm_gates'])}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (AuditError, ValueError, OSError) as exc:
        sys.exit(f"delivery_audit: {exc}")
