#!/usr/bin/env python3
"""mv_dt_qc.py — 连续序列「像素 + 运动矢量 + 引擎帧间隔」联合核对（数据集 QC）。

用法:
  1. 平台下载目录 / 压缩 tar / 原始连拍 burst 目录:
     python3 dataset/mv_dt_qc.py <目录或 tar> [--tier 1194x540] [--stride 1] \\
         [--json report.json] [--plots-dir plots/]

  2. 直接读清单 + 存档目录（不复制原始文件）:
     python3 dataset/mv_dt_qc.py --manifest dataset-manifest.json --archive-root <存档目录> \\
         [--tier 1194x540] [--frame-range 25769:25890] [--json report.json] [--plots-dir plots/]

核对内容:
  1. 静态区域回投残差（像素 + MV + 深度遮挡）:
     用第 t+1 帧的运动矢量把第 t 帧双线性回投到第 t+1 帧，掩去出界与深度相对差 > 5% 的遮挡像素，
     并按 MV 的 B 通道分离静态区域（B < 0.5）与动态物体（B >= 0.5），分别统计回投后 MAE、不回投基线 MAE 与残差比。
  2. 动态物体单独统计（MV B 通道 >= 0.5）:
     像素占比、遮挡后有效占比、动态区域回投残差比、动态物体与静态背景的相对位移。
  3. MV 幅度与帧间隔 dt 联动核对（优先 engine_dt_s，缺省时用 interval_ns 并显式标注）:
     - 匀速窗口（连续 >= 5 帧镜头方向一致，相邻平均 MV 余弦 >= 0.90）：检验 |MV|/dt 的离散度（CV）相对 |MV| 是否下降，
       以及 |MV| 与 dt 的皮尔逊相关系数；
     - dt 抖动事件（相邻动帧 dt 比值 >= 1.35 或 <= 1/1.35，方向余弦 >= 0.85）：检验 |MV[i]|/|MV[i-1]| 是否随 dt[i]/dt[i-1]
       同向变化，报告 tracking_ratio = (|MV|比)/(dt比) 中位数与 log 比值相关性/斜率；
     - 同时存在 engine_dt_s 与 interval_ns 时，对两种口径分别评估并对比（可识别引擎最大步长上限钳位）。
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from beauty_batch import decode_depth, decode_rgba8  # noqa: E402
from gi_mv_check import OCCLUSION_REL, bilinear, mv_pixels  # noqa: E402

try:
    import OpenEXR
except ImportError:
    OpenEXR = None

MOVING_PX = 1.0
DYN_B_THRESHOLD = 0.5
STEADY_COS_MIN = 0.90
STEADY_MIN_LEN = 5
JITTER_RATIO_HI = 1.35
JITTER_RATIO_LO = 1.0 / JITTER_RATIO_HI
JITTER_COS_MIN = 0.85
STATIC_RATIO_PASS_MAX = 0.50


def decode_mv_with_mask_raw(raw_bytes, w, h):
    """解码 raw A2R10G10B10 运动矢量 -> (mv_xy float32 (H,W,2) 屏幕像素位移, mask_b float32 (H,W) [0,1])。"""
    mv = mv_pixels(raw_bytes, w, h).astype(np.float32)
    words = np.frombuffer(raw_bytes, "<u4").reshape(h, w)[::-1]
    mask_b = (words & 1023).astype(np.float32) / np.float32(1023.0)
    return mv, mask_b


def read_channel_array(channel, path, size=None):
    """读单个通道文件（.png / .exr / .raw）。
    tonemapped -> float64 (H, W, 3) 0..255
    depth -> float32 (H, W)
    motion_vectors -> (mv_xy float32 (H, W, 2), mask_b float32 (H, W))
    """
    p = Path(path)
    suf = p.suffix.lower()
    if channel == "tonemapped":
        if suf == ".png":
            with Image.open(p) as im:
                return np.asarray(im)[..., :3].astype(np.float64)
        w, h = size
        return decode_rgba8(p.read_bytes(), w, h).astype(np.float64)
    if channel == "depth":
        if suf == ".exr":
            if OpenEXR is None:
                raise RuntimeError("读取 .exr 需要安装 OpenEXR")
            with OpenEXR.File(str(p), separate_channels=True) as f:
                ch = f.channels()
                key = "Y" if "Y" in ch else next(iter(ch))
                return ch[key].pixels.astype(np.float32)
        w, h = size
        return decode_depth(p.read_bytes(), w, h).astype(np.float32)
    if channel == "motion_vectors":
        if suf == ".exr":
            if OpenEXR is None:
                raise RuntimeError("读取 .exr 需要安装 OpenEXR")
            with OpenEXR.File(str(p), separate_channels=True) as f:
                ch = {k: c.pixels.astype(np.float32) for k, c in f.channels().items()}
            mv = np.dstack([ch["R"], ch["G"]]).astype(np.float32)
            mask_b = ch["B"] if "B" in ch else np.zeros(mv.shape[:2], dtype=np.float32)
            return mv, mask_b
        w, h = size
        return decode_mv_with_mask_raw(p.read_bytes(), w, h)
    raise ValueError(f"unsupported channel: {channel}")


def _extract_timing(meta):
    """提取一帧的时钟字段（均可选）。"""
    out = {}
    for k in ("present_ns", "interval_ns", "elapsed_ns", "wall_ns"):
        v = meta.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            out[k] = int(v)
    for k in ("engine_dt_s", "engine_smooth_dt_s", "engine_time_s"):
        v = meta.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            out[k] = float(v)
    if "interval_ns" in out and out["interval_ns"] > 0:
        out["interval_s"] = out["interval_ns"] / 1e9
    return out


def _resolve_manifest_ref(ref_path, archive_root, job_roots):
    if ref_path.startswith("archive:"):
        if not archive_root:
            raise ValueError(f"清单引用 {ref_path} 需要 --archive-root 或环境变量 HG_DATASET_ARCHIVE")
        return Path(archive_root) / PurePosixPath(ref_path[len("archive:"):])
    if ref_path.startswith("job:"):
        _, job_id, rel = ref_path.split(":", 2)
        if job_id in job_roots:
            return Path(job_roots[job_id]) / PurePosixPath(rel)
        jobs_dir = os.environ.get("HG_JOBS_DIR")
        if jobs_dir:
            return Path(jobs_dir) / job_id / "out" / PurePosixPath(rel)
        raise ValueError(f"清单引用 job:{job_id}，请通过 --job-root 或 HG_JOBS_DIR 提供对应目录")
    return Path(ref_path)


def discover_from_manifest(manifest_path, archive_root=None, job_roots=None):
    """从 dataset-manifest.json 加载帧索引（按帧号排序）。"""
    doc = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    jmap = {}
    for jr in (job_roots or []):
        p = Path(jr)
        jmap[p.name] = p
    records = []
    for entry in doc.get("frames", []):
        tiers = {}
        for tier, chans in (entry.get("tiers") or {}).items():
            if not all(c in chans for c in ("tonemapped", "depth", "motion_vectors")):
                continue
            tiers[tier] = {
                c: {
                    "path": _resolve_manifest_ref(chans[c]["path"], archive_root, jmap),
                    "size": tuple(chans[c]["size"]),
                }
                for c in ("tonemapped", "depth", "motion_vectors")
            }
        if tiers:
            records.append({
                "frame": int(entry["frame"]),
                "job": entry.get("job"),
                "segment": entry.get("segment"),
                "timing": _extract_timing(entry),
                "tiers": tiers,
            })
    records.sort(key=lambda r: r["frame"])
    return records, {"dataset": doc.get("dataset"), "version": doc.get("version"), "source": str(manifest_path)}


def discover_from_frame_dir(root_dir):
    """从包含 */frame.json（下载解压目录 / export_compact 输出目录）加载帧索引。"""
    root = Path(root_dir)
    manifest_file = root / "dataset-manifest.json"
    manifest_timing = {}
    manifest_segment = {}
    meta_info = {"source": str(root)}
    if manifest_file.is_file():
        doc = json.loads(manifest_file.read_text(encoding="utf-8"))
        meta_info["dataset"] = doc.get("dataset")
        meta_info["version"] = doc.get("version")
        for f in doc.get("frames", []):
            fno = int(f["frame"])
            manifest_timing[fno] = _extract_timing(f)
            if f.get("segment") is not None:
                manifest_segment[fno] = f.get("segment")

    records = []
    for fj in sorted(root.glob("*/frame.json")):
        meta = json.loads(fj.read_text(encoding="utf-8"))
        folder = fj.parent
        frame_no = int(meta["frame"])
        tiers = {}
        for tier, chans in (meta.get("tiers") or {}).items():
            if not all(c in chans for c in ("tonemapped", "depth", "motion_vectors")):
                continue
            tiers[tier] = {
                c: {
                    "path": folder / PurePosixPath(chans[c]["file"]),
                    "size": tuple(chans[c]["size"]),
                }
                for c in ("tonemapped", "depth", "motion_vectors")
            }
        if tiers:
            timing = {**manifest_timing.get(frame_no, {}), **_extract_timing(meta)}
            records.append({
                "frame": frame_no,
                "job": meta.get("job"),
                "segment": meta.get("segment") if meta.get("segment") is not None else manifest_segment.get(frame_no),
                "timing": timing,
                "tiers": tiers,
            })
    records.sort(key=lambda r: r["frame"])
    return records, meta_info


def discover_from_raw_burst(burst_dir):
    """从原始连拍目录（burst/，含 f*_replay_*.raw、index.csv、f*.replay.json）加载帧索引。"""
    root = Path(burst_dir)
    csv_times = {}
    idx_csv = root / "index.csv"
    if idx_csv.is_file():
        with idx_csv.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                fno = int(row["frame"])
                csv_times[fno] = {
                    "present_ns": int(row["t_ns"]),
                    "interval_ns": int(row["dt_ns"]),
                    "interval_s": int(row["dt_ns"]) / 1e9,
                }
    replay_meta = {}
    for rp in sorted(root.glob("f*.replay.json")):
        try:
            rj = json.loads(rp.read_text(encoding="utf-8"))
            replay_meta[int(rj["frame"])] = _extract_timing(rj)
        except Exception:
            continue

    by_frame = {}
    for p in glob.glob(str(root / "f*_replay_*_a*_*x*.raw")):
        m = re.search(r"f(\d+)_replay_([gtv])_a(\d)_(\d+)x(\d+)\.raw$", p)
        if not m:
            continue
        fno, role, att, w, h = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(5))
        ch = {("t", 0): "tonemapped", ("g", 3): "depth", ("v", 0): "motion_vectors"}.get((role, att))
        if not ch:
            continue
        tier = f"{w}x{h}"
        by_frame.setdefault(fno, {}).setdefault(tier, {})[ch] = {"path": Path(p), "size": (w, h)}

    records = []
    for fno in sorted(by_frame):
        tiers = {
            tier: chans
            for tier, chans in by_frame[fno].items()
            if all(c in chans for c in ("tonemapped", "depth", "motion_vectors"))
        }
        if not tiers:
            continue
        timing = {**csv_times.get(fno, {}), **replay_meta.get(fno, {})}
        records.append({"frame": fno, "job": None, "timing": timing, "tiers": tiers})
    return records, {"source": str(root), "format": "raw_burst"}


def evaluate_pair(prev_rgb, cur_rgb, prev_depth, cur_depth, mv_xy, mask_b):
    """对单对相邻帧 (t, t+1) 计算静态区域与动态物体（B >= 0.5）分离的回投残差与 MV 统计。"""
    h, w = cur_depth.shape
    if prev_depth.max() <= 0 or cur_depth.max() <= 0:
        return None
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float64)
    vx = mv_xy[..., 0].astype(np.float64)
    vy = mv_xy[..., 1].astype(np.float64)
    src_x = gx - vx
    src_y = gy - vy
    inside = (src_x >= 0.0) & (src_x <= w - 1.0) & (src_y >= 0.0) & (src_y <= h - 1.0)
    warped_rgb = bilinear(prev_rgb, src_x, src_y)
    warped_depth = bilinear(prev_depth.astype(np.float64), src_x, src_y)
    cur_d64 = cur_depth.astype(np.float64)
    same_surface = np.abs(warped_depth - cur_d64) <= OCCLUSION_REL * np.maximum(cur_d64, 1e-4)
    valid = inside & same_surface

    err_map = np.abs(warped_rgb - cur_rgb).mean(axis=2)
    base_map = np.abs(prev_rgb - cur_rgb).mean(axis=2)
    mag_map = np.hypot(vx, vy)

    is_dyn = mask_b >= DYN_B_THRESHOLD
    is_static = ~is_dyn
    static_valid = valid & is_static
    dyn_valid = valid & is_dyn

    res = {
        "valid_frac": round(float(valid.mean()), 4),
        "dyn_pixel_frac": round(float(is_dyn.mean()), 5),
        "static_pixel_frac": round(float(is_static.mean()), 5),
    }

    if static_valid.any():
        sw = float(err_map[static_valid].mean())
        sb = float(base_map[static_valid].mean())
        smag = mag_map[static_valid]
        svx = float(np.median(vx[static_valid]))
        svy = float(np.median(vy[static_valid]))
        res["static"] = {
            "valid_frac": round(float(static_valid.mean()), 4),
            "warped_mae": round(sw, 3),
            "unwarped_mae": round(sb, 3),
            "residual_ratio": round(sw / sb, 4) if sb > 1e-9 else None,
            "mv_px_median": round(float(np.median(smag)), 3),
            "mv_px_mean": round(float(smag.mean()), 3),
            "mv_px_p90": round(float(np.percentile(smag, 90)), 3),
            "mv_vec_median": [round(svx, 3), round(svy, 3)],
            "moving": float(np.median(smag)) >= MOVING_PX,
        }
    else:
        res["static"] = None
        svx, svy = 0.0, 0.0

    if dyn_valid.any():
        dw = float(err_map[dyn_valid].mean())
        db = float(base_map[dyn_valid].mean())
        dmag = mag_map[dyn_valid]
        rel_mag = np.hypot(vx[dyn_valid] - svx, vy[dyn_valid] - svy)
        res["dynamic"] = {
            "valid_pixels": int(dyn_valid.sum()),
            "valid_frac_of_dyn": round(float(dyn_valid.sum() / max(int(is_dyn.sum()), 1)), 4),
            "warped_mae": round(dw, 3),
            "unwarped_mae": round(db, 3),
            "residual_ratio": round(dw / db, 4) if db > 1e-9 else None,
            "mv_px_median": round(float(np.median(dmag)), 3),
            "mv_px_mean": round(float(dmag.mean()), 3),
            "rel_vs_static_px_median": round(float(np.median(rel_mag)), 3),
        }
    else:
        res["dynamic"] = None

    return res


def _pearson(xs, ys):
    if len(xs) < 3:
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    sx, sy = x.std(), y.std()
    if sx < 1e-12 or sy < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _cos_sim(v1, v2):
    n1 = math.hypot(v1[0], v1[1])
    n2 = math.hypot(v2[0], v2[1])
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    return (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)


def analyze_dt_proportionality(pair_rows, dt_key):
    """检验静态 MV 幅度与指定 dt 字段（engine_dt_s 或 interval_s）的正比与抖动跟随关系。"""
    usable = []
    for row in pair_rows:
        st = row.get("static")
        dt = row.get("timing", {}).get(dt_key)
        if not st or dt is None or dt <= 0:
            continue
        usable.append((row["frame"], float(st["mv_px_median"]), st["mv_vec_median"], float(dt), bool(st["moving"])))

    if not usable:
        return {"available": False, "dt_key": dt_key}

    dts = np.array([u[3] for u in usable], dtype=np.float64)
    moving = [u for u in usable if u[4]]

    # 1. 全局动帧相关性
    all_corr = _pearson([u[3] for u in moving], [u[1] for u in moving])

    # 2. 匀速窗口（连续帧号 + 运动中 + 相邻 MV 方向余弦 >= STEADY_COS_MIN）
    windows = []
    cur = []
    for u in moving:
        if not cur:
            cur = [u]
            continue
        prev = cur[-1]
        if u[0] == prev[0] + 1 and _cos_sim(prev[2], u[2]) >= STEADY_COS_MIN:
            cur.append(u)
        else:
            if len(cur) >= STEADY_MIN_LEN:
                windows.append(cur)
            cur = [u]
    if len(cur) >= STEADY_MIN_LEN:
        windows.append(cur)

    win_stats = []
    for w in windows:
        mvs = np.array([x[1] for x in w], dtype=np.float64)
        wdt = np.array([x[3] for x in w], dtype=np.float64)
        spd = mvs / wdt
        cv_mv = float(mvs.std() / max(mvs.mean(), 1e-9))
        cv_spd = float(spd.std() / max(spd.mean(), 1e-9))
        cv_dt = float(wdt.std() / max(wdt.mean(), 1e-9))
        r = _pearson(wdt, mvs)
        win_stats.append({
            "frame_start": w[0][0],
            "frame_end": w[-1][0],
            "length": len(w),
            "cv_dt": round(cv_dt, 4),
            "cv_mv": round(cv_mv, 4),
            "cv_speed": round(cv_spd, 4),
            "cv_reduction": round(1.0 - cv_spd / max(cv_mv, 1e-9), 4),
            "pearson_r": round(r, 4) if r is not None else None,
        })

    # 3. 显式 dt 抖动事件（相邻连续动帧，方向余弦 >= JITTER_COS_MIN，dt 比值显著偏离 1）
    jitter_events = []
    for i in range(1, len(moving)):
        prev, cur_u = moving[i - 1], moving[i]
        if cur_u[0] != prev[0] + 1:
            continue
        cos_v = _cos_sim(prev[2], cur_u[2])
        if cos_v < JITTER_COS_MIN:
            continue
        dt_ratio = cur_u[3] / prev[3]
        if not (dt_ratio >= JITTER_RATIO_HI or dt_ratio <= JITTER_RATIO_LO):
            continue
        mv_ratio = cur_u[1] / max(prev[1], 1e-9)
        track = mv_ratio / dt_ratio
        same_dir = (mv_ratio > 1.0) == (dt_ratio > 1.0)
        jitter_events.append({
            "frame": cur_u[0],
            "prev_frame": prev[0],
            "dt_prev_ms": round(prev[3] * 1000.0, 2),
            "dt_cur_ms": round(cur_u[3] * 1000.0, 2),
            "dt_ratio": round(dt_ratio, 4),
            "mv_prev_px": round(prev[1], 3),
            "mv_cur_px": round(cur_u[1], 3),
            "mv_ratio": round(mv_ratio, 4),
            "tracking_ratio": round(track, 4),
            "cos_sim": round(cos_v, 4),
            "same_direction": bool(same_dir),
        })

    jitter_summary = {"count": len(jitter_events)}
    if jitter_events:
        log_dt = np.log([e["dt_ratio"] for e in jitter_events])
        log_mv = np.log([max(e["mv_ratio"], 1e-6) for e in jitter_events])
        tracks = [e["tracking_ratio"] for e in jitter_events]
        same_frac = sum(1 for e in jitter_events if e["same_direction"]) / len(jitter_events)
        log_corr = _pearson(log_dt, log_mv)
        slope = None
        if len(log_dt) >= 2 and float(np.var(log_dt)) > 1e-9:
            slope = float(np.cov(log_dt, log_mv, ddof=0)[0, 1] / np.var(log_dt))
        jitter_summary.update({
            "same_direction_frac": round(float(same_frac), 4),
            "tracking_ratio_median": round(float(np.median(tracks)), 4),
            "tracking_ratio_p25": round(float(np.percentile(tracks, 25)), 4),
            "tracking_ratio_p75": round(float(np.percentile(tracks, 75)), 4),
            "log_ratio_corr": round(log_corr, 4) if log_corr is not None else None,
            "log_ratio_slope": round(slope, 4) if slope is not None else None,
        })

    out = {
        "available": True,
        "dt_key": dt_key,
        "frames_with_dt": len(usable),
        "moving_pairs": len(moving),
        "dt_ms": {
            "min": round(float(dts.min() * 1000.0), 2),
            "median": round(float(np.median(dts) * 1000.0), 2),
            "p95": round(float(np.percentile(dts, 95) * 1000.0), 2),
            "max": round(float(dts.max() * 1000.0), 2),
        },
        "all_moving_pearson_r": round(all_corr, 4) if all_corr is not None else None,
        "steady_windows": {
            "count": len(win_stats),
            "total_pairs": sum(w["length"] for w in win_stats),
            "median_cv_reduction": round(float(np.median([w["cv_reduction"] for w in win_stats])), 4) if win_stats else None,
            "median_pearson_r": round(float(np.median([w["pearson_r"] for w in win_stats if w["pearson_r"] is not None])), 4)
            if any(w["pearson_r"] is not None for w in win_stats) else None,
            "windows": win_stats[:20],
        },
        "jitter": jitter_summary,
        "jitter_samples": jitter_events[:30],
    }
    return out


def make_plots(result, plots_dir):
    """生成时间序列与 MV-vs-dt 散点/抖动响应诊断图（需 matplotlib）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pdir = Path(plots_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    pairs = result["pairs"]
    if not pairs:
        return []

    frames = [p["frame"] for p in pairs]
    st_mv = [p["static"]["mv_px_median"] if p.get("static") else np.nan for p in pairs]
    dy_mv = [p["dynamic"]["mv_px_median"] if p.get("dynamic") else np.nan for p in pairs]
    st_w = [p["static"]["warped_mae"] if p.get("static") else np.nan for p in pairs]
    st_u = [p["static"]["unwarped_mae"] if p.get("static") else np.nan for p in pairs]
    dy_w = [p["dynamic"]["warped_mae"] if p.get("dynamic") else np.nan for p in pairs]
    eng_ms = [p["timing"]["engine_dt_s"] * 1000.0 if "engine_dt_s" in p["timing"] else np.nan for p in pairs]
    int_ms = [p["timing"]["interval_s"] * 1000.0 if "interval_s" in p["timing"] else np.nan for p in pairs]

    saved = []

    # 图 1: 时序联动（MV 幅度 / 帧间隔 dt / 静态与动态回投残差）
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True)
    axes[0].plot(frames, st_mv, label="Static |MV| median (px)", color="#1f77b4", lw=1.3)
    if np.isfinite(dy_mv).any():
        axes[0].plot(frames, dy_mv, label="Dynamic (B>=0.5) |MV| median (px)", color="#d62728", lw=1.1, alpha=0.8)
    axes[0].set_ylabel("MV magnitude (px)")
    axes[0].set_title(f"MV + Pixel Residual + Frame dt QC ({result['tier']}, {len(pairs)} pairs)")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(True, alpha=0.3)

    if np.isfinite(eng_ms).any():
        axes[1].plot(frames, eng_ms, label="engine_dt_s (ms)", color="#2ca02c", lw=1.4)
    if np.isfinite(int_ms).any():
        axes[1].plot(frames, int_ms, label="interval_ns (ms)", color="#ff7f0e", lw=1.1, alpha=0.8)
    axes[1].set_ylabel("Frame dt (ms)")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(frames, st_u, label="Static unwarped MAE", color="#7f7f7f", lw=1.0, alpha=0.7)
    axes[2].plot(frames, st_w, label="Static warped MAE", color="#1f77b4", lw=1.3)
    if np.isfinite(dy_w).any():
        axes[2].plot(frames, dy_w, label="Dynamic (B>=0.5) warped MAE", color="#d62728", lw=1.1, alpha=0.8)
    axes[2].set_ylabel("RGB MAE (0-255)")
    axes[2].set_xlabel("Frame index")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    ts_path = pdir / "mv_dt_timeseries.png"
    fig.savefig(ts_path, dpi=140)
    plt.close(fig)
    saved.append(str(ts_path))

    # 图 2: |MV| vs dt 散点 + 抖动事件 log(mv_ratio) vs log(dt_ratio)
    dt_key = result["primary_dt_key"]
    dt_sec = result["dt_analysis"].get(dt_key, {})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    xs, ys = [], []
    for p in pairs:
        st = p.get("static")
        dt = p["timing"].get(dt_key)
        if st and st.get("moving") and dt and dt > 0:
            xs.append(dt * 1000.0)
            ys.append(st["mv_px_median"])
    if xs:
        axes[0].scatter(xs, ys, s=16, alpha=0.65, color="#1f77b4")
    axes[0].set_xlabel(f"{dt_key} (ms)")
    axes[0].set_ylabel("Static |MV| median (px)")
    axes[0].set_title(f"|MV| vs {dt_key} (r={dt_sec.get('all_moving_pearson_r')})")
    axes[0].grid(True, alpha=0.3)

    jev = dt_sec.get("jitter_samples", [])
    if jev:
        lx = [math.log(e["dt_ratio"]) for e in jev]
        ly = [math.log(max(e["mv_ratio"], 1e-6)) for e in jev]
        axes[1].scatter(lx, ly, s=28, alpha=0.8, color="#d62728", label="Jitter pairs")
        lim = max(max(abs(v) for v in lx), max(abs(v) for v in ly), 0.5) * 1.15
        axes[1].plot([-lim, lim], [-lim, lim], "--", color="#2ca02c", lw=1.2, label="Ideal y = x (MV ∝ dt)")
        axes[1].axhline(0, color="#888", lw=0.6)
        axes[1].axvline(0, color="#888", lw=0.6)
        axes[1].set_xlim(-lim, lim)
        axes[1].set_ylim(-lim, lim)
        axes[1].legend(fontsize=8)
    js = dt_sec.get("jitter", {})
    axes[1].set_xlabel("log(dt[i] / dt[i-1])")
    axes[1].set_ylabel("log(|MV[i]| / |MV[i-1]|)")
    axes[1].set_title(
        f"dt Jitter Response (n={js.get('count', 0)}, r={js.get('log_ratio_corr')}, slope={js.get('log_ratio_slope')})"
    )
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    sc_path = pdir / "mv_vs_dt_scatter.png"
    fig.savefig(sc_path, dpi=140)
    plt.close(fig)
    saved.append(str(sc_path))
    return saved


ENGINE_TIME_MAX_JUMP_S = 5.0
ENGINE_TIME_REL_INTERVAL_MULT = 3.0


def _extract_frame_timing_fields(rec):
    """从 mv_dt_qc record (含 timing 子字典) 或 release_manifest 扁平 frame 条目中提取段/时间字段。"""
    t = rec.get("timing") if isinstance(rec.get("timing"), dict) else rec
    seg = rec.get("segment")
    if seg is None and isinstance(rec.get("timing"), dict):
        seg = rec["timing"].get("segment")
    job = rec.get("job")
    eng_t = t.get("engine_time_s")
    eng_dt = t.get("engine_dt_s")
    itv_s = t.get("interval_s")
    if itv_s is None and isinstance(t.get("interval_ns"), (int, float)) and not isinstance(t.get("interval_ns"), bool):
        itv_s = float(t["interval_ns"]) / 1e9
    return {
        "frame": rec.get("frame"),
        "segment": seg,
        "job": job,
        "engine_time_s": float(eng_t) if isinstance(eng_t, (int, float)) and not isinstance(eng_t, bool) and math.isfinite(eng_t) else None,
        "engine_dt_s": float(eng_dt) if isinstance(eng_dt, (int, float)) and not isinstance(eng_dt, bool) and math.isfinite(eng_dt) and eng_dt > 0 else 0.0,
        "interval_s": float(itv_s) if isinstance(itv_s, (int, float)) and not isinstance(itv_s, bool) and math.isfinite(itv_s) and itv_s > 0 else 0.0,
    }


def check_engine_time_monotonicity(records, *, max_jump_s=ENGINE_TIME_MAX_JUMP_S, rel_interval_mult=ENGINE_TIME_REL_INTERVAL_MULT):
    """检查同一连续段（同 segment/job 且帧号相邻 b == a + 1）内 engine_time_s 的单调性与大跳变。

    返回摘要字典：
      checked_pairs: 参与比对的相邻帧对数
      ok:            是否无倒退且无异常跳变
      regressions:   段内倒退次数 (delta < -1e-6)
      jumps:         段内异常跳变次数 (delta > max(max_jump_s, rel_interval_mult * max(interval_s, engine_dt_s)))
      max_jump_s:    基础跳变阈值（秒）
      anomalies:     异常明细列表（每条含 kind, prev_frame, frame, segment, prev_engine_time_s, engine_time_s, delta_engine_time_s）
    """
    extracted = []
    for rec in records:
        info = _extract_frame_timing_fields(rec)
        f = info["frame"]
        if isinstance(f, int) and not isinstance(f, bool):
            extracted.append(info)
    # 按 (segment, job, frame) 分组排序；若原输入本身未带 segment/job，则按 frame 排序
    extracted.sort(key=lambda x: (str(x["segment"] or ""), str(x["job"] or ""), x["frame"]))

    checked = 0
    regressions = 0
    jumps = 0
    anomalies = []
    for prev, cur in zip(extracted, extracted[1:]):
        if cur["segment"] != prev["segment"] or cur["job"] != prev["job"]:
            continue
        if cur["frame"] != prev["frame"] + 1:
            continue
        if prev["engine_time_s"] is None or cur["engine_time_s"] is None:
            continue
        checked += 1
        delta = cur["engine_time_s"] - prev["engine_time_s"]
        ref_dt = max(cur["interval_s"], cur["engine_dt_s"])
        jump_limit = max(float(max_jump_s), float(rel_interval_mult) * ref_dt)
        kind = None
        if delta < -1e-6:
            kind = "regression"
            regressions += 1
        elif delta > jump_limit:
            kind = "jump"
            jumps += 1
        if kind is not None:
            anomalies.append({
                "kind": kind,
                "prev_frame": prev["frame"],
                "frame": cur["frame"],
                "segment": cur["segment"],
                "job": cur["job"],
                "prev_engine_time_s": round(prev["engine_time_s"], 6),
                "engine_time_s": round(cur["engine_time_s"], 6),
                "delta_engine_time_s": round(delta, 6),
                "threshold_s": round(jump_limit, 6) if kind == "jump" else 0.0,
            })
    return {
        "checked_pairs": checked,
        "ok": (regressions == 0 and jumps == 0),
        "regressions": regressions,
        "jumps": jumps,
        "max_jump_s": float(max_jump_s),
        "anomalies": anomalies,
    }


def format_engine_time_warnings(mono):
    """把 check_engine_time_monotonicity 的异常整理为可读告警列表。"""
    if mono["ok"]:
        return []
    msgs = [
        f"engine_time_s 段内单调性告警: regressions={mono['regressions']}, jumps={mono['jumps']} "
        f"(checked_pairs={mono['checked_pairs']}, max_jump_s={mono['max_jump_s']})"
    ]
    for a in mono["anomalies"][:10]:
        seg_txt = f"[{a['segment']}] " if a.get("segment") else ""
        msgs.append(
            f"  {seg_txt}{a['kind']}: frame {a['prev_frame']}->{a['frame']} "
            f"engine_time_s {a['prev_engine_time_s']} -> {a['engine_time_s']} (delta={a['delta_engine_time_s']:+.6f}s)"
        )
    if len(mono["anomalies"]) > 10:
        msgs.append(f"  ... 共 {len(mono['anomalies'])} 处异常")
    return msgs


def run_qc(records, meta_info, tier=None, stride=1, max_pairs=None, frame_range=None, plots_dir=None):
    if frame_range:
        lo, hi = frame_range
        records = [r for r in records if lo <= r["frame"] <= hi]
    if len(records) < 2:
        raise ValueError(f"可用帧不足 2 帧（当前 {len(records)} 帧）")

    all_tiers = sorted({t for r in records for t in r["tiers"]}, key=lambda t: int(t.split("x")[1]))
    chosen_tier = tier or all_tiers[0]
    if chosen_tier not in all_tiers:
        raise ValueError(f"指定档位 {chosen_tier} 不存在，可选: {all_tiers}")

    by_frame = {r["frame"]: r for r in records if chosen_tier in r["tiers"]}
    numbers = sorted(by_frame)
    pairs = [(a, b) for a, b in zip(numbers, numbers[1:]) if b == a + 1][::max(1, stride)]
    if max_pairs is not None:
        pairs = pairs[:max_pairs]
    if not pairs:
        raise ValueError("没有帧号连续的相邻帧对")

    # 缓存上一帧已解码数组，连续遍历时每帧只解码一次
    cache = {}

    def load_frame_tier(fno):
        if fno in cache:
            return cache[fno]
        chans = by_frame[fno]["tiers"][chosen_tier]
        rgb = read_channel_array("tonemapped", chans["tonemapped"]["path"], chans["tonemapped"]["size"])
        depth = read_channel_array("depth", chans["depth"]["path"], chans["depth"]["size"])
        mv_xy, mask_b = read_channel_array(
            "motion_vectors", chans["motion_vectors"]["path"], chans["motion_vectors"]["size"]
        )
        # 只保留最近 2 帧缓存控制内存
        if len(cache) >= 2:
            cache.clear()
        cache[fno] = (rgb, depth, mv_xy, mask_b)
        return cache[fno]

    pair_rows = []
    skipped_blank = 0
    for prev_no, cur_no in pairs:
        p_rgb, p_depth, _, _ = load_frame_tier(prev_no)
        c_rgb, c_depth, c_mv, c_b = load_frame_tier(cur_no)
        ev = evaluate_pair(p_rgb, c_rgb, p_depth, c_depth, c_mv, c_b)
        if ev is None:
            skipped_blank += 1
            continue
        cur_t = dict(by_frame[cur_no]["timing"])
        prev_t = by_frame[prev_no]["timing"]
        if "interval_s" in prev_t:
            cur_t["prev_interval_s"] = prev_t["interval_s"]
        if "engine_time_s" in cur_t and "engine_time_s" in prev_t:
            cur_t["delta_engine_time_s"] = round(cur_t["engine_time_s"] - prev_t["engine_time_s"], 6)
        pair_rows.append({"prev_frame": prev_no, "frame": cur_no, "timing": cur_t, **ev})

    moving_static = [r["static"] for r in pair_rows if r.get("static") and r["static"]["moving"]]
    all_static = [r["static"] for r in pair_rows if r.get("static")]
    all_dyn = [r["dynamic"] for r in pair_rows if r.get("dynamic")]
    moving_dyn = [r["dynamic"] for r in pair_rows if r.get("dynamic") and r.get("static") and r["static"]["moving"]]

    static_summary = {
        "evaluated_pairs": len(all_static),
        "moving_pairs": len(moving_static),
        "warped_mae_median": round(float(np.median([s["warped_mae"] for s in moving_static])), 3) if moving_static else None,
        "unwarped_mae_median": round(float(np.median([s["unwarped_mae"] for s in moving_static])), 3) if moving_static else None,
        "residual_ratio_median": round(float(np.median([s["residual_ratio"] for s in moving_static if s["residual_ratio"] is not None])), 4)
        if moving_static else None,
        "residual_ratio_p90": round(float(np.percentile([s["residual_ratio"] for s in moving_static if s["residual_ratio"] is not None], 90)), 4)
        if moving_static else None,
        "mv_px_median": round(float(np.median([s["mv_px_median"] for s in moving_static])), 3) if moving_static else None,
    }

    dyn_fracs = [r["dyn_pixel_frac"] for r in pair_rows]
    dynamic_summary = {
        "pairs_with_dynamic_pixels": len(all_dyn),
        "moving_pairs_with_dynamic_pixels": len(moving_dyn),
        "dyn_pixel_frac_median": round(float(np.median(dyn_fracs)), 5) if dyn_fracs else 0.0,
        "dyn_pixel_frac_p90": round(float(np.percentile(dyn_fracs, 90)), 5) if dyn_fracs else 0.0,
        "warped_mae_median": round(float(np.median([d["warped_mae"] for d in moving_dyn])), 3) if moving_dyn else None,
        "unwarped_mae_median": round(float(np.median([d["unwarped_mae"] for d in moving_dyn])), 3) if moving_dyn else None,
        "residual_ratio_median": round(float(np.median([d["residual_ratio"] for d in moving_dyn if d["residual_ratio"] is not None])), 4)
        if any(d["residual_ratio"] is not None for d in moving_dyn) else None,
        "mv_px_median": round(float(np.median([d["mv_px_median"] for d in moving_dyn])), 3) if moving_dyn else None,
        "rel_vs_static_px_median": round(float(np.median([d["rel_vs_static_px_median"] for d in moving_dyn])), 3) if moving_dyn else None,
    }

    dt_analysis = {}
    for key in ("engine_dt_s", "prev_interval_s", "interval_s"):
        dt_analysis[key] = analyze_dt_proportionality(pair_rows, key)

    has_engine_dt = bool(dt_analysis["engine_dt_s"].get("available"))
    primary_dt_key = "engine_dt_s" if has_engine_dt else ("prev_interval_s" if dt_analysis["prev_interval_s"].get("available") else "interval_s")

    # 滞后互相关（lag -2..+2）：检验 |MV[t]| 与 engine_dt_s[t+lag]、interval_s[t+lag] 的相位关系
    def _lag_corr(series_a, series_b):
        out_c = {}
        for lag in (-2, -1, 0, 1, 2):
            xs, ys = [], []
            for idx in range(len(series_a)):
                j = idx + lag
                if 0 <= j < len(series_b) and series_a[idx] is not None and series_b[j] is not None:
                    # 仅在连续帧上计算滞后相关
                    if pair_rows[j]["frame"] - pair_rows[idx]["frame"] == lag:
                        xs.append(series_a[idx])
                        ys.append(series_b[j])
            r = _pearson(xs, ys)
            out_c[f"lag{lag:+d}"] = round(r, 4) if r is not None else None
        return out_c

    mv_series = [r["static"]["mv_px_median"] if r.get("static") and r["static"]["moving"] else None for r in pair_rows]
    eng_series = [r["timing"].get("engine_dt_s") for r in pair_rows]
    itv_series = [r["timing"].get("interval_s") for r in pair_rows]
    lag_correlations = {
        "mv_vs_engine_dt_s": _lag_corr(mv_series, eng_series) if has_engine_dt else None,
        "mv_vs_interval_s": _lag_corr(mv_series, itv_series) if dt_analysis["interval_s"].get("available") else None,
        "engine_dt_s_vs_interval_s": _lag_corr(eng_series, itv_series) if (has_engine_dt and dt_analysis["interval_s"].get("available")) else None,
    }

    # 若同时具备 engine_dt_s 与 interval_s，计算两者比值以检测引擎步长钳位
    clock_comparison = None
    both = [
        (r["timing"]["engine_dt_s"], r["timing"]["interval_s"])
        for r in pair_rows
        if r["timing"].get("engine_dt_s", 0) > 0 and r["timing"].get("interval_s", 0) > 0
    ]
    if both:
        eng = np.array([b[0] for b in both], dtype=np.float64)
        itv = np.array([b[1] for b in both], dtype=np.float64)
        ratios = eng / itv
        clock_comparison = {
            "pairs": len(both),
            "engine_over_interval_median": round(float(np.median(ratios)), 4),
            "engine_over_interval_min": round(float(ratios.min()), 4),
            "engine_over_interval_max": round(float(ratios.max()), 4),
            "pearson_r_lag0": round(_pearson(eng, itv), 4) if _pearson(eng, itv) is not None else None,
            "pearson_r_lag_minus1": lag_correlations["engine_dt_s_vs_interval_s"]["lag-1"] if lag_correlations["engine_dt_s_vs_interval_s"] else None,
            "engine_dt_max_ms": round(float(eng.max() * 1000.0), 2),
            "interval_max_ms": round(float(itv.max() * 1000.0), 2),
        }

    # 判定汇总
    s_ratio = static_summary["residual_ratio_median"]
    s_mae = static_summary["warped_mae_median"]
    static_pass = bool(
        s_ratio is not None
        and (s_ratio < STATIC_RATIO_PASS_MAX or (s_mae is not None and s_mae < 1.2 and s_ratio < 0.55))
    )
    prim = dt_analysis.get(primary_dt_key, {})
    js = prim.get("jitter", {})
    if js.get("count", 0) >= 3:
        dt_track_pass = bool(
            (js.get("same_direction_frac") or 0.0) >= 0.70
            and (js.get("log_ratio_corr") or 0.0) >= 0.40
        )
    else:
        dt_track_pass = None

    engine_time_mono = check_engine_time_monotonicity(records)
    warnings = format_engine_time_warnings(engine_time_mono)
    for w in warnings:
        print(f"[WARN] {w}", file=sys.stderr)
    engine_time_pass = engine_time_mono["ok"] if engine_time_mono["checked_pairs"] > 0 else None

    result = {
        "schema": "hgamey/mv-dt-qc@1",
        "meta": meta_info,
        "tier": chosen_tier,
        "available_tiers": all_tiers,
        "stride": stride,
        "total_frames_discovered": len(records),
        "evaluated_pairs": len(pair_rows),
        "skipped_blank_pairs": skipped_blank,
        "has_engine_dt": has_engine_dt,
        "primary_dt_key": primary_dt_key,
        "static_summary": static_summary,
        "dynamic_summary": dynamic_summary,
        "dt_analysis": dt_analysis,
        "lag_correlations": lag_correlations,
        "clock_comparison": clock_comparison,
        "engine_time_monotonicity": engine_time_mono,
        "warnings": warnings,
        "verdict": {
            "static_warp_pass": static_pass,
            "static_ratio_threshold": STATIC_RATIO_PASS_MAX,
            "dynamic_separated": True,
            "dt_tracking_pass": dt_track_pass,
            "engine_time_monotonic_pass": engine_time_pass,
            "dt_source": "engine_dt_s" if has_engine_dt else ("interval_ns_lag-1" if primary_dt_key == "prev_interval_s" else ("interval_ns" if prim.get("available") else "none")),
            "overall_pass": bool(static_pass and (dt_track_pass is not False) and (engine_time_pass is not False)),
        },
        "pairs": pair_rows,
    }

    if plots_dir:
        try:
            result["plots"] = make_plots(result, plots_dir)
        except ImportError:
            result["plots"] = []
            result["plots_skipped"] = "matplotlib_not_installed"
    return result


def parse_range(spec):
    if not spec:
        return None
    parts = spec.split(":")
    if len(parts) != 2:
        raise ValueError(f"--frame-range 需要 START:END，收到 {spec!r}")
    return int(parts[0]), int(parts[1])


def main(argv=None):
    ap = argparse.ArgumentParser(description="连续序列 像素 + MV + 引擎帧间隔 联合 QC")
    ap.add_argument("input", nargs="?", help="下载目录 / tar / 原始 burst 目录")
    ap.add_argument("--manifest", help="dataset-manifest.json 路径（与 --archive-root / --job-root 联用）")
    ap.add_argument("--manifest-job", help="包含 dataset-manifest.json 的发布作业 ID（从 HG_JOBS_DIR 读取）")
    ap.add_argument("--manifest-rel", default="dataset-manifest.json", help="配合 --manifest-job 的清单相对路径")
    ap.add_argument("--archive-root", default=os.environ.get("HG_DATASET_ARCHIVE"),
                    help="压缩存档根目录（解析 archive: 路径，缺省取 HG_DATASET_ARCHIVE）")
    ap.add_argument("--job-root", action="append", default=[], help="原始作业根目录（解析 job:<id>: 路径，可重复）")
    ap.add_argument("--tier", help="检查分辨率档位（如 1194x540），默认最低档")
    ap.add_argument("--stride", type=int, default=1, help="每 K 对相邻帧抽查一对")
    ap.add_argument("--max-pairs", type=int, help="最多检查多少对相邻帧")
    ap.add_argument("--frame-range", help="仅检查帧号范围 START:END（含端点）")
    ap.add_argument("--json", help="输出完整 QC JSON 路径（平台作业下缺省写到 $PF_JOB_OUT/mv_dt_qc.json）")
    ap.add_argument("--plots-dir", help="输出诊断 PNG 图目录（平台作业下缺省写到 $PF_JOB_OUT）")
    a = ap.parse_args(argv)

    job_out = os.environ.get("PF_JOB_OUT")
    out_json = a.json or (os.path.join(job_out, "mv_dt_qc.json") if job_out else None)
    plots_dir = a.plots_dir or (job_out if job_out else None)

    tmp_ctx = None
    try:
        manifest_path = a.manifest
        if not manifest_path and a.manifest_job:
            jobs_dir = os.environ.get("HG_JOBS_DIR")
            if not jobs_dir:
                raise ValueError("--manifest-job 需要环境变量 HG_JOBS_DIR")
            manifest_path = str(Path(jobs_dir) / a.manifest_job / "out" / PurePosixPath(a.manifest_rel))
        if manifest_path:
            records, meta = discover_from_manifest(manifest_path, a.archive_root, a.job_root)
        elif a.input:
            p = Path(a.input)
            if p.is_file() and tarfile.is_tarfile(p):
                tmp_ctx = tempfile.TemporaryDirectory(prefix="mv_dt_qc-")
                with tarfile.open(p) as tf:
                    tf.extractall(tmp_ctx.name)
                extracted = Path(tmp_ctx.name)
                # tar 可能顶层包了一层版本目录
                subs = [d for d in extracted.iterdir() if d.is_dir()]
                target = subs[0] if len(subs) == 1 and not (extracted / "dataset-manifest.json").exists() else extracted
                records, meta = discover_from_frame_dir(target)
            elif p.is_dir():
                if list(p.glob("*/frame.json")):
                    records, meta = discover_from_frame_dir(p)
                else:
                    records, meta = discover_from_raw_burst(p)
            else:
                raise ValueError(f"输入路径不存在或不支持: {p}")
        else:
            ap.error("请提供输入目录/tar，或提供 --manifest / --manifest-job")

        res = run_qc(
            records, meta, tier=a.tier, stride=a.stride,
            max_pairs=a.max_pairs, frame_range=parse_range(a.frame_range),
            plots_dir=plots_dir,
        )
        summary_view = {k: v for k, v in res.items() if k != "pairs"}
        print(json.dumps(summary_view, ensure_ascii=False, indent=2))
        if out_json:
            Path(out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(out_json).write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 0 if res["verdict"]["overall_pass"] else 1
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    sys.exit(main())
