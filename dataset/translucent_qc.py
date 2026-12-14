#!/usr/bin/env python3
"""检测「镜头贴近角色导致的半透明（抖动/镂空）帧」并生成 20 帧对比预览。

原理：
  原神在镜头贴近角色时，G-buffer / 深度 pass 会对角色做屏幕空间有序抖动（Bayer 镂空），
  而运动矢量 pass 仍画出完整的角色动态物体掩码（motion_vectors EXR 的 B 通道 = 1）。
  因此在动态物体内部（4 邻域均在动态掩码内的像素 m_in）：
  - 正常不透明角色（哪怕镜头很近、占比 >10%）：深度表面连续平滑，离散拉普拉斯
    |d - (up + dn + lt + rt) / 4| 几乎为 0（仅自遮挡边界约 0.0%–0.5% 像素 > 0.005）。
  - 半透明抖动角色（从稀疏点阵到棋盘格）：保留像素落在角色近深度、镂空像素穿透到背景远深度，
    大面积内部像素出现显著深度拉普拉斯跳变（实测约 10%–94% 像素 > 0.005）。
  仅依赖 depth 与 motion_vectors（B 通道），多机位 beauty、4K 与连续序列连拍通用。

用法（中心机平台实验作业）：
  pf-node --experiment <提交> --research gi-native-multires-20261125 --device-access none \\
    --label "半透明帧信号检测" --detach \\
    experiment dataset/translucent_qc.py --result gi-native-beauty-multiscene-20261214-compact --out @out

本地或指定清单：
  python3 dataset/translucent_qc.py --manifest dataset-manifest.json --archive /path/to/archive --out out/
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
import read_frame  # noqa: E402

TAG_TRANSLUCENT = "near_camera_translucent"
DEFAULT_LAP_EPS = 0.005
DEFAULT_THRESHOLD = 0.05
DEFAULT_MIN_INTERIOR = 200
REF_RE = re.compile(r"(?:job:([0-9a-f]{12})|archive):(.+)\Z")


def safe_frame_name(entry, index):
    job, frame = entry.get("job"), entry.get("frame")
    if isinstance(job, str) and frame is not None:
        s = re.sub(r"[^A-Za-z0-9_.-]", "_", str(frame))[:64]
        return f"{job[:8]}-{s}"
    return f"frame-{index:04d}"


def resolve_ref_path(ref_str, *, archive_root=None, jobs_dir=None):
    m = REF_RE.match(ref_str or "")
    if m is None:
        p = Path(ref_str)
        if p.is_file():
            return p
        raise FileNotFoundError(f"无法解析文件路径引用：{ref_str!r}")
    jid, rel = m.group(1), m.group(2)
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise ValueError(f"非法相对路径：{ref_str!r}")
    if jid is None:
        if archive_root is None:
            raise ValueError("引用了 archive: 路径，但未设置 --archive 或 HG_DATASET_ARCHIVE")
        return Path(archive_root) / rel_path
    if jobs_dir is None:
        raise ValueError("引用了 job: 路径，但未设置 --jobs-dir 或 HG_JOBS_DIR")
    return Path(jobs_dir) / jid / "out" / rel_path


def resolve_manifest_from_result(result_id, data_root, jobs_dir):
    """Read dataset-manifest path for a registered result_id from center's read-only results index."""
    db_path = Path(data_root) / "_results" / "index.sqlite3"
    if not db_path.is_file():
        raise FileNotFoundError(f"未找到结果索引库：{db_path}")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10)
    try:
        row = conn.execute(
            "SELECT manifest FROM results WHERE result_id = ?",
            (result_id,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        raise KeyError(f"结果不存在：{result_id}")
    reg_manifest = json.loads(row[0])
    sources = reg_manifest.get("sources") or []
    src = next((s for s in sources if isinstance(s, dict) and s.get("name") == "dataset-manifest"), None)
    if src is None or src.get("kind") != "job_output":
        raise ValueError(f"结果 {result_id} 缺少 job_output 类型的 dataset-manifest 来源")
    manifest_path = Path(jobs_dir) / src["job_id"] / "out" / src["path"]
    if not manifest_path.is_file():
        raise FileNotFoundError(f"未找到清单文件：{manifest_path}")
    return manifest_path, reg_manifest


def choose_tier(tiers, preferred=None):
    if preferred and preferred in tiers:
        return preferred
    # Pick lowest resolution tier with both depth and motion_vectors (fast and preserves native dither).
    candidates = []
    for name, chs in tiers.items():
        if "depth" in chs and "motion_vectors" in chs:
            sz = chs["depth"].get("size") or [0, 0]
            candidates.append((int(sz[1]) * int(sz[0]), name))
    if not candidates:
        raise ValueError(f"档位缺少 depth 或 motion_vectors：{list(tiers.keys())}")
    candidates.sort()
    return candidates[0][1]


def score_arrays(depth, dynamic_mask, *, lap_eps=DEFAULT_LAP_EPS, threshold=DEFAULT_THRESHOLD,
                 min_interior=DEFAULT_MIN_INTERIOR):
    """Compute translucent / dither signal metrics from reverse-Z depth (H, W) and bool dynamic mask (H, W)."""
    depth = np.asarray(depth, dtype=np.float32)
    mask = np.asarray(dynamic_mask, dtype=bool)
    if depth.shape != mask.shape or depth.ndim != 2:
        raise ValueError(f"depth {depth.shape} 与 dynamic_mask {mask.shape} 尺寸不匹配")
    h, w = depth.shape
    dyn_pixels = int(mask.sum())
    dyn_area_frac = float(dyn_pixels / (h * w)) if (h * w) else 0.0
    if dyn_pixels == 0:
        return {
            "dyn_pixels": 0,
            "dyn_area_frac": 0.0,
            "interior_pixels": 0,
            "dyn_y_median": None,
            "depth_dyn_p50": None,
            "depth_dyn_p90": None,
            "depth_ring_p50": None,
            "lap_frac_002": 0.0,
            "lap_frac_005": 0.0,
            "lap_frac_010": 0.0,
            "lap_count_005": 0,
            "lap_p90": 0.0,
            "depth_cb_mean": 0.0,
            "depth_cb_frac_010": 0.0,
            "ghost_candidate": False,
            "translucent": False,
        }

    # Interior dynamic pixels (all 4 cardinal neighbors inside dynamic mask) exclude 1-px outer silhouette.
    m_in = (
        mask
        & np.pad(mask[:-1, :], ((1, 0), (0, 0)))
        & np.pad(mask[1:, :], ((0, 1), (0, 0)))
        & np.pad(mask[:, :-1], ((0, 0), (1, 0)))
        & np.pad(mask[:, 1:], ((0, 0), (0, 1)))
    )
    interior_pixels = int(m_in.sum())

    up = np.pad(depth[:-1, :], ((1, 0), (0, 0)), mode="edge")
    dn = np.pad(depth[1:, :], ((0, 1), (0, 0)), mode="edge")
    lt = np.pad(depth[:, :-1], ((0, 0), (1, 0)), mode="edge")
    rt = np.pad(depth[:, 1:], ((0, 0), (0, 1)), mode="edge")
    lap = np.abs(depth - 0.25 * (up + dn + lt + rt))

    if interior_pixels > 0:
        lap_in = lap[m_in]
        lap_frac_002 = float((lap_in > 0.002).mean())
        lap_frac_005 = float((lap_in > lap_eps).mean())
        lap_frac_010 = float((lap_in > 0.010).mean())
        lap_count_005 = int((lap_in > lap_eps).sum())
        lap_p90 = float(np.percentile(lap_in, 90))
    else:
        lap_frac_002 = lap_frac_005 = lap_frac_010 = lap_p90 = 0.0
        lap_count_005 = 0

    # 2x2 checkerboard kernel inside dynamic mask
    m2 = mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:]
    if m2.any():
        dk = np.abs(depth[:-1, :-1] - depth[:-1, 1:] - depth[1:, :-1] + depth[1:, 1:])
        dk_m = dk[m2]
        depth_cb_mean = float(dk_m.mean())
        depth_cb_frac_010 = float((dk_m > 0.010).mean())
    else:
        depth_cb_mean = 0.0
        depth_cb_frac_010 = 0.0

    ys = np.where(mask)[0]
    dyn_y_median = float(np.median(ys) / h)
    d_dyn = depth[mask]
    depth_dyn_p50 = float(np.median(d_dyn))
    depth_dyn_p90 = float(np.percentile(d_dyn, 90))

    # Background ring just outside dynamic mask (checks for 100%-discarded ghost silhouettes).
    dil = mask.copy()
    for _ in range(3):
        dil = (
            dil
            | np.pad(dil[:-1, :], ((1, 0), (0, 0)))
            | np.pad(dil[1:, :], ((0, 1), (0, 0)))
            | np.pad(dil[:, :-1], ((0, 0), (1, 0)))
            | np.pad(dil[:, 1:], ((0, 0), (0, 1)))
        )
    ring = dil & (~mask)
    depth_ring_p50 = float(np.median(depth[ring])) if ring.any() else None
    ghost_candidate = bool(
        dyn_area_frac >= 0.04
        and lap_frac_005 < threshold
        and depth_ring_p50 is not None
        and (depth_dyn_p90 - depth_ring_p50) < 0.015
    )

    translucent = bool(interior_pixels >= min_interior and lap_frac_005 >= threshold)
    return {
        "dyn_pixels": dyn_pixels,
        "dyn_area_frac": round(dyn_area_frac, 6),
        "interior_pixels": interior_pixels,
        "dyn_y_median": round(dyn_y_median, 4),
        "depth_dyn_p50": round(depth_dyn_p50, 5),
        "depth_dyn_p90": round(depth_dyn_p90, 5),
        "depth_ring_p50": round(depth_ring_p50, 5) if depth_ring_p50 is not None else None,
        "lap_frac_002": round(lap_frac_002, 6),
        "lap_frac_005": round(lap_frac_005, 6),
        "lap_frac_010": round(lap_frac_010, 6),
        "lap_count_005": lap_count_005,
        "lap_p90": round(lap_p90, 6),
        "depth_cb_mean": round(depth_cb_mean, 6),
        "depth_cb_frac_010": round(depth_cb_frac_010, 6),
        "ghost_candidate": ghost_candidate,
        "translucent": translucent,
    }


def _score_one_task(task):
    idx, name, tier_name, depth_item, mv_item, depth_path, mv_path, lap_eps, threshold, min_interior = task
    try:
        if not Path(depth_path).is_file():
            return {"index": idx, "name": name, "tier": tier_name, "unreadable": f"missing depth: {Path(depth_path).name}"}
        if not Path(mv_path).is_file():
            return {"index": idx, "name": name, "tier": tier_name, "unreadable": f"missing motion_vectors: {Path(mv_path).name}"}
        d_item = {**depth_item, "file": Path(depth_path).name}
        m_item = {**mv_item, "file": Path(mv_path).name}
        depth = read_frame.read_file("depth", d_item, depth_path)
        mask = read_frame.read_dynamic_mask(m_item, mv_path)
        metrics = score_arrays(depth, mask, lap_eps=lap_eps, threshold=threshold, min_interior=min_interior)
        return {"index": idx, "name": name, "tier": tier_name, **metrics}
    except Exception as exc:
        return {"index": idx, "name": name, "tier": tier_name, "unreadable": str(exc)}


def select_preview_frames(results, count=10):
    """Select `count` translucent frames (half closest to threshold from above + half spanning to strongest)
    and `count` normal frames closest to threshold from below."""
    positives = sorted(
        [r for r in results if r["translucent"]],
        key=lambda r: (r["lap_frac_005"], r["depth_cb_mean"]),
    )
    negatives = sorted(
        [r for r in results if not r["translucent"]],
        key=lambda r: (r["lap_frac_005"], r["depth_cb_mean"]),
        reverse=True,
    )
    if len(positives) <= count:
        pos_pick = list(reversed(positives))
    else:
        near_n = min(count // 2, len(positives))
        near = positives[:near_n]
        rest = positives[near_n:]
        spread_n = count - near_n
        idxs = np.linspace(0, len(rest) - 1, spread_n, dtype=int)
        spread = [rest[int(i)] for i in idxs]
        # Show strongest -> mildest above threshold for easy scanning
        pos_pick = list(reversed(near + spread))
    neg_pick = negatives[:count]
    return pos_pick, neg_pick


def render_contact_sheet(title, items, color_paths, out_path, *, cols=2, thumb_w=540, thumb_h=244):
    """Render a resized color-only labeled contact sheet PNG."""
    if not items:
        return None
    rows = (len(items) + cols - 1) // cols
    header_h = 34
    sheet = Image.new("RGB", (thumb_w * cols, header_h + thumb_h * rows), (18, 20, 24))
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 9), title, fill=(240, 244, 248))
    for i, item in enumerate(items):
        cx = (i % cols) * thumb_w
        cy = header_h + (i // cols) * thumb_h
        cpath = color_paths[item["name"]]
        with Image.open(cpath) as im:
            rgb = im.convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        sheet.paste(rgb, (cx, cy))
        badge_bg = (160, 32, 32) if item["translucent"] else (24, 92, 52)
        tag = "TRANSLUCENT" if item["translucent"] else "NORMAL"
        label = (
            f"#{i + 1} {tag} {item['name']} | "
            f"lap={item['lap_frac_005']*100:.1f}% cb={item['depth_cb_mean']:.4f} "
            f"area={item['dyn_area_frac']*100:.1f}% d90={item['depth_dyn_p90'] or 0:.2f}"
        )
        draw.rectangle([cx, cy, cx + thumb_w, cy + 20], fill=(0, 0, 0))
        draw.rectangle([cx, cy, cx + 6, cy + 20], fill=badge_bg)
        draw.text((cx + 10, cy + 4), label, fill=(255, 245, 160) if item["translucent"] else (210, 245, 220))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, optimize=True)
    return out_path


def render_combined_20(pos_pick, neg_pick, color_paths, out_path, *, thumb_w=520, thumb_h=235):
    """Side-by-side 10 rows x 2 columns: left = translucent (10), right = borderline normal (10)."""
    rows = max(len(pos_pick), len(neg_pick))
    if rows == 0:
        return None
    header_h = 36
    gap = 8
    w = thumb_w * 2 + gap
    h = header_h + thumb_h * rows
    sheet = Image.new("RGB", (w, h), (18, 20, 24))
    draw = ImageDraw.Draw(sheet)
    draw.rectangle([0, 0, thumb_w, header_h], fill=(120, 28, 28))
    draw.text((10, 10), f"LEFT: TRANSLUCENT ({len(pos_pick)} frames)", fill=(255, 245, 200))
    draw.rectangle([thumb_w + gap, 0, w, header_h], fill=(22, 84, 48))
    draw.text((thumb_w + gap + 10, 10), f"RIGHT: BORDERLINE NORMAL ({len(neg_pick)} frames)", fill=(220, 250, 230))
    for r in range(rows):
        cy = header_h + r * thumb_h
        for col, group in ((0, pos_pick), (1, neg_pick)):
            if r >= len(group):
                continue
            item = group[r]
            cx = col * (thumb_w + gap)
            with Image.open(color_paths[item["name"]]) as im:
                rgb = im.convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            sheet.paste(rgb, (cx, cy))
            label = (
                f"{item['name']} | lap={item['lap_frac_005']*100:.2f}% "
                f"cb={item['depth_cb_mean']:.4f} area={item['dyn_area_frac']*100:.1f}% "
                f"d90={item['depth_dyn_p90'] or 0:.2f}"
            )
            draw.rectangle([cx, cy, cx + thumb_w, cy + 20], fill=(0, 0, 0))
            draw.text((cx + 6, cy + 4), label, fill=(255, 240, 150) if col == 0 else (205, 245, 215))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, optimize=True)
    return out_path


def build_histogram(results):
    bins = [
        ("0.000", lambda v: v == 0.0),
        ("(0, 0.005)", lambda v: 0.0 < v < 0.005),
        ("[0.005, 0.01)", lambda v: 0.005 <= v < 0.01),
        ("[0.01, 0.02)", lambda v: 0.01 <= v < 0.02),
        ("[0.02, 0.05)", lambda v: 0.02 <= v < 0.05),
        ("[0.05, 0.10)", lambda v: 0.05 <= v < 0.10),
        ("[0.10, 0.25)", lambda v: 0.10 <= v < 0.25),
        ("[0.25, 0.50)", lambda v: 0.25 <= v < 0.50),
        ("[0.50, 1.00]", lambda v: v >= 0.50),
    ]
    out = {}
    for label, pred in bins:
        out[label] = sum(1 for r in results if pred(r["lap_frac_005"]))
    return out


def analyze_manifest(manifest_path, *, archive_root=None, jobs_dir=None, preferred_tier=None,
                     lap_eps=DEFAULT_LAP_EPS, threshold=DEFAULT_THRESHOLD,
                     min_interior=DEFAULT_MIN_INTERIOR, workers=None):
    dm = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    frames = dm.get("frames") or []
    tasks = []
    color_paths = {}
    for idx, entry in enumerate(frames, 1):
        name = safe_frame_name(entry, idx)
        tier_name = choose_tier(entry["tiers"], preferred=preferred_tier)
        chs = entry["tiers"][tier_name]
        depth_path = resolve_ref_path(chs["depth"]["path"], archive_root=archive_root, jobs_dir=jobs_dir)
        mv_path = resolve_ref_path(chs["motion_vectors"]["path"], archive_root=archive_root, jobs_dir=jobs_dir)
        if "tonemapped" in chs:
            color_paths[name] = resolve_ref_path(chs["tonemapped"]["path"], archive_root=archive_root, jobs_dir=jobs_dir)
        tasks.append((
            idx - 1, name, tier_name, chs["depth"], chs["motion_vectors"],
            str(depth_path), str(mv_path), lap_eps, threshold, min_interior,
        ))
    w = workers or min(8, os.cpu_count() or 1)
    if w <= 1 or len(tasks) <= 4:
        results = [_score_one_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=w) as ex:
            results = list(ex.map(_score_one_task, tasks, chunksize=8))
    return dm, results, color_paths


def main(argv=None):
    ap = argparse.ArgumentParser(description="检测镜头贴近角色导致的半透明（抖动/镂空）帧并出 20 帧对比预览")
    ap.add_argument("--result", help="已登记数据集 result_id（在中心机经 HG_DATA_ROOT / HG_JOBS_DIR 自动定位清单）")
    ap.add_argument("--manifest", type=Path, help="dataset-manifest.json 路径（与 --result 二选一）")
    ap.add_argument("--archive", type=Path, default=None, help="数据集存档根目录（默认读 HG_DATASET_ARCHIVE）")
    ap.add_argument("--data-root", type=Path, default=None, help="节点数据根目录（默认读 HG_DATA_ROOT）")
    ap.add_argument("--jobs-dir", type=Path, default=None, help="节点作业目录（默认读 HG_JOBS_DIR）")
    ap.add_argument("--tier", default=None, help="指定检测档位（默认取含 depth+motion_vectors 的最低档，如 1194x540）")
    ap.add_argument("--lap-eps", type=float, default=DEFAULT_LAP_EPS, help=f"深度拉普拉斯跳变阈值（默认 {DEFAULT_LAP_EPS}）")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help=f"判定半透明的内部像素跳变占比阈值（默认 {DEFAULT_THRESHOLD}）")
    ap.add_argument("--min-interior", type=int, default=DEFAULT_MIN_INTERIOR, help=f"最小动态掩码内部像素数（默认 {DEFAULT_MIN_INTERIOR}）")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="并行进程数")
    ap.add_argument("--preview-count", type=int, default=10, help="每组抽样预览帧数（默认 10，合计 20 帧）")
    ap.add_argument("--out", type=Path, default=None, help="输出目录（默认读 PF_JOB_OUT 或当前目录）")
    args = ap.parse_args(argv)

    data_root = args.data_root or (Path(os.environ["HG_DATA_ROOT"]) if os.environ.get("HG_DATA_ROOT") else None)
    jobs_dir = args.jobs_dir or (Path(os.environ["HG_JOBS_DIR"]) if os.environ.get("HG_JOBS_DIR") else None)
    archive_root = args.archive or (Path(os.environ["HG_DATASET_ARCHIVE"]) if os.environ.get("HG_DATASET_ARCHIVE") else None)
    out_dir = args.out or Path(os.environ.get("PF_JOB_OUT") or ".")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.manifest is not None:
        manifest_path = args.manifest
    elif args.result:
        if data_root is None or jobs_dir is None:
            ap.error("--result 需要 HG_DATA_ROOT 与 HG_JOBS_DIR（或显式传 --data-root / --jobs-dir）")
        manifest_path, _ = resolve_manifest_from_result(args.result, data_root, jobs_dir)
    else:
        ap.error("必须指定 --result 或 --manifest")

    t0 = time.monotonic()
    dm, results, color_paths = analyze_manifest(
        manifest_path,
        archive_root=archive_root,
        jobs_dir=jobs_dir,
        preferred_tier=args.tier,
        lap_eps=args.lap_eps,
        threshold=args.threshold,
        min_interior=args.min_interior,
        workers=args.workers,
    )
    elapsed_s = round(time.monotonic() - t0, 2)

    readable = [r for r in results if not r.get("unreadable")]
    unreadable = [r for r in results if r.get("unreadable")]
    positives = [r for r in readable if r["translucent"]]
    negatives = [r for r in readable if not r["translucent"]]
    ghosts = [r for r in readable if r["ghost_candidate"]]
    pos_pick, neg_pick = select_preview_frames(readable, count=args.preview_count)

    previews = {}
    if color_paths and args.preview_count > 0:
        avail_color = {k: v for k, v in color_paths.items() if Path(v).is_file()}
        pos_draw = [r for r in pos_pick if r["name"] in avail_color]
        neg_draw = [r for r in neg_pick if r["name"] in avail_color]
        ghost_draw = [r for r in ghosts[:10] if r["name"] in avail_color]
        if pos_draw:
            p1 = render_contact_sheet(
                f"TRANSLUCENT ({len(pos_draw)} of {len(positives)}) — {args.result or manifest_path.name}",
                pos_draw, avail_color, out_dir / "preview_translucent_10.png",
            )
            if p1:
                previews["translucent_10"] = p1.name
        if neg_draw:
            p2 = render_contact_sheet(
                f"BORDERLINE NORMAL (top {len(neg_draw)} below threshold {args.threshold}) — {args.result or manifest_path.name}",
                neg_draw, avail_color, out_dir / "preview_borderline_normal_10.png",
            )
            if p2:
                previews["borderline_normal_10"] = p2.name
        if pos_draw or neg_draw:
            p3 = render_combined_20(
                pos_draw, neg_draw, avail_color, out_dir / "preview_20_comparison.png",
            )
            if p3:
                previews["comparison_20"] = p3.name
        if ghost_draw:
            p4 = render_contact_sheet(
                f"GHOST CANDIDATES ({len(ghost_draw)} of {len(ghosts)})",
                ghost_draw, avail_color, out_dir / "preview_ghost_candidates.png",
            )
            if p4:
                previews["ghost_candidates"] = p4.name

    report = {
        "schema": "hgamey/translucent-qc@1",
        "result_id": args.result,
        "dataset": dm.get("dataset"),
        "version": dm.get("version"),
        "params": {
            "tier": results[0]["tier"] if results else args.tier,
            "lap_eps": args.lap_eps,
            "threshold": args.threshold,
            "min_interior": args.min_interior,
            "tag": TAG_TRANSLUCENT,
        },
        "elapsed_s": elapsed_s,
        "summary": {
            "total_frames": len(results),
            "readable_frames": len(readable),
            "unreadable_frames": len(unreadable),
            "translucent_count": len(positives),
            "translucent_ratio": round(len(positives) / max(1, len(readable)), 5),
            "normal_count": len(negatives),
            "ghost_candidate_count": len(ghosts),
            "max_normal_lap_frac_005": max((r["lap_frac_005"] for r in negatives), default=0.0),
            "min_translucent_lap_frac_005": min((r["lap_frac_005"] for r in positives), default=None),
        },
        "histogram_lap_frac_005": build_histogram(readable),
        "previews": previews,
        "preview_translucent": pos_pick,
        "preview_borderline_normal": neg_pick,
        "unreadable_frames": unreadable,
        "ghost_candidates": ghosts[:30],
        "top_translucent": sorted(positives, key=lambda r: r["lap_frac_005"], reverse=True)[:30],
        "weakest_translucent": sorted(positives, key=lambda r: r["lap_frac_005"])[:30],
        "borderline_normal": sorted(negatives, key=lambda r: r["lap_frac_005"], reverse=True)[:30],
        "frames": readable,
    }
    report_path = out_dir / "translucent_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    s = report["summary"]
    print(
        f"DONE {args.result or manifest_path.name}: {s['readable_frames']}/{s['total_frames']} readable "
        f"(unreadable={s['unreadable_frames']}) in {elapsed_s}s | "
        f"translucent={s['translucent_count']} ({s['translucent_ratio']*100:.2f}%) | "
        f"max_normal={s['max_normal_lap_frac_005']:.4f} | min_translucent={s['min_translucent_lap_frac_005']} | "
        f"ghosts={s['ghost_candidate_count']}",
        flush=True,
    )
    print("Histogram lap_frac_005:", json.dumps(report["histogram_lap_frac_005"], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
