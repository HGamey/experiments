#!/usr/bin/env python3
"""cross_tier_align.py — 逐帧跨档像素对齐核对（只读，不产生数据）。

对每个数据集抽约 N 帧，把每一档相对参考档（默认 1080 那一档）比较，报告各档相对参考档的偏移。两种口径:
  1. grid: 和异环/洛克数据集记录同口径。每档取 128x58 归一化网格采样（行列 (2i+1)/256、(2j+1)/116），在 ±1 格
     内找和参考档绝对差之和最小的偏移 [dx, dy]（格；[0, 0] 即对齐）。
  2. phase: 各档先面积平均缩到同一尺寸（参考档的一半），亮度做相位相关，抛物线亚像素插值，偏移折算成参考档像素。
     深度同理（没有深度的数据集只报成品色）。

用法（平台作业，experiments 固定提交）:
  pf-node --experiment <提交> --research <研究> --detach experiment dataset/cross_tier_align.py \\
      --job <结果ID>=<含 dataset-manifest.json 的作业ID> [--job ...] [--frames 10] [--ref-height 1080]
  本地/下载目录: python3 dataset/cross_tier_align.py --dir <含 */frame.json 的目录> [--frames 10]
输出: $PF_JOB_OUT/cross_tier_align.json（每数据集一条，含逐帧逐档偏移与结论）。
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mv_dt_qc as q  # noqa: E402

CHANNELS = ("tonemapped", "depth")


def _tier_h(tier):
    return int(tier.split("x")[1])


def _records_from_manifest(manifest_path, archive_root, jobs_dir):
    doc = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    recs = []
    for entry in doc.get("frames", []):
        tiers = {}
        for tier, chans in (entry.get("tiers") or {}).items():
            if "tonemapped" not in chans:
                continue
            tiers[tier] = {}
            for c in CHANNELS:
                if c in chans:
                    p = q._resolve_manifest_ref(chans[c]["path"], archive_root, {})
                    tiers[tier][c] = {"path": p, "size": tuple(chans[c]["size"])}
        if tiers:
            recs.append({"frame": int(entry["frame"]), "tiers": tiers})
    recs.sort(key=lambda r: r["frame"])
    return recs, doc


def _luma(arr, channel):
    if channel == "depth":
        return arr.astype(np.float64)
    a = arr.astype(np.float64)
    return (a[..., 0] + 2 * a[..., 1] + a[..., 2]) / 4.0


def _grid(plane):
    h, w = plane.shape
    ys = ((2 * np.arange(58) + 1) * h) // 116
    xs = ((2 * np.arange(128) + 1) * w) // 256
    return plane[np.ix_(ys, xs)]


def best_grid_offset(ref, obs):
    best, best_cost = (0, 0), None
    cands = [(0, 0)] + [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y]
    for dx, dy in cands:
        a = ref[1:57, 1:127]
        b = obs[1 + dy:57 + dy, 1 + dx:127 + dx]
        cost = float(np.abs(a - b).sum())
        if best_cost is None or cost < best_cost:
            best, best_cost = (dx, dy), cost
    return best


def _small(plane, size):
    img = Image.fromarray(plane.astype(np.float32), mode="F")
    return np.asarray(img.resize(size, Image.BOX), dtype=np.float64)


def phase_shift(ref, obs):
    """obs 相对 ref 的亚像素平移 (dx, dy)，单位是这两个数组的像素。"""
    ref = ref - ref.mean()
    obs = obs - obs.mean()
    win = np.outer(np.hanning(ref.shape[0]), np.hanning(ref.shape[1]))
    fa, fb = np.fft.fft2(ref * win), np.fft.fft2(obs * win)
    cross = fa * np.conj(fb)
    cross /= np.abs(cross) + 1e-12
    r = np.fft.ifft2(cross).real
    iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)
    h, w = r.shape

    def refine(m1, c, p1):
        d = m1 - 2 * c + p1
        return 0.0 if abs(d) < 1e-12 else 0.5 * (m1 - p1) / d

    sx = ix + refine(r[iy, (ix - 1) % w], r[iy, ix], r[iy, (ix + 1) % w])
    sy = iy + refine(r[(iy - 1) % h, ix], r[iy, ix], r[(iy + 1) % h, ix])
    if sx > w / 2:
        sx -= w
    if sy > h / 2:
        sy -= h
    return float(sx), float(sy)


def check_frame(rec, ref_h, base):
    """返回 {通道: {档: {grid:[dx,dy], phase_px:[dx,dy]}}}；phase 单位是参考档像素。"""
    tiers = sorted(rec["tiers"], key=_tier_h)
    ref_tier = next((t for t in tiers if _tier_h(t) == ref_h), None)
    if ref_tier is None:
        return None
    out = {}
    for ch in CHANNELS:
        if ch not in rec["tiers"][ref_tier]:
            continue
        planes = {}
        for t in tiers:
            if ch not in rec["tiers"][t]:
                continue
            item = rec["tiers"][t][ch]
            planes[t] = _luma(q.read_channel_array(ch, item["path"], item["size"]), ch)
        rw, rh = planes[ref_tier].shape[1], planes[ref_tier].shape[0]
        size = (rw // 2, rh // 2)
        ref_small = _small(planes[ref_tier], size)
        ref_grid = _grid(planes[ref_tier])
        res = {}
        for t, pl in planes.items():
            if t == ref_tier:
                continue
            gx, gy = best_grid_offset(ref_grid, _grid(pl))
            sx, sy = phase_shift(ref_small, _small(pl, size))
            res[t] = {"grid": [gx, gy], "phase_px": [round(2 * sx, 3), round(2 * sy, 3)]}
        out[ch] = res
    return out


def pick(recs, n):
    if len(recs) <= n:
        return recs
    idx = np.linspace(0, len(recs) - 1, n).round().astype(int)
    return [recs[i] for i in dict.fromkeys(idx.tolist())]


def summarize(frames, tol_px):
    s = {}
    for f in frames:
        for ch, tiers in (f["result"] or {}).items():
            for t, r in tiers.items():
                d = s.setdefault(f"{ch}/{t}", {"grid_nonzero": 0, "n": 0, "max_abs_px": 0.0, "grid_nonzero_frames": []})
                d["n"] += 1
                if r["grid"] != [0, 0]:
                    d["grid_nonzero"] += 1
                    d["grid_nonzero_frames"].append(f["frame"])
                d["max_abs_px"] = round(max(d["max_abs_px"], abs(r["phase_px"][0]), abs(r["phase_px"][1])), 3)
    for d in s.values():
        d["aligned"] = d["grid_nonzero"] == 0 and d["max_abs_px"] <= tol_px
    return s


def run_dataset(name, recs, n, ref_h, tol_px):
    frames = []
    for rec in pick(recs, n):
        try:
            res = check_frame(rec, ref_h, None)
            frames.append({"frame": rec["frame"], "result": res})
        except Exception as exc:  # 单帧读不了就记下来，不吞
            frames.append({"frame": rec["frame"], "result": None, "error": f"{type(exc).__name__}: {exc}"})
    summary = summarize([f for f in frames if f["result"]], tol_px)
    errors = [f for f in frames if f.get("error")]
    return {"dataset": name, "frames_total": len(recs), "frames_checked": len(frames), "ref_height": ref_h,
            "errors": len(errors), "summary": summary, "frames": frames,
            "all_aligned": bool(summary) and not errors and all(v["aligned"] for v in summary.values())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", action="append", default=[], help="<结果ID>=<含 dataset-manifest.json 的作业ID>")
    ap.add_argument("--dir", action="append", default=[], help="含 */frame.json 的目录")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--ref-height", type=int, default=1080)
    ap.add_argument("--tol-px", type=float, default=0.5, help="phase 偏移合格线（参考档像素）")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    jobs_dir, archive = os.environ.get("HG_JOBS_DIR"), os.environ.get("HG_DATASET_ARCHIVE")
    results = []
    for spec in a.job:
        rid, job = spec.split("=", 1)
        if not jobs_dir:
            sys.exit("--job 需要 HG_JOBS_DIR（平台 experiment 作业里才有）")
        recs, _ = _records_from_manifest(Path(jobs_dir) / job / "out" / "dataset-manifest.json", archive, jobs_dir)
        results.append(run_dataset(rid, recs, a.frames, a.ref_height, a.tol_px))
        print(rid, "all_aligned=", results[-1]["all_aligned"], results[-1]["summary"], flush=True)
    for d in a.dir:
        recs, meta = q.discover_from_frame_dir(d)
        recs = [{"frame": r["frame"], "tiers": {t: {c: v for c, v in ch.items() if c in CHANNELS} for t, ch in r["tiers"].items()}} for r in recs]
        results.append(run_dataset(meta.get("dataset") or str(d), recs, a.frames, a.ref_height, a.tol_px))
        print(d, "all_aligned=", results[-1]["all_aligned"], results[-1]["summary"], flush=True)
    out = a.json or os.path.join(os.environ.get("PF_JOB_OUT", "."), "cross_tier_align.json")
    Path(out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("written", out)
    sys.exit(0 if all(r["all_aligned"] for r in results) else 3)


if __name__ == "__main__":
    main()
