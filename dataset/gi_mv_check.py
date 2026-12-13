#!/usr/bin/env python3
"""原神连拍的运动矢量检验 (gi_replay --burst 拉回的 burst/ 目录, 本地跑, 要 numpy/PIL)。

    python3 dataset/gi_mv_check.py <burst 目录> [--json 输出] [--stride K]

每帧每档读三个通道: 成品 (t_a0, RGBA8)、深度 (g_a3, D24S8 的深度, reverse-Z)、运动矢量 (v_a0, A2R10G10B10)。
运动矢量编码: R、G 两个 10 位分量 c, v = sign(c−509)·((c−509)/511.5)², 单位是 UV。

1. 变形检验: 每档用第 t 帧的运动矢量把第 t−1 帧的成品变形到第 t 帧 (双线性), 和第 t 帧比平均绝对误差;
   基线是不变形 (第 t−1 帧原样) 的误差。遮挡掩掉: 同样变形过去的深度和第 t 帧的深度相对差超过 5% 的像素, 以及出界的像素。
   运动矢量的方向 (x/y 哪个分量、正负) 在镜头动得最大的那一对帧的最高档上试 8 种取误差最小的, 之后各档各帧都用它;
   运动矢量中位数不到半个像素的帧对 (镜头还没转起来) 算静止, 不计入比值。
2. 跨档一致: 是最低档整数倍的最高一档 (四档时是 1080) 的运动矢量按整数倍块平均缩到最低档, 和最低档比 (单位: 最低档像素)。
3. 原生比值: 和其他通道一样, 最高档对最低档双三次放大的 Laplacian 方差比 (运动矢量取模长)。
长序列用 --stride K: 每 K 对相邻帧查一对, 跨档每 K 帧查一帧, 均匀覆盖整段。
"""
import argparse
import glob
import itertools
import json
import os
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from beauty_batch import decode_depth, decode_rgba8, lap_var  # noqa: E402

OCCLUSION_REL = 0.05
MOVING_PX = 0.5   # 这一档运动矢量中位数不到半个像素的帧对算静止, 变形检验不计


def decode_mv(raw, w, h):
    """A2R10G10B10 -> (h, w, 2) UV 位移, 行序和 decode_rgba8 一样顶行在前。"""
    word = np.frombuffer(raw, "<u4").reshape(h, w)[::-1]
    out = np.empty((h, w, 2))
    for k, shift in enumerate((20, 10)):
        c = ((word >> shift) & 1023).astype(np.float64) - 509.0
        out[..., k] = np.sign(c) * (c / 511.5) ** 2
    return out



def mv_pixels(raw, w, h):
    """A2R10G10B10 -> (h, w, 2) 本档像素的位移, 屏幕坐标 (行从上往下, x 向右, y 向下): 上一帧位置 = 当前位置 − 它。

    decode_mv 给的是 UV 单位, 行已翻成从上往下, 分量的方向还是 UV 的 (y 向上)。手册 (HGamey/docs 的
    guide/11-data-collection.md 4.4b) 的约定按文件原样的行序 (第 0 行在最下面, y 向上): 上一帧 = 当前 − (vx·W, vy·H)。
    行翻成从上往下后 y' = H − y, 上一帧的 y' = H − (y − vy·H) = y' + vy·H, x 不变, 所以屏幕坐标里的位移是
    (vx·W, −vy·H)。变形检验在实拍连拍上试 8 种取法, 误差最小的就是这一种 (swap_xy=False, sign_x=+1, sign_y=−1)。"""
    v = decode_mv(raw, w, h)
    return np.stack([v[..., 0] * w, -v[..., 1] * h], -1)

def bilinear(img, x, y):
    h, w = img.shape[:2]
    x0 = np.clip(np.floor(x).astype(int), 0, w - 2); y0 = np.clip(np.floor(y).astype(int), 0, h - 2)
    fx = np.clip(x - x0, 0, 1); fy = np.clip(y - y0, 0, 1)
    if img.ndim == 3:
        fx = fx[..., None]; fy = fy[..., None]
    return ((img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy) +
            (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy)


def warp_errors(prev_rgb, cur_rgb, prev_depth, cur_depth, mv, convention):
    """返回 (变形后误差, 不变形基线误差, 参与比较的像素比例)。"""
    h, w = cur_depth.shape
    swap, sx, sy = convention
    vx, vy = (mv[..., 1], mv[..., 0]) if swap else (mv[..., 0], mv[..., 1])
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float64)
    src_x = gx - sx * vx * w
    src_y = gy - sy * vy * h
    inside = (src_x >= 0) & (src_x <= w - 1) & (src_y >= 0) & (src_y <= h - 1)
    warped = bilinear(prev_rgb, src_x, src_y)
    warped_depth = bilinear(prev_depth, src_x, src_y)
    same_surface = np.abs(warped_depth - cur_depth) <= OCCLUSION_REL * np.maximum(cur_depth, 1e-4)
    mask = inside & same_surface
    if not mask.any():
        return float("nan"), float("nan"), 0.0
    err = np.abs(warped - cur_rgb).mean(2)[mask].mean()
    base = np.abs(prev_rgb - cur_rgb).mean(2)[mask].mean()
    return float(err), float(base), float(mask.mean())


def load_frames(directory):
    frames = {}
    for path in glob.glob(os.path.join(directory, "f*_replay_*_a*_*x*.raw")):
        m = re.search(r"f(\d+)_replay_([gtv])_a(\d)_(\d+)x(\d+)\.raw$", path)
        if not m:
            continue
        frame, role, att, w, h = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(5))
        channel = {("t", 0): "tone", ("g", 3): "depth", ("v", 0): "mv"}.get((role, att))
        if channel:
            frames.setdefault(frame, {}).setdefault((w, h), {})[channel] = path
    return frames


def decode(path, channel, w, h):
    raw = open(path, "rb").read()
    if channel == "tone":
        return decode_rgba8(raw, w, h).astype(np.float64)
    if channel == "depth":
        return decode_depth(raw, w, h)
    return decode_mv(raw, w, h)


def native_ratio(top, low, size):
    if top.ndim == 2:
        top3, low3 = np.repeat(top[..., None], 3, 2), np.repeat(low[..., None], 3, 2)
    else:
        top3, low3 = top, low
    lo, hi = float(low3.min()), float(low3.max())
    scale = 255.0 / (hi - lo) if hi > lo else 1.0
    low8 = np.clip((low3 - lo) * scale, 0, 255).astype(np.uint8)
    up = np.asarray(Image.fromarray(low8).resize(size, Image.BICUBIC)).astype(np.float64) / scale + lo
    return lap_var(top3) / max(lap_var(up), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory")
    ap.add_argument("--json")
    ap.add_argument("--stride", type=int, default=1, help="每 K 对相邻帧查一对 (长序列)")
    a = ap.parse_args()
    frames = load_frames(a.directory)
    numbers = sorted(frames)
    tiers = sorted({wh for f in frames.values() for wh in f}, key=lambda wh: wh[1])
    lo, hi = tiers[0], tiers[-1]
    result = {"frames": len(numbers), "tiers": [f"{w}x{h}" for w, h in tiers], "stride": a.stride,
              "pairs": [], "cross_tier": [], "native": []}

    pairs = [(prev, cur) for prev, cur in zip(numbers, numbers[1:]) if cur == prev + 1][::a.stride]

    def load_pair(prev, cur, w, h):
        p, c = frames[prev].get((w, h), {}), frames[cur].get((w, h), {})
        if not all(k in p for k in ("tone", "depth")) or not all(k in c for k in ("tone", "depth", "mv")):
            return None
        return (decode(p["tone"], "tone", w, h), decode(c["tone"], "tone", w, h),
                decode(p["depth"], "depth", w, h), decode(c["depth"], "depth", w, h), decode(c["mv"], "mv", w, h))

    def median_px(mv, w, h):
        return float(np.median(np.hypot(mv[..., 0] * w, mv[..., 1] * h)))

    def drawn(n, wh):   # 连拍里偶尔整帧没画 (成品和深度全 0, 运动矢量是垃圾值; 12-13 4ef5d888ca9a f25766–25768): 不算
        f = frames[n].get(wh, {})
        return "depth" in f and decode(f["depth"], "depth", *wh).max() > 0

    # 方向在镜头动得最大的那一对帧上定 (镜头还没动的帧对, 8 种取法误差一样, 定不出来)
    motion = {}
    for prev, cur in pairs:
        if "mv" in frames[cur].get(hi, {}) and drawn(prev, hi) and drawn(cur, hi):
            motion[cur] = median_px(decode(frames[cur][hi]["mv"], "mv", *hi), *hi)
    if not motion:
        sys.exit("没有带运动矢量的连续帧")
    pick = max(motion, key=motion.get)
    data = load_pair(pick - 1, pick, *hi)
    trials = {conv: warp_errors(*data, conv)[0] for conv in itertools.product((False, True), (1, -1), (1, -1))}
    convention = min(trials, key=lambda k: trials[k] if trials[k] == trials[k] else 1e9)
    result["convention"] = {"frame": pick, "swap_xy": convention[0], "sign_x": convention[1], "sign_y": convention[2],
                            "trial_errors": {str(k): round(v, 3) for k, v in trials.items()}}

    for prev, cur in pairs:
        row = {"frame": cur}
        for (w, h) in tiers:
            data = load_pair(prev, cur, w, h)
            if data is None or not (data[2].max() > 0 and data[3].max() > 0):   # 没画的帧 (见 drawn)
                continue
            err, base, frac = warp_errors(*data, convention)
            moving = median_px(data[4], w, h)
            row[f"{w}x{h}"] = {"warped": round(err, 3), "unwarped": round(base, 3), "ratio": round(err / base, 3) if base else None,
                               "valid": round(frac, 3), "mv_px_median": round(moving, 2), "moving": moving >= MOVING_PX}
        result["pairs"].append(row)
    summary = {}
    for (w, h) in tiers:
        ratios = [r[f"{w}x{h}"]["ratio"] for r in result["pairs"] if r.get(f"{w}x{h}", {}).get("moving")]
        if ratios:
            summary[f"{w}x{h}"] = {"moving_pairs": len(ratios), "ratio_median": round(float(np.median(ratios)), 3),
                                   "ratio_max": round(float(max(ratios)), 3)}
    result["warp_summary"] = summary

    multiples = [t for t in tiers if t != lo and t[1] % lo[1] == 0 and t[0] == lo[0] * (t[1] // lo[1])]
    up = max(multiples, key=lambda t: t[1], default=None)
    result["cross_tier_tiers"] = [f"{w}x{h}" for w, h in (lo, up)] if up else None
    k = up[1] // lo[1] if up else 0
    for n in numbers[::a.stride] if up else []:
        f = frames[n]
        if "mv" in f.get(lo, {}) and "mv" in f.get(up, {}):
            low = decode(f[lo]["mv"], "mv", *lo)
            top = decode(f[up]["mv"], "mv", *up)
            blocks = top.reshape(lo[1], k, lo[0], k, 2)
            down = blocks.mean((1, 3))
            spread = (blocks.std((1, 3)) * np.array([lo[0], lo[1]])).max(-1)   # 块内运动矢量的差 (最低档像素)
            px = np.abs(down - low) * np.array([lo[0], lo[1]])
            diff = px.max(-1)
            flat = spread < 0.1
            mag = np.hypot(low[..., 0] * lo[0], low[..., 1] * lo[1])
            result["cross_tier"].append({"frame": n, "mean_abs_px": round(float(diff.mean()), 4),
                                         "median_abs_px": round(float(np.median(diff)), 4),
                                         "within_quarter_px": round(float((diff < 0.25).mean()), 4),
                                         "flat_mean_abs_px": round(float(diff[flat].mean()), 4) if flat.any() else None,
                                         "flat_frac": round(float(flat.mean()), 3), "mv_px_mean": round(float(mag.mean()), 3)})

    for n in numbers[:: max(1, len(numbers) // 5)]:
        f = frames[n]
        row = {"frame": n}
        for channel in ("tone", "depth", "mv"):
            if channel in f.get(lo, {}) and channel in f.get(hi, {}):
                low, top = decode(f[lo][channel], channel, *lo), decode(f[hi][channel], channel, *hi)
                if channel == "mv":
                    low = np.hypot(low[..., 0] * lo[0], low[..., 1] * lo[1])
                    top = np.hypot(top[..., 0] * lo[0], top[..., 1] * lo[1])
                row[channel] = round(native_ratio(top, low, hi), 2)
        result["native"].append(row)

    print(json.dumps({k: v for k, v in result.items() if k not in ("pairs", "cross_tier", "native")}, ensure_ascii=False))
    for row in result["pairs"]:
        print("warp", row)
    for row in result["cross_tier"]:
        print("cross", row)
    for row in result["native"]:
        print("native", row)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
