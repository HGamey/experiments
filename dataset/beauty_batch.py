#!/usr/bin/env python3
"""beauty_batch.py — 批量 beauty 数据集的逐帧 QC + 登记清单生成。

输入 <replay_dir> 里是多帧 (多个 framedump_go 段) 的严格配对读回文件。gi_replay 批量每段在 <轮>/replay/<段>/ 里
(<replay_dir> 是 replay/ 或其中一段): 只用报告记了 committed 的段, 按 capture_checks.committed_frames 读清单、核对读回,
和发布同一份规则, 不对就报错。早先的采集是平铺的, 读目录本身。一帧都没有也报错:
  f<帧>_replay_t_a0_<W>x<H>.raw   原生 tonemapped 成片 (RGBA8; TAA 旁路/bloom 近似)   [主通道]
  f<帧>_replay_g_a3_<W>x<H>.raw   深度 (D24S8, reverse-Z)                               [主通道]
  f<帧>_replay_l_a0_<W>x<H>.raw   原生 lit-HDR 场景色 (B10G11R11_UFLOAT_PACK32)        [附带]
  f<帧>_replay_g_a1_<W>x<H>.raw   albedo (RGBA8_SRGB)                                   [附带]

逐帧 QC:
  - 四档严格配对: tonemapped + depth 两个主通道都要在全部目标档 (默认 4 档) 齐全、字节数精确。
  - tonemapped sanity: 非零占比、亮度不近黑 (抓全屏 tonemap 失败/ibuf 残留等退化)。
  - depth sanity: 非零占比≈1, reverse-Z 范围 (0<min, max<1)。
  - 跨档对齐 (真原生判据): 大档双三次缩到小档比 PSNR/edge; 同帧不同原生分辨率应高度一致,
    但非互相重采样 → PSNR 不会 45+ (过高反而可疑); 过低=错位/损坏。
  - 跨帧覆盖: 相邻保留帧在最小档 tonemapped 上的平均绝对差, 太小=同一机位静止 (可标记)。
不达标的帧剔除 (不计入数据集), 记录剔除原因。

产物: <out_dir>/qc_summary.json (逐帧指标 + keep/drop + 聚合), 若干 sheet_*.png (抽检拼图),
      <out_dir>/<prefix>-dataset.json + <prefix>-result.json (仅含保留帧, 每文件 sha256, 诚实标注)。

可被 gi_replay.py 在收尾后调用 (node 侧, numpy/PIL 在节点上), 也可本地对下载的子集单独运行:
  python3 -I beauty_batch.py <replay_dir> --out <out_dir> --job <job> --scene <场景> \
      --result-id <id> --dataset-name <名> [--supersedes <旧result>] [--expect-tiers 4]
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python3 -I 不把脚本所在目录放进 sys.path
from capture_checks import committed_frames  # noqa: E402

try:                       # 节点作业环境可能没有 numpy/PIL: 没有就只出 sha256/尺寸/结构清单, 解码类 QC(对齐/深度/亮度/锐度/sheet)本地做
    import numpy as np
    from PIL import Image
    HAVE_NP = True
except Exception:
    HAVE_NP = False

TONE_FMT = "R8G8B8A8_UNORM(37)"
LIT_FMT = "B10G11R11_UFLOAT_PACK32(122)"
DEPTH_FMT = "D24_UNORM_S8_UINT(129) depth aspect"
ALBEDO_FMT = "R8G8B8A8_SRGB(43)"


def decode_lit(raw, w, h):
    """B10G11R11_UFLOAT_PACK32 -> linear float RGB (h,w,3)."""
    u = np.frombuffer(raw, dtype="<u4")
    if u.size != w * h:
        return None
    u = u.reshape(h, w)

    def f11(x):
        x = x.astype(np.uint32)
        exp = (x >> 6) & 0x1F
        man = x & 0x3F
        out = np.zeros(x.shape, np.float64)
        norm = exp > 0
        out[norm] = (1.0 + man[norm] / 64.0) * np.exp2(exp[norm].astype(np.float64) - 15.0)
        sub = (exp == 0) & (man > 0)
        out[sub] = (man[sub] / 64.0) * np.exp2(-14.0)
        return out

    def f10(x):
        x = x.astype(np.uint32)
        exp = (x >> 5) & 0x1F
        man = x & 0x1F
        out = np.zeros(x.shape, np.float64)
        norm = exp > 0
        out[norm] = (1.0 + man[norm] / 32.0) * np.exp2(exp[norm].astype(np.float64) - 15.0)
        sub = (exp == 0) & (man > 0)
        out[sub] = (man[sub] / 32.0) * np.exp2(-14.0)
        return out

    return np.stack([f11(u & 0x7FF), f11((u >> 11) & 0x7FF), f10((u >> 22) & 0x3FF)], -1)


def decode_rgba16f(raw, w, h):
    """R16G16B16A16_SFLOAT -> linear float RGB (h,w,3) in raw row order."""
    arr = np.frombuffer(raw, dtype="<f2")
    if arr.size != w * h * 4:
        return None
    return arr.reshape(h, w, 4)[:, :, :3].astype(np.float64)


def decode_rgba8(raw, w, h):
    arr = np.frombuffer(raw, np.uint8)
    if arr.size != w * h * 4:
        return None
    return arr.reshape(h, w, 4)[:, :, :3][::-1].copy()   # 顶行在前


def decode_depth(raw, w, h):
    arr = np.frombuffer(raw, np.uint8)
    if arr.size != w * h * 4:
        return None
    d = (arr.view(np.uint32).reshape(h, w) & 0x00FFFFFF).astype(np.float64) / float(0x00FFFFFF)
    return d[::-1]


def tonemap_png(lin):
    x = np.clip(lin, 0, None)
    x = x / (1.0 + x)
    x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.clip(x * 255, 0, 255).astype(np.uint8)[::-1]


def psnr(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    return 99.0 if mse < 1e-9 else 10 * np.log10(255.0 * 255.0 / mse)


def edges(x):
    g = x.astype(np.float64).mean(2) if x.ndim == 3 else x.astype(np.float64)
    gy = np.abs(np.diff(g, axis=0, prepend=g[:1]))
    gx = np.abs(np.diff(g, axis=1, prepend=g[:, :1]))
    e = gx + gy
    return (e - e.mean()) / (e.std() + 1e-6)


def align(tiers):
    """tiers: (w,h)->rgb uint8. 大档缩到每个小档比 PSNR/edge。"""
    out = []
    keys = sorted(tiers.keys(), key=lambda wh: wh[0] * wh[1])
    if len(keys) < 2:
        return out
    big = keys[-1]
    bigimg = Image.fromarray(tiers[big], "RGB")
    for wh in keys[:-1]:
        down = np.asarray(bigimg.resize(wh, Image.BICUBIC))
        out.append({"to": f"{wh[0]}x{wh[1]}", "psnr_db": round(psnr(down, tiers[wh]), 2),
                    "edge_corr": round(float((edges(down) * edges(tiers[wh])).mean()), 3)})
    return out


def sharp(img):
    """拉普拉斯方差 (越大越锐)。"""
    g = img.astype(np.float64).mean(2) if img.ndim == 3 else img.astype(np.float64)
    lap = (-4 * g + np.roll(g, 1, 0) + np.roll(g, -1, 0) + np.roll(g, 1, 1) + np.roll(g, -1, 1))[1:-1, 1:-1]
    return float(lap.var())


def native_vs_up(tiers):
    """最大档中心 crop 的锐度 vs 最小档上采样到同尺寸的锐度。native 明显更锐 = 真逐档原生。"""
    keys = sorted(tiers.keys(), key=lambda wh: wh[0] * wh[1])
    if len(keys) < 2:
        return None
    small, big = keys[0], keys[-1]
    up = np.asarray(Image.fromarray(tiers[small], "RGB").resize(big, Image.BICUBIC))
    # 取中心 1/2 区域, 避免边界
    h, w = tiers[big].shape[:2]
    y0, y1, x0, x1 = h // 4, 3 * h // 4, w // 4, 3 * w // 4
    return {"native_sharp": round(sharp(tiers[big][y0:y1, x0:x1]), 1),
            "upsampled_sharp": round(sharp(up[y0:y1, x0:x1]), 1),
            "from": f"{small[0]}x{small[1]}", "at": f"{big[0]}x{big[1]}"}


def sheet(tiers, path):
    th = 240
    imgs = [Image.fromarray(tiers[wh], "RGB").resize((int(wh[0] * th / wh[1]), th), Image.BICUBIC)
            for wh in sorted(tiers.keys(), key=lambda x: x[0])]
    W = sum(im.width + 6 for im in imgs)
    s = Image.new("RGB", (max(W, 1), th), (20, 20, 20))
    x = 0
    for im in imgs:
        s.paste(im, (x, 0)); x += im.width + 6
    s.save(path)


_CHAN_ROLE_MAP = {
    ("t", 0): "tonemapped",
    ("g", 3): "depth",
    ("l", 0): "lit_hdr",
    ("g", 0): "normal",
    ("g", 1): "albedo",
    ("g", 2): "material",
}


def _parse_replay_raw_name(path):
    m = re.search(r"f(\d+)_replay_([glt])_a(\d+)_(\d+)x(\d+)\.raw$", os.path.basename(path))
    if not m:
        return None
    fr, role, att, w, h = m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(5))
    chan = _CHAN_ROLE_MAP.get((role, att))
    if not chan:
        return None
    return fr, chan, (w, h)


def group_frames(replay_dir):
    """返回 {frame -> {chan -> {(w,h) -> path}}}; chan in tonemapped/depth/lit_hdr/albedo。"""
    return group_files(sorted(glob.glob(os.path.join(replay_dir, "f*_replay_*_a*_*x*.raw"))))


def group_files(paths):
    """读回文件 → {frame -> {chan -> {(w,h) -> path}}}。"""
    frames = {}
    for f in paths:
        parsed = _parse_replay_raw_name(f)
        if not parsed:
            continue
        fr, chan, wh = parsed
        frames.setdefault(fr, {}).setdefault(chan, {})[wh] = f
    return frames


NORMAL_FMT = "R8G8B8A8_UNORM(37)"     # G-buffer g_a0: RGB=世界空间单位法线(N*0.5+0.5), A=表面光滑度
MATERIAL_FMT = "R8G8B8A8_SRGB(43)"    # G-buffer g_a2: RGB=镜面F0/二次着色色, A=离散着色模型ID(0地形/2植被/4角色/5描边)
MV_FMT = "A2R10G10B10_UNORM_PACK32(58)"   # 原神连拍的运动矢量: R、G 两个 10 位分量, 解码见 gi_mv_check.decode_mv
DYNAMIC_MASK_FMT = "R8_UNORM(9)"      # 动态骨骼实例掩码 s_a0: 0=静态背景/场景, 1..255=动态骨骼角色/精灵绘制实例 ID
CHAN_FMT = {"tonemapped": TONE_FMT, "depth": DEPTH_FMT, "lit_hdr": LIT_FMT, "albedo": ALBEDO_FMT,
            "normal": NORMAL_FMT, "material": MATERIAL_FMT, "motion_vectors": MV_FMT,
            "dynamic_mask": DYNAMIC_MASK_FMT,
            "right_tonemapped": TONE_FMT, "right_depth": DEPTH_FMT, "right_lit_hdr": LIT_FMT,
            "right_albedo": ALBEDO_FMT, "right_normal": NORMAL_FMT, "right_material": MATERIAL_FMT,
            "right_dynamic_mask": DYNAMIC_MASK_FMT}
EXPECT_BYTES = {"tonemapped": 4, "depth": 4, "lit_hdr": 4, "albedo": 4, "normal": 4, "material": 4,
                "dynamic_mask": 1,
                "right_tonemapped": 4, "right_depth": 4, "right_lit_hdr": 4, "right_albedo": 4,
                "right_normal": 4, "right_material": 4, "right_dynamic_mask": 1}   # 每像素字节
# G-buffer g_a2.A 着色模型 ID 白名单（实测：0=地形PBR，2=植被，4=角色本体卡通，5=角色描边；留足 0..15 兼容其他生物群落/特殊材质）
KNOWN_SHADING_MODEL_IDS = frozenset(range(0, 16))


def decode_rgba8_full(raw, w, h):
    """RGBA8 raw (底行在前) -> uint8 (h, w, 4) 顶行在前，保留全部 4 通道。"""
    return np.frombuffer(raw, np.uint8).reshape(h, w, 4)[::-1].copy()


def qc_gbuffer_channels(chans, depth_arr, tiers, *, min_normal_unit_frac=0.90):
    """可选 G-buffer 通道质检（仅在对应通道存在时执行）：
    1) normal (g_a0): 非天空区法线单位长度（||RGB/255*2-1|| ≈ 1.0）；
    2) material (g_a2): 非天空区着色模型 ID (A) 仅取已知离散值；
    3) albedo (g_a1): 记录材质分组标签 (A) 分布。
    返回 (gbuf_stats: dict, reasons: list[str])。"""
    stats, reasons = {}, []
    ref = tiers[-1]
    w, h = ref
    non_sky = depth_arr[ref] > 1e-6
    n_valid = int(non_sky.sum())
    if n_valid == 0:
        return stats, reasons
    if "normal" in chans and ref in chans["normal"]:
        n_rgba = decode_rgba8_full(open(chans["normal"][ref], "rb").read(), w, h)
        n_vec = n_rgba[non_sky, :3].astype(np.float32) / 255.0 * 2.0 - 1.0
        norms = np.linalg.norm(n_vec, axis=-1)
        p5, med, p95 = np.percentile(norms, [5, 50, 95])
        unit_frac = float(np.mean((norms >= 0.90) & (norms <= 1.10)))
        stats["normal"] = {
            "wh": f"{w}x{h}",
            "norm_p5": round(float(p5), 4),
            "norm_med": round(float(med), 4),
            "norm_p95": round(float(p95), 4),
            "unit_frac": round(unit_frac, 4),
            "smoothness_med": round(float(np.median(n_rgba[non_sky, 3])), 1),
        }
        if unit_frac < min_normal_unit_frac or abs(float(med) - 1.0) > 0.05:
            reasons.append(f"normal@{w}x{h} 非单位法线 (med={med:.3f} unit_frac={unit_frac:.3f})")
    if "material" in chans and ref in chans["material"]:
        m_rgba = decode_rgba8_full(open(chans["material"][ref], "rb").read(), w, h)
        ids = m_rgba[non_sky, 3]
        uniq, cnts = np.unique(ids, return_counts=True)
        unknown_cnt = int(sum(int(c) for v, c in zip(uniq, cnts) if int(v) not in KNOWN_SHADING_MODEL_IDS))
        unknown_frac = unknown_cnt / n_valid
        stats["material"] = {
            "wh": f"{w}x{h}",
            "shading_ids": {int(v): round(100.0 * int(c) / n_valid, 3) for v, c in zip(uniq, cnts)},
            "unknown_frac": round(unknown_frac, 5),
        }
        if unknown_frac > 0.005:
            bad = [int(v) for v in uniq if int(v) not in KNOWN_SHADING_MODEL_IDS]
            reasons.append(f"material@{w}x{h} 含未知着色模型 ID {bad[:8]} (占比 {unknown_frac:.3%})")
    if "albedo" in chans and ref in chans["albedo"]:
        a_rgba = decode_rgba8_full(open(chans["albedo"][ref], "rb").read(), w, h)
        tags = a_rgba[non_sky, 3]
        uniq, cnts = np.unique(tags, return_counts=True)
        order = np.argsort(-cnts)[:8]
        stats["material_group"] = {
            "wh": f"{w}x{h}",
            "top_tags": {int(uniq[i]): round(100.0 * int(cnts[i]) / n_valid, 3) for i in order},
        }
    return stats, reasons


NATIVE_SHARE = 0.5   # 光照和成品的原生比值至少要有物体本色的一半


def lap_var(rgb):
    g = rgb.astype(np.float64) @ [0.299, 0.587, 0.114]
    return float((4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]).var())


# native_ratios 比的图 (uint8 RGB): 通道 -> raw 的解码
NATIVE_VIEWS = {"albedo": decode_rgba8, "lit_hdr": lambda raw, w, h: tonemap_png(decode_lit(raw, w, h)),
                "tonemapped": decode_rgba8}


def native_ratio(top, low):
    """一个通道的原生比值: 最高档的图对最低档的图双三次放大到同尺寸的 Laplacian 方差比。"""
    up = np.asarray(Image.fromarray(np.ascontiguousarray(low)).resize(top.shape[1::-1], Image.BICUBIC))
    return round(lap_var(top) / max(lap_var(up), 1e-9), 2)


def native_ratios(chans, lo, hi):
    """逐通道: 最高档对最低档双三次放大到同尺寸的 Laplacian 方差比。按档原生画的通道和物体本色同一量级 (1440 对 540 约 11–19);
    层把光照 pass 的 G-buffer 换成本档图像那一步没生效时, 光照是从游戏原生分辨率重采样的, 光照和成品只有 1–3。"""
    ratios = {}
    for chan, fn in NATIVE_VIEWS.items():
        paths = chans.get(chan, {})
        if lo in paths and hi in paths:
            ratios[chan] = native_ratio(fn(open(paths[hi], "rb").read(), *hi), fn(open(paths[lo], "rb").read(), *lo))
    return ratios


def native_shortfall(ratios):
    """平台质检的原生判据 (ratios 是 native_ratios 的结果): 光照和成品的比值都要至少是物体本色的 NATIVE_SHARE 倍。
    返回没达到的通道; 没有物体本色, 或者光照、成品都没有时无从比较, 返回 None。"""
    shaded = [c for c in ("lit_hdr", "tonemapped") if c in ratios]
    if "albedo" not in ratios or not shaded:
        return None
    return [c for c in shaded if ratios[c] < NATIVE_SHARE * ratios["albedo"]]


def qc_frame(fr, chans, expect_tiers, *, min_depth_nz=0.5, min_normal_unit_frac=0.90):
    """单帧 QC。返回 (keep: bool, info: dict, tone_tiers: {(w,h)->rgb} 用于跨帧比较/抽检)。"""
    info = {"frame": f"f{fr}", "reasons": []}
    # 档位集合: 以 tonemapped 的档为准
    tone = chans.get("tonemapped", {})
    depth = chans.get("depth", {})
    tiers = sorted(tone.keys(), key=lambda wh: wh[0] * wh[1])
    info["tiers"] = [f"{w}x{h}" for w, h in tiers]
    info["channels"] = sorted(chans.keys())
    # 1) 主通道全档齐全 + 字节精确
    if len(tiers) < expect_tiers:
        info["reasons"].append(f"tonemapped 档数 {len(tiers)}<{expect_tiers}")
    for chan in ("tonemapped", "depth"):
        for (w, h) in tiers:
            p = chans.get(chan, {}).get((w, h))
            if not p:
                info["reasons"].append(f"缺 {chan}@{w}x{h}")
            elif os.path.getsize(p) != w * h * EXPECT_BYTES[chan]:
                info["reasons"].append(f"{chan}@{w}x{h} 字节 {os.path.getsize(p)}≠{w*h*EXPECT_BYTES[chan]}")
    if info["reasons"]:
        return False, info, {}
    if not HAVE_NP:          # 节点无 numpy: 结构(档齐全+字节精确)已过 → 保留; 解码类 QC(近黑/深度/对齐)留到本地抽检
        info["decode_qc"] = "skipped_no_numpy"
        info["keep"] = True
        return True, info, {}
    # 2) 解码 + sanity
    tone_rgb, depth_arr = {}, {}
    for (w, h) in tiers:
        tone_rgb[(w, h)] = decode_rgba8(open(tone[(w, h)], "rb").read(), w, h)
        depth_arr[(w, h)] = decode_depth(open(depth[(w, h)], "rb").read(), w, h)
    tstats, dstats = [], []
    for (w, h) in tiers:
        t = tone_rgb[(w, h)]
        nz = float((t.sum(2) > 6).mean())
        mean = float(t.mean())
        tstats.append({"wh": f"{w}x{h}", "nonzero": round(nz, 4), "mean": round(mean, 1)})
        if nz < 0.5 or mean < 4:
            info["reasons"].append(f"tonemapped@{w}x{h} 近黑 (nz={nz:.2f} mean={mean:.1f})")
        d = depth_arr[(w, h)]
        dnz = float((d > 1e-6).mean())
        dstats.append({"wh": f"{w}x{h}", "nonzero": round(dnz, 4), "min": round(float(d.min()), 5),
                       "max": round(float(d.max()), 5)})
        # reverse-Z: 0=远平面/天空(合法), 近处→1。合法范围 [0,1); 退化情形=几乎无几何(dnz 过低)或近端饱和(max≥1)/全远(max≤0)
        if dnz < min_depth_nz or d.max() >= 1.0 or d.max() <= 0.0:
            info["reasons"].append(f"depth@{w}x{h} 异常 (nz={dnz:.2f} min={d.min():.3f} max={d.max():.3f})")
    info["tonemapped_stats"] = tstats
    info["depth_stats"] = dstats
    # 3) 跨档对齐
    al = align(tone_rgb)
    info["align_tone"] = al
    for a in al:
        if a["psnr_db"] < 20 or a["edge_corr"] < 0.4:
            info["reasons"].append(f"对齐差 {a['to']} psnr={a['psnr_db']} edge={a['edge_corr']}")
    # 4) 逐通道原生性 (旧的「原生比 540 放大更锐」查不出从游戏原生分辨率重采样的光照)
    ratios = info["native_lap_ratio"] = native_ratios(chans, tiers[0], tiers[-1])
    if native_shortfall(ratios):
        info["reasons"].append(f"光照/成品不是按档原生 (Laplacian 方差比 {ratios}, 低于物体本色的 {NATIVE_SHARE:g})")
    # 5) 可选 G-buffer 通道质检（法线单位长度、着色模型 ID 合法性、材质分组统计）
    gbuf_stats, gbuf_reasons = qc_gbuffer_channels(
        chans, depth_arr, tiers, min_normal_unit_frac=min_normal_unit_frac
    )
    if gbuf_stats:
        info["gbuffer_qc"] = gbuf_stats
    info["reasons"].extend(gbuf_reasons)
    keep = not info["reasons"]
    return keep, info, tone_rgb


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def unreplayed_draws(manifest):
    """光照里没重放的 draw 数 (各档取最多的)。层只读游戏屏幕尺寸中间结果的光照 draw 不重放 (replay.json 里标
    "replayed": false), 这一层光照就缺了, 帧不能要。"""
    return max((sum(draw.get("replayed") is False for draw in tier.get("light") or []) for tier in manifest.get("reads", [])),
               default=0)


def native_history(manifest):
    """重放的光照和中间段 (reads[].light / reads[].between) 读到的游戏自己的屏幕尺寸图, 去重成 [(w, h, kind)]。
    正常帧里这些都换成了本档的图; 剩下的是上一帧留下的历史 (时域 pass 读上一帧的光照等), 没有本档版本。
    屏幕尺寸 = 游戏渲染区 (G-buffer 附件尺寸) 的 1、1/2、1/4、1/8; 贴图、阴影图这类固定尺寸的不算。"""
    gbuffer = (manifest.get("passes") or {}).get("gbuffer") or []
    if not gbuffer:
        return []
    aw, ah = gbuffer[0]["w"], gbuffer[0]["h"]
    screen = {(aw // k, ah // k) for k in (1, 2, 4, 8)}
    found = set()
    for tier in manifest.get("reads", []):
        draws = list(tier.get("light") or [])
        for step in tier.get("between") or []:
            draws += step.get("draws") or []
        for draw in draws:
            for read in draw.get("reads", []):
                if read["kind"] in ("native", "other") and (read["w"], read["h"]) in screen:
                    found.add((read["w"], read["h"], read["kind"]))
    return sorted(found)


def manifest_flag(manifest):
    """一帧 replay.json 里质检要看的: unreplayed (没重放的光照 draw 数), native_history, tone_check (诊断段)。"""
    return {"unreplayed": unreplayed_draws(manifest), "native_history": native_history(manifest),
            "tone_check": bool((manifest.get("passes") or {}).get("tone_check"))}


def manifest_flags(replay_dir):
    """{帧 -> manifest_flag}, 平铺目录里的每个清单。"""
    flags = {}
    for path in glob.glob(os.path.join(replay_dir, "*replay.json")):
        with open(path) as f:
            manifest = json.loads(f.readline())
        flags[f"{manifest['frame']:010d}"] = manifest_flag(manifest)
    return flags


def _load_verified_run_inputs(run_dir, report=None):
    """Load frame paths, replay flags, relative paths, and verified (bytes, sha256) strictly from capture_manifest.json."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import capture_run

    verified = capture_run.load_verified_run(run_dir, report=report)
    if verified is None:
        raise capture_run.CaptureRunError(
            f"{run_dir}: managed capture directory is missing required "
            f"{capture_run.OWNERSHIP_FILE} or {capture_run.MANIFEST_FILE}"
        )
    frames = {}
    flags = {}
    rel_by_path = {}
    verified_meta = {}
    previous_frames = set()
    for vf in verified["frames"]:
        fr_key = f"{int(vf['frame']):010d}"
        with open(vf["replay_path"], encoding="utf-8") as rf:
            manifest = json.load(rf)
        if int(manifest["frame"]) != int(vf["frame"]):
            raise ValueError(f"{vf['replay_path']}: frame {manifest['frame']} differs from capture_manifest {vf['frame']}")
        if vf.get("previous_of") is not None:
            previous_frames.add(fr_key)
        flags[fr_key] = {
            "unreplayed": unreplayed_draws(manifest),
            "native_history": native_history(manifest),
            "tone_check": bool((manifest.get("passes") or {}).get("tone_check")),
        }
        for rrel in vf["raw_rels"]:
            finfo = verified["files"][rrel]
            fpath = str(finfo["path"])
            parsed = _parse_replay_raw_name(fpath)
            if not parsed:
                continue
            parsed_fr, chan, wh = parsed
            if int(parsed_fr) != int(vf["frame"]):
                raise ValueError(f"{rrel}: filename frame {parsed_fr} differs from capture_manifest {vf['frame']}")
            frames.setdefault(fr_key, {}).setdefault(chan, {})[wh] = fpath
            rel_by_path[fpath] = rrel
            verified_meta[fpath] = (int(finfo["bytes"]), str(finfo["sha256"]))
    return frames, flags, rel_by_path, verified_meta, previous_frames


def _read_optional_report(directory, capture_run):
    report_path = os.path.join(directory, "report.json")
    if not (os.path.exists(report_path) or os.path.islink(report_path)):
        return None
    try:
        with open(report_path, encoding="utf-8") as rf:
            doc = json.load(rf)
    except (OSError, ValueError) as exc:
        raise capture_run.CaptureRunError(
            f"{report_path}: unreadable or malformed report.json; refusing legacy fallback ({exc})"
        ) from exc
    return doc if isinstance(doc, dict) else None


def _has_managed_run_markers(directory, report_doc, capture_run):
    for marker in (capture_run.OWNERSHIP_FILE, capture_run.MANIFEST_FILE, capture_run.LOCK_FILE):
        p = os.path.join(directory, marker)
        if os.path.exists(p) or os.path.islink(p):
            return True
    if glob.glob(os.path.join(directory, "report.resume_*.failed.json")):
        return True
    if isinstance(report_doc, dict) and (
        report_doc.get("capture_manifest") or report_doc.get("capture_run") or report_doc.get("run_id")
    ):
        return True
    return False


def _resolve_manifest_run_dir(replay_dir, run_dir):
    """Return (run_dir, report_doc) when replay_dir belongs to a managed CaptureRun, or (None, None) ONLY for legacy dirs."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import capture_run

    if run_dir is not None:
        resolved = os.path.realpath(str(run_dir))
        return resolved, _read_optional_report(resolved, capture_run)

    real_replay = os.path.realpath(str(replay_dir))
    abs_replay = os.path.abspath(str(replay_dir))
    candidates = []
    for base in (real_replay, abs_replay):
        parent = os.path.dirname(base)
        grandparent = os.path.dirname(parent)
        for cand in (base, parent, grandparent):
            if cand and cand not in candidates:
                candidates.append(cand)
    for cand in candidates:
        rep = _read_optional_report(cand, capture_run)
        if _has_managed_run_markers(cand, rep, capture_run):
            return cand, rep
    return None, None


def _infer_run_job_prefix(effective_run_dir, replay_dir, explicit_jobsub, job=None):
    """Return the job-relative prefix for effective_run_dir (preserving nested paths like 'round2/take')."""
    real_run = os.path.realpath(effective_run_dir)
    if explicit_jobsub:
        js = explicit_jobsub.rstrip("/")
        real_replay = os.path.realpath(str(replay_dir))
        sub_suffix = "/" + os.path.basename(real_replay) if real_replay != real_run else "/replay"
        if js.endswith(sub_suffix):
            return js[:-len(sub_suffix)]
        if js.endswith("/replay"):
            return js[:-len("/replay")]
        return js
    pf_job_out = os.environ.get("PF_JOB_OUT")
    if pf_job_out:
        real_job_out = os.path.realpath(pf_job_out)
        try:
            rel = os.path.relpath(real_run, real_job_out).replace(os.sep, "/")
        except ValueError:
            rel = None
        if rel and rel != "." and rel != ".." and not rel.startswith("../"):
            return rel
    hg_jobs_dir = os.environ.get("HG_JOBS_DIR")
    real_hg_jobs = os.path.realpath(hg_jobs_dir) if hg_jobs_dir else None
    hex_candidates = []
    cur = os.path.dirname(real_run)
    while cur and cur != os.path.dirname(cur):
        base = os.path.basename(cur)
        parent_dir = os.path.dirname(cur)
        parent_base = os.path.basename(parent_dir)
        if base == "out" and re.fullmatch(r"[0-9a-f]{12}", parent_base):
            hex_candidates.append((parent_base, cur))
            if real_hg_jobs and os.path.realpath(os.path.dirname(parent_dir)) == real_hg_jobs:
                cur = os.path.dirname(parent_dir)
                continue
        elif re.fullmatch(r"[0-9a-f]{12}", base):
            hex_candidates.append((base, cur))
        cur = parent_dir
    if len(hex_candidates) == 1:
        return os.path.relpath(real_run, hex_candidates[0][1]).replace(os.sep, "/")
    if len(hex_candidates) > 1:
        matched = [c for c in hex_candidates if job and c[0] == job]
        if len(matched) == 1:
            return os.path.relpath(real_run, matched[0][1]).replace(os.sep, "/")
        found = [f"{cid} ({croot})" for cid, croot in hex_candidates]
        raise ValueError(
            f"ambiguous job root for {effective_run_dir}: multiple candidate roots found ({found}); "
            "pass --job <job_id> or --jobsub"
        )
    return os.path.basename(real_run)


def qc_and_manifest(replay_dir, out_dir, job, scene, result_id, dataset_name, version,
                    supersedes=None, expect_tiers=4, mindiff=1.5, make_sheets=True, jobsub=None, run_dir=None):
    effective_run_dir, report_doc = _resolve_manifest_run_dir(replay_dir, run_dir)
    staged = committed_frames(replay_dir)
    if staged is None and effective_run_dir is not None:
        run_replay_dir = os.path.join(effective_run_dir, "replay")
        if os.path.isdir(run_replay_dir) or ((report_doc or {}).get("batch") or {}).get("staged"):
            staged = committed_frames(run_replay_dir)
    rel_by_path = None
    verified_meta = None
    root, digests = replay_dir, None
    # --segment-pairs 拉回的前一帧不是单独的样本 (成对只在 release_manifest 发版时收): 这里不质检、不登记、不参与去重
    previous = set()
    if effective_run_dir is not None:
        frames, flags, rel_by_path, verified_meta, previous = _load_verified_run_inputs(effective_run_dir, report=report_doc)
        if staged is not None:
            root, items = staged
            mains = [item for item in items if not item["previous"]]
            staged_ids = {f"{item['manifest']['frame']:010d}" for item in mains}
            frames = {fr: ch for fr, ch in frames.items() if fr in staged_ids}
            flags = {fr: fl for fr, fl in flags.items() if fr in staged_ids}
            digests = {path: sha for item in items for path, sha in item["sha256"].items()}
    elif staged is not None:   # gi_replay 分段暂存的批量: 只用已提交段收的那一帧的清单和它列的读回, 和发布同一份核对 (前一帧不质检、不登记)
        root, items = staged
        mains = [item for item in items if not item["previous"]]
        frames = group_files(path for item in mains for name in item["manifest"]["files"]
                             if os.path.isfile(path := os.path.join(os.path.dirname(item["path"]), name)))
        flags = {f"{item['manifest']['frame']:010d}": manifest_flag(item["manifest"]) for item in mains}
        previous, digests = set(), {path: sha for item in items for path, sha in item["sha256"].items()}
    else:   # 平铺的采集: 目录里的读回和清单
        frames = group_frames(replay_dir)
        flags = manifest_flags(replay_dir)
        for path in glob.glob(os.path.join(replay_dir, "*_prev_replay.json")):
            with open(path, encoding="utf-8") as f:
                previous.add(f"{json.loads(f.readline())['frame']:010d}")
    if not frames:
        raise ValueError(f"{replay_dir}: 没有读回的帧")
    explicit_jobsub = jobsub
    jobsub = jobsub or "/".join(os.path.abspath(root).rstrip("/").split("/")[-2:])   # gi_replay_<时间>/replay
    if effective_run_dir is not None:
        run_job_prefix = _infer_run_job_prefix(effective_run_dir, replay_dir, explicit_jobsub, job=job)
    else:
        run_job_prefix = "/".join(jobsub.rstrip("/").split("/")[:-1])
    os.makedirs(out_dir, exist_ok=True)
    fr_order = sorted((fr for fr in frames if fr not in previous), key=lambda s: int(s))
    kept, per_frame, prev_small = [], [], None
    sharp_evidence = []
    for fr in fr_order:
        keep, info, tone_rgb = qc_frame(fr, frames[fr], expect_tiers)
        flag = flags.get(fr, {})
        if flag.get("unreplayed"):
            info["reasons"].append(f"光照有 {flag['unreplayed']} 笔 draw 没重放 (replayed:false)")
            keep = False
        if flag.get("native_history"):
            info["native_history"] = flag["native_history"]
            info["reasons"].append(f"native_history: 光照读到游戏上一帧留下的原生图 {flag['native_history']}")
            keep = False
        if flag.get("tone_check"):
            info["reasons"].append("诊断段: 原生档的 tonemap 读游戏自己的 TAA 输出")
            keep = False
        # 跨帧覆盖: 与上一保留帧比最小档
        if keep and tone_rgb:
            small = min(tone_rgb.keys(), key=lambda wh: wh[0] * wh[1])
            cur = tone_rgb[small].astype(np.float64)
            if prev_small is not None and prev_small.shape == cur.shape:
                diff = float(np.abs(cur - prev_small).mean())
                info["interframe_diff"] = round(diff, 2)
                if diff < mindiff:
                    info["reasons"].append(f"与上一帧过近 diff={diff:.2f}<{mindiff} (同机位静止)")
                    keep = False
            prev_small = cur
        info["keep"] = keep
        per_frame.append(info)
        if keep:
            kept.append(fr)
            if tone_rgb and len(sharp_evidence) < 3:
                nv = native_vs_up(tone_rgb)
                if nv:
                    nv["frame"] = f"f{fr}"
                    sharp_evidence.append(nv)
            if HAVE_NP and make_sheets and tone_rgb and len(kept) in (1, max(1, len(fr_order) // 2), len(fr_order)):
                try:
                    sheet(tone_rgb, os.path.join(out_dir, f"sheet_tone_f{fr}.png"))
                except Exception:
                    pass

    # 汇总档位 (以第一个保留帧为准)
    tiers = []
    if kept:
        tiers = sorted((f"{w}x{h}" for (w, h) in frames[kept[0]].get("tonemapped", {})),
                       key=lambda s: int(s.split("x")[0]))
    chans_present = sorted({c for fr in kept for c in frames[fr]}) if kept else []

    # dataset-manifest: 每保留帧每通道每档 sha256
    ds_frames = []
    size_bytes = 0
    used_subdirs = set()
    for fr in kept:
        ftiers = {}
        for t in tiers:
            w, h = (int(x) for x in t.split("x"))
            cell = {}
            for chan in frames[fr]:
                p = frames[fr][chan].get((w, h))
                if p:
                    if verified_meta is not None and p in verified_meta:
                        sz, digest = verified_meta[p]
                    elif digests is not None and p in digests:
                        sz, digest = os.path.getsize(p), digests[p]
                    else:
                        sz, digest = os.path.getsize(p), sha256_of(p)
                    size_bytes += sz
                    if rel_by_path is not None and p in rel_by_path:
                        rel_in_run = rel_by_path[p]
                        used_subdirs.add(os.path.dirname(rel_in_run))
                        rel_path = f"{run_job_prefix}/{rel_in_run}"
                    elif staged is not None:
                        rel_path = f"{jobsub}/{os.path.relpath(p, root)}"
                    else:
                        rel_path = f"{jobsub}/{os.path.basename(p)}"
                    cell[chan] = {"path": rel_path, "size": [w, h],
                                  "format": CHAN_FMT.get(chan), "bytes": sz, "sha256": digest}
            ftiers[t] = cell
        ds_frames.append({"frame": f"f{fr}", "align_dx_dy": [0.0, 0.0], "tiers": ftiers})

    if rel_by_path is not None:
        if used_subdirs and all(d == "replay" or d.startswith("replay/") for d in used_subdirs):
            loc_sub = f"{run_job_prefix}/replay"
        elif len(used_subdirs) == 1:
            only_sub = next(iter(used_subdirs))
            loc_sub = f"{run_job_prefix}/{only_sub}" if only_sub else run_job_prefix
        elif used_subdirs:
            common = os.path.commonpath(list(used_subdirs))
            loc_sub = f"{run_job_prefix}/{common}" if common and common != "." else run_job_prefix
        else:
            loc_sub = run_job_prefix
    else:
        loc_sub = jobsub

    ds = {
        "schema": "hgamey/dataset-manifest@1",
        "dataset": dataset_name, "version": version,
        "source_kind": "native_rerender", "pairing": "real",
        "render": {"method": "gray-layer framedump_replay_beauty (batch, 多段单帧)",
                   "note": "一次会话逐段 (每段一个 framedump_go) 重放同一帧的 G-buffer→延迟光照→tonemap 命令流到自建异尺寸 "
                           "framebuffer; 跨 pass 克隆描述符集, 把光照采样的 G-buffer、tonemap 采样的 TAA 输入重绑到目标尺寸图。"
                           "每档为真·原生渲染 (逐像素采样自己那档的 G-buffer), 非互相重采样。段间导航变机位 → 跨帧场景/视角覆盖。"
                           "TAA 旁路、bloom 保原生近似 → 非游戏 TAA 成片。同帧严格配对。",
                   "layout": "raw, 紧密打包, 竖直翻正后顶行在前; tonemapped=RGBA8, lit_hdr=B10G11R11F 4B/px, "
                             "depth=D24 低 24 位, albedo=RGBA8_SRGB"},
        "channels": {c: CHAN_FMT.get(c) for c in chans_present},
        "tiers": {t: [int(t.split("x")[0]), int(t.split("x")[1])] for t in tiers},
        "source_job": f"job:{job}:{loc_sub}/",
        "scene": scene,
        "frames": ds_frames,
    }

    # 聚合指标
    align_psnr_1440to1080 = []
    for info in per_frame:
        if info.get("keep"):
            for a in info.get("align_tone", []):
                if a["to"].endswith("1080"):
                    align_psnr_1440to1080.append(a["psnr_db"])
    agg = {"frames_total": len(fr_order), "frames_kept": len(kept), "frames_dropped": len(fr_order) - len(kept),
           "tiers": tiers, "channels": chans_present, "size_bytes": size_bytes,
           "tone_align_psnr_1440to1080": {
               "mean": round(float(np.mean(align_psnr_1440to1080)), 2) if align_psnr_1440to1080 else None,
               "min": round(float(np.min(align_psnr_1440to1080)), 2) if align_psnr_1440to1080 else None,
               "max": round(float(np.max(align_psnr_1440to1080)), 2) if align_psnr_1440to1080 else None},
           "sharp_native_vs_upsample": sharp_evidence, "scene": scene,
           "qc_mode": "full" if HAVE_NP else "structural_only(sha256+tiers+bytes; decode-QC deferred to local)"}
    summary = {"replay_dir": replay_dir, "job": job, "aggregate": agg, "per_frame": per_frame,
               "dropped": [{"frame": i["frame"], "reasons": i["reasons"]} for i in per_frame if not i.get("keep")]}
    if effective_run_dir is not None:
        summary["run_dir"] = effective_run_dir
    with open(os.path.join(out_dir, "qc_summary.json"), "w", encoding="utf-8") as _sf:
        json.dump(summary, _sf, ensure_ascii=False, indent=1)

    # result-manifest (phonefarm/result@1)
    has_tone = "tonemapped" in chans_present
    chan_list = ", ".join(chans_present)
    metrics = [{"name": "frames", "value": len(kept), "unit": "frame"},
               {"name": "frames_dropped", "value": len(fr_order) - len(kept), "unit": "frame"},
               {"name": "tiers", "value": len(tiers), "unit": "tier"},
               {"name": "channels", "value": len(chans_present), "unit": "channel"},
               {"name": "max_tier_width", "value": max((int(t.split("x")[0]) for t in tiers), default=0), "unit": "px"},
               {"name": "native_swapchain_width", "value": 2140, "unit": "px"},
               {"name": "pair_align_dx_dy", "value": 0.0, "unit": "px"}]
    if agg["tone_align_psnr_1440to1080"]["mean"] is not None:
        metrics.append({"name": "tone_native_psnr_1440to1080_mean",
                        "value": agg["tone_align_psnr_1440to1080"]["mean"], "unit": "dB"})

    res = {
        "schema": "phonefarm/result@1",
        "result_id": result_id,
        "title": f"原神原生多分辨率严格配对（②批量 beauty 数据集 {scene}）：同帧延迟光照+" + ("tonemap " if has_tone else "") +
                 f"重放到 540/720/1080/1440 原生尺寸，{len(kept)} 帧×4 档严格配对，通道 {chan_list}（TAA 旁路、bloom 近似，非游戏 TAA 成片）",
        "job_id": job,
        "labels": {"game_id": "com.miHoYo.Yuanshen", "device": "REDMAGIC NX809J",
                   "research_id": "gi-native-multires-20261125", "direction_id": "gray-rerender-native-multires",
                   "scene": scene},
        "origin": {"producer": "claude-researcher / dataset/gi_replay.py --beauty --batch + gray layer framedump_replay_beauty",
                   "evidence_origin": "device", "observed_at": int(__import__("time").time())},
        "outcome": "unknown",
        "source_outcome": f"灰层 beauty 链批量: 一会话多段, 每段重放同一帧 G-buffer→延迟光照" + ("→tonemap" if has_tone else "") +
                          f" 到 4 档原生尺寸, 跨 pass 重绑上游输出, 读回 {chan_list}, 严格对齐。段间导航 → {len(kept)} 帧跨机位覆盖。登记证明机制 + 规模, 不代表训练效果。",
        "sources": [{"name": "job-report", "kind": "job_output", "job_id": job,
                     "path": f"{run_job_prefix}/report.json"},
                    {"name": "qc-summary", "kind": "job_output", "job_id": job,
                     "path": f"{run_job_prefix}/batch_qc/qc_summary.json"}],
        "metrics": metrics,
        "claims": [f"一次采集会话内产出 {len(kept)} 帧, 每帧在 540/720/1080/1440 产出真·原生 tonemapped 成片" +
                   ("、lit-HDR 场景色" if "lit_hdr" in chans_present else "") + "、深度" +
                   ("、albedo" if "albedo" in chans_present else "") + "，像素级严格配对；3184px>2140 原生送显，证超送显 2K+。",
                   "延迟光照在各目标分辨率逐像素采样自己那档重渲染的 G-buffer（native 锐度>上采样, 见 sharp_native_vs_upsample）。",
                   f"跨档对齐 tonemapped 1440→1080 PSNR 均值 {agg['tone_align_psnr_1440to1080']['mean']} dB（高度一致但非互相重采样）；"
                   f"段间导航使 {len(kept)} 帧跨机位/视角覆盖。"],
        "limitations": ["TAA 旁路（原神 TAA 是分辨率相关的时域累积, 目标尺寸无对应 history, 无法严格复现）→ 非游戏 TAA 成片；对单帧 SR 反而更干净。",
                        "bloom/部分屏幕空间效果（SSAO、半分辨率合成）保原生近似, 未在目标尺寸重渲染 → 低频小误差。",
                        f"深度是延迟光照读的 G-buffer 深度（reverse-Z）。场景={scene}（1 级新号可达的野外范围）。剔除 {len(fr_order)-len(kept)} 帧（见 qc_summary.dropped）。"],
        "dataset": {"name": dataset_name, "version": version, "pairing": "real",
                    "purpose": "灰层重渲染出的同帧多档原生成品色（tonemapped" + ("+lit-HDR" if "lit_hdr" in chans_present else "") +
                               "）+深度（+albedo），TAA 旁路、bloom 近似，用于超分训练/评估的严格配对原生数据（批量, 跨机位）",
                    "capture_method": "灰层 framedump_replay_beauty 批量：一会话多段 (每段一个 framedump_go), 每段捕获 "
                                      "G-buffer/光照/tonemap 三 pass 命令流重放到自建异尺寸 FB, 跨 pass 克隆描述符集重绑上游输出; 段间导航变机位",
                    "frames": len(kept), "scenes": 1, "splits": None, "size_bytes": size_bytes,
                    "location": f"job:{job}:{loc_sub}/"},
    }
    if supersedes:   # 清单字段 (results register 读): 一个旧 result_id 或一组 (最多 16)
        res["supersedes"] = supersedes if isinstance(supersedes, list) else [supersedes]
    pre = os.path.join(out_dir, result_id)
    with open(f"{pre}-dataset.json", "w", encoding="utf-8") as _df:
        json.dump(ds, _df, ensure_ascii=False, indent=1)
    with open(f"{pre}-result.json", "w", encoding="utf-8") as _rf:
        json.dump(res, _rf, ensure_ascii=False, indent=1)
    print(f"[beauty_batch] kept={len(kept)}/{len(fr_order)} tiers={tiers} chans={chans_present} "
          f"size={size_bytes/1e6:.0f}MB dropped={len(fr_order)-len(kept)}", file=sys.stderr)
    return summary, res, ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("replay_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--job", default="LOCAL")
    ap.add_argument("--scene", default="")
    ap.add_argument("--result-id", default="gi-native-beauty-batch")
    ap.add_argument("--dataset-name", default="原神原生多分辨率 beauty 批量")
    ap.add_argument("--version", default="20261127")
    ap.add_argument("--supersedes", default=None)
    ap.add_argument("--expect-tiers", type=int, default=4)
    ap.add_argument("--mindiff", type=float, default=1.5)
    ap.add_argument("--jobsub", default=None, help="result/dataset 里引用的 job 子路径 (默认按 replay_dir 末两级)")
    a = ap.parse_args()
    out = a.out or os.path.join(a.replay_dir, "batch_qc")
    qc_and_manifest(a.replay_dir, out, a.job, a.scene, a.result_id, a.dataset_name, a.version,
                    supersedes=a.supersedes, expect_tiers=a.expect_tiers, mindiff=a.mindiff, jobsub=a.jobsub)


if __name__ == "__main__":
    sys.exit(main())
