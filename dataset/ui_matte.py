"""只有界面的一层 (通道 ui_layer): 编码、贴回本档成品, 以及贴回和带界面的画面 (ui) 的比较。

ui_layer 是 RGBA8, 行序从上往下。B 是界面叠在透明黑底上的结果, W 是叠在不透明白底上的结果, 层 (internal 的
framedump.cpp ui_matte_pack) 这样合成, matte() 是同一个算法:
    RGB = B (预乘过 α 的界面颜色),  A = 255 - (W - B), 只用 W 没到 255 的通道, 各通道之和除以通道数向下取整, 超过 255 的
    夹到 255; W 到了 255 的通道 (发光一类加到白底上被夹) 只说明 A ≤ 这个通道的 B
    三个通道都到 255 的, 用本档成品 S 和带界面的 ui 反推 A (ui = B + S · (255 - A) / 255)
    半透明、贴回本档成品和 ui 差 > 3 的 (发光在白底上中途被夹, 之后淡的 over 又把 W 压回 255 以下): 按 ui 拟合,
    A 照上面反推, RGB = ui - round(S · (255 - A) / 255)
贴回 (composite): out = RGB + round(S · (255 - A) / 255), S 是本档成品 (tonemapped)。
层把每张 h 里 A 取自 ui 的和按 ui 拟合的像素数记进 replay.json (ui_matte), 这些像素贴回和 ui 比不是独立的检查。
over 混合下预乘颜色不会超过 A, 超过的像素 (加法混合) 单独数 (premult_over_alpha)。

    python3 ui_matte.py <replay 目录> [--json out.json]

逐帧逐档报 (check_tier), 最后一行是全部的汇总 (summarize)。成品 t 的 raw 从下往上存, u / h 从上往下。
gi_replay 批量每段在 <轮>/replay/<段>/ 里 (<replay 目录> 是 replay/ 或其中一段): 只用报告记了 committed 的段的清单和
清单列的读回 (capture_checks.committed_frames, 和发布同一份核对); 早先的采集是平铺的, 读目录里的。
一档都没查到 (目录不对、没带 --ui-layer) 退出码 1。
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python3 -I 不把脚本所在目录放进 sys.path
from capture_checks import committed_frames  # noqa: E402

RAW = re.compile(r"f(\d{10})_replay_([tuh])_a0_(\d+)x(\d+)\.raw\Z")
TRANSLUCENT_MAX = 3   # 验收: 不透明处逐字节一样, 半透明处差不超过 3 (8 位)
WHY_NOT_EXACT = ("游戏每画一个半透明 draw 都把结果舍入成 8 位再画下一个，单独一层只有一个 8 位的预乘颜色和 α，"
                 "少了中间每一步的舍入，所以半透明处贴回会差几个色阶")   # 只解释差在 TRANSLUCENT_MAX 以内的


def matte(black, white, tone=None, ui=None):
    """黑底、白底上的界面 (H x W x 3 或 4, uint8) -> 界面层 RGBA8, 和层的 ui_matte_pack 逐像素一样 (见上)。tone / ui: 同一档的
    成品和带界面的画面 (都从上往下), 没有就只用白底。"""
    b, w = black[..., :3].astype(np.int64), white[..., :3].astype(np.int64)
    live = w < 255
    n = live.sum(axis=2)
    bound = np.where(live, 255, b).min(axis=2)
    a = np.where(n > 0, np.minimum(np.where(live, 255 - (w - b), 0).sum(axis=2) // np.maximum(n, 1), bound), bound)
    rgb = b
    if tone is not None and ui is not None:
        s, u = tone[..., :3].astype(np.int64), ui[..., :3].astype(np.int64)
        open_ = u < 255
        du, ss, m = np.where(open_, u - b, 0).sum(axis=2), np.where(open_, s, 0).sum(axis=2), open_.sum(axis=2)
        estimate = np.maximum(255 - (255 * np.maximum(du, 0) + ss // 2) // np.maximum(ss, 1), 0)
        # ui 三个通道都到 255: 贴回也要到 255, B + S · (255 - A) / 255 ≥ 255
        ceiling = np.where(s > 0, np.maximum(255 - ((255 - b) * 255 + s - 1) // np.maximum(s, 1), 0), 255).min(axis=2)

        def from_ui(a, where):
            a = np.where(where & (m > 0) & (ss >= 32 * m), np.minimum(a, estimate), a)
            return np.where(where & (m == 0), np.minimum(a, ceiling), a)
        a = from_ui(a, n == 0)
        back = np.minimum(b + (s * (255 - a[..., None]) + 127) // 255, 255)
        fit = (a > 0) & (a < 255) & (np.abs(back - u).max(axis=2) > 3)
        a = from_ui(a, fit)
        rgb = np.where(fit[..., None], np.maximum(u - (s * (255 - a[..., None]) + 127) // 255, 0), b)
    return np.dstack([rgb, np.minimum(a, 255)]).astype(np.uint8)


def composite(layer, scene):
    """界面层 (RGBA8) 贴回成品 (RGB uint8, 同尺寸、从上往下): out = RGB + round(S·(255 - A)/255), 半数进位。"""
    s, a = scene[..., :3].astype(np.int32), layer[..., 3:4].astype(np.int32)
    return np.minimum(layer[..., :3].astype(np.int32) + (s * (255 - a) + 127) // 255, 255).astype(np.uint8)


def check_tier(scene, ui, layer):
    """一档: 成品 scene、带界面的 ui 都是 RGB(A) 从上往下, layer 是界面层。返回像素数 (可以跨帧加起来, 见 summarize)。"""
    diff = np.abs(composite(layer, scene).astype(np.int16) - ui[..., :3].astype(np.int16)).max(axis=2)
    alpha = layer[..., 3]
    opaque, translucent = alpha == 255, (alpha > 0) & (alpha < 255)
    empty = alpha == 0
    return {
        "pixels": int(diff.size), "ui_pixels": int((~empty).sum()),
        "opaque": int(opaque.sum()), "opaque_exact": int((diff[opaque] == 0).sum()),
        "translucent": int(translucent.sum()), "translucent_within": int((diff[translucent] <= TRANSLUCENT_MAX).sum()),
        "translucent_max_diff": int(diff[translucent].max(initial=0)),
        "exact": int((diff == 0).sum()), "within_1": int((diff <= 1).sum()), "max_diff": int(diff.max()),
        "premult_over_alpha": int((layer[..., :3].max(axis=2) > alpha).sum()),
        "no_ui_differs": int((diff[empty] > 0).sum()),
    }


def summarize(rows):
    """check_tier 的若干行 (可以是很多帧、很多档) -> 比例和最大差。"""
    total = {k: sum(r[k] for r in rows) for k in ("pixels", "ui_pixels", "opaque", "opaque_exact", "translucent",
                                                   "translucent_within", "exact", "within_1", "premult_over_alpha",
                                                   "no_ui_differs")}
    frac = lambda n, d: n / d if d else None   # 不取整: 大分母下存在的像素也不会变成 0 或 1 (原始计数见 counts)
    # 层记下了 A 怎么测的档 (replay.json 的 ui_matte; white_clipped = 白底三个通道均达到 255; fitted = 按 ui 拟合的)
    recorded = [r for r in rows if "from_ui" in r]
    measured = {k: sum(r[k] for r in recorded) for k in ("translucent", "white_clipped", "from_ui")}
    measured["fitted"] = sum(r.get("fitted", 0) for r in recorded)   # #84 起发布的清单里没有: 那时的层不拟合, 就是 0
    return {
        "counts": {**total, "translucent_max_diff": max((r["translucent_max_diff"] for r in rows), default=0),   # 判断用整数
                   **({"recorded_translucent": measured["translucent"], "white_clipped": measured["white_clipped"],
                       "from_ui": measured["from_ui"], "fitted": measured["fitted"]} if recorded else {})},
        "white_clipped": frac(measured["white_clipped"], measured["translucent"]) if recorded else None,
        "from_ui": frac(measured["from_ui"], measured["translucent"]) if recorded else None,
        "fitted": frac(measured["fitted"], measured["translucent"]) if recorded else None,
        "from_ui_tiers": len(recorded),
        "tiers": len(rows), "ui_pixels": frac(total["ui_pixels"], total["pixels"]),
        "opaque_exact": frac(total["opaque_exact"], total["opaque"]),
        "translucent_share_of_ui": frac(total["translucent"], total["ui_pixels"]),
        f"translucent_within_{TRANSLUCENT_MAX}": frac(total["translucent_within"], total["translucent"]),
        "translucent_max_diff": max((r["translucent_max_diff"] for r in rows), default=0),
        "exact": frac(total["exact"], total["pixels"]), "within_1": frac(total["within_1"], total["pixels"]),
        "max_diff": max((r["max_diff"] for r in rows), default=0),
        "premult_over_alpha": frac(total["premult_over_alpha"], total["pixels"]),
        "no_ui_differs": total["no_ui_differs"],
    }


def load(path, w, h):
    return np.fromfile(path, np.uint8).reshape(h, w, 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("replay", type=Path, help="gi_replay 的 replay 目录 (f*_replay_{t,u,h}_a0_WxH.raw)")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    staged = committed_frames(a.replay)
    paths = (sorted(a.replay.glob("f*_replay_*_a0_*.raw")) if staged is None else
             [p for item in staged[1] for p in (Path(item["path"]).parent / n for n in item["manifest"]["files"]) if p.is_file()])
    files = {}
    for p in paths:
        m = RAW.match(p.name)
        if m:
            frame, role, w, h = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
            files.setdefault(frame, {}).setdefault((w, h), {})[role] = p
    rows = []
    for frame, tiers in sorted(files.items()):
        for (w, h), roles in sorted(tiers.items(), key=lambda x: x[0][1]):
            if roles.keys() != {"t", "u", "h"}:
                continue   # 游戏自己尺寸那一档: 界面画成送显尺寸, 成品是渲染尺寸
            row = {"frame": frame, "tier": f"{w}x{h}",
                   **check_tier(load(roles["t"], w, h)[::-1], load(roles["u"], w, h), load(roles["h"], w, h))}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))
    total = summarize(rows)
    print(json.dumps({"summary": total}, ensure_ascii=False))
    if a.json:
        a.json.write_text(json.dumps({"tiers": rows, "summary": total}, ensure_ascii=False, indent=1))
    if not rows:
        sys.exit(f"{a.replay}: 没有可查的档 (t、u、h 三样齐的)")


if __name__ == "__main__":
    main()
