"""只有界面的一层 (灰层 framedump_beauty_read 带 uimatte): 从两次重画算出带透明通道的界面层, 贴回本档成品和带界面画面比。

灰层把界面 pass (先铺 tonemap 成品、再画 HUD) 在每档多画两遍, 铺底换成常量图: i = 透明黑 (0,0,0,0) 上画, j = 不透明白上画。
HUD 各 draw 的混合方式灰层不知道, 但只要是 out = 界面 + (1 - α)·底 的形式 (普通 over、预乘 over), 就有
    B = 界面 (预乘过 α 的颜色),  W = 界面 + (1 - α)·255  →  A = 255 - (W - B)
交付的层是 RGBA8, RGB = B, A 如上。贴回: out = B + round(S · (255 - A) / 255), S 是本档成品。
加法混合 (底乘 1) 在白底上会顶到 255, 那样的像素 A 偏大; over 混合下预乘颜色不会超过 A, 超过的像素单独报 (premult_over_alpha)。

    python3 ui_matte.py <replay 目录> [--json out.json]

逐帧逐档报: 三个通道算出的 A 差多少, 黑底自带的 α 和 A 一样的比例, 没有界面的地方 u 和成品一样的比例,
贴回和 u 逐字节一样的比例和最大差。成品 t 的 raw 从下往上存, u / i / j 从上往下 (界面 pass 已经翻过)。
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

RAW = re.compile(r"f(\d{10})_replay_([tuij])_a0_(\d+)x(\d+)\.raw\Z")


def matte(black, white):
    """(预乘颜色 B, α A) 都是 uint8, 和三个通道算出的 A 的最大差 (逐像素)。black / white: HxWx3 uint8。"""
    b, w = black.astype(np.int16), white.astype(np.int16)
    alpha = 255 - (w - b)
    spread = alpha.max(axis=2) - alpha.min(axis=2)
    return black, np.clip(np.rint(alpha.mean(axis=2)), 0, 255).astype(np.uint8), spread


def composite(premult, alpha, scene):
    """out = B + round(S·(255 - A)/255), 都是 uint8; 半数进位。"""
    s, a = scene.astype(np.int32), alpha.astype(np.int32)[..., None]
    return np.clip(premult.astype(np.int32) + (s * (255 - a) + 127) // 255, 0, 255).astype(np.uint8)


def compare(done, want):
    diff = np.abs(done.astype(np.int16) - want.astype(np.int16)).max(axis=2)
    return {"exact": round(float((diff == 0).mean()), 6), "max_diff": int(diff.max()),
            "within_1": round(float((diff <= 1).mean()), 6), "pixels": int(diff.size)}


def load(path, w, h):
    return np.fromfile(path, np.uint8).reshape(h, w, 4)


def check_tier(t, u, i, j):
    """一档: t 从下往上, u/i/j 从上往下, 尺寸一样 (游戏自己尺寸那一档 u 是送显尺寸, 不比)。"""
    scene = t[::-1, :, :3]
    premult, alpha, spread = matte(i[..., :3], j[..., :3])
    ui = alpha > 0
    out = composite(premult, alpha, scene)
    return {
        "ui_pixels": round(float(ui.mean()), 6),
        "alpha_spread_max": int(spread.max()), "alpha_spread_gt1": round(float((spread > 1).mean()), 6),
        "black_alpha_equal": round(float((i[..., 3] == alpha).mean()), 6),
        "premult_over_alpha": round(float((premult.max(axis=2) > alpha).mean()), 6),
        "no_ui_u_equals_t": round(float((u[..., :3][~ui] == scene[~ui]).all(axis=1).mean()), 6) if (~ui).any() else None,
        "composite_vs_u": compare(out, u[..., :3]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("replay", type=Path, help="gi_replay 的 replay 目录 (f*_replay_{t,u,i,j}_a0_WxH.raw)")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    files = {}
    for p in a.replay.glob("f*_replay_*_a0_*.raw"):
        m = RAW.match(p.name)
        if m:
            frame, role, w, h = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
            files.setdefault(frame, {}).setdefault(role, {})[(w, h)] = p
    report = []
    for frame, roles in sorted(files.items()):
        if not {"i", "j", "u", "t"} <= roles.keys():
            continue
        for (w, h), ip in sorted(roles["i"].items(), key=lambda x: x[0][1]):
            if (w, h) not in roles["j"] or (w, h) not in roles["u"] or (w, h) not in roles["t"]:
                continue   # 游戏自己尺寸那一档: 界面画成送显尺寸, 成品是渲染尺寸
            row = {"frame": frame, "tier": f"{w}x{h}",
                   **check_tier(load(roles["t"][(w, h)], w, h), load(roles["u"][(w, h)], w, h),
                                load(ip, w, h), load(roles["j"][(w, h)], w, h))}
            report.append(row)
            print(json.dumps(row, ensure_ascii=False))
    if a.json:
        a.json.write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
