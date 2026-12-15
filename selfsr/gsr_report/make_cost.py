"""《超分方案与高通 GSR 对比报告》图 3：三种低分辨率放大相对原生的变化（%），须线 = 95% 区间。

    python3 selfsr/gsr_report/make_cost.py <作业目录> <输出目录>    # 需要 matplotlib

作业目录下是 pf-node out 拉回的 <任务>/<轮>/<组>/report.json（673fdb6b4bb8、5a16d958e032、992d08f623eb、68479be85a17）。
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

J, OUT = sys.argv[1], sys.argv[2]   # J = pf-node out 的下载目录 (缺省 ./pf-node-out, 下面是 <任务>/<轮>/<组>/report.json)
font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.family"] = "Noto Sans CJK JP"
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SCHEMES = [("双线性", "#2a78d6", "hwc_bilinear"), ("SGSR1 移植（GSR）", "#eb6834", "gsr_sgsr1"), ("自研超分", "#1baf7a", "sr_lowres")]
PERF = {"hwc_bilinear": "673fdb6b4bb8", "sr_lowres": "673fdb6b4bb8", "gsr_sgsr1": "5a16d958e032"}   # 6 对 × 30 s
POWER = {"hwc_bilinear": "992d08f623eb", "sr_lowres": "992d08f623eb", "gsr_sgsr1": "68479be85a17"}  # 停充 3 对
PANELS = [("每帧 GPU 时间", "6 对", PERF, "gpu_active_ms"), ("整机功耗", "3 对，停充放电", POWER, "power_mw"),
          ("设备截图锐度", "6 对", PERF, "sharp_full")]


def metric(job, group, key):
    m = json.load(open(glob.glob(f"{J}/{job}/*/{group}/report.json")[0]))["metrics"][key]
    a = m["a_mean"]
    return m["diff_pct"], [100 * v / a for v in m["ci95"]]


fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True, facecolor=SURF)
for ax, (title, n, jobs, key) in zip(axes, PANELS):
    ax.set_facecolor(SURF)
    for i, (name, color, group) in enumerate(SCHEMES):
        pct, (lo, hi) = metric(jobs[group], group, key)
        y = len(SCHEMES) - 1 - i
        ax.barh(y, pct, height=0.4, color=color, edgecolor=SURF, linewidth=2)
        ax.plot([lo, hi], [y, y], color=INK2, linewidth=1.2)
        ax.plot([lo, lo], [y - 0.08, y + 0.08], color=INK2, linewidth=1.2)
        ax.plot([hi, hi], [y - 0.08, y + 0.08], color=INK2, linewidth=1.2)
        edge = min(pct, lo) if pct < 0 else max(pct, hi)
        ax.text(edge + (-1.5 if pct < 0 else 1.5), y, f"{pct:+.1f}%".replace("-", "−"), va="center",
                ha="right" if pct < 0 else "left", fontsize=11, color=INK)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_xlim(-72, 32)
    ax.set_xticks([-60, -40, -20, 0, 20])
    ax.set_xticklabels(["−60%", "−40%", "−20%", "0", "+20%"], color=INK2, fontsize=10)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(f"{title}\n", loc="left", fontsize=13, color=INK, pad=2)
    ax.text(0, 1.02, f"相对原生，{n}", transform=ax.transAxes, fontsize=10, color=INK2)
axes[0].set_yticks(range(len(SCHEMES)))
axes[0].set_yticklabels([s[0] for s in reversed(SCHEMES)], fontsize=12, color=INK)
fig.tight_layout(w_pad=2.5)
os.makedirs(OUT, exist_ok=True)
fig.savefig(f"{OUT}/fig3_cost.png", dpi=150, facecolor=SURF)
