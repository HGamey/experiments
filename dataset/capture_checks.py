"""采集和发布共用的核对 (只用标准库: 采集节点可能没有 NumPy)。gi_replay 删手机上的原件之前用它们验收, release_manifest
发布时用同样的规则, 两边不会一个放行一个拒收。"""
import csv
import re

RAW = re.compile(r"f(\d+)_replay_(?:(g|l|t|u|v|h)_)?a(\d+)_(\d+)x(\d+)\.raw")
GAME_TONE = re.compile(r"f\d+_replay_T_a0_\d+x\d+\.raw")   # tone-check: 游戏自己的成品, 在游戏渲染尺寸
ROLES = {"t0": "tonemapped", "l0": "lit_hdr", "g3": "depth", "g1": "albedo", "g0": "normal", "g2": "material",
         "u0": "ui", "h0": "ui_layer", "v0": "motion_vectors", "1": "lit_hdr", "0": "depth"}
# gi_replay 连拍的 --burst-read 通道名
BURST_READ = {"tone": "tonemapped", "light": "lit_hdr", "depth": "depth", "albedo": "albedo",
              "normal": "normal", "material": "material", "mv": "motion_vectors", "ui": "ui", "uimatte": "ui_layer"}


def burst_times(base, captured, count):
    if isinstance(count, dict):   # 原神连拍的报告: burst 是汇总
        count = count["captured"]
    csv_path = base / "burst" / "index.csv"
    with csv_path.open() as f:
        rows = sorted(csv.DictReader(f), key=lambda row: int(row["frame"]))
    numbers = [int(r["frame"]) for r in rows]
    if not rows or numbers != list(captured) or len(rows) != count:
        raise ValueError(f"{csv_path}: incomplete burst")
    times = {}
    for i, (number, row) in enumerate(zip(numbers, rows)):
        ts, dt = int(row["t_ns"]), int(row["dt_ns"])
        if int(row["gap_before"]) or (
            i and (number != numbers[i - 1] + 1 or dt <= 0 or ts - times[numbers[i - 1]][0] != dt)
        ):
            raise ValueError(f"{csv_path}: discontinuity at {number}")
        times[number] = (ts, dt)
    return csv_path, times


def times_differ(times, number, *records):
    """连拍一帧的送显时间 (present_ns, interval_ns) 和索引 (t_ns, dt_ns) 对不上。"""
    return any((r.get("present_ns"), r.get("interval_ns")) != times[number] for r in records)


def frame_channels(files, frame, heights, channels):
    """一帧清单 files 里的读回, 档位和通道是不是正好 heights x channels (同 release_manifest.inventory: tone-check 诊断段
    多画的游戏尺寸那一档、不在 channels 里的界面对照不算, 送显原图这类不是读回的文件不算)。对不上返回原因, 齐了返回 None。"""
    check = any(GAME_TONE.fullmatch(n) for n in files)
    tiers = {}
    for name in files:
        match = RAW.fullmatch(name)
        if not match:
            continue
        number, stage, att, _width, height = match.groups()
        if (check and int(height) not in heights) or (stage == "u" and "ui" not in channels):
            continue
        channel = ROLES.get((stage or "") + att)
        if not stage or channel not in channels or int(number) != int(frame):
            return f"多出来的读回 {name}"
        tiers.setdefault(int(height), set()).add(channel)
    if sorted(tiers) != sorted(heights) or any(got != set(channels) for got in tiers.values()):
        missing = {h: sorted(set(channels) - tiers.get(h, set())) for h in heights if set(channels) - tiers.get(h, set())}
        return f"档位 {sorted(tiers)} 不是 {sorted(heights)}, 或缺通道 {missing}"
    return None
