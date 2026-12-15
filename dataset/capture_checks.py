"""采集和发布共用的核对 (只用标准库: 采集节点可能没有 NumPy)。gi_replay 删手机上的原件之前用它们验收, release_manifest
发布时用同样的规则, 两边不会一个放行一个拒收。"""
import csv
import json
import os
import re

RAW = re.compile(r"f(\d+)_replay_(?:(g|l|t|u|v|h)_)?a(\d+)_(\d+)x(\d+)\.raw")
GAME_TONE = re.compile(r"f\d+_replay_T_a0_\d+x\d+\.raw")   # tone-check: 游戏自己的成品, 在游戏渲染尺寸
ROLES = {"t0": "tonemapped", "l0": "lit_hdr", "g3": "depth", "g1": "albedo", "g0": "normal", "g2": "material",
         "u0": "ui", "h0": "ui_layer", "v0": "motion_vectors", "1": "lit_hdr", "0": "depth"}
# gi_replay 连拍的 --burst-read 通道名
BURST_READ = {"tone": "tonemapped", "light": "lit_hdr", "depth": "depth", "albedo": "albedo",
              "normal": "normal", "material": "material", "mv": "motion_vectors", "ui": "ui", "uimatte": "ui_layer"}


def read_channels(value):
    """framedump_beauty_read 的通道串 (tone,light,depth,...) → 通道名集合。空项、不认识的名字抛 ValueError:
    采集开工前和发布时用同一个解析, 不会一边忽略一边拒收。"""
    names = value.split(",")
    unknown = [n for n in names if n not in BURST_READ]
    if unknown:
        raise ValueError(f"读回通道串 {value!r} 里有空项或不认识的通道 {unknown}")
    return {BURST_READ[n] for n in names}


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


def frame_channels(files, frame, heights, channels, roles=None, beauty=True):
    """一帧清单 files 里的读回: 档位按完整宽高分, 每档正好是 channels、不重复, 档位的高正好是 heights。tone-check 诊断段多画的
    游戏尺寸那一档、不要求 ui 时的界面对照不算, 送显原图这类不是读回的文件不算。release_manifest.inventory 发布前先用它,
    gi_replay 删手机上的原件前也用它, 两边同一条规则。对不上返回原因, 齐了返回 None。"""
    roles = ROLES if roles is None else roles
    check = any(GAME_TONE.fullmatch(n) for n in files)
    tiers = {}
    for name in files:
        match = RAW.fullmatch(name)
        if not match:
            continue
        number, stage, att, width, height = match.groups()
        if (check and int(height) not in heights) or (stage == "u" and "ui" not in channels):
            continue
        channel = roles.get((stage or "") + att)
        if channel not in channels or (beauty and not stage) or int(number) != int(frame):
            return f"unexpected attachment {name}"
        tier = tiers.setdefault((int(width), int(height)), set())
        if channel in tier:
            return f"duplicate {width}x{height}/{channel}"
        tier.add(channel)
    sizes = sorted(tiers, key=lambda size: size[1])
    if [h for _, h in sizes] != sorted(heights) or any(tiers[size] != set(channels) for size in sizes):
        got = {f"{w}x{h}": sorted(tiers[w, h]) for w, h in sizes}
        return f"expected heights {sorted(heights)} and channels {sorted(channels)}, got {got}"
    return None


def repeated_frames(records):
    """批量各段要收的帧和它的前一帧 (frame、previous) 里, 出现在不止一处的帧号 → 用到它的段 (帧号按 10 位)。
    采集提交前和发布前同一条规则: 有重复就整批不收。"""
    where = {}
    for record in records:
        for key in ("frame", "previous"):
            if record.get(key) is not None:
                where.setdefault(f"{int(record[key]):010d}", []).append(record["label"])
    return {frame: labels for frame, labels in sorted(where.items()) if len(labels) > 1}


def committed_segments(replay_dir):
    """gi_replay 分段暂存的批量 (报告里 batch.staged) 里要读的段: [(段目录, 报告里这一段的记录)], 只有报告记了 committed
    的, 和发布读同一份报告、同一份列表 (改名进 replay/ 之后、报告落盘之前断掉的段不算)。replay_dir 可以是批量的 replay/
    (报告在上一级, 各段) 或其中一段 replay/<段>/ (报告在上两级, 只这一段; 没提交就是空)。别的 (平铺的采集) 返回 None。"""
    path = os.path.abspath(replay_dir)
    for run, label in ((os.path.dirname(path), None), (os.path.dirname(os.path.dirname(path)), os.path.basename(path))):
        report = os.path.join(run, "report.json")
        if os.path.isfile(report):
            with open(report) as f:
                batch = json.load(f).get("batch") or {}
            if not batch.get("staged"):
                return None
            root = path if label is None else os.path.dirname(path)
            return [(os.path.join(root, f["label"]), f) for f in batch["frames"] if f.get("committed") and label in (None, f["label"])]
    return None


def replay_dirs(replay_dir):
    """一次采集要读的读回目录: 分段暂存的批量是已提交的段目录 (committed_segments), 平铺的采集是 replay_dir 本身。"""
    segments = committed_segments(replay_dir)
    return [replay_dir] if segments is None else [directory for directory, _ in segments]
