"""采集和发布共用的核对 (只用标准库: 采集节点可能没有 NumPy)。gi_replay 删手机上的原件之前用它们验收, release_manifest
发布时用同样的规则, 两边不会一个放行一个拒收。"""
import csv
import hashlib
import json
import os
import re

RAW = re.compile(r"f(\d+)_replay_(?:(g|l|t|u|v|h|q|k|p|s|z)_)?a(\d+)_(\d+)x(\d+)\.raw")
GAME_TONE = re.compile(r"f\d+_replay_T_a0_\d+x\d+\.raw")   # tone-check: 游戏自己的成品, 在游戏渲染尺寸
# tone-check 段里拿来和我们逐像素比的游戏自己的成品 (T, RGBA8) 和光照 (M, B10G11R11): 和数据集通道一样每个像素 4 字节
GAME_OUTPUT = re.compile(r"f\d+_replay_[TM]_a0_(\d+)x(\d+)\.raw")
ROLES = {"t0": "tonemapped", "l0": "lit_hdr", "g3": "depth", "g1": "albedo", "g0": "normal", "g2": "material",
         "u0": "ui", "h0": "ui_layer", "v0": "motion_vectors", "s0": "dynamic_mask", "1": "lit_hdr", "0": "depth",
         "p0": "right_tonemapped", "k0": "right_lit_hdr", "q3": "right_depth", "q1": "right_albedo",
         "q0": "right_normal", "q2": "right_material", "z0": "right_dynamic_mask"}
RIGHT_VIEW_MAP = {
    "tonemapped": "right_tonemapped",
    "lit_hdr": "right_lit_hdr",
    "depth": "right_depth",
    "albedo": "right_albedo",
    "normal": "right_normal",
    "material": "right_material",
    "dynamic_mask": "right_dynamic_mask",
}
BEAUTY_CHANNELS = ("tonemapped", "lit_hdr", "depth", "albedo")
CHANNELS = (*BEAUTY_CHANNELS, "normal", "material", "ui", "ui_layer", "motion_vectors", "dynamic_mask",
            "right_tonemapped", "right_lit_hdr", "right_depth", "right_albedo", "right_normal", "right_material",
            "right_dynamic_mask")
# gi_replay 连拍的 --burst-read 通道名
BURST_READ = {"tone": "tonemapped", "light": "lit_hdr", "depth": "depth", "albedo": "albedo",
              "normal": "normal", "material": "material", "mv": "motion_vectors", "ui": "ui", "uimatte": "ui_layer"}


def cam_delta_pair_active(props):
    """Return True iff debug.knobs.framedump_cam_delta is active in pair mode (emitting q/k/p right-view channels)."""
    spec = str((props or {}).get("debug.knobs.framedump_cam_delta") or "").strip()
    if not spec or spec.lower() in ("0", "off", "false"):
        return False
    pair = True
    vals = []
    for raw_tok in spec.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        if tok == "pair":
            pair = True
            continue
        if tok == "replace":
            pair = False
            continue
        if len(vals) < 5:
            try:
                v = float(tok)
            except ValueError:
                return False
            if v != v or abs(v) == float("inf"):
                return False
            vals.append(v)
    return pair and sum(abs(v) for v in vals) > 1.0e-7


def read_channels(value):
    """framedump_beauty_read 的通道串 (tone,light,depth,...) → 通道名集合。空项、不认识的名字抛 ValueError:
    采集开工前和发布时用同一个解析, 不会一边忽略一边拒收。"""
    names = value.split(",")
    unknown = [n for n in names if n not in BURST_READ]
    if unknown:
        raise ValueError(f"读回通道串 {value!r} 里有空项或不认识的通道 {unknown}")
    return {BURST_READ[n] for n in names}


def beauty_channels(props):
    """原神批量/连拍层按 framedump_beauty_read 读回的通道 (连拍是 --burst-read, 批量带 --ui 时六个全读); 没设就是默认四个。
    若启用了 framedump_cam_delta 的 pair 模式，自动附带对应右视角通道 (right_*)。"""
    read = props.get("debug.knobs.framedump_beauty_read")
    base = tuple(c for c in CHANNELS if c in read_channels(read)) if read else BEAUTY_CHANNELS
    if not cam_delta_pair_active(props):
        return base
    extras = tuple(RIGHT_VIEW_MAP[c] for c in base if c in RIGHT_VIEW_MAP)
    return base + extras


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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
        if (
            (check and int(height) not in heights)
            or (stage == "u" and "ui" not in channels)
            or (stage == "s" and "dynamic_mask" not in channels)
        ):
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


def frame_problem(manifest, heights, channels):
    """一帧重画清单能不能交付, 采集删手机上的原件前、发布前、节点 QC 同一条: 读回的 GPU 栅栏要过 (fence_ok); 列的读回要是
    实际要的档位和通道 (frame_channels; tone-check 诊断段不进数据集, 不核读回)。能交付返回 None, 不能返回原因。"""
    if manifest.get("fence_ok") is not True:
        return "failed readback fence"
    if (manifest.get("passes") or {}).get("tone_check"):
        return None
    return frame_channels(manifest["files"], manifest["frame"], heights, channels)


def repeated_frames(records):
    """批量各段要收的帧和它的前一帧 (frame、previous) 里, 出现在不止一处的帧号 → 用到它的段 (帧号按 10 位)。
    采集提交前和发布前同一条规则: 有重复就整批不收。"""
    where = {}
    for record in records:
        for key in ("frame", "previous"):
            if record.get(key) is not None:
                where.setdefault(f"{int(record[key]):010d}", []).append(record["label"])
    return {frame: labels for frame, labels in sorted(where.items()) if len(labels) > 1}


def committed_frames(replay_dir):
    """gi_replay 分段暂存的批量 (报告 batch.staged) 里收下的重画清单。发布、节点 QC 和别的读回目录的工具都从这里取, 规则只有
    这一份。按实际路径 (解开符号链接) 找所属那一轮的报告: replay_dir 是 <轮>/replay (各段) 或 <轮>/replay/<段> (只这一段,
    没提交就是空)。全批帧号不能重复; 每个已提交段读 <轮>/replay/<段>/<段>_replay.json, 有前一帧时 <段>_prev_replay.json,
    帧号要等于报告记的, 要能交付 (frame_problem: 栅栏、报告的档位和通道), 每个读回的字节数和 sha256 要等于报告里采集时和设备核对过的
    (files / previous_files 里要有它; tone-check 诊断段不进数据集, 采集途中就能删它的 raw, 不核读回)。不对抛 ValueError。
    读回目录的工具只用这里的清单和清单列的读回, 不再扫目录。
    返回 (<轮>/replay, [{"path": 清单, "manifest": 清单内容, "previous": 是不是前一帧, "sha256": {读回路径: 摘要}}]);
    平铺的采集 (上一级、上两级都没有分段的报告) 返回 None。"""
    path = os.path.realpath(replay_dir)
    for run, label in ((os.path.dirname(path), None), (os.path.dirname(os.path.dirname(path)), os.path.basename(path))):
        if os.path.isfile(os.path.join(run, "report.json")):
            break
    else:
        return None
    with open(os.path.join(run, "report.json")) as f:
        report = json.load(f)
    batch = report.get("batch") or {}
    if not batch.get("staged"):
        return None
    repeated = repeated_frames(batch["frames"])
    if repeated:
        raise ValueError(f"{run}/report.json: frames taken by more than one segment {repeated}")
    heights = [int(h) for h in str(report["heights"]).split(",")]
    channels = beauty_channels(report.get("props") or {})
    root, items = os.path.join(run, "replay"), []
    for record in batch["frames"]:
        if not record.get("committed") or label not in (None, record["label"]):
            continue
        directory = os.path.join(root, record["label"])
        wanted = [(f"{record['label']}_replay.json", record["frame"], record.get("files"), False)]
        if record.get("previous") is not None:
            wanted.append((f"{record['label']}_prev_replay.json", record["previous"], record.get("previous_files"), True))
        for name, number, evidence, previous in wanted:
            manifest_path = os.path.join(directory, name)
            if not os.path.isfile(manifest_path):
                raise ValueError(f"{manifest_path}: committed segment record missing")
            with open(manifest_path) as f:
                manifest = json.load(f)
            if manifest["frame"] != int(number):
                raise ValueError(f"{manifest_path}: frame {manifest['frame']} is not the reported {int(number)}")
            why = frame_problem(manifest, heights, channels)
            if why:
                raise ValueError(f"{manifest_path}: {why}")
            sums = {}
            if not (manifest.get("passes") or {}).get("tone_check"):
                for raw in manifest["files"]:
                    match = RAW.fullmatch(raw)
                    if not match:
                        continue
                    raw_path = os.path.join(directory, raw)
                    size = os.path.getsize(raw_path) if os.path.isfile(raw_path) else None
                    sums[raw_path] = sha256_file(raw_path) if size is not None else None
                    if size != int(match.group(4)) * int(match.group(5)) * 4 or (evidence or {}).get(raw) != {
                            "bytes": size, "sha256": sums[raw_path]}:   # 报告里没记它 (files / previous_files 缺) 也不收
                        raise ValueError(f"{raw_path}: raw size or capture digest mismatch")
            items.append({"path": manifest_path, "manifest": manifest, "previous": previous, "sha256": sums})
    return root, items
