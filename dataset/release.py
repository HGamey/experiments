#!/usr/bin/env python3
"""从已下载的采集作业发布可浏览的数据集（Python 3、NumPy、Pillow）。

为预览和 beauty 质检安装依赖（python3 -m pip install numpy pillow）。
准备两个仓库 experiments、hgamey，在 experiments 根目录执行下例。每个 --job
指向 pf-node out 下载的完整作业目录（目录名为 12 位作业号），可重复传入。
模板是 result.json 的 JSON 对象，最小示例：
  {"result_id":"city-flight-20261204","title":"都市飞行连拍",
   "labels":{"game_id":"com.unity.megacity.metro"},
   "dataset":{"name":"都市飞行","version":"20261204","purpose":"视频超分与插帧"},
   "limitations":["填写实测连拍帧率、时间戳口径和画面限制"]}
按需要补充 labels.game_version、labels.device、origin、claims 以及自有证据 sources/metrics。
若 pf-node 未在 PATH 中，先把 PF_NODE_CLI 环境变量设为自己的 pf-node 绝对路径。

  python3 dataset/release.py manifest --template template.json --scene 都市飞行 \\
      --job pf-node-out/0123456789ab --out work/publish/dataset-manifest.json
  python3 dataset/release.py previews --manifest work/publish/dataset-manifest.json \\
      --job pf-node-out/0123456789ab
  python3 dataset/release.py plan --manifest work/publish/dataset-manifest.json --stage work/upload

plan 按实际大小打印 repro/publish_reports.py 发布命令。小数据集一次发布。
如有 qa_report.json 等附加报告，用 plan --extra 同批发布；模板中的 job_output 来源可用
"job_id":"@publish" 引用该索引作业，path 填发布目录内的文件名。
大数据集先逐个发图片分包，等每个作业成功，再按编号顺序运行 link，发布索引目录。
用 pf-node wait 作业号 确认索引发布成功后运行：
  python3 dataset/release.py result --template template.json --hgamey ../hgamey \\
      --manifest work/upload/index/dataset-manifest.json --publish-job abcdef012345 --out work/result.json
result 用 hgamey/harness-ops/node/node_results.py 的 manifest() 校验，再打印登记命令。
上述本地子命令仅读写文件。publish 和 register 由操作者执行打印的命令。

两种输入均按 replay.json 声明逐项核对四字节像素和档位。Megacity 前向附件 a1 为
HDR、a0 为深度、可选 t_a1 为无 HUD 的成品，连拍还核对报告及 index.csv 的呈现时间。beauty 的 t_a0/l_a0/
g_a1/g_a3 对应成品、光照、本色、深度。后者把逐帧图像 QC 与 replay.json 的
unreplayed、native_history、tone_check、rebind 保存在 release-qc.json，默认只收通过帧。
预览保留同位置原像素细节和整幅原尺寸 PNG。HDR 用固定 Reinhard+sRGB，深度用该帧
1080 档（缺失时取最接近档）的非零 1–99.5 百分位对比度。训练原件仍由清单指向 raw。

无损压缩版：已登记版本的 raw 用 export_compact.py 转成 PNG / OpenEXR，放在中心的数据集存档目录
（hgamey node_service 的 --dataset-archive）下的 frames/<帧>/ 后，可以删掉 raw，另登记一版指向转好的文件。
帧名和平台下载里的一样（<作业前 8 位>-<帧号>）。compact-manifest 逐帧读 <存档目录>/frames/<帧>/frame.json，
清单里每个文件换成 archive:frames/<帧>/<文件>，记转好的文件的字节数、sha256、格式、数值含义，原 raw 的
格式、字节数、sha256、位置留在 raw 里；某帧没转、或记的原 raw sha256 和旧清单不同就报错。
--add-frames 追加旧清单里没有的已转帧（条目取自其 frame.json）。预览和 release-qc.json 沿用旧版索引作业的，
不重新生成：把旧索引作业的 dataset-manifest.json、previews.json、release-qc.json 下载到 old/，然后
  python3 dataset/release.py compact-manifest --old old/dataset-manifest.json --root 存档目录 \
      --out work/compact/dataset-manifest.json
它打印清单的发布命令（work/compact 里只放这个清单）。发布成功后，模板沿用旧版的（版本名不变，换一个
result_id，可加 "supersedes": "旧 result_id"）：
  python3 dataset/release.py result --template template.json --hgamey ../hgamey \
      --manifest work/compact/dataset-manifest.json --publish-job 新清单作业 \
      --previews-job 旧索引作业 --previews-dir old --out work/result.json
登记里 dataset-manifest 指向新清单作业，previews、release-qc 指向旧索引作业；追加的帧没有预览。
"""

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from release_manifest import CHANNELS, link_previous, make_manifest, read, save, ui_layer_note, with_ui_layer_note
from translucent_qc import DEFAULT_MAX_GAP_S

HERE = Path(__file__).resolve()
DESCRIPTION = argparse.RawDescriptionHelpFormatter
PF_NODE = os.environ.get("PF_NODE_CLI", "pf-node")
DEFAULT_PART_MIB = 48
MAX_PICTURES_PER_PART = 2500


def publish_command(directory):
    commit = subprocess.check_output(["git", "-C", str(HERE.parent), "rev-parse", "HEAD"], text=True).strip()
    return shlex.join(
        [
            PF_NODE,
            "--experiment",
            commit,
            "--label",
            "发布数据集清单或预览图片",
            "--detach",
            "experiment",
            "repro/publish_reports.py",
            "--reports",
            str(directory),
        ]
    )


def batches(paths, root, limit):
    batch, size = [], 0
    for path in paths:
        n = (root / path).stat().st_size
        if n > limit:
            raise ValueError(f"{path}: exceeds part limit, increase --part-mib")
        if batch and (size + n > limit or len(batch) >= MAX_PICTURES_PER_PART):
            yield batch
            batch, size = [], 0
        batch.append(path)
        size += n
    if batch:
        yield batch


def link_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def plan(args):
    root, stage = args.manifest.parent.resolve(), args.stage.resolve()
    if root == stage or root in stage.parents:
        raise ValueError("--stage must be outside the directory being published")
    preview = read(root / "previews.json")
    paths = preview["files"]
    for name in paths:
        path = Path(name)
        if (
            len(path.parts) != 3
            or path.parts[0] != "frames"
            or not (root / path).resolve().is_relative_to(root / "frames")
        ):
            raise ValueError(f"expected a local frames/<key>/<picture> in the preview index: {name}")
    extras = [args.manifest, *args.extra]
    if (root / "release-qc.json").exists():
        extras.append(root / "release-qc.json")
    names = [p.name for p in extras] + ["previews.json"]
    if len(set(names)) != len(names):
        raise ValueError("published index documents must have distinct names")
    limit = args.part_mib << 20
    groups = list(batches(paths, root, limit))
    index_size = (root / "previews.json").stat().st_size + sum(p.stat().st_size for p in extras)
    if index_size > limit:
        raise ValueError("index documents exceed --part-mib")
    stage.mkdir(parents=True, exist_ok=False)
    index_dir = stage / "index"
    for p in extras:
        link_file(p, index_dir / p.name)
    if len(groups) == 1 and sum((root / p).stat().st_size for p in paths) + index_size <= limit:
        link_file(root / "previews.json", index_dir / "previews.json")
        for name in paths:
            link_file(root / name, index_dir / name)
        print(publish_command(index_dir))
        return
    for i, group in enumerate(groups, 1):
        part = stage / f"part-{i:04d}"
        for name in group:
            link_file(root / name, part / name)
        print(publish_command(part))
    save(stage / "parts.json", {"previews": preview, "parts": groups})
    print(
        f"# Wait for each part to finish successfully, then supply job IDs in the printed order ({len(groups)}):"
    )
    placeholders = [f"JOB{i}" for i in range(1, len(groups) + 1)]
    print(shlex.join(["python3", str(HERE), "link", "--stage", str(stage), "--part-jobs", *placeholders]))


def link(args):
    spec = read(args.stage / "parts.json")
    groups = spec["parts"]
    if len(args.part_jobs) != len(groups) or len(set(args.part_jobs)) != len(groups):
        raise ValueError(f"expected {len(groups)} distinct publisher job IDs in part order")
    locators = {p: f"job:{job}:{p}" for job, group in zip(args.part_jobs, groups) for p in group}
    index = spec["previews"]
    index["files"] = [locators[p] for p in index["files"]]
    save(args.stage / "index/previews.json", index)
    print(publish_command(args.stage / "index"))


def result(args):
    template = read(args.template)
    doc = read(args.manifest)
    dataset = template["dataset"]
    if (dataset["name"], dataset["version"], template["labels"]["game_id"]) != (
        doc["dataset"],
        doc["version"],
        doc["game_id"],
    ):
        raise ValueError("dataset name, version or game_id differs from the manifest")
    if any(not frame.get("qc", {}).get("keep", True) for frame in doc["frames"]):
        raise ValueError(
            "inspection manifest contains rejected frames; use the default manifest selection to register"
        )
    # 有界面层时登记也写编码、贴回公式和这一版的实测 (模板沿用上一版的那条换掉)
    template["limitations"] = with_ui_layer_note(template.get("limitations", []), doc.get("ui_layer"))
    template.update(schema="phonefarm/result@1")
    template.setdefault("job_id", doc["jobs"][0])
    if template["job_id"] not in doc["jobs"]:
        raise ValueError("template job_id is not among the inventoried captures")
    dataset.update(
        pairing=doc["pairing"],
        frames=len(doc["frames"]),
        scenes=len(doc["scenes"]),
        size_bytes=doc["size_bytes"],
    )
    sources = template.setdefault("sources", [])
    for source in sources:
        if source.get("kind") == "job_output" and source.get("job_id") == "@publish":
            source["job_id"] = args.publish_job
    index = args.previews_dir or args.manifest.parent
    preview = read(index / "previews.json")
    listed = [(f["job"], f["frame"]) for f in doc["frames"]]
    shown = [(f["job"], f["frame"]) for f in preview["frames"]]
    # Reused previews may leave out frames the new version added.
    if (shown != listed if args.previews_job is None else not set(shown) <= set(listed)) or (
        doc["dataset"],
        doc["version"],
    ) != (preview["dataset"], preview["version"]):
        raise ValueError("preview index and manifest describe different datasets or frames")
    previews_job = args.previews_job or args.publish_job
    required = {
        "dataset-manifest": (args.publish_job, args.manifest.name),
        "previews": (previews_job, "previews.json"),
    }
    if (index / "release-qc.json").exists():
        required["release-qc"] = (previews_job, "release-qc.json")
    for name, (job, path) in required.items():
        source = {"name": name, "kind": "job_output", "job_id": job, "path": path}
        existing = next((i for i, s in enumerate(sources) if s["name"] == name), None)
        if existing is None:
            sources.append(source)
        else:
            sources[existing] = source
    node = args.hgamey / "harness-ops/node"
    if not (node / "node_results.py").is_file():
        raise ValueError("--hgamey must point to a checkout containing harness-ops/node/node_results.py")
    sys.path.insert(0, str(node.resolve()))
    from node_results import manifest

    manifest(template)
    save(args.out, template)
    print(shlex.join([PF_NODE, "results", "register", str(args.out)]))


def frame_name(entry, number):
    """The frame's name on the platform (hgamey dataset_download): <job[:8]>-<frame>, or frame-<n> without them."""
    job, frame = entry.get("job"), entry.get("frame")
    if isinstance(job, str) and frame is not None:
        return f"{job[:8]}-{re.sub(r'[^A-Za-z0-9_.-]', '_', str(frame))[:64]}"
    return f"frame-{number:04d}"


def compact_tiers(folder, root):
    """A compact frame directory (export_compact.py) -> its frame.json and its files as manifest tiers, each with an
    archive: path relative to the archive root."""
    meta = read(folder / "frame.json")
    at = folder.resolve().relative_to(root)
    tiers = {}
    for tier, members in meta["tiers"].items():
        for channel, item in members.items():
            size = (folder / item["file"]).stat().st_size
            if size != item["bytes"]:
                raise ValueError(f"{folder / item['file']}: {size} bytes, frame.json says {item['bytes']}")
            entry = {
                "path": f"archive:{(at / item['file']).as_posix()}",
                **{k: item[k] for k in ("bytes", "sha256", "format", "size", "row_order", "meaning")},
            }
            if "raw" in item:
                entry["raw"] = item["raw"]
            for opt in (
                "alpha_omitted_constant",
                "alpha_sidecar",
                "alpha_sidecar_channel",
                "raw_channel",
                "raw_byte_index",
                "depth_convention",
                "depth_converted_from",
            ):
                if opt in item:
                    entry[opt] = item[opt]
            tiers.setdefault(tier, {})[channel] = entry
    return meta, tiers


def compact_manifest(args):
    doc = read(args.old)
    root = args.root.resolve()
    frames = []
    for number, entry in enumerate(doc["frames"], 1):
        name = frame_name(entry, number)
        folder = root / "frames" / name
        if not (folder / "frame.json").is_file():
            raise ValueError(f"{name}: not converted, no {folder / 'frame.json'}")
        meta, tiers = compact_tiers(folder, root)
        # --old 可以是已经压缩过的清单 (在压缩版上再追加帧): 那里每个文件原 raw 的 sha256 在 raw 字段 (忽略拆出的 *_alpha sidecar)
        old = {
            (t, c): item.get("raw", item)["sha256"]
            for t, members in entry["tiers"].items()
            for c, item in members.items()
            if not item.get("raw_channel")
        }
        new = {
            (t, c): item["raw"].get("sha256")
            for t, members in tiers.items()
            for c, item in members.items()
            if not item.get("raw_channel")
        }
        if new != old:
            differ = sorted(f"{t}/{c}" for t, c in old.keys() | new.keys() if old.get((t, c)) != new.get((t, c)))
            raise ValueError(f"{name}: converted from other raw files than the old manifest's ({', '.join(differ)})")
        merged = {**entry, "tiers": tiers}
        if meta.get("depth_converted_from"):
            for k in (
                "camera_proj",
                "camera_vp",
                "camera_zbuffer_params",
                "camera_meta",
                "cam_delta",
                "depth_convention",
                "depth_converted_from",
            ):
                if k in meta:
                    merged[k] = meta[k]
        frames.append(merged)
    for folder in args.add_frames:
        meta, tiers = compact_tiers(folder, root)
        # dataset and name come from the platform download, export from export_compact: not manifest entry fields.
        entry = {k: v for k, v in meta.items() if k not in ("dataset", "name", "export", "tiers")}
        frames.append({**entry, "tiers": tiers})
    # 成对的前一帧和它那一帧要一起在这一版里, 同一作业、正好差一帧、两边互相记 (追加时漏了一边或对不上就不发)
    by = {(f["job"], f["frame"]): f for f in frames}
    lone = [f"{f['job'][:8]}-{f['frame']}" for f in frames
            if ("previous_of" in f and (f["previous_of"] != f["frame"] + 1 or (f["job"], f["previous_of"]) not in by
                                         or by[f["job"], f["previous_of"]].get("previous") != f["frame"]))
            or ("previous" in f and (f["previous"] != f["frame"] - 1 or (f["job"], f["previous"]) not in by
                                      or by[f["job"], f["previous"]].get("previous_of") != f["frame"]))]
    if lone:
        raise ValueError(f"{', '.join(lone)}: not a pair with the frame right before or after it in this version; add both")
    twice = [name for name, n in Counter(frame_name(f, i) for i, f in enumerate(frames, 1)).items() if n > 1]
    if twice:
        raise ValueError(f"two frames would be named {', '.join(twice)}")
    counts = Counter(f["scene"] for f in frames)
    doc.update(
        frames=frames,
        jobs=list(dict.fromkeys(f["job"] for f in frames)),
        scenes=list(counts),
        scene_frame_counts=counts,
        size_bytes=sum(a["bytes"] for f in frames for t in f["tiers"].values() for a in t.values()),
        compact={
            "by": "HGamey/experiments dataset/export_compact.py",
            "formats": "PNG / OpenEXR",
            "lossless": "每个文件由 raw 无损转换，读回后和 raw 解码的数组逐位相同",
            "row_order": "top_first",
            "raw_size_bytes": sum(a["raw"]["bytes"] for f in frames for t in f["tiers"].values() for a in t.values() if "raw" in a),
            "files": "frames 里每个文件记转换后的格式、数值含义、字节数和 sha256，"
            "原 raw 的格式、字节数、sha256、位置记在 raw 里",
        },
    )
    # 追加的帧可能带旧版没有的通道 (比如界面层): 通道目录 (旧清单可以没有) 和界面层实测都按这一版的帧
    if "channels" in doc:
        present = {c: item["raw"]["format"] for f in frames for t in f["tiers"].values() for c, item in t.items() if "raw" in item}
        doc["channels"] = {c: doc["channels"].get(c, present.get(c)) for c in CHANNELS if c in doc["channels"] or c in present}
    note = ui_layer_note(frames)
    doc["limitations"] = with_ui_layer_note(doc.get("limitations", []), note)
    converted_from = next((f.get("depth_converted_from") for f in frames if f.get("depth_converted_from")), None)
    if converted_from and not any(
        isinstance((m.get("depth") or {}).get("depth_convention"), str)
        and m["depth"]["depth_convention"].lower().startswith("standard_z")
        for f in frames
        for m in f["tiers"].values()
    ):
        if isinstance(doc.get("render"), dict):
            doc["render"] = {
                **doc["render"],
                "depth_convention": "reverse_z",
                "depth_converted_from": converted_from,
            }
        if isinstance(doc.get("limitations"), list):
            doc["limitations"] = [
                lim for lim in doc["limitations"]
                if not (isinstance(lim, str) and lim.startswith("深度通道采用 OpenGL ES Standard-Z 约定"))
            ]
    if note:
        doc["ui_layer"] = note
    previous = link_previous(frames)
    if previous:
        doc["previous_frames"] = previous
    save(args.out, doc)
    print(f"{args.out}: {len(frames)} frames, {doc['size_bytes']} bytes, raw {doc['compact']['raw_size_bytes']}")
    print(publish_command(args.out.parent))


def job_id(value):
    if not re.fullmatch(r"[a-f0-9]{12}", value):
        raise argparse.ArgumentTypeError("expected a 12-digit hex job ID")
    return value


def previews(args):
    from release_images import make_previews

    make_previews(args)


def center_publish(args):
    """Run manifest + previews directly on the center node (reading raw jobs via HG_JOBS_DIR) into --out-dir (@out)."""
    from release_images import make_previews

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "dataset-manifest.json"
    m_args = argparse.Namespace(
        template=args.template,
        job=args.job,
        scene=args.scene,
        render_description=args.render_description,
        include_rejected=False,
        out=manifest_path,
        workers=args.workers,
        exclude=args.exclude,
        dedupe=args.dedupe,
        run_ids=getattr(args, "run_ids", None),
        keep_composited_ui=getattr(args, "keep_composited_ui", False),
        sparse_3d_menu=getattr(args, "sparse_3d_menu", False),
        quality_annotations=getattr(args, "quality_annotations", None),
        keep_excluded_as_tags=getattr(args, "keep_excluded_as_tags", False),
        missing_channel_reasons=getattr(args, "missing_channel_reasons", None),
        require_missing_channel_reasons=getattr(args, "require_missing_channel_reasons", False),
    )
    make_manifest(m_args)
    p_args = argparse.Namespace(
        manifest=manifest_path,
        job=args.job,
        whole_format=args.whole_format,
        legacy_previews=getattr(args, "legacy_previews", True),
        workers=args.workers,
    )
    make_previews(p_args)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=DESCRIPTION)
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("manifest", help="读取一或多个作业，核对 raw、帧时间或 beauty QC")
    m.add_argument(
        "--template", type=Path, required=True, help="登记模板，读取 dataset、labels 和 limitations"
    )
    m.add_argument("--job", action="append", required=True, help="下载的作业目录（或作业下的具体本轮采集目录），可重复")
    m.add_argument(
        "--run",
        dest="run_ids",
        action="append",
        default=[],
        help="同一作业目录下存在多轮采集时指定本轮运行 ID（多作业时用 <作业ID>=<运行ID>）",
    )
    m.add_argument("--scene", help="场景名称，缺省读取采集报告的 batch.scene")
    m.add_argument("--render-description", help="前向主 pass 的采集说明，写入 render.description")
    m.add_argument(
        "--include-rejected",
        action="store_true",
        help="离线检查也保留 beauty QC 拒绝帧及原因，此清单只用于审阅",
    )
    m.add_argument(
        "--out", type=Path, required=True, help="输出清单，通常为独立目录内的 dataset-manifest.json"
    )
    m.add_argument("--workers", type=int, default=1, help="逐帧核对和 QC 的进程数（长连拍上千帧时用）")
    m.add_argument(
        "--exclude", type=Path, help='不收的帧：JSON {"<作业>:<帧号>": "原因"}，原因写进 release-qc.json'
    )
    m.add_argument(
        "--dedupe",
        type=float,
        help="原神批量去掉近乎重复的机位：最低档成品色半分辨率按平均亮度归一化后（release_manifest.dedupe_image）"
        "的平均差（0–255）小于这个值就只留最早的一帧；12-11 以前的版本不归一化，用过 16、12",
    )
    m.add_argument(
        "--max-gap-s",
        type=float,
        default=DEFAULT_MAX_GAP_S,
        help=f"连拍按时间停顿断开连续段的阈值（秒，默认 {DEFAULT_MAX_GAP_S}；设 0 表示仅按帧号连续）",
    )
    m.add_argument(
        "--sparse-3d-menu",
        action="store_true",
        help="非实机 3D 角色菜单（单角色前景、无地形背景）：允许稀疏非零深度（>=1%%）及轮廓抗锯齿法线 unit_frac>=0.80（仍强制 norm_med≈1.0 与原生锐度）",
    )
    m.add_argument(
        "--keep-composited-ui",
        action="store_true",
        help="存在 ui_layer 时仍保留合成版 ui 通道（默认只留无 UI tonemapped + 独立透明 ui_layer，省 1 份全分辨率 PNG）",
    )
    m.add_argument(
        "--quality-annotations",
        type=Path,
        default=None,
        help="可选：将 hgamey/quality-annotations@1（或 adversarial_audit --json 报告）非破坏性合并写入清单（保留连续帧并记录逐帧标签）",
    )
    m.add_argument(
        "--keep-excluded-as-tags",
        action="store_true",
        help="不删帧不挖洞：将 --exclude / --dedupe / QC 未通过帧保留在连续序列中，并写入 quality_pass=false 与 quality_flags/quality_reason_zh 标签",
    )
    m.add_argument(
        "--missing-channel-reasons",
        default=None,
        help="可选：基准 8 通道缺失原因 JSON 文件路径或内联 JSON 对象（{\"<channel>\": \"<简明中文技术原因>\"}），写入 manifest.missing_channels",
    )
    m.add_argument(
        "--require-missing-channel-reasons",
        action="store_true",
        help="严格要求任意缺失的基准 8 通道均提供非空技术原因，否则拒绝生成清单",
    )
    m.set_defaults(run=make_manifest)
    p = sub.add_parser(
        "previews", help="在清单旁生成每帧、档位和通道的整图、细节、原尺寸 PNG 及 previews.json"
    )
    p.add_argument("--manifest", type=Path, required=True, help="manifest 子命令生成的清单")
    p.add_argument("--job", action="append", required=True, help="原件所在作业目录，每个作业传一次")
    p.add_argument(
        "--whole-format",
        choices=["png", "jpeg"],
        default="png",
        help="缩略整图格式，默认 PNG，旧版用 JPEG 85",
    )
    p.add_argument(
        "--legacy-previews",
        action="store_true",
        help="复现旧版整图与细节索引（省略原尺寸 PNG），配合 --whole-format jpeg",
    )
    p.add_argument("--workers", type=int, default=1, help="逐帧生成图片的进程数")
    p.set_defaults(run=previews)
    s = sub.add_parser("plan", help="生成发布命令，按需将图片分包")
    s.add_argument("--manifest", type=Path, required=True, help="与 previews.json 同目录的清单")
    s.add_argument("--extra", type=Path, action="append", default=[], help="需要一同发布的额外报告，可重复")
    s.add_argument("--stage", type=Path, required=True, help="分包用的新目录，必须在发布目录外")
    s.add_argument("--part-mib", type=int, default=DEFAULT_PART_MIB, help="每个图片包最大 MiB，默认 48")
    s.set_defaults(run=plan)
    l = sub.add_parser("link", help="把分包作业号写进预览索引，打印索引发布命令")
    l.add_argument("--stage", type=Path, required=True, help="plan 生成的分包目录")
    l.add_argument(
        "--part-jobs", nargs="+", required=True, type=job_id, help="按 part 编号顺序填写发布成功的作业号"
    )
    l.set_defaults(run=link)
    r = sub.add_parser("result", help="本地校验并生成登记文件，打印 pf-node results register 命令")
    r.add_argument(
        "--template", type=Path, required=True, help="phonefarm/result@1 模板，附加来源、声明、指标照录"
    )
    r.add_argument(
        "--manifest", type=Path, required=True, help="指向已发布清单的本地副本，文件名须与发布内容一致"
    )
    r.add_argument("--publish-job", type=job_id, required=True, help="包含清单和 previews.json 的索引作业号")
    r.add_argument(
        "--previews-job",
        type=job_id,
        help="previews.json 和 release-qc.json 沿用这个已发布的索引作业（旧版本的），不用 --publish-job 的",
    )
    r.add_argument(
        "--previews-dir", type=Path, help="previews.json、release-qc.json 的本地副本所在目录，缺省为清单所在目录"
    )
    r.add_argument(
        "--hgamey", type=Path, required=True, help="HGamey/hgamey 检出目录，使用其中的官方 manifest()"
    )
    r.add_argument("--out", type=Path, required=True, help="输出 result.json，放在发布目录外")
    r.set_defaults(run=result)
    c = sub.add_parser("compact-manifest", help="已登记版本的帧转成 PNG / OpenEXR 存档后，生成指向存档的清单")
    c.add_argument("--old", type=Path, required=True, help="旧版本（raw）的 dataset-manifest.json")
    c.add_argument("--root", type=Path, required=True, help="数据集存档目录，帧在其下的 frames/<帧>/")
    c.add_argument(
        "--add-frames", type=Path, nargs="+", default=[], help="追加旧清单里没有的已转帧目录，须在存档目录下"
    )
    c.add_argument("--out", type=Path, required=True, help="输出清单，放在只发布它的独立目录里")
    c.set_defaults(run=compact_manifest)
    cp = sub.add_parser(
        "center-publish",
        help="在中心机直接执行 manifest + previews（--job 可直接传 12 位作业 ID，通过 HG_JOBS_DIR 定位 raw）并输出到 --out-dir",
    )
    cp.add_argument("--template", type=Path, required=True, help="登记模板")
    cp.add_argument("--job", action="append", required=True, help="作业目录、具体本轮采集目录或 12 位作业 ID（读 HG_JOBS_DIR/<id>/out）")
    cp.add_argument(
        "--run",
        dest="run_ids",
        action="append",
        default=[],
        help="同一作业目录下存在多轮采集时指定本轮运行 ID（多作业时用 <作业ID>=<运行ID>）",
    )
    cp.add_argument("--scene", help="场景名称，缺省读取采集报告的 batch.scene")
    cp.add_argument("--render-description", help="前向主 pass 采集说明")
    cp.add_argument("--workers", type=int, default=4, help="并发进程数")
    cp.add_argument("--exclude", type=Path, help="排除帧 JSON")
    cp.add_argument("--dedupe", type=float, help="亮度归一化去重阈值")
    cp.add_argument(
        "--quality-annotations",
        type=Path,
        default=None,
        help="可选：将 hgamey/quality-annotations@1 非破坏性合并写入清单（不删帧不挖洞）",
    )
    cp.add_argument(
        "--keep-excluded-as-tags",
        action="store_true",
        help="不删帧不挖洞：将 --exclude / --dedupe 命中帧保留在连续序列中并打质量标签",
    )
    cp.add_argument(
        "--missing-channel-reasons",
        default=None,
        help="可选：基准 8 通道缺失原因 JSON 文件路径或内联 JSON 对象，写入 manifest.missing_channels",
    )
    cp.add_argument(
        "--require-missing-channel-reasons",
        action="store_true",
        help="严格要求任意缺失的基准 8 通道均提供非空技术原因，否则拒绝发布",
    )
    cp.add_argument("--whole-format", choices=["png", "jpeg"], default="jpeg", help="缩略整图格式，默认 JPEG")
    cp_orig = cp.add_mutually_exclusive_group()
    cp_orig.add_argument(
        "--legacy-previews",
        dest="legacy_previews",
        action="store_true",
        default=argparse.SUPPRESS,
        help="省略原尺寸 PNG，只出整图与细节图（center-publish 默认行为，保留此参数兼容旧调用）",
    )
    cp_orig.add_argument(
        "--include-original",
        dest="legacy_previews",
        action="store_false",
        default=argparse.SUPPRESS,
        help="额外输出每帧每档每通道的原尺寸无损 PNG（默认不输出，避免中心预览作业重复膨胀）",
    )
    cp.add_argument(
        "--keep-composited-ui",
        action="store_true",
        help="存在 ui_layer 时仍保留合成版 ui 通道（默认只留无 UI tonemapped + 独立透明 ui_layer）",
    )
    cp.add_argument(
        "--sparse-3d-menu",
        action="store_true",
        help="非实机 3D 角色菜单（单角色前景、无地形背景）：允许稀疏非零深度（>=1%%）及轮廓抗锯齿法线 unit_frac>=0.80（仍强制 norm_med≈1.0 与原生锐度）",
    )
    cp.add_argument("--out-dir", type=Path, required=True, help="输出目录（中心作业传 @out）")
    cp.set_defaults(run=center_publish, legacy_previews=True)
    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{args.command}: {exc}\n")


if __name__ == "__main__":
    main()
