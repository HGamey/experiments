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
"""

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from release_manifest import make_manifest, read, save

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
    preview = read(args.manifest.parent / "previews.json")
    if [(f["job"], f["frame"]) for f in doc["frames"]] != [
        (f["job"], f["frame"]) for f in preview["frames"]
    ] or (doc["dataset"], doc["version"]) != (preview["dataset"], preview["version"]):
        raise ValueError("preview index and manifest describe different datasets or frames")
    required = {"dataset-manifest": args.manifest.name, "previews": "previews.json"}
    if (args.manifest.parent / "release-qc.json").exists():
        required["release-qc"] = "release-qc.json"
    for name, path in required.items():
        source = {"name": name, "kind": "job_output", "job_id": args.publish_job, "path": path}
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


def job_id(value):
    if not re.fullmatch(r"[a-f0-9]{12}", value):
        raise argparse.ArgumentTypeError("expected a 12-digit hex job ID")
    return value


def previews(args):
    from release_images import make_previews

    make_previews(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=DESCRIPTION)
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("manifest", help="读取一或多个作业，核对 raw、帧时间或 beauty QC")
    m.add_argument(
        "--template", type=Path, required=True, help="登记模板，读取 dataset、labels 和 limitations"
    )
    m.add_argument("--job", action="append", required=True, help="下载的作业目录，可重复")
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
        help="原神批量去掉近乎重复的机位：最低档成品色半分辨率的平均差（0–255）小于这个值就只留最早的一帧，旧版用 16",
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
        "--hgamey", type=Path, required=True, help="HGamey/hgamey 检出目录，使用其中的官方 manifest()"
    )
    r.add_argument("--out", type=Path, required=True, help="输出 result.json，放在发布目录外")
    r.set_defaults(run=result)
    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{args.command}: {exc}\n")


if __name__ == "__main__":
    main()
