#!/usr/bin/env python3
"""按显式清单剔除数据集里的帧，生成「只换清单、不重转帧」的新版 dataset-manifest.json。

场景：已登记的精简版（compact）数据集经人工或视觉体检发现少量废帧（镜头被墙面/树叶大面积遮挡、
角色穿模、严重拖影等），不适合重采也没有 raw。这里只改清单：被剔除的帧从 `frames` 移到
`excluded_frames`（记原因和原切分），档位文件仍引用同一份存档，字节不动。

和 translucent_qc.py --filter-version 同一套机制，区别是剔除依据是显式清单而不是扫描报告：
  - 连拍数据集：按剩余帧重新切连续段（同作业、帧号连续、间隔不超过 --max-gap-s），
    `segments` / 每帧 `segment` / `elapsed_ns` 都按新的段重算，不会把中间被剔掉的帧两侧
    当成连续。
  - previews.json、release-qc.json 同步：预览去掉被剔帧，release-qc 里被剔帧标 keep=false。

用法（中心机平台实验作业）：
  pf-node --experiment <提交> --research gi-native-multires-20261125 --device-access none \\
    --label "..." --detach \\
    experiment dataset/frame_exclude.py --result <精简版 result_id> \\
      --exclude exclude.json --filter-version <新版本名> --out @out

exclude.json：{"<作业前8位>-<帧号>": "原因", ...}（名字同 manifest 里 job[:8]-frame，和预览目录名一致）。
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from translucent_qc import (  # noqa: E402
    DEFAULT_MAX_GAP_S,
    _preview_file_frame_key,
    _qc_frame_int,
    recompute_burst_segments,
    resolve_result_sources,
    safe_frame_name,
)

TAG_VISUAL = "visual_audit_excluded"


def exclude_frames(dm, exclude, *, new_version, previews=None, old_previews_job=None,
                   release_qc=None, max_gap_s=DEFAULT_MAX_GAP_S, method=None):
    """Return (new_dm, new_previews, new_release_qc, summary). `exclude` is {frame name: reason}."""
    if not exclude:
        raise ValueError("剔除清单为空")
    old_frames = dm.get("frames") or []
    names = [safe_frame_name(entry, idx) for idx, entry in enumerate(old_frames, 1)]
    missing = sorted(set(exclude) - set(names))
    if missing:
        raise ValueError(f"剔除清单里有清单中不存在的帧：{', '.join(missing)}")
    if len(set(exclude)) >= len(old_frames):
        raise ValueError("剔除清单会删掉全部帧")

    kept_frames = []
    new_excluded = []
    for name, entry in zip(names, old_frames):
        if name in exclude:
            item = {
                "name": name,
                "job": entry.get("job"),
                "frame": entry.get("frame"),
                "scene": entry.get("scene"),
                "segment": entry.get("segment"),
                "split": None,
                "tags": [TAG_VISUAL],
                "reason": f"{TAG_VISUAL}: {exclude[name]}",
            }
            if entry.get("split") is not None:
                item["original_split"] = entry["split"]
            new_excluded.append(item)
            continue
        kept_frames.append(json.loads(json.dumps(entry)))

    new_dm = json.loads(json.dumps(dm))
    new_dm["version"] = str(new_version)
    new_dm["frames"] = kept_frames
    new_dm["excluded_frames"] = list(new_dm.get("excluded_frames") or []) + new_excluded
    counts = Counter(f["scene"] for f in kept_frames)
    new_dm["scenes"] = list(counts)
    new_dm["scene_frame_counts"] = dict(counts)
    kept_jobs = list(dict.fromkeys(f["job"] for f in kept_frames))
    new_dm["jobs"] = kept_jobs
    new_dm["size_bytes"] = sum(int(a["bytes"]) for f in kept_frames for t in f["tiers"].values() for a in t.values())
    if isinstance(new_dm.get("compact"), dict) and kept_frames:
        sample = next(iter(next(iter(kept_frames[0]["tiers"].values())).values()))
        if isinstance(sample.get("raw"), dict) and "bytes" in sample["raw"]:
            new_dm["compact"]["raw_size_bytes"] = sum(
                int(a["raw"]["bytes"]) for f in kept_frames for t in f["tiers"].values() for a in t.values()
            )

    split_frame_counts = None
    if isinstance(new_dm.get("splits"), dict):
        kept_set = set(kept_jobs)
        new_dm["splits"] = {
            k: ([j for j in v if j in kept_set] if isinstance(v, list) else v) for k, v in new_dm["splits"].items()
        }
        fc = Counter(f.get("split") for f in kept_frames if f.get("split") is not None)
        split_frame_counts = {k: int(fc.get(k, 0)) for k in ("train", "val", "test")}

    segments = None
    is_burst = bool("timing" in new_dm or any(f.get("present_ns") is not None for f in kept_frames))
    if is_burst:
        segments = recompute_burst_segments(kept_frames, max_gap_s=max_gap_s)
        new_dm["segments"] = segments
        if isinstance(new_dm.get("timing"), dict) and max_gap_s is not None and float(max_gap_s) > 0:
            new_dm["timing"]["segment_max_gap_s"] = float(max_gap_s)

    new_dm["visual_exclusion"] = {
        "schema": "hgamey/visual-exclude@1",
        "method": method or "视觉体检后人工确认的显式剔除清单（只改清单，不重转帧）",
        "tag": TAG_VISUAL,
        "source_version": dm.get("version"),
        "source_frames": len(old_frames),
        "kept_frames": len(kept_frames),
        "excluded_frames": len(new_excluded),
    }
    lims = list(new_dm.get("limitations") or [])
    lims.append(
        f"{len(new_excluded)}/{len(old_frames)} 帧经视觉体检确认为废帧（镜头被近景墙面/树叶大面积遮挡、"
        f"角色卡墙穿模或严重拖影），已从默认帧列表与切分中剔除，明细和原因见 excluded_frames"
        + ("；连拍按剩余帧重新切分连续段，被剔帧两侧不再算连续。" if is_burst else "。")
    )
    new_dm["limitations"] = lims

    new_previews = None
    if previews is not None:
        new_previews = json.loads(json.dumps(previews))
        new_previews["version"] = str(new_version)
        new_previews["frames"] = [fr for fr in (new_previews.get("frames") or []) if fr.get("key") not in exclude]
        if is_burst:
            info = {safe_frame_name(f, i): f.get("elapsed_ns") for i, f in enumerate(kept_frames, 1)}
            for fr in new_previews["frames"]:
                if info.get(fr.get("key")) is not None:
                    fr["elapsed_ns"] = info[fr["key"]]
        files = []
        for loc in new_previews.get("files") or []:
            if _preview_file_frame_key(loc) in exclude:
                continue
            if loc.startswith("frames/") and old_previews_job:
                loc = f"job:{old_previews_job}:{loc}"
            files.append(loc)
        new_previews["files"] = files

    new_qc = None
    if release_qc is not None:
        new_qc = json.loads(json.dumps(release_qc))
        for q in new_qc.get("frames") or []:
            job, fnum = q.get("job"), _qc_frame_int(q.get("frame"))
            if not isinstance(job, str) or fnum is None:
                continue
            name = f"{job[:8]}-{fnum}"
            if name in exclude:
                q["keep"] = False
                q["tags"] = list(dict.fromkeys(list(q.get("tags") or []) + [TAG_VISUAL]))
                reasons = list(q.get("reasons") or [])
                reasons.append(f"{TAG_VISUAL}: {exclude[name]}")
                q["reasons"] = reasons
        new_qc["kept"] = sum(1 for r in (new_qc.get("frames") or []) if r.get("keep"))
        new_qc["visual_exclusion"] = new_dm["visual_exclusion"]

    summary = {
        "old_version": dm.get("version"),
        "new_version": str(new_version),
        "source_frames": len(old_frames),
        "kept_frames": len(kept_frames),
        "excluded_frames": len(new_excluded),
        "excluded_names": [e["name"] for e in new_excluded],
        "size_bytes": new_dm["size_bytes"],
        "splits": split_frame_counts,
        "segments": segments,
    }
    return new_dm, new_previews, new_qc, summary


def _write(path, doc):
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result", help="已登记数据集 result_id（在中心机经 HG_DATA_ROOT / HG_JOBS_DIR 定位清单）")
    ap.add_argument("--manifest", type=Path, help="dataset-manifest.json 路径（与 --result 二选一；不处理预览和 release-qc）")
    ap.add_argument("--exclude", required=True,
                    help='剔除清单：JSON 文件路径，或直接写 JSON 文本（以 { 开头；平台实验作业不带输入文件时用）：'
                         '{"<作业前8位>-<帧号>": "原因"}')
    ap.add_argument("--filter-version", required=True, help="新版本名")
    ap.add_argument("--method", default=None, help="写进 visual_exclusion.method 的一句话说明判定依据")
    ap.add_argument("--max-gap-s", type=float, default=DEFAULT_MAX_GAP_S,
                    help=f"连拍重算分段的最大相邻帧间隔（秒，默认 {DEFAULT_MAX_GAP_S}；0 仅按帧号连续）")
    ap.add_argument("--data-root", type=Path, default=None, help="默认读 HG_DATA_ROOT")
    ap.add_argument("--jobs-dir", type=Path, default=None, help="默认读 HG_JOBS_DIR")
    ap.add_argument("--out", type=Path, default=None, help="输出目录（默认读 PF_JOB_OUT 或当前目录）")
    args = ap.parse_args(argv)

    out_dir = Path(args.out or os.environ.get("PF_JOB_OUT") or ".")
    out_dir.mkdir(parents=True, exist_ok=True)
    exclude = json.loads(args.exclude if args.exclude.lstrip().startswith("{") else Path(args.exclude).read_text(encoding="utf-8"))
    if not isinstance(exclude, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in exclude.items()):
        ap.error("--exclude 必须是 {帧名: 原因} 的 JSON 对象")

    previews = qc = old_previews_job = None
    if args.result:
        data_root = args.data_root or (Path(os.environ["HG_DATA_ROOT"]) if os.environ.get("HG_DATA_ROOT") else None)
        jobs_dir = args.jobs_dir or (Path(os.environ["HG_JOBS_DIR"]) if os.environ.get("HG_JOBS_DIR") else None)
        if data_root is None or jobs_dir is None:
            ap.error("--result 需要 HG_DATA_ROOT 和 HG_JOBS_DIR（或显式传 --data-root / --jobs-dir）")
        _, resolved = resolve_result_sources(args.result, data_root, jobs_dir)
        if "dataset-manifest" not in resolved:
            ap.error(f"结果 {args.result} 缺少 dataset-manifest 来源")
        manifest_path = resolved["dataset-manifest"][1]
        if "previews" in resolved and resolved["previews"][1].is_file():
            old_previews_job, pv_path = resolved["previews"]
            previews = json.loads(pv_path.read_text(encoding="utf-8"))
        if "release-qc" in resolved and resolved["release-qc"][1].is_file():
            qc = json.loads(resolved["release-qc"][1].read_text(encoding="utf-8"))
    elif args.manifest:
        manifest_path = args.manifest
    else:
        ap.error("必须指定 --result 或 --manifest")

    dm = json.loads(manifest_path.read_text(encoding="utf-8"))
    new_dm, new_previews, new_qc, summary = exclude_frames(
        dm, exclude, new_version=args.filter_version, previews=previews,
        old_previews_job=old_previews_job, release_qc=qc, max_gap_s=args.max_gap_s, method=args.method,
    )
    _write(out_dir / "dataset-manifest.json", new_dm)
    if new_previews is not None:
        _write(out_dir / "previews.json", new_previews)
    if new_qc is not None:
        _write(out_dir / "release-qc.json", new_qc)
    _write(out_dir / "filter-summary.json", summary)
    print(
        f"EXCLUDED {args.result or manifest_path.name} -> version={summary['new_version']}: "
        f"{summary['kept_frames']}/{summary['source_frames']} kept (excluded={summary['excluded_frames']}) "
        f"splits={summary['splits']} segments={len(summary['segments']) if summary['segments'] else None}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
