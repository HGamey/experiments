#!/usr/bin/env python3
"""对已有 compact 数据集做纯文件级无损重打包：仅将 RGBA (A 恒为 0) 的 tonemapped.png 转为 8-bit RGB PNG。

设计目标：
- 不原地覆写旧 archive 路径（不破坏已登记旧版与冷盘/副本校验）；
- 复用原有非 tonemapped 通道（如 lit_hdr.exr / depth.exr）的 archive: 路径不动（零额外空间）；
- 仅把新 8-bit RGB tonemapped.png 写入 --out-dir/<frame>/<tier>/tonemapped.png，
  manifest 中写 archive:<archive-prefix>/<frame>/<tier>/tonemapped.png；
- 强制逐文件校验：原图字节数与 sha256 对齐旧 manifest、像素尺寸对齐、原图必为 RGBA uint8 且全像素 A == 0，
  重存 8-bit RGB PNG 后从磁盘逐位回读确认 RGB 与原图完全一致；任何偏差立刻非零退出（fail-closed）；
- 不依赖 OpenEXR。
"""

import argparse
import hashlib
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import export_compact  # noqa: E402
from release import frame_name  # noqa: E402


class RepackError(Exception):
    pass


def _normalize_archive_prefix(prefix):
    raw = str(prefix or "").strip()
    if raw.startswith("archive:"):
        raw = raw[len("archive:") :]
    raw = raw.strip("/")
    if not raw:
        raise RepackError("--archive-prefix 不能为空")
    parts = PurePosixPath(raw).parts
    if any(p in ("", ".", "..") for p in parts):
        raise RepackError(f"--archive-prefix 非法路径: {prefix!r}")
    return "/".join(parts)


def _filename_from_item(item, default_name="tonemapped.png"):
    path_str = str(item.get("path") or "")
    if path_str.startswith("archive:"):
        path_str = path_str[len("archive:") :]
    name = PurePosixPath(path_str).name if path_str else default_name
    if not name or name in (".", ".."):
        return default_name
    return name


def _repack_one_png(task):
    """在子进程/单进程内完成单个 tonemapped.png 的校验与无损 RGBA(A=0)->RGB 重存。"""
    frame_idx, fname, tier, item, src_stage_str, out_dir_str, archive_prefix = task
    filename = _filename_from_item(item)
    src_path = Path(src_stage_str) / fname / tier / filename
    if not src_path.is_file():
        raise RepackError(f"{fname}/{tier}/{filename}: 缺少 staged 源文件 {src_path}")

    src_bytes = src_path.read_bytes()
    exp_bytes = item.get("bytes")
    if exp_bytes is not None and len(src_bytes) != exp_bytes:
        raise RepackError(
            f"{fname}/{tier}/{filename}: 源文件 {len(src_bytes)} 字节，与旧 manifest 的 {exp_bytes} 不一致"
        )
    exp_sha = item.get("sha256")
    actual_sha = hashlib.sha256(src_bytes).hexdigest()
    if exp_sha is not None and actual_sha != exp_sha:
        raise RepackError(
            f"{fname}/{tier}/{filename}: 源文件 sha256={actual_sha} 与旧 manifest 的 {exp_sha} 不一致"
        )

    with Image.open(io.BytesIO(src_bytes)) as im:
        arr = np.asarray(im)

    size = item.get("size")
    if not (isinstance(size, list) and len(size) == 2):
        raise RepackError(f"{fname}/{tier}/{filename}: 旧 manifest 缺少合法 size 字段")
    w, h = int(size[0]), int(size[1])
    if arr.ndim != 3 or arr.shape[0] != h or arr.shape[1] != w:
        raise RepackError(
            f"{fname}/{tier}/{filename}: 像素尺寸 {tuple(arr.shape)} 与旧 manifest size={[w, h]} 不一致"
        )
    if arr.dtype != np.uint8 or arr.shape[2] != 4:
        raise RepackError(
            f"{fname}/{tier}/{filename}: 预期 8-bit RGBA (shape HxWx4, uint8)，实际 shape={arr.shape} dtype={arr.dtype}"
        )

    alpha = arr[..., 3]
    if not (alpha == 0).all():
        nonzero = int(np.count_nonzero(alpha))
        raise RepackError(
            f"{fname}/{tier}/{filename}: 存在非零 alpha 像素 ({nonzero}/{w * h}, min={int(alpha.min())}, max={int(alpha.max())})，拒绝剥离"
        )

    rgb = np.ascontiguousarray(arr[..., :3])
    dst_path = Path(out_dir_str) / fname / tier / filename
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f".{dst_path.stem}.tmp.{os.getpid()}.png")
    try:
        back = export_compact.write_png(tmp_path, rgb)
        if back.dtype != np.uint8 or back.shape != (h, w, 3) or not np.array_equal(back, rgb):
            raise RepackError(f"{fname}/{tier}/{filename}: 重存 8-bit RGB PNG 读回像素与原 RGB 不一致")
        out_bytes = tmp_path.read_bytes()
        os.replace(tmp_path, dst_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    out_sha = hashlib.sha256(out_bytes).hexdigest()
    enc = (item.get("raw") or {}).get("encoding")
    new_item = dict(item)
    new_item["path"] = f"archive:{archive_prefix}/{fname}/{tier}/{filename}"
    new_item["bytes"] = len(out_bytes)
    new_item["sha256"] = out_sha
    new_item["format"] = "PNG 8 位 RGB"
    new_item["alpha_omitted_constant"] = 0
    new_item["meaning"] = export_compact.png_meaning(
        "tonemapped", "PNG 8 位 RGB", encoding=enc, alpha_omitted_constant=0
    )
    return {
        "frame_idx": frame_idx,
        "tier": tier,
        "new_item": new_item,
        "old_bytes": len(src_bytes),
        "new_bytes": len(out_bytes),
    }


def repack_manifest(
    *,
    old_manifest_path,
    src_stage,
    out_dir,
    archive_prefix,
    out_manifest_path,
    out_readme_path,
    out_report_path,
    workers=1,
):
    old_manifest_path = Path(old_manifest_path)
    src_stage = Path(src_stage)
    out_dir = Path(out_dir)
    out_manifest_path = Path(out_manifest_path)
    out_readme_path = Path(out_readme_path)
    out_report_path = Path(out_report_path)

    if workers < 1:
        raise RepackError(f"--workers 必须 >= 1，收到 {workers}")
    norm_prefix = _normalize_archive_prefix(archive_prefix)
    if not old_manifest_path.is_file():
        raise RepackError(f"旧 manifest 不存在: {old_manifest_path}")
    if not src_stage.is_dir():
        raise RepackError(f"--src-stage 目录不存在: {src_stage}")
    if src_stage.resolve() == out_dir.resolve():
        raise RepackError("--out-dir 不能与 --src-stage 为同一目录（禁止原地覆写）")

    doc = json.loads(old_manifest_path.read_text(encoding="utf-8"))
    old_frames = doc.get("frames")
    if not isinstance(old_frames, list) or not old_frames:
        raise RepackError(f"{old_manifest_path}: manifest 缺少非空 frames 列表")

    new_frames = json.loads(json.dumps(old_frames))
    tasks = []
    reused_files = 0
    reused_bytes = 0
    present_channels = set()
    has_pairs = any("previous_of" in f or "previous" in f for f in new_frames)

    for idx, entry in enumerate(new_frames):
        fname = frame_name(entry, idx + 1)
        tiers = entry.get("tiers")
        if not isinstance(tiers, dict) or not tiers:
            raise RepackError(f"{fname}: manifest 帧条目缺少 tiers")
        for tier, members in tiers.items():
            for channel, item in members.items():
                present_channels.add(channel)
                if channel == "tonemapped":
                    tasks.append((idx, fname, tier, item, str(src_stage), str(out_dir), norm_prefix))
                else:
                    reused_files += 1
                    reused_bytes += int(item.get("bytes") or 0)

    if not tasks:
        raise RepackError(f"{old_manifest_path}: manifest 中未找到任何 tonemapped 通道文件")

    out_dir.mkdir(parents=True, exist_ok=True)
    tm_old_bytes = 0
    tm_new_bytes = 0
    rewritten_files = 0

    if workers <= 1:
        results = [_repack_one_png(t) for t in tasks]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_repack_one_png, t) for t in tasks]
            try:
                for fut in as_completed(futures):
                    results.append(fut.result())
            finally:
                pool.shutdown(cancel_futures=True)

    for res in results:
        new_frames[res["frame_idx"]]["tiers"][res["tier"]]["tonemapped"] = res["new_item"]
        rewritten_files += 1
        tm_old_bytes += res["old_bytes"]
        tm_new_bytes += res["new_bytes"]

    old_total_bytes = reused_bytes + tm_old_bytes
    new_total_bytes = reused_bytes + tm_new_bytes

    new_doc = dict(doc)
    new_doc["frames"] = new_frames
    new_doc["size_bytes"] = new_total_bytes

    if isinstance(new_doc.get("channels"), dict):
        new_channels = dict(new_doc["channels"])
        if "tonemapped" in new_channels:
            new_channels["tonemapped"] = "PNG 8 位 RGB"
        new_doc["channels"] = new_channels

    if isinstance(new_doc.get("compact"), dict):
        compact_meta = dict(new_doc["compact"])
        compact_meta["repacked_by"] = "HGamey/experiments dataset/repack_compact.py"
        compact_meta["compact_size_bytes"] = new_total_bytes
        raw_total = compact_meta.get("raw_size_bytes")
        if isinstance(raw_total, (int, float)) and raw_total > 0 and new_total_bytes > 0:
            compact_meta["ratio"] = round(float(raw_total) / float(new_total_bytes), 4)
        new_doc["compact"] = compact_meta

    readme_text = export_compact.readme(present_channels, pairs=has_pairs)

    report = {
        "verified_files": rewritten_files,
        "rewritten_files": rewritten_files,
        "reused_files": reused_files,
        "total_files": rewritten_files + reused_files,
        "frames": len(new_frames),
        "old_bytes": old_total_bytes,
        "new_bytes": new_total_bytes,
        "tonemapped_old_bytes": tm_old_bytes,
        "tonemapped_new_bytes": tm_new_bytes,
        "alpha_constant": 0,
        "bit_exact": True,
        "archive_prefix": norm_prefix,
    }

    for path, content in (
        (out_manifest_path, json.dumps(new_doc, ensure_ascii=False, indent=2) + "\n"),
        (out_readme_path, readme_text),
        (out_report_path, json.dumps(report, ensure_ascii=False, indent=2) + "\n"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)

    return report


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="对已有 compact 数据集做纯文件级无损重打包：仅将 RGBA(A=0) tonemapped.png 转为 8-bit RGB PNG 并更新 manifest/README"
    )
    ap.add_argument("--old-manifest", type=Path, required=True, help="旧 compact 版的 dataset-manifest.json")
    ap.add_argument(
        "--src-stage",
        type=Path,
        required=True,
        help="平台备好的只读软链目录：<dir>/<frame>/<tier>/tonemapped.png",
    )
    ap.add_argument("--out-dir", type=Path, required=True, help="新 8-bit RGB tonemapped.png 输出根目录")
    ap.add_argument(
        "--archive-prefix",
        required=True,
        help="manifest 中新 tonemapped.png 的 archive 相对前缀（如 repack/<target_rid>/frames）",
    )
    ap.add_argument("--out-manifest", type=Path, required=True, help="输出更新后的 dataset-manifest.json 路径")
    ap.add_argument("--out-readme", type=Path, required=True, help="输出新版 README.md 路径（含 Vulkan/OpenGL NDC 约定）")
    ap.add_argument("--out-report", type=Path, required=True, help="输出逐位校验统计 JSON 路径")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="并行进程数")
    a = ap.parse_args(argv)
    report = repack_manifest(
        old_manifest_path=a.old_manifest,
        src_stage=a.src_stage,
        out_dir=a.out_dir,
        archive_prefix=a.archive_prefix,
        out_manifest_path=a.out_manifest,
        out_readme_path=a.out_readme,
        out_report_path=a.out_report,
        workers=a.workers,
    )
    print(
        f"repack_compact OK: frames={report['frames']} rewritten={report['rewritten_files']} "
        f"reused={report['reused_files']} old_bytes={report['old_bytes']} new_bytes={report['new_bytes']} "
        f"bit_exact={report['bit_exact']}"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RepackError, export_compact.ExportError, ValueError, OSError) as exc:
        sys.exit(f"repack_compact: {exc}")
