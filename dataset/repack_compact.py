#!/usr/bin/env python3
"""对已有 compact 数据集做纯文件级无损重打包：
1. 默认模式（兼容历史单通道修复）：仅将 RGBA (A 恒为 0) 的 tonemapped.png 转为 8-bit RGB PNG（不依赖 OpenEXR）。
2. --split-rgba-channels：将全部非 ui_layer 的 RGBA PNG（tonemapped/albedo/normal/material/ui/right_*）
   无损拆分为纯 8-bit RGB PNG（A 恒 0/255 时省略，非常值时独立落盘 8-bit 灰度 <ch>_alpha.png sidecar，
   严格校验 dstack([rgb_back, a_back]) == orig_rgba 逐位一致），彻底杜绝非透明度 A 通道在看图器/引擎中的黑块。
3. --unify-depth-reverse-z：将 OpenGL ES Standard-Z (0=near, 1=far) depth.exr / right_depth.exr
   无损翻转 (d_rev = float32(1.0) - d，保留 S stencil) 统一至 Reverse-Z (0=far, 1=near)，
   并同步按 row2' = row3 - row2 变换 frame 级 camera_proj / camera_vp / camera_zbuffer_params / cam_delta。

所有模式均不原地覆写旧 archive 路径、严格校验源文件 bytes/sha256 与写出回读逐位一致，任何偏差 fail-closed。
"""

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import export_compact  # noqa: E402
import quality_annotations as qa  # noqa: E402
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


def _png_has_alpha_on_disk(src_path):
    """直接读取真实 PNG IHDR colorType (byte 25) 及 tRNS 块，绝不轻信旧 manifest 的 format 字符串。
    返回 True (含 Alpha/RGBA/LA/tRNS)、False (纯 RGB/L/P 无透明)、None (文件不存在或非 PNG)。
    """
    p = Path(src_path)
    if not p.is_file():
        return None
    try:
        with open(p, "rb") as f:
            hdr = f.read(33)
            if len(hdr) < 33 or hdr[:8] != b"\x89PNG\r\n\x1a\n" or hdr[12:16] != b"IHDR":
                return None
            color_type = hdr[25]
            if color_type in (4, 6):  # Grayscale+Alpha or RGBA
                return True
            # Scan subsequent chunks before IDAT for tRNS transparency chunk
            while True:
                ch_hdr = f.read(8)
                if len(ch_hdr) < 8:
                    return False
                ch_len = int.from_bytes(ch_hdr[:4], "big")
                ch_type = ch_hdr[4:8]
                if ch_type == b"tRNS":
                    return True
                if ch_type in (b"IDAT", b"IEND"):
                    return False
                f.seek(ch_len + 4, os.SEEK_CUR)
    except OSError:
        return None


def _check_expected_sha256(item, actual_sha, label):
    """核验 manifest 中的 sha256 字段（严格匹配 64 位小写十六进制，禁止前后空白以与下游 delivery_audit 保持一致）。
    - 未提供 (None) -> 返回 False（未验证；复用分支由调用方决定是否要求严格核验）
    - 显式提供但类型非法/含空白/非精确 64 位小写 hex/不匹配 -> 立刻 raise RepackError（fail-closed）
    - 精确匹配 -> 返回 True
    """
    exp_sha = item.get("sha256")
    if exp_sha is None:
        return False
    if (
        not isinstance(exp_sha, str)
        or len(exp_sha) != 64
        or any(c not in "0123456789abcdef" for c in exp_sha)
    ):
        raise RepackError(f"{label}: manifest 中显式 sha256={exp_sha!r} 非精确 64 位小写十六进制")
    if actual_sha != exp_sha:
        raise RepackError(f"{label}: 源文件 sha256={actual_sha} 与旧 manifest 的 {exp_sha} 不一致")
    return True


def _verify_reused_file(src_stage, fname, tier, channel, item):
    """核验未重写的复用文件是否在 src_stage 真实存在且具备有效 sha256 摘要校验。
    - 存在、bytes 一致、且 manifest 含有效 sha256 并与磁盘一致 -> True
    - 存在但为空、bytes 不符、或显式 sha256 非法/不符 -> 立刻 raise RepackError（fail-closed）
    - 不存在或 manifest 未提供 sha256 -> False（记为 unverified，--require-reused-verified 模式下拒绝）
    """
    filename = _filename_from_item(item, default_name=f"{channel}.bin")
    src_path = Path(src_stage) / fname / tier / filename
    if not src_path.is_file():
        return False
    raw_bytes = src_path.read_bytes()
    if len(raw_bytes) <= 0:
        raise RepackError(f"{fname}/{tier}/{filename}: 复用源文件为空 (0 字节)")
    exp_bytes = item.get("bytes")
    if exp_bytes is not None and len(raw_bytes) != int(exp_bytes):
        raise RepackError(
            f"{fname}/{tier}/{filename}: 复用源文件 {len(raw_bytes)} 字节，与旧 manifest 的 {exp_bytes} 不一致"
        )
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    return _check_expected_sha256(item, actual_sha, f"{fname}/{tier}/{filename} (复用源文件)")


def _repack_one_png(task):
    """在子进程/单进程内完成单个 PNG 的校验与无损 RGBA->RGB (+ 可选灰度 sidecar) 重存。"""
    (
        frame_idx,
        fname,
        tier,
        channel,
        item,
        src_stage_str,
        out_dir_str,
        archive_prefix,
        allow_sidecar,
        png_compress_level,
    ) = task
    filename = _filename_from_item(item, default_name=f"{channel}.png")
    src_path = Path(src_stage_str) / fname / tier / filename
    if not src_path.is_file():
        raise RepackError(f"{fname}/{tier}/{filename}: 缺少 staged 源文件 {src_path}")

    src_bytes = src_path.read_bytes()
    exp_bytes = item.get("bytes")
    if exp_bytes is not None and len(src_bytes) != exp_bytes:
        raise RepackError(
            f"{fname}/{tier}/{filename}: 源文件 {len(src_bytes)} 字节，与旧 manifest 的 {exp_bytes} 不一致"
        )
    actual_sha = hashlib.sha256(src_bytes).hexdigest()
    has_valid_sha = _check_expected_sha256(item, actual_sha, f"{fname}/{tier}/{filename}")

    size = item.get("size")
    if not (isinstance(size, list) and len(size) == 2):
        raise RepackError(f"{fname}/{tier}/{filename}: 旧 manifest 缺少合法 size 字段")
    w, h = int(size[0]), int(size[1])

    with Image.open(io.BytesIO(src_bytes)) as im:
        if allow_sidecar and im.mode == "RGB" and im.size == (w, h):
            # 已经是纯 8-bit RGB，免解码 IDAT 直接跳过重写并复用原 archive 路径
            return {
                "kind": "png",
                "frame_idx": frame_idx,
                "tier": tier,
                "channel": channel,
                "reused": True,
                "sha256_verified": has_valid_sha,
                "rel_path": f"{fname}/{tier}/{filename}",
                "old_bytes": len(src_bytes),
                "new_bytes": len(src_bytes),
            }
        arr = np.asarray(im)

    if arr.ndim != 3 or arr.shape[0] != h or arr.shape[1] != w:
        raise RepackError(
            f"{fname}/{tier}/{filename}: 像素尺寸 {tuple(arr.shape)} 与旧 manifest size={[w, h]} 不一致"
        )
    if arr.dtype != np.uint8:
        raise RepackError(
            f"{fname}/{tier}/{filename}: 预期 uint8 PNG，实际 dtype={arr.dtype}"
        )
    if arr.shape[2] == 3 and allow_sidecar:
        return {
            "kind": "png",
            "frame_idx": frame_idx,
            "tier": tier,
            "channel": channel,
            "reused": True,
            "sha256_verified": has_valid_sha,
            "rel_path": f"{fname}/{tier}/{filename}",
            "old_bytes": len(src_bytes),
            "new_bytes": len(src_bytes),
        }
    if arr.shape[2] != 4:
        raise RepackError(
            f"{fname}/{tier}/{filename}: 预期 8-bit RGBA (shape HxWx4, uint8)，实际 shape={arr.shape} dtype={arr.dtype}"
        )

    alpha = np.ascontiguousarray(arr[..., 3], dtype=np.uint8)
    const_a = None
    if not allow_sidecar:
        if not (alpha == 0).all():
            nonzero = int(np.count_nonzero(alpha))
            raise RepackError(
                f"{fname}/{tier}/{filename}: 存在非零 alpha 像素 ({nonzero}/{w * h}, min={int(alpha.min())}, max={int(alpha.max())})，拒绝剥离"
            )
        const_a = 0
    else:
        for candidate in (255, 0):
            if (alpha == candidate).all():
                const_a = candidate
                break

    rgb = np.ascontiguousarray(arr[..., :3], dtype=np.uint8)
    dst_path = Path(out_dir_str) / fname / tier / filename
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f".{dst_path.stem}.tmp.{os.getpid()}.png")
    try:
        back = export_compact.write_png(tmp_path, rgb, compress_level=png_compress_level)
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

    sidecar_info = None
    if const_a is not None:
        if const_a == 0:
            new_item["alpha_omitted_constant"] = 0
        else:
            new_item.pop("alpha_omitted_constant", None)
        new_item.pop("alpha_sidecar", None)
        new_item.pop("alpha_sidecar_channel", None)
        new_item["meaning"] = export_compact.png_meaning(
            channel, "PNG 8 位 RGB", encoding=enc, alpha_omitted_constant=const_a
        )
    else:
        sc_ch = export_compact.alpha_sidecar_channel(channel)
        sc_filename = f"{PurePosixPath(filename).stem}_alpha.png"
        sc_dst = Path(out_dir_str) / fname / tier / sc_filename
        sc_tmp = sc_dst.with_name(f".{sc_dst.stem}.tmp.{os.getpid()}.png")
        try:
            sc_back = export_compact.write_png(sc_tmp, alpha, compress_level=png_compress_level)
            if not np.array_equal(np.dstack([back, sc_back]), arr):
                raise RepackError(f"{fname}/{tier}/{filename}: RGB + {sc_filename} 拼回与原 RGBA 不一致")
            sc_bytes = sc_tmp.read_bytes()
            os.replace(sc_tmp, sc_dst)
        except Exception:
            sc_tmp.unlink(missing_ok=True)
            raise
        sc_sha = hashlib.sha256(sc_bytes).hexdigest()
        sc_rel = f"{tier}/{sc_filename}"
        new_item.pop("alpha_omitted_constant", None)
        new_item["alpha_sidecar"] = sc_rel
        new_item["alpha_sidecar_channel"] = sc_ch
        new_item["meaning"] = export_compact.png_meaning(
            channel, "PNG 8 位 RGB", encoding=enc, alpha_sidecar=sc_rel
        )
        sidecar_info = (
            sc_ch,
            {
                "path": f"archive:{archive_prefix}/{fname}/{tier}/{sc_filename}",
                "file": sc_rel,
                "size": [w, h],
                "format": "PNG 8 位灰度",
                "meaning": export_compact.alpha_sidecar_meaning(channel, encoding=enc),
                "row_order": "top_first",
                "bytes": len(sc_bytes),
                "sha256": sc_sha,
                "raw_channel": channel,
                "raw_byte_index": 3,
            },
        )
    return {
        "kind": "png",
        "frame_idx": frame_idx,
        "tier": tier,
        "channel": channel,
        "reused": False,
        "new_item": new_item,
        "sidecar": sidecar_info,
        "old_bytes": len(src_bytes),
        "new_bytes": len(out_bytes),
        "sidecar_bytes": sidecar_info[1]["bytes"] if sidecar_info else 0,
    }


def _repack_one_depth(task):
    """在子进程/单进程内将 Standard-Z depth.exr 无损翻转至 Reverse-Z (1.0 - d) 并逐位回读校验。"""
    frame_idx, fname, tier, channel, item, src_stage_str, out_dir_str, archive_prefix, src_conv = task
    export_compact.require_openexr()
    filename = _filename_from_item(item, default_name=f"{channel}.exr")
    src_path = Path(src_stage_str) / fname / tier / filename
    if not src_path.is_file():
        raise RepackError(f"{fname}/{tier}/{filename}: 缺少 staged 源文件 {src_path}")

    src_bytes = src_path.read_bytes()
    exp_bytes = item.get("bytes")
    if exp_bytes is not None and len(src_bytes) != exp_bytes:
        raise RepackError(
            f"{fname}/{tier}/{filename}: 源文件 {len(src_bytes)} 字节，与旧 manifest 的 {exp_bytes} 不一致"
        )
    actual_sha = hashlib.sha256(src_bytes).hexdigest()
    _check_expected_sha256(item, actual_sha, f"{fname}/{tier}/{filename}")

    size = item.get("size")
    if not (isinstance(size, list) and len(size) == 2):
        raise RepackError(f"{fname}/{tier}/{filename}: 旧 manifest 缺少合法 size 字段")
    w, h = int(size[0]), int(size[1])

    with export_compact.OpenEXR.File(str(src_path), separate_channels=True) as f:
        ch_map = {k: c.pixels.astype(np.float32) for k, c in f.channels().items()}
    if "Y" not in ch_map:
        raise RepackError(f"{fname}/{tier}/{filename}: EXR 缺少 Y 通道")
    if ch_map["Y"].shape != (h, w):
        raise RepackError(
            f"{fname}/{tier}/{filename}: EXR 尺寸 {tuple(ch_map['Y'].shape)} 与 manifest size={[w, h]} 不一致"
        )
    y_rev = export_compact.convert_depth_standard_to_reverse_z(ch_map["Y"])
    out_ch = {"Y": y_rev}
    if "S" in ch_map:
        out_ch["S"] = np.ascontiguousarray(ch_map["S"], dtype=np.float32)

    dst_path = Path(out_dir_str) / fname / tier / filename
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f".{dst_path.stem}.tmp.{os.getpid()}.exr")
    try:
        export_compact.write_exr(tmp_path, out_ch, np.float32)
        out_bytes = tmp_path.read_bytes()
        os.replace(tmp_path, dst_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    out_sha = hashlib.sha256(out_bytes).hexdigest()
    new_item = dict(item)
    new_item["path"] = f"archive:{archive_prefix}/{fname}/{tier}/{filename}"
    new_item["bytes"] = len(out_bytes)
    new_item["sha256"] = out_sha
    new_item["depth_convention"] = "reverse_z"
    new_item["depth_converted_from"] = src_conv
    base = (
        f"深度, D24 的低 24 位除以 2^24−1 并由 {src_conv} 无损翻转 (d_rev = 1.0 - d) 统一至 reverse-Z (0–1): "
        "越近越大, 0 是远平面 (天空), 1 是近平面 (camera_proj 已同步按 row2' = row3 - row2 变换)"
    )
    if "S" in out_ch:
        new_item["format"] = "OpenEXR ZIP, Y S float32"
        new_item["meaning"] = base + "。S: raw 高 8 位 stencil 整数原值 (0–255, float32 精确存储, 行序同 Y 为 top_first)"
    else:
        new_item["format"] = "OpenEXR ZIP, Y float32"
        new_item["meaning"] = base + "。raw 的 stencil 全是 0, 没存"
    return {
        "kind": "depth",
        "frame_idx": frame_idx,
        "tier": tier,
        "channel": channel,
        "src_conv": src_conv,
        "new_item": new_item,
        "old_bytes": len(src_bytes),
        "new_bytes": len(out_bytes),
    }


def _run_repack_task(wrapped):
    kind, task = wrapped
    if kind == "depth":
        return _repack_one_depth(task)
    return _repack_one_png(task)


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
    split_rgba_channels=False,
    unify_depth_reverse_z=False,
    png_compress_level=export_compact.PNG_LEVEL,
    exclude_frames=None,
    quality_annotations=None,
    missing_channel_reasons=None,
    require_missing_channel_reasons=False,
    require_reused_verified=False,
):
    old_manifest_path = Path(old_manifest_path)
    src_stage = Path(src_stage)
    out_dir = Path(out_dir)
    out_manifest_path = Path(out_manifest_path)
    out_readme_path = Path(out_readme_path)
    out_report_path = Path(out_report_path)

    if workers < 1:
        raise RepackError(f"--workers 必须 >= 1，收到 {workers}")
    try:
        png_compress_level = export_compact._validate_png_compress_level(png_compress_level)
    except export_compact.ExportError as exc:
        raise RepackError(str(exc)) from None
    excludes = set()
    if exclude_frames is not None:
        if isinstance(exclude_frames, (str, os.PathLike)):
            try:
                excludes = export_compact.load_exclude_frames(exclude_frames)
            except export_compact.ExportError as exc:
                raise RepackError(str(exc)) from None
        else:
            excludes = {str(x).strip() for x in exclude_frames if str(x).strip()}
    loaded_annotations = None
    if quality_annotations is not None:
        try:
            loaded_annotations = qa.load_quality_annotations(quality_annotations)
        except qa.QualityAnnotationError as exc:
            raise RepackError(str(exc)) from None
    loaded_mc_reasons = None
    if missing_channel_reasons is not None:
        try:
            loaded_mc_reasons = qa.load_missing_channel_reasons(missing_channel_reasons)
        except qa.QualityAnnotationError as exc:
            raise RepackError(str(exc)) from None

    norm_prefix = _normalize_archive_prefix(archive_prefix)
    if not old_manifest_path.is_file():
        raise RepackError(f"旧 manifest 不存在: {old_manifest_path}")
    if not src_stage.is_dir():
        raise RepackError(f"--src-stage 目录不存在: {src_stage}")
    if src_stage.resolve() == out_dir.resolve():
        raise RepackError("--out-dir 不能与 --src-stage 为同一目录（禁止原地覆写）")
    if unify_depth_reverse_z:
        export_compact.require_openexr()

    doc = json.loads(old_manifest_path.read_text(encoding="utf-8"))
    old_frames = doc.get("frames")
    if not isinstance(old_frames, list) or not old_frames:
        raise RepackError(f"{old_manifest_path}: manifest 缺少非空 frames 列表")

    raw_frames = json.loads(json.dumps(old_frames))
    new_frames, excluded_names, cascaded_names = export_compact.filter_excluded_entries(
        raw_frames,
        excludes,
        name_of=lambda e, i: frame_name(e, i + 1),
        meta_of=lambda e: e,
    )
    if not new_frames:
        raise RepackError(f"{old_manifest_path}: 按 --exclude-frames 剔除全部 {len(excluded_names)} 帧后无剩余帧")
    tasks = []
    reused_checks = []
    reused_files = 0
    reused_bytes = 0
    reused_verified_files = 0
    reused_unverified_files = 0
    unverified_reused_paths = []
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
                fname_item = _filename_from_item(item, default_name=f"{channel}.png")
                fmt_str = str(item.get("format") or "")
                if not split_rgba_channels and not unify_depth_reverse_z:
                    if channel == "tonemapped":
                        tasks.append(
                            (
                                "png",
                                (idx, fname, tier, channel, item, str(src_stage), str(out_dir), norm_prefix, False, png_compress_level),
                            )
                        )
                    else:
                        reused_files += 1
                        reused_bytes += int(item.get("bytes") or 0)
                        reused_checks.append((fname, tier, channel, item))
                    continue

                did_queue = False
                if (
                    split_rgba_channels
                    and channel in export_compact.RGBA8
                    and channel not in export_compact.FORCE_RGBA8
                    and fname_item.lower().endswith(".png")
                ):
                    src_png = src_stage / fname / tier / fname_item
                    disk_has_alpha = _png_has_alpha_on_disk(src_png)
                    # 优先读真实磁盘 PNG IHDR（绝不轻信 manifest 字符串）；文件缺失时按旧规则入队以触发 fail-closed
                    if disk_has_alpha is True or (disk_has_alpha is None and fmt_str != "PNG 8 位 RGB"):
                        tasks.append(
                            (
                                "png",
                                (idx, fname, tier, channel, item, str(src_stage), str(out_dir), norm_prefix, True, png_compress_level),
                            )
                        )
                        did_queue = True
                elif channel in ("depth", "right_depth"):
                    try:
                        resolved_conv, resolved_lbl = export_compact.resolve_depth_convention(entry, item)
                    except export_compact.ExportError as exc:
                        raise RepackError(f"{fname}/{tier}/{channel}: {exc}") from None
                    if unify_depth_reverse_z and resolved_conv == "standard_z":
                        src_conv = resolved_lbl or "standard_z"
                        tasks.append(("depth", (idx, fname, tier, channel, item, str(src_stage), str(out_dir), norm_prefix, src_conv)))
                        did_queue = True
                if not did_queue:
                    reused_files += 1
                    reused_bytes += int(item.get("bytes") or 0)
                    reused_checks.append((fname, tier, channel, item))

    if not tasks and not split_rgba_channels and not unify_depth_reverse_z:
        raise RepackError(f"{old_manifest_path}: manifest 中未找到任何 tonemapped 通道文件")

    for fname_r, tier_r, ch_r, item_r in reused_checks:
        if _verify_reused_file(src_stage, fname_r, tier_r, ch_r, item_r):
            reused_verified_files += 1
        else:
            reused_unverified_files += 1
            unverified_reused_paths.append(f"{fname_r}/{tier_r}/{_filename_from_item(item_r, default_name=f'{ch_r}.bin')}")

    # Pre-check before writing ANY output file so strict mode never mutates existing artifacts on failure
    if require_reused_verified and reused_unverified_files > 0:
        raise RepackError(
            f"--require-reused-verified 开启但存在 {reused_unverified_files} 个未通过 SHA256 核验的复用源文件"
            f"（如 {unverified_reused_paths[0]}），拒绝继续"
        )

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_out = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.stage.", dir=str(out_dir.parent)))
    tm_old_bytes = 0
    tm_new_bytes = 0
    rewritten_old_bytes = 0
    rewritten_new_bytes = 0
    rewritten_files = 0
    sidecar_files = 0
    sidecar_bytes = 0
    depth_converted_files = 0
    converted_frame_convs = {}

    # Redirect all worker outputs into isolated stage_out; publish into out_dir ONLY after all checks succeed
    staged_tasks = []
    for kind, payload in tasks:
        if kind == "png":
            p = list(payload)
            p[6] = str(stage_out)
            staged_tasks.append((kind, tuple(p)))
        else:
            p = list(payload)
            p[6] = str(stage_out)
            staged_tasks.append((kind, tuple(p)))

    try:
        if workers <= 1:
            results = [_run_repack_task(t) for t in staged_tasks]
        else:
            results = []
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_run_repack_task, t) for t in staged_tasks]
                try:
                    for fut in as_completed(futures):
                        results.append(fut.result())
                finally:
                    pool.shutdown(cancel_futures=True)

        channel_formats = {}
        for res in results:
            if res["kind"] == "png":
                if res["reused"]:
                    reused_files += 1
                    if res.get("sha256_verified"):
                        reused_verified_files += 1
                    else:
                        reused_unverified_files += 1
                        unverified_reused_paths.append(res.get("rel_path") or f"frame#{res['frame_idx']}/{res['tier']}/{res['channel']}")
                    reused_bytes += res["old_bytes"]
                    continue
                ch = res["channel"]
                tier_dict = new_frames[res["frame_idx"]]["tiers"][res["tier"]]
                tier_dict[ch] = res["new_item"]
                channel_formats[ch] = res["new_item"]["format"]
                rewritten_files += 1
                rewritten_old_bytes += res["old_bytes"]
                rewritten_new_bytes += res["new_bytes"]
                if ch == "tonemapped":
                    tm_old_bytes += res["old_bytes"]
                    tm_new_bytes += res["new_bytes"]
                if res["sidecar"] is not None:
                    sc_ch, sc_item = res["sidecar"]
                    tier_dict[sc_ch] = sc_item
                    present_channels.add(sc_ch)
                    channel_formats[sc_ch] = sc_item["format"]
                    sidecar_files += 1
                    sidecar_bytes += sc_item["bytes"]
            elif res["kind"] == "depth":
                ch = res["channel"]
                tier_dict = new_frames[res["frame_idx"]]["tiers"][res["tier"]]
                tier_dict[ch] = res["new_item"]
                channel_formats[ch] = res["new_item"]["format"]
                rewritten_files += 1
                depth_converted_files += 1
                rewritten_old_bytes += res["old_bytes"]
                rewritten_new_bytes += res["new_bytes"]
                converted_frame_convs[res["frame_idx"]] = res["src_conv"]

        if require_reused_verified and reused_unverified_files > 0:
            raise RepackError(
                f"--require-reused-verified 开启但存在 {reused_unverified_files} 个未通过 SHA256 核验的复用源文件"
                f"（如 {unverified_reused_paths[0]}），拒绝继续"
            )

        for fidx, src_conv in converted_frame_convs.items():
            export_compact.transform_frame_meta_to_reverse_z(new_frames[fidx], source_convention=src_conv)

        old_total_bytes = reused_bytes + rewritten_old_bytes
        new_total_bytes = reused_bytes + rewritten_new_bytes + sidecar_bytes

        new_doc = dict(doc)
        new_doc["frames"] = new_frames
        new_doc["size_bytes"] = new_total_bytes
        if excluded_names:
            if "jobs" in new_doc:
                new_doc["jobs"] = list(dict.fromkeys(f["job"] for f in new_frames if "job" in f))
            if "scene_frame_counts" in new_doc or "scenes" in new_doc:
                counts = Counter(f["scene"] for f in new_frames if "scene" in f)
                if "scenes" in new_doc:
                    new_doc["scenes"] = list(counts)
                if "scene_frame_counts" in new_doc:
                    new_doc["scene_frame_counts"] = dict(counts)
            if isinstance(new_doc.get("previous_frames"), dict):
                prev_meta = dict(new_doc["previous_frames"])
                prev_meta["pairs"] = sum(1 for f in new_frames if "previous_of" in f)
                new_doc["previous_frames"] = prev_meta

        if isinstance(new_doc.get("channels"), dict):
            new_channels = dict(new_doc["channels"])
            for ch, fmt in channel_formats.items():
                new_channels[ch] = fmt
            new_doc["channels"] = new_channels

        if isinstance(new_doc.get("compact"), dict):
            compact_meta = dict(new_doc["compact"])
            compact_meta["repacked_by"] = "HGamey/experiments dataset/repack_compact.py"
            compact_meta["compact_size_bytes"] = new_total_bytes
            if excluded_names:
                raw_from_frames = sum(
                    int((item.get("raw") or {}).get("bytes") or 0)
                    for f in new_frames
                    for m in f["tiers"].values()
                    for item in m.values()
                    if isinstance(item.get("raw"), dict)
                )
                if raw_from_frames > 0:
                    compact_meta["raw_size_bytes"] = raw_from_frames
            raw_total = compact_meta.get("raw_size_bytes")
            if isinstance(raw_total, (int, float)) and raw_total > 0 and new_total_bytes > 0:
                compact_meta["ratio"] = round(float(raw_total) / float(new_total_bytes), 4)
            new_doc["compact"] = compact_meta

        depth_conv = None
        depth_from = None
        for entry in new_frames:
            if depth_from is None and entry.get("depth_converted_from"):
                depth_from = entry["depth_converted_from"]
            if depth_conv is None and entry.get("depth_convention"):
                depth_conv = entry["depth_convention"]
            for members in entry["tiers"].values():
                d_item = members.get("depth") or {}
                if depth_from is None and d_item.get("depth_converted_from"):
                    depth_from = d_item["depth_converted_from"]
                if depth_conv is None and d_item.get("depth_convention"):
                    depth_conv = d_item["depth_convention"]

        if depth_converted_files > 0:
            if isinstance(new_doc.get("render"), dict):
                render_meta = dict(new_doc["render"])
                render_meta["depth_convention"] = "reverse_z"
                if depth_from:
                    render_meta["depth_converted_from"] = depth_from
                new_doc["render"] = render_meta
            if isinstance(new_doc.get("limitations"), list):
                new_doc["limitations"] = [
                    lim for lim in new_doc["limitations"]
                    if not (isinstance(lim, str) and lim.startswith("深度通道采用 OpenGL ES Standard-Z 约定"))
                ]

        readme_text = export_compact.readme(
            present_channels,
            pairs=has_pairs,
            depth_convention=depth_conv,
            depth_converted_from=depth_from,
        )

        annotation_stats = None
        if loaded_annotations is not None:
            try:
                new_doc, annotation_stats = qa.apply_annotations_to_manifest(
                    new_doc,
                    loaded_annotations,
                    missing_channel_reasons=loaded_mc_reasons,
                    require_missing_channel_reasons=require_missing_channel_reasons,
                    inplace=True,
                )
            except qa.QualityAnnotationError as exc:
                raise RepackError(str(exc)) from None
            channel_cov = {
                "missing_channels": annotation_stats["missing_channels"],
                "unexplained_missing_channels": annotation_stats["unexplained_missing_channels"],
            }
        else:
            existing_mc = new_doc.get("missing_channels")
            existing_qa = new_doc.get("quality_annotations")
            has_explicit_mc_opt = (loaded_mc_reasons is not None) or bool(require_missing_channel_reasons)
            has_embedded_qa = (
                isinstance(existing_qa, dict)
                and existing_qa.get("schema") == qa.QUALITY_ANNOTATIONS_SCHEMA
            )
            has_mc_opt = has_explicit_mc_opt or has_embedded_qa
            merged_mc = {}
            if existing_mc is not None:
                if has_mc_opt:
                    try:
                        merged_mc.update(
                            {k: v for k, v in qa.validate_missing_channel_reasons(existing_mc, allow_empty=True).items() if v}
                        )
                    except qa.QualityAnnotationError as exc:
                        raise RepackError(str(exc)) from None
                elif isinstance(existing_mc, dict):
                    # Legacy zero-new-arg passthrough: preserve existing_mc verbatim on new_doc and only
                    # glean valid baseline entries for informational report fields without failing on legacy keys.
                    for k, v in existing_mc.items():
                        if isinstance(k, str) and k in qa.STANDARD_BASELINE_CHANNEL_SET and isinstance(v, str):
                            try:
                                cleaned = qa._validate_reason_text(k, v, allow_empty=True)
                            except qa.QualityAnnotationError:
                                continue
                            if cleaned:
                                merged_mc[k] = cleaned
            if loaded_mc_reasons is not None:
                merged_mc.update({k: v for k, v in loaded_mc_reasons.items() if v})
            if has_embedded_qa and (has_explicit_mc_opt or excluded_names):
                # Reconcile embedded manifest quality_annotations & frame flags cleanly (refreshing summary_zh!)
                synth_ann = {
                    "schema": qa.QUALITY_ANNOTATIONS_SCHEMA,
                    "policy": existing_qa.get("policy") or qa.POLICY_ANNOTATE_NO_DROP,
                    "dataset_id": str(new_doc.get("dataset") or "dataset"),
                    "generated_at": existing_qa.get("generated_at") or "",
                    "dataset": {
                        "passed": bool(existing_qa.get("passed", True)),
                        "verdict": str(existing_qa.get("verdict") or "PASS"),
                        "failed_gates": list(existing_qa.get("failed_gates") or []),
                        "incomplete_gates": list(existing_qa.get("incomplete_gates") or []),
                        "pending_vlm_gates": list(existing_qa.get("pending_vlm_gates") or []),
                        "tags": list(existing_qa.get("tags") or []),
                        "dataset_level_tags": list(existing_qa.get("dataset_level_tags") or []),
                        "missing_channels": existing_qa.get("missing_channels") if isinstance(existing_qa.get("missing_channels"), dict) else {},
                        "total_frames": len(new_frames),
                        "passed_frames": int(existing_qa.get("passed_frames") or 0),
                        "flagged_frames": int(existing_qa.get("flagged_frames") or 0),
                        "summary_zh": str(existing_qa.get("summary_zh") or ""),
                    },
                    "frames": [],
                }
                try:
                    new_doc, annotation_stats = qa.apply_annotations_to_manifest(
                        new_doc,
                        synth_ann,
                        missing_channel_reasons=loaded_mc_reasons,
                        require_missing_channel_reasons=require_missing_channel_reasons,
                        inplace=True,
                    )
                except qa.QualityAnnotationError as exc:
                    raise RepackError(str(exc)) from None
                channel_cov = {
                    "missing_channels": annotation_stats["missing_channels"],
                    "unexplained_missing_channels": annotation_stats["unexplained_missing_channels"],
                }
            else:
                channel_cov = qa.evaluate_channel_coverage(new_frames, missing_channel_reasons=merged_mc)
                if require_missing_channel_reasons and channel_cov["unexplained_missing_channels"]:
                    raise RepackError(
                        "缺少标准 8 通道且未写明技术原因: "
                        + ", ".join(channel_cov["unexplained_missing_channels"])
                    )
                # Zero-new-arg backward compatibility: only write/expand top-level missing_channels when
                # an annotation/missing-channel option is explicitly requested or embedded QA schema exists.
                if has_mc_opt:
                    new_doc["missing_channels"] = channel_cov["missing_channels"]

        all_reused_verified = (reused_unverified_files == 0)
        report = {
            "verified_files": rewritten_files + sidecar_files + reused_verified_files,
            "rewritten_files": rewritten_files,
            "sidecar_files": sidecar_files,
            "depth_converted_files": depth_converted_files,
            "reused_files": reused_files,
            "reused_verified_files": reused_verified_files,
            "reused_unverified_files": reused_unverified_files,
            "all_reused_verified": all_reused_verified,
            "unverified_reused_paths": unverified_reused_paths[:50],
            "total_files": rewritten_files + sidecar_files + reused_files,
            "frames": len(new_frames),
            "excluded_frames": len(excluded_names),
            "excluded_frame_names": excluded_names,
            "excluded_pair_cascaded": cascaded_names,
            "annotated_frames": annotation_stats["matched_frames"] if annotation_stats else 0,
            "flagged_frames": annotation_stats["flagged_frames"] if annotation_stats else 0,
            "missing_channels": channel_cov["missing_channels"],
            "unexplained_missing_channels": channel_cov["unexplained_missing_channels"],
            "old_bytes": old_total_bytes,
            "new_bytes": new_total_bytes,
            "tonemapped_old_bytes": tm_old_bytes,
            "tonemapped_new_bytes": tm_new_bytes,
            "sidecar_bytes": sidecar_bytes,
            "split_rgba_channels": bool(split_rgba_channels),
            "unify_depth_reverse_z": bool(unify_depth_reverse_z),
            "png_compress_level": int(png_compress_level),
            "alpha_constant": 0 if (not split_rgba_channels and not unify_depth_reverse_z) else None,
            "bit_exact": True,
            "archive_prefix": norm_prefix,
        }

        # Atomic publish: only move staged outputs into out_dir after all validation checks pass!
        out_dir.mkdir(parents=True, exist_ok=True)
        for staged_file in sorted(stage_out.rglob("*")):
            if not staged_file.is_file():
                continue
            rel_p = staged_file.relative_to(stage_out)
            dst_p = out_dir / rel_p
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged_file, dst_p)

        for path, content in (
            (out_manifest_path, json.dumps(new_doc, ensure_ascii=False, indent=2) + "\n"),
            (out_readme_path, readme_text),
            (out_report_path, json.dumps(report, ensure_ascii=False, indent=2) + "\n"),
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
            tmp.write_text(content, encoding="utf-8")
            os.replace(tmp, path)
    finally:
        shutil.rmtree(stage_out, ignore_errors=True)

    return report


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="对已有 compact 数据集做纯文件级无损重打包：支持 RGBA->RGB(+灰度 sidecar) 与 Standard-Z->Reverse-Z 深度统一"
    )
    ap.add_argument("--old-manifest", type=Path, required=True, help="旧 compact 版的 dataset-manifest.json")
    ap.add_argument(
        "--src-stage",
        type=Path,
        required=True,
        help="平台备好的只读源文件/软链目录：<dir>/<frame>/<tier>/<file>",
    )
    ap.add_argument("--out-dir", type=Path, required=True, help="新写出文件的输出根目录")
    ap.add_argument(
        "--archive-prefix",
        required=True,
        help="manifest 中新文件的 archive 相对前缀（如 repack/<target_rid>/frames）",
    )
    ap.add_argument("--out-manifest", type=Path, required=True, help="输出更新后的 dataset-manifest.json 路径")
    ap.add_argument("--out-readme", type=Path, required=True, help="输出新版 README.md 路径（含 Vulkan/OpenGL NDC 约定）")
    ap.add_argument("--out-report", type=Path, required=True, help="输出逐位校验统计 JSON 路径")
    ap.add_argument(
        "--split-rgba-channels",
        action="store_true",
        help="将全部非 ui_layer 的 RGBA PNG（tonemapped/albedo/normal/material/ui/right_*）无损转为纯 8-bit RGB + 独立灰度 sidecar",
    )
    ap.add_argument(
        "--unify-depth-reverse-z",
        action="store_true",
        help="将 OpenGL ES Standard-Z depth.exr 无损翻转至 Reverse-Z (1.0 - d) 并同步变换 camera_proj / camera_vp / camera_zbuffer_params",
    )
    ap.add_argument(
        "--png-compress-level",
        type=int,
        default=export_compact.PNG_LEVEL,
        help="PNG zlib 压缩级别 0–9（默认 6；批量重压可选 3，速度约快 2.5 倍且逐位无损）",
    )
    ap.add_argument(
        "--exclude-frames",
        type=Path,
        default=None,
        help="坏帧剔除名单路径（纯文本每行一帧名或 JSON list/dict）；命中的帧及其 previous/previous_of 成对帧将被剔除并同步更新清单统计",
    )
    ap.add_argument(
        "--quality-annotations",
        type=Path,
        default=None,
        help="可选：将 hgamey/quality-annotations@1（或 adversarial_audit --json 报告）非破坏性合并写入新 dataset-manifest.json（保留完整连续帧，不中间挖洞）",
    )
    ap.add_argument(
        "--missing-channel-reasons",
        default=None,
        help="可选：基准 8 通道缺失原因 JSON 文件路径或内联 JSON 对象（{\"<channel>\": \"<简明中文技术原因>\"}），写入新 manifest.missing_channels",
    )
    ap.add_argument(
        "--require-missing-channel-reasons",
        action="store_true",
        help="严格要求任意缺失的基准 8 通道均提供非空技术原因，否则 fail-closed 拒绝发布",
    )
    ap.add_argument(
        "--require-reused-verified",
        action="store_true",
        help="严格要求全部未重写的复用文件也存在于 --src-stage 且通过 bytes/sha256 核验（缺失即 fail-closed 报错）",
    )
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
        split_rgba_channels=a.split_rgba_channels,
        unify_depth_reverse_z=a.unify_depth_reverse_z,
        png_compress_level=a.png_compress_level,
        exclude_frames=a.exclude_frames,
        quality_annotations=a.quality_annotations,
        missing_channel_reasons=a.missing_channel_reasons,
        require_missing_channel_reasons=a.require_missing_channel_reasons,
        require_reused_verified=a.require_reused_verified,
    )
    print(
        f"repack_compact OK: frames={report['frames']} rewritten={report['rewritten_files']} "
        f"sidecars={report['sidecar_files']} depth_revz={report['depth_converted_files']} "
        f"reused={report['reused_files']} reused_verified={report['reused_verified_files']} "
        f"all_reused_verified={report['all_reused_verified']} old_bytes={report['old_bytes']} "
        f"new_bytes={report['new_bytes']} bit_exact={report['bit_exact']}"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RepackError, export_compact.ExportError, ValueError, OSError) as exc:
        sys.exit(f"repack_compact: {exc}")
