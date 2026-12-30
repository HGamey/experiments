#!/usr/bin/env python3
"""quality_annotations.py — Structured dataset-level and per-frame quality annotation protocol.

Implements the non-destructive "annotate instead of drop" policy:
  - Keep full continuous frame sequences intact (never punch holes in the middle of a burst
    or discard an entire dataset without preserving provenance).
  - Record structured dataset-level tags + concise Chinese summary (``summary_zh``) explaining
    why gates failed, alongside exact per-frame ``pass`` / ``flags`` / ``failed_gates`` /
    ``reason_zh`` annotations so downstream training dataloaders can filter freely by tag.
  - Provide shared validation and non-destructive merge helpers for ``adversarial_audit.py``,
    ``repack_compact.py``, ``export_compact.py``, and ``release_manifest.py``.
"""

import argparse
import copy
import json
import math
import os
import re
import sys
import time
from pathlib import Path

QUALITY_ANNOTATIONS_SCHEMA = "hgamey/quality-annotations@1"
POLICY_ANNOTATE_NO_DROP = "annotate_no_drop"

# Cross-platform / cross-game standard 8-channel baseline (aligned with full Android GI capture;
# lossless *_alpha sidecars and extra channels such as dynamic_mask are allowed in addition).
STANDARD_BASELINE_CHANNELS = (
    "tonemapped",
    "lit_hdr",
    "depth",
    "motion_vectors",
    "albedo",
    "normal",
    "material",
    "ui_layer",
)
STANDARD_BASELINE_CHANNEL_SET = frozenset(STANDARD_BASELINE_CHANNELS)
MIN_MISSING_CHANNEL_REASON_LEN = 2
_MEANINGFUL_REASON_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]")


class QualityAnnotationError(Exception):
    """Raised when a quality_annotations file or payload is missing or malformed."""


# Canonical tag -> concise Chinese description
TAG_LABELS_ZH = {
    "alpha_channel_defect": "RGBA/Alpha 通道异常或黑块风险",
    "black_hole_or_blank": "非天空局部纯黑洞或全黑画面",
    "dynamic_mask_dropout": "动态掩码通道全零或主体骤降掉帧",
    "world_text_or_ui": "UI/HUD 泄漏或透明层异常",
    "depth_corrupt": "深度通道损坏/NaN/越界或常值",
    "depth_convention_mismatch": "深度方向约定冲突/未声明或跨平台反向",
    "taa_or_history_leak": "存在 TAA/运动模糊或原生历史缓冲泄漏",
    "engine_replay_anomaly": "引擎回放异常/GL 报错或 sidecar 异常",
    "shadow_artifact": "1440p 阴影/暗部区糊化或马赛克伪影",
    "edge_blur_or_ghosting": "外围 10% 边框发糊或重影",
    "static_or_duplicate": "静止/近重复或跨时间重复帧",
    "cross_set_overlap": "与已有交付集画面或 3D 机位高度重合",
    "catalog_index_invalid": "跨集查重目录索引缺失或无效",
    "role_bucket_mismatch": "样本/训练桶角色标签错配",
    "visual_redteam_defect": "视觉复核检出观感缺陷",
    "vlm_check_incomplete": "视觉审图服务不可用或响应异常",
    "low_parallax": "立体左右眼零视差/伪视差/反号或通道缺失",
    "wall_clip": "穿岩/贴墙或大面积近平面死角",
    "checkerboard_dither": "1px 棋盘格近距淡出伪影",
    "motion_or_defocus_blur": "绝对糊帧或锐度断崖塌陷",
    "tail_frame_collapse": "尾帧崩坏",
    "exposure_clip": "非天空死黑或过曝死白",
    "orphan_segment": "单帧孤段",
    "timing_anomaly": "帧号或引擎时间戳倒退/停滞/异常跳变",
    "manual_excluded": "人工标记问题帧",
    "translucent_occluder": "前景半透明遮挡物",
    "missing_channel_unexplained": "缺少基准 8 通道且未写明技术原因",
}

# Violation kind -> canonical tag
VIOLATION_KIND_TO_TAG = {
    # G-RT1
    "alpha_blackblock_risk": "alpha_channel_defect",
    "forbid_rgba_alpha_channel": "alpha_channel_defect",
    "alpha_sidecar_invalid_mode": "alpha_channel_defect",
    "degenerate_constant_alpha_sidecar": "alpha_channel_defect",
    "alpha_sidecar_size_mismatch": "alpha_channel_defect",
    "consumer_all_black": "black_hole_or_blank",
    "local_pure_black_hole": "black_hole_or_blank",
    "dynamic_mask_all_zero": "dynamic_mask_dropout",
    "dynamic_mask_severe_dropout": "dynamic_mask_dropout",
    "dynamic_mask_unreadable_16bit": "dynamic_mask_dropout",
    "dynamic_mask_corrupt_png": "dynamic_mask_dropout",
    "dynamic_mask_ambiguous_tier": "dynamic_mask_dropout",
    "ui_layer_not_rgba": "world_text_or_ui",
    "ui_layer_3d_bleed_excessive_opacity": "world_text_or_ui",
    "ui_layer_all_transparent": "world_text_or_ui",
    "ui_layer_size_mismatch": "world_text_or_ui",
    # G-RT2
    "depth_decode_error": "depth_corrupt",
    "non_finite_depth": "depth_corrupt",
    "depth_out_of_range": "depth_corrupt",
    "depth_constant": "depth_corrupt",
    "depth_camera_meta_proj_conflict": "depth_convention_mismatch",
    "depth_mixed_conventions_in_frame": "depth_convention_mismatch",
    "depth_camera_convention_mismatch": "depth_convention_mismatch",
    "depth_declaration_conflicts_camera": "depth_convention_mismatch",
    "depth_convention_undeclared": "depth_convention_mismatch",
    "depth_direction_contradicts_declaration": "depth_convention_mismatch",
    "depth_declared_mismatch": "depth_convention_mismatch",
    "depth_silent_reversal": "depth_convention_mismatch",
    "depth_convention_unverifiable_ambiguous": "depth_convention_mismatch",
    "depth_mixed_conventions_in_dataset": "depth_convention_mismatch",
    # G-RT3
    "native_history_non_empty": "taa_or_history_leak",
    "tonemap_motion_blur_native_read": "taa_or_history_leak",
    "tonemap_native_screen_read": "taa_or_history_leak",
    "post_replay_contains_taa": "taa_or_history_leak",
    "taa_active_flag": "taa_or_history_leak",
    "unreplayed_lighting_draws": "engine_replay_anomaly",
    "gl_errors_nonzero": "engine_replay_anomaly",
    "restore_not_ok": "engine_replay_anomaly",
    "duplicate_tar_member": "engine_replay_anomaly",
    "sidecar_json_parse_error": "engine_replay_anomaly",
    "missing_engine_provenance": "engine_replay_anomaly",
    # G-RT4
    "shadow_low_tm_over_albedo": "shadow_artifact",
    "shadow_tail_blur_tm_over_albedo": "shadow_artifact",
    "shadow_low_hilo_sharpness_gain": "shadow_artifact",
    "shadow_tail_blur_hilo_gain": "shadow_artifact",
    "shadow_blocky_mosaic_parity": "shadow_artifact",
    "border_low_tm_over_albedo": "edge_blur_or_ghosting",
    "border_tail_blur_tm_over_albedo": "edge_blur_or_ghosting",
    "border_low_hilo_sharpness_gain": "edge_blur_or_ghosting",
    "border_tail_blur_hilo_gain": "edge_blur_or_ghosting",
    # G-RT5
    "too_few_frames": "static_or_duplicate",
    "sample_100pct_static_trash": "static_or_duplicate",
    "static_or_near_static": "static_or_duplicate",
    "excessive_near_duplicates": "static_or_duplicate",
    "low_unique8_diversity": "static_or_duplicate",
    "excessive_cross_time_duplicates": "static_or_duplicate",
    "frozen_frame_run": "static_or_duplicate",
    "low_motion_window": "static_or_duplicate",
    # G-RT6 & 3D spatial proximity fence
    "cross_dataset_duplicate": "cross_set_overlap",
    "global_world_same_spot_overlap": "cross_set_overlap",
    "global_world_zone_collision": "cross_set_overlap",
    "floating_origin_same_spot_recapture": "cross_set_overlap",
    "floating_origin_zone_collision": "cross_set_overlap",
    "local_or_indoor_same_spot_overlap": "cross_set_overlap",
    "missing_catalog_index": "catalog_index_invalid",
    "empty_or_invalid_catalog_index": "catalog_index_invalid",
    "invalid_catalog_index_entry": "catalog_index_invalid",
    "no_comparable_catalog_entries": "catalog_index_invalid",
    "missing_catalog_index_for_training": "catalog_index_invalid",
    # G-RT7
    "sample_leaked_into_training_bucket": "role_bucket_mismatch",
    "sample_manifest_role_mismatch": "role_bucket_mismatch",
    "vlm_service_unavailable": "vlm_check_incomplete",
    "qwen_api_error": "vlm_check_incomplete",
    "vlm_invalid_response_schema": "vlm_check_incomplete",
    "qwen_redteam_hard_defect": "visual_redteam_defect",
    "qwen_redteam_reject": "visual_redteam_defect",
    "qwen_redteam_conditional": "visual_redteam_defect",
    # G-RT8
    "stereo_missing_right_channels": "low_parallax",
    "stereo_invalid_or_zero_cam_delta": "low_parallax",
    "stereo_missing_tiers": "low_parallax",
    "stereo_missing_right_tonemapped_tier": "low_parallax",
    "stereo_invalid_rgb_channel": "low_parallax",
    "stereo_rgb_decode_error": "low_parallax",
    "stereo_tm_shape_mismatch": "low_parallax",
    "stereo_zero_rgb_disparity": "low_parallax",
    "stereo_uniform_offset_fake_disparity": "low_parallax",
    "stereo_reversed_disparity_sign": "low_parallax",
    "stereo_missing_right_depth_tier": "low_parallax",
    "stereo_invalid_depth_channel": "low_parallax",
    "stereo_depth_unverifiable_no_openexr": "low_parallax",
    "stereo_depth_decode_error": "low_parallax",
    "stereo_depth_shape_mismatch": "low_parallax",
    "stereo_depth_nonfinite": "low_parallax",
    "stereo_zero_depth_disparity": "low_parallax",
    "stereo_missing_right_tonemapped": "low_parallax",
    "stereo_missing_depth_pairs": "low_parallax",
    # G-RT9
    "wall_clip_or_rock_face": "wall_clip",
    "wall_hug_flat_surface": "wall_clip",
    "near_plane_wall_dead_end": "wall_clip",
    "checkerboard_dither_fade": "checkerboard_dither",
    "absolute_dead_blur_frame": "motion_or_defocus_blur",
    "relative_sharpness_cliff_collapse": "motion_or_defocus_blur",
    "tail_frame_collapse": "tail_frame_collapse",
    "dead_black_or_blown_white": "exposure_clip",
    # G-RT10
    "orphan_single_frame_segment": "orphan_segment",
    "duplicate_or_unsorted_frame_number": "timing_anomaly",
    "invalid_engine_time_s": "timing_anomaly",
    "engine_time_regression": "timing_anomaly",
    "engine_time_stall": "timing_anomaly",
    "engine_time_jump": "timing_anomaly",
    "missing_engine_time_s_in_training_segments": "timing_anomaly",
}

GATE_SHORT_RE = re.compile(r"^(G-RT\d+)")


def short_gate_id(gate_name):
    """Normalize 'G-RT9_framing_wall_blur' -> 'G-RT9'."""
    s = str(gate_name or "").strip()
    m = GATE_SHORT_RE.match(s)
    return m.group(1) if m else s


def tag_for_violation(kind, *, violation=None):
    """Map a gate violation kind (plus optional VLM hard-defect fields) to one or more canonical tags."""
    k = str(kind or "").strip()
    if k in ("qwen_redteam_hard_defect", "qwen_redteam_reject", "qwen_redteam_conditional") and isinstance(violation, dict):
        tags = []
        raw_hits = violation.get("hard_defect_hits") or []
        if not raw_hits and isinstance(violation.get("result"), dict):
            raw_hits = [bk for bk, bv in violation["result"].items() if bv is True]
        hit_set = {str(x).strip().lower() for x in raw_hits}
        if hit_set & {"ui_leak", "uid_or_popup"}:
            tags.append("world_text_or_ui")
        if hit_set & {"shadow_blur_mosaic"}:
            tags.append("shadow_artifact")
        if hit_set & {"edge_ghosting_blur"}:
            tags.append("edge_blur_or_ghosting")
        if hit_set & {"overall_blur"}:
            tags.append("motion_or_defocus_blur")
        if hit_set & {"static_or_duplicate"}:
            tags.append("static_or_duplicate")
        if hit_set & {"black_blocks", "channel_corrupt"}:
            tags.append("alpha_channel_defect")
        if tags:
            return sorted(set(tags))
    mapped = VIOLATION_KIND_TO_TAG.get(k)
    if mapped:
        return [mapped]
    if k.startswith("stereo_"):
        return ["low_parallax"]
    if k.startswith("depth_"):
        return ["depth_convention_mismatch"]
    if k.startswith("shadow_"):
        return ["shadow_artifact"]
    if k.startswith("border_"):
        return ["edge_blur_or_ghosting"]
    return [k or "quality_defect"]


def label_zh_for_tag(tag):
    return TAG_LABELS_ZH.get(str(tag), str(tag))


def _validate_reason_text(channel, value, *, allow_empty=True):
    if not isinstance(value, str):
        raise QualityAnnotationError(f"missing_channels[{channel!r}] 原因必须为字符串，收到 {type(value).__name__}")
    stripped = value.strip()
    if not stripped:
        if value != "" or not allow_empty:
            raise QualityAnnotationError(
                f"missing_channels[{channel!r}] 原因不能为空白（须提供简明中文或技术说明）"
            )
        return ""
    if len(stripped) < MIN_MISSING_CHANNEL_REASON_LEN or _MEANINGFUL_REASON_RE.search(stripped) is None:
        raise QualityAnnotationError(
            f"missing_channels[{channel!r}] 原因 {value!r} 过短或为无意义占位符（至少 {MIN_MISSING_CHANNEL_REASON_LEN} 个有效字符）"
        )
    return stripped


def validate_missing_channel_reasons(raw, *, allow_empty=True):
    """Fail-closed validation for a ``missing_channels`` mapping (``{channel_name: reason_zh}``).

    Guarantees:
      - Keys MUST be exact lowercase names in ``STANDARD_BASELINE_CHANNELS`` (rejects typos,
        case variants such as ``UI_LAYER``, leading/trailing whitespace, and unknown channels).
      - Values MUST be strings. When ``allow_empty=False`` (explicit user-supplied reasons),
        empty strings are rejected; whitespace-only strings and meaningless placeholders
        (< 2 chars or without any letter/digit/CJK char) are always rejected.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise QualityAnnotationError("missing_channels 必须为 JSON 对象 ({channel: reason})")
    out = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k or k != k.strip():
            raise QualityAnnotationError(f"missing_channels 含非法通道名: {k!r}")
        if k not in STANDARD_BASELINE_CHANNEL_SET:
            raise QualityAnnotationError(
                f"missing_channels 含非基准通道名 {k!r}（仅允许标准 8 通道精确小写名: {', '.join(STANDARD_BASELINE_CHANNELS)}）"
            )
        out[k] = _validate_reason_text(k, v, allow_empty=allow_empty)
    return out


def load_missing_channel_reasons(source):
    """Load ``missing_channels`` from a dict, inline JSON object string, or JSON file path.

    Also supports unwrapping a ``dataset-manifest.json`` or ``hgamey/quality-annotations@1`` JSON
    document that carries a ``missing_channels`` object. Direct user mappings reject empty strings.
    """
    if source is None:
        return {}
    raw = source
    if isinstance(source, (str, Path)):
        text = str(source).strip()
        if not text:
            raise QualityAnnotationError("missing_channel_reasons 路径或 JSON 为空")
        if text.startswith("{"):
            try:
                raw = json.loads(text)
            except Exception as exc:
                raise QualityAnnotationError(f"missing_channel_reasons 内联 JSON 解析失败: {exc}") from exc
        else:
            p = Path(text)
            if not p.is_file():
                raise QualityAnnotationError(f"missing_channel_reasons 文件不存在: {p}")
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:
                raise QualityAnnotationError(f"missing_channel_reasons JSON 解析失败 ({p}): {exc}") from exc
    if not isinstance(raw, dict):
        raise QualityAnnotationError("missing_channel_reasons 必须为 JSON 对象")
    unwrapped = False
    if isinstance(raw.get("missing_channels"), dict) and any(
        k in raw for k in ("schema", "dataset", "frames", "channels", "tiers")
    ):
        raw = raw["missing_channels"]
        unwrapped = True
    elif isinstance(raw.get("dataset"), dict) and isinstance(raw["dataset"].get("missing_channels"), dict):
        raw = raw["dataset"]["missing_channels"]
        unwrapped = True
    elif isinstance(raw.get("quality_annotations"), dict) and isinstance(
        raw["quality_annotations"].get("missing_channels"), dict
    ):
        raw = raw["quality_annotations"]["missing_channels"]
        unwrapped = True
    return validate_missing_channel_reasons(raw, allow_empty=unwrapped)


def _is_alpha_sidecar_name(channel_name, item=None):
    if isinstance(item, dict) and item.get("raw_channel"):
        return True
    return str(channel_name).endswith("_alpha")


def assign_unique_frame_uids(ordered_frames):
    """Return deterministic, collision-free unique frame identifiers for ``ordered_frames``.

    Preserves plain ``f['name']`` whenever basenames are already unique; when multiple frames
    share a basename (e.g. multi-batch dirs, nested subdirs, or tar archives with duplicate
    folder names like ``0007``), disambiguates deterministically via ``job:frame``, then
    ``rel_path``, then ``name#idx``.
    """
    raw_names = []
    jf_keys = []
    rel_paths = []
    for idx, f in enumerate(ordered_frames):
        meta = f.get("meta") if isinstance(f.get("meta"), dict) else (f if isinstance(f, dict) else {})
        name = str(f.get("name") or _frame_name_from_manifest_entry(meta, idx)).strip()
        job = f.get("job") if f.get("job") is not None else meta.get("job")
        fnum = f.get("frame") if f.get("frame") is not None else meta.get("frame")
        jf = None
        if isinstance(job, str) and job.strip() and fnum is not None and not isinstance(fnum, bool):
            jf = f"{job.strip()}:{str(fnum).strip()}"
        rel = str(f.get("rel_path") or "").strip() or None
        raw_names.append(name)
        jf_keys.append(jf)
        rel_paths.append(rel)

    name_counts = {}
    jf_counts = {}
    rel_counts = {}
    for n, jf, rel in zip(raw_names, jf_keys, rel_paths):
        name_counts[n] = name_counts.get(n, 0) + 1
        if jf is not None:
            jf_counts[jf] = jf_counts.get(jf, 0) + 1
        if rel is not None:
            rel_counts[rel] = rel_counts.get(rel, 0) + 1

    uids = []
    used = set()
    for idx, (n, jf, rel) in enumerate(zip(raw_names, jf_keys, rel_paths)):
        cand = n
        if name_counts[n] > 1:
            if jf is not None and jf_counts.get(jf, 0) == 1 and jf not in used:
                cand = jf
            elif rel is not None and rel_counts.get(rel, 0) == 1 and rel not in used:
                cand = rel
            else:
                cand = f"{n}#{idx}"
        while cand in used:
            cand = f"{cand}#{idx}"
        used.add(cand)
        uids.append(cand)
    return uids


def _is_finite_number(v):
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(float(v))
    except (OverflowError, ValueError):
        return False


def evaluate_metadata_completeness(ordered_frames):
    """Audit per-frame presence of finite ``engine_time_s`` and 3D ``camera_pos`` for truthful disclosure.

    Never fails gates on its own; returns deterministic unique frame lists for any missing
    ``engine_time_s`` or ``camera_pos`` entries so manifests and ``--write-annotations``
    payloads always disclose metadata gaps explicitly.
    """
    total = len(ordered_frames)
    uids = assign_unique_frame_uids(ordered_frames) if total > 0 else []
    missing_et = []
    missing_cp = []
    for idx, f in enumerate(ordered_frames):
        if not isinstance(f, dict):
            continue
        meta = f.get("meta") if isinstance(f.get("meta"), dict) else f
        uid = str(f.get("_uid") or uids[idx]).strip()
        et = meta.get("engine_time_s")
        if et is None and meta is not f:
            et = f.get("engine_time_s")
        if not _is_finite_number(et):
            missing_et.append(uid)
        cp = meta.get("camera_pos")
        if cp is None and meta is not f:
            cp = f.get("camera_pos")
        has_cp = (
            isinstance(cp, (list, tuple))
            and len(cp) == 3
            and all(_is_finite_number(x) for x in cp)
        )
        if not has_cp:
            missing_cp.append(uid)
    return {
        "missing_engine_time_frames": missing_et,
        "missing_camera_pos_frames": missing_cp,
        "missing_engine_time_count": len(missing_et),
        "missing_camera_pos_count": len(missing_cp),
    }


def evaluate_channel_coverage(
    ordered_frames,
    *,
    missing_channel_reasons=None,
    declared_channels=None,
    baseline_channels=STANDARD_BASELINE_CHANNELS,
):
    """Evaluate 8-channel baseline coverage across ``ordered_frames`` and reconcile ``missing_channels`` reasons.

    A baseline channel is present on a frame if it appears in at least one tier of that frame.
    Any baseline channel missing from all frames OR from a subset of frames MUST appear in
    ``missing_channels``; if its explanation is absent or empty, it is listed in
    ``unexplained_missing_channels`` so downstream consumers never encounter silent omissions.
    ``partial_missing_frames`` maps each partially-missing baseline channel to the deterministic
    unique frame identifiers of the affected frames (matching ``assign_unique_frame_uids``).
    """
    reasons = validate_missing_channel_reasons(missing_channel_reasons, allow_empty=True)
    baseline = tuple(baseline_channels)
    total_frames = len(ordered_frames)
    uids = assign_unique_frame_uids(ordered_frames) if total_frames > 0 else []

    all_observed = set()
    alpha_sidecars = set()
    baseline_frame_counts = {ch: 0 for ch in baseline}
    partial_missing_frames = {ch: [] for ch in baseline}
    partial_missing_indices = {ch: [] for ch in baseline}

    for idx, f in enumerate(ordered_frames):
        meta = f.get("meta") if isinstance(f.get("meta"), dict) else f
        tiers = meta.get("tiers") if isinstance(meta, dict) and isinstance(meta.get("tiers"), dict) else {}
        uid = f.get("_uid") or uids[idx]
        frame_channels = set()
        for members in tiers.values():
            if not isinstance(members, dict):
                continue
            for ch_name, item in members.items():
                ch_s = str(ch_name).strip()
                if not ch_s:
                    continue
                if _is_alpha_sidecar_name(ch_s, item):
                    alpha_sidecars.add(ch_s)
                else:
                    frame_channels.add(ch_s)
                    all_observed.add(ch_s)
        for ch in baseline:
            if ch in frame_channels:
                baseline_frame_counts[ch] += 1
            else:
                partial_missing_frames[ch].append(uid)
                partial_missing_indices[ch].append(idx)

    if total_frames == 0 and declared_channels is not None:
        decl_set = {str(c).strip() for c in declared_channels if str(c).strip()}
        all_observed |= {c for c in decl_set if not c.endswith("_alpha")}
        alpha_sidecars |= {c for c in decl_set if c.endswith("_alpha")}
        present_baseline = [ch for ch in baseline if ch in all_observed]
        missing_baseline = [ch for ch in baseline if ch not in all_observed]
        partial_out = {}
        partial_idx_out = {}
    else:
        present_baseline = [ch for ch in baseline if total_frames > 0 and baseline_frame_counts[ch] == total_frames]
        missing_baseline = [ch for ch in baseline if total_frames == 0 or baseline_frame_counts[ch] < total_frames]
        partial_out = {
            ch: partial_missing_frames[ch]
            for ch in baseline
            if 0 < baseline_frame_counts[ch] < total_frames
        }
        partial_idx_out = {
            ch: partial_missing_indices[ch]
            for ch in baseline
            if 0 < baseline_frame_counts[ch] < total_frames
        }

    missing_channels = {}
    unexplained = []
    for ch in missing_baseline:
        reason = reasons.get(ch, "").strip()
        missing_channels[ch] = reason
        if not reason:
            unexplained.append(ch)

    extra_channels = sorted(c for c in all_observed if c not in baseline)
    return {
        "baseline_channels": list(baseline),
        "present_channels": sorted(all_observed),
        "present_baseline_channels": present_baseline,
        "extra_channels": extra_channels,
        "alpha_sidecars": sorted(alpha_sidecars),
        "missing_channels": missing_channels,
        "unexplained_missing_channels": unexplained,
        "partial_missing_frames": partial_out,
        "partial_missing_indices": partial_idx_out,
    }


def _norm_job_frame_key(job, frame):
    if isinstance(job, str) and job.strip() and frame is not None and not isinstance(frame, bool):
        fstr = str(frame).strip()
        if fstr:
            return f"{job.strip()}:{fstr}"
    return None


def _short_job_frame_alias(job, frame):
    if isinstance(job, str) and job.strip() and frame is not None and not isinstance(frame, bool):
        fstr = str(frame).strip()
        if fstr:
            return f"{job.strip()[:8]}-{fstr}"
    return None


def _extract_frame_names_from_violation(v):
    """Best-effort extraction of affected frame identifiers from a serialized gate violation dict."""
    if not isinstance(v, dict):
        return []
    out = []
    vkind = str(v.get("kind") or "")
    single_keys = ("frame", "curr", "tail_frame") if vkind == "tail_frame_collapse" else ("frame", "curr")
    for k in single_keys:
        val = v.get(k)
        if isinstance(val, str) and val.strip():
            out.append(val.strip())
    for k in ("frames", "all_frames", "sample_bad_frames"):
        vals = v.get(k)
        if isinstance(vals, list):
            for item in vals:
                if isinstance(item, str) and item.strip():
                    out.append(item.strip())
    if isinstance(v.get("orphans"), list):
        for o in v["orphans"]:
            if isinstance(o, dict) and isinstance(o.get("frame"), str) and o["frame"].strip():
                out.append(o["frame"].strip())
    if isinstance(v.get("samples"), list):
        for s in v["samples"]:
            if isinstance(s, dict):
                for sk in ("curr", "frame"):
                    sv = s.get(sk)
                    if isinstance(sv, str) and sv.strip():
                        out.append(sv.strip())
    return out


def _compose_frame_reason_zh(gate_tags_pairs):
    """Build concise Chinese per-frame explanation from [(gate_id, tag), ...]."""
    if not gate_tags_pairs:
        return ""
    by_gate = {}
    for gid, tag in gate_tags_pairs:
        by_gate.setdefault(gid, [])
        if tag not in by_gate[gid]:
            by_gate[gid].append(tag)
    parts = []
    for gid in sorted(by_gate):
        desc = "、".join(label_zh_for_tag(t) for t in by_gate[gid])
        parts.append(f"{gid}：{desc}")
    return "；".join(parts)


def _compose_dataset_summary_zh(
    *,
    passed,
    verdict,
    total_frames,
    flagged_frames,
    tag_frame_counts,
    dataset_level_gate_tags,
    incomplete_gates,
    pending_vlm_gates,
    missing_channels=None,
    unexplained_missing_channels=None,
):
    mc = missing_channels or {}
    unexplained = list(unexplained_missing_channels or [])
    if passed:
        if mc:
            explained_list = "、".join(mc.keys())
            return f"全部门禁通过（共 {total_frames} 帧，0 帧带缺陷标签；缺失基准通道已说明：{explained_list}）"
        return f"全部门禁通过（共 {total_frames} 帧，0 帧带缺陷标签）"
    reasons = []
    seen = set()
    # Frame-level issues first (with exact frame counts)
    for (gid, tag), cnt in sorted(tag_frame_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        key = (gid, tag)
        seen.add(key)
        if tag == "missing_channel_unexplained" and unexplained:
            reasons.append(f"{gid} 缺少基准 8 通道且未写明技术原因（{'、'.join(unexplained)}；局部缺失 {cnt} 帧）")
        else:
            reasons.append(f"{gid} {label_zh_for_tag(tag)}（{cnt} 帧）")
    # Dataset-level issues not already summarized via frame counts
    for gid, tag in sorted(dataset_level_gate_tags):
        if (gid, tag) in seen:
            continue
        seen.add((gid, tag))
        if tag == "missing_channel_unexplained" and unexplained:
            reasons.append(f"{gid} 缺少基准 8 通道且未写明技术原因（{'、'.join(unexplained)}）")
        else:
            reasons.append(f"{gid} {label_zh_for_tag(tag)}")
    if not reasons:
        if pending_vlm_gates:
            reasons.append(f"视觉审图待完成（{', '.join(pending_vlm_gates)}）")
        elif incomplete_gates:
            reasons.append(f"门禁证据不完整（{', '.join(incomplete_gates)}）")
        else:
            reasons.append(f"审计结论 {verdict}")
    if verdict == "PASS" and unexplained:
        prefix = f"需补充缺失通道原因（共 {total_frames} 帧，{flagged_frames} 帧带缺陷标签；保留完整连续帧未剔除）："
    elif verdict == "FAIL":
        prefix = f"不通过（共 {total_frames} 帧，{flagged_frames} 帧带缺陷标签；保留完整连续帧未剔除）："
    else:
        prefix = f"{verdict}（共 {total_frames} 帧，{flagged_frames} 帧带缺陷标签；保留完整连续帧未剔除）："
    return prefix + "、".join(reasons)


def build_quality_annotations(
    gates,
    ordered_frames,
    *,
    dataset_id,
    verdict,
    failed_gates=None,
    incomplete_gates=None,
    pending_vlm_gates=None,
    missing_channel_reasons=None,
):
    """Build structured ``hgamey/quality-annotations@1`` payload from gate results and ordered frames.

    Preserves every frame in ``ordered_frames`` in continuous order without dropping a single frame,
    and audits 8-channel baseline coverage (recording ``missing_channels`` and flagging any
    unexplained absence with ``missing_channel_unexplained``).
    """
    short_failed = sorted({short_gate_id(g) for g in (failed_gates or []) if g})
    short_incomplete = sorted({short_gate_id(g) for g in (incomplete_gates or []) if g})
    short_pending = sorted({short_gate_id(g) for g in (pending_vlm_gates or []) if g})
    channel_cov = evaluate_channel_coverage(
        ordered_frames,
        missing_channel_reasons=missing_channel_reasons,
    )
    meta_cov = evaluate_metadata_completeness(ordered_frames)

    # Build deterministic non-ambiguous lookup from frame identifier -> exact index in ordered_frames
    uids = assign_unique_frame_uids(ordered_frames)
    uid_to_idx = {}
    jf_to_idx = {}
    name_to_idxs = {}
    rel_to_idxs = {}
    short_to_idxs = {}
    frame_records = []
    for idx, f in enumerate(ordered_frames):
        meta = f.get("meta") if isinstance(f.get("meta"), dict) else {}
        uid = str(f.get("_uid") or uids[idx]).strip()
        raw_name = str(f.get("name") or uid).strip()
        rel_path = str(f.get("rel_path") or "").strip()
        job = f.get("job") if f.get("job") is not None else meta.get("job")
        fnum = f.get("frame") if f.get("frame") is not None else meta.get("frame")
        seg = f.get("segment") if f.get("segment") is not None else meta.get("segment")
        uid_to_idx[uid] = idx
        jf = _norm_job_frame_key(job, fnum)
        if jf is not None and jf not in jf_to_idx:
            jf_to_idx[jf] = idx
        name_to_idxs.setdefault(raw_name, []).append(idx)
        if rel_path:
            rel_to_idxs.setdefault(rel_path, []).append(idx)
        sa = _short_job_frame_alias(job, fnum)
        if sa is not None:
            short_to_idxs.setdefault(sa, []).append(idx)
        frame_records.append({
            "index": idx,
            "name": uid,
            "job": str(job) if job is not None else None,
            "frame": int(fnum) if isinstance(fnum, int) and not isinstance(fnum, bool) else fnum,
            "segment": str(seg) if seg is not None else None,
            "_gate_tags": [],
        })

    def _resolve_frame_indices(key_str):
        ks = str(key_str or "").strip()
        if not ks:
            return []
        if ks in uid_to_idx:
            return [uid_to_idx[ks]]
        if ks in jf_to_idx:
            return [jf_to_idx[ks]]
        rel_hits = rel_to_idxs.get(ks)
        if rel_hits and len(rel_hits) == 1:
            return list(rel_hits)
        name_hits = name_to_idxs.get(ks)
        if name_hits and len(name_hits) == 1:
            return list(name_hits)
        short_hits = short_to_idxs.get(ks)
        if short_hits and len(short_hits) == 1:
            return list(short_hits)
        return []

    dataset_level_gate_tags = set()
    all_tags = set()

    for gate_key, gdoc in (gates or {}).items():
        if not isinstance(gdoc, dict):
            continue
        gid = short_gate_id(gdoc.get("gate") or gate_key)
        status = str(gdoc.get("status") or "").upper()
        if status not in ("FAIL", "INCOMPLETE", "PENDING_VLM"):
            continue

        # 1. Authoritative untruncated per-frame issues reported directly by the gate evaluator
        raw_frame_issues = gdoc.get("frame_issues")
        authoritative_kinds = set()
        if isinstance(raw_frame_issues, dict):
            for fname_raw, kinds in raw_frame_issues.items():
                idxs = _resolve_frame_indices(fname_raw)
                kind_list = kinds if isinstance(kinds, list) else [kinds]
                for k in kind_list:
                    ks = str(k or "").strip()
                    if ks:
                        authoritative_kinds.add(ks)
                    if not idxs:
                        continue
                    for tag in tag_for_violation(ks):
                        all_tags.add(tag)
                        for fi in idxs:
                            pair = (gid, tag)
                            if pair not in frame_records[fi]["_gate_tags"]:
                                frame_records[fi]["_gate_tags"].append(pair)

        # 2. Violations list (only for violation kinds NOT already authoritatively attributed via frame_issues)
        violations = gdoc.get("violations") if isinstance(gdoc.get("violations"), list) else []
        for v in violations:
            if not isinstance(v, dict):
                continue
            v_kind = str(v.get("kind") or "")
            if v_kind and v_kind in authoritative_kinds:
                # Authoritative frame_issues already attributed every affected frame (prevents display-sample leakage)
                continue
            v_tags = tag_for_violation(v_kind, violation=v)
            matched_any_frame = False
            for fn in _extract_frame_names_from_violation(v):
                idxs = _resolve_frame_indices(fn)
                if idxs:
                    matched_any_frame = True
                    for tag in v_tags:
                        all_tags.add(tag)
                        for fi in idxs:
                            pair = (gid, tag)
                            if pair not in frame_records[fi]["_gate_tags"]:
                                frame_records[fi]["_gate_tags"].append(pair)
            if not matched_any_frame:
                # Dataset-level defect (e.g. G-RT6 cross_set_overlap, G-RT5 low diversity, G-RT7 role mismatch)
                for tag in v_tags:
                    all_tags.add(tag)
                    dataset_level_gate_tags.add((gid, tag))

        # 3. Incomplete / Pending VLM without explicit violations
        if not violations and status in ("INCOMPLETE", "PENDING_VLM"):
            reason_code = str(gdoc.get("reason") or "")
            for tag in tag_for_violation(reason_code or ("vlm_service_unavailable" if status == "PENDING_VLM" else "missing_engine_provenance")):
                all_tags.add(tag)
                dataset_level_gate_tags.add((gid, tag))

    # 4. Standard 8-channel baseline accountability: unexplained missing channels MUST be tagged
    unexplained_ch = channel_cov["unexplained_missing_channels"]
    partial_missing_idx = channel_cov["partial_missing_indices"]
    frame_partial_missing = {}
    for ch, idxs_ch in partial_missing_idx.items():
        for fi in idxs_ch:
            frame_partial_missing.setdefault(fi, []).append(ch)
    if unexplained_ch:
        all_tags.add("missing_channel_unexplained")
        dataset_level_gate_tags.add(("CHANNEL_BASELINE", "missing_channel_unexplained"))
        for ch in unexplained_ch:
            for fi in partial_missing_idx.get(ch, []):
                pair = ("CHANNEL_BASELINE", "missing_channel_unexplained")
                if pair not in frame_records[fi]["_gate_tags"]:
                    frame_records[fi]["_gate_tags"].append(pair)

    # Finalize per-frame entries and tally frame counts per (gate, tag)
    tag_frame_counts = {}
    frames_out = []
    flagged_frames = 0
    for fi, rec in enumerate(frame_records):
        pairs = rec.pop("_gate_tags")
        flags = sorted({t for _, t in pairs})
        fgates = sorted({g for g, _ in pairs})
        passed_f = len(flags) == 0
        if not passed_f:
            flagged_frames += 1
            for g, t in set(pairs):
                tag_frame_counts[(g, t)] = tag_frame_counts.get((g, t), 0) + 1
        rec["pass"] = passed_f
        rec["flags"] = flags
        rec["quality_pass"] = passed_f
        rec["quality_flags"] = list(flags)
        rec["failed_gates"] = fgates
        rec["reason_zh"] = _compose_frame_reason_zh(pairs)
        if fi in frame_partial_missing:
            rec["missing_channels"] = sorted(frame_partial_missing[fi])
        frames_out.append(rec)

    total_frames = len(frames_out)
    passed_frames = total_frames - flagged_frames
    gates_passed = (str(verdict).upper() == "PASS") and not short_failed and not short_incomplete and not short_pending
    ds_passed = gates_passed and not unexplained_ch
    summary_zh = _compose_dataset_summary_zh(
        passed=ds_passed,
        verdict=str(verdict).upper(),
        total_frames=total_frames,
        flagged_frames=flagged_frames,
        tag_frame_counts=tag_frame_counts,
        dataset_level_gate_tags=dataset_level_gate_tags,
        incomplete_gates=short_incomplete,
        pending_vlm_gates=short_pending,
        missing_channels=channel_cov["missing_channels"],
        unexplained_missing_channels=unexplained_ch,
    )

    return {
        "schema": QUALITY_ANNOTATIONS_SCHEMA,
        "policy": POLICY_ANNOTATE_NO_DROP,
        "dataset_id": str(dataset_id),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": {
            "passed": ds_passed,
            "verdict": str(verdict).upper(),
            "failed_gates": short_failed,
            "incomplete_gates": short_incomplete,
            "pending_vlm_gates": short_pending,
            "tags": sorted(all_tags),
            "dataset_level_tags": sorted({t for _, t in dataset_level_gate_tags}),
            "baseline_channels": channel_cov["baseline_channels"],
            "present_channels": channel_cov["present_channels"],
            "missing_channels": channel_cov["missing_channels"],
            "unexplained_missing_channels": unexplained_ch,
            "missing_engine_time_frames": meta_cov["missing_engine_time_frames"],
            "missing_camera_pos_frames": meta_cov["missing_camera_pos_frames"],
            "total_frames": total_frames,
            "passed_frames": passed_frames,
            "flagged_frames": flagged_frames,
            "summary_zh": summary_zh,
        },
        "frames": frames_out,
    }


def validate_quality_annotations(doc):
    """Fail-closed validation of a ``hgamey/quality-annotations@1`` document."""
    if not isinstance(doc, dict):
        raise QualityAnnotationError("quality_annotations 必须是 JSON 对象")
    # Allow passing a full adversarial_audit report JSON containing 'quality_annotations'
    if doc.get("schema") != QUALITY_ANNOTATIONS_SCHEMA and isinstance(doc.get("quality_annotations"), dict):
        doc = doc["quality_annotations"]
    if doc.get("schema") != QUALITY_ANNOTATIONS_SCHEMA:
        raise QualityAnnotationError(
            f"quality_annotations schema 不匹配: 期望 {QUALITY_ANNOTATIONS_SCHEMA!r}，收到 {doc.get('schema')!r}"
        )
    ds = doc.get("dataset")
    if not isinstance(ds, dict):
        raise QualityAnnotationError("quality_annotations 缺少 dataset 对象")
    if not isinstance(ds.get("passed"), bool):
        raise QualityAnnotationError("quality_annotations.dataset.passed 必须为布尔值")
    if not isinstance(ds.get("tags"), list) or not all(isinstance(t, str) and t.strip() for t in ds["tags"]):
        raise QualityAnnotationError("quality_annotations.dataset.tags 必须为非空字符串列表")
    for list_key in (
        "failed_gates",
        "incomplete_gates",
        "pending_vlm_gates",
        "dataset_level_tags",
        "baseline_channels",
        "present_channels",
        "unexplained_missing_channels",
        "missing_engine_time_frames",
        "missing_camera_pos_frames",
    ):
        if list_key in ds:
            val = ds[list_key]
            if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
                raise QualityAnnotationError(f"quality_annotations.dataset.{list_key} 必须为非空字符串列表")
    if "missing_channels" in ds:
        validate_missing_channel_reasons(ds["missing_channels"])
    for int_key in ("total_frames", "passed_frames", "flagged_frames"):
        if int_key in ds:
            val = ds[int_key]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise QualityAnnotationError(f"quality_annotations.dataset.{int_key} 必须为非负整数")
    if not isinstance(ds.get("summary_zh"), str):
        raise QualityAnnotationError("quality_annotations.dataset.summary_zh 必须为字符串")
    frames = doc.get("frames")
    if not isinstance(frames, list):
        raise QualityAnnotationError("quality_annotations.frames 必须为列表")
    seen_names = set()
    seen_jf = set()
    for idx, fr in enumerate(frames):
        if not isinstance(fr, dict):
            raise QualityAnnotationError(f"quality_annotations.frames[{idx}] 必须为对象")
        if not isinstance(fr.get("name"), str) or not fr["name"].strip():
            raise QualityAnnotationError(f"quality_annotations.frames[{idx}] 缺少非空 name")
        norm_name = fr["name"].strip()
        if norm_name in seen_names:
            raise QualityAnnotationError(f"quality_annotations.frames 存在重复帧名: {norm_name!r}")
        seen_names.add(norm_name)
        jf = _norm_job_frame_key(fr.get("job"), fr.get("frame"))
        if jf is not None:
            if jf in seen_jf:
                raise QualityAnnotationError(f"quality_annotations.frames 存在重复 (job, frame): {jf!r}")
            seen_jf.add(jf)
        if not isinstance(fr.get("pass"), bool):
            raise QualityAnnotationError(f"quality_annotations.frames[{idx}].pass 必须为布尔值")
        if not isinstance(fr.get("flags"), list) or not all(isinstance(x, str) and x.strip() for x in fr["flags"]):
            raise QualityAnnotationError(f"quality_annotations.frames[{idx}].flags 必须为字符串列表")
        if fr["pass"] is True and len(fr["flags"]) > 0:
            raise QualityAnnotationError(
                f"quality_annotations.frames[{idx}] 自相矛盾: pass=True 但 flags 非空 ({fr['flags']})"
            )
        if "quality_pass" in fr:
            if not isinstance(fr["quality_pass"], bool) or fr["quality_pass"] != fr["pass"]:
                raise QualityAnnotationError(f"quality_annotations.frames[{idx}].quality_pass 必须为布尔值且与 pass 一致")
        if "quality_flags" in fr:
            qf = fr["quality_flags"]
            if (
                not isinstance(qf, list)
                or not all(isinstance(x, str) and x.strip() for x in qf)
                or sorted(qf) != sorted(fr["flags"])
            ):
                raise QualityAnnotationError(f"quality_annotations.frames[{idx}].quality_flags 必须为字符串列表且与 flags 一致")
        if not isinstance(fr.get("failed_gates"), list) or not all(isinstance(x, str) and x.strip() for x in fr["failed_gates"]):
            raise QualityAnnotationError(f"quality_annotations.frames[{idx}].failed_gates 必须为非空字符串列表")
        if fr["pass"] is True and len(fr["failed_gates"]) > 0:
            raise QualityAnnotationError(
                f"quality_annotations.frames[{idx}] 自相矛盾: pass=True 但 failed_gates 非空 ({fr['failed_gates']})"
            )
        if not isinstance(fr.get("reason_zh"), str):
            raise QualityAnnotationError(f"quality_annotations.frames[{idx}].reason_zh 必须为字符串")
        if "missing_channels" in fr:
            fmc = fr["missing_channels"]
            if not isinstance(fmc, list) or not all(isinstance(c, str) and c in STANDARD_BASELINE_CHANNEL_SET for c in fmc):
                raise QualityAnnotationError(f"quality_annotations.frames[{idx}].missing_channels 必须为基准通道名列表")
    return doc


def load_quality_annotations(path_or_doc):
    """Load and validate quality annotations from a JSON file path or in-memory dict."""
    if isinstance(path_or_doc, dict):
        return validate_quality_annotations(path_or_doc)
    p = Path(path_or_doc)
    if not p.is_file():
        raise QualityAnnotationError(f"quality_annotations 文件不存在: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise QualityAnnotationError(f"quality_annotations JSON 解析失败 ({p}): {exc}") from exc
    return validate_quality_annotations(raw)


def write_quality_annotations(out_path, annotations):
    """Atomically write validated quality_annotations JSON to disk."""
    validated = validate_quality_annotations(annotations)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(validated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return p


_AMBIGUOUS_SENTINEL = object()


def _build_annotation_lookup(annotations):
    """Build deterministic tiered lookup tables:
    1) exact job:frame, 2) exact full name, 3) unambiguous basename / short 8-char alias.

    Eliminates hash-seed nondeterminism, handles nested <version>/<frame> vs plain <frame>
    matching when basenames are globally unique, and rejects ambiguous collisions.
    """
    by_jf = {}
    by_name = {}
    by_basename = {}
    by_short = {}
    for fr in annotations["frames"]:
        jf = _norm_job_frame_key(fr.get("job"), fr.get("frame"))
        if jf is not None:
            by_jf[jf] = _AMBIGUOUS_SENTINEL if jf in by_jf else fr
        nm = str(fr.get("name") or "").strip()
        if nm:
            by_name[nm] = _AMBIGUOUS_SENTINEL if nm in by_name else fr
            base_nm = nm.rsplit("/", 1)[-1]
            by_basename[base_nm] = _AMBIGUOUS_SENTINEL if base_nm in by_basename else fr
        sa = _short_job_frame_alias(fr.get("job"), fr.get("frame"))
        if sa is not None:
            by_short[sa] = _AMBIGUOUS_SENTINEL if sa in by_short else fr
    return {"by_jf": by_jf, "by_name": by_name, "by_basename": by_basename, "by_short": by_short}


def _frame_identity_conflicts(ann, *, job=None, frame=None):
    """Return True if candidate annotation carries a non-empty job/frame that contradicts the query."""
    q_job = job.strip() if isinstance(job, str) and job.strip() else None
    a_job = ann.get("job").strip() if isinstance(ann.get("job"), str) and ann["job"].strip() else None
    if q_job is not None and a_job is not None and q_job != a_job:
        return True
    q_fr = str(frame).strip() if frame is not None and not isinstance(frame, bool) else None
    a_fr = str(ann.get("frame")).strip() if ann.get("frame") is not None and not isinstance(ann.get("frame"), bool) else None
    if q_fr is not None and a_fr is not None and q_fr != a_fr:
        return True
    return False


def _frame_name_from_manifest_entry(entry, idx=0):
    if isinstance(entry.get("name"), str) and entry["name"].strip():
        return entry["name"].strip()
    if entry.get("job") and entry.get("frame") is not None:
        return f"{str(entry['job'])[:8]}-{entry['frame']}"
    return f"frame_{idx + 1:04d}"


def lookup_frame_annotation(annotations, *, name=None, job=None, frame=None, _lookup=None, strict=False):
    """Deterministic priority lookup: exact job:frame -> exact name -> unambiguous short alias.

    Rejects contradictory job/frame pairs and ambiguous aliases (raising QualityAnnotationError
    when ``strict=True``).
    """
    lookup = _lookup if _lookup is not None else _build_annotation_lookup(annotations)
    by_jf = lookup["by_jf"]
    by_name = lookup["by_name"]
    by_basename = lookup["by_basename"]
    by_short = lookup["by_short"]

    # Tier 1: exact full job:frame
    jf = _norm_job_frame_key(job, frame)
    if jf is not None and jf in by_jf:
        cand = by_jf[jf]
        if cand is _AMBIGUOUS_SENTINEL:
            if strict:
                raise QualityAnnotationError(f"帧 {jf!r} 命中多个歧义标注条目")
            return None
        return cand

    # Tier 2: exact name (or rel_path)
    nm = name.strip() if isinstance(name, str) and name.strip() else None
    if nm is not None and nm in by_name:
        cand = by_name[nm]
        if cand is _AMBIGUOUS_SENTINEL:
            if strict:
                raise QualityAnnotationError(f"帧名 {nm!r} 命中多个歧义标注条目")
            return None
        if _frame_identity_conflicts(cand, job=job, frame=frame):
            if strict:
                raise QualityAnnotationError(
                    f"帧 {nm!r} (job={job!r}, frame={frame!r}) 与标注条目 "
                    f"(job={cand.get('job')!r}, frame={cand.get('frame')!r}) 存在 job/frame 冲突"
                )
            return None
        return cand

    # Tier 3a: globally unique basename match across both nested and flat names
    if nm is not None:
        base_nm = nm.rsplit("/", 1)[-1]
        if base_nm in by_basename:
            cand = by_basename[base_nm]
            if cand is _AMBIGUOUS_SENTINEL:
                if strict:
                    raise QualityAnnotationError(f"帧基名 {base_nm!r} 存在多条目歧义，拒绝模糊归属")
                return None
            if _frame_identity_conflicts(cand, job=job, frame=frame):
                if strict:
                    raise QualityAnnotationError(
                        f"帧基名 {base_nm!r} (job={job!r}, frame={frame!r}) 与标注条目 "
                        f"(job={cand.get('job')!r}, frame={cand.get('frame')!r}) 存在 job/frame 冲突"
                    )
                return None
            return cand

    # Tier 3b: unambiguous short 8-char job alias (only when not conflicting with query job/frame)
    for alias in (_short_job_frame_alias(job, frame), nm):
        if alias is None or alias not in by_short:
            continue
        cand = by_short[alias]
        if cand is _AMBIGUOUS_SENTINEL:
            if strict:
                raise QualityAnnotationError(f"帧别名 {alias!r} 存在多条目歧义，拒绝模糊归属")
            return None
        if _frame_identity_conflicts(cand, job=job, frame=frame):
            if strict:
                raise QualityAnnotationError(
                    f"帧别名 {alias!r} (job={job!r}, frame={frame!r}) 与标注条目 "
                    f"(job={cand.get('job')!r}, frame={cand.get('frame')!r}) 存在 job/frame 冲突"
                )
            return None
        return cand
    return None


def _strip_channel_baseline_from_reason(reason_text):
    parts = [p.strip() for p in str(reason_text or "").split("；") if p.strip()]
    lbl = label_zh_for_tag("missing_channel_unexplained")
    kept = [p for p in parts if not p.startswith("CHANNEL_BASELINE：") and p != lbl]
    return "；".join(kept)


def _strip_resolved_channel_baseline_fields(target, *, is_frame_ann=False):
    """Strip stale derived CHANNEL_BASELINE / missing_channel_unexplained markers from a frame record."""
    if is_frame_ann:
        flags = [f for f in (target.get("flags") or []) if f != "missing_channel_unexplained"]
        gates = [g for g in (target.get("failed_gates") or []) if g != "CHANNEL_BASELINE"]
        reason = _strip_channel_baseline_from_reason(target.get("reason_zh", ""))
        had_only_cb = (
            "missing_channel_unexplained" in (target.get("flags") or [])
            and not flags
            and not gates
            and not reason
        )
        out = dict(target)
        out["flags"] = flags
        out["failed_gates"] = gates
        out["reason_zh"] = reason
        if had_only_cb:
            out["pass"] = True
        if "quality_flags" in out:
            out["quality_flags"] = list(flags)
        if "quality_pass" in out:
            out["quality_pass"] = out["pass"]
        return out

    prev_flags = [str(x).strip() for x in (target.get("quality_flags") or []) if isinstance(x, str) and x.strip()]
    if "missing_channel_unexplained" not in prev_flags and "CHANNEL_BASELINE" not in (target.get("quality_failed_gates") or []):
        return
    flags = [f for f in prev_flags if f != "missing_channel_unexplained"]
    gates = [str(g).strip() for g in (target.get("quality_failed_gates") or []) if isinstance(g, str) and g.strip() and g.strip() != "CHANNEL_BASELINE"]
    reason = _strip_channel_baseline_from_reason(target.get("quality_reason_zh", ""))
    target["quality_flags"] = flags
    target["quality_failed_gates"] = gates
    target["quality_reason_zh"] = reason
    if not flags and not gates and not reason:
        target["quality_pass"] = True


def _merge_frame_quality_fields(target, ann):
    """Idempotent union-merge of per-frame quality annotation into ``target`` dict without dropping pre-existing flags/reasons."""
    prev_pass = target.get("quality_pass", True) if isinstance(target.get("quality_pass"), bool) else True
    prev_flags = [str(x).strip() for x in (target.get("quality_flags") or []) if isinstance(x, str) and x.strip()]
    prev_gates = [str(x).strip() for x in (target.get("quality_failed_gates") or []) if isinstance(x, str) and x.strip()]
    prev_reason = str(target.get("quality_reason_zh") or "").strip()

    merged_flags = sorted(set(prev_flags) | set(ann["flags"]))
    merged_gates = sorted(set(prev_gates) | set(ann["failed_gates"]))
    merged_pass = bool(prev_pass) and bool(ann["pass"]) and (len(merged_flags) == 0)
    ann_reason = str(ann["reason_zh"]).strip()
    if prev_reason and ann_reason:
        merged_reason = prev_reason if ann_reason in prev_reason else f"{prev_reason}；{ann_reason}"
    else:
        merged_reason = prev_reason or ann_reason

    target["quality_pass"] = merged_pass
    target["quality_flags"] = merged_flags
    target["quality_failed_gates"] = merged_gates
    target["quality_reason_zh"] = merged_reason
    return merged_pass


def apply_annotations_to_frame_meta(meta, frame_name, annotations, *, _lookup=None, strip_channel_baseline=False, strict=False):
    """Non-destructively union-merge per-frame quality tags onto a single frame.json dict (returns updated copy)."""
    validated = validate_quality_annotations(annotations)
    out = dict(meta)
    if strip_channel_baseline:
        _strip_resolved_channel_baseline_fields(out, is_frame_ann=False)
    ann = lookup_frame_annotation(
        validated,
        name=frame_name,
        job=meta.get("job"),
        frame=meta.get("frame"),
        _lookup=_lookup,
        strict=strict,
    )
    if ann is not None:
        if strip_channel_baseline:
            ann = _strip_resolved_channel_baseline_fields(ann, is_frame_ann=True)
        _merge_frame_quality_fields(out, ann)
    return out, (ann is not None)


def _rebuild_summary_after_reconcile(
    *,
    total_frames,
    flagged_frames,
    verdict,
    failed_gates,
    incomplete_gates,
    pending_vlm_gates,
    all_frame_flags,
    dataset_level_tags,
    missing_channels,
    unexplained_ch,
    passed,
):
    if passed:
        if missing_channels:
            return (
                f"全部门禁通过（共 {total_frames} 帧，0 帧带缺陷标签；"
                f"缺失基准通道已说明：{'、'.join(missing_channels.keys())}）"
            )
        return f"全部门禁通过（共 {total_frames} 帧，0 帧带缺陷标签）"
    parts = []
    seen = set()
    for tag, cnt in sorted(all_frame_flags.items(), key=lambda kv: (-kv[1], kv[0])):
        seen.add(tag)
        if tag == "missing_channel_unexplained" and unexplained_ch:
            parts.append(f"缺少基准 8 通道且未写明技术原因（{'、'.join(unexplained_ch)}；局部缺失 {cnt} 帧）")
        else:
            parts.append(f"{label_zh_for_tag(tag)}（{cnt} 帧）")
    for tag in sorted(dataset_level_tags):
        if tag in seen:
            continue
        seen.add(tag)
        if tag == "missing_channel_unexplained" and unexplained_ch:
            parts.append(f"缺少基准 8 通道且未写明技术原因（{'、'.join(unexplained_ch)}）")
        else:
            parts.append(label_zh_for_tag(tag))
    if not parts:
        if pending_vlm_gates:
            parts.append(f"视觉审图待完成（{', '.join(pending_vlm_gates)}）")
        elif incomplete_gates:
            parts.append(f"门禁证据不完整（{', '.join(incomplete_gates)}）")
        elif failed_gates:
            parts.append(f"门禁未通过（{', '.join(failed_gates)}）")
        else:
            parts.append(f"审计结论 {verdict}")
    if verdict == "PASS" and unexplained_ch and flagged_frames == 0:
        prefix = f"需补充缺失通道原因（共 {total_frames} 帧，0 帧带缺陷标签；保留完整连续帧未剔除）："
    elif verdict == "FAIL" or flagged_frames > 0:
        prefix = f"不通过（共 {total_frames} 帧，{flagged_frames} 帧带缺陷标签；保留完整连续帧未剔除）："
    else:
        prefix = f"{verdict}（共 {total_frames} 帧，{flagged_frames} 帧带缺陷标签；保留完整连续帧未剔除）："
    return prefix + "、".join(parts)


def _resolve_one_to_one_annotations(target_specs, validated_annotations, *, strict_match=False):
    """Resolve annotations for all target rows ``[(name, job, frame), ...]`` via strict priority-tiered
    one-to-one claiming (completely order-independent across target row permutations).

    Priority tiers:
      1. Exact unique ``job:frame``
      2. Exact unique ``name``
      3. Globally unique ``basename``
      4. Unambiguous 8-char short job alias

    Once a higher tier claims an annotation, lower-tier fallback aliases cannot steal or cancel it
    (so a weak short alias on another row never cancels a unique exact ``job:frame`` match).
    Equal-priority ambiguities within the same tier are rejected (raising ``QualityAnnotationError``
    when ``strict_match=True``, or leaving tied rows unmatched in permissive mode).
    """
    base_lookup = _build_annotation_lookup(validated_annotations)
    jf_counts = {}
    name_counts = {}
    base_counts = {}
    short_counts = {}
    norm_specs = []
    for nm, job, frame in target_specs:
        jf = _norm_job_frame_key(job, frame)
        if jf is not None:
            jf_counts[jf] = jf_counts.get(jf, 0) + 1
        nm_s = nm.strip() if isinstance(nm, str) and nm.strip() else None
        bn = nm_s.rsplit("/", 1)[-1] if nm_s is not None else None
        if nm_s is not None:
            name_counts[nm_s] = name_counts.get(nm_s, 0) + 1
            base_counts[bn] = base_counts.get(bn, 0) + 1
        sa = _short_job_frame_alias(job, frame)
        if sa is not None:
            short_counts[sa] = short_counts.get(sa, 0) + 1
        norm_specs.append((nm_s, bn, jf, sa, job, frame))

    def _mask_target_collisions(table, counts):
        out = dict(table)
        for key, cnt in counts.items():
            if cnt > 1 and key in out:
                out[key] = _AMBIGUOUS_SENTINEL
        return out

    tables = {
        "by_jf": _mask_target_collisions(base_lookup["by_jf"], jf_counts),
        "by_name": _mask_target_collisions(base_lookup["by_name"], name_counts),
        "by_basename": _mask_target_collisions(base_lookup["by_basename"], base_counts),
        "by_short": _mask_target_collisions(base_lookup["by_short"], short_counts),
    }

    n = len(norm_specs)
    resolved = [None] * n
    blocked = [False] * n
    claimed_ann_ids = set()

    tier_defs = (
        ("by_jf", "帧", lambda sp: (sp[2],)),
        ("by_name", "帧名", lambda sp: (sp[0],)),
        ("by_basename", "帧基名", lambda sp: (sp[1],)),
        ("by_short", "帧别名", lambda sp: (sp[3], sp[0])),
    )

    for table_name, label_zh, key_fn in tier_defs:
        table = tables[table_name]
        tier_proposals = {}
        for idx, sp in enumerate(norm_specs):
            if resolved[idx] is not None or blocked[idx]:
                continue
            _, _, _, _, job, frame = sp
            seen_keys = []
            for k in key_fn(sp):
                if k is not None and k not in seen_keys:
                    seen_keys.append(k)
            for k in seen_keys:
                if k not in table:
                    continue
                cand = table[k]
                if cand is _AMBIGUOUS_SENTINEL:
                    blocked[idx] = True
                    if strict_match:
                        raise QualityAnnotationError(f"{label_zh} {k!r} 存在多条目歧义，拒绝模糊归属")
                    break
                if _frame_identity_conflicts(cand, job=job, frame=frame):
                    blocked[idx] = True
                    if strict_match:
                        raise QualityAnnotationError(
                            f"{label_zh} {k!r} (job={job!r}, frame={frame!r}) 与标注条目 "
                            f"(job={cand.get('job')!r}, frame={cand.get('frame')!r}) 存在 job/frame 冲突"
                        )
                    break
                if id(cand) in claimed_ann_ids:
                    # Already claimed by a strictly higher-priority tier; do NOT disturb higher-tier owner!
                    continue
                tier_proposals.setdefault(id(cand), []).append((idx, cand))
                break

        for ann_id, claimants in tier_proposals.items():
            if len(claimants) == 1:
                winner_idx, cand = claimants[0]
                resolved[winner_idx] = cand
                claimed_ann_ids.add(ann_id)
            else:
                ann_name = claimants[0][1].get("name")
                if strict_match:
                    raise QualityAnnotationError(
                        f"标注条目 {ann_name!r} 在同优先级命中 {len(claimants)} 个目标帧，拒绝一对多串标"
                    )
                for tied_idx, _ in claimants:
                    blocked[tied_idx] = True

    if strict_match:
        for idx, ann in enumerate(resolved):
            if ann is None:
                nm_disp = norm_specs[idx][0] or norm_specs[idx][2] or f"index={idx}"
                raise QualityAnnotationError(f"目标帧 {nm_disp!r} 在 quality_annotations 中无唯一对应标注")
    return resolved


def reconcile_frame_annotations(
    frame_items,
    annotations=None,
    *,
    dataset_id="dataset",
    missing_channel_reasons=None,
    require_missing_channel_reasons=False,
    strict_match=False,
):
    """Unified non-destructive merge & reconciliation over an ordered sequence of ``(name, frame_meta)`` pairs.

    Used by ``export_compact.py`` so every exported ``frame.json`` and the dataset-level
    ``quality_annotations.json`` sidecar are guaranteed 100% consistent (including pre-existing
    ``manual_excluded`` tags, partial-frame channel dropouts, and newly explained missing channels).
    Returns ``(updated_metas, rebuilt_annotations_doc, stats)``.
    """
    validated = validate_quality_annotations(annotations) if annotations is not None else None

    merged_reasons = {}
    if validated is not None and validated["dataset"].get("missing_channels"):
        merged_reasons.update(
            {k: v for k, v in validate_missing_channel_reasons(validated["dataset"]["missing_channels"], allow_empty=True).items() if v}
        )
    if missing_channel_reasons is not None:
        merged_reasons.update(
            {k: v for k, v in load_missing_channel_reasons(missing_channel_reasons).items() if v}
        )

    cov_inputs = [
        {"name": name, "rel_path": name, "meta": meta, "job": meta.get("job"), "frame": meta.get("frame")}
        for name, meta in frame_items
    ]
    uids = assign_unique_frame_uids(cov_inputs)
    for item, uid in zip(cov_inputs, uids):
        item["_uid"] = uid
    channel_cov = evaluate_channel_coverage(cov_inputs, missing_channel_reasons=merged_reasons)
    unexplained_ch = channel_cov["unexplained_missing_channels"]
    if require_missing_channel_reasons and unexplained_ch:
        raise QualityAnnotationError(
            f"缺少标准 8 通道且未写明技术原因: {', '.join(unexplained_ch)}（请通过 missing_channels 补齐中文原因）"
        )

    resolved_anns = (
        _resolve_one_to_one_annotations(
            [(fname, meta.get("job"), meta.get("frame")) for fname, meta in frame_items],
            validated,
            strict_match=strict_match,
        )
        if validated is not None
        else [None] * len(frame_items)
    )
    partial_bad_indices = {
        fi for ch in unexplained_ch for fi in channel_cov["partial_missing_indices"].get(ch, [])
    }
    frame_partial_missing = {}
    for ch, idxs_ch in channel_cov["partial_missing_indices"].items():
        for fi in idxs_ch:
            frame_partial_missing.setdefault(fi, []).append(ch)

    updated_metas = []
    frames_out = []
    matched = 0
    flagged = 0
    frame_flag_counts = {}
    all_frame_flags = set()
    all_frame_gates = set()

    for idx, (fname, meta) in enumerate(frame_items):
        out_meta = copy.deepcopy(meta)
        # Always strip stale derived CHANNEL_BASELINE markers first; re-apply below iff still unexplained!
        _strip_resolved_channel_baseline_fields(out_meta, is_frame_ann=False)
        ann = resolved_anns[idx]
        if ann is not None:
            matched += 1
            ann_clean = _strip_resolved_channel_baseline_fields(ann, is_frame_ann=True)
            _merge_frame_quality_fields(out_meta, ann_clean)
        if idx in partial_bad_indices:
            _merge_frame_quality_fields(out_meta, {
                "pass": False,
                "flags": ["missing_channel_unexplained"],
                "failed_gates": ["CHANNEL_BASELINE"],
                "reason_zh": f"CHANNEL_BASELINE：{label_zh_for_tag('missing_channel_unexplained')}",
            })
        elif validated is None and "quality_pass" not in out_meta:
            out_meta["quality_pass"] = True
            out_meta.setdefault("quality_flags", [])
            out_meta.setdefault("quality_failed_gates", [])
            out_meta.setdefault("quality_reason_zh", "")

        f_flags = sorted({str(x).strip() for x in (out_meta.get("quality_flags") or []) if isinstance(x, str) and x.strip()})
        f_gates = sorted({str(x).strip() for x in (out_meta.get("quality_failed_gates") or []) if isinstance(x, str) and x.strip()})
        f_reason = str(out_meta.get("quality_reason_zh") or "").strip()
        f_pass = (out_meta.get("quality_pass") if isinstance(out_meta.get("quality_pass"), bool) else True) and (len(f_flags) == 0)
        out_meta["quality_pass"] = f_pass
        out_meta["quality_flags"] = f_flags
        out_meta["quality_failed_gates"] = f_gates
        out_meta["quality_reason_zh"] = f_reason
        if not f_pass:
            flagged += 1
            for fl in f_flags:
                frame_flag_counts[fl] = frame_flag_counts.get(fl, 0) + 1
                all_frame_flags.add(fl)
            all_frame_gates.update(f_gates)

        updated_metas.append(out_meta)
        job_v = out_meta.get("job")
        fnum_v = out_meta.get("frame")
        seg_v = out_meta.get("segment")
        fr_rec_out = {
            "index": idx,
            "name": uids[idx],
            "job": str(job_v) if job_v is not None else None,
            "frame": int(fnum_v) if isinstance(fnum_v, int) and not isinstance(fnum_v, bool) else fnum_v,
            "segment": str(seg_v) if seg_v is not None else None,
            "pass": f_pass,
            "flags": f_flags,
            "quality_pass": f_pass,
            "quality_flags": list(f_flags),
            "failed_gates": f_gates,
            "reason_zh": f_reason,
        }
        if idx in frame_partial_missing:
            fr_rec_out["missing_channels"] = sorted(frame_partial_missing[idx])
        frames_out.append(fr_rec_out)

    base_ds = validated["dataset"] if validated is not None else {}
    failed_gates = [g for g in (base_ds.get("failed_gates") or []) if g != "CHANNEL_BASELINE"]
    if unexplained_ch and "CHANNEL_BASELINE" in (base_ds.get("failed_gates") or []):
        failed_gates.append("CHANNEL_BASELINE")
    failed_gates = sorted(set(failed_gates) | all_frame_gates)
    incomplete_gates = sorted(set(base_ds.get("incomplete_gates") or []))
    pending_vlm_gates = sorted(set(base_ds.get("pending_vlm_gates") or []))
    ds_level_tags = set(base_ds.get("dataset_level_tags") or [])
    if unexplained_ch:
        ds_level_tags.add("missing_channel_unexplained")
    else:
        ds_level_tags.discard("missing_channel_unexplained")
    all_tags = sorted(all_frame_flags | ds_level_tags)

    had_non_cb_gate_fail = any(g != "CHANNEL_BASELINE" for g in failed_gates)
    if had_non_cb_gate_fail or flagged > 0:
        verdict = "FAIL"
    elif incomplete_gates:
        verdict = "INCOMPLETE"
    elif pending_vlm_gates:
        verdict = "PENDING_VLM"
    else:
        verdict = "PASS"
    ds_passed = (verdict == "PASS") and (not unexplained_ch) and (not all_tags) and (flagged == 0)
    summary_zh = _rebuild_summary_after_reconcile(
        total_frames=len(frames_out),
        flagged_frames=flagged,
        verdict=verdict,
        failed_gates=failed_gates,
        incomplete_gates=incomplete_gates,
        pending_vlm_gates=pending_vlm_gates,
        all_frame_flags=frame_flag_counts,
        dataset_level_tags=ds_level_tags,
        missing_channels=channel_cov["missing_channels"],
        unexplained_ch=unexplained_ch,
        passed=ds_passed,
    )
    meta_cov = evaluate_metadata_completeness(
        [{"_uid": uids[idx], "meta": meta} for idx, (_fname, meta) in enumerate(frame_items)]
    )
    rebuilt = {
        "schema": QUALITY_ANNOTATIONS_SCHEMA,
        "policy": (validated.get("policy") if validated else None) or POLICY_ANNOTATE_NO_DROP,
        "dataset_id": str((validated.get("dataset_id") if validated else None) or dataset_id),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": {
            "passed": ds_passed,
            "verdict": verdict,
            "failed_gates": failed_gates,
            "incomplete_gates": incomplete_gates,
            "pending_vlm_gates": pending_vlm_gates,
            "tags": all_tags,
            "dataset_level_tags": sorted(ds_level_tags),
            "baseline_channels": channel_cov["baseline_channels"],
            "present_channels": channel_cov["present_channels"],
            "missing_channels": channel_cov["missing_channels"],
            "unexplained_missing_channels": unexplained_ch,
            "missing_engine_time_frames": meta_cov["missing_engine_time_frames"],
            "missing_camera_pos_frames": meta_cov["missing_camera_pos_frames"],
            "total_frames": len(frames_out),
            "passed_frames": len(frames_out) - flagged,
            "flagged_frames": flagged,
            "summary_zh": summary_zh,
        },
        "frames": frames_out,
    }
    stats = {
        "total_frames": len(frames_out),
        "matched_frames": matched,
        "flagged_frames": flagged,
        "missing_channels": channel_cov["missing_channels"],
        "unexplained_missing_channels": unexplained_ch,
        "missing_engine_time_frames": meta_cov["missing_engine_time_frames"],
        "missing_camera_pos_frames": meta_cov["missing_camera_pos_frames"],
    }
    return updated_metas, rebuilt, stats


def apply_annotations_to_manifest(
    manifest_doc,
    annotations,
    *,
    missing_channel_reasons=None,
    require_missing_channel_reasons=False,
    strict_match=False,
    inplace=False,
):
    """Non-destructively merge dataset-level + per-frame quality annotations into a dataset-manifest.json dict.

    Never drops or reorders frames; also evaluates 8-channel baseline coverage, strips resolved
    ``CHANNEL_BASELINE``/``missing_channel_unexplained`` markers once valid reasons are supplied,
    writes top-level ``missing_channels``, and flags any remaining unexplained baseline channel
    absences with ``missing_channel_unexplained``. Returns ``(updated_doc, stats)``.
    """
    validated = validate_quality_annotations(annotations)
    doc = manifest_doc if inplace else copy.deepcopy(manifest_doc)
    frames = doc.get("frames")
    if not isinstance(frames, list):
        raise QualityAnnotationError("manifest 缺少 frames 列表")

    # Merge missing_channels reasons in priority order: manifest < annotations < explicit override
    merged_reasons = {}
    if "missing_channels" in doc and doc["missing_channels"] is not None:
        merged_reasons.update(
            {k: v for k, v in validate_missing_channel_reasons(doc["missing_channels"], allow_empty=True).items() if v}
        )
    if "missing_channels" in validated["dataset"] and validated["dataset"]["missing_channels"] is not None:
        merged_reasons.update(
            {k: v for k, v in validate_missing_channel_reasons(validated["dataset"]["missing_channels"], allow_empty=True).items() if v}
        )
    if missing_channel_reasons is not None:
        merged_reasons.update(
            {k: v for k, v in load_missing_channel_reasons(missing_channel_reasons).items() if v}
        )

    channel_cov = evaluate_channel_coverage(
        frames,
        missing_channel_reasons=merged_reasons,
        declared_channels=list((doc.get("channels") or {}).keys()) if isinstance(doc.get("channels"), dict) else None,
    )
    unexplained_ch = channel_cov["unexplained_missing_channels"]
    if require_missing_channel_reasons and unexplained_ch:
        raise QualityAnnotationError(
            f"缺少标准 8 通道且未写明技术原因: {', '.join(unexplained_ch)}（请通过 missing_channels 补齐中文原因）"
        )

    dict_indices = [idx for idx, entry in enumerate(frames) if isinstance(entry, dict)]
    target_specs = [
        (_frame_name_from_manifest_entry(frames[idx], idx), frames[idx].get("job"), frames[idx].get("frame"))
        for idx in dict_indices
    ]
    resolved_list = _resolve_one_to_one_annotations(target_specs, validated, strict_match=strict_match)
    resolved_by_idx = dict(zip(dict_indices, resolved_list))

    partial_bad_indices = {
        fi for ch in unexplained_ch for fi in channel_cov["partial_missing_indices"].get(ch, [])
    }
    matched = 0
    flagged = 0
    unmatched_names = []

    for idx, entry in enumerate(frames):
        if not isinstance(entry, dict):
            continue
        # Strip stale derived CHANNEL_BASELINE markers first; re-apply below iff still unexplained!
        _strip_resolved_channel_baseline_fields(entry, is_frame_ann=False)
        fname = _frame_name_from_manifest_entry(entry, idx)
        ann = resolved_by_idx.get(idx)
        if ann is None:
            unmatched_names.append(fname)
        else:
            matched += 1
            ann_clean = _strip_resolved_channel_baseline_fields(ann, is_frame_ann=True)
            merged_pass = _merge_frame_quality_fields(entry, ann_clean)
            if not merged_pass:
                flagged += 1
        if idx in partial_bad_indices:
            _merge_frame_quality_fields(entry, {
                "pass": False,
                "flags": ["missing_channel_unexplained"],
                "failed_gates": ["CHANNEL_BASELINE"],
                "reason_zh": f"CHANNEL_BASELINE：{label_zh_for_tag('missing_channel_unexplained')}",
            })
        # Always write explicit normalized per-frame quality_pass/quality_flags even when flagged_frames == 0
        e_flags = sorted({str(x).strip() for x in (entry.get("quality_flags") or []) if isinstance(x, str) and x.strip()})
        e_gates = sorted({str(x).strip() for x in (entry.get("quality_failed_gates") or []) if isinstance(x, str) and x.strip()})
        e_reason = str(entry.get("quality_reason_zh") or "").strip()
        e_pass = (entry.get("quality_pass") if isinstance(entry.get("quality_pass"), bool) else True) and (len(e_flags) == 0)
        entry["quality_pass"] = e_pass
        entry["quality_flags"] = e_flags
        entry["quality_failed_gates"] = e_gates
        entry["quality_reason_zh"] = e_reason

    meta_cov = evaluate_metadata_completeness(frames)

    # Recompute exact frame-level tallies across all manifest frames (including pre-flagged frames)
    frame_flag_counts = {}
    all_frame_flags = set()
    all_frame_gates = set()
    total_flagged = 0
    for entry in frames:
        if isinstance(entry, dict) and entry.get("quality_pass") is False:
            total_flagged += 1
            for fl in (entry.get("quality_flags") or []):
                if isinstance(fl, str) and fl.strip():
                    s = fl.strip()
                    frame_flag_counts[s] = frame_flag_counts.get(s, 0) + 1
                    all_frame_flags.add(s)
            for fg in (entry.get("quality_failed_gates") or []):
                if isinstance(fg, str) and fg.strip():
                    all_frame_gates.add(fg.strip())

    ds_meta = dict(validated["dataset"])
    failed_gates = [g for g in (ds_meta.get("failed_gates") or []) if g != "CHANNEL_BASELINE"]
    if unexplained_ch and "CHANNEL_BASELINE" in (ds_meta.get("failed_gates") or []):
        failed_gates.append("CHANNEL_BASELINE")
    failed_gates = sorted(set(failed_gates) | all_frame_gates)
    incomplete_gates = sorted(set(ds_meta.get("incomplete_gates") or []))
    pending_vlm_gates = sorted(set(ds_meta.get("pending_vlm_gates") or []))

    ds_level_tags = set(ds_meta.get("dataset_level_tags") or [])
    if unexplained_ch:
        ds_level_tags.add("missing_channel_unexplained")
    else:
        ds_level_tags.discard("missing_channel_unexplained")

    # Preserve non-channel-baseline dataset-level tags while rebuilding frame-level tags from merged frames
    combined_tags = sorted(all_frame_flags | ds_level_tags)
    had_non_cb_gate_failures = any(g != "CHANNEL_BASELINE" for g in failed_gates) or bool(incomplete_gates) or bool(pending_vlm_gates)
    if any(g != "CHANNEL_BASELINE" for g in failed_gates) or total_flagged > 0:
        final_verdict = "FAIL"
    elif incomplete_gates:
        final_verdict = "INCOMPLETE"
    elif pending_vlm_gates:
        final_verdict = "PENDING_VLM"
    else:
        final_verdict = "PASS"
    combined_passed = (not had_non_cb_gate_failures) and (total_flagged == 0) and (not unexplained_ch) and (not combined_tags)

    ds_meta["failed_gates"] = failed_gates
    ds_meta["incomplete_gates"] = incomplete_gates
    ds_meta["pending_vlm_gates"] = pending_vlm_gates
    ds_meta["tags"] = combined_tags
    ds_meta["dataset_level_tags"] = sorted(ds_level_tags)
    ds_meta["baseline_channels"] = channel_cov["baseline_channels"]
    ds_meta["present_channels"] = channel_cov["present_channels"]
    ds_meta["missing_channels"] = channel_cov["missing_channels"]
    ds_meta["unexplained_missing_channels"] = unexplained_ch
    ds_meta["missing_engine_time_frames"] = meta_cov["missing_engine_time_frames"]
    ds_meta["missing_camera_pos_frames"] = meta_cov["missing_camera_pos_frames"]
    ds_meta["verdict"] = final_verdict
    ds_meta["passed"] = combined_passed
    ds_meta["total_frames"] = len(frames)
    ds_meta["flagged_frames"] = total_flagged
    ds_meta["passed_frames"] = len(frames) - total_flagged
    ds_meta["summary_zh"] = _rebuild_summary_after_reconcile(
        total_frames=len(frames),
        flagged_frames=total_flagged,
        verdict=final_verdict,
        failed_gates=failed_gates,
        incomplete_gates=incomplete_gates,
        pending_vlm_gates=pending_vlm_gates,
        all_frame_flags=frame_flag_counts,
        dataset_level_tags=ds_level_tags,
        missing_channels=channel_cov["missing_channels"],
        unexplained_ch=unexplained_ch,
        passed=combined_passed,
    )

    doc["missing_channels"] = channel_cov["missing_channels"]
    doc["quality_annotations"] = {
        "schema": QUALITY_ANNOTATIONS_SCHEMA,
        "policy": validated.get("policy") or POLICY_ANNOTATE_NO_DROP,
        "generated_at": validated.get("generated_at"),
        **ds_meta,
        "matched_frames": matched,
        "manifest_total_frames": len(frames),
    }
    stats = {
        "total_frames": len(frames),
        "matched_frames": matched,
        "flagged_frames": total_flagged,
        "unmatched_frames": len(unmatched_names),
        "unmatched_sample": unmatched_names[:10],
        "missing_channels": channel_cov["missing_channels"],
        "unexplained_missing_channels": unexplained_ch,
        "missing_engine_time_frames": meta_cov["missing_engine_time_frames"],
        "missing_camera_pos_frames": meta_cov["missing_camera_pos_frames"],
    }
    return doc, stats


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Inspect or non-destructively merge hgamey/quality-annotations@1 JSON into dataset-manifest.json."
    )
    ap.add_argument("--annotations", type=Path, required=True, help="Path to quality_annotations JSON or adversarial_audit JSON report.")
    ap.add_argument("--merge-manifest", type=Path, default=None, help="Existing dataset-manifest.json to merge annotations into (no frames dropped).")
    ap.add_argument("--missing-channel-reasons", default=None, help="JSON file path or inline JSON dict mapping missing standard 8-baseline channels to concise Chinese technical reasons.")
    ap.add_argument("--require-missing-channel-reasons", action="store_true", help="Fail (exit 2) if any missing standard baseline channel lacks a non-empty explanation.")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON path (merged manifest when --merge-manifest is set, else extracted annotations).")
    ap.add_argument("--strict-match", action="store_true", help="Fail if any manifest frame has no matching frame annotation.")
    a = ap.parse_args(argv)

    try:
        ann = load_quality_annotations(a.annotations)
        if a.merge_manifest is not None:
            if not a.merge_manifest.is_file():
                raise QualityAnnotationError(f"manifest 文件不存在: {a.merge_manifest}")
            manifest_doc = json.loads(a.merge_manifest.read_text(encoding="utf-8"))
            merged, stats = apply_annotations_to_manifest(
                manifest_doc,
                ann,
                missing_channel_reasons=a.missing_channel_reasons,
                require_missing_channel_reasons=a.require_missing_channel_reasons,
                strict_match=a.strict_match,
            )
            out_p = a.out or a.merge_manifest
            out_p.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_p.with_name(f".{out_p.name}.tmp.{os.getpid()}")
            tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, out_p)
            print(
                f"[quality_annotations] merged into {out_p}: frames={stats['total_frames']} "
                f"matched={stats['matched_frames']} flagged={stats['flagged_frames']} "
                f"missing_channels={len(stats['missing_channels'])} "
                f"unexplained={len(stats['unexplained_missing_channels'])} "
                f"passed={merged['quality_annotations']['passed']}"
            )
            return 0
        if a.missing_channel_reasons is not None:
            override_mc = load_missing_channel_reasons(a.missing_channel_reasons)
            cur_mc = validate_missing_channel_reasons(ann["dataset"].get("missing_channels"), allow_empty=True)
            for ch in list(cur_mc):
                if ch in override_mc and override_mc[ch]:
                    cur_mc[ch] = override_mc[ch]
            unexplained = [ch for ch, r in cur_mc.items() if not r]
            ann["dataset"]["missing_channels"] = cur_mc
            ann["dataset"]["unexplained_missing_channels"] = unexplained
            # Reconcile frame-level CHANNEL_BASELINE flags accurately using per-frame missing_channels provenance
            unexplained_set = set(unexplained)
            frame_flag_counts = {}
            all_frame_flags = set()
            all_frame_gates = set()
            flagged_cnt = 0
            new_frames = []
            for fr in ann["frames"]:
                has_cb_flag = "missing_channel_unexplained" in (fr.get("flags") or [])
                if not unexplained_set:
                    fr_out = _strip_resolved_channel_baseline_fields(fr, is_frame_ann=True)
                elif has_cb_flag:
                    fmc = fr.get("missing_channels")
                    if isinstance(fmc, list):
                        if set(fmc) & unexplained_set:
                            fr_out = dict(fr)
                        else:
                            fr_out = _strip_resolved_channel_baseline_fields(fr, is_frame_ann=True)
                    else:
                        raise QualityAnnotationError(
                            f"帧 {fr.get('name')!r} 缺少逐帧 missing_channels 来源记录，无法在仅补齐部分缺失通道原因时精确归属；"
                            "请使用 --merge-manifest 或同时补齐全部缺失通道原因"
                        )
                else:
                    fr_out = dict(fr)
                if not fr_out["pass"]:
                    flagged_cnt += 1
                    for fl in fr_out["flags"]:
                        frame_flag_counts[fl] = frame_flag_counts.get(fl, 0) + 1
                        all_frame_flags.add(fl)
                    all_frame_gates.update(fr_out["failed_gates"])
                new_frames.append(fr_out)
            ann["frames"] = new_frames
            ds_tags = set(ann["dataset"].get("dataset_level_tags") or [])
            if unexplained:
                ds_tags.add("missing_channel_unexplained")
            else:
                ds_tags.discard("missing_channel_unexplained")
            failed_gates = [g for g in (ann["dataset"].get("failed_gates") or []) if g != "CHANNEL_BASELINE"]
            if unexplained and "CHANNEL_BASELINE" in (ann["dataset"].get("failed_gates") or []):
                failed_gates.append("CHANNEL_BASELINE")
            failed_gates = sorted(set(failed_gates) | all_frame_gates)
            incomplete_gates = sorted(set(ann["dataset"].get("incomplete_gates") or []))
            pending_vlm_gates = sorted(set(ann["dataset"].get("pending_vlm_gates") or []))
            all_tags = sorted(all_frame_flags | ds_tags)
            if any(g != "CHANNEL_BASELINE" for g in failed_gates) or flagged_cnt > 0:
                verdict = "FAIL"
            elif incomplete_gates:
                verdict = "INCOMPLETE"
            elif pending_vlm_gates:
                verdict = "PENDING_VLM"
            else:
                verdict = "PASS"
            passed_now = (verdict == "PASS") and (not unexplained) and (flagged_cnt == 0) and (not all_tags)
            ann["dataset"]["failed_gates"] = failed_gates
            ann["dataset"]["tags"] = all_tags
            ann["dataset"]["dataset_level_tags"] = sorted(ds_tags)
            ann["dataset"]["verdict"] = verdict
            ann["dataset"]["passed"] = passed_now
            ann["dataset"]["flagged_frames"] = flagged_cnt
            ann["dataset"]["passed_frames"] = len(new_frames) - flagged_cnt
            ann["dataset"]["summary_zh"] = _rebuild_summary_after_reconcile(
                total_frames=len(new_frames),
                flagged_frames=flagged_cnt,
                verdict=verdict,
                failed_gates=failed_gates,
                incomplete_gates=incomplete_gates,
                pending_vlm_gates=pending_vlm_gates,
                all_frame_flags=frame_flag_counts,
                dataset_level_tags=ds_tags,
                missing_channels=cur_mc,
                unexplained_ch=unexplained,
                passed=passed_now,
            )
        if a.require_missing_channel_reasons:
            unexp = ann["dataset"].get("unexplained_missing_channels") or [
                ch for ch, r in validate_missing_channel_reasons(ann["dataset"].get("missing_channels"), allow_empty=True).items() if not r
            ]
            if unexp:
                raise QualityAnnotationError(f"缺少标准 8 通道且未写明技术原因: {', '.join(unexp)}")
        if a.out is not None:
            write_quality_annotations(a.out, ann)
            print(f"[quality_annotations] wrote {a.out}: passed={ann['dataset']['passed']} flagged={ann['dataset']['flagged_frames']}/{ann['dataset']['total_frames']}")
        else:
            print(json.dumps(ann, ensure_ascii=False, indent=2))
        return 0
    except (QualityAnnotationError, ValueError, OSError) as exc:
        print(f"[quality_annotations] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
