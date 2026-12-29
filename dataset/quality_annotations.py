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


class QualityAnnotationError(Exception):
    """Raised when a quality_annotations file or payload is missing or malformed."""


# Canonical tag -> concise Chinese description
TAG_LABELS_ZH = {
    "alpha_channel_defect": "RGBA/Alpha 通道异常或黑块风险",
    "black_hole_or_blank": "非天空局部纯黑洞或全黑画面",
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


def validate_missing_channel_reasons(raw):
    """Fail-closed validation for a ``missing_channels`` mapping (``{channel_name: reason_zh}``)."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise QualityAnnotationError("missing_channels 必须为 JSON 对象 ({channel: reason})")
    out = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip():
            raise QualityAnnotationError(f"missing_channels 含非法通道名: {k!r}")
        if not isinstance(v, str):
            raise QualityAnnotationError(f"missing_channels[{k!r}] 原因必须为字符串，收到 {type(v).__name__}")
        out[k.strip()] = v.strip()
    return out


def load_missing_channel_reasons(source):
    """Load ``missing_channels`` from a dict, inline JSON object string, or JSON file path.

    Also supports unwrapping a ``dataset-manifest.json`` or ``hgamey/quality-annotations@1`` JSON
    document that carries a ``missing_channels`` object.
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
    if isinstance(raw.get("missing_channels"), dict) and any(
        k in raw for k in ("schema", "dataset", "frames", "channels", "tiers")
    ):
        raw = raw["missing_channels"]
    elif isinstance(raw.get("dataset"), dict) and isinstance(raw["dataset"].get("missing_channels"), dict):
        raw = raw["dataset"]["missing_channels"]
    elif isinstance(raw.get("quality_annotations"), dict) and isinstance(
        raw["quality_annotations"].get("missing_channels"), dict
    ):
        raw = raw["quality_annotations"]["missing_channels"]
    return validate_missing_channel_reasons(raw)


def _is_alpha_sidecar_name(channel_name, item=None):
    if isinstance(item, dict) and item.get("raw_channel"):
        return True
    return str(channel_name).endswith("_alpha")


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
    """
    reasons = validate_missing_channel_reasons(missing_channel_reasons)
    baseline = tuple(baseline_channels)
    total_frames = len(ordered_frames)

    all_observed = set()
    alpha_sidecars = set()
    baseline_frame_counts = {ch: 0 for ch in baseline}
    partial_missing_frames = {ch: [] for ch in baseline}

    for idx, f in enumerate(ordered_frames):
        meta = f.get("meta") if isinstance(f.get("meta"), dict) else f
        tiers = meta.get("tiers") if isinstance(meta, dict) and isinstance(meta.get("tiers"), dict) else {}
        fname = str(f.get("name") or _frame_name_from_manifest_entry(meta if isinstance(meta, dict) else {}, idx))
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
                partial_missing_frames[ch].append(fname)

    if total_frames == 0 and declared_channels is not None:
        decl_set = {str(c).strip() for c in declared_channels if str(c).strip()}
        all_observed |= {c for c in decl_set if not c.endswith("_alpha")}
        alpha_sidecars |= {c for c in decl_set if c.endswith("_alpha")}
        present_baseline = [ch for ch in baseline if ch in all_observed]
        missing_baseline = [ch for ch in baseline if ch not in all_observed]
        partial_out = {}
    else:
        present_baseline = [ch for ch in baseline if total_frames > 0 and baseline_frame_counts[ch] == total_frames]
        missing_baseline = [ch for ch in baseline if total_frames == 0 or baseline_frame_counts[ch] < total_frames]
        partial_out = {
            ch: partial_missing_frames[ch]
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
    }


def _canonical_frame_keys(name=None, job=None, frame=None):
    keys = set()
    if isinstance(name, str) and name.strip():
        keys.add(name.strip())
    if frame is not None and not isinstance(frame, bool):
        fstr = str(frame).strip()
        if fstr:
            if isinstance(job, str) and job.strip():
                jstr = job.strip()
                keys.add(f"{jstr}:{fstr}")
                keys.add(f"{jstr[:8]}-{fstr}")
    return keys


def _extract_frame_names_from_violation(v):
    """Best-effort extraction of affected frame names from a serialized gate violation dict."""
    if not isinstance(v, dict):
        return []
    out = []
    for k in ("frame", "tail_frame", "curr"):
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

    # Build lookup from canonical frame identifier -> index in ordered_frames
    key_to_indices = {}
    frame_records = []
    for idx, f in enumerate(ordered_frames):
        meta = f.get("meta") if isinstance(f.get("meta"), dict) else {}
        fname = str(f.get("name") or f"frame_{idx:04d}")
        job = f.get("job") if f.get("job") is not None else meta.get("job")
        fnum = f.get("frame") if f.get("frame") is not None else meta.get("frame")
        seg = f.get("segment") if f.get("segment") is not None else meta.get("segment")
        for key in _canonical_frame_keys(name=fname, job=job, frame=fnum):
            key_to_indices.setdefault(key, []).append(idx)
        frame_records.append({
            "index": idx,
            "name": fname,
            "job": str(job) if job is not None else None,
            "frame": int(fnum) if isinstance(fnum, int) and not isinstance(fnum, bool) else fnum,
            "segment": str(seg) if seg is not None else None,
            "_gate_tags": [],
        })

    dataset_level_gate_tags = set()
    all_tags = set()

    for gate_key, gdoc in (gates or {}).items():
        if not isinstance(gdoc, dict):
            continue
        gid = short_gate_id(gdoc.get("gate") or gate_key)
        status = str(gdoc.get("status") or "").upper()
        if status not in ("FAIL", "INCOMPLETE", "PENDING_VLM"):
            continue

        # 1. Untruncated per-frame issues reported directly by the gate evaluator
        raw_frame_issues = gdoc.get("frame_issues")
        seen_gate_frame_tags = set()
        if isinstance(raw_frame_issues, dict):
            for fname_raw, kinds in raw_frame_issues.items():
                idxs = key_to_indices.get(str(fname_raw).strip(), [])
                if not idxs:
                    continue
                kind_list = kinds if isinstance(kinds, list) else [kinds]
                for k in kind_list:
                    for tag in tag_for_violation(k):
                        all_tags.add(tag)
                        for fi in idxs:
                            pair = (gid, tag)
                            if pair not in frame_records[fi]["_gate_tags"]:
                                frame_records[fi]["_gate_tags"].append(pair)
                            seen_gate_frame_tags.add((fi, gid, tag))

        # 2. Violations list (covers both dataset-level issues and fallback per-frame issues)
        violations = gdoc.get("violations") if isinstance(gdoc.get("violations"), list) else []
        for v in violations:
            if not isinstance(v, dict):
                continue
            v_kind = str(v.get("kind") or "")
            v_tags = tag_for_violation(v_kind, violation=v)
            matched_any_frame = False
            for fn in _extract_frame_names_from_violation(v):
                idxs = key_to_indices.get(fn, [])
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
    partial_missing = channel_cov["partial_missing_frames"]
    if unexplained_ch:
        all_tags.add("missing_channel_unexplained")
        dataset_level_gate_tags.add(("CHANNEL_BASELINE", "missing_channel_unexplained"))
        for ch in unexplained_ch:
            for fn in partial_missing.get(ch, []):
                for fi in key_to_indices.get(fn, []):
                    pair = ("CHANNEL_BASELINE", "missing_channel_unexplained")
                    if pair not in frame_records[fi]["_gate_tags"]:
                        frame_records[fi]["_gate_tags"].append(pair)

    # Finalize per-frame entries and tally frame counts per (gate, tag)
    tag_frame_counts = {}
    frames_out = []
    flagged_frames = 0
    for rec in frame_records:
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
        rec["failed_gates"] = fgates
        rec["reason_zh"] = _compose_frame_reason_zh(pairs)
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
    for idx, fr in enumerate(frames):
        if not isinstance(fr, dict):
            raise QualityAnnotationError(f"quality_annotations.frames[{idx}] 必须为对象")
        if not isinstance(fr.get("name"), str) or not fr["name"].strip():
            raise QualityAnnotationError(f"quality_annotations.frames[{idx}] 缺少非空 name")
        norm_name = fr["name"].strip()
        if norm_name in seen_names:
            raise QualityAnnotationError(f"quality_annotations.frames 存在重复帧名: {norm_name!r}")
        seen_names.add(norm_name)
        if not isinstance(fr.get("pass"), bool):
            raise QualityAnnotationError(f"quality_annotations.frames[{idx}].pass 必须为布尔值")
        if not isinstance(fr.get("flags"), list) or not all(isinstance(x, str) and x.strip() for x in fr["flags"]):
            raise QualityAnnotationError(f"quality_annotations.frames[{idx}].flags 必须为字符串列表")
        if not isinstance(fr.get("failed_gates"), list) or not all(isinstance(x, str) and x.strip() for x in fr["failed_gates"]):
            raise QualityAnnotationError(f"quality_annotations.frames[{idx}].failed_gates 必须为非空字符串列表")
        if not isinstance(fr.get("reason_zh"), str):
            raise QualityAnnotationError(f"quality_annotations.frames[{idx}].reason_zh 必须为字符串")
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


def _build_annotation_lookup(annotations):
    """Map canonical frame identifiers to frame annotation entries."""
    by_key = {}
    for fr in annotations["frames"]:
        for key in _canonical_frame_keys(name=fr.get("name"), job=fr.get("job"), frame=fr.get("frame")):
            by_key.setdefault(key, fr)
    return by_key


def _frame_name_from_manifest_entry(entry, idx=0):
    if isinstance(entry.get("name"), str) and entry["name"].strip():
        return entry["name"].strip()
    if entry.get("job") and entry.get("frame") is not None:
        return f"{str(entry['job'])[:8]}-{entry['frame']}"
    return f"frame_{idx + 1:04d}"


def lookup_frame_annotation(annotations, *, name=None, job=None, frame=None, _lookup=None):
    lookup = _lookup if _lookup is not None else _build_annotation_lookup(annotations)
    for key in _canonical_frame_keys(name=name, job=job, frame=frame):
        if key in lookup:
            return lookup[key]
    return None


def _merge_frame_quality_fields(target, ann):
    """Union-merge per-frame quality annotation into ``target`` dict without dropping pre-existing flags."""
    prev_pass = target.get("quality_pass", True) if isinstance(target.get("quality_pass"), bool) else True
    prev_flags = [str(x).strip() for x in (target.get("quality_flags") or []) if isinstance(x, str) and x.strip()]
    prev_gates = [str(x).strip() for x in (target.get("quality_failed_gates") or []) if isinstance(x, str) and x.strip()]
    prev_reason = str(target.get("quality_reason_zh") or "").strip()

    merged_flags = sorted(set(prev_flags) | set(ann["flags"]))
    merged_gates = sorted(set(prev_gates) | set(ann["failed_gates"]))
    merged_pass = bool(prev_pass) and bool(ann["pass"]) and (len(merged_flags) == 0)
    ann_reason = str(ann["reason_zh"]).strip()
    if prev_reason and ann_reason and ann_reason not in prev_reason:
        merged_reason = f"{prev_reason}；{ann_reason}"
    else:
        merged_reason = ann_reason or prev_reason

    target["quality_pass"] = merged_pass
    target["quality_flags"] = merged_flags
    target["quality_failed_gates"] = merged_gates
    target["quality_reason_zh"] = merged_reason
    return merged_pass


def apply_annotations_to_frame_meta(meta, frame_name, annotations, *, _lookup=None):
    """Non-destructively union-merge per-frame quality tags onto a single frame.json dict (returns updated copy)."""
    validated = validate_quality_annotations(annotations)
    out = dict(meta)
    ann = lookup_frame_annotation(
        validated,
        name=frame_name,
        job=meta.get("job"),
        frame=meta.get("frame"),
        _lookup=_lookup,
    )
    if ann is not None:
        _merge_frame_quality_fields(out, ann)
    return out, (ann is not None)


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

    Never drops or reorders frames; also evaluates 8-channel baseline coverage, writes top-level
    ``missing_channels`` (never silently omitting missing baseline channels), and flags any
    unexplained missing baseline channels with ``missing_channel_unexplained``.
    Returns ``(updated_doc, stats)``.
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
            {k: v for k, v in validate_missing_channel_reasons(doc["missing_channels"]).items() if v}
        )
    if "missing_channels" in validated["dataset"] and validated["dataset"]["missing_channels"] is not None:
        merged_reasons.update(
            {k: v for k, v in validate_missing_channel_reasons(validated["dataset"]["missing_channels"]).items() if v}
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

    lookup = _build_annotation_lookup(validated)
    matched = 0
    flagged = 0
    unmatched_names = []

    for idx, entry in enumerate(frames):
        if not isinstance(entry, dict):
            continue
        fname = _frame_name_from_manifest_entry(entry, idx)
        ann = lookup_frame_annotation(
            validated,
            name=fname,
            job=entry.get("job"),
            frame=entry.get("frame"),
            _lookup=lookup,
        )
        if ann is None:
            unmatched_names.append(fname)
            if strict_match:
                raise QualityAnnotationError(f"manifest 帧 {fname} 在 quality_annotations 中无对应标注")
            continue
        matched += 1
        merged_pass = _merge_frame_quality_fields(entry, ann)
        if not merged_pass:
            flagged += 1

    # Also tag frames that have partial-frame unexplained baseline channel dropouts
    if unexplained_ch and channel_cov["partial_missing_frames"]:
        partial_bad_names = {
            fn for ch in unexplained_ch for fn in channel_cov["partial_missing_frames"].get(ch, [])
        }
        for idx, entry in enumerate(frames):
            if not isinstance(entry, dict):
                continue
            fname = _frame_name_from_manifest_entry(entry, idx)
            if fname in partial_bad_names:
                _merge_frame_quality_fields(entry, {
                    "pass": False,
                    "flags": ["missing_channel_unexplained"],
                    "failed_gates": ["CHANNEL_BASELINE"],
                    "reason_zh": f"CHANNEL_BASELINE：{label_zh_for_tag('missing_channel_unexplained')}",
                })

    # Also count any pre-flagged unmatched frames when combining with --keep-excluded-as-tags
    extra_flagged_tags = set()
    total_flagged = 0
    for entry in frames:
        if isinstance(entry, dict) and entry.get("quality_pass") is False:
            total_flagged += 1
            for fl in (entry.get("quality_flags") or []):
                if isinstance(fl, str) and fl.strip():
                    extra_flagged_tags.add(fl.strip())

    ds_meta = dict(validated["dataset"])
    base_tags = set(ds_meta.get("tags") or [])
    ds_level_tags = set(ds_meta.get("dataset_level_tags") or [])
    if unexplained_ch:
        base_tags.add("missing_channel_unexplained")
        ds_level_tags.add("missing_channel_unexplained")
    else:
        # All missing channels are now explained -> clear stale unexplained tag if it came only from earlier audit
        base_tags.discard("missing_channel_unexplained")
        ds_level_tags.discard("missing_channel_unexplained")

    combined_tags = sorted(base_tags | extra_flagged_tags)
    had_gate_failures = bool(
        ds_meta.get("failed_gates") or ds_meta.get("incomplete_gates") or ds_meta.get("pending_vlm_gates")
    ) or str(ds_meta.get("verdict") or "PASS").upper() != "PASS"
    combined_passed = (not had_gate_failures) and (total_flagged == 0) and (not unexplained_ch) and (not combined_tags)
    ds_meta["tags"] = combined_tags
    ds_meta["dataset_level_tags"] = sorted(ds_level_tags)
    ds_meta["baseline_channels"] = channel_cov["baseline_channels"]
    ds_meta["present_channels"] = channel_cov["present_channels"]
    ds_meta["missing_channels"] = channel_cov["missing_channels"]
    ds_meta["unexplained_missing_channels"] = unexplained_ch
    ds_meta["passed"] = combined_passed
    if not combined_passed and ds_meta.get("verdict") == "PASS" and total_flagged > 0:
        ds_meta["verdict"] = "FAIL"
    ds_meta["total_frames"] = len(frames)
    ds_meta["flagged_frames"] = total_flagged
    ds_meta["passed_frames"] = len(frames) - total_flagged

    # Keep summary_zh consistent when manifest flags or missing_channel explanations change dataset state
    if combined_passed:
        if channel_cov["missing_channels"]:
            ds_meta["summary_zh"] = (
                f"全部门禁通过（共 {len(frames)} 帧，0 帧带缺陷标签；"
                f"缺失基准通道已说明：{'、'.join(channel_cov['missing_channels'].keys())}）"
            )
        else:
            ds_meta["summary_zh"] = f"全部门禁通过（共 {len(frames)} 帧，0 帧带缺陷标签）"
    else:
        orig_tags = set(validated["dataset"].get("tags") or ())
        extra_only_tags = (extra_flagged_tags | ({"missing_channel_unexplained"} if unexplained_ch else set())) - orig_tags
        if validated["dataset"]["passed"]:
            parts = []
            for t in sorted(extra_flagged_tags):
                parts.append(label_zh_for_tag(t))
            if unexplained_ch:
                parts.append(f"缺少基准 8 通道且未写明技术原因（{'、'.join(unexplained_ch)}）")
            prefix = (
                f"需补充缺失通道原因（共 {len(frames)} 帧，{total_flagged} 帧带缺陷标签；保留完整连续帧未剔除）："
                if (total_flagged == 0 and not had_gate_failures)
                else f"不通过（共 {len(frames)} 帧，{total_flagged} 帧带缺陷标签；保留完整连续帧未剔除）："
            )
            ds_meta["summary_zh"] = prefix + "、".join(parts)
        elif extra_only_tags:
            parts = []
            for t in sorted(extra_only_tags):
                if t == "missing_channel_unexplained" and unexplained_ch:
                    parts.append(f"缺少基准 8 通道且未写明技术原因（{'、'.join(unexplained_ch)}）")
                else:
                    parts.append(label_zh_for_tag(t))
            ds_meta["summary_zh"] = (
                str(ds_meta.get("summary_zh") or "")
                + f"；另含清单标记：{'、'.join(parts)}"
                + f"（合计 {total_flagged}/{len(frames)} 帧带缺陷标签）"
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
            cur_mc = validate_missing_channel_reasons(ann["dataset"].get("missing_channels"))
            for ch in list(cur_mc):
                if ch in override_mc and override_mc[ch]:
                    cur_mc[ch] = override_mc[ch]
            unexplained = [ch for ch, r in cur_mc.items() if not r]
            ann["dataset"]["missing_channels"] = cur_mc
            ann["dataset"]["unexplained_missing_channels"] = unexplained
            tags = set(ann["dataset"].get("tags") or [])
            ds_tags = set(ann["dataset"].get("dataset_level_tags") or [])
            if unexplained:
                tags.add("missing_channel_unexplained")
                ds_tags.add("missing_channel_unexplained")
            else:
                tags.discard("missing_channel_unexplained")
                ds_tags.discard("missing_channel_unexplained")
            ann["dataset"]["tags"] = sorted(tags)
            ann["dataset"]["dataset_level_tags"] = sorted(ds_tags)
            ann["dataset"]["passed"] = (
                str(ann["dataset"].get("verdict") or "PASS").upper() == "PASS"
                and not ann["dataset"].get("failed_gates")
                and not ann["dataset"].get("incomplete_gates")
                and not ann["dataset"].get("pending_vlm_gates")
                and not unexplained
                and int(ann["dataset"].get("flagged_frames") or 0) == 0
                and not tags
            )
        if a.require_missing_channel_reasons:
            unexp = ann["dataset"].get("unexplained_missing_channels") or [
                ch for ch, r in validate_missing_channel_reasons(ann["dataset"].get("missing_channels")).items() if not r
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
