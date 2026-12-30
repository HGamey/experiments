"""Inventory the files declared by completed replays under downloaded job/out roots."""

import csv
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import beauty_batch as beauty
import capture_run
from capture_checks import (BEAUTY_CHANNELS, BURST_READ, CHANNELS, GAME_TONE, RAW, ROLES, beauty_channels,  # noqa: F401
                            committed_frames, frame_channels, read_channels, repeated_frames, times_differ)
import quality_annotations as qa
import read_frame
import translucent_qc
import ui_matte

YH_PACKAGE = "com.hottagames.yh.laohu"
ROCO_PACKAGE = "com.tencent.nrc"
GI_PACKAGE = "com.miHoYo.Yuanshen"
YH_DEFAULT_ATT_ROLES = {"0": "lit_hdr", "1": "normal", "2": "material", "3": "albedo", "4": "depth"}
YH_CHANNEL_FORMATS = {
    "lit_hdr": beauty.CHAN_FMT["lit_hdr"],
    "normal": "A2B10G10R10_UNORM_PACK32(64)",
    "material": "R8G8B8A8_UNORM(37)",
    "albedo": "R8G8B8A8_SRGB(43)",
    "depth": beauty.CHAN_FMT["depth"],
    "tonemapped": beauty.TONE_FMT,
    "motion_vectors": "R16G16_UNORM(77)",
    "right_lit_hdr": beauty.CHAN_FMT["lit_hdr"],
    "right_normal": "A2B10G10R10_UNORM_PACK32(64)",
    "right_material": "R8G8B8A8_UNORM(37)",
    "right_albedo": "R8G8B8A8_SRGB(43)",
    "right_depth": beauty.CHAN_FMT["depth"],
    "right_tonemapped": beauty.TONE_FMT,
}
UE5_GBUF_ENCODINGS = {
    "normal": "UE5 GBufferA a1 (A2B10G10R10_UNORM_PACK32, top_first): 10-bit RGB encoded world normal + 2-bit alpha (per-pixel 10/10/10/2 UNORM)",
    "material": "UE5 GBufferB a2 (R8G8B8A8_UNORM, top_first): R=Metallic, G=Specular, B=Roughness, A=ShadingModelID/material flags",
    "albedo": "UE5 GBufferC a3 (R8G8B8A8_SRGB, top_first): RGB=BaseColor/Albedo (sRGB), A=AO/GBufferC alpha",
    "right_normal": "Perturbed right-view UE5 GBufferA q_a1 (A2B10G10R10_UNORM_PACK32, top_first): 10-bit RGB encoded world normal + 2-bit alpha (per-pixel 10/10/10/2 UNORM)",
    "right_material": "Perturbed right-view UE5 GBufferB q_a2 (R8G8B8A8_UNORM, top_first): R=Metallic, G=Specular, B=Roughness, A=ShadingModelID/material flags",
    "right_albedo": "Perturbed right-view UE5 GBufferC q_a3 (R8G8B8A8_SRGB, top_first): RGB=BaseColor/Albedo (sRGB), A=AO/GBufferC alpha",
}
UE5_MV_ENCODING = (
    "UE5 SceneVelocity v_a0 (R16G16_UNORM, top_first): (u,v)=(0,0) is static background sentinel; "
    "dynamic objects encode zero-velocity at 32768 (0.5*65535), screen-space pixel displacement "
    "dx=+(u-32768)/65535*2W, dy=-(v-32768)/65535*2H (prev = curr - mv), dynamic mask = (u>0)|(v>0)"
)
CHANNEL_ENCODINGS = {
    "normal": "G-buffer g_a0 (R8G8B8A8_UNORM): RGB=world unit normal (N*0.5+0.5, decode N=RGB/255*2-1), A=smoothness (0..255)",
    "material": "G-buffer g_a2 (R8G8B8A8_SRGB): RGB=specular F0 (terrain const 56~0.04 linear) / foliage tint / character lit toon color, A=discrete shading model ID (0=PBR terrain, 2=foliage, 4=character toon, 5=character outline)",
    "albedo": "G-buffer g_a1 (R8G8B8A8_SRGB): RGB=BaseColor/Albedo (sRGB), A=entity/material group tag (0=terrain, 1=foliage, 57..60=character)",
    "right_normal": "Perturbed right-view G-buffer q_a0 (R8G8B8A8_UNORM): RGB=world unit normal (N*0.5+0.5), A=smoothness (0..255)",
    "right_material": "Perturbed right-view G-buffer q_a2 (R8G8B8A8_SRGB): RGB=specular F0 / toon tint, A=discrete shading model ID",
    "right_albedo": "Perturbed right-view G-buffer q_a1 (R8G8B8A8_SRGB): RGB=BaseColor/Albedo (sRGB), A=entity/material group tag",
    "ui_layer": "UI only (R8G8B8A8_UNORM, top_first): RGB = UI colour premultiplied by alpha (the UI over transparent black), "
                "A = UI opacity (measured against a redraw over opaque white); where the UI does not lie over what is under it "
                "as a plain over blend (a glow clipped part way on white), RGB and A are fitted so the composite over this "
                "tier's tonemapped equals ui (counted in limitations); composite over tonemapped S: "
                "out = RGB + round(S*(255-A)/255)",
    "dynamic_mask": "Dynamic skeletal mesh instance mask s_a0 (R8_UNORM, top_first, 1 byte/px): "
                    "0=static scene/background, 1..255=dynamic skinned character/pet draw instance ID "
                    "(depth-tested against main 3D scene depth buffer)",
    "right_dynamic_mask": "Perturbed right-view dynamic skeletal mesh instance mask z_a0 (R8_UNORM, top_first, 1 byte/px): "
                          "0=static scene/background, 1..255=dynamic skinned character/pet draw instance ID "
                          "(depth-tested against perturbed 3D scene depth buffer)",
}
DEPTH_CONVENTIONS = {
    "standard_z_gles": (
        "OpenGL ES 3.2 Standard-Z D24_UNORM_S8_UINT（低 24 位除以 2^24−1，0–1）："
        "0.0 为近平面、越远越大、1.0 为远平面（天空），与 Vulkan Reverse-Z 相反。"
    ),
    "reverse_z": (
        "Reverse-Z D24_UNORM_S8_UINT（低 24 位除以 2^24−1，0–1）："
        "越近越大、0.0 为远平面（天空）。"
    ),
}
STANDARD_Z_LIMITATION = (
    "深度通道采用 OpenGL ES Standard-Z 约定（depth_convention=standard_z_gles）："
    "0.0 为近平面、越远越大、1.0 为远平面/天空（与 Vulkan Reverse-Z 数据集方向相反）。"
)


_MISSING = object()


def _is_truthy_knob(value):
    text = str(value or "").strip().lower()
    return bool(text) and text[0] in ("1", "t", "y")


def _has_manual_tone_max_draws(value):
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    text = str(value).strip()
    if not text:
        return False
    try:
        return int(text) != 0
    except ValueError:
        return True


def _parse_yh_tone_draws(td, *, label):
    if not isinstance(td, dict):
        raise ValueError(f"{label}: invalid tone_draws metadata (expected object): {td!r}")
    kept = td.get("kept")
    total = td.get("total")
    if isinstance(kept, bool) or not isinstance(kept, int) or isinstance(total, bool) or not isinstance(total, int):
        raise ValueError(f"{label}: invalid tone_draws counts: {td!r}")
    if kept < 1 or total < 1 or kept > total:
        raise ValueError(f"{label}: out-of-range tone_draws counts: {td!r}")
    reason = td.get("reason", "")
    if not isinstance(reason, str):
        raise ValueError(f"{label}: invalid tone_draws reason: {td!r}")
    out = {"kept": kept, "total": total}
    if reason:
        out["reason"] = reason
    return out


def _validate_yh_tone_draws(replay, report_entry, *, label, require_present=False):
    """Refuse publishing YH tonemapped frames whose replay manifest marks unstripped UI draws.

    When require_present=True (i.e. at least one frame in the same batch carries tone_draws),
    both replay.json on disk and the corresponding report.json entry must carry identical
    valid stripped tone_draws metadata.
    """
    from_replay = replay.get("tone_draws", _MISSING) if isinstance(replay, dict) else _MISSING
    from_report = report_entry.get("tone_draws", _MISSING) if isinstance(report_entry, dict) else _MISSING
    nested_replay = report_entry.get("replay") if isinstance(report_entry, dict) else None
    from_nested = nested_replay.get("tone_draws", _MISSING) if isinstance(nested_replay, dict) else _MISSING

    if from_replay is _MISSING and (from_report is not _MISSING or from_nested is not _MISSING):
        raise ValueError(f"{label}: report declares tone_draws but replay.json does not")
    if from_replay is _MISSING:
        if require_present:
            raise ValueError(f"{label}: missing tone_draws in batch where other frames record tone_draws")
        return
    td = _parse_yh_tone_draws(from_replay, label=label)
    if require_present and from_report is _MISSING and from_nested is _MISSING:
        raise ValueError(f"{label}: report.json entry is missing tone_draws recorded in replay.json")
    if require_present and isinstance(nested_replay, dict) and (from_report is _MISSING or from_nested is _MISSING):
        raise ValueError(f"{label}: report.json entry/replay is missing tone_draws recorded in replay.json")
    if from_report is not _MISSING:
        rep_td = _parse_yh_tone_draws(from_report, label=f"{label} (report)")
        if rep_td != td:
            raise ValueError(f"{label}: report tone_draws {from_report!r} differs from replay.json {from_replay!r}")
    if from_nested is not _MISSING:
        nested_td = _parse_yh_tone_draws(from_nested, label=f"{label} (report.replay)")
        if nested_td != td:
            raise ValueError(f"{label}: report replay.tone_draws {from_nested!r} differs from replay.json {from_replay!r}")
    if td.get("reason") or (td["total"] > 1 and td["kept"] >= td["total"]):
        raise ValueError(
            f"{label}: refusing to publish unstripped/UI-contaminated tonemapped frame (tone_draws={td!r})"
        )


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        f.write(payload)
    Path(f.name).replace(path)


def parse_job_specs(paths, run_selectors=None):
    """Parse --job arguments (12-hex job ID, <job_dir>, or <job_dir>/<run_dir>) and optional --run selectors.

    Returns (roots_by_jid, selected_runs_by_jid).
    """
    roots = {}
    selected = {}
    jobs_dir = os.environ.get("HG_JOBS_DIR")
    resolved_jobs_dir = Path(jobs_dir).resolve() if jobs_dir else None

    def _is_center_job_dir(d):
        return (
            re.fullmatch(r"[0-9a-f]{12}", d.name) is not None
            and resolved_jobs_dir is not None
            and d.parent == resolved_jobs_dir
        )

    def _is_center_job_out(d):
        return d.name == "out" and _is_center_job_dir(d.parent)

    for path in paths:
        raw = str(path)
        raw_path = Path(path)
        run_hint = None
        if re.fullmatch(r"[0-9a-f]{12}", raw) and not raw_path.is_dir() and jobs_dir:
            cand = (Path(jobs_dir) / raw / "out").resolve()
            if cand.is_dir():
                jid, root = raw, cand
            else:
                raise ValueError(f"job {raw} not found under HG_JOBS_DIR ({cand})")
        else:
            root = raw_path.resolve()
            has_run_marker = root.is_dir() and capture_run.has_capture_run_marker(root)
            if re.fullmatch(r"[0-9a-f]{12}", root.name) and root.is_dir() and not has_run_marker:
                jid = root.name
                if _is_center_job_dir(root):
                    cand = (root / "out").resolve()
                    if not cand.is_dir():
                        raise ValueError(f"job {jid} not found under HG_JOBS_DIR ({cand})")
                    root = cand
            elif root.is_dir() and root.name == "out" and re.fullmatch(r"[0-9a-f]{12}", root.parent.name) and not has_run_marker:
                if _is_center_job_out(root):
                    jid = root.parent.name
                else:
                    raise ValueError(
                        f"ambiguous job root {path}: '{root.parent.name}/out' could be a center job output "
                        f"directory (set HG_JOBS_DIR={root.parent.parent}) or a grouping subdirectory inside "
                        f"{root.parent}; pass --job {root.parent} --run <run_id>"
                    )
            elif root.is_dir() and has_run_marker:
                job_candidates = []
                cur = root.parent
                while cur != cur.parent:
                    if cur.name == "out" and re.fullmatch(r"[0-9a-f]{12}", cur.parent.name):
                        job_candidates.append((cur.parent.name, root.relative_to(cur).as_posix(), cur))
                        if _is_center_job_out(cur):
                            cur = cur.parent.parent
                            continue
                    elif re.fullmatch(r"[0-9a-f]{12}", cur.name):
                        job_candidates.append((cur.name, root.relative_to(cur).as_posix(), cur))
                    cur = cur.parent
                if len(job_candidates) == 1:
                    jid, run_hint, root = job_candidates[0]
                elif len(job_candidates) > 1:
                    found_jobs = [f"{cid} ({croot})" for cid, _, croot in job_candidates]
                    raise ValueError(
                        f"ambiguous job root for capture directory {path}: multiple candidate roots found "
                        f"({found_jobs}); pass --job <job_dir> --run <run_id>"
                    )
                else:
                    raise ValueError(f"expected a downloaded job directory named by its 12-digit hex ID: {path}")
            else:
                raise ValueError(f"expected a downloaded job directory named by its 12-digit hex ID: {path}")
        if jid in roots:
            raise ValueError(f"duplicate job {jid}")
        roots[jid] = root.resolve()
        if run_hint is not None:
            selected[jid] = {"dir": run_hint}

    bare_selectors = []
    for item in run_selectors or ():
        text = str(item).strip()
        if not text:
            raise ValueError("empty --run selector")
        if "=" in text:
            jid_key, rid_val = text.split("=", 1)
            if jid_key not in roots:
                raise ValueError(f"--run references unknown job {jid_key!r}")
            cur = selected.setdefault(jid_key, {})
            if "id" in cur and cur["id"] != rid_val:
                raise ValueError(f"conflicting run selectors for job {jid_key}: {cur['id']!r} vs {rid_val!r}")
            cur["id"] = rid_val
        else:
            bare_selectors.append(text)
    if bare_selectors:
        if len(bare_selectors) > 1 or len(roots) != 1:
            raise ValueError("when supplying multiple jobs, qualify --run as <job_id>=<run_id>")
        only_jid = next(iter(roots))
        cur = selected.setdefault(only_jid, {})
        if "id" in cur and cur["id"] != bare_selectors[0]:
            raise ValueError(f"conflicting run selectors for job {only_jid}: {cur['id']!r} vs {bare_selectors[0]!r}")
        cur["id"] = bare_selectors[0]
    return roots, selected


def job_roots(paths):
    roots, _ = parse_job_specs(paths)
    return roots


def inventory(root, path, replay, channels, heights, beauty_pass, evidence, job_id=None, roles=None, top_first=False, samples=None, require_evidence=False, channel_formats=None, explicit_row_order=False, depth_convention=None, package=None):
    job = job_id or root.name
    tiers, paths = {}, {}
    # 原神 tone-check 诊断段在游戏渲染尺寸多画一档, 和游戏的成品 T 比字节 (带 ui 时界面按送显尺寸画, 和送显比);
    # 这几个尺寸没要的话不算进档位
    check = any(GAME_TONE.fullmatch(n) for n in replay["files"])
    active_roles = roles if roles is not None else (ROLES if beauty_pass else {"0": "depth", "1": "lit_hdr", "t1": "tonemapped", "u1": "ui"})
    why = frame_channels(replay["files"], replay["frame"], heights, channels, active_roles, beauty_pass)   # 和采集验收同一条规则
    if why:
        raise ValueError(f"{path}: {why}")
    for name in replay["files"]:
        match = RAW.fullmatch(name)
        if not match:  # e.g. the optional native-size source comparison
            continue
        number, stage, att, width, height = match.groups()
        if check and int(height) not in heights:
            continue
        key = (stage or "") + att
        if (stage == "u" and "ui" not in channels) or (stage == "s" and "dynamic_mask" not in channels):
            # Older forward captures (u) and UE5 source-compare captures (s) include sidecars not in channels.
            continue
        channel = active_roles.get(key)
        w, h = int(width), int(height)
        tier = f"{w}x{h}"
        if channel not in channels or (beauty_pass and not stage) or int(number) != replay["frame"]:
            raise ValueError(f"{path}: unexpected attachment {name}")
        source = path.parent / name
        size = source.stat().st_size
        sha = beauty.sha256_of(source)
        if require_evidence and (evidence is None or name not in evidence):
            raise ValueError(f"{source}: raw file is not listed in capture manifest")
        display_color = channel in ("ui", "ui_layer") or (not beauty_pass and channel in ("tonemapped", "right_tonemapped"))
        if channel_formats and channel in channel_formats:
            fmt = channel_formats[channel]
        elif beauty_pass and channel in ("ui", "ui_layer"):
            fmt = beauty.TONE_FMT  # Genshin presents the tonemapped RGBA8 UNORM image
        else:
            fmt = "R8G8B8A8_SRGB(43)" if display_color else beauty.CHAN_FMT[channel]
        bpp = 8 if fmt.startswith("R16G16B16A16_SFLOAT") else beauty.EXPECT_BYTES.get(channel, 4)
        expected_size = w * h * bpp
        if size != expected_size or (
            evidence is not None and evidence.get(name) != {"bytes": size, "sha256": sha}
        ):
            raise ValueError(f"{source}: raw size or capture digest mismatch")
        members = tiers.setdefault(tier, {})
        if channel in members:
            raise ValueError(f"{path}: duplicate {tier}/{channel}")
        if not beauty_pass and channel == "depth" and (samples is None or samples > 1) and ", sample 0" not in fmt:
            fmt += ", sample 0"
        if channel in ("depth", "right_depth"):
            dkind = read_frame.depth_format_kind(fmt)
            if dkind == "d32f":
                raw_bytes = source.read_bytes()
                if beauty.HAVE_NP:
                    vals = beauty.np.frombuffer(raw_bytes, "<f4")
                    if not beauty.np.all(beauty.np.isfinite(vals)):
                        raise ValueError(f"{source}: non-finite {fmt!r} depth pixel(s) (NaN/Inf)")
                else:
                    import math
                    import struct
                    for (v,) in struct.iter_unpack("<f", raw_bytes):
                        if not math.isfinite(v):
                            raise ValueError(f"{source}: non-finite {fmt!r} depth pixel (NaN/Inf)")
        if channel == "motion_vectors":
            if fmt.startswith("R16G16_UNORM") and not top_first:
                raise ValueError(f"{path}: R16G16_UNORM motion_vectors requires row_order=top_first")
            if top_first and not fmt.startswith("R16G16_UNORM"):
                raise ValueError(f"{path}: top_first motion_vectors requires R16G16_UNORM format, got {fmt!r}")
        members[channel] = {
            "path": f"job:{job}:{source.relative_to(root).as_posix()}",
            "size": [w, h],
            "format": fmt,
            "bytes": size,
            "sha256": sha,
        }
        if not beauty_pass and package == YH_PACKAGE and channel in UE5_GBUF_ENCODINGS:
            members[channel]["encoding"] = UE5_GBUF_ENCODINGS[channel]
        elif (beauty_pass and channel in ("normal", "material", "ui_layer", "right_normal", "right_material", "right_albedo")) or (
            not beauty_pass and channel in ("normal", "material", "ui_layer", "dynamic_mask", "right_normal", "right_material", "right_albedo", "right_dynamic_mask")
        ):
            members[channel]["encoding"] = CHANNEL_ENCODINGS[channel]
        elif channel in ("depth", "right_depth") and depth_convention:
            members[channel]["depth_convention"] = depth_convention
            members[channel]["encoding"] = DEPTH_CONVENTIONS[depth_convention]
        elif channel == "motion_vectors" and fmt.startswith("R16G16_UNORM"):
            members[channel]["encoding"] = UE5_MV_ENCODING
        if (channel in ("ui", "ui_layer", "dynamic_mask", "right_dynamic_mask")) or (display_color and not explicit_row_order) or top_first:
            # Top-first offscreen renderers (e.g. UE5) and final presentation passes do not need vertical flip;
            # an explicit report row_order (e.g. bottom_first) is respected for offscreen tonemapped channels.
            members[channel]["row_order"] = "top_first"
        paths.setdefault(channel, {})[w, h] = source
    sizes = sorted((tuple(next(iter(t.values()))["size"]) for t in tiers.values()), key=lambda s: s[1])
    if [h for w, h in sizes] != sorted(heights) or any(set(t) != set(channels) for t in tiers.values()):
        raise ValueError(f"{path}: expected heights {heights} and channels {channels}")
    return {f"{w}x{h}": {c: tiers[f"{w}x{h}"][c] for c in channels} for w, h in sizes}, paths


def _ui_layer_qc(replay, paths, top_first=False):
    layer = {}
    for w, h in sorted(paths.get("ui_layer", {}), key=lambda wh: wh[1]):   # 界面层贴回本档成品和带界面的比 (只记数, 不拿来不收帧)
        if (w, h) in paths.get("tonemapped", {}) and (w, h) in paths.get("ui", {}):
            load = lambda c: ui_matte.load(paths[c][w, h], w, h)
            tone = load("tonemapped") if top_first else load("tonemapped")[::-1]
            layer[f"{w}x{h}"] = ui_matte.check_tier(tone, load("ui"), load("ui_layer"))
            # 层记下的 A 怎么测的 (replay.json 的 ui_matte, 新版层才有): 白底三个通道均达到 255 的 (被夹的上限, 纯白
            # 半透明界面也算在内)、A 取自 ui 反推的、按 ui 拟合的 (internal #11 第一版不拟合, 没记 fitted, 就是 0)
            measured = (replay.get("ui_matte") or {}).get(paths["ui_layer"][w, h].name)
            if measured:
                layer[f"{w}x{h}"].update(white_clipped=measured["white_clipped"], from_ui=measured["from_ui"],
                                         fitted=measured.get("fitted", 0))
    return layer


def beauty_qc(path, replay, paths, heights, burst=False, warmup=False, segment_first=False, sparse_3d_menu=False):
    if sparse_3d_menu:
        keep, stats, _ = beauty.qc_frame(
            str(replay["frame"]),
            paths,
            len(heights),
            min_depth_nz=0.01,
            min_normal_unit_frac=0.80,
        )
    else:
        keep, stats, _ = beauty.qc_frame(str(replay["frame"]), paths, len(heights))
    skipped = beauty.unreplayed_draws(replay)
    history = beauty.native_history(replay)
    diagnostic = bool((replay.get("passes") or {}).get("tone_check"))
    if skipped:
        stats["reasons"].append(f"{skipped} unreplayed lighting draw(s)")
    if history and not segment_first:   # 仅段首帧（无本档上一帧历史）可带 native_history；连拍后续帧读到原生历史一律判退（防 TAA/时域后处理泄露）
        stats["reasons"].append("native_history")
    if diagnostic:
        stats["reasons"].append("tone_check diagnostic")
    if warmup:   # --segment-frames: 段里前面的帧只给本档攒时域历史
        stats["reasons"].append("segment warm-up")
    tags = []
    translucent_info = None
    if beauty.HAVE_NP and "depth" in paths and "motion_vectors" in paths:
        common = sorted(paths["depth"].keys() & paths["motion_vectors"].keys(), key=lambda wh: wh[0] * wh[1])
        if common:
            w, h = common[0]
            depth_arr = beauty.decode_depth(paths["depth"][(w, h)].read_bytes(), w, h)
            mv_path = paths["motion_vectors"][(w, h)]
            dyn_mask = read_frame.read_dynamic_mask({"file": mv_path.name, "size": [w, h]}, mv_path)
            t_res = translucent_qc.score_arrays(depth_arr, dyn_mask)
            translucent_info = {
                "lap_frac_005": t_res["lap_frac_005"],
                "depth_cb_mean": t_res["depth_cb_mean"],
                "dyn_area_frac": t_res["dyn_area_frac"],
                "interior_pixels": t_res["interior_pixels"],
                "depth_dyn_p90": t_res["depth_dyn_p90"],
                "tier": f"{w}x{h}",
                "translucent": t_res["translucent"],
            }
            if t_res["translucent"]:
                tags.append(translucent_qc.TAG_TRANSLUCENT)
                stats["reasons"].append(
                    f"{translucent_qc.TAG_TRANSLUCENT}: lap_frac_005={t_res['lap_frac_005']:.4f} >= {translucent_qc.DEFAULT_THRESHOLD:g}"
                )
    layer = _ui_layer_qc(replay, paths, top_first=False)
    out = {
        **stats,
        "keep": keep and not stats["reasons"],
        "fence_ok": replay["fence_ok"],
        "unreplayed": skipped,
        "native_history": history,
        "tone_check": diagnostic,
        "rebind": replay.get("rebind"),
        "source": path,
    }
    if translucent_info is not None:
        out["translucent"] = translucent_info
        out["tags"] = tags
    if layer:
        out["ui_layer"] = layer
    return out


UI_LAYER_NOTE = "ui_layer（只有界面的一层）："   # 工具生成的那条 limitations 的开头


def ui_layer_note(frames):
    """有界面层的版本: 这一版的帧贴回实测 (ui_matte.summarize) 和写进 limitations 的一条 (编码、贴回公式、实测)。舍入只解释
    半透明处差在 ui_matte.TRANSLUCENT_MAX 以内的; 不透明处不一样、半透明处差得更多的单独写出来, 说这些像素上贴回不可信,
    不归到舍入 (12-15 波 10: 差到 79 的是发光界面在白底上被夹, 写成舍入误导了需求方)。"""
    compared = [f for f in frames if (f.get("qc") or {}).get("ui_layer")]
    rows = [r for f in compared for r in f["qc"]["ui_layer"].values()]
    if not rows:
        return None
    m = ui_matte.summarize(rows)
    n = m["counts"]
    pct = lambda x: "无" if x is None else f"{x * 100:.3f}%".replace(".000%", "%")

    def share(part, whole):   # 不是正好 0 或全部的, 不显示成 0% 或 100%; 计数之比超过 1 的照实写
        if not whole:
            return "无"
        x = part / whole
        return ("100%" if part == whole else "0%" if not part else ">99.999%" if 0.99999 < x < 1 else "<0.001%" if x < 0.00001
                else pct(x))
    text = (f"{UI_LAYER_NOTE}RGBA8，从上往下。RGB = 预乘过 α 的界面颜色（界面叠在透明黑底上的结果），A = 界面的不透明度"
            f"（和叠在不透明白底上的那次重画对比测得）；贴回：out = RGB + round(tonemapped ×（255 − A）/ 255)。"
            f"本版有界面层的 {len(compared)} 帧（{m['tiers']} 档）贴回和 ui 比："
            f"A = 255 的像素逐字节一样 {share(n['opaque_exact'], n['opaque'])}，半透明像素（占界面 {share(n['translucent'], n['ui_pixels'])}）"
            f"差 ≤{ui_matte.TRANSLUCENT_MAX} 的 {share(n['translucent_within'], n['translucent'])}、最大差 {n['translucent_max_diff']}；"
            f"全画面逐字节一样 {share(n['exact'], n['pixels'])}、差 ≤1 的 {share(n['within_1'], n['pixels'])}、最大差 {m['max_diff']}（8 位）。")
    if m["from_ui_tiers"]:   # 层记了 A 怎么测的 (半透明一个都没有时没有比例, 计数照写)
        whole = n["recorded_translucent"]
        # 按 ui 拟合的单帧单档最高 (12-16 lead: 闸只算 fitted 的整版汇总, 单帧最高照样报)。层的 fitted 含拟合后 A 成了 0 的
        # 像素 (不在半透明里), 所以是两个计数之比, 可以超过 1; 只在有半透明像素的档里比, 没有的档另报计数
        recorded = [(f.get("frame"), tier, r) for f in compared for tier, r in f["qc"]["ui_layer"].items() if "from_ui" in r]
        top = max(((r.get("fitted", 0) / r["translucent"], frame, tier, r) for frame, tier, r in recorded if r["translucent"]),
                  key=lambda x: x[0], default=None)
        bare = [r.get("fitted", 0) for _, _, r in recorded if not r["translucent"] and r.get("fitted", 0)]
        ratio = lambda part: f"，是半透明像素数的 {share(part, whole)}" if whole else ""
        most = ""
        if top:
            k, t = top[3].get("fitted", 0), top[3]["translucent"]
            m["fitted_max"] = {"frame": top[1], "tier": top[2], "fitted": k, "translucent": t}
            most += f"；单帧单档最高：帧 {top[1]}，{top[2]}，拟合 {k} 个、半透明 {t} 个（{share(k, t)}）"
        if bare:
            m["fitted_without_translucent"] = {"tiers": len(bare), "fitted": sum(bare)}
            most += f"；另有 {len(bare)} 档没有半透明像素，拟合了 {sum(bare)} 个（A 都成了 0）"
        text += (f"有记录的档（{m['from_ui_tiers']}/{m['tiers']}）最后是半透明的像素共 {whole} 个，"
                 f"其中白底三个通道均达到 255 的 {n['white_clipped']} 个（{share(n['white_clipped'], whole)}）。"
                 f"A 由 ui 反推（ui = RGB + tonemapped ×（255 − A）/ 255）的像素 {n['from_ui']} 个{ratio(n['from_ui'])}；"
                 f"按 ui 拟合（界面在底上不是普通叠加，比如发光在白底上中途被夹）的像素 {n['fitted']} 个{ratio(n['fitted'])}"
                 + most + "。"
                 "这两项可以重叠（拟合的像素一般也反推了 A），也都含反推或拟合后 A 成了 0 的像素（几乎纯发光，不算半透明），"
                 "所以和半透明像素数之比可以超过 100%。只反推了 A、没有拟合的像素，颜色仍是叠黑底重画的结果，贴回要三个通道各自"
                 "对上 ui；拟合的像素颜色和 A 都取自 ui，贴回本档成品等于 ui 是构造出来的，不是独立的检查。")
    untrusted = []
    if n["opaque_exact"] < n["opaque"]:
        bad = n["opaque"] - n["opaque_exact"]
        untrusted.append(f"A = 255 的像素有 {bad} 个（{share(bad, n['opaque'])}）和 ui 不一样")
    if n["translucent_within"] < n["translucent"]:
        over = n["translucent"] - n["translucent_within"]
        untrusted.append(f"另有 {over} 个（{share(over, n['translucent'])}）半透明像素差 >{ui_matte.TRANSLUCENT_MAX}"
                         f"（最大 {n['translucent_max_diff']}）")
    if untrusted:
        text += "；".join(untrusted) + "，在这些像素上 ui_layer 贴回不可信。半透明处差在 3 以内的是舍入："
    return {"frames": len(compared), "measured": m, "limitation": f"{text}{ui_matte.WHY_NOT_EXACT}。"}


def with_ui_layer_note(limitations, note):
    """limitations 里工具生成的界面层那一条 (模板沿用上一版的也算) 换成 note 的, 别的限制原样。"""
    kept = [x for x in limitations if not x.startswith(UI_LAYER_NOTE)]
    return [*kept, note["limitation"]] if note else kept


def burst_times(base, captured, count, *, csv_path=None):
    if isinstance(count, dict):   # 原神连拍的报告: burst 是汇总
        count = count["captured"]
    csv_path = Path(csv_path) if csv_path is not None else (base / "burst" / "index.csv")
    try:
        return capture_run.verify_burst_clock(csv_path, captured, count)
    except capture_run.CaptureRunError as exc:
        raise ValueError(str(exc)) from exc


def capture_frame(root, path, replay, entry, channels, heights, is_beauty, burst, scene, times, first, job_id=None, roles=None, top_first=False, samples=None, require_evidence=False, channel_formats=None, explicit_row_order=False, depth_convention=None, package=None, sparse_3d_menu=False):
    """One replay record: inventory (sizes and digests) and, for beauty, the per-frame QC decision."""
    job, number = job_id or root.name, replay["frame"]
    if replay.get("fence_ok") is not True:
        raise ValueError(f"{path}: failed readback fence")
    source = f"job:{job}:{path.relative_to(root).as_posix()}"
    if is_beauty and (replay.get("passes") or {}).get("tone_check"):
        # 诊断段 (原生档对照, 不进数据集): 不读 raw, 采集途中就能删它们的 raw (12-13 中心磁盘不够一轮多机位)
        return None, {"keep": False, "reasons": ["tone_check diagnostic"], "fence_ok": True, "tone_check": True,
                      "source": source, "job": job, "frame": number}
    if entry.get("broken"):   # gi_replay --segment-pairs 采集时这一帧拉回的和设备上的没核对上: 不收, 不读 raw
        return None, {"keep": False, "reasons": ["capture: local copy did not match the device"], "fence_ok": True,
                      "source": source, "job": job, "frame": number}
    evidence = entry.get("files")
    tiers, paths = inventory(
        root, path, replay, channels, heights, is_beauty, evidence if isinstance(evidence, dict) else None,
        job_id=job, roles=roles, top_first=top_first, samples=samples, require_evidence=require_evidence,
        channel_formats=channel_formats, explicit_row_order=explicit_row_order,
        depth_convention=depth_convention, package=package,
    )
    segment = path.name.removesuffix("_replay.json") if path.name.endswith("_replay.json") else path.parent.name
    frame = {"job": job, "frame": number, "scene": scene, "segment": segment, "tiers": tiers}
    if times:
        ts, dt = times[number]
        if times_differ(times, number, replay, entry):
            raise ValueError(f"{path}: present time differs from report or index.csv")
        frame.update(present_ns=ts, interval_ns=dt, elapsed_ns=ts - first)
    for key in ("engine_dt_s", "engine_smooth_dt_s", "engine_time_s"):
        val = replay.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and (val > 0 or key == "engine_time_s"):
            frame[key] = float(val)
    wall = replay.get("wall_ns")
    if isinstance(wall, int) and not isinstance(wall, bool) and wall > 0:
        frame["wall_ns"] = wall
    for key, length in (
        ("camera_view", 16),
        ("camera_proj", 16),
        ("camera_vp", 16),
        ("camera_pos", 3),
        ("camera_proj_params", 4),
        ("camera_zbuffer_params", 4),
    ):
        arr = replay.get(key)
        if (
            isinstance(arr, list)
            and len(arr) == length
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in arr)
        ):
            frame[key] = [float(x) for x in arr]
    cam_meta = replay.get("camera_meta")
    if isinstance(cam_meta, dict) and cam_meta.get("has_view") and cam_meta.get("has_proj"):
        frame["camera_meta"] = {
            k: cam_meta[k]
            for k in ("convention", "ubo_layout", "reverse_z", "camera_relative", "match_mode", "vp_err", "aspect", "jitter", "has_jitter")
            if k in cam_meta
        }
    cam_delta = replay.get("cam_delta")
    if isinstance(cam_delta, dict) and cam_delta.get("applied") is True:
        cd_out = {
            "mode": str(cam_delta.get("mode", "pair")),
            "applied": True,
        }
        for k in ("dx", "dy", "dz", "yaw_deg", "pitch_deg", "unit_scale"):
            v = cam_delta.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                cd_out[k] = float(v)
        for k, length in (
            ("perturbed_view", 16),
            ("perturbed_proj", 16),
            ("perturbed_vp", 16),
            ("perturbed_pos", 3),
        ):
            arr = cam_delta.get(k)
            if (
                isinstance(arr, list)
                and len(arr) == length
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in arr)
            ):
                cd_out[k] = [float(x) for x in arr]
        frame["cam_delta"] = cd_out
    decision = None
    if is_beauty:
        frame["qc"] = beauty_qc(source, replay, paths, heights, burst,
                                "warmup_of" in entry, bool(entry.get("segment_first")),
                                sparse_3d_menu=sparse_3d_menu)
        if "previous_of" in entry:
            frame["previous_of"] = entry["previous_of"]
        if "tags" in frame["qc"]:
            frame["tags"] = list(frame["qc"]["tags"])
        decision = {**frame["qc"], "job": job, "frame": number}
    elif "ui_layer" in paths and "tonemapped" in paths and "ui" in paths:
        tone_top = any(
            (m.get("tonemapped") or {}).get("row_order") == "top_first"
            for m in tiers.values()
        )
        layer = _ui_layer_qc(replay, paths, top_first=tone_top)
        if layer:
            frame["qc"] = {"keep": True, "reasons": [], "ui_layer": layer}
    return frame, decision


def _is_capture_report_doc(report):
    return capture_run.is_capture_report_doc(report)


def _discover_run_dirs(root):
    """Recursively enumerate capture run directories under root without following symlinks or descending into runs."""
    found = []
    if not root.is_dir():
        return found

    def _walk(parent):
        for child in sorted(parent.iterdir()):
            if child.is_symlink() or not child.is_dir() or child.name.startswith("."):
                continue
            if (child / capture_run.OWNERSHIP_FILE).exists() or (child / capture_run.MANIFEST_FILE).exists():
                found.append(child)
                continue
            rpath = child / "report.json"
            if rpath.is_file():
                try:
                    doc = read(rpath)
                except (OSError, ValueError):
                    doc = None
                if _is_capture_report_doc(doc):
                    found.append(child)
                    continue
            _walk(child)

    _walk(root)
    return found


def _select_capture_report(root, run_id=None, run_dir_name=None):
    root = Path(root).resolve()
    if isinstance(run_id, dict):
        run_dir_name = run_id.get("dir", run_dir_name)
        run_id = run_id.get("id")

    def _has_run_markers(d):
        return (d / capture_run.OWNERSHIP_FILE).exists() or (d / capture_run.MANIFEST_FILE).exists()

    def _try_owner_run_id(d):
        owner_path = d / capture_run.OWNERSHIP_FILE
        if not owner_path.is_file():
            return None
        try:
            owner = read(owner_path)
            return owner.get("run_id") if isinstance(owner, dict) else None
        except (OSError, ValueError):
            return None

    if run_dir_name is not None:
        rel_p = Path(run_dir_name)
        if rel_p.is_absolute() or not rel_p.parts or any(part in ("", ".", "..") for part in rel_p.parts):
            raise ValueError(f"{root}: invalid capture directory selector: {run_dir_name!r}")
        if any(part.startswith(".") for part in rel_p.parts):
            raise ValueError(
                f"{root}: hidden directory component not allowed in capture directory selector: {run_dir_name!r}"
            )
        cur = root
        for part in rel_p.parts:
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"{root}: symlink not allowed in capture directory selector: {run_dir_name!r}")
        chosen = cur.resolve()
        if not chosen.is_relative_to(root) or not chosen.is_dir():
            raise ValueError(f"{root}: selected capture directory not found: {run_dir_name!r}")
        if run_id is not None:
            if _has_run_markers(chosen):
                owner_rid = _try_owner_run_id(chosen)
                if owner_rid != run_id:
                    raise ValueError(
                        f"{chosen}: directory belongs to run_id {owner_rid!r}, not requested --run {run_id!r}"
                    )
            elif chosen.name != run_id and run_dir_name != run_id:
                raise ValueError(f"{chosen}: legacy directory name does not match --run {run_id!r}")
        report_file = chosen / "report.json"
        if not report_file.is_file():
            raise ValueError(f"{chosen}: missing report.json for selected capture directory {run_dir_name!r}")
        report = read(report_file)
        if not _is_capture_report_doc(report):
            raise ValueError(f"{report_file}: not a valid replay capture report")
        return report_file, report

    subdirs = _discover_run_dirs(root)

    if run_id is not None:
        matched = []
        for d in subdirs:
            if _has_run_markers(d):
                # Managed runs match strictly by authoritative capture_run.json run_id, never by directory name.
                if _try_owner_run_id(d) == run_id:
                    matched.append(d)
            else:
                rel_name = d.relative_to(root).as_posix()
                if d.name == run_id or rel_name == run_id:
                    matched.append(d)
                    continue
                rpath = d / "report.json"
                if not rpath.is_file():
                    continue
                try:
                    doc = read(rpath)
                except (OSError, ValueError):
                    continue
                if _is_capture_report_doc(doc) and doc.get("run_id") == run_id:
                    matched.append(d)
        if len(matched) != 1:
            found = [
                f"{d.relative_to(root).as_posix()}(run_id={_try_owner_run_id(d)})"
                for d in subdirs
                if _has_run_markers(d) or (d / "report.json").is_file()
            ]
            raise ValueError(f"{root}: --run {run_id!r} matched {len(matched)} capture runs; found {found}")
        chosen = matched[0]
        report_file = chosen / "report.json"
        if not report_file.is_file():
            raise ValueError(f"{chosen}: missing report.json for selected capture run {run_id!r}")
        report = read(report_file)
        if not _is_capture_report_doc(report):
            raise ValueError(f"{report_file}: not a valid replay capture report")
        return report_file, report

    candidates = []
    cached_reports = {}
    for d in subdirs:
        if _has_run_markers(d):
            candidates.append(d)
            continue
        rpath = d / "report.json"
        if not rpath.is_file():
            continue
        doc = read(rpath)
        if _is_capture_report_doc(doc):
            candidates.append(d)
            cached_reports[d] = (rpath, doc)

    if len(candidates) != 1:
        found = [d.relative_to(root).as_posix() for d in candidates]
        hint = "; pass --run <run_id> or a specific run directory" if len(candidates) > 1 else ""
        raise ValueError(f"{root}: expected one replay capture run, found {len(candidates)} ({found}){hint}")
    chosen = candidates[0]
    if chosen in cached_reports:
        return cached_reports[chosen]
    report_file = chosen / "report.json"
    if not report_file.is_file():
        raise ValueError(f"{chosen}: capture run has ownership/manifest markers but no report.json")
    report = read(report_file)
    if not _is_capture_report_doc(report):
        raise ValueError(f"{report_file}: not a valid replay capture report")
    return report_file, report


def capture(root, game_id, scene_name, include_rejected, workers=1, job_id=None, run_id=None, keep_composited_ui=False, sparse_3d_menu=False):
    root = Path(root).resolve()
    job = job_id or root.name
    report_file, report = _select_capture_report(root, run_id=run_id)
    base = report_file.parent
    is_beauty = "pkg" in report
    package = report["pkg" if is_beauty else "package"]
    if not is_beauty and package in (YH_PACKAGE, ROCO_PACKAGE, GI_PACKAGE) and report.get("burst"):
        if report.get("error"):
            raise ValueError(f"{report_file}: refusing to publish failed capture: {report['error']}")
        if report.get("restored") is not True:
            raise ValueError(f"{report_file}: refusing to publish capture without restored=true")
    verified_run = capture_run.load_verified_run(base, report=report)
    # Platform game IDs can also be logical catalog slugs, distinct from the Android package.
    if "." in game_id and package != game_id:
        raise ValueError(f"{report_file}: package {package} differs from template game_id")
    scene = scene_name or report.get("scene") or report.get("batch", {}).get("scene")
    if not scene:
        raise ValueError(f"{report_file}: pass --scene for captures without a scene label")
    render = None
    roles = None
    top_first = False
    explicit_row_order = False
    samples = None
    channel_formats = None
    depth_convention = report.get("depth_convention")
    if depth_convention is not None:
        if not isinstance(depth_convention, str) or depth_convention not in DEPTH_CONVENTIONS:
            raise ValueError(f"{report_file}: unsupported depth_convention {depth_convention!r}")
    if is_beauty:
        if not beauty.HAVE_NP:
            raise ValueError("beauty QC requires NumPy and Pillow")
        heights = [int(h) for h in str(report["heights"]).split(",")]
        channels = beauty_channels(report["props"])   # 层按 framedump_beauty_read 读回的通道
    burst = is_beauty and isinstance(report.get("burst"), dict)   # 原神连拍: 每帧的文件和 sha 在 burst_manifest.json
    if not is_beauty:
        if package in (YH_PACKAGE, ROCO_PACKAGE, GI_PACKAGE):
            if report.get("error"):
                raise ValueError(f"{report_file}: refusing to publish failed capture: {report['error']}")
            if (report.get("burst") and report.get("restored") is not True) or report.get("restored") is False:
                raise ValueError(f"{report_file}: refusing to publish capture without restored=true")
        heights = [int(h) for h in (report.get("height_tiers") or report["heights"])]
        if isinstance(report.get("attachment_roles"), dict):
            roles = {str(k): v for k, v in report["attachment_roles"].items()}
            channels = [c for c in CHANNELS if c in set(roles.values())]
        elif package == YH_PACKAGE:
            atts = [a.strip() for a in str(report.get("atts", "0,4")).split(",") if a.strip()]
            roles = {a: YH_DEFAULT_ATT_ROLES[a] for a in atts if a in YH_DEFAULT_ATT_ROLES}
            channels = [c for c in CHANNELS if c in set(roles.values())]
        else:
            channels = [
                c
                for c, k in [("tonemapped", "tone"), ("ui", "ui"), ("lit_hdr", "hdr"), ("depth", "depth")]
                if k in report.get("channels", ["hdr", "depth"])
            ]
        raw_row_order = report.get("row_order")
        if raw_row_order is None:
            top_first = (package == YH_PACKAGE)
            explicit_row_order = False
        elif raw_row_order in ("top_first", "bottom_first"):
            top_first = (raw_row_order == "top_first")
            explicit_row_order = True
        else:
            raise ValueError(f"{report_file}: unsupported row_order {raw_row_order!r}")
        samples = report.get("samples", 1 if package == YH_PACKAGE else None)
        if package == YH_PACKAGE or "channel_formats" in report:
            raw_cf = report.get("channel_formats")
            if raw_cf is not None and (not isinstance(raw_cf, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in raw_cf.items())):
                raise ValueError(f"{report_file}: channel_formats must be a string-to-string mapping")
            channel_formats = dict(YH_CHANNEL_FORMATS) if package == YH_PACKAGE else {}
            if raw_cf:
                channel_formats.update(raw_cf)
            for ch in channels:
                fmt = channel_formats.get(ch)
                if fmt is not None:
                    expected = read_frame.FORMATS.get(ch)
                    if expected and not fmt.startswith(expected):
                        raise ValueError(f"{report_file}: unsupported format {fmt!r} for channel {ch}")
                    if ch in ("depth", "right_depth"):
                        read_frame.depth_format_kind(fmt)
        if package == YH_PACKAGE and "tonemapped" in channels:
            owner_meta = (verified_run.get("owner") or {}).get("metadata") if verified_run is not None else None
            knob_maps = []
            if isinstance(report.get("extra_knobs"), dict):
                knob_maps.append(report["extra_knobs"])
            if isinstance(owner_meta, dict) and isinstance(owner_meta.get("extra_knobs"), dict):
                knob_maps.append(owner_meta["extra_knobs"])
            if any(_is_truthy_knob(km.get("framedump_replay_tone_ui")) for km in knob_maps):
                raise ValueError(f"{report_file}: refusing to publish capture with framedump_replay_tone_ui enabled")
            if any(_has_manual_tone_max_draws(km.get("framedump_replay_tone_max_draws")) for km in knob_maps):
                raise ValueError(
                    f"{report_file}: refusing to publish diagnostic capture with manual framedump_replay_tone_max_draws override"
                )
            if report.get("diagnostic_tone_override"):
                raise ValueError(f"{report_file}: refusing to publish diagnostic tone override capture")
        render = {
            "signature": report.get("pass_signature") or report["sig"],
            "samples": samples if samples is not None else report.get("samples", 1),
        }
        if report.get("source_size"):
            render["source_size"] = report["source_size"]
        chain = report.get("chain")
        if isinstance(chain, dict) and any(chain.values()):
            render["chain"] = {k: str(v) for k, v in chain.items() if v}
        if depth_convention:
            render["depth_convention"] = depth_convention
    if burst:
        if verified_run is not None:
            if "burst/burst_manifest.json" not in verified_run["files"]:
                raise ValueError(f"{base}: burst/burst_manifest.json is missing from capture_manifest.json")
            captured = read(verified_run["files"]["burst/burst_manifest.json"]["path"])["frames"]
        else:
            captured = read(base / "burst" / "burst_manifest.json")["frames"]
    else:
        captured = report.get("frames", report.get("batch", {}).get("frames", []))
    # gi_replay 批量每段先拉到 staging/<段>, 核对过才整个改名成 replay/<段>/ 并在报告里记 committed; 没收成的挪到
    # broken/<段>。这样的报告 (batch.staged) 只收已提交的段 (收的那一帧和它的前一帧), staging/ 和 broken/ 都不读
    staged = bool((report.get("batch") or {}).get("staged"))
    if report.get("batch"):   # 和采集提交前同一条规则: 全批 (不论收没收成) 有两段用到同一帧号, 分不清哪份是真的, 整批不发
        repeated = repeated_frames(captured)
        if repeated:
            raise ValueError(f"{report_file}: frames taken by more than one segment {repeated}")
    # A missed batch segment has a null frame and no replay sidecar. 分段暂存的报告只按已提交的段建索引
    reported = {}
    for f in (f for f in captured if f.get("committed")) if staged else captured:
        fnum = f.get("frame")
        if fnum is None and isinstance(f.get("replay"), dict):
            fnum = f["replay"].get("frame")
        if fnum is None:
            continue
        entry = dict(f)
        if "files" not in entry and isinstance(f.get("checks"), dict):
            entry["files"] = {
                name: {"bytes": info["bytes"], "sha256": info["sha256"]}
                for name, info in f["checks"].items()
                if isinstance(info, dict) and "bytes" in info and "sha256" in info
            }
        reported[int(fnum)] = entry
    clock, times, first = None, {}, None
    if report.get("burst"):
        clock_override = verified_run["clock_path"] if verified_run is not None else None
        if verified_run is not None and clock_override is None:
            raise ValueError(f"{base}: burst capture_manifest.json is missing required clock entry")
        csv_path, times = burst_times(base, reported, report["burst"], csv_path=clock_override)
        clock = f"job:{job}:{csv_path.relative_to(root).as_posix()}"
        first = next(iter(times.values()))[0]
    require_evidence = verified_run is not None
    if verified_run is not None:
        records = []
        vf_by_frame = {}
        for vf in verified_run["frames"]:
            replay_path = vf["replay_path"]
            replay = read(replay_path)
            if int(replay["frame"]) != vf["frame"]:
                raise ValueError(f"{replay_path}: frame {replay['frame']} differs from capture_manifest frame {vf['frame']}")
            for rrel in vf["raw_rels"]:
                if verified_run["files"][rrel]["path"].parent.resolve() != replay_path.parent.resolve():
                    raise ValueError(f"{replay_path}: manifest raw file {rrel} is not adjacent to its replay.json")
            vf_by_frame[vf["frame"]] = vf
            records.append((replay, replay_path))
        records.sort(key=lambda item: item[0]["frame"])
        if staged:
            staged_res = committed_frames(base / "replay")
            if staged_res is None:
                raise ValueError(f"{base}: batch.staged report has no committed_frames under replay/")
            _staged_root, staged_items = staged_res
            staged_map = {
                int(item["manifest"]["frame"]): Path(item["path"]).resolve()
                for item in staged_items
            }
            manifest_map = {int(r["frame"]): p.resolve() for r, p in records}
            if staged_map != manifest_map:
                raise ValueError(
                    f"{base}: committed_frames ({sorted(staged_map)}) differs from capture_manifest ({sorted(manifest_map)})"
                )
    elif staged:   # 已提交段的清单和读回由 committed_frames 按报告核过 (节点 QC 用同一个); 别的目录、别的段的同帧清单不参与
        replay, items = committed_frames(base / "replay")
        records = sorted(((item["manifest"], base / "replay" / Path(item["path"]).relative_to(replay)) for item in items),
                         key=lambda item: item[0]["frame"])
    else:
        records = sorted(((read(p), p) for p in base.rglob("*replay.json") if "broken" not in p.relative_to(base).parts[:-1]),
                         key=lambda item: item[0]["frame"])
        # gi_replay --segment-frames 拉回的段里前面的帧 (攒历史用): 清单 b<i>_w<k>_replay.json, 质检标 segment warm-up 不收。
        # 按拉回的文件认, 不按 report 的 segment: 12-08 第 4 局那一版只拉了每段最后一帧
        for replay, path in records:
            warm = re.fullmatch(r"(b\d+)_w\d+_replay\.json", path.name)
            if warm:
                reported[replay["frame"]] = {"warmup_of": warm.group(1)}
    # gi_replay --segment-pairs 拉回的段里收的那一帧的前一帧 (<段>_prev_replay.json): 按采集报告每段记的 previous 核对
    # (缺的、不是 N - 1 的都不发), 一起收, 标 previous_of 那一帧。报告没开 segment_pairs 时多出来的前一帧对不上报告, 下面报错
    if (report.get("batch") or {}).get("segment_pairs"):
        named = {path.name: replay for replay, path in records}
        if "motion_vectors" not in channels:
            raise ValueError(f"{report_file}: segment pairs need motion vectors, the capture did not read mv")
        for f in captured:
            if f.get("previous") is None or (staged and not f.get("committed")):
                continue
            prev, main = named.get(f"{f['label']}_prev_replay.json"), int(f["frame"])
            if prev is None or prev["frame"] != int(f["previous"]) or prev["frame"] != main - 1:
                raise ValueError(f"{base}: {f['label']} should have previous frame {f['previous']} of {main}, "
                                 f"found {prev and prev['frame']}")
            reported[prev["frame"]] = {"previous_of": main, "segment_first": bool(f.get("previous_is_segment_first")),
                                       **({"files": f["previous_files"]} if "previous_files" in f else {})}
    if verified_run is not None:
        report_frame_ids = set(reported)
        non_warmup_ids = set()
        for replay, replay_path in records:
            vf = vf_by_frame[int(replay["frame"])]
            entry = dict(reported.get(vf["frame"], {}))
            if vf["warmup_of"] is not None:
                entry["warmup_of"] = vf["warmup_of"]
            else:
                non_warmup_ids.add(vf["frame"])
            if vf.get("previous_of") is not None and entry.get("previous_of") != vf["previous_of"]:
                raise ValueError(
                    f"{replay_path}: capture_manifest previous_of {vf['previous_of']} differs from report {entry.get('previous_of')}"
                )
            report_files = entry.get("files")
            if isinstance(report_files, dict) and report_files != vf["raw_evidence"]:
                raise ValueError(f"{replay_path}: report files/digests differ from capture_manifest.json")
            entry["files"] = dict(vf["raw_evidence"])
            reported[vf["frame"]] = entry
        ids = [r["frame"] for r, _ in records]
        if not records or len(set(ids)) != len(ids) or (captured and non_warmup_ids != report_frame_ids):
            raise ValueError(f"{base}: capture_manifest frames missing, duplicated or inconsistent with report")
    else:
        ids = [r["frame"] for r, p in records]
        if not records or len(set(ids)) != len(ids) or (captured and set(ids) != set(reported)):
            raise ValueError(f"{base}: replay records missing, duplicated or inconsistent with report")
    if not is_beauty and package == YH_PACKAGE and "tonemapped" in channels:
        any_tone_draws = any(
            (isinstance(replay, dict) and "tone_draws" in replay)
            or (
                isinstance(reported.get(int(replay["frame"])), dict)
                and (
                    "tone_draws" in reported[int(replay["frame"])]
                    or (
                        isinstance(reported[int(replay["frame"])].get("replay"), dict)
                        and "tone_draws" in reported[int(replay["frame"])]["replay"]
                    )
                )
            )
            for replay, _ in records
        )
        for replay, replay_path in records:
            _validate_yh_tone_draws(
                replay,
                reported.get(int(replay["frame"]), {}),
                label=str(replay_path),
                require_present=any_tone_draws,
            )
    work = []
    for idx, (replay, path) in enumerate(records):
        entry = reported.get(replay["frame"], {})
        if burst and idx == 0 and not entry.get("segment_first"):
            entry = {**entry, "segment_first": True}
        work.append(
            (root, path, replay, entry, channels, heights, is_beauty, burst, scene, times, first, job, roles, top_first, samples, require_evidence, channel_formats, explicit_row_order, depth_convention, package, sparse_3d_menu)
        )
    if workers > 1:   # 长连拍上千帧: 逐帧核对 sha 和 QC 分到多个进程, 结果按帧号顺序
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(capture_frame, *zip(*work), chunksize=4))
    else:
        results = [capture_frame(*item) for item in work]
    drop_composited_ui = not (keep_composited_ui or bool(report.get("keep_composited_ui")))
    frames, decisions = [], []
    for frame, decision in results:
        if decision is not None:
            decisions.append(decision)
            if not decision["keep"] and not include_rejected or frame is None:   # 诊断段没有清单条目
                continue
        if drop_composited_ui and frame is not None:
            for members in frame["tiers"].values():
                if "ui_layer" in members and "ui" in members:
                    members.pop("ui", None)
        frames.append(frame)
    return frames, decisions, render, clock, package


DEDUPE_LUMA, DEDUPE_FLOOR = 116.0, 40.0


def dedupe_image(rgb):
    """去重比的图: 最低档成品色 (H, W, 3 或 4) 取半分辨率, 再乘 116 / max(这一帧的平均亮度, 40)。
    不归一化时暗的画面 (夜里, 贴着岩壁的近景) 换了机位平均差也小, 会被当成重复 (12-11: 新采的夜里帧四成被这样去掉);
    116 是白天帧平均亮度的中位数, 40 是下限, 免得把很暗的画面里的噪声放大。两帧只要行序一致就能比。"""
    import numpy as np

    image = np.asarray(rgb)[::2, ::2, :3].astype(np.float32)
    return image * (DEDUPE_LUMA / max(float(image.mean()), DEDUPE_FLOOR))


def near_duplicates(frames, roots, threshold):
    """原神批量每局都从同一出生点起步, 机位会撞。按清单顺序贪心去重: 和已收的每一帧比 dedupe_image 的平均绝对差
    (亮度归一化后的 0–255), 最近的一帧也不到阈值就不收, 每组近乎重复的机位留最早的一帧。返回 {(作业, 帧): (作业, 帧, 差)}。"""
    import numpy as np

    kept, small, dropped = [], [], {}
    for frame in frames:
        tiers = frame["tiers"].values()
        has_tone = any("tonemapped" in t for t in tiers)
        ch = "tonemapped" if has_tone else "lit_hdr"
        art = min((t[ch] for t in frame["tiers"].values() if ch in t), key=lambda a: a["size"][1])
        _, job, rel = art["path"].split(":", 2)
        w, h = art["size"]
        raw = (roots[job] / rel).read_bytes()
        if ch == "tonemapped":
            arr = np.frombuffer(raw, np.uint8).reshape(h, w, 4)
            rgb = arr if art.get("row_order") == "top_first" else arr[::-1]
        else:
            lit = beauty.decode_rgba16f(raw, w, h) if art.get("format", "").startswith("R16G16B16A16_SFLOAT") else beauty.decode_lit(raw, w, h)
            rgb = beauty.tonemap_png(lit[::-1] if art.get("row_order") == "top_first" else lit)
        image = dedupe_image(rgb)
        if small:
            diffs = [float(np.abs(image - other).mean()) for other in small]
            nearest = min(range(len(diffs)), key=diffs.__getitem__)
            if diffs[nearest] < threshold:
                dropped[frame["job"], frame["frame"]] = (kept[nearest]["job"], kept[nearest]["frame"], round(diffs[nearest], 2))
                continue
        kept.append(frame)
        small.append(image)
    return dropped


def reject_unpaired_previous(frames, qc):
    """前一帧 (previous_of) 跟着它那一帧走: 那一帧没收 (质检、排除、去重), 前一帧也不收。"""
    kept = {(f["job"], f["frame"]) for f in frames if f.get("qc", {}).get("keep", True)}
    decided = {(d["job"], d["frame"]): d for d in qc}
    for f in frames:
        key, main = (f["job"], f["frame"]), (f["job"], f.get("previous_of"))
        if "previous_of" in f and f["qc"]["keep"] and main not in kept:
            for item in (f["qc"], decided[key]):
                item["keep"] = False
                item["reasons"] = [*item["reasons"], f"previous_of {f['previous_of']} not kept"]


def link_previous(frames):
    """清单里的最终帧: 前一帧和它那一帧都在时两边互相记 (那一帧记 previous), 那一帧不在的前一帧不写进清单;
    返回清单的 previous_frames (都收了的对数和用法), 没有成对的帧时 None。检查清单 (带没收的帧) 也一样两边都在。"""
    present = {(f["job"], f["frame"]): f for f in frames}
    frames[:] = [f for f in frames if "previous_of" not in f or (f["job"], f["previous_of"]) in present]
    for f in frames:
        f.pop("previous", None)
    for f in frames:
        if "previous_of" in f:
            present[f["job"], f["previous_of"]]["previous"] = f["frame"]
    keep = lambda f: f.get("qc", {}).get("keep", True)
    pairs = [f for f in frames if "previous_of" in f]
    if not pairs:
        return None
    return {"pairs": sum(keep(f) and keep(present[f["job"], f["previous_of"]]) for f in pairs),
            "meaning": "previous_of = N 的帧是同一段里帧 N 的前一次呈现 (连续两帧), 帧 N 记 previous; 帧 N 的 motion_vectors "
                       "把它的像素对到前一帧: 像素 (x, y) 在前一帧的位置是 (x - R, y - G)。前一帧只拿来和帧 N 成对, 不当单独的样本; "
                       "它是段首时画质不按单独样本的标准 (qc.native_history)"}


def make_manifest(args):
    template = read(args.template)
    dataset = template["dataset"]
    frames, qc, sizes, formats, renderers, clocks = [], [], {}, {}, {}, []
    roots, selected_runs = parse_job_specs(args.job, getattr(args, "run_ids", None))
    packages = set()
    keep_excluded_as_tags = bool(getattr(args, "keep_excluded_as_tags", False))
    quality_ann_path = getattr(args, "quality_annotations", None)
    loaded_quality_ann = qa.load_quality_annotations(quality_ann_path) if quality_ann_path is not None else None
    missing_channel_reasons = {}
    has_template_mc = "missing_channels" in template and template["missing_channels"] is not None
    if has_template_mc:
        missing_channel_reasons.update(qa.validate_missing_channel_reasons(template["missing_channels"], allow_empty=False))
    cli_mc_reasons = getattr(args, "missing_channel_reasons", None)
    if cli_mc_reasons is not None:
        missing_channel_reasons.update(qa.load_missing_channel_reasons(cli_mc_reasons))
    require_mc_reasons = bool(getattr(args, "require_missing_channel_reasons", False))
    for job, root in roots.items():
        group, decisions, render, clock, package = capture(
            root, template["labels"]["game_id"], args.scene,
            bool(args.include_rejected or keep_excluded_as_tags), args.workers,
            job_id=job, run_id=selected_runs.get(job),
            keep_composited_ui=bool(getattr(args, "keep_composited_ui", False)),
            sparse_3d_menu=bool(getattr(args, "sparse_3d_menu", False)),
        )
        packages.add(package)
        if len(packages) != 1:
            raise ValueError(f"capture jobs contain different packages: {sorted(packages)}")
        frames.extend(group)
        qc.extend(decisions)
        if render:
            renderers[job] = render
        if clock:
            clocks.append(clock)
    excluded = read(args.exclude) if args.exclude else {}   # {"<作业>:<帧号>": 原因}: 帧本身过了 QC, 但已知有问题、登记时不收
    if excluded:
        for f in frames:
            key = f"{f['job']}:{int(f['frame'])}"
            if key in excluded:
                if "qc" in f:
                    f["qc"]["keep"] = False
                    f["qc"]["reasons"] = [*f["qc"].get("reasons", []), f"excluded: {excluded[key]}"]
                if keep_excluded_as_tags:
                    f["quality_pass"] = False
                    flags = list(f.get("quality_flags") or [])
                    if "manual_excluded" not in flags:
                        flags.append("manual_excluded")
                    f["quality_flags"] = flags
                    prev_reason = str(f.get("quality_reason_zh") or "").strip()
                    note_zh = f"人工标记：{excluded[key]}"
                    f["quality_reason_zh"] = f"{prev_reason}；{note_zh}" if prev_reason else note_zh
        for d in qc:
            key = f"{d['job']}:{int(d['frame'])}"
            if key in excluded:
                d["keep"] = False
                d["reasons"] = [*d.get("reasons", []), f"excluded: {excluded[key]}"]
        if not keep_excluded_as_tags:
            frames = [
                f for f in frames
                if (f["qc"].get("keep", True) if "qc" in f else f"{f['job']}:{int(f['frame'])}" not in excluded)
                or args.include_rejected
            ]
    if args.dedupe:
        dropped = near_duplicates([f for f in frames if f.get("qc", {}).get("keep", True) and "previous_of" not in f],
                                  roots, args.dedupe)
        for f in frames:
            key = (f["job"], f["frame"])
            if key in dropped:
                job, number, diff = dropped[key]
                if "qc" in f:
                    f["qc"]["keep"] = False
                    f["qc"]["reasons"] = [*f["qc"].get("reasons", []), f"near_duplicate of {job} f{number}: mean diff {diff} < {args.dedupe:g}"]
                if keep_excluded_as_tags:
                    f["quality_pass"] = False
                    flags = list(f.get("quality_flags") or [])
                    if "static_or_duplicate" not in flags:
                        flags.append("static_or_duplicate")
                    f["quality_flags"] = flags
                    prev_reason = str(f.get("quality_reason_zh") or "").strip()
                    note_zh = f"近重复帧（与 {job[:8]}-{number} 差异 {diff} < {args.dedupe:g}）"
                    f["quality_reason_zh"] = f"{prev_reason}；{note_zh}" if prev_reason else note_zh
        for d in qc:
            key = (d["job"], d["frame"])
            if key in dropped:
                job, number, diff = dropped[key]
                d["keep"] = False
                d["reasons"] = [*d.get("reasons", []), f"near_duplicate of {job} f{number}: mean diff {diff} < {args.dedupe:g}"]
        if not keep_excluded_as_tags:
            frames = [
                f for f in frames
                if (f["qc"].get("keep", True) if "qc" in f else (f["job"], f["frame"]) not in dropped) or args.include_rejected
            ]
    reject_unpaired_previous(frames, qc)
    if not keep_excluded_as_tags:
        frames = [f for f in frames if f.get("qc", {}).get("keep", True) or args.include_rejected]
    else:
        for f in frames:
            kept_flag = f.get("qc", {}).get("keep", True)
            f.setdefault("quality_flags", [])
            f.setdefault("quality_failed_gates", [])
            f.setdefault("quality_reason_zh", "")
            if not kept_flag:
                qc_reasons = [str(r) for r in (f.get("qc", {}).get("reasons") or [])]
                # Skip reasons already tagged by --exclude / --dedupe so we preserve compound QC rejections
                # (e.g. translucent / native_history / unpaired previous_of) without duplicating text.
                extra_qc_reasons = [
                    r for r in qc_reasons
                    if not r.startswith("excluded:") and not r.startswith("near_duplicate ")
                ]
                inferred_flags = []
                for r in extra_qc_reasons:
                    rl = r.lower()
                    if "translucent" in rl:
                        inferred_flags.append("translucent_occluder")
                    elif "native_history" in rl or "taa" in rl:
                        inferred_flags.append("taa_or_history_leak")
                    else:
                        inferred_flags.append("engine_replay_anomaly")
                if not inferred_flags and not f["quality_flags"]:
                    inferred_flags.append("engine_replay_anomaly")
                f["quality_flags"] = sorted(set(f["quality_flags"]) | set(inferred_flags))
                f["quality_pass"] = False
                cur_reason = str(f.get("quality_reason_zh") or "").strip()
                for r in extra_qc_reasons:
                    if r and r not in cur_reason:
                        cur_reason = f"{cur_reason}；{r}" if cur_reason else r
                f["quality_reason_zh"] = cur_reason
            elif "quality_pass" not in f:
                f["quality_pass"] = True
    previous = link_previous(frames)
    for frame in frames:
        for tier, members in frame["tiers"].items():
            sizes[tier] = next(iter(members.values()))["size"]
            formats.update({c: a["format"] for c, a in members.items()})
    if qc:
        save(args.out.parent / "release-qc.json", {"frames": qc, "kept": sum(r["keep"] for r in qc)})
    if not frames:
        raise ValueError("no eligible frames (see release-qc.json for beauty QC decisions)")
    counts = Counter(f["scene"] for f in frames)
    doc = {
        "schema": "hgamey/dataset-manifest@1",
        "dataset": dataset["name"],
        "version": dataset["version"],
        "game_id": template["labels"]["game_id"],
        "source_kind": "native_rerender",
        "pairing": "real",
        "scenes": list(counts),
        "scene_frame_counts": counts,
        "jobs": list(dict.fromkeys(f["job"] for f in frames)),
        "channels": {c: formats[c] for c in CHANNELS if c in formats},
        "tiers": dict(sorted(sizes.items(), key=lambda kv: kv[1][1])),
        "limitations": template.get("limitations", []),
        "frames": frames,
        "size_bytes": sum(a["bytes"] for f in frames for t in f["tiers"].values() for a in t.values()),
    }
    if previous:
        doc["previous_frames"] = previous
    note = ui_layer_note(frames)
    doc["limitations"] = with_ui_layer_note(doc["limitations"], note)
    if any(
        t.get("depth", {}).get("depth_convention") == "standard_z_gles"
        for f in frames
        for t in f["tiers"].values()
    ):
        if STANDARD_Z_LIMITATION not in doc["limitations"]:
            doc["limitations"] = [*doc["limitations"], STANDARD_Z_LIMITATION]
    if note:
        doc["ui_layer"] = note
    if renderers:
        if all(v == next(iter(renderers.values())) for v in renderers.values()):
            render = dict(next(iter(renderers.values())))
        else:
            render = {"by_job": renderers}
        if args.render_description:
            render["description"] = args.render_description
        all_top_first = all(
            a.get("row_order") == "top_first"
            for f in frames
            for t in f["tiers"].values()
            for a in t.values()
        )
        mask_1bpp = [c for c in ("dynamic_mask", "right_dynamic_mask") if c in formats]
        if mask_1bpp:
            mask_label = "/".join(mask_1bpp)
            raw_layout = (
                f"{mask_label} 为 1 字节/像素（R8_UNORM），其余 4 字节/像素，小端紧密打包，行序自上而下（top_first）。"
                if all_top_first
                else f"{mask_label} 为 1 字节/像素（R8_UNORM），其余 4 字节/像素，小端紧密打包，预览时垂直翻正。"
            )
        else:
            raw_layout = (
                "4 字节/像素，小端紧密打包，行序自上而下（top_first）。"
                if all_top_first
                else "4 字节/像素，小端紧密打包，预览时垂直翻正。"
            )
        doc["render"] = {**render, "raw_layout": raw_layout}
    if clocks:
        max_gap_s = getattr(args, "max_gap_s", translucent_qc.DEFAULT_MAX_GAP_S)
        is_gles_render = bool(renderers) and all(
            str(r.get("signature", "")).lower().startswith("gles") for r in renderers.values()
        )
        present_desc = (
            "设备单调时钟上的 eglSwapBuffers 调用时间"
            if packages == {ROCO_PACKAGE} or is_gles_render
            else "设备单调时钟上的 vkQueuePresentKHR 调用时间"
        )
        timing = {
            "unit": "ns",
            "present_ns": present_desc,
            "interval_ns": "距上一次呈现的时间，首帧参照连拍前的最后一次呈现",
            "elapsed_ns": "从本段首帧开始的时间",
            "source": clocks[0] if len(clocks) == 1 else clocks,
        }
        if max_gap_s is not None and float(max_gap_s) > 0:
            timing["segment_max_gap_s"] = float(max_gap_s)
        if any("engine_dt_s" in f for f in frames):
            timing["engine_dt_s"] = "引擎本帧时间步长（秒，浮点）"
        if any("engine_time_s" in f for f in frames):
            timing["engine_time_s"] = "引擎累计时间（秒，浮点）"
        if any("wall_ns" in f for f in frames):
            timing["wall_ns"] = "设备系统墙钟时间戳（纳秒，CLOCK_REALTIME）"
        doc["timing"] = timing
        doc["segments"] = translucent_qc.recompute_burst_segments(frames, max_gap_s=max_gap_s)
        if any("engine_time_s" in f for f in frames):
            import mv_dt_qc

            mono = mv_dt_qc.check_engine_time_monotonicity(frames)
            doc["timing"]["engine_time_monotonicity"] = mono
            if not mono["ok"]:
                warn_lines = mv_dt_qc.format_engine_time_warnings(mono)
                doc["timing"]["engine_time_warnings"] = warn_lines
                for w in warn_lines:
                    print(f"[WARN] {w}", file=sys.stderr)
    translucent_excluded = [
        {
            "name": f"{d['job'][:8]}-{d['frame']}",
            "job": d["job"],
            "frame": d["frame"],
            "split": None,
            "tags": list(d.get("tags") or [translucent_qc.TAG_TRANSLUCENT]),
            "reason": next(
                (r for r in (d.get("reasons") or []) if str(r).startswith(translucent_qc.TAG_TRANSLUCENT)),
                translucent_qc.TAG_TRANSLUCENT,
            ),
            "translucent_qc": d["translucent"],
        }
        for d in qc
        if isinstance(d.get("translucent"), dict) and d["translucent"].get("translucent")
    ]
    if translucent_excluded:
        doc["excluded_frames"] = translucent_excluded
        doc["translucent_qc"] = {
            "schema": "hgamey/translucent-qc@1",
            "method": "dynamic_mask_interior_depth_laplacian",
            "lap_eps": translucent_qc.DEFAULT_LAP_EPS,
            "threshold": translucent_qc.DEFAULT_THRESHOLD,
            "min_interior": translucent_qc.DEFAULT_MIN_INTERIOR,
            "tag": translucent_qc.TAG_TRANSLUCENT,
            "excluded_frames": len(translucent_excluded),
            "kept_frames": len(frames),
        }
    if loaded_quality_ann is not None:
        doc, _ = qa.apply_annotations_to_manifest(
            doc,
            loaded_quality_ann,
            missing_channel_reasons=missing_channel_reasons or None,
            require_missing_channel_reasons=require_mc_reasons,
            inplace=True,
        )
    else:
        channel_cov = qa.evaluate_channel_coverage(
            frames,
            missing_channel_reasons=missing_channel_reasons,
            declared_channels=list(doc["channels"].keys()),
        )
        unexplained_ch = channel_cov["unexplained_missing_channels"]
        if require_mc_reasons and unexplained_ch:
            raise ValueError(
                f"缺少标准 8 通道且未写明技术原因: {', '.join(unexplained_ch)}（请通过 template.missing_channels 或 --missing-channel-reasons 补齐原因）"
            )
        has_annotation_opts = bool(
            keep_excluded_as_tags or has_template_mc or cli_mc_reasons is not None or require_mc_reasons
        )
        if has_annotation_opts:
            doc["missing_channels"] = channel_cov["missing_channels"]
            # Stamp partial-frame unexplained baseline channel dropouts onto affected frames
            if keep_excluded_as_tags and unexplained_ch and channel_cov["partial_missing_indices"]:
                partial_bad_indices = {
                    fi for ch in unexplained_ch for fi in channel_cov["partial_missing_indices"].get(ch, [])
                }
                for idx, f in enumerate(frames):
                    if idx in partial_bad_indices:
                        qa._merge_frame_quality_fields(f, {
                            "pass": False,
                            "flags": ["missing_channel_unexplained"],
                            "failed_gates": ["CHANNEL_BASELINE"],
                            "reason_zh": f"CHANNEL_BASELINE：{qa.label_zh_for_tag('missing_channel_unexplained')}",
                        })
            # Always write explicit normalized per-frame quality_pass/quality_flags even when flagged_frames == 0
            for f in frames:
                if not isinstance(f, dict):
                    continue
                f_flags = sorted({str(x).strip() for x in (f.get("quality_flags") or []) if isinstance(x, str) and x.strip()})
                f_gates = sorted({str(x).strip() for x in (f.get("quality_failed_gates") or []) if isinstance(x, str) and x.strip()})
                f_reason = str(f.get("quality_reason_zh") or "").strip()
                f_pass = (f.get("quality_pass") if isinstance(f.get("quality_pass"), bool) else True) and (len(f_flags) == 0)
                f["quality_pass"] = f_pass
                f["quality_flags"] = f_flags
                f["quality_failed_gates"] = f_gates
                f["quality_reason_zh"] = f_reason
            meta_cov = qa.evaluate_metadata_completeness(frames)
            flagged = [f for f in frames if not f.get("quality_pass", True)]
            all_frame_flag_counts = {}
            all_frame_gates = set()
            for f in flagged:
                for fl in (f.get("quality_flags") or []):
                    all_frame_flag_counts[fl] = all_frame_flag_counts.get(fl, 0) + 1
                for fg in (f.get("quality_failed_gates") or []):
                    all_frame_gates.add(fg)
            ds_level_tags = ["missing_channel_unexplained"] if unexplained_ch else []
            all_flags = sorted(set(all_frame_flag_counts) | set(ds_level_tags))
            ds_passed = (len(flagged) == 0) and (not unexplained_ch)
            verdict_str = "PASS" if len(flagged) == 0 else "FAIL"
            summary_zh = qa._rebuild_summary_after_reconcile(
                total_frames=len(frames),
                flagged_frames=len(flagged),
                verdict=verdict_str,
                failed_gates=sorted(all_frame_gates),
                incomplete_gates=[],
                pending_vlm_gates=[],
                all_frame_flags=all_frame_flag_counts,
                dataset_level_tags=set(ds_level_tags),
                missing_channels=channel_cov["missing_channels"],
                unexplained_ch=unexplained_ch,
                passed=ds_passed,
            )
            doc["quality_annotations"] = {
                "schema": qa.QUALITY_ANNOTATIONS_SCHEMA,
                "policy": qa.POLICY_ANNOTATE_NO_DROP,
                "passed": ds_passed,
                "verdict": verdict_str,
                "failed_gates": sorted(all_frame_gates),
                "incomplete_gates": [],
                "pending_vlm_gates": [],
                "tags": all_flags,
                "dataset_level_tags": ds_level_tags,
                "baseline_channels": channel_cov["baseline_channels"],
                "present_channels": channel_cov["present_channels"],
                "missing_channels": channel_cov["missing_channels"],
                "unexplained_missing_channels": unexplained_ch,
                "missing_engine_time_frames": meta_cov["missing_engine_time_frames"],
                "missing_camera_pos_frames": meta_cov["missing_camera_pos_frames"],
                "total_frames": len(frames),
                "passed_frames": len(frames) - len(flagged),
                "flagged_frames": len(flagged),
                "matched_frames": len(frames),
                "manifest_total_frames": len(frames),
                "summary_zh": summary_zh,
            }
    save(args.out, doc)
    print(f"{args.out}: {len(frames)} frames, {doc['size_bytes']} raw bytes")
