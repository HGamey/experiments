#!/usr/bin/env python3
"""UE5 (YH / com.hottagames.yh.laohu) Vulkan frameaudit probe and GPU pass-signature analyzer.

Decoupled from Genshin-specific gi_enter (unlike fa_probe.py). Supports two modes:
  1. Online device capture: launches com.hottagames.yh.laohu under a managed
     `phonefarm gray-layer session --mode frameaudit --keep-prop`, enters the 3D world,
     triggers `debug.knobs.frameaudit_go`, pulls `knobs_frameaudit.json`, restores device
     state, and emits `analysis.json` with exact GPU pass signatures and depth VkFormat.
  2. Offline analysis (`--analyze <knobs_frameaudit.json>`): parses an existing frameaudit
     JSON without touching any device.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adb_root  # noqa: E402
import gi_replay as replay  # noqa: E402
import yh_replay  # noqa: E402

PACKAGE = yh_replay.PACKAGE

# Vulkan VkFormat numeric enum IDs (https://docs.vulkan.org/refpages/latest/refpages/source/VkFormat.html)
VK_FORMAT_NAMES = {
    23: "R8G8B8_UNORM",
    37: "R8G8B8A8_UNORM",
    43: "R8G8B8A8_SRGB",
    44: "B8G8R8A8_UNORM",
    50: "B8G8R8A8_SRGB",
    64: "A2B10G10R10_UNORM_PACK32",
    77: "R16G16_UNORM",
    83: "R16G16_SFLOAT",
    97: "R16G16B16A16_SFLOAT",
    122: "B10G11R11_UFLOAT_PACK32",
    124: "D16_UNORM",
    125: "X8_D24_UNORM_PACK32",
    126: "D32_SFLOAT",
    127: "S8_UINT",
    128: "D16_UNORM_S8_UINT",
    129: "D24_UNORM_S8_UINT",
    130: "D32_SFLOAT_S8_UINT",
}
DEPTH_VK_FORMATS = frozenset({124, 125, 126, 128, 129, 130})
SUPPORTED_DEPTH_VK_FORMATS = frozenset({126, 129, 130})
HDR_VK_FORMATS = frozenset({97, 122})
LDR_RGBA_VK_FORMATS = frozenset({37, 43, 44, 50})
GBUF_COLOR_VK_FORMATS = frozenset({37, 43, 64})
# Vulkan VkAttachmentStoreOp numeric enum IDs
STORE_OP_NAMES = {0: "STORE", 1: "DONT_CARE", 1000301000: "NONE"}
HEX_SIG_RE = re.compile(r"^[0-9a-fA-F]{8,16}$")

# Fixed attachment-index -> expected format set for yh_replay.YH_ATT_ROLES
YH_REPLAY_ROLE_FORMATS = {
    0: HDR_VK_FORMATS,
    1: frozenset({64}),
    2: frozenset({37}),
    3: frozenset({43}),
    4: DEPTH_VK_FORMATS,
}


def vk_format_label(fmt_id):
    name = VK_FORMAT_NAMES.get(fmt_id)
    return f"{name}({fmt_id})" if name else f"VK_FORMAT_{fmt_id}({fmt_id})"


def _require_dict(val, path):
    if not isinstance(val, dict):
        raise ValueError(f"invalid frameaudit JSON at {path}: expected object, got {type(val).__name__}")
    return val


def _require_list(val, path):
    if not isinstance(val, list):
        raise ValueError(f"invalid frameaudit JSON at {path}: expected list, got {type(val).__name__}")
    return val


def _opt_int(d, key, path, *, required=False):
    if key not in d or d[key] is None:
        if required:
            raise ValueError(f"invalid frameaudit JSON at {path}: missing integer field {key!r}")
        return None
    v = d[key]
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"invalid frameaudit JSON at {path}.{key}: expected int, got {type(v).__name__}")
    return v


def _iter_passes(frame, frame_path):
    out = []
    submits = _require_list(frame.get("submits", []), f"{frame_path}.submits")
    for si, sub in enumerate(submits):
        sub_d = _require_dict(sub, f"{frame_path}.submits[{si}]")
        cbs = _require_list(sub_d.get("cbs", []), f"{frame_path}.submits[{si}].cbs")
        for ci, cb in enumerate(cbs):
            cb_d = _require_dict(cb, f"{frame_path}.submits[{si}].cbs[{ci}]")
            evs = _require_list(cb_d.get("ev", []), f"{frame_path}.submits[{si}].cbs[{ci}].ev")
            for ei, ev in enumerate(evs):
                ev_d = _require_dict(ev, f"{frame_path}.submits[{si}].cbs[{ci}].ev[{ei}]")
                if ev_d.get("k") == "pass":
                    ev_path = f"{frame_path}.submits[{si}].cbs[{ci}].ev[{ei}]"
                    atts = _require_list(ev_d.get("att", []), f"{ev_path}.att")
                    for ai, a in enumerate(atts):
                        _require_dict(a, f"{ev_path}.att[{ai}]")
                    out.append((si, ev_d, ev_path))
    return out


def _draws(ev):
    dr = _opt_int(ev, "dr", "pass") or 0
    dri = _opt_int(ev, "dri", "pass") or 0
    return dr + dri


def _sig_clean(ev, path, *, required=False):
    raw = ev.get("sig")
    if raw is None or raw == "":
        if required:
            raise ValueError(f"invalid frameaudit JSON at {path}: missing pass signature 'sig'")
        return ""
    if not isinstance(raw, str):
        raise ValueError(f"invalid frameaudit JSON at {path}.sig: expected string, got {type(raw).__name__}")
    s = raw.strip()
    if required and not HEX_SIG_RE.fullmatch(s):
        raise ValueError(f"invalid frameaudit JSON at {path}.sig: expected 8-16 hex chars, got {raw!r}")
    return s


def _sig8(ev, path="pass"):
    s = _sig_clean(ev, path, required=False)
    return s[:8] if HEX_SIG_RE.fullmatch(s) else None


def _is_full_landscape(ev, main_w, main_h):
    return (_opt_int(ev, "w", "pass") or 0) == main_w and (_opt_int(ev, "h", "pass") or 0) == main_h


def analyze_frameaudit(doc):
    """Extract UE5 YH pass signatures, deferred architecture, tonemap mode, and depth VkFormat."""
    doc = _require_dict(doc, "root")
    frames = _require_list(doc.get("frames"), "frames")
    if not frames:
        raise ValueError("invalid frameaudit JSON at frames: contains no frames")
    fr_idx = len(frames) - 1
    fr_path = f"frames[{fr_idx}]"
    fr = _require_dict(frames[-1], fr_path)
    passes = _iter_passes(fr, fr_path)
    if not passes:
        raise ValueError(f"invalid frameaudit JSON at {fr_path}: contains no render passes")

    diag = doc.get("diag")
    if diag is not None and not isinstance(diag, dict):
        raise ValueError(f"invalid frameaudit JSON at diag: expected object, got {type(diag).__name__}")
    submit2 = diag.get("submit2") if (isinstance(diag, dict) and "submit2" in diag) else doc.get("submit2")

    # 1. Identify main 3D deferred pass across BOTH TBDR single-pass (sp>=3) and explicit multi-pass (sp==1).
    #    Rank all candidates jointly so a tiny sp=3 helper pass cannot outrank a real full-res main pass.
    candidates = []
    for idx, (si, ev, ev_path) in enumerate(passes):
        atts = ev.get("att") or []
        fmts = [_opt_int(a, "f", f"{ev_path}.att[{ai}]") or 0 for ai, a in enumerate(atts)]
        has_depth = any(f in DEPTH_VK_FORMATS for f in fmts)
        has_gbuf = sum(1 for f in fmts if f in GBUF_COLOR_VK_FORMATS) >= 2
        w = _opt_int(ev, "w", ev_path) or 0
        h = _opt_int(ev, "h", ev_path) or 0
        if not has_depth or not has_gbuf or len(atts) < 4 or w < 320 or h < 200:
            continue
        sp = _opt_int(ev, "sp", ev_path) or 1
        if sp >= 3 and any(f in HDR_VK_FORMATS for f in fmts):
            arch = "tbdr_single_pass_deferred"
        elif sp == 1:
            arch = "explicit_multipass_deferred"
        else:
            continue
        prims = _opt_int(ev, "prims", ev_path) or 0
        draws = _draws(ev)
        score = (1 if (w * h >= 480 * 240) else 0, draws, prims, w * h, 1 if sp >= 3 else 0)
        candidates.append((score, idx, si, ev, ev_path, arch))

    if not candidates:
        raise ValueError("could not identify UE5 main 3D deferred pass in knobs_frameaudit.json")

    candidates.sort(key=lambda item: item[0], reverse=True)
    _, main_idx, _, main_ev, main_path, architecture = candidates[0]
    main_sig = _sig_clean(main_ev, main_path, required=True)[:16]
    main_w = _opt_int(main_ev, "w", main_path, required=True)
    main_h = _opt_int(main_ev, "h", main_path, required=True)
    main_atts = main_ev.get("att") or []

    warnings = []
    fullres_cands = [c for c in candidates if c[0][0] == 1 and c[1] != main_idx]
    if fullres_cands:
        alt_sigs = sorted({_sig_clean(c[3], c[4])[:8] for c in fullres_cands if _sig_clean(c[3], c[4])})
        if alt_sigs:
            warnings.append(f"Multiple full-res deferred main-pass candidates seen ({alt_sigs}); selected {main_sig[:8]}")

    # 2. Inspect EVERY attachment dynamically (never hardcode indices 1..3 or 0,4; never default missing st to STORE).
    att_summary = []
    hdr_indices = []
    gbuf_indices = []
    gbuf_non_store = []
    depth_info = None
    lit_format = None
    missing_st_indices = []
    att_st_by_idx = {}
    att_fmt_by_idx = {}

    for ai, a in enumerate(main_atts):
        a_path = f"{main_path}.att[{ai}]"
        fid = _opt_int(a, "f", a_path) or 0
        lo = _opt_int(a, "lo", a_path)
        st_raw = _opt_int(a, "st", a_path)
        if st_raw is None:
            st_name = "UNKNOWN"
            missing_st_indices.append(ai)
        else:
            st_name = STORE_OP_NAMES.get(st_raw, f"UNKNOWN({st_raw})")
        att_st_by_idx[ai] = st_raw
        att_fmt_by_idx[ai] = fid
        att_summary.append({
            "index": ai,
            "vk_format": fid,
            "format_name": vk_format_label(fid),
            "load_op": lo,
            "store_op": st_name,
            "is_input": bool(a.get("in")),
        })
        if fid in HDR_VK_FORMATS:
            hdr_indices.append(ai)
            if lit_format is None:
                lit_format = vk_format_label(fid)
        elif fid in DEPTH_VK_FORMATS:
            if depth_info is None:
                supported = fid in SUPPORTED_DEPTH_VK_FORMATS
                override = None
                if fid == 126:
                    override = "D32_SFLOAT(126) depth aspect"
                elif fid == 130:
                    override = "D32_SFLOAT_S8_UINT(130) depth aspect"
                depth_info = {
                    "attachment_index": ai,
                    "vk_format": fid,
                    "format_name": vk_format_label(fid),
                    "store_op": st_name,
                    "readable": (st_raw == 0),
                    "supported_by_pipeline": supported,
                    "depth_format_arg": override,
                }
        elif fid in GBUF_COLOR_VK_FORMATS:
            gbuf_indices.append(ai)
            if st_raw != 0:
                gbuf_non_store.append(ai)

    if missing_st_indices:
        warnings.append(
            f"Main pass attachment(s) {missing_st_indices} missing storeOp ('st'); cannot assume STORE"
        )

    # 3. Scan subsequent full-res landscape passes for decal/light (if explicit), MV, TAA, pretone/tone, UI.
    decal_sig = None
    light_sig = None
    mv_sig = None
    mv_format = None
    taa_sig = None
    pretone_sig = None
    pretone_format = None
    tone_sig = None
    tone_format = None
    ui_sig = None
    ui_format = None

    post_passes = []
    for idx in range(main_idx + 1, len(passes)):
        si, ev, ev_path = passes[idx]
        if not _is_full_landscape(ev, main_w, main_h):
            continue
        post_passes.append((idx, si, ev, ev_path))

    after_lighting_pos = 0
    if architecture == "explicit_multipass_deferred":
        for pos, (_, _, ev, ev_path) in enumerate(post_passes):
            atts = ev.get("att") or []
            fmts = [_opt_int(a, "f", f"{ev_path}.att[{ai}]") or 0 for ai, a in enumerate(atts)]
            if (
                decal_sig is None
                and len(atts) >= 4
                and sum(1 for f in fmts if f in GBUF_COLOR_VK_FORMATS) >= 2
                and any(_opt_int(a, "lo", f"{ev_path}.att[{ai}]") == 0 for ai, a in enumerate(atts))
            ):
                decal_sig = _sig8(ev, ev_path)
                after_lighting_pos = pos + 1
            elif light_sig is None and len(atts) >= 1 and fmts[0] in HDR_VK_FORMATS and any(f in DEPTH_VK_FORMATS for f in fmts):
                light_sig = _sig8(ev, ev_path)
                lit_format = vk_format_label(fmts[0])
                after_lighting_pos = pos + 1
                break

    mv_pos = after_lighting_pos
    for pos in range(after_lighting_pos, len(post_passes)):
        _, _, ev, ev_path = post_passes[pos]
        atts = ev.get("att") or []
        fmts = [_opt_int(a, "f", f"{ev_path}.att[{ai}]") or 0 for ai, a in enumerate(atts)]
        if len(fmts) >= 1 and fmts[0] in (77, 83):
            mv_sig = _sig8(ev, ev_path)
            mv_format = vk_format_label(fmts[0])
            mv_pos = pos + 1
            break

    post_taa_pos = mv_pos
    for pos in range(mv_pos, len(post_passes)):
        _, _, ev, ev_path = post_passes[pos]
        atts = ev.get("att") or []
        fmts = [_opt_int(a, "f", f"{ev_path}.att[{ai}]") or 0 for ai, a in enumerate(atts)]
        if len(fmts) == 1 and fmts[0] == 97 and _draws(ev) == 1:
            taa_sig = _sig8(ev, ev_path)
            post_taa_pos = pos + 1
            break

    # Identify UI pass (first multi-draw full-res LDR pass after TAA/MV, or LOAD LDR pass after at least one single-draw pass).
    ui_pos = len(post_passes)
    seen_single_draw = False
    for pos in range(post_taa_pos, len(post_passes)):
        _, _, ev, ev_path = post_passes[pos]
        atts = ev.get("att") or []
        if len(atts) != 1:
            continue
        fid = _opt_int(atts[0], "f", f"{ev_path}.att[0]") or 0
        dr = _draws(ev)
        lo = _opt_int(atts[0], "lo", f"{ev_path}.att[0]")
        if fid in LDR_RGBA_VK_FORMATS and (dr >= 2 or (seen_single_draw and lo == 0)):
            ui_pos = pos
            ui_sig = _sig8(ev, ev_path)
            ui_format = vk_format_label(fid)
            break
        if dr == 1 and (fid == 23 or fid in LDR_RGBA_VK_FORMATS):
            seen_single_draw = True

    # Inspect ALL single-draw LDR candidates before UI so an earlier single-draw 37 cannot hide a real 23->37 split tonemap.
    pre_ui_singles = []
    for pos in range(post_taa_pos, ui_pos):
        _, _, ev, ev_path = post_passes[pos]
        atts = ev.get("att") or []
        if len(atts) != 1 or _draws(ev) != 1:
            continue
        fid = _opt_int(atts[0], "f", f"{ev_path}.att[0]") or 0
        if fid == 23 or fid in LDR_RGBA_VK_FORMATS:
            pre_ui_singles.append((pos, fid, _sig8(ev, ev_path)))

    split_pairs = []
    for i in range(len(pre_ui_singles) - 1):
        _, f_a, s_a = pre_ui_singles[i]
        _, f_b, s_b = pre_ui_singles[i + 1]
        if f_a == 23 and f_b in LDR_RGBA_VK_FORMATS and s_a and s_b:
            split_pairs.append((s_a, f_a, s_b, f_b))

    if split_pairs:
        pretone_sig, pt_fid, tone_sig, t_fid = split_pairs[-1]
        pretone_format = vk_format_label(pt_fid)
        tone_format = vk_format_label(t_fid)
        tonemap_mode = "split_pretone"
        if len(split_pairs) > 1 or len(pre_ui_singles) > 2:
            warnings.append(
                f"Multiple pre-UI single-draw passes detected; selected split tonemap pair {pretone_sig} -> {tone_sig}"
            )
    else:
        ldr_singles = [(s, fid) for (_, fid, s) in pre_ui_singles if fid in LDR_RGBA_VK_FORMATS and s]
        if ldr_singles:
            tone_sig, t_fid = ldr_singles[-1]
            tone_format = vk_format_label(t_fid)
            tonemap_mode = "single"
            if len(ldr_singles) > 1:
                warnings.append(
                    f"Multiple single-draw LDR passes before UI ({[s for s, _ in ldr_singles]}); selected {tone_sig}"
                )
        else:
            tonemap_mode = "unknown"
            orphan_pt = [(s, fid) for (_, fid, s) in pre_ui_singles if fid == 23 and s]
            if orphan_pt:
                pretone_sig, pt_fid = orphan_pt[-1]
                pretone_format = vk_format_label(pt_fid)
                warnings.append(
                    f"Orphan pretone pass {pretone_sig} ({pretone_format}) without a following LDR tonemap pass; "
                    "omitting --chain-pretone/--chain-taa/--chain-ui from recommended CLI"
                )
            else:
                warnings.append("Could not identify a full-res single-draw LDR tonemap pass")

    # 4. Compute readable recommended attachments dynamically and verify against yh_replay.YH_ATT_ROLES.
    gbuf_direct_ready = bool(gbuf_indices) and (len(gbuf_non_store) == 0)
    rec_att_indices = []
    if hdr_indices and att_st_by_idx.get(hdr_indices[0]) == 0:
        rec_att_indices.append(hdr_indices[0])
    elif hdr_indices:
        warnings.append(f"HDR attachment a{hdr_indices[0]} has storeOp={att_summary[hdr_indices[0]]['store_op']} (not STORE)")

    if gbuf_direct_ready:
        rec_att_indices.extend(gbuf_indices)
    elif gbuf_indices:
        warnings.append(
            f"Main pass (sp={main_ev.get('sp')}) has non-STORE G-Buffer atts {gbuf_non_store}: "
            "direct G-Buffer readback unavailable without replay force_store knob"
        )

    depth_ok_for_cli = False
    if depth_info is None:
        warnings.append("Main pass has no recognized depth attachment")
    elif not depth_info["supported_by_pipeline"]:
        warnings.append(
            f"Unsupported depth VkFormat {depth_info['format_name']} at a{depth_info['attachment_index']}: "
            "omitting depth from recommended_atts (pipeline will fail-closed)"
        )
    elif not depth_info["readable"]:
        warnings.append(
            f"Depth attachment a{depth_info['attachment_index']} ({depth_info['format_name']}) has "
            f"storeOp={depth_info['store_op']} (not STORE): omitting depth from recommended_atts"
        )
    else:
        rec_att_indices.append(depth_info["attachment_index"])
        depth_ok_for_cli = True

    rec_att_indices = sorted(set(rec_att_indices))
    recommended_atts = ",".join(str(i) for i in rec_att_indices)

    # Check whether every recommended attachment index aligns with yh_replay.YH_ATT_ROLES
    role_mismatches = []
    for ai in rec_att_indices:
        expected_fmts = YH_REPLAY_ROLE_FORMATS.get(ai)
        actual_fid = att_fmt_by_idx.get(ai, 0)
        if expected_fmts is None or actual_fid not in expected_fmts:
            role_mismatches.append(f"a{ai}={vk_format_label(actual_fid)}")
    layout_matches_yh_replay = (len(role_mismatches) == 0)
    if not layout_matches_yh_replay:
        warnings.append(
            f"Main pass attachment layout diverges from yh_replay.YH_ATT_ROLES (0=lit_hdr,1=normal,2=material,3=albedo,4=depth): "
            f"mismatched {role_mismatches}; refusing to emit unsafe recommended_yh_replay_args"
        )

    if mv_format and not mv_format.startswith("R16G16_UNORM"):
        warnings.append(f"Unexpected MV format {mv_format}: UE5 SceneVelocity decoder expects R16G16_UNORM(77)")
    if tonemap_mode == "split_pretone":
        warnings.append(
            f"Split tonemap detected ({pretone_sig} -> {tone_sig}): MUST pass --chain-pretone {pretone_sig} to avoid fake 2x upscaled 1440p"
        )
    if ui_format and not ui_format.startswith("R8G8B8A8_"):
        warnings.append(f"UI pass format is {ui_format} (default yh_replay expects R8G8B8A8_UNORM(37))")

    # Only emit executable recommended_yh_replay_args when attachment indices match yh_replay roles & at least one att is readable.
    recommended_cli_ready = bool(rec_att_indices) and layout_matches_yh_replay and (
        depth_info is None or depth_ok_for_cli
    )
    cli = []
    if recommended_cli_ready:
        cli = ["--sig", main_sig, "--heights", "540,720,1080,1440", "--atts", recommended_atts]
        if decal_sig:
            cli += ["--chain-decal", decal_sig]
        if light_sig:
            cli += ["--chain-light", light_sig]
        if mv_sig and mv_format and mv_format.startswith("R16G16_UNORM"):
            cli += ["--chain-mv", mv_sig]
        if tone_sig:
            if taa_sig:
                cli += ["--chain-taa", taa_sig]
            if pretone_sig and tonemap_mode == "split_pretone":
                cli += ["--chain-pretone", pretone_sig]
            cli += ["--chain-tone", tone_sig]
            if ui_sig:
                cli += ["--chain-ui", ui_sig]
            if tone_format and not tone_format.startswith("R8G8B8A8_UNORM"):
                cli += ["--tone-format", tone_format]
        if lit_format and lit_format.startswith("R16G16B16A16_SFLOAT"):
            cli += ["--lit-format", lit_format]
        if depth_ok_for_cli and depth_info and depth_info.get("depth_format_arg"):
            cli += ["--depth-format", depth_info["depth_format_arg"]]

    return {
        "swapchain": doc.get("swapchain"),
        "frames_recorded": len(frames),
        "submit2": submit2,
        "architecture": architecture,
        "main_pass": {
            "sig": main_sig,
            "w": main_w,
            "h": main_h,
            "subpasses": _opt_int(main_ev, "sp", main_path) or 1,
            "draws": _draws(main_ev),
            "attachments": att_summary,
        },
        "depth": depth_info,
        "gbuffer_direct_readback_ready": gbuf_direct_ready,
        "gbuffer_non_store_atts": gbuf_non_store,
        "layout_matches_yh_replay": layout_matches_yh_replay,
        "recommended_cli_ready": recommended_cli_ready,
        "tonemap_mode": tonemap_mode,
        "passes": {
            "main": main_sig,
            "decal": decal_sig,
            "light": light_sig,
            "mv": mv_sig,
            "mv_format": mv_format,
            "taa": taa_sig,
            "pretone": pretone_sig,
            "pretone_format": pretone_format,
            "tone": tone_sig,
            "tone_format": tone_format,
            "ui": ui_sig,
            "ui_format": ui_format,
            "lit_format": lit_format,
        },
        "recommended_atts": recommended_atts,
        "recommended_yh_replay_args": cli,
        "warnings": warnings,
    }


def _adb(serial, *args, binary=False, timeout=90):
    res = subprocess.run(
        ["adb", "-s", serial, *args],
        check=True,
        capture_output=True,
        timeout=timeout,
        pass_fds=replay.lock_fds(),
    )
    return res.stdout if binary else res.stdout.decode(errors="replace").strip()


def _load_complete_frameaudit(path):
    """Return parsed dict if path holds a complete knobs_frameaudit.json (guards against torn writes)."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if isinstance(doc, dict) and isinstance(doc.get("frames"), list) and doc["frames"]:
        return doc
    return None


def run_probe(args):
    serial = args.serial
    out_parent = Path(args.out or os.environ.get("PF_JOB_OUT") or (Path.cwd() / "yh_fa_out"))
    out = out_parent / f"yh_fa_{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    ctrl = out / "control"
    pkg = args.package
    cands = [
        f"/storage/emulated/0/Android/data/{pkg}/files/knobs_frameaudit.json",
        f"/data/data/{pkg}/knobs_frameaudit.json",
        f"/data/local/tmp/knobs_frameaudit.{pkg}.json",
    ]
    report = {"package": pkg, "serial": serial, "steps": []}

    def shell(cmd, timeout=90):
        return _adb(serial, "shell", cmd, timeout=timeout)

    def root(cmd, timeout=90):
        return shell(adb_root.root_shell_arg(serial, cmd), timeout=timeout)

    def step(msg):
        report["steps"].append({"t": round(time.time(), 1), "msg": msg})
        print(msg, flush=True)

    before_wake = (re.search(r"mWakefulness=(\w+)", shell("dumpsys power")) or [None, None])[1]
    before_layer = shell("getprop debug.vulkan.layers").strip()
    if before_layer:
        raise RuntimeError(f"debug.vulkan.layers already set ({before_layer!r}); clean up before frameaudit")

    proc = None
    got = False
    parsed_doc = None
    try:
        shell("input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; settings put system screen_off_timeout 600000")
        shell(f"am force-stop {shlex.quote(pkg)}")
        root("rm -f " + " ".join(shlex.quote(c) for c in cands))

        sess_cmd = [
            replay.PF, "gray-layer", "session",
            "--package", pkg,
            "--serial", serial,
            "--mode", "frameaudit-ts" if args.ts else "frameaudit",
            "--keep-prop",
            "--out", str(ctrl),
            "--max-seconds", str(args.session_seconds),
        ]
        if args.so:
            sess_cmd.extend(["--so", args.so])
        with (out / "session.log").open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                sess_cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=replay.ab.SESSION_ENV,
                pass_fds=replay.lock_fds(),
            )
        deadline = time.monotonic() + 100
        while time.monotonic() < deadline and proc.poll() is None:
            code, state = replay.ab.pf_json(replay.PF, "gray-layer", "session-status", "--out", str(ctrl), "--json")
            if code == 0 and state.get("phase") == "ready":
                break
            time.sleep(1)
        else:
            raise RuntimeError("gray-layer frameaudit session failed to become ready")
        step("session ready")

        time.sleep(args.enter_wait)
        pid_raw = shell(f"pidof {shlex.quote(pkg)} || true").strip()
        pid = pid_raw.split()[0] if pid_raw else ""
        if not pid:
            raise RuntimeError("game exited before title screen")
        report["pid"] = pid
        (out / "title.png").write_bytes(_adb(serial, "exec-out", "screencap -p", binary=True))
        step(f"title screen captured (pid={pid})")

        if not args.stay_title:
            w, h = yh_replay.landscape_size(serial)
            tx, ty = int(w * args.enter_tap[0]), int(h * args.enter_tap[1])
            shell(f"input tap {tx} {ty}")
            step(f"tapped enter game at ({tx}, {ty}) on {w}x{h}")
            time.sleep(args.ingame_wait)
            cur_pid_raw = shell(f"pidof {shlex.quote(pkg)} || true").strip()
            cur_pid = cur_pid_raw.split()[0] if cur_pid_raw else ""
            if cur_pid != pid:
                raise RuntimeError("game exited while entering world")
            (out / "ingame.png").write_bytes(_adb(serial, "exec-out", "screencap -p", binary=True))
            step("in-game screen captured")

        # Strictly positive 1..999999 so frameaudit_go > 0 guard never drops go_id == 0.
        go_id = (int(time.time()) % 999999) + 1
        shell(f"setprop debug.knobs.frameaudit_go {go_id}")
        step(f"triggered debug.knobs.frameaudit_go={go_id}")

        fa_path = out / "knobs_frameaudit.json"
        fa_tmp = out / ".knobs_frameaudit.tmp.json"
        for _ in range(args.audit_wait):
            time.sleep(1)
            for cand in cands:
                if root(f"test -s {shlex.quote(cand)} && echo OK || true").strip() == "OK":
                    stage = f"/data/local/tmp/yh_fa_{os.getpid()}_{time.time_ns()}.json"
                    try:
                        root(f"cp {shlex.quote(cand)} {shlex.quote(stage)} && chmod 644 {shlex.quote(stage)}")
                        subprocess.run(
                            ["adb", "-s", serial, "pull", stage, str(fa_tmp)],
                            check=True,
                            capture_output=True,
                            timeout=120,
                            pass_fds=replay.lock_fds(),
                        )
                    finally:
                        root(f"rm -f {shlex.quote(stage)}")
                    doc_try = _load_complete_frameaudit(fa_tmp)
                    if doc_try is not None:
                        os.replace(fa_tmp, fa_path)
                        parsed_doc = doc_try
                        report["fa_device_path"] = cand
                        report["fa_bytes"] = fa_path.stat().st_size
                        got = True
                        break
            if got:
                break
        if fa_tmp.exists():
            try:
                fa_tmp.unlink()
            except OSError:
                pass
        step(f"frameaudit {'captured' if got else 'missed'} ({report.get('fa_bytes', 0)} bytes)")

        if pid.isdigit():
            try:
                lc = _adb(serial, "logcat", "-d", f"--pid={pid}")
                gpu_lines = [l for l in lc.splitlines() if re.search(r"Vulkan|Adreno|Immortalis|Mali|SwiftShader|refknobs", l, re.I)]
                (out / "vk_gpu.log").write_text("\n".join(gpu_lines[-60:]) + "\n", encoding="utf-8")
            except (OSError, subprocess.SubprocessError):
                pass
    except Exception as exc:
        report["error"] = str(exc)
        step(f"ERROR: {exc}")
    finally:
        if proc is not None and proc.poll() is None:
            try:
                replay.ab.session_action(replay.PF, str(ctrl), "stop")
            except Exception:
                pass
            try:
                proc.send_signal(signal.SIGINT)
            except Exception:
                pass
        if proc is not None:
            try:
                proc.wait(timeout=125)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=30)
        try:
            shell(f"am force-stop {shlex.quote(pkg)}")
            root("rm -f " + " ".join(shlex.quote(c) for c in cands))
            shell("setprop debug.knobs.frameaudit_go ''")
            if before_wake != "Awake":
                shell("input keyevent KEYCODE_SLEEP")
            layer_now = shell("getprop debug.vulkan.layers").strip()
            pid_now = shell(f"pidof {shlex.quote(pkg)} || true").strip()
            control_json = ctrl / "session-control.json"
            rec = json.loads(control_json.read_text(encoding="utf-8")).get("recovery") if control_json.is_file() else None
            report["recovery"] = rec
            report["restored"] = bool(
                not layer_now and not pid_now and (rec or {}).get("status") == "reported_complete"
            )
        except Exception as exc:
            report["restore_error"] = str(exc)
            report["restored"] = False

    if got and parsed_doc is not None:
        try:
            analysis = analyze_frameaudit(parsed_doc)
            (out / "analysis.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")
            report["analysis"] = analysis
        except Exception as exc:
            report["analysis_error"] = str(exc)

    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "steps"}, ensure_ascii=False), flush=True)
    if not report.get("restored"):
        return 2
    return 0 if (got and not report.get("error") and "analysis" in report) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("serial", nargs="?", default=None, help="ADB device serial (required unless --analyze is used)")
    ap.add_argument("--analyze", type=Path, default=None, help="Offline mode: analyze an existing knobs_frameaudit.json without touching a device")
    ap.add_argument("--package", default=PACKAGE, help=f"Target Android package (default: {PACKAGE})")
    ap.add_argument("--so", default=None, help="Path to gray-layer .so (omit to use platform default)")
    ap.add_argument("--ts", action="store_true", help="Enable per-pass GPU timestamps (frameaudit-ts)")
    ap.add_argument("--stay-title", action="store_true", help="Audit 3D title screen without tapping Enter Game")
    ap.add_argument("--enter-wait", type=float, default=60.0, help="Seconds to wait for title screen after launch")
    ap.add_argument("--enter-tap", default="0.5,0.896", help="Fractional landscape coordinates x,y for Enter Game button")
    ap.add_argument("--ingame-wait", type=float, default=28.0, help="Seconds to wait after tapping Enter Game")
    ap.add_argument("--audit-wait", type=int, default=45, help="Seconds to poll for knobs_frameaudit.json")
    ap.add_argument("--session-seconds", type=int, default=240, help="Managed gray-layer session timeout")
    ap.add_argument("--out", default=None, help="Parent output directory (default: $PF_JOB_OUT)")
    args = ap.parse_args(argv)

    if args.analyze is not None:
        try:
            doc = json.loads(args.analyze.read_text(encoding="utf-8"))
            analysis = analyze_frameaudit(doc)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            print(f"yh_fa_probe: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(analysis, ensure_ascii=False, indent=2))
        return 0

    if not args.serial:
        ap.error("serial is required unless --analyze is provided")
    try:
        tx, ty = (float(v) for v in args.enter_tap.split(",", 1))
        args.enter_tap = (tx, ty)
    except ValueError:
        ap.error("invalid --enter-tap (expected x,y)")
    if not (0.0 <= args.enter_tap[0] <= 1.0 and 0.0 <= args.enter_tap[1] <= 1.0):
        ap.error("--enter-tap coordinates must be within [0, 1]")
    if not 30 <= args.session_seconds <= 3600:
        ap.error("invalid --session-seconds (expected 30..3600)")

    if not replay.lock_fds():
        os.execv(
            replay.PF,
            [replay.PF, "lease", "--serial", args.serial, "--", sys.executable, "-I", str(Path(__file__).resolve()), *sys.argv[1:]],
        )

    return run_probe(args)


if __name__ == "__main__":
    sys.exit(main())
