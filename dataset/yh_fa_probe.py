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
    126: "D32_SFLOAT",
    128: "X8_D24_UNORM_PACK32",
    129: "D24_UNORM_S8_UINT",
    130: "D32_SFLOAT_S8_UINT",
}
DEPTH_VK_FORMATS = frozenset({124, 126, 128, 129, 130})
SUPPORTED_DEPTH_VK_FORMATS = frozenset({126, 129, 130})
HDR_VK_FORMATS = frozenset({97, 122})
LDR_RGBA_VK_FORMATS = frozenset({37, 43, 44, 50})
GBUF_COLOR_VK_FORMATS = frozenset({37, 43, 64})
STORE_OP_NAMES = {0: "STORE", 1: "DONT_CARE", 2: "NONE"}


def vk_format_label(fmt_id):
    name = VK_FORMAT_NAMES.get(fmt_id)
    return f"{name}({fmt_id})" if name else f"VK_FORMAT_{fmt_id}({fmt_id})"


def _iter_passes(frame):
    out = []
    for si, sub in enumerate(frame.get("submits") or []):
        for cb in sub.get("cbs") or []:
            for ev in cb.get("ev") or []:
                if ev.get("k") == "pass":
                    out.append((si, ev))
    return out


def _draws(ev):
    return int(ev.get("dr") or 0) + int(ev.get("dri") or 0)


def _sig8(ev):
    return str(ev.get("sig") or "")[:8]


def _sig16(ev):
    return str(ev.get("sig") or "")[:16]


def _is_full_landscape(ev, main_w, main_h):
    return int(ev.get("w") or 0) == main_w and int(ev.get("h") or 0) == main_h


def analyze_frameaudit(doc):
    """Extract UE5 YH pass signatures, deferred architecture, tonemap mode, and depth VkFormat."""
    frames = doc.get("frames") or []
    if not frames:
        raise ValueError("knobs_frameaudit.json contains no frames")
    fr = frames[-1]
    passes = _iter_passes(fr)
    if not passes:
        raise ValueError("last frameaudit frame contains no render passes")

    # 1. Identify main 3D deferred pass:
    #    Case A: TBDR single-pass multi-subpass (sp >= 3, >=4 attachments with HDR + G-Buffer + Depth)
    #    Case B: Explicit multi-pass deferred (sp == 1, >=4 attachments with G-Buffer + Depth, high draw count)
    tbdr_candidates = []
    explicit_candidates = []
    for idx, (si, ev) in enumerate(passes):
        atts = ev.get("att") or []
        fmts = [int(a.get("f") or 0) for a in atts]
        has_depth = any(f in DEPTH_VK_FORMATS for f in fmts)
        has_gbuf = sum(1 for f in fmts if f in GBUF_COLOR_VK_FORMATS) >= 2
        w, h = int(ev.get("w") or 0), int(ev.get("h") or 0)
        if not has_depth or not has_gbuf or len(atts) < 4 or w < 320 or h < 200:
            continue
        sp = int(ev.get("sp") or 1)
        if sp >= 3 and any(f in HDR_VK_FORMATS for f in fmts):
            tbdr_candidates.append((idx, si, ev))
        elif sp == 1:
            explicit_candidates.append((idx, si, ev))

    architecture = None
    main_idx = None
    main_ev = None
    if tbdr_candidates:
        main_idx, _, main_ev = max(tbdr_candidates, key=lambda item: (_draws(item[2]), item[2].get("prims") or 0))
        architecture = "tbdr_single_pass_deferred"
    elif explicit_candidates:
        main_idx, _, main_ev = max(explicit_candidates, key=lambda item: (_draws(item[2]), item[2].get("prims") or 0))
        architecture = "explicit_multipass_deferred"
    else:
        raise ValueError("could not identify UE5 main 3D deferred pass in knobs_frameaudit.json")

    main_w, main_h = int(main_ev["w"]), int(main_ev["h"])
    main_atts = main_ev.get("att") or []

    # 2. Depth attachment & VkFormat report (fail-closed flag if unsupported by pipeline).
    depth_info = None
    for ai, a in enumerate(main_atts):
        fid = int(a.get("f") or 0)
        if fid in DEPTH_VK_FORMATS:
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
                "store_op": STORE_OP_NAMES.get(int(a.get("st") or 0), str(a.get("st"))),
                "supported_by_pipeline": supported,
                "depth_format_arg": override,
            }
            break

    # 3. Inspect G-Buffer storeOps (critical for TBDR sp=3 a1..a3 DONT_CARE detection).
    att_summary = []
    gbuf_non_store = []
    lit_format = None
    for ai, a in enumerate(main_atts):
        fid = int(a.get("f") or 0)
        st_raw = int(a.get("st") or 0)
        st_name = STORE_OP_NAMES.get(st_raw, str(st_raw))
        att_summary.append({
            "index": ai,
            "vk_format": fid,
            "format_name": vk_format_label(fid),
            "load_op": int(a.get("lo") or 0),
            "store_op": st_name,
            "is_input": bool(a.get("in")),
        })
        if ai == 0 and fid in HDR_VK_FORMATS:
            lit_format = vk_format_label(fid)
        if ai in (1, 2, 3) and st_raw != 0:
            gbuf_non_store.append(ai)

    # 4. Scan subsequent full-res landscape passes for decal/light (if explicit), MV, TAA, pretone/tone, UI.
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
        si, ev = passes[idx]
        if not _is_full_landscape(ev, main_w, main_h):
            continue
        post_passes.append((idx, si, ev))

    # Explicit multi-pass deferred: find decal (optional G-Buffer continuation) and lighting pass (writes HDR).
    after_lighting_pos = 0
    if architecture == "explicit_multipass_deferred":
        for pos, (_, _, ev) in enumerate(post_passes):
            atts = ev.get("att") or []
            fmts = [int(a.get("f") or 0) for a in atts]
            if decal_sig is None and len(atts) >= 4 and sum(1 for f in fmts if f in GBUF_COLOR_VK_FORMATS) >= 2 and any(int(a.get("lo") or 0) == 0 for a in atts):
                decal_sig = _sig8(ev)
                after_lighting_pos = pos + 1
            elif light_sig is None and len(atts) >= 1 and fmts[0] in HDR_VK_FORMATS and any(f in DEPTH_VK_FORMATS for f in fmts):
                light_sig = _sig8(ev)
                lit_format = vk_format_label(fmts[0])
                after_lighting_pos = pos + 1
                break

    # MV pass: full-res pass writing R16G16_UNORM(77) or R16G16_SFLOAT(83) with depth attachment.
    mv_pos = after_lighting_pos
    for pos in range(after_lighting_pos, len(post_passes)):
        _, _, ev = post_passes[pos]
        atts = ev.get("att") or []
        fmts = [int(a.get("f") or 0) for a in atts]
        if len(fmts) >= 1 and fmts[0] in (77, 83):
            mv_sig = _sig8(ev)
            mv_format = vk_format_label(fmts[0])
            mv_pos = pos + 1
            break

    # TAA pass: single-draw full-res pass writing R16G16B16A16_SFLOAT(97) after MV/Main.
    post_taa_pos = mv_pos
    for pos in range(mv_pos, len(post_passes)):
        _, _, ev = post_passes[pos]
        atts = ev.get("att") or []
        fmts = [int(a.get("f") or 0) for a in atts]
        if len(fmts) == 1 and fmts[0] == 97 and _draws(ev) == 1:
            taa_sig = _sig8(ev)
            post_taa_pos = pos + 1
            break

    # Tonemap (single vs split pretone -> tone) and UI pass after TAA.
    tone_pos = None
    for pos in range(post_taa_pos, len(post_passes)):
        _, _, ev = post_passes[pos]
        atts = ev.get("att") or []
        fmts = [int(a.get("f") or 0) for a in atts]
        if len(fmts) != 1:
            continue
        fid = fmts[0]
        dr = _draws(ev)
        lo = int(atts[0].get("lo") or 0)
        if tone_sig is None:
            if dr == 1 and fid == 23 and pretone_sig is None:
                pretone_sig = _sig8(ev)
                pretone_format = vk_format_label(fid)
            elif dr == 1 and fid in LDR_RGBA_VK_FORMATS:
                tone_sig = _sig8(ev)
                tone_format = vk_format_label(fid)
                tone_pos = pos
                break
        # Stop if we hit a multi-draw pass before finding tonemap
        if dr > 1 and fid in LDR_RGBA_VK_FORMATS and lo == 0:
            break

    if tone_pos is not None:
        for pos in range(tone_pos + 1, len(post_passes)):
            _, _, ev = post_passes[pos]
            atts = ev.get("att") or []
            fmts = [int(a.get("f") or 0) for a in atts]
            if len(fmts) == 1 and fmts[0] in LDR_RGBA_VK_FORMATS and (_draws(ev) >= 2 or int(atts[0].get("lo") or 0) == 0):
                ui_sig = _sig8(ev)
                ui_format = vk_format_label(fmts[0])
                break

    tonemap_mode = "split_pretone" if (pretone_sig and tone_sig) else ("single" if tone_sig else "unknown")
    gbuf_direct_ready = (len(gbuf_non_store) == 0)
    recommended_atts = "0,1,2,3,4" if gbuf_direct_ready else "0,4"

    warnings = []
    if not gbuf_direct_ready:
        warnings.append(
            f"TBDR single-pass sp={main_ev.get('sp')} has storeOp!=STORE on G-Buffer atts {gbuf_non_store}: "
            "use --atts 0,4 on current gray-layer or enable replay force_store knob for 7-9ch G-Buffer"
        )
    if depth_info and not depth_info["supported_by_pipeline"]:
        warnings.append(
            f"Unsupported depth VkFormat {depth_info['format_name']}: pipeline will fail-closed until decoder support is added"
        )
    if mv_format and not mv_format.startswith("R16G16_UNORM"):
        warnings.append(f"Unexpected MV format {mv_format}: UE5 SceneVelocity decoder expects R16G16_UNORM(77)")
    if tonemap_mode == "split_pretone":
        warnings.append(
            f"Split tonemap detected ({pretone_sig} -> {tone_sig}): MUST pass --chain-pretone {pretone_sig} to avoid fake 2x upscaled 1440p"
        )
    if ui_format and not ui_format.startswith("R8G8B8A8_"):
        warnings.append(f"UI pass format is {ui_format} (default yh_replay expects R8G8B8A8_UNORM(37))")

    cli = ["--sig", _sig16(main_ev), "--heights", "540,720,1080,1440", "--atts", recommended_atts]
    if decal_sig:
        cli += ["--chain-decal", decal_sig]
    if light_sig:
        cli += ["--chain-light", light_sig]
    if mv_sig:
        cli += ["--chain-mv", mv_sig]
    if taa_sig:
        cli += ["--chain-taa", taa_sig]
    if pretone_sig:
        cli += ["--chain-pretone", pretone_sig]
    if tone_sig:
        cli += ["--chain-tone", tone_sig]
    if ui_sig:
        cli += ["--chain-ui", ui_sig]
    if tone_format and not tone_format.startswith("R8G8B8A8_UNORM"):
        cli += ["--tone-format", tone_format]
    if lit_format and lit_format.startswith("R16G16B16A16_SFLOAT"):
        cli += ["--lit-format", lit_format]
    if depth_info and depth_info.get("depth_format_arg"):
        cli += ["--depth-format", depth_info["depth_format_arg"]]

    return {
        "swapchain": doc.get("swapchain"),
        "frames_recorded": len(frames),
        "submit2": doc.get("submit2"),
        "architecture": architecture,
        "main_pass": {
            "sig": _sig16(main_ev),
            "w": main_w,
            "h": main_h,
            "subpasses": int(main_ev.get("sp") or 1),
            "draws": _draws(main_ev),
            "attachments": att_summary,
        },
        "depth": depth_info,
        "gbuffer_direct_readback_ready": gbuf_direct_ready,
        "gbuffer_non_store_atts": gbuf_non_store,
        "tonemap_mode": tonemap_mode,
        "passes": {
            "main": _sig16(main_ev),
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
        pid = shell(f"pidof {shlex.quote(pkg)} || true").strip()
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
            if shell(f"pidof {shlex.quote(pkg)} || true").strip() != pid:
                raise RuntimeError("game exited while entering world")
            (out / "ingame.png").write_bytes(_adb(serial, "exec-out", "screencap -p", binary=True))
            step("in-game screen captured")

        go_id = int(time.time()) % 1000000
        shell(f"setprop debug.knobs.frameaudit_go {go_id}")
        step(f"triggered debug.knobs.frameaudit_go={go_id}")

        fa_path = out / "knobs_frameaudit.json"
        for _ in range(args.audit_wait):
            time.sleep(1)
            for cand in cands:
                if root(f"test -s {shlex.quote(cand)} && echo OK || true").strip() == "OK":
                    stage = f"/data/local/tmp/yh_fa_{os.getpid()}_{time.time_ns()}.json"
                    try:
                        root(f"cp {shlex.quote(cand)} {shlex.quote(stage)} && chmod 644 {shlex.quote(stage)}")
                        subprocess.run(
                            ["adb", "-s", serial, "pull", stage, str(fa_path)],
                            check=True,
                            capture_output=True,
                            timeout=120,
                            pass_fds=replay.lock_fds(),
                        )
                    finally:
                        root(f"rm -f {shlex.quote(stage)}")
                    report["fa_device_path"] = cand
                    report["fa_bytes"] = fa_path.stat().st_size
                    got = True
                    break
            if got:
                break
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

    if got:
        try:
            doc = json.loads((out / "knobs_frameaudit.json").read_text(encoding="utf-8"))
            analysis = analyze_frameaudit(doc)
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
        doc = json.loads(args.analyze.read_text(encoding="utf-8"))
        analysis = analyze_frameaudit(doc)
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
