#!/usr/bin/env python3
"""motion_blur_ab.py — 原神跑动/冲刺/急转镜头动态模糊 A/B 对照（当前基线 vs 游戏内关闭「动态模糊」）。

真机采集（平台作业）:
    pf-node --device <设备ref> --experiment <提交> --max-runtime-seconds 1200 --detach \\
      experiment dataset/motion_blur_ab.py @serial --so @layer

离线分析（有 numpy/PIL）:
    python3 dataset/motion_blur_ab.py --analyze <拉回的 motion_blur_ab_* 目录>

流程:
  1. 备份 playerprefs.xml（校验 sha256），记录当前画质与 motionBlur 开关快照；
  2. Arm A（blur_on，保持基线设置）：四档 (540/720/1080/1440) 连拍 albedo+light(lit_hdr)+tone+mv，
     连拍期间执行确定性高速动作（快跑急转 + 冲刺 + 快速甩镜）；
  3. 进大世界「派蒙菜单 → 设置 → 图像」，滚至底部拍下拉菜单并将「动态模糊」切至「关闭」，
     退后台刷盘后读取 playerprefs.xml，输出精确键值/entryType 差分与打码截图；
  4. Arm B（blur_off，「动态模糊=关闭」）：同四档、同通道、同确定性高速动作连拍；
  5. 收尾在 finally 中原位按字节恢复 playerprefs.xml（除非显式 --keep-off）、卸载层、清 knobs、关风扇；
  6. 若环境装有 numpy/PIL，自动输出逐帧逐档锐度比（tm/alb、tm/lit）、MV 速度、tonemap 绑定对比及三联对比图。
"""
import argparse
import glob
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tarfile
import threading
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("PF_ROOT") or os.path.dirname(os.path.dirname(HERE))
PF = os.environ.get("PHONEFARM_BIN") or os.path.join(ROOT, "src", "target", "release", "phonefarm")

PAIMON_ICON = (0.068, 0.068)
PAIMON_GEAR = (0.056, 0.775)
INWORLD_GFX_TAB = (0.150, 0.340)
MOTION_BLUR_DROPDOWN = (0.850, 0.300)
SETTINGS_CLOSE_BTN = (0.922, 0.058)


def _needs_lease(argv):
    return (
        "--analyze" not in argv
        and "--analyze-job" not in argv
        and "--audit-job" not in argv
        and "-h" not in argv
        and "--help" not in argv
        and not os.environ.get("PF_LOCK_FDS")
    )


if __name__ == "__main__" and _needs_lease(sys.argv[1:]):
    serial = next((x for x in sys.argv[1:] if not x.startswith("-")), None)
    if not serial:
        sys.exit(__doc__)
    label = os.environ.get("DEVLOCK_LABEL", "")
    os.execv(
        PF,
        [
            PF, "lease", "--serial", serial,
            "--label", (label + "-" if label else "") + f"motion-blur-ab@{serial}",
            "--", sys.executable, os.path.abspath(__file__), *sys.argv[1:],
        ],
    )

sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "selfsr")]


def parse_motion_blur_prefs(xml_text):
    """仅从 playerprefs 的 GENERAL_DATA 提取画质与动态模糊项，不保留账号或网络字段。"""
    m = re.search(r'name="GENERAL_DATA"[^>]*>([^<]*)<', xml_text)
    if not m:
        return None
    try:
        gd = json.loads(urllib.parse.unquote(m.group(1)))
    except ValueError:
        return None
    out = {}
    if "motionBlur" in gd:
        out["motionBlur"] = gd["motionBlur"]
    if "globalPerfSettingVersion" in gd:
        out["globalPerfSettingVersion"] = gd["globalPerfSettingVersion"]
    if isinstance(gd.get("graphicsData"), str):
        try:
            g = json.loads(gd["graphicsData"])
            out["current_grade"] = g.get("currentVolatielGrade")
            out["volatile_version"] = g.get("volatileVersion")
            out["custom_grades"] = {
                int(item["key"]): int(item["value"])
                for item in g.get("customVolatileGrades", [])
                if "key" in item and "value" in item
            }
        except (ValueError, TypeError, KeyError):
            pass
    if isinstance(gd.get("globalPerfData"), str):
        try:
            p = json.loads(gd["globalPerfData"])
            out["global_perf_items"] = [
                {"entryType": int(x["entryType"]), "index": int(x["index"])}
                for x in p.get("saveItems", [])
                if "entryType" in x and "index" in x
            ]
        except (ValueError, TypeError, KeyError):
            pass
    return out or None


def diff_motion_blur_prefs(before, after):
    b, a = before or {}, after or {}
    bg, ag = b.get("custom_grades") or {}, a.get("custom_grades") or {}
    bp = {x["entryType"]: x["index"] for x in (b.get("global_perf_items") or []) if isinstance(x, dict)}
    ap = {x["entryType"]: x["index"] for x in (a.get("global_perf_items") or []) if isinstance(x, dict)}
    return {
        "motionBlur": {"before": b.get("motionBlur"), "after": a.get("motionBlur")},
        "current_grade": {"before": b.get("current_grade"), "after": a.get("current_grade")},
        "custom_grades_changed": {
            str(k): {"before": bg.get(k), "after": ag.get(k)}
            for k in sorted(set(bg) | set(ag), key=lambda x: int(x) if str(x).isdigit() else 999)
            if bg.get(k) != ag.get(k)
        },
        "global_perf_items_changed": {
            str(k): {"before": bp.get(k), "after": ap.get(k)}
            for k in sorted(set(bp) | set(ap))
            if bp.get(k) != ap.get(k)
        },
    }


def _motion_stimulus(serial, W, H, stop_ev, events_log, lock_fds_fn):
    """确定性高速动作刺激：快跑急转 + 冲刺(DASH) + 快速水平甩镜。"""
    sx, sy = int(0.16 * W), int(0.76 * H)
    r = int(0.13 * H)
    dx, dy = int(0.875 * W), int(0.855 * H)
    cam_y = int(0.45 * H)
    x_l, x_r = int(0.52 * W), int(0.82 * W)
    t_start = time.monotonic()

    def swipe(x0, y0, x1, y1, ms, tag):
        t0 = round(time.monotonic() - t_start, 2)
        subprocess.run(
            ["adb", "-s", serial, "shell", f"input swipe {x0} {y0} {x1} {y1} {ms}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, pass_fds=lock_fds_fn(),
        )
        events_log.append({"t0": t0, "t1": round(time.monotonic() - t_start, 2), "tag": tag})

    swipe(sx, sy, sx, sy - r, 800, "lead_run")
    cycle = 0
    while not stop_ev.is_set():
        cycle += 1
        ang = math.radians(75 if cycle % 2 == 1 else -75)
        swipe(sx, sy, sx + int(r * math.sin(ang)), sy - int(r * math.cos(ang)), 750, f"run_turn_{cycle}")
        if stop_ev.is_set():
            break
        swipe(dx, dy, dx, dy, 650, f"sprint_dash_{cycle}")
        if stop_ev.is_set():
            break
        swipe(x_l, cam_y, x_r, cam_y, 260, f"whip_pan_r_{cycle}")
        if stop_ev.is_set():
            break
        swipe(x_r, cam_y, x_l, cam_y, 260, f"whip_pan_l_{cycle}")


def _capture_arm(a, dev, out, arm_name, fca, gi_enter, ab, lock_fds_fn, step):
    arm_dir = os.path.join(out, arm_name)
    os.makedirs(arm_dir, exist_ok=True)
    dump_base = f"/data/data/{a.pkg}/files/mb_ab_{arm_name}"
    seg = f"{dump_base}/burst"
    dev.shell(f"am force-stop {shlex.quote(a.pkg)}")
    dev.su(f"rm -rf {shlex.quote(dump_base)}")
    for k, v in (
        ("debug.knobs.framedump", "1"),
        ("debug.knobs.framedump_dir", dump_base),
        ("debug.knobs.framedump_n", "16"),
        ("debug.knobs.framedump_replay_beauty", "1"),
        ("debug.knobs.framedump_beauty_stage", "full"),
        ("debug.knobs.framedump_replay_heights", a.heights),
        ("debug.knobs.framedump_replay_burst", str(a.burst)),
        ("debug.knobs.framedump_beauty_read", "albedo,light,tone,mv"),
        ("debug.knobs.framedump_beauty_post", "1"),
        ("debug.knobs.framedump_go", ""),
        ("debug.knobs.framedump_stop", ""),
    ):
        dev.shell(f"setprop {k} {shlex.quote(v)}")

    sdir = os.path.join(arm_dir, "session")
    proc = subprocess.Popen(
        [
            PF, "gray-layer", "session", "--mode", "probe",
            "--package", a.pkg, "--serial", a.serial, "--so", a.so,
            "--out", sdir, "--max-seconds", "600",
        ],
        stdout=open(sdir + ".log", "w"), stderr=subprocess.STDOUT,
        env=ab.SESSION_ENV, pass_fds=lock_fds_fn(),
    )
    arm = {"name": arm_name, "ok": False, "events": []}
    try:
        phase = None
        for _ in range(90):
            time.sleep(2)
            if proc.poll() is not None:
                break
            code, s = ab.pf_json(PF, "gray-layer", "session-status", "--out", sdir, "--json")
            phase = s.get("phase") if code == 0 else None
            if phase == "ready":
                break
        if phase != "ready":
            raise RuntimeError(f"[{arm_name}] session not ready (phase={phase}, exit={proc.poll()})")
        step(f"[{arm_name}] 会话就绪")

        ok, secs, taps = gi_enter.enter_world(
            a.serial, a.pkg, cold=False, timeout=240, log=step,
            fail_png=os.path.join(arm_dir, "enter_fail.png"),
        )
        arm["enter"] = {"ok": ok, "seconds": secs, "taps": taps}
        if not ok:
            raise RuntimeError(f"[{arm_name}] 未能进入大世界")
        time.sleep(5.0)
        shot_w = gi_enter.raw_shot(a.serial)
        if not shot_w:
            raise RuntimeError(f"[{arm_name}] 进世界后截屏失败")
        W, H = max(shot_w[0], shot_w[1]), min(shot_w[0], shot_w[1])
        fca.redact_and_save_shot(shot_w, os.path.join(arm_dir, "world_start_redacted.png"))

        from graphics_preset_ab import _read_prefs_bytes
        arm["prefs_in_world"] = parse_motion_blur_prefs(
            _read_prefs_bytes(a.serial, a.pkg, lock_fds_fn).decode("utf-8", "replace")
        )

        stop_ev = threading.Event()
        mt = threading.Thread(
            target=_motion_stimulus,
            args=(a.serial, W, H, stop_ev, arm["events"], lock_fds_fn),
            daemon=True,
        )
        mt.start()
        time.sleep(0.9)
        dev.shell("setprop debug.knobs.framedump_go burst")
        step(f"[{arm_name}] 已触发 {a.burst} 帧四档连拍 ({a.heights}, albedo+light+tone+mv)")

        t0 = time.monotonic()
        done_names = []
        while time.monotonic() - t0 < 120:
            done_names = dev.su(f"ls {shlex.quote(seg)} 2>/dev/null", check=False).split()
            if "summary.json" in done_names or "refused.json" in done_names:
                break
            time.sleep(0.5)
        stop_ev.set()
        mt.join(timeout=20)
        arm["burst_elapsed_s"] = round(time.monotonic() - t0, 2)
        step(f"[{arm_name}] 连拍结束 ({arm['burst_elapsed_s']}s, files={len(done_names)})")
    finally:
        if proc.poll() is None:
            ab.session_action(PF, sdir, "stop")
        try:
            proc.wait(timeout=180)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=60)
        dev.shell(f"am force-stop {shlex.quote(a.pkg)}")

    # 拉回整段连拍产物（tar 流）并清理手机端临时目录
    local_burst = os.path.join(arm_dir, "burst")
    os.makedirs(local_burst, exist_ok=True)
    step(f"[{arm_name}] 正在拉回连拍目录 {seg}...")
    p_tar = subprocess.Popen(
        ["adb", "-s", a.serial, "exec-out", f"su -c {shlex.quote(f'tar -cf - -C {seg} .')}"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, pass_fds=lock_fds_fn(),
    )
    with tarfile.open(fileobj=p_tar.stdout, mode="r|") as tf:
        tf.extractall(local_burst)
    p_tar.wait(timeout=300)
    if p_tar.returncode != 0:
        raise RuntimeError(f"[{arm_name}] tar 拉回失败 rc={p_tar.returncode}")
    sum_path = os.path.join(local_burst, "summary.json")
    if os.path.exists(sum_path):
        arm["summary"] = json.load(open(sum_path, encoding="utf-8"))
        arm["ok"] = arm["summary"].get("captured", 0) >= max(5, a.burst // 2)
    elif os.path.exists(os.path.join(local_burst, "refused.json")):
        arm["refused"] = open(os.path.join(local_burst, "refused.json"), encoding="utf-8").read()
    dev.su(f"rm -rf {shlex.quote(dump_base)}", check=False)
    step(f"[{arm_name}] 拉回完成 ok={arm['ok']} summary={arm.get('summary')}")
    return arm


def _toggle_motion_blur_off(a, dev, out, fca, gi_enter, lock_fds_fn, step):
    from graphics_preset_ab import _read_prefs_bytes, detect_dropdown_rows

    tdir = os.path.join(out, "toggle")
    os.makedirs(tdir, exist_ok=True)
    dev.shell(f"am force-stop {shlex.quote(a.pkg)}")
    for k in re.findall(r"^\[(debug\.knobs\.[^\]]+)\]: \[.+\]$", dev.shell("getprop"), re.M):
        dev.shell(f"setprop {k} ''")
    time.sleep(1.0)
    ok, secs, taps = gi_enter.enter_world(
        a.serial, a.pkg, cold=True, timeout=240, log=step,
        fail_png=os.path.join(tdir, "enter_fail.png"),
    )
    if not ok:
        raise RuntimeError("[toggle] 未能进入大世界")
    time.sleep(2.0)
    shot = gi_enter.raw_shot(a.serial)
    W, H = max(shot[0], shot[1]), min(shot[0], shot[1])

    # 派蒙头像 -> 设置齿轮 -> 图像标签 -> 滚到底部
    dev.shell(f"input tap {int(PAIMON_ICON[0] * W)} {int(PAIMON_ICON[1] * H)}")
    time.sleep(2.5)
    dev.shell(f"input tap {int(PAIMON_GEAR[0] * W)} {int(PAIMON_GEAR[1] * H)}")
    time.sleep(2.5)
    dev.shell(f"input tap {int(INWORLD_GFX_TAB[0] * W)} {int(INWORLD_GFX_TAB[1] * H)}")
    time.sleep(1.5)
    for _ in range(4):
        dev.shell(f"input swipe {int(0.60 * W)} {int(0.82 * H)} {int(0.60 * W)} {int(0.32 * H)} 700")
        time.sleep(0.9)
    shot_before = gi_enter.raw_shot(a.serial)
    if shot_before:
        fca.redact_and_save_shot(shot_before, os.path.join(tdir, "before_tap.png"))

    # 点「动态模糊」下拉框
    dev.shell(f"input tap {int(MOTION_BLUR_DROPDOWN[0] * W)} {int(MOTION_BLUR_DROPDOWN[1] * H)}")
    time.sleep(1.5)
    shot_dd = gi_enter.raw_shot(a.serial)
    if shot_dd:
        fca.redact_and_save_shot(shot_dd, os.path.join(tdir, "dropdown_open.png"))

    # 976efe5a61e0 dropdown_open.png 实测四项坐标：关闭=0.34, 低=0.42, 高=0.50, 非常高=0.58
    y_click = int(0.34 * H)
    pick = {"fixed_off_rel_y": 0.34, "y_click": y_click}
    step(f"[toggle] 点击动态模糊「关闭」: {pick}")
    dev.shell(f"input tap {int(MOTION_BLUR_DROPDOWN[0] * W)} {y_click}")
    time.sleep(2.0)
    shot_after = gi_enter.raw_shot(a.serial)
    if shot_after:
        fca.redact_and_save_shot(shot_after, os.path.join(tdir, "after_off.png"))

    # 关闭设置页 -> 退回桌面触发 Unity 刷盘 playerprefs.xml
    dev.shell(f"input tap {int(SETTINGS_CLOSE_BTN[0] * W)} {int(SETTINGS_CLOSE_BTN[1] * H)}")
    time.sleep(1.5)
    dev.shell("input keyevent KEYCODE_BACK")
    time.sleep(1.5)
    dev.shell("input keyevent KEYCODE_HOME")
    time.sleep(4.5)
    dev.shell(f"am force-stop {shlex.quote(a.pkg)}")
    time.sleep(1.5)
    prefs_after = parse_motion_blur_prefs(
        _read_prefs_bytes(a.serial, a.pkg, lock_fds_fn).decode("utf-8", "replace")
    )
    return {"pick": pick, "prefs_after": prefs_after}


def analyze_run(src_dir, dst_dir=None):
    """计算两臂逐帧逐档锐度比（albedo / lit_hdr / tonemapped）、MV 位移与 tonemap 绑定，并生成对比图。"""
    try:
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        print(f"[analyze] skipped: {exc}", flush=True)
        return None

    dst_dir = dst_dir or src_dir
    os.makedirs(dst_dir, exist_ok=True)

    def decode_b10g11r11(raw_bytes, w, h):
        u = np.frombuffer(raw_bytes, "<u4").reshape(h, w)[::-1]

        def ufloat(bits, exp_bits, mant_bits):
            e = (bits >> mant_bits) & ((1 << exp_bits) - 1)
            m = bits & ((1 << mant_bits) - 1)
            res = np.zeros(bits.shape, dtype=np.float32)
            normal = (e > 0) & (e < ((1 << exp_bits) - 1))
            sub = (e == 0) & (m > 0)
            inf = e == ((1 << exp_bits) - 1)
            res[normal] = np.ldexp(1.0 + m[normal] / float(1 << mant_bits), e[normal].astype(np.int32) - 15)
            res[sub] = np.ldexp(m[sub] / float(1 << mant_bits), -14)
            res[inf] = 65504.0
            return res

        r = ufloat(u & 0x7FF, 5, 6)
        g = ufloat((u >> 11) & 0x7FF, 5, 6)
        b = ufloat((u >> 22) & 0x3FF, 5, 5)
        rgb = np.stack([r, g, b], axis=-1)
        tm = rgb / (1.0 + np.maximum(rgb, 0.0))
        return np.clip(np.power(np.clip(tm, 0.0, 1.0), 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)

    def decode_rgba8(raw_bytes, w, h):
        return np.frombuffer(raw_bytes, np.uint8).reshape(h, w, 4)[::-1, :, :3].copy()

    def decode_mv_speed(raw_bytes, w, h):
        u = np.frombuffer(raw_bytes, "<u4").reshape(h, w)[::-1]
        # Unity A2R10G10B10_UNORM (same as gi_mv_check.decode_mv)
        vx = ((u >> 20) & 1023).astype(np.float32) / 1023.0 - 0.5
        vy = ((u >> 10) & 1023).astype(np.float32) / 1023.0 - 0.5
        mag = np.hypot(vx * w, vy * h)
        dyn = ((u & 1023) > 511).mean()
        return float(np.median(mag)), float(np.percentile(mag, 90)), float(np.percentile(mag, 99)), float(dyn)

    def sharp_metrics(rgb):
        gray = 0.299 * rgb[..., 0].astype(np.float32) + 0.587 * rgb[..., 1].astype(np.float32) + 0.114 * rgb[..., 2].astype(np.float32)
        lap = -4.0 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
        gx = np.abs(gray[:, 1:] - gray[:, :-1]).mean()
        gy = np.abs(gray[1:, :] - gray[:-1, :]).mean()
        return float(np.var(lap)), float(gx), float(gy)

    def roi_crop(rgb):
        hh, ww = rgb.shape[:2]
        return rgb[int(0.30 * hh):int(0.75 * hh), int(0.35 * ww):int(0.65 * ww)]

    def parse_files(bdir, rj):
        fmap = {}
        for fn in rj.get("files", []):
            m = re.search(r"_replay_(g_a1|l_a0|t_a0|v_a0|m_a0)_(\d+)x(\d+)(?:_fmt(\d+))?\.raw$", fn)
            if m:
                kind = "v_a0" if m.group(1) == "m_a0" else m.group(1)
                w, h = int(m.group(2)), int(m.group(3))
                fmt = int(m.group(4)) if m.group(4) else (122 if kind == "l_a0" else (58 if kind == "v_a0" else 37))
                fmap[(kind, h)] = (os.path.join(bdir, fn), w, h, fmt)
        return fmap

    results = {}
    for arm_name in ("blur_on", "blur_off"):
        bdir = os.path.join(src_dir, arm_name, "burst")
        rjs = sorted(glob.glob(os.path.join(bdir, "f*.replay.json")))
        if not rjs:
            continue
        arm_res = {
            "frames": [],
            "tonemap_bindings": None,
            "passes_post": None,
            "frames_with_halfres_mb_binding": 0,
            "frames_with_halfres_post_ops": 0,
            "tier_summary": {},
        }
        for rjp in rjs:
            rj = json.load(open(rjp, encoding="utf-8"))
            fnum = rj.get("frame")
            tm_reads = (rj.get("reads") or [{}])[0].get("tonemap") or []
            post_ops = ((rj.get("passes") or {}).get("post") or {}).get("ops") or []
            if arm_res["tonemap_bindings"] is None and tm_reads:
                arm_res["tonemap_bindings"] = tm_reads
                arm_res["passes_post"] = (rj.get("passes") or {}).get("post")
            has_mb_bind = any(
                r.get("w") == 1070 and r.get("h") == 484
                for d in tm_reads for r in (d.get("reads") or [])
            )
            has_mb_post = any(":1070x484" in op for op in post_ops)
            if has_mb_bind:
                arm_res["frames_with_halfres_mb_binding"] += 1
            if has_mb_post:
                arm_res["frames_with_halfres_post_ops"] += 1

            fentry = {"frame": fnum, "engine_dt_s": rj.get("engine_dt_s"), "has_mb_bind": has_mb_bind, "tiers": {}}
            fmap = parse_files(bdir, rj)
            for hh in (540, 720, 1080, 1440):
                tinfo = {}
                for kind, cname in (("g_a1", "albedo"), ("l_a0", "lit_hdr"), ("t_a0", "tonemapped")):
                    if (kind, hh) in fmap:
                        fp, w, h, fmt = fmap[(kind, hh)]
                        raw = open(fp, "rb").read()
                        rgb = decode_b10g11r11(raw, w, h) if fmt == 122 else decode_rgba8(raw, w, h)
                        lf, gxf, gyf = sharp_metrics(rgb)
                        lr, gxr, gyr = sharp_metrics(roi_crop(rgb))
                        tinfo[f"{cname}_lap_full"] = round(lf, 2)
                        tinfo[f"{cname}_lap_roi"] = round(lr, 2)
                        tinfo[f"{cname}_gx_roi"] = round(gxr, 3)
                        tinfo[f"{cname}_gy_roi"] = round(gyr, 3)
                if ("v_a0", hh) in fmap:
                    fp, w, h, _ = fmap[("v_a0", hh)]
                    p50, p90, p99, dyn = decode_mv_speed(open(fp, "rb").read(), w, h)
                    tinfo["mv_p50_px"] = round(p50, 2)
                    tinfo["mv_p90_px"] = round(p90, 2)
                    tinfo["mv_p99_px"] = round(p99, 2)
                    tinfo["mv_dyn_frac"] = round(dyn, 4)
                if tinfo.get("albedo_lap_full", 0) > 0 and "tonemapped_lap_full" in tinfo:
                    tinfo["tm_over_alb_full"] = round(tinfo["tonemapped_lap_full"] / tinfo["albedo_lap_full"], 4)
                    tinfo["tm_over_alb_roi"] = round(tinfo["tonemapped_lap_roi"] / max(tinfo["albedo_lap_roi"], 1e-6), 4)
                    tinfo["tm_gx_over_alb_gx_roi"] = round(tinfo["tonemapped_gx_roi"] / max(tinfo["albedo_gx_roi"], 1e-6), 4)
                if tinfo.get("lit_hdr_lap_full", 0) > 0 and "tonemapped_lap_full" in tinfo:
                    tinfo["tm_over_lit_full"] = round(tinfo["tonemapped_lap_full"] / tinfo["lit_hdr_lap_full"], 4)
                    tinfo["tm_over_lit_roi"] = round(tinfo["tonemapped_lap_roi"] / max(tinfo["lit_hdr_lap_roi"], 1e-6), 4)
                if tinfo.get("albedo_lap_full", 0) > 0 and "lit_hdr_lap_full" in tinfo:
                    tinfo["lit_over_alb_roi"] = round(tinfo["lit_hdr_lap_roi"] / max(tinfo["albedo_lap_roi"], 1e-6), 4)
                fentry["tiers"][str(hh)] = tinfo
            arm_res["frames"].append(fentry)

        for hh in ("540", "720", "1080", "1440"):
            tma = sorted(f["tiers"][hh]["tm_over_alb_roi"] for f in arm_res["frames"] if hh in f["tiers"] and "tm_over_alb_roi" in f["tiers"][hh])
            tma_full = sorted(f["tiers"][hh]["tm_over_alb_full"] for f in arm_res["frames"] if hh in f["tiers"] and "tm_over_alb_full" in f["tiers"][hh])
            tml = sorted(f["tiers"][hh]["tm_over_lit_roi"] for f in arm_res["frames"] if hh in f["tiers"] and "tm_over_lit_roi" in f["tiers"][hh])
            lia = sorted(f["tiers"][hh]["lit_over_alb_roi"] for f in arm_res["frames"] if hh in f["tiers"] and "lit_over_alb_roi" in f["tiers"][hh])
            mvs = sorted(f["tiers"][hh]["mv_p90_px"] for f in arm_res["frames"] if hh in f["tiers"] and "mv_p90_px" in f["tiers"][hh])
            if tma:
                arm_res["tier_summary"][hh] = {
                    "n": len(tma),
                    "tm_over_alb_roi_min": tma[0],
                    "tm_over_alb_roi_p10": tma[max(0, int(len(tma) * 0.1))],
                    "tm_over_alb_roi_med": tma[len(tma) // 2],
                    "tm_over_alb_roi_max": tma[-1],
                    "tm_over_alb_roi_lt_0p30": sum(1 for x in tma if x < 0.30),
                    "tm_over_alb_full_min": tma_full[0],
                    "tm_over_alb_full_med": tma_full[len(tma_full) // 2],
                    "tm_over_lit_roi_min": tml[0] if tml else None,
                    "tm_over_lit_roi_med": tml[len(tml) // 2] if tml else None,
                    "lit_over_alb_roi_min": lia[0] if lia else None,
                    "lit_over_alb_roi_med": lia[len(lia) // 2] if lia else None,
                    "mv_p90_px_med": mvs[len(mvs) // 2] if mvs else None,
                    "mv_p90_px_max": mvs[-1] if mvs else None,
                }

        valid = [f for f in arm_res["frames"] if "1080" in f["tiers"] and "tm_over_alb_roi" in f["tiers"]["1080"]]
        if valid:
            worst = min(valid, key=lambda f: f["tiers"]["1080"]["tm_over_alb_roi"])
            fastest = max(valid, key=lambda f: f["tiers"]["1080"].get("mv_p90_px", 0.0))
            arm_res["worst_1080_frame"] = worst["frame"]
            arm_res["fastest_1080_frame"] = fastest["frame"]
            for tag, fnum in (("worst", worst["frame"]), ("fastest", fastest["frame"])):
                rj = json.load(open(os.path.join(bdir, f"f{fnum:010d}.replay.json"), encoding="utf-8"))
                fmap = parse_files(bdir, rj)
                for hh in (540, 720, 1080, 1440):
                    panels = []
                    fulls = []
                    for kind in ("g_a1", "l_a0", "t_a0"):
                        if (kind, hh) in fmap:
                            fp, w, h, fmt = fmap[(kind, hh)]
                            raw = open(fp, "rb").read()
                            rgb = decode_b10g11r11(raw, w, h) if fmt == 122 else decode_rgba8(raw, w, h)
                            ch, cw = h // 2, w // 2
                            rad = min(h // 3, w // 5)
                            crop = Image.fromarray(rgb[ch - rad:ch + rad, cw - rad:cw + rad]).resize((320, 320), Image.LANCZOS)
                            panels.append(crop)
                            if hh == 1080:
                                fulls.append(Image.fromarray(rgb).resize((480, int(h * 480 / w)), Image.LANCZOS))
                    if len(panels) == 3:
                        sheet = Image.new("RGB", (960, 320))
                        for idx, p in enumerate(panels):
                            sheet.paste(p, (idx * 320, 0))
                        sheet.save(os.path.join(dst_dir, f"sheet_{arm_name}_{tag}_f{fnum}_{hh}p.jpg"), quality=92)
                    if len(fulls) == 3:
                        fw, fh = fulls[0].size
                        fsheet = Image.new("RGB", (fw * 3, fh))
                        for idx, p in enumerate(fulls):
                            fsheet.paste(p, (idx * fw, 0))
                        fsheet.save(os.path.join(dst_dir, f"full_{arm_name}_{tag}_f{fnum}_1080p.jpg"), quality=90)
        results[arm_name] = arm_res

    with open(os.path.join(dst_dir, "ab_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    return results


def run_capture(a):
    import fps_cap_audit as fca
    import gi_enter
    import selfsr_ab as ab
    from cruise import lock_fds
    from graphics_preset_ab import _read_prefs_bytes, _restore_prefs_bytes

    out = os.path.join(
        os.environ.get("PF_JOB_OUT") or os.path.join(ROOT, "_runs"),
        f"motion_blur_ab_{time.strftime('%Y%m%d-%H%M%S')}",
    )
    os.makedirs(out, exist_ok=True)
    dev = ab.Dev(a.serial)
    rec = {
        "schema": "hgamey/motion-blur-ab@1",
        "pkg": a.pkg,
        "heights": a.heights,
        "burst": a.burst,
        "keep_off": a.keep_off,
        "experiment_commit": os.environ.get("PF_EXPERIMENT_COMMIT"),
        "steps": [],
        "arms": {},
    }

    def save_report():
        with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)

    def step(msg):
        rec["steps"].append({"t": round(time.time(), 1), "msg": msg})
        print(msg, flush=True)
        save_report()

    prefs_before_bytes = _read_prefs_bytes(a.serial, a.pkg, lock_fds)
    if not prefs_before_bytes:
        step("无法读取 playerprefs.xml，中止以防无法恢复")
        return 1
    prefs_before_sha = hashlib.sha256(prefs_before_bytes).hexdigest()
    prefs_before = parse_motion_blur_prefs(prefs_before_bytes.decode("utf-8", "replace"))
    rec["before"] = {
        "prefs_sha256": prefs_before_sha,
        "prefs": prefs_before,
        "debug.vulkan.layers": dev.prop("debug.vulkan.layers"),
        "knobs": dev.shell("getprop | grep '^\\[debug.knobs' | grep -v ': \\[\\]'", ok=(0, 1)).strip(),
    }
    if rec["before"]["debug.vulkan.layers"] or rec["before"]["knobs"]:
        step(f"手机上已有层或 knobs 残留，中止: {rec['before']}")
        return 1
    step(f"已备份 playerprefs.xml ({len(prefs_before_bytes)} B, sha256={prefs_before_sha[:12]}), motionBlur={prefs_before.get('motionBlur')}")

    try:
        dev.shell("input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard")
        dev.su("echo 1 > /sys/kernel/fan/fan_enable 2>/dev/null || true", check=False)

        # Arm A: 基线（动态模糊=非常高）
        rec["arms"]["blur_on"] = _capture_arm(a, dev, out, "blur_on", fca, gi_enter, ab, lock_fds, step)
        save_report()

        # UI 切换「动态模糊」->「关闭」并核对 playerprefs 差分
        tog = _toggle_motion_blur_off(a, dev, out, fca, gi_enter, lock_fds, step)
        pdiff = diff_motion_blur_prefs(prefs_before, tog.get("prefs_after"))
        rec["toggle"] = {**tog, "diff": pdiff}
        step(f"[toggle] playerprefs 差分: {json.dumps(pdiff, ensure_ascii=False)}")
        g11 = pdiff["global_perf_items_changed"].get("11", {}).get("after")
        c11 = pdiff["custom_grades_changed"].get("11", {}).get("after")
        if g11 != 0:
            raise RuntimeError(f"UI 切换动态模糊后 entryType=11 不是关闭(0): global_11={g11}, custom_11={c11}")

        # Arm B: 动态模糊=关闭
        rec["arms"]["blur_off"] = _capture_arm(a, dev, out, "blur_off", fca, gi_enter, ab, lock_fds, step)
        rec["ok"] = bool(rec["arms"]["blur_on"].get("ok") and rec["arms"]["blur_off"].get("ok"))
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
        step(rec["error"])
    finally:
        dev.su("echo 0 > /sys/kernel/fan/fan_enable 2>/dev/null || true", check=False)
        dev.shell(f"am force-stop {shlex.quote(a.pkg)}")
        if a.keep_off and rec.get("ok"):
            prefs_ok, prefs_msg = True, "kept_off_by_flag"
        else:
            prefs_ok, prefs_msg = _restore_prefs_bytes(a.serial, a.pkg, prefs_before_bytes, lock_fds)
        for k in re.findall(r"^\[(debug\.knobs\.[^\]]+)\]: \[.+\]$", dev.shell("getprop"), re.M):
            dev.shell(f"setprop {k} ''")
        dev.shell("input keyevent KEYCODE_HOME")
        time.sleep(1.5)
        layer_ok, layer_info = ab.layer_absent(dev, a.pkg)
        rec["restore"] = {
            "prefs_restored": prefs_ok,
            "prefs_msg": prefs_msg,
            "layer_removed": layer_ok,
            "layer_info": layer_info,
            "game_running": bool(dev.shell(f"pidof {shlex.quote(a.pkg)}", ok=(0, 1)).strip()),
        }
        rec["restore"]["ok"] = bool(prefs_ok and layer_ok and not rec["restore"]["game_running"])
        save_report()
        step(f"收尾完成: {json.dumps(rec['restore'], ensure_ascii=False)}")

    analysis = analyze_run(out)
    if analysis:
        rec["analysis_summary"] = {
            k: {
                "tonemap_bindings": v.get("tonemap_bindings"),
                "passes_post_ops": (v.get("passes_post") or {}).get("ops"),
                "tier_summary": v.get("tier_summary"),
                "worst_1080_frame": v.get("worst_1080_frame"),
                "fastest_1080_frame": v.get("fastest_1080_frame"),
            }
            for k, v in analysis.items()
        }
        save_report()
        step("分析摘要: " + json.dumps(rec["analysis_summary"], ensure_ascii=False))
    return 0 if (rec.get("ok") and rec["restore"].get("ok")) else 1


def audit_datasets(job_specs, max_frames=60):
    """中心只读盘点：对一组已登记数据集（<结果ID>=<含 dataset-manifest.json 的作业ID>）抽样检测动态模糊占比。"""
    import numpy as np
    from PIL import Image
    import mv_dt_qc as q
    import read_frame as rf

    jobs_dir = os.environ.get("HG_JOBS_DIR")
    archive_root = os.environ.get("HG_DATASET_ARCHIVE")
    if not jobs_dir:
        raise RuntimeError("--audit-job 需要 HG_JOBS_DIR")

    def lap_and_grad(rgb):
        gray = 0.299 * rgb[..., 0].astype(np.float32) + 0.587 * rgb[..., 1].astype(np.float32) + 0.114 * rgb[..., 2].astype(np.float32)
        lap = -4.0 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
        gx = float(np.abs(gray[:, 1:] - gray[:, :-1]).mean())
        gy = float(np.abs(gray[1:, :] - gray[:-1, :]).mean())
        return float(np.var(lap)), gx, gy

    def roi_crop(rgb):
        hh, ww = rgb.shape[:2]
        return rgb[int(0.30 * hh):int(0.75 * hh), int(0.35 * ww):int(0.65 * ww)]

    def resolve_ref(ref_path, manifest_dir):
        p = q._resolve_manifest_ref(ref_path, archive_root, {})
        if not p.is_absolute():
            p = os.path.join(manifest_dir, str(p))
        return str(p)

    def load_rgb(item, path):
        if str(path).endswith(".png"):
            with Image.open(path) as im:
                return np.asarray(im)[..., :3]
        return rf.read_file("tonemapped", {**item, "file": os.path.basename(path)}, path)[..., :3]

    out = []
    for spec in job_specs:
        rid, jid = spec.split("=", 1)
        mpath = os.path.join(jobs_dir, jid, "out", "dataset-manifest.json")
        if not os.path.isfile(mpath):
            out.append({"dataset": rid, "manifest_job": jid, "error": f"missing {mpath}"})
            continue
        mdir = os.path.dirname(mpath)
        doc = json.load(open(mpath, encoding="utf-8"))
        all_frames = [f for f in doc.get("frames", []) if "previous_of" not in f]
        if max_frames > 0 and len(all_frames) > max_frames:
            idxs = [int(round(i * (len(all_frames) - 1) / (max_frames - 1))) for i in range(max_frames)]
            sampled = [all_frames[i] for i in dict.fromkeys(idxs)]
        else:
            sampled = all_frames
        channels = sorted((doc.get("channels") or {}).keys())
        tm_alb_ratios, tm_laps, mv_p90s = [], [], []
        blur_frames = []
        read_errors = 0
        tier_used = None
        for f in sampled:
            tiers = f.get("tiers") or {}
            cand = sorted(
                (t for t, chs in tiers.items() if "tonemapped" in chs),
                key=lambda t: int(t.split("x")[1]),
            )
            if not cand:
                continue
            tier = cand[0]
            tier_used = tier
            chs = tiers[tier]
            try:
                tm_path = resolve_ref(chs["tonemapped"]["path"], mdir)
                tm_rgb = load_rgb(chs["tonemapped"], tm_path)
            except Exception:
                read_errors += 1
                continue
            tm_lap_r, tm_gx_r, tm_gy_r = lap_and_grad(roi_crop(tm_rgb))
            tm_laps.append(tm_lap_r)
            mv_p90 = None
            if "motion_vectors" in chs:
                try:
                    mv_path = resolve_ref(chs["motion_vectors"]["path"], mdir)
                    mv = rf.read_file("motion_vectors", {**chs["motion_vectors"], "file": os.path.basename(mv_path)}, mv_path)
                    mv_p90 = float(np.percentile(np.hypot(mv[..., 0], mv[..., 1]), 90))
                    mv_p90s.append((mv_p90, tm_lap_r, f.get("frame")))
                except Exception:
                    pass
            if "albedo" in chs:
                try:
                    alb_path = resolve_ref(chs["albedo"]["path"], mdir)
                    alb_rgb = load_rgb(chs["albedo"], alb_path)
                    alb_lap_r, _, _ = lap_and_grad(roi_crop(alb_rgb))
                    ratio = tm_lap_r / max(alb_lap_r, 1e-6)
                    tm_alb_ratios.append((ratio, f.get("frame"), mv_p90))
                    if ratio < 0.30:
                        blur_frames.append({"frame": f.get("frame"), "tm_over_alb_roi": round(ratio, 4), "mv_p90_px": round(mv_p90, 2) if mv_p90 is not None else None})
                except Exception:
                    read_errors += 1

        rec = {
            "dataset": rid,
            "manifest_job": jid,
            "total_frames": len(all_frames),
            "sampled": len(sampled),
            "read_errors": read_errors,
            "tier_used": tier_used,
            "channels": channels,
            "has_albedo": "albedo" in channels,
            "has_mv": "motion_vectors" in channels,
        }
        if tm_alb_ratios:
            vals = sorted(x[0] for x in tm_alb_ratios)
            rec["tm_over_alb_roi_min"] = round(vals[0], 4)
            rec["tm_over_alb_roi_p10"] = round(vals[max(0, int(len(vals) * 0.1))], 4)
            rec["tm_over_alb_roi_med"] = round(vals[len(vals) // 2], 4)
            rec["blur_count_lt_0p30"] = len(blur_frames)
            rec["blur_frac_lt_0p30"] = round(len(blur_frames) / len(tm_alb_ratios), 4)
            rec["worst_frames"] = [
                {"frame": f, "tm_over_alb_roi": round(r, 4), "mv_p90_px": round(m, 2) if m is not None else None}
                for r, f, m in sorted(tm_alb_ratios)[:5]
            ]
        if mv_p90s:
            mvs_sorted = sorted(mv_p90s, key=lambda x: x[0])
            q_n = max(1, len(mvs_sorted) // 4)
            slow_med = float(np.median([x[1] for x in mvs_sorted[:q_n]]))
            fast_med = float(np.median([x[1] for x in mvs_sorted[-q_n:]]))
            rec["mv_p90_px_med"] = round(mvs_sorted[len(mvs_sorted) // 2][0], 2)
            rec["mv_p90_px_max"] = round(mvs_sorted[-1][0], 2)
            rec["tm_lap_slow_q_med"] = round(slow_med, 2)
            rec["tm_lap_fast_q_med"] = round(fast_med, 2)
            rec["tm_lap_fast_over_slow"] = round(fast_med / max(slow_med, 1e-6), 4)
            # Flag severe lap collapse on high-MV frames (for albedo-free datasets)
            med_lap = float(np.median(tm_laps)) if tm_laps else 0.0
            rec["tm_lap_roi_med"] = round(med_lap, 2)
            rec["tm_lap_roi_min"] = round(min(tm_laps), 2) if tm_laps else None
            rec["fast_low_lap_count"] = sum(
                1 for mv_v, lap_v, _ in mv_p90s if mv_v >= 15.0 and med_lap > 0 and lap_v < 0.25 * med_lap
            )
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser(description="原神动态模糊开关 A/B 实机对照（跑动/冲刺/急转四档）")
    ap.add_argument("serial", nargs="?", help="设备串号（平台作业传 @serial）")
    ap.add_argument("--so", default="", help="采集层 .so 路径（平台作业传 @layer）")
    ap.add_argument("--pkg", default="com.miHoYo.Yuanshen")
    ap.add_argument("--heights", default="540,720,1080,1440")
    ap.add_argument("--burst", type=int, default=40)
    ap.add_argument("--keep-off", action="store_true", help="A/B 通过后保留动态模糊关闭状态，不恢复原 playerprefs.xml")
    ap.add_argument("--analyze", metavar="DIR", help="离线分析已有 motion_blur_ab_* 输出目录")
    ap.add_argument("--analyze-job", metavar="JOB_ID", help="中心只读分析已有作业 ID（通过 HG_JOBS_DIR 定位）")
    ap.add_argument("--audit-job", action="append", default=[], metavar="RID=JOB_ID",
                    help="中心只读盘点现行数据集动态模糊帧占比（可重复）")
    ap.add_argument("--audit-frames", type=int, default=60, help="--audit-job 每集抽样帧数（0=全帧，默认 60）")
    a = ap.parse_args()
    if a.audit_job:
        res = audit_datasets(a.audit_job, max_frames=a.audit_frames)
        out_dir = os.environ.get("PF_JOB_OUT")
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "blur_audit.json"), "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2, ensure_ascii=False)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if a.analyze or a.analyze_job:
        if a.analyze_job:
            jobs_dir = os.environ.get("HG_JOBS_DIR")
            if not jobs_dir:
                sys.exit("--analyze-job 需要 HG_JOBS_DIR")
            cands = sorted(glob.glob(os.path.join(jobs_dir, a.analyze_job, "out", "motion_blur_ab_*")))
            if not cands:
                sys.exit(f"未找到作业输出: {a.analyze_job}")
            src_dir = cands[-1]
            dst_dir = os.environ.get("PF_JOB_OUT") or src_dir
        else:
            src_dir = a.analyze
            dst_dir = a.analyze
        res = analyze_run(src_dir, dst_dir)
        if res is None:
            sys.exit("缺少 numpy 或 PIL，无法离线分析")
        summary = {
            k: {
                "frames": len(v.get("frames", [])),
                "frames_with_halfres_mb_binding": v.get("frames_with_halfres_mb_binding"),
                "frames_with_halfres_post_ops": v.get("frames_with_halfres_post_ops"),
                "worst_1080_frame": v.get("worst_1080_frame"),
                "fastest_1080_frame": v.get("fastest_1080_frame"),
                "tier_summary": v.get("tier_summary"),
            }
            for k, v in res.items()
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    if not a.serial or not a.so:
        ap.error("真机采集需要 <serial> 和 --so")
    return run_capture(a)


if __name__ == "__main__":
    sys.exit(main())
