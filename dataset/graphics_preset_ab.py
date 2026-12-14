#!/usr/bin/env python3
"""graphics_preset_ab.py — 高档清晰度对照：当前自定义画质 vs 官方「极高」画质预设 1440p A/B 实测（平台可重跑作业）。

真机采集（执行节点，无 numpy/PIL 依赖）:
    pf-node --experiment <提交> --research <研究ID> --device <设备ref> --max-runtime-seconds 900 --detach \\
      experiment dataset/graphics_preset_ab.py @serial --so <层.so>

离线量化与对比图（有 numpy/PIL）:
    python3 dataset/graphics_preset_ab.py --analyze <拉回的 preset_ab_* 目录> [--out-dir <输出目录>]

说明:
  - Arm A（baseline）：保留当前设备画质设置进大世界静止抓 1440p（albedo + depth + tonemapped + 采样器/贴图审计）；
  - Arm B（max_preset）：先完整备份 playerprefs.xml，经登录门页官方「设置/图像」界面切到「极高」预设（同步记录
    修改前后 playerprefs.xml 的逐项键值变化及打码截图），同机位静止抓 1440p；
  - 收尾在 finally 中按字节原位恢复 playerprefs.xml（校验前后 sha256 与解析键值 100% 一致）、卸载层并清 knobs。
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("PF_ROOT") or os.path.dirname(os.path.dirname(HERE))
PF = os.environ.get("PHONEFARM_BIN") or os.path.join(ROOT, "src", "target", "release", "phonefarm")

SETTINGS_QUALITY_DROPDOWN = (0.8500, 0.3450)
SETTINGS_FPS_DROPDOWN = (0.8500, 0.4900)


def _needs_lease(argv):
    return "--analyze" not in argv and not os.environ.get("PF_LOCK_FDS")


if __name__ == "__main__" and _needs_lease(sys.argv[1:]):
    serial = next((x for x in sys.argv[1:] if not x.startswith("-")), None)
    if not serial:
        sys.exit(__doc__)
    label = os.environ.get("DEVLOCK_LABEL", "")
    os.execv(
        PF,
        [
            PF, "lease", "--serial", serial,
            "--label", (label + "-" if label else "") + f"graphics-preset-ab@{serial}",
            "--", sys.executable, "-I", os.path.abspath(__file__), *sys.argv[1:],
        ],
    )

sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "selfsr")]


def detect_dropdown_rows(shot, x_rel=0.85, y_min_rel=0.36, y_max_rel=0.88):
    """在设置页截图中定位深蓝灰色下拉菜单面板的纵坐标范围 [y0, y1]（像素）。"""
    w, h, buf = shot
    x = int(x_rel * w)
    # 采样 x 附近若干列，判断深蓝灰菜单行 (B > R + 8, 45 <= R <= 105, 55 <= G <= 115, 70 <= B <= 135)
    cols = [max(0, min(w - 1, x + dx)) for dx in (-40, -20, 0, 20, 40)]
    y_hits = []
    for y in range(int(y_min_rel * h), int(y_max_rel * h)):
        hits = 0
        for cx in cols:
            off = (y * w + cx) * 4
            r, g, b = buf[off], buf[off + 1], buf[off + 2]
            if 45 <= r <= 110 and 55 <= g <= 120 and 70 <= b <= 140 and b >= r + 8:
                hits += 1
        if hits >= 4:
            y_hits.append(y)
    if len(y_hits) < 30:
        return None
    return y_hits[0], y_hits[-1]


def pick_highest_quality_y(shot):
    """返回「图像质量」下拉框中「极高」行的点击纵坐标（像素）。
    下拉选项顺序通常为：极低 / 低 / 中 / 高 / 极高（若含自定义则在末行或不含；取倒数第 1 行，
    若面板高度 >= 5.5 行则极高在倒数第 2 行，否则在末行）。
    """
    w, h, _ = shot
    span = detect_dropdown_rows(shot)
    if not span:
        # 兜底：5 项等高（约 0.056*h/行），极高在第 5 行中心
        return int(0.625 * h), {"detected": False}
    y0, y1 = span
    box_h = y1 - y0
    row_h = max(1.0, 0.056 * h)
    est_rows = max(1, int(round(box_h / row_h)))
    # 原神移动端图像质量下拉项：5 项时为 [极低, 低, 中, 高, 极高] -> 索引 4（末行）；
    # 6 项时末尾多一项「自定义」 -> 极高在索引 4（倒数第 2 行）
    target_idx = 4 if est_rows >= 5 else (est_rows - 1)
    step = box_h / est_rows
    y_click = int(y0 + (target_idx + 0.5) * step)
    return y_click, {"detected": True, "y0": y0, "y1": y1, "est_rows": est_rows, "target_idx": target_idx, "y_click": y_click}


def diff_graphics_prefs(before, after):
    """对比两份 parse_graphics_prefs 快照，列出所有变化的键。"""
    b = before or {}
    a = after or {}
    bg = b.get("custom_grades") or {}
    ag = a.get("custom_grades") or {}
    changed = {}
    for k in sorted(set(bg) | set(ag), key=lambda x: int(x) if str(x).isdigit() else 999):
        if bg.get(k) != ag.get(k):
            changed[str(k)] = {"before": bg.get(k), "after": ag.get(k)}
    return {
        "current_grade": {"before": b.get("current_grade"), "after": a.get("current_grade")},
        "custom_grades_changed": changed,
    }


def _pull_file(serial, remote, local, lock_fds_fn):
    r = subprocess.run(
        ["adb", "-s", serial, "exec-out", f"su -c {shlex.quote('cat ' + shlex.quote(remote))}"],
        capture_output=True, timeout=300, pass_fds=lock_fds_fn(),
    )
    if r.returncode != 0 or not r.stdout:
        return 0
    with open(local, "wb") as f:
        f.write(r.stdout)
    return len(r.stdout)


def _read_prefs_bytes(serial, pkg, lock_fds_fn):
    prefs_path = f"/data/data/{pkg}/shared_prefs/{pkg}.v2.playerprefs.xml"
    r = subprocess.run(
        ["adb", "-s", serial, "exec-out", f"su -c {shlex.quote('cat ' + shlex.quote(prefs_path))}"],
        capture_output=True, timeout=60, pass_fds=lock_fds_fn(),
    )
    if r.returncode != 0 or not r.stdout:
        return b""
    return r.stdout


def _restore_prefs_bytes(serial, pkg, raw_bytes, lock_fds_fn):
    """原位写回 playerprefs.xml（不 unlink，保留原属主、权限与 SELinux 上下文）。"""
    prefs_path = f"/data/data/{pkg}/shared_prefs/{pkg}.v2.playerprefs.xml"
    tmp_remote = "/data/local/tmp/_pf_preset_restore.xml"
    r1 = subprocess.run(
        ["adb", "-s", serial, "shell", f"cat > {shlex.quote(tmp_remote)}"],
        input=raw_bytes, capture_output=True, timeout=60, pass_fds=lock_fds_fn(),
    )
    if r1.returncode != 0:
        return False, f"stage_failed:{r1.returncode}"
    r2 = subprocess.run(
        ["adb", "-s", serial, "shell",
         f"su -c {shlex.quote(f'cat {tmp_remote} > {prefs_path} && rm -f {tmp_remote}')}"],
        capture_output=True, timeout=60, pass_fds=lock_fds_fn(),
    )
    if r2.returncode != 0:
        return False, f"copy_failed:{r2.returncode}"
    check = _read_prefs_bytes(serial, pkg, lock_fds_fn)
    ok = hashlib.sha256(check).hexdigest() == hashlib.sha256(raw_bytes).hexdigest()
    return ok, "sha256_match" if ok else f"sha256_mismatch:{len(check)}!={len(raw_bytes)}"


def _capture_one_arm(a, dev, out, arm_name, switch_to_max, fca, gi_enter, ab, lock_fds_fn, step):
    """在独立会话中进大世界并抓一帧 1440p（必要时先在门页设置切到「极高」）。"""
    arm_dir = os.path.join(out, arm_name)
    os.makedirs(arm_dir, exist_ok=True)
    dump_base = f"/data/data/{a.pkg}/files/preset_ab_{arm_name}"
    dev.shell(f"am force-stop {shlex.quote(a.pkg)}")
    dev.su(f"rm -rf {shlex.quote(dump_base)}")
    for k, v in (
        ("debug.knobs.framedump", "1"),
        ("debug.knobs.framedump_dir", dump_base),
        ("debug.knobs.framedump_n", "16"),
        ("debug.knobs.framedump_replay_beauty", "1"),
        ("debug.knobs.framedump_beauty_stage", "full"),
        ("debug.knobs.framedump_replay_heights", a.heights),
        ("debug.knobs.framedump_beauty_read", "albedo,depth,tone"),
        ("debug.knobs.framedump_go", ""),
        ("debug.knobs.framedump_mip_bias", "0"),
    ):
        dev.shell(f"setprop {k} {shlex.quote(v)}")

    sdir = os.path.join(arm_dir, "session")
    proc = subprocess.Popen(
        [
            PF, "gray-layer", "session", "--mode", "probe",
            "--package", a.pkg, "--serial", a.serial, "--so", a.so,
            "--out", sdir, "--max-seconds", "900",
        ],
        stdout=open(sdir + ".log", "w"), stderr=subprocess.STDOUT,
        env=ab.SESSION_ENV, pass_fds=lock_fds_fn(),
    )
    arm = {"name": arm_name, "ok": False}
    try:
        phase = None
        for _ in range(180):
            time.sleep(2)
            if proc.poll() is not None:
                break
            code, s = ab.pf_json(PF, "gray-layer", "session-status", "--out", sdir, "--json")
            phase = s.get("phase") if code == 0 else None
            if phase == "ready":
                break
        if phase != "ready":
            raise RuntimeError(f"session not ready (phase={phase}, exit={proc.poll()})")
        step(f"[{arm_name}] 会话就绪")

        if switch_to_max:
            # 等待门页齿轮出现，进官方设置把「图像质量」切到「极高」（并保持 60fps）
            gear_hits = 0
            shot_door = None
            t0 = time.time()
            while time.time() - t0 < 150:
                shot = gi_enter.raw_shot(a.serial)
                if shot:
                    if fca.door_gear_visible(shot):
                        gear_hits += 1
                        if gear_hits >= 2:
                            shot_door = shot
                            break
                    else:
                        gear_hits = 0
                    if gi_enter.has_enter_bar(shot):
                        # 进门前已登录门页；稍等或直接看齿轮
                        pass
                time.sleep(2.0)
            if not shot_door:
                raise RuntimeError("门页设置齿轮未出现，无法切换极高预设")
            W, H, _ = shot_door
            shot_set = None
            for _ in range(3):
                dev.shell(f"input tap {int(fca.DOOR_GEAR_BTN[0] * W)} {int(fca.DOOR_GEAR_BTN[1] * H)}")
                time.sleep(3.0)
                cand = gi_enter.raw_shot(a.serial)
                if cand and fca.settings_page_visible(cand):
                    shot_set = cand
                    break
            if not shot_set:
                raise RuntimeError("未能打开设置页")
            fca.redact_and_save_shot(shot_set, os.path.join(arm_dir, "settings_before_switch.png"))

            # 点「图像质量」下拉框
            dev.shell(f"input tap {int(SETTINGS_QUALITY_DROPDOWN[0] * W)} {int(SETTINGS_QUALITY_DROPDOWN[1] * H)}")
            time.sleep(1.5)
            shot_opt = gi_enter.raw_shot(a.serial)
            if shot_opt:
                fca.redact_and_save_shot(shot_opt, os.path.join(arm_dir, "settings_quality_options.png"))
            y_click, pick_info = pick_highest_quality_y(shot_opt or shot_set)
            arm["quality_pick"] = pick_info
            dev.shell(f"input tap {int(SETTINGS_QUALITY_DROPDOWN[0] * W)} {y_click}")
            time.sleep(2.0)
            shot_after = gi_enter.raw_shot(a.serial)
            if shot_after:
                fca.redact_and_save_shot(shot_after, os.path.join(arm_dir, "settings_after_quality.png"))
                # 若弹出「极高画质可能导致发热」二次确认框，点右侧确认按钮
                if not fca.settings_page_visible(shot_after):
                    dev.shell(f"input tap {int(0.62 * W)} {int(0.71 * H)}")
                    time.sleep(1.8)
                    shot_after2 = gi_enter.raw_shot(a.serial)
                    if shot_after2:
                        fca.redact_and_save_shot(shot_after2, os.path.join(arm_dir, "settings_after_confirm.png"))
            # 切回 60fps（部分预设会把帧率设为 30，保持帧率一致便于严格对照）
            dev.shell(f"input tap {int(SETTINGS_FPS_DROPDOWN[0] * W)} {int(SETTINGS_FPS_DROPDOWN[1] * H)}")
            time.sleep(1.2)
            shot_fps = gi_enter.raw_shot(a.serial)
            if shot_fps:
                fspan = detect_dropdown_rows(shot_fps, x_rel=0.85, y_min_rel=0.50, y_max_rel=0.85)
                if fspan:
                    # 60 在末行
                    fy = int(fspan[1] - 0.028 * H)
                    dev.shell(f"input tap {int(SETTINGS_FPS_DROPDOWN[0] * W)} {fy}")
                    time.sleep(1.5)
            shot_final = gi_enter.raw_shot(a.serial)
            if shot_final:
                fca.redact_and_save_shot(shot_final, os.path.join(arm_dir, "settings_final.png"))
            # 关闭设置页
            dev.shell(f"input tap {int(fca.SETTINGS_CLOSE_BTN[0] * W)} {int(fca.SETTINGS_CLOSE_BTN[1] * H)}")
            time.sleep(1.8)
            cand_close = gi_enter.raw_shot(a.serial)
            if cand_close and fca.settings_page_visible(cand_close):
                dev.shell(f"input tap {int(fca.SETTINGS_CLOSE_BTN[0] * W)} {int(fca.SETTINGS_CLOSE_BTN[1] * H)}")
                time.sleep(1.8)
            step(f"[{arm_name}] 已在官方设置页切换极高预设并关闭设置")

        ok, secs, taps = gi_enter.enter_world(
            a.serial, a.pkg, cold=False, timeout=480, log=step,
            fail_png=os.path.join(arm_dir, "enter_fail.png"),
        )
        arm["enter"] = {"ok": ok, "seconds": secs, "taps": taps}
        if not ok:
            raise RuntimeError(f"{arm_name}: 未能进入大世界")
        time.sleep(8)
        shot_w = gi_enter.raw_shot(a.serial)
        if shot_w:
            fca.redact_and_save_shot(shot_w, os.path.join(arm_dir, "world_redacted.png"))

        # 读取进世界后的实时画质 prefs 快照
        arm["graphics_prefs"] = fca.parse_graphics_prefs(
            _read_prefs_bytes(a.serial, a.pkg, lock_fds_fn).decode("utf-8", "replace")
        )

        # 触发一次重画抓帧
        tag = f"cap_{arm_name}"
        dev.shell(f"setprop debug.knobs.framedump_go {shlex.quote(tag)}")
        remote_dir = f"{dump_base}/{tag}"
        remote_json = f"{remote_dir}/replay.json"
        got = False
        for _ in range(90):
            time.sleep(1)
            if dev.su(f"ls {shlex.quote(remote_json)} 2>/dev/null").strip():
                got = True
                break
        if not got:
            raise RuntimeError(f"{arm_name}: replay.json timeout")
        local_json = os.path.join(arm_dir, "replay.json")
        _pull_file(a.serial, remote_json, local_json, lock_fds_fn)
        rj = json.load(open(local_json, encoding="utf-8"))
        arm["frame"] = rj.get("frame")
        arm["fence_ok"] = rj.get("fence_ok")
        arm["gbuf_sampler_audit"] = rj.get("gbuf_sampler_audit")
        arm["engine_dt_s"] = rj.get("engine_dt_s")
        arm["wall_ns"] = rj.get("wall_ns")
        pulled = []
        for fname in rj.get("files", []):
            if not isinstance(fname, str) or "WRITE_FAILED" in fname:
                continue
            if re.search(r"_replay_(g_a1|g_a3|t_a0)_", fname):
                nb = _pull_file(a.serial, f"{remote_dir}/{fname}", os.path.join(arm_dir, fname), lock_fds_fn)
                if nb > 0:
                    pulled.append({"file": fname, "bytes": nb})
        arm["pulled"] = pulled
        arm["ok"] = bool(rj.get("fence_ok") and pulled)
        step(f"[{arm_name}] 采帧完成 ok={arm['ok']} files={len(pulled)} audit={arm.get('gbuf_sampler_audit')}")
    finally:
        if proc.poll() is None:
            ab.session_action(PF, sdir, "stop")
        try:
            proc.wait(timeout=300)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=60)
        dev.shell(f"am force-stop {shlex.quote(a.pkg)}")
        dev.su(f"rm -rf {shlex.quote(dump_base)}")
    return arm


def run_capture(a):
    import fps_cap_audit as fca
    import gi_enter
    import selfsr_ab as ab
    from cruise import lock_fds

    out = os.path.join(
        os.environ.get("PF_JOB_OUT") or os.path.join(ROOT, "_runs"),
        f"preset_ab_{time.strftime('%Y%m%d-%H%M%S')}",
    )
    os.makedirs(out, exist_ok=True)
    dev = ab.Dev(a.serial)
    rec = {
        "schema": "hgamey/graphics-preset-ab@1",
        "pkg": a.pkg,
        "heights": a.heights,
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

    m = re.search(r"versionName=(\S+)", dev.shell(f"dumpsys package {shlex.quote(a.pkg)} | grep versionName"))
    rec["game_version"] = m.group(1) if m else None
    rec["device_model"] = dev.prop("ro.product.model")
    prefs_before_bytes = _read_prefs_bytes(a.serial, a.pkg, lock_fds)
    if not prefs_before_bytes:
        step("无法读取 playerprefs.xml，中止以防无法恢复")
        return 1
    prefs_before_sha = hashlib.sha256(prefs_before_bytes).hexdigest()
    rec["before"] = {
        "wm_size": dev.shell("wm size").strip(),
        "debug.vulkan.layers": dev.prop("debug.vulkan.layers"),
        "knobs": dev.shell("getprop | grep '^\\[debug.knobs' | grep -v ': \\[\\]'").strip(),
        "wakefulness": (re.search(r"mWakefulness=(\w+)", dev.shell("dumpsys power")) or [None, None])[1],
        "prefs_sha256": prefs_before_sha,
        "graphics_prefs": fca.parse_graphics_prefs(prefs_before_bytes.decode("utf-8", "replace")),
    }
    if rec["before"]["debug.vulkan.layers"] or rec["before"]["knobs"] or "Override" in rec["before"]["wm_size"]:
        step(f"手机上已有层/knobs/wm size 覆盖，不动: {rec['before']}")
        return 1

    try:
        dev.shell("input keyevent KEYCODE_WAKEUP; am kill-all")
        rec["arms"]["baseline"] = _capture_one_arm(
            a, dev, out, "baseline", False, fca, gi_enter, ab, lock_fds, step
        )
        save_report()
        rec["arms"]["max_preset"] = _capture_one_arm(
            a, dev, out, "max_preset", True, fca, gi_enter, ab, lock_fds, step
        )
        rec["prefs_diff"] = diff_graphics_prefs(
            rec["before"]["graphics_prefs"],
            rec["arms"]["max_preset"].get("graphics_prefs"),
        )
        save_report()
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        step(rec["error"])
    finally:
        dev.shell(f"am force-stop {shlex.quote(a.pkg)}")
        prefs_ok, prefs_msg = _restore_prefs_bytes(a.serial, a.pkg, prefs_before_bytes, lock_fds)
        prefs_after = fca.parse_graphics_prefs(
            _read_prefs_bytes(a.serial, a.pkg, lock_fds).decode("utf-8", "replace")
        )
        for k in re.findall(r"^\[(debug\.knobs\.[^\]]+)\]: \[.+\]$", dev.shell("getprop"), re.M):
            dev.shell(f"setprop {k} ''")
        dev.shell("input keyevent KEYCODE_HOME")
        if rec["before"]["wakefulness"] != "Awake":
            dev.shell("input keyevent KEYCODE_SLEEP")
        time.sleep(2)
        layer_ok, info = ab.layer_absent(dev, a.pkg)
        rec["restore"] = {
            "prefs_restored": prefs_ok,
            "prefs_restore_msg": prefs_msg,
            "prefs_equal": prefs_after == rec["before"]["graphics_prefs"],
            "focus": gi_enter.focus(a.serial)[-160:],
            "wm_size": dev.shell("wm size").strip(),
            "layer_removed": layer_ok,
            "layer_info": info,
            "knobs_left": re.findall(r"^\[(debug\.knobs\.[^\]]+)\]: \[.+\]$", dev.shell("getprop"), re.M),
            "game_running": bool(dev.shell(f"pidof {shlex.quote(a.pkg)}").strip()),
        }
        rec["restore"]["ok"] = bool(
            prefs_ok and rec["restore"]["prefs_equal"] and layer_ok
            and not rec["restore"]["knobs_left"]
            and "Override" not in rec["restore"]["wm_size"]
            and not rec["restore"]["game_running"]
        )
        step("收尾完成")

    ok_all = all(rec["arms"].get(k, {}).get("ok") for k in ("baseline", "max_preset"))
    print(json.dumps({"ok": ok_all, "prefs_diff": rec.get("prefs_diff"), "restore": rec["restore"]}, ensure_ascii=False))
    return 2 if not rec["restore"]["ok"] else (0 if ok_all else 1)


def analyze_capture(capture_dir, out_dir=None):
    """离线对比 baseline 与 max_preset 的清晰度指标、采样器贴图分布并输出并排对比图。"""
    import numpy as np
    from PIL import Image, ImageDraw
    from beauty_batch import decode_rgba8
    from mip_bias_audit import compute_sharpness_metrics

    out_dir = out_dir or capture_dir
    os.makedirs(out_dir, exist_ok=True)
    rep = json.load(open(os.path.join(capture_dir, "report.json"), encoding="utf-8"))

    loaded = {}
    for arm in ("baseline", "max_preset"):
        adir = os.path.join(capture_dir, arm)
        for path in sorted(glob.glob(os.path.join(adir, "f*_replay_*_a[01]_*x*.raw"))):
            m = re.search(r"_replay_(g_a1|t_a0)_(\d+)x(\d+)\.raw$", path)
            if not m:
                continue
            ch = "albedo" if m.group(1) == "g_a1" else "tonemapped"
            w, h = int(m.group(2)), int(m.group(3))
            loaded.setdefault((f"{w}x{h}", ch), {})[arm] = decode_rgba8(open(path, "rb").read(), w, h)

    summary = {
        "capture_dir": capture_dir,
        "prefs_diff": rep.get("prefs_diff"),
        "sampler_audit": {k: (rep.get("arms", {}).get(k) or {}).get("gbuf_sampler_audit") for k in ("baseline", "max_preset")},
        "metrics": {},
        "crops": {},
    }

    for (tier, ch), by_arm in sorted(loaded.items()):
        if not {"baseline", "max_preset"} <= by_arm.keys():
            continue
        b_img, m_img = by_arm["baseline"], by_arm["max_preset"]
        h, w, _ = b_img.shape
        regions = {
            "full": (0, 0, w, h),
            "character": (int(0.42 * w), int(0.32 * h), int(0.58 * w), int(0.86 * h)),
            "cliff_rocks": (int(0.05 * w), int(0.05 * h), int(0.45 * w), int(0.38 * h)),
            "ground_sand": (int(0.02 * w), int(0.45 * h), int(0.36 * w), int(0.95 * h)),
        }
        res_t = {}
        for rname, (x0, y0, x1, y1) in regions.items():
            bm = compute_sharpness_metrics(b_img[y0:y1, x0:x1])
            mm = compute_sharpness_metrics(m_img[y0:y1, x0:x1])
            diff = np.abs(m_img[y0:y1, x0:x1].astype(np.float64) - b_img[y0:y1, x0:x1].astype(np.float64))
            res_t[rname] = {
                "baseline": bm,
                "max_preset": mm,
                "lap_ratio": round(mm["lap_var"] / max(bm["lap_var"], 1e-9), 4),
                "grad_ratio": round(mm["grad_energy"] / max(bm["grad_energy"], 1e-9), 4),
                "mae": round(float(diff.mean()), 4),
            }
        summary["metrics"][f"{tier}/{ch}"] = res_t

        # 并排对比图（角色 + 岩壁）
        for rname, box in (("char", (int(0.43 * w), int(0.33 * h), int(0.57 * w), int(0.85 * h))),
                           ("cliff", (int(0.08 * w), int(0.14 * h), int(0.34 * w), int(0.42 * h)))):
            x0, y0, x1, y1 = box
            c1, c2 = b_img[y0:y1, x0:x1], m_img[y0:y1, x0:x1]
            dv = np.clip(np.abs(c2.astype(np.float64) - c1.astype(np.float64)) * 6.0, 0, 255).astype(np.uint8)
            pw, ph = c1.shape[1], c1.shape[0]
            canvas = Image.new("RGB", (3 * (pw + 8) + 8, ph + 36), (20, 20, 24))
            draw = ImageDraw.Draw(canvas)
            rk = "character" if rname == "char" else "cliff_rocks"
            lr = res_t[rk]["lap_ratio"]
            for i, (arr, lbl) in enumerate((
                (c1, "baseline (current custom)"),
                (c2, f"max_preset (lap {lr:.3f}x)"),
                (dv, "|max - baseline| x6"),
            )):
                x = 8 + i * (pw + 8)
                canvas.paste(Image.fromarray(arr), (x, 28))
                draw.text((x + 4, 6), lbl, fill=(240, 240, 240))
            out_png = os.path.join(out_dir, f"compare_{tier}_{rname}_{ch}.png")
            canvas.save(out_png)
            summary["crops"][f"{tier}/{rname}/{ch}"] = out_png

    with open(os.path.join(out_dir, "preset_ab_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser(description="画质自定义档 vs 官方极高预设 1440p A/B 对照")
    ap.add_argument("serial", nargs="?")
    ap.add_argument("--pkg", default="com.miHoYo.Yuanshen")
    ap.add_argument("--so", help="层 .so 路径")
    ap.add_argument("--heights", default="1440")
    ap.add_argument("--analyze", help="离线分析已拉回的 preset_ab_* 目录")
    ap.add_argument("--out-dir", help="离线分析输出目录")
    a = ap.parse_args()
    if a.analyze:
        analyze_capture(a.analyze, a.out_dir)
        return 0
    if not a.serial or not a.so:
        ap.error("真机采集需要 <serial> 和 --so <层.so>")
    return run_capture(a)


if __name__ == "__main__":
    sys.exit(main())
