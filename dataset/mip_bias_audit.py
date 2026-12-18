#!/usr/bin/env python3
"""mip_bias_audit.py — 高分辨率重画清晰度核查：画质设置快照、采样器/贴图 mip 审计、同场景负 mip LOD bias A/B 量化（平台可重跑作业）。

真机采集（执行节点，无 numpy/PIL 依赖）:
    pf-node --experiment <提交> --research <研究ID> --device <设备ref> --max-runtime-seconds 600 --detach \\
      experiment dataset/mip_bias_audit.py @serial --so <层.so>

离线量化与对比图（有 numpy/PIL）:
    python3 dataset/mip_bias_audit.py --analyze <拉回的 mip_bias_* 目录> [--out-dir <输出目录>]

说明:
  - 同一游戏会话、静止同机位下连续采集多组 mip LOD bias（默认 0, auto, -1.0, -2.0）；
  - 负 mip LOD bias 只作用于重画使用的克隆采样器，不改动游戏自身画面；
  - 同步落盘画质档位快照、G-buffer 采样器/贴图 mip 统计与每帧时钟字段，收尾校验恢复状态。
"""
import argparse
import glob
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
            "--label", (label + "-" if label else "") + f"mip-bias-audit@{serial}",
            "--", sys.executable, "-I", os.path.abspath(__file__), *sys.argv[1:],
        ],
    )

sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "selfsr")]
import adb_root  # noqa: E402


def pull_file(serial, remote, local, lock_fds_fn):
    r = subprocess.run(
        adb_root.adb_root_argv(serial, "exec-out", "cat " + shlex.quote(remote)),
        capture_output=True, timeout=300, pass_fds=lock_fds_fn(),
    )
    if r.returncode != 0 or not r.stdout:
        return 0
    with open(local, "wb") as f:
        f.write(r.stdout)
    return len(r.stdout)


def run_capture(a):
    import fps_cap_audit as fca
    import gi_enter
    import selfsr_ab as ab
    from cruise import lock_fds

    out = os.path.join(
        os.environ.get("PF_JOB_OUT") or os.path.join(ROOT, "_runs"),
        f"mip_bias_{time.strftime('%Y%m%d-%H%M%S')}",
    )
    os.makedirs(out, exist_ok=True)
    dev = ab.Dev(a.serial)
    biases = [x.strip() for x in a.biases.split(",") if x.strip()]
    rec = {
        "schema": "hgamey/mip-bias-audit@1",
        "pkg": a.pkg,
        "heights": a.heights,
        "biases": biases,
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

    m = re.search(r"versionName=(\S+)", dev.shell(f"dumpsys package {shlex.quote(a.pkg)} | grep versionName", ok=(0, 1)))
    rec["game_version"] = m.group(1) if m else None
    rec["device_model"] = dev.prop("ro.product.model")
    rec["before"] = {
        "wm_size": dev.shell("wm size").strip(),
        "debug.vulkan.layers": dev.prop("debug.vulkan.layers"),
        "knobs": dev.shell("getprop | grep '^\\[debug.knobs' | grep -v ': \\[\\]'", ok=(0, 1)).strip(),
        "wakefulness": (re.search(r"mWakefulness=(\w+)", dev.shell("dumpsys power")) or [None, None])[1],
        "graphics_prefs": fca.parse_graphics_prefs(
            dev.su(f"cat /data/data/{a.pkg}/shared_prefs/{a.pkg}.v2.playerprefs.xml 2>/dev/null", check=False)
        ),
    }
    if rec["before"]["debug.vulkan.layers"] or rec["before"]["knobs"] or "Override" in rec["before"]["wm_size"]:
        step(f"手机上已有层/knobs/wm size 覆盖，不动: {rec['before']}")
        return 1

    dump_base = f"/data/data/{a.pkg}/files/mipbias_audit"
    proc, sdir = None, os.path.join(out, "session")
    ok_count = 0
    try:
        dev.shell("input keyevent KEYCODE_WAKEUP; am kill-all")
        dev.shell(f"am force-stop {shlex.quote(a.pkg)}")
        dev.su(f"rm -rf {shlex.quote(dump_base)}")
        # 启动前设好 framedump_replay_beauty 相关属性（会话启动目标应用时 CreateInstance 读入）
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

        proc = subprocess.Popen(
            [
                PF, "gray-layer", "session", "--mode", "probe",
                "--package", a.pkg, "--serial", a.serial, "--so", a.so,
                "--out", sdir, "--max-seconds", "1200",
            ],
            stdout=open(sdir + ".log", "w"), stderr=subprocess.STDOUT,
            env=ab.SESSION_ENV, pass_fds=lock_fds(),
        )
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
        step("会话就绪，开始进世界")

        ok, secs, taps = gi_enter.enter_world(
            a.serial, a.pkg, cold=False, timeout=480, log=step,
            fail_png=os.path.join(out, "enter_fail.png"),
        )
        rec["enter"] = {"ok": ok, "seconds": secs, "taps": taps}
        if not ok:
            raise RuntimeError("未能进入大世界")
        time.sleep(8)
        shot = gi_enter.raw_shot(a.serial)
        if shot:
            fca.redact_and_save_shot(shot, os.path.join(out, "world_redacted.png"))

        # 同机位静止连续触发每档 mip_bias（不移动角色、不转视角，仅间隔 3 秒保证 GPU/写盘清空）
        for idx, bias_val in enumerate(biases):
            tag = f"b{idx}_{re.sub(r'[^A-Za-z0-9]+', '_', bias_val).strip('_')}"
            arm_dir = os.path.join(out, tag)
            os.makedirs(arm_dir, exist_ok=True)
            dev.shell(f"setprop debug.knobs.framedump_mip_bias {shlex.quote(bias_val)}")
            time.sleep(0.5)
            dev.shell(f"setprop debug.knobs.framedump_go {shlex.quote(tag)}")
            remote_dir = f"{dump_base}/{tag}"
            remote_json = f"{remote_dir}/replay.json"
            got = False
            for _ in range(90):
                time.sleep(1)
                if dev.su(f"ls {shlex.quote(remote_json)} 2>/dev/null", check=False).strip():
                    got = True
                    break
            arm = {"bias": bias_val, "tag": tag, "ok": False}
            if got:
                local_json = os.path.join(arm_dir, "replay.json")
                pull_file(a.serial, remote_json, local_json, lock_fds)
                rj = json.load(open(local_json, encoding="utf-8"))
                arm["frame"] = rj.get("frame")
                arm["fence_ok"] = rj.get("fence_ok")
                arm["mip_bias"] = rj.get("mip_bias")
                arm["gbuf_sampler_audit"] = rj.get("gbuf_sampler_audit")
                arm["engine_dt_s"] = rj.get("engine_dt_s")
                arm["engine_smooth_dt_s"] = rj.get("engine_smooth_dt_s")
                arm["engine_time_s"] = rj.get("engine_time_s")
                arm["engine_dt_diag"] = rj.get("engine_dt_diag")
                arm["wall_ns"] = rj.get("wall_ns")
                pulled = []
                for fname in rj.get("files", []):
                    if not isinstance(fname, str) or "WRITE_FAILED" in fname:
                        continue
                    # 拉回 albedo (g_a1) 与 tonemapped (t_a0) 原始文件用于离线拉普拉斯方差量化与对比图
                    if re.search(r"_replay_(g_a1|t_a0)_", fname):
                        nbytes = pull_file(a.serial, f"{remote_dir}/{fname}", os.path.join(arm_dir, fname), lock_fds)
                        if nbytes > 0:
                            pulled.append({"file": fname, "bytes": nbytes})
                arm["pulled"] = pulled
                arm["ok"] = bool(rj.get("fence_ok") and pulled)
                if arm["ok"]:
                    ok_count += 1
                step(f"[{tag}] bias={bias_val} ok={arm['ok']} files={len(pulled)} dt={arm.get('engine_dt_s')} bias_applied={arm.get('mip_bias')}")
            else:
                arm["error"] = "replay.json timeout"
                step(f"[{tag}] bias={bias_val} 超时未落盘")
            rec["arms"][tag] = arm
            save_report()
            time.sleep(3)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        step(rec["error"])
    finally:
        if proc and proc.poll() is None:
            ab.session_action(PF, sdir, "stop")
        if proc:
            try:
                proc.wait(timeout=300)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=60)
        dev.shell(f"am force-stop {shlex.quote(a.pkg)}")
        dev.su(f"rm -rf {shlex.quote(dump_base)}")
        for k in re.findall(r"^\[(debug\.knobs\.[^\]]+)\]: \[.+\]$", dev.shell("getprop"), re.M):
            dev.shell(f"setprop {k} ''")
        dev.shell("input keyevent KEYCODE_HOME")
        if rec["before"]["wakefulness"] != "Awake":
            dev.shell("input keyevent KEYCODE_SLEEP")
        time.sleep(2)
        layer_ok, info = ab.layer_absent(dev, a.pkg)
        rec["restore"] = {
            "focus": gi_enter.focus(a.serial)[-160:],
            "wm_size": dev.shell("wm size").strip(),
            "layer_removed": layer_ok,
            "layer_info": info,
            "knobs_left": re.findall(r"^\[(debug\.knobs\.[^\]]+)\]: \[.+\]$", dev.shell("getprop"), re.M),
            "game_running": bool(dev.shell(f"pidof {shlex.quote(a.pkg)}", ok=(0, 1)).strip()),
        }
        rec["restore"]["ok"] = bool(
            layer_ok and not rec["restore"]["knobs_left"]
            and "Override" not in rec["restore"]["wm_size"]
            and not rec["restore"]["game_running"]
        )
        step("收尾完成")

    print(json.dumps({"ok_arms": ok_count, "total_arms": len(biases), "restore": rec["restore"]}, ensure_ascii=False))
    return 2 if not rec["restore"]["ok"] else (0 if ok_count == len(biases) else 1)


def compute_sharpness_metrics(rgb):
    """计算亮度图的拉普拉斯方差（同 beauty_batch.py）与梯度高频能量。"""
    import numpy as np
    arr = rgb.astype(np.float64)
    luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    lap = (
        luma[:-2, 1:-1] + luma[2:, 1:-1] + luma[1:-1, :-2] + luma[1:-1, 2:]
        - 4.0 * luma[1:-1, 1:-1]
    )
    gx = luma[:, 1:] - luma[:, :-1]
    gy = luma[1:, :] - luma[:-1, :]
    grad_energy = float(np.mean(gx[:-1, :] ** 2 + gy[:, :-1] ** 2))
    return {
        "lap_var": round(float(lap.var()), 4),
        "grad_energy": round(grad_energy, 4),
    }


def analyze_capture(capture_dir, out_dir=None):
    """离线量化不同 mip LOD bias 下的拉普拉斯方差与高频能量，并生成并排放大对比图。"""
    import numpy as np
    from PIL import Image, ImageDraw
    from beauty_batch import decode_rgba8

    out_dir = out_dir or capture_dir
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(capture_dir, "report.json")
    rep = json.load(open(report_path, encoding="utf-8"))
    arms = rep.get("arms", {})
    arm_order = list(arms.keys())
    if not arm_order:
        raise RuntimeError("report.json has no arms")

    # 按 (tier, channel) 收集各臂解码后的 RGB
    loaded = {}
    for tag in arm_order:
        arm_dir = os.path.join(capture_dir, tag)
        for path in sorted(glob.glob(os.path.join(arm_dir, "f*_replay_*_a[01]_*x*.raw"))):
            m = re.search(r"_replay_(g_a1|t_a0)_(\d+)x(\d+)\.raw$", path)
            if not m:
                continue
            ch = "albedo" if m.group(1) == "g_a1" else "tonemapped"
            w, h = int(m.group(2)), int(m.group(3))
            tier = f"{w}x{h}"
            rgb = decode_rgba8(open(path, "rb").read(), w, h)
            # 右下角 UID 区域防御性涂黑（虽然 tonemapped/albedo 无 UI）
            loaded.setdefault((tier, ch), {})[tag] = rgb

    summary = {"capture_dir": capture_dir, "metrics": {}, "crops": {}}
    base_tag = arm_order[0]

    for (tier, ch), by_tag in sorted(loaded.items(), key=lambda kv: (int(kv[0][0].split("x")[1]), kv[0][1])):
        if base_tag not in by_tag:
            continue
        base_img = by_tag[base_tag]
        h, w, _ = base_img.shape
        # 角色与环境裁剪区（基于默认出生点海滩：中心为角色，左侧岩石/地面为环境纹理）
        regions = {
            "full": (0, 0, w, h),
            "character": (int(0.40 * w), int(0.28 * h), int(0.60 * w), int(0.88 * h)),
            "rocks": (int(0.05 * w), int(0.15 * h), int(0.38 * w), int(0.55 * h)),
        }
        tier_res = {}
        base_metrics = {}
        for rname, (x0, y0, x1, y1) in regions.items():
            base_metrics[rname] = compute_sharpness_metrics(base_img[y0:y1, x0:x1])

        for tag in arm_order:
            if tag not in by_tag:
                continue
            img = by_tag[tag]
            arm_m = {"bias": arms[tag]["bias"]}
            for rname, (x0, y0, x1, y1) in regions.items():
                m = compute_sharpness_metrics(img[y0:y1, x0:x1])
                bm = base_metrics[rname]
                diff = np.abs(img[y0:y1, x0:x1].astype(np.float64) - base_img[y0:y1, x0:x1].astype(np.float64))
                arm_m[rname] = {
                    **m,
                    "lap_ratio_vs_base": round(m["lap_var"] / max(bm["lap_var"], 1e-9), 4),
                    "grad_ratio_vs_base": round(m["grad_energy"] / max(bm["grad_energy"], 1e-9), 4),
                    "mae_vs_base": round(float(diff.mean()), 4),
                    "p99_abs_diff": round(float(np.percentile(diff, 99)), 2),
                }
            tier_res[tag] = arm_m
        summary["metrics"][f"{tier}/{ch}"] = tier_res

        # 生成 2x 放大细节对比图（角色躯干/头发 + 岩石纹理）
        if len(by_tag) >= 2:
            # 取角色中心 256x256（按分辨率缩放）做 2x 并排拼图，附 |last - base|*8 差分热力
            cw = max(256, int(0.16 * w))
            ch_px = max(256, int(0.35 * h))
            cx0, cy0 = int(0.42 * w), int(0.36 * h)
            panels = []
            labels = []
            for tag in arm_order:
                if tag in by_tag:
                    crop = by_tag[tag][cy0:cy0 + ch_px, cx0:cx0 + cw]
                    panels.append(crop)
                    lap_r = tier_res[tag]["character"]["lap_ratio_vs_base"]
                    labels.append(f"bias={arms[tag]['bias']} (lap {lap_r:.3f}x)")
            # 追加最后档与基线的 8x 绝对差图
            last_img = by_tag[arm_order[-1]]
            diff_vis = np.clip(
                np.abs(last_img[cy0:cy0 + ch_px, cx0:cx0 + cw].astype(np.float64) - base_img[cy0:cy0 + ch_px, cx0:cx0 + cw].astype(np.float64)) * 8.0,
                0, 255,
            ).astype(np.uint8)
            panels.append(diff_vis)
            labels.append(f"|bias={arms[arm_order[-1]]['bias']} - 0| x8")

            pw, ph = panels[0].shape[1], panels[0].shape[0]
            pad = 8
            hdr = 28
            canvas = Image.new("RGB", (len(panels) * (pw + pad) + pad, ph + hdr + pad), (20, 20, 24))
            draw = ImageDraw.Draw(canvas)
            for idx, (arr, lbl) in enumerate(zip(panels, labels)):
                x = pad + idx * (pw + pad)
                canvas.paste(Image.fromarray(arr), (x, hdr))
                draw.text((x + 4, 6), lbl, fill=(240, 240, 240))
            out_png = os.path.join(out_dir, f"compare_{tier}_{ch}.png")
            canvas.save(out_png)
            summary["crops"][f"{tier}/{ch}"] = out_png

    out_json = os.path.join(out_dir, "mip_bias_analysis.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary["metrics"], ensure_ascii=False, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser(description="高分辨率重画清晰度与负 mip LOD bias 核查")
    ap.add_argument("serial", nargs="?")
    ap.add_argument("--pkg", default="com.miHoYo.Yuanshen")
    ap.add_argument("--so", help="层 .so 路径")
    ap.add_argument("--heights", default="1080,1440,2160")
    ap.add_argument("--biases", default="0,auto,-1.0,-2.0", help="同机位依次测试的 mip LOD bias 列表")
    ap.add_argument("--analyze", help="离线分析已拉回的 mip_bias_* 目录")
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
