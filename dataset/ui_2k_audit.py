#!/usr/bin/env python3
"""ui_2k_audit.py — 核查调大系统显示尺寸/密度后，原神交换链与界面字形/图集尺寸是否跟着变大（平台可重跑作业）。

    python3 -I dataset/ui_2k_audit.py <serial> [--pkg 包名] [--size 1440x3184] [--density 616]
平台上:
    pf-node --experiment <提交> --research <研究ID> --device <设备ref> --detach \\
      experiment dataset/ui_2k_audit.py @serial

流程（全部在同一 job 内完成，显示设置通过 phonefarm --wm-size/--wm-density 选项设置并在会话结束时自动还原）:
  1. 基线轮（原生显示尺寸/密度）：phonefarm gray-layer session --mode frameaudit 启动游戏，进大世界，
     抓 knobs_frameaudit.json、dumpsys SurfaceFlinger 图层尺寸与 wm size/density，停会话并验证恢复。
  2. 放大轮（通过 phonefarm --wm-size <W>x<H> [--wm-density <DPI>]）：同样进大世界，
     抓 knobs_frameaudit.json、dumpsys SurfaceFlinger 图层尺寸与 wm size/density，停会话后确认 wm size/density 已自动 reset。
  3. 解析两轮 frame-audit JSON，逐项对比：
     - 系统报告显示尺寸（wm size / DisplayInfo）
     - 游戏交换链尺寸（swapchain w×h 与像素数 MP）
     - 游戏主 3D 渲染目标尺寸（最大非交换链渲染目标）
     - 界面合成 pass（写入交换链的 pass）采样的全部贴图：
       * R8_UNORM (fmt=9) 字形图集尺寸列表
       * 压缩/RGBA 界面图集尺寸分布
  4. 给出明确结论：2.07 MP 呈现上限是否由游戏自身决定，以及调大显示尺寸能否带来原生 2K 界面。

产物 ($PF_JOB_OUT/ui_2k_<时间>/):
  - baseline/knobs_frameaudit.json, baseline/world_redacted.png
  - enlarged/knobs_frameaudit.json, enlarged/world_redacted.png
  - report.json
退出码: 0 两轮均采集完成且收尾恢复通过, 1 采集不完整, 2 收尾恢复未通过。
"""
import argparse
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
if __name__ == "__main__" and not os.environ.get("PF_LOCK_FDS"):
    serial = next((x for x in sys.argv[1:] if not x.startswith("-")), None)
    if not serial:
        sys.exit(__doc__)
    label = os.environ.get("DEVLOCK_LABEL", "")
    os.execv(
        PF,
        [
            PF, "lease", "--serial", serial,
            "--label", (label + "-" if label else "") + f"ui-2k-audit@{serial}",
            "--", sys.executable, "-I", os.path.abspath(__file__), *sys.argv[1:],
        ],
    )

sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "selfsr")]
import adb_root  # noqa: E402
import fps_cap_audit as fca  # noqa: E402
import gi_enter  # noqa: E402
import selfsr_ab as ab  # noqa: E402
from cruise import lock_fds  # noqa: E402


def summarize_frameaudit_ui(fa):
    """从 knobs_frameaudit.json 提取交换链尺寸、主渲染目标尺寸与界面 pass 采样的字形/图集尺寸。"""
    swap = fa.get("swapchain") or {}
    sw, sh = int(swap.get("w") or 0), int(swap.get("h") or 0)
    imgs = {im["id"]: im for im in fa.get("images", [])}

    ui_passes = []
    ui_sampled_ids = set()
    scene_rt_sizes = set()
    for fr in fa.get("frames", [])[:1]:
        pres = fr.get("present")
        for sub in fr.get("submits", []):
            for cb in sub.get("cbs", []):
                for ev in cb.get("ev", []):
                    if ev.get("k") != "pass":
                        continue
                    pw, ph = int(ev.get("w") or 0), int(ev.get("h") or 0)
                    atts = [a.get("i") for a in ev.get("att", [])]
                    if pres in atts:
                        rd_ids = []
                        for r in ev.get("rd", []):
                            iid = r[0] if isinstance(r, list) else r
                            rd_ids.append(iid)
                            ui_sampled_ids.add(iid)
                        ui_passes.append({
                            "w": pw,
                            "h": ph,
                            "draws": int(ev.get("dr") or 0) + int(ev.get("dri") or 0) + int(ev.get("drn") or 0),
                            "sampled_count": len(set(rd_ids)),
                        })
                    elif pw >= 500 and ph >= 300:
                        scene_rt_sizes.add((pw, ph))

    glyph_atlases = []
    ui_atlases = []
    scene_inputs = []
    for iid in sorted(ui_sampled_ids):
        im = imgs.get(iid)
        if not im:
            continue
        w, h, fmt, usage = im["w"], im["h"], im["fmt"], im.get("usage", 0)
        entry = {"id": iid, "w": w, "h": h, "fmt": fmt, "mips": im.get("mips", 1), "usage": usage}
        # 场景渲染目标通常带 COLOR_ATTACHMENT (usage & 16) 且尺寸接近交换链
        if (usage & 16) and w >= max(500, sw // 4):
            scene_inputs.append(entry)
        elif fmt == 9 and max(w, h) >= 256:  # VK_FORMAT_R8_UNORM: 字形图集
            glyph_atlases.append(entry)
        elif max(w, h) >= 256:
            ui_atlases.append(entry)

    # 补充整帧里所有 R8_UNORM >= 256 的静态图（防字形图集在非首帧采样或由辅助 pass 采样）
    all_r8_atlases = sorted(
        [
            {"id": im["id"], "w": im["w"], "h": im["h"], "fmt": im["fmt"], "mips": im.get("mips", 1)}
            for im in imgs.values()
            if im.get("fmt") == 9 and not (im.get("usage", 0) & 16) and max(im["w"], im["h"]) >= 256
        ],
        key=lambda x: (-x["w"] * x["h"], x["id"]),
    )

    return {
        "swapchain": {"w": sw, "h": sh, "mp": round(sw * sh / 1e6, 4), "fmt": swap.get("fmt")},
        "ui_passes": ui_passes,
        "scene_rt_sizes": sorted([f"{w}x{h}" for w, h in scene_rt_sizes]),
        "ui_scene_inputs": sorted(scene_inputs, key=lambda x: (-x["w"] * x["h"], x["id"])),
        "glyph_atlases_in_ui_pass": sorted(glyph_atlases, key=lambda x: (-x["w"] * x["h"], x["id"])),
        "all_r8_atlases": all_r8_atlases,
        "ui_sprite_atlases_ge256": sorted(ui_atlases, key=lambda x: (-x["w"] * x["h"], x["id"])),
        "max_glyph_atlas_px": max([max(x["w"], x["h"]) for x in glyph_atlases] or [0]),
        "max_ui_atlas_px": max([max(x["w"], x["h"]) for x in ui_atlases] or [0]),
    }


def parse_display_surface_info(dev, pkg):
    """只读读取当前 wm size/density、DisplayInfo 逻辑尺寸与 SurfaceFlinger 目标图层缓冲尺寸。"""
    wm_size = dev.shell("wm size").strip()
    wm_density = dev.shell("wm density").strip()
    disp = dev.shell("dumpsys display | grep -m1 'mBaseDisplayInfo='", ok=(0, 1)).strip()
    sf = dev.shell(f"dumpsys SurfaceFlinger | grep -A 12 -F 'SurfaceView[{pkg}' | head -n 40").strip()
    return {
        "wm_size": wm_size,
        "wm_density": wm_density,
        "base_display_info": disp[:400],
        "sf_layer_excerpt": sf[:1200],
    }


def run_arm(dev, serial, pkg, arm_dir, wm_size, wm_density, log):
    """跑单臂（原生或放大显示尺寸），用 phonefarm gray-layer session 管理显示覆写与自动还原。"""
    os.makedirs(arm_dir, exist_ok=True)
    fa_cands = [
        f"/storage/emulated/0/Android/data/{pkg}/files/knobs_frameaudit.json",
        f"/data/data/{pkg}/knobs_frameaudit.json",
        f"/data/local/tmp/knobs_frameaudit.{pkg}.json",
    ]
    dev.shell("input keyevent KEYCODE_WAKEUP; am kill-all")
    dev.shell(f"am force-stop {shlex.quote(pkg)}")
    dev.su("rm -f " + " ".join(shlex.quote(c) for c in fa_cands))

    sdir = os.path.join(arm_dir, "session")
    cmd = [
        PF, "gray-layer", "session", "--mode", "frameaudit",
        "--package", pkg, "--serial", serial, "--out", sdir, "--max-seconds", "900",
    ]
    if wm_size:
        cmd += ["--wm-size", wm_size]
    if wm_density is not None:
        cmd += ["--wm-density", str(wm_density)]

    arm_rec = {"requested_wm_size": wm_size, "requested_wm_density": wm_density, "ok": False}
    proc = None
    try:
        proc = subprocess.Popen(
            cmd, stdout=open(sdir + ".log", "w"), stderr=subprocess.STDOUT,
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
        arm_rec["in_session_display_before_world"] = parse_display_surface_info(dev, pkg)
        log(f"[{os.path.basename(arm_dir)}] 会话就绪: {arm_rec['in_session_display_before_world']['wm_size']} | {arm_rec['in_session_display_before_world']['wm_density']}")

        ok, secs, taps = gi_enter.enter_world(
            serial, pkg, cold=False, timeout=480, log=log,
            fail_png=os.path.join(arm_dir, "enter_fail.png"),
        )
        arm_rec["enter"] = {"ok": ok, "seconds": secs, "taps": taps}
        if not ok:
            raise RuntimeError("未能进入大世界")
        time.sleep(6)
        world_shot = gi_enter.raw_shot(serial)
        if world_shot:
            w, h = fca.redact_and_save_shot(world_shot, os.path.join(arm_dir, "world_redacted.png"))
            arm_rec["screenshot_size"] = [w, h]
        arm_rec["in_world_display"] = parse_display_surface_info(dev, pkg)

        go_id = int(time.time()) % 1000000
        dev.shell(f"setprop debug.knobs.frameaudit_go {go_id}")
        got = False
        for _ in range(90):
            time.sleep(1)
            for c in fa_cands:
                if dev.su(f"ls {shlex.quote(c)} 2>/dev/null", check=False).strip():
                    b = subprocess.run(
                        adb_root.adb_root_argv(serial, "exec-out", "cat " + c),
                        capture_output=True, timeout=300, pass_fds=lock_fds(),
                    ).stdout
                    with open(os.path.join(arm_dir, "knobs_frameaudit.json"), "wb") as fp:
                        fp.write(b)
                    arm_rec["fa_bytes"] = len(b)
                    arm_rec["audit"] = summarize_frameaudit_ui(json.loads(b.decode("utf-8")))
                    got = True
                    break
            if got:
                break
        if not got:
            raise RuntimeError("frame-audit 超时未落盘")
        arm_rec["ok"] = True
        log(f"[{os.path.basename(arm_dir)}] 拿到 frame-audit: swapchain={arm_rec['audit']['swapchain']} glyph={[(x['w'],x['h']) for x in arm_rec['audit']['glyph_atlases_in_ui_pass']]}")
    except Exception as e:
        arm_rec["error"] = f"{type(e).__name__}: {e}"
        log(f"[{os.path.basename(arm_dir)}] 异常: {arm_rec['error']}")
    finally:
        if proc and proc.poll() is None:
            ab.session_action(PF, sdir, "stop")
        if proc:
            try:
                proc.wait(timeout=300)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=60)
        dev.shell(f"am force-stop {shlex.quote(pkg)}")
        dev.su("rm -f " + " ".join(shlex.quote(c) for c in fa_cands))
        for k in re.findall(r"^\[(debug\.knobs\.[^\]]+)\]: \[.+\]$", dev.shell("getprop"), re.M):
            dev.shell(f"setprop {k} ''")
        time.sleep(2)
        arm_rec["post_wm_size"] = dev.shell("wm size").strip()
        arm_rec["post_wm_density"] = dev.shell("wm density").strip()
        arm_rec["session_exit"] = proc.poll() if proc else None
        arm_rec["display_restored_by_session"] = (
            "Override" not in arm_rec["post_wm_size"] and "Override" not in arm_rec["post_wm_density"]
        )
    return arm_rec


def compare_arms(base_audit, enlarged_audit):
    """对比基线与放大显示尺寸两轮的交换链与字形/图集尺寸。"""
    bs, es = base_audit["swapchain"], enlarged_audit["swapchain"]
    swap_grew = (es["w"] * es["h"]) > (bs["w"] * bs["h"]) * 1.05
    glyph_grew = enlarged_audit["max_glyph_atlas_px"] > base_audit["max_glyph_atlas_px"]
    ui_atlas_grew = enlarged_audit["max_ui_atlas_px"] > base_audit["max_ui_atlas_px"]
    return {
        "baseline_swapchain": f"{bs['w']}x{bs['h']} ({bs['mp']} MP)",
        "enlarged_swapchain": f"{es['w']}x{es['h']} ({es['mp']} MP)",
        "swapchain_grew": swap_grew,
        "baseline_max_glyph_atlas_px": base_audit["max_glyph_atlas_px"],
        "enlarged_max_glyph_atlas_px": enlarged_audit["max_glyph_atlas_px"],
        "glyph_atlas_grew": glyph_grew,
        "baseline_max_ui_atlas_px": base_audit["max_ui_atlas_px"],
        "enlarged_max_ui_atlas_px": enlarged_audit["max_ui_atlas_px"],
        "ui_atlas_grew": ui_atlas_grew,
        "cap_is_game_enforced": not swap_grew,
        "native_2k_ui_via_wm_size_possible": bool(swap_grew and (glyph_grew or ui_atlas_grew)),
    }


def main():
    ap = argparse.ArgumentParser(description="核查调大系统显示尺寸/密度能否让原神交换链与界面图集达到原生 2K")
    ap.add_argument("serial")
    ap.add_argument("--pkg", default="com.miHoYo.Yuanshen")
    ap.add_argument("--size", default="1440x3184", help="放大轮 wm size（竖屏 WxH，短边 1440 保持红魔纵横比）")
    ap.add_argument("--density", type=int, default=616, help="放大轮 wm density（与尺寸等比放大，0 表示不改 density）")
    a = ap.parse_args()

    out = os.path.join(
        os.environ.get("PF_JOB_OUT") or os.path.join(ROOT, "_runs"),
        f"ui_2k_{time.strftime('%Y%m%d-%H%M%S')}",
    )
    os.makedirs(out, exist_ok=True)
    dev = ab.Dev(a.serial)
    rec = {
        "schema": "hgamey/ui-2k-audit@1",
        "pkg": a.pkg,
        "target_size": a.size,
        "target_density": a.density if a.density > 0 else None,
        "experiment_commit": os.environ.get("PF_EXPERIMENT_COMMIT"),
        "steps": [],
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
        "wm_density": dev.shell("wm density").strip(),
        "debug.vulkan.layers": dev.prop("debug.vulkan.layers"),
        "knobs": dev.shell("getprop | grep '^\\[debug.knobs' | grep -v ': \\[\\]'", ok=(0, 1)).strip(),
        "wakefulness": (re.search(r"mWakefulness=(\w+)", dev.shell("dumpsys power")) or [None, None])[1],
    }
    if (
        rec["before"]["debug.vulkan.layers"]
        or rec["before"]["knobs"]
        or "Override" in rec["before"]["wm_size"]
        or "Override" in rec["before"]["wm_density"]
    ):
        step(f"手机上已有层/knobs/显示覆写，不动: {rec['before']}")
        return 1

    try:
        step("第 1 臂：原生显示尺寸/密度基线 frame-audit")
        rec["baseline"] = run_arm(dev, a.serial, a.pkg, os.path.join(out, "baseline"), None, None, step)
        save_report()

        step(f"第 2 臂：通过 phonefarm 选项放大显示尺寸 wm_size={a.size}, wm_density={rec['target_density']}")
        rec["enlarged"] = run_arm(
            dev, a.serial, a.pkg, os.path.join(out, "enlarged"),
            a.size, rec["target_density"], step,
        )
        save_report()

        if rec["baseline"].get("ok") and rec["enlarged"].get("ok"):
            rec["comparison"] = compare_arms(rec["baseline"]["audit"], rec["enlarged"]["audit"])
            step(f"对比结果: {json.dumps(rec['comparison'], ensure_ascii=False)}")
    finally:
        # 兜底：若会话因异常未还原显示覆写，这里强制复位并如实记录
        wm_s = dev.shell("wm size").strip()
        wm_d = dev.shell("wm density").strip()
        if "Override" in wm_s:
            dev.shell("wm size reset")
        if "Override" in wm_d:
            dev.shell("wm density reset")
        dev.shell("input keyevent KEYCODE_HOME")
        if rec["before"]["wakefulness"] != "Awake":
            dev.shell("input keyevent KEYCODE_SLEEP")
        time.sleep(2)
        layer_ok, info = ab.layer_absent(dev, a.pkg)
        rec["restore"] = {
            "focus": gi_enter.focus(a.serial)[-160:],
            "wm_size": dev.shell("wm size").strip(),
            "wm_density": dev.shell("wm density").strip(),
            "layer_removed": layer_ok,
            "layer_info": info,
            "knobs_left": re.findall(r"^\[(debug\.knobs\.[^\]]+)\]: \[.+\]$", dev.shell("getprop"), re.M),
            "game_running": bool(dev.shell(f"pidof {shlex.quote(a.pkg)}", ok=(0, 1)).strip()),
        }
        rec["restore"]["ok"] = bool(
            layer_ok
            and not rec["restore"]["knobs_left"]
            and "Override" not in rec["restore"]["wm_size"]
            and "Override" not in rec["restore"]["wm_density"]
            and not rec["restore"]["game_running"]
        )
        step("收尾完成")

    both_ok = bool(rec.get("baseline", {}).get("ok") and rec.get("enlarged", {}).get("ok"))
    print(json.dumps({"comparison": rec.get("comparison"), "restore": rec["restore"]}, ensure_ascii=False))
    return 2 if not rec["restore"]["ok"] else (0 if both_ok else 1)


if __name__ == "__main__":
    sys.exit(main())
