#!/usr/bin/env python3
"""fps_cap_audit.py — 核查设备上原神可选帧率上限与最高档实测呈现间隔（平台可重跑作业）。

    python3 -I dataset/fps_cap_audit.py <serial> [--pkg 包名] [--active-windows 8]
平台上:
    pf-node --experiment <提交> --research <研究ID> --device <设备ref> --detach \\
      experiment dataset/fps_cap_audit.py @serial

流程:
  1. 只读采样设备显示刷新率模式、系统插帧/帧率增强属性与游戏画质配置（不含凭据）。
  2. 通过 phonefarm gray-layer session (--mode frameaudit-ts) 启动游戏。
  3. 登录门口打开设置页截「设置/图像」与展开后的「帧率下拉选项」截图（所有截图写入前自动打码右下角 UID 区）。
  4. 进入大世界，分别在静止与轻转视角（不移动角色）状态下测量：
     - SurfaceFlinger --latency 实际呈现间隔（中位数/p95/均值 ms 与有效帧率、刷新周期）；
     - frame-audit (--ts) 连续帧 GPU 时间戳帧间隔与单帧 GPU 活跃时长；
     - 平台层只读计数在固定时间窗内的提交帧率（仅计游戏自身送显帧，不受系统插帧影响）；
     - 前台运行时的系统刷新率与系统插帧开关状态。
  5. 停止会话、强停游戏、清理属性并校验收尾恢复。

产物 ($PF_JOB_OUT/fps_cap_<时间>/):
  - settings_graphics.png       设置 / 图像页（UID 区域已打码）
  - settings_fps_options.png    展开的帧率下拉选项（UID 区域已打码）
  - world_redacted.png          大世界画面（UID 区域已打码）
  - knobs_frameaudit.json       frame-audit (--ts) 原始输出
  - report.json                 完整量化结论与恢复核查
退出码: 0 拿到全部核心测量且收尾通过, 1 采集或测量不完整, 2 收尾未通过。
"""
import argparse
import json
import os
import re
import shlex
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import zlib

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
            "--label", (label + "-" if label else "") + f"fps-cap-audit@{serial}",
            "--", sys.executable, "-I", os.path.abspath(__file__), *sys.argv[1:],
        ],
    )

sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "selfsr")]
import adb_root  # noqa: E402
import gi_enter  # noqa: E402
import selfsr_ab as ab  # noqa: E402
from cruise import lock_fds  # noqa: E402

# 相对横屏宽高的坐标 (x, y)
DOOR_GEAR_BTN = (0.9182, 0.4622)
SETTINGS_FPS_DROPDOWN = (0.8500, 0.4900)
SETTINGS_CLOSE_BTN = (0.9220, 0.0580)
UID_MASK_BOX = (0.80, 0.93, 1.0, 1.0)  # 右下角 UID 区域（宽裕覆盖，防止账号信息泄漏）


def encode_rgb_png(width, height, rgb_bytes):
    """纯标准库把紧密排布的 RGB24 字节编成无损 PNG（执行节点无 Pillow/numpy 依赖）。"""
    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    stride = width * 3
    raw = bytearray((stride + 1) * height)
    mv = memoryview(rgb_bytes)
    for y in range(height):
        dst = y * (stride + 1)
        raw[dst] = 0  # filter type None
        src = y * stride
        raw[dst + 1:dst + 1 + stride] = mv[src:src + stride]
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )


def redact_and_save_shot(shot, path, mask_box=UID_MASK_BOX):
    """把 raw_shot (w, h, rgba) 按横屏方向涂黑 mask_box 后保存为无损 PNG。"""
    w, h, px = shot
    if w >= h:
        out_w, out_h = w, h
        rgb = bytearray(out_w * out_h * 3)
        mx0, my0 = int(mask_box[0] * out_w), int(mask_box[1] * out_h)
        mx1, my1 = int(mask_box[2] * out_w), int(mask_box[3] * out_h)
        for y in range(out_h):
            row_in = y * w * 4
            row_out = y * out_w * 3
            if my0 <= y < my1:
                for x in range(out_w):
                    if mx0 <= x < mx1:
                        continue
                    i, o = row_in + x * 4, row_out + x * 3
                    rgb[o:o + 3] = px[i:i + 3]
            else:
                # 切片步进在 CPython 中比逐像素快一个量级
                row = px[row_in:row_in + w * 4]
                rgb[row_out:row_out + out_w * 3:3] = row[0::4]
                rgb[row_out + 1:row_out + out_w * 3:3] = row[1::4]
                rgb[row_out + 2:row_out + out_w * 3:3] = row[2::4]
    else:
        # 竖屏缓冲顺时针转 90° 成横屏 (out_w=h, out_h=w)
        out_w, out_h = h, w
        rgb = bytearray(out_w * out_h * 3)
        mx0, my0 = int(mask_box[0] * out_w), int(mask_box[1] * out_h)
        mx1, my1 = int(mask_box[2] * out_w), int(mask_box[3] * out_h)
        for y in range(out_h):
            row_out = y * out_w * 3
            for x in range(out_w):
                if my0 <= y < my1 and mx0 <= x < mx1:
                    continue
                sx = (w - 1) - y
                sy = x
                i, o = (sy * w + sx) * 4, row_out + x * 3
                rgb[o:o + 3] = px[i:i + 3]
    with open(path, "wb") as f:
        f.write(encode_rgb_png(out_w, out_h, rgb))
    return out_w, out_h


def box_stats(shot, x0, y0, x1, y1, step=2, white_thr=230):
    """横屏比例框内亮白 (>white_thr) 与深暗 (<80) 像素占比，用于稳定识别门口设置按钮与关闭按钮。"""
    w, h, _ = shot
    W, H = max(w, h), min(w, h)
    total = white = dark = 0
    for py in range(int(y0 * H), int(y1 * H), step):
        fy = py / max(H - 1, 1)
        for px in range(int(x0 * W), int(x1 * W), step):
            r, g, b = gi_enter.pixel(shot, px / max(W - 1, 1), fy)
            total += 1
            if r > white_thr and g > white_thr and b > white_thr:
                white += 1
            elif r < 80 and g < 80 and b < 80:
                dark += 1
    if total == 0:
        return 0.0, 0.0
    return white / total, dark / total


def door_gear_visible(shot):
    if not shot:
        return False
    w_frac, d_frac = box_stats(shot, 0.903, 0.435, 0.933, 0.490, white_thr=230)
    return w_frac >= 0.20 and d_frac >= 0.08


def settings_page_visible(shot):
    if not shot:
        return False
    gear_w, _ = box_stats(shot, 0.903, 0.435, 0.933, 0.490, white_thr=230)
    close_w, _ = box_stats(shot, 0.905, 0.030, 0.940, 0.085, white_thr=200)
    return gear_w < 0.05 and close_w >= 0.20


def parse_display_state(dumpsys_display):
    """提取活跃显示模式、支持刷新率列表与当前渲染刷新率。"""
    modes = []
    for m in re.finditer(
        r"id=(\d+),\s*width=(\d+),\s*height=(\d+),\s*fps=([0-9.]+)",
        dumpsys_display,
    ):
        entry = {"id": int(m.group(1)), "w": int(m.group(2)), "h": int(m.group(3)), "fps": round(float(m.group(4)), 2)}
        if entry not in modes:
            modes.append(entry)
    active_mode = re.search(r"mBaseDisplayInfo=DisplayInfo\{.*?mode\s+(\d+),\s*renderFrameRate\s+([0-9.]+)", dumpsys_display)
    return {
        "active_mode_id": int(active_mode.group(1)) if active_mode else None,
        "render_frame_rate_hz": round(float(active_mode.group(2)), 2) if active_mode else None,
        "supported_modes": sorted(modes, key=lambda x: (x["fps"], x["id"])),
    }


def parse_system_interp_state(dev, pkg):
    """检查系统插帧 / 帧率增强与 Game Mode 配置（区分系统插帧与游戏自身渲染）。"""
    props = {}
    for key in (
        "ro.vendor.feature.zte_feature_gfrc",
        "vendor.gpp.gfrc.interp.rate",
        "vendor.gpp.gfrc.upscale.ratio",
        "vendor.gpp.frc.enable",
        "ro.vendor.feature.zte_feature_lockrefreshrate_automode",
    ):
        val = dev.prop(key)
        if val:
            props[key] = val
    interp_rate = props.get("vendor.gpp.gfrc.interp.rate")
    interp_active = bool(interp_rate and interp_rate not in ("0", "false", "off"))
    return {
        "props": props,
        "system_interp_active": interp_active,
        "game_mode_configs": dev.shell(f"cmd game list-configs {shlex.quote(pkg)}").strip(),
        "display": parse_display_state(dev.shell("dumpsys display")),
    }


def parse_graphics_prefs(xml_text):
    """仅从 playerprefs 的 GENERAL_DATA 提取画质档位项，不保留任何账号或网络字段。"""
    m = re.search(r'name="GENERAL_DATA"[^>]*>([^<]*)<', xml_text)
    if not m:
        return None
    try:
        gd = json.loads(urllib.parse.unquote(m.group(1)))
    except ValueError:
        return None
    out = {}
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


def find_game_layer(dev, pkg):
    """找目标应用的 SurfaceView BLAST 图层，兼容 Android 14–16 dumpsys SurfaceFlinger --list 格式。"""
    listing = dev.shell("dumpsys SurfaceFlinger --list")
    matches = re.findall(
        r"RequestedLayerState\{([0-9a-f]+ SurfaceView\[" + re.escape(pkg) + r"[^ ]*\]\(BLAST\)#\d+) ",
        listing,
    )
    if matches:
        return matches[-1]
    plain = [ln.strip() for ln in listing.splitlines() if pkg in ln and "SurfaceView" in ln]
    return plain[-1] if plain else None


def parse_sflatency_dump(text):
    """解析一次 dumpsys SurfaceFlinger --latency 输出 -> (refresh_period_ns, [actual_present_ns...])。"""
    refresh_ns = None
    presents = []
    for ln in text.splitlines():
        parts = ln.split()
        if len(parts) == 1 and parts[0].isdigit():
            refresh_ns = int(parts[0])
        elif len(parts) == 3 and all(p.lstrip("-").isdigit() for p in parts):
            actual = int(parts[1])
            if 0 < actual < 9_000_000_000_000_000_000:
                presents.append(actual)
    return refresh_ns, presents


def summarize_intervals_ns(times_ns, refresh_ns=None):
    """由去重排序后的单调呈现时间戳序列计算间隔统计（ms）与有效帧率。"""
    ts = sorted(set(times_ns))
    dts_ms = [(b - a) / 1e6 for a, b in zip(ts, ts[1:]) if 0 < (b - a) < 2_000_000_000]
    if not dts_ms:
        return {
            "samples": len(ts),
            "intervals": 0,
            "refresh_period_ms": round(refresh_ns / 1e6, 3) if refresh_ns else None,
            "mean_fps": None,
            "median_ms": None,
            "p95_ms": None,
            "min_ms": None,
            "max_ms": None,
        }
    s = sorted(dts_ms)
    n = len(s)
    span_s = sum(dts_ms) / 1000.0
    return {
        "samples": len(ts),
        "intervals": n,
        "refresh_period_ms": round(refresh_ns / 1e6, 3) if refresh_ns else None,
        "mean_fps": round(n / span_s, 2) if span_s > 0 else None,
        "mean_ms": round(sum(dts_ms) / n, 3),
        "median_ms": round(s[n // 2], 3),
        "p95_ms": round(s[min(n - 1, int(0.95 * n))], 3),
        "min_ms": round(s[0], 3),
        "max_ms": round(s[-1], 3),
    }


def sample_sflatency(dev, layer, windows=8, poll_s=0.6):
    """连续轮询 dumpsys SurfaceFlinger --latency，合并重叠窗口得到完整呈现间隔分布。"""
    if not layer:
        return None
    refresh_ns = None
    all_ts = []
    dev.shell("dumpsys SurfaceFlinger --latency-clear >/dev/null")
    time.sleep(poll_s)
    for _ in range(windows):
        r_ns, pts = parse_sflatency_dump(dev.shell(f"dumpsys SurfaceFlinger --latency {shlex.quote(layer)}"))
        if r_ns:
            refresh_ns = r_ns
        all_ts.extend(pts)
        time.sleep(poll_s)
    return summarize_intervals_ns(all_ts, refresh_ns)


def parse_frameaudit_intervals(fa_data):
    """从 knobs_frameaudit.json (ts_enabled=true) 提取每帧 GPU 活跃时长与相邻帧 GPU 时间间隔。"""
    ts_map = dict(fa_data.get("ts", []))
    period_ns = float(fa_data.get("ts_period_ns") or 0.0)
    frames = []
    for fr in fa_data.get("frames", []):
        vals = []
        for sub in fr.get("submits", []):
            for cb in sub.get("cbs", []):
                for ev in cb.get("ev", []):
                    for k in ("t0", "t1", "ts0", "ts1"):
                        v = ev.get(k)
                        if isinstance(v, int) and v in ts_map:
                            vals.append(ts_map[v])
        if vals and period_ns > 0:
            t0, t1 = min(vals), max(vals)
            frames.append({
                "frame": fr.get("frame"),
                "gpu_active_ms": round((t1 - t0) * period_ns / 1e6, 3),
                "t0": t0,
                "t1": t1,
                "ts_count": len(vals),
            })
    intervals = []
    for a, b in zip(frames, frames[1:]):
        if b["frame"] == a["frame"] + 1:
            dt_start = (b["t0"] - a["t0"]) * period_ns / 1e6
            dt_end = (b["t1"] - a["t1"]) * period_ns / 1e6
            intervals.append({
                "from_frame": a["frame"],
                "to_frame": b["frame"],
                "start_to_start_ms": round(dt_start, 3),
                "start_to_start_fps": round(1000.0 / dt_start, 2) if dt_start > 0 else None,
                "end_to_end_ms": round(dt_end, 3),
                "end_to_end_fps": round(1000.0 / dt_end, 2) if dt_end > 0 else None,
            })
    return {
        "swapchain": fa_data.get("swapchain"),
        "ts_enabled": bool(fa_data.get("ts_enabled")),
        "ts_period_ns": period_ns,
        "frames": [{k: v for k, v in f.items() if k not in ("t0", "t1")} for f in frames],
        "consecutive_intervals": intervals,
    }


def read_marker_frames(dev, pkg):
    """读取平台只读统计中的已送显帧计数（仅计游戏 Vulkan 送显调用，不含系统插帧）。"""
    for p in (
        f"/storage/emulated/0/Android/data/{pkg}/files/knobs_layer_out.json",
        f"/data/data/{pkg}/knobs_layer_out.json",
        f"/data/local/tmp/knobs_layer_out.{pkg}.json",
    ):
        txt = dev.su(f"cat {shlex.quote(p)} 2>/dev/null", check=False).strip()
        if txt.startswith("{"):
            try:
                d = json.loads(txt)
                f = (d.get("readonly_stats") or {}).get("frames")
                if isinstance(f, int):
                    return f, time.monotonic()
            except ValueError:
                pass
    return None, None


def gentle_camera_pan(serial, stop_event, width=2688, height=1216):
    """在右半屏小幅左右转视角，保持游戏处于活跃交互态，不移动角色位置。"""
    y = int(0.45 * height)
    x_l, x_r = int(0.62 * width), int(0.76 * width)
    direction = 1
    while not stop_event.is_set():
        x1, x2 = (x_l, x_r) if direction > 0 else (x_r, x_l)
        subprocess.run(
            ["adb", "-s", serial, "shell", f"input swipe {x1} {y} {x2} {y} 650"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, pass_fds=lock_fds(),
        )
        direction = -direction
        stop_event.wait(0.25)


def main():
    ap = argparse.ArgumentParser(description="核查原神可选帧率上限与最高档实测呈现间隔")
    ap.add_argument("serial")
    ap.add_argument("--pkg", default="com.miHoYo.Yuanshen")
    ap.add_argument("--active-windows", type=int, default=10, help="活跃态 sflatency 采样轮数")
    ap.add_argument("--idle-windows", type=int, default=6, help="静止态 sflatency 采样轮数")
    a = ap.parse_args()

    out = os.path.join(
        os.environ.get("PF_JOB_OUT") or os.path.join(ROOT, "_runs"),
        f"fps_cap_{time.strftime('%Y%m%d-%H%M%S')}",
    )
    os.makedirs(out, exist_ok=True)
    dev = ab.Dev(a.serial)
    rec = {
        "schema": "hgamey/fps-cap-audit@1",
        "pkg": a.pkg,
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
    rec["android_release"] = dev.prop("ro.build.version.release")
    rec["before"] = {
        "wm_size": dev.shell("wm size").strip(),
        "wm_density": dev.shell("wm density").strip(),
        "debug.vulkan.layers": dev.prop("debug.vulkan.layers"),
        "knobs": dev.shell("getprop | grep '^\\[debug.knobs' | grep -v ': \\[\\]'", ok=(0, 1)).strip(),
        "wakefulness": (re.search(r"mWakefulness=(\w+)", dev.shell("dumpsys power")) or [None, None])[1],
        "system_interp": parse_system_interp_state(dev, a.pkg),
        "graphics_prefs": parse_graphics_prefs(
            dev.su(f"cat /data/data/{a.pkg}/shared_prefs/{a.pkg}.v2.playerprefs.xml 2>/dev/null", check=False)
        ),
    }
    if rec["before"]["debug.vulkan.layers"] or rec["before"]["knobs"] or "Override" in rec["before"]["wm_size"]:
        step(f"手机上已有层/knobs/wm size 覆盖, 不动: {rec['before']}")
        return 1

    fa_cands = [
        f"/storage/emulated/0/Android/data/{a.pkg}/files/knobs_frameaudit.json",
        f"/data/data/{a.pkg}/knobs_frameaudit.json",
        f"/data/local/tmp/knobs_frameaudit.{a.pkg}.json",
    ]
    proc, sdir = None, os.path.join(out, "session")
    got_settings = got_active = got_fa = False
    try:
        dev.shell("input keyevent KEYCODE_WAKEUP; am kill-all")
        dev.shell(f"am force-stop {shlex.quote(a.pkg)}")
        dev.su("rm -f " + " ".join(shlex.quote(c) for c in fa_cands))

        proc = subprocess.Popen(
            [
                PF, "gray-layer", "session", "--mode", "frameaudit-ts",
                "--package", a.pkg, "--serial", a.serial, "--out", sdir, "--max-seconds", "1200",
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
        step("gray-layer frameaudit-ts 会话就绪，等待登录门口设置按钮")

        # 1) 登录门口打开设置页并截「设置/图像」+「帧率下拉选项」
        door_shot = None
        seen_gear = 0
        for _ in range(90):
            time.sleep(2)
            shot = gi_enter.raw_shot(a.serial)
            if shot and a.pkg in gi_enter.focus(a.serial) and door_gear_visible(shot):
                seen_gear += 1
                if seen_gear >= 2:
                    door_shot = shot
                    break
            else:
                seen_gear = 0
        if door_shot:
            W, H = max(door_shot[0], door_shot[1]), min(door_shot[0], door_shot[1])
            shot_set = None
            for attempt in range(3):
                dev.shell(f"input tap {int(DOOR_GEAR_BTN[0] * W)} {int(DOOR_GEAR_BTN[1] * H)}")
                time.sleep(3.0)
                cand = gi_enter.raw_shot(a.serial)
                if cand and settings_page_visible(cand):
                    shot_set = cand
                    break
            if shot_set:
                redact_and_save_shot(shot_set, os.path.join(out, "settings_graphics.png"))
                dev.shell(f"input tap {int(SETTINGS_FPS_DROPDOWN[0] * W)} {int(SETTINGS_FPS_DROPDOWN[1] * H)}")
                time.sleep(1.5)
                shot_fps = gi_enter.raw_shot(a.serial)
                if shot_fps:
                    redact_and_save_shot(shot_fps, os.path.join(out, "settings_fps_options.png"))
                    got_settings = True
                # 两次点右上角关闭：先收下拉框，再关设置页
                dev.shell(f"input tap {int(SETTINGS_CLOSE_BTN[0] * W)} {int(SETTINGS_CLOSE_BTN[1] * H)}")
                time.sleep(1.2)
                dev.shell(f"input tap {int(SETTINGS_CLOSE_BTN[0] * W)} {int(SETTINGS_CLOSE_BTN[1] * H)}")
                time.sleep(2.0)
                step("已截设置/图像与帧率下拉选项（已打码）并关闭设置页")
            else:
                step("点门口设置按钮后未进入设置页，继续进世界")
        else:
            step("未检测到登录门口设置按钮，继续进世界")

        # 2) 进入大世界
        ok, secs, taps = gi_enter.enter_world(
            a.serial, a.pkg, cold=False, timeout=480, log=step,
            fail_png=os.path.join(out, "enter_fail.png"),
        )
        rec["enter"] = {"ok": ok, "seconds": secs, "taps": taps}
        if not ok:
            raise RuntimeError("未能进入大世界")
        time.sleep(5)
        world_shot = gi_enter.raw_shot(a.serial)
        if world_shot:
            W, H = redact_and_save_shot(world_shot, os.path.join(out, "world_redacted.png"))
        else:
            W, H = 2688, 1216

        layer = find_game_layer(dev, a.pkg)
        rec["sf_layer"] = layer
        step(f"已进大世界，图层={layer}，开始静止与活跃呈现间隔实测")

        # 3) 静止态 sflatency 基线
        rec["idle_sflatency"] = sample_sflatency(dev, layer, windows=a.idle_windows, poll_s=0.6)

        # 4) 活跃态（轻转视角，不移位）: sflatency + 前台系统插帧状态 + Vulkan present 计数 + frameaudit-ts
        stop_pan = threading.Event()
        pan_thread = threading.Thread(target=gentle_camera_pan, args=(a.serial, stop_pan, W, H), daemon=True)
        pan_thread.start()
        try:
            time.sleep(2.5)  # 让动态刷新率与 GPU 频率进入活跃稳态
            rec["in_game_system_interp"] = parse_system_interp_state(dev, a.pkg)

            # 等一次 marker 刷新拿到精确起点，同时采 sflatency + frameaudit-ts
            f0, t0 = read_marker_frames(dev, a.pkg)
            start_wait = time.monotonic()
            while time.monotonic() - start_wait < 12.0:
                f_now, t_now = read_marker_frames(dev, a.pkg)
                if f_now is not None and f0 is not None and f_now > f0:
                    f0, t0 = f_now, t_now
                    break
                time.sleep(0.3)

            rec["active_sflatency"] = sample_sflatency(dev, layer, windows=a.active_windows, poll_s=0.6)
            got_active = bool(rec["active_sflatency"] and rec["active_sflatency"].get("intervals", 0) >= 30)

            # 触发 frame-audit --ts
            go_id = int(time.time()) % 1000000
            dev.shell(f"setprop debug.knobs.frameaudit_go {go_id}")
            for _ in range(90):
                time.sleep(1)
                for c in fa_cands:
                    if dev.su(f"ls {shlex.quote(c)} 2>/dev/null", check=False).strip():
                        b = subprocess.run(
                            adb_root.adb_root_argv(a.serial, "exec-out", "cat " + c),
                            capture_output=True, timeout=300, pass_fds=lock_fds(),
                        ).stdout
                        with open(os.path.join(out, "knobs_frameaudit.json"), "wb") as fp:
                            fp.write(b)
                        rec["frameaudit"] = parse_frameaudit_intervals(json.loads(b.decode("utf-8")))
                        rec["fa_bytes"] = len(b)
                        got_fa = True
                        break
                if got_fa:
                    break

            # 再等一次 marker 刷新，算纯 Vulkan vkQueuePresentKHR 帧率
            f1, t1 = f0, t0
            end_wait = time.monotonic()
            while time.monotonic() - end_wait < 12.0:
                f_now, t_now = read_marker_frames(dev, a.pkg)
                if f_now is not None and f0 is not None and f_now >= f0 + 300:
                    f1, t1 = f_now, t_now
                    break
                time.sleep(0.3)
            if f0 is not None and f1 is not None and f1 > f0 and t1 > t0:
                dt_s = t1 - t0
                rec["vulkan_present_rate"] = {
                    "frames_delta": f1 - f0,
                    "elapsed_s": round(dt_s, 3),
                    "fps": round((f1 - f0) / dt_s, 2),
                    "mean_interval_ms": round(1000.0 * dt_s / (f1 - f0), 3),
                }
        finally:
            stop_pan.set()
            pan_thread.join(timeout=20)

        active_fps = (rec.get("active_sflatency") or {}).get("mean_fps")
        active_med = (rec.get("active_sflatency") or {}).get("median_ms")
        vk_fps = (rec.get("vulkan_present_rate") or {}).get("fps")
        interp_on = bool((rec.get("in_game_system_interp") or {}).get("system_interp_active"))
        rec["summary"] = {
            "settings_captured": got_settings,
            "active_sflatency_fps": active_fps,
            "active_sflatency_median_ms": active_med,
            "active_sflatency_p95_ms": (rec.get("active_sflatency") or {}).get("p95_ms"),
            "vulkan_present_fps": vk_fps,
            "system_interp_active": interp_on,
            "can_run_native_120fps": bool(
                not interp_on and active_fps is not None and active_fps >= 100.0 and (vk_fps is None or vk_fps >= 100.0)
            ),
        }
        step(f"核查完成: {json.dumps(rec['summary'], ensure_ascii=False)}")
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
        dev.su("rm -f " + " ".join(shlex.quote(c) for c in fa_cands))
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

    print(json.dumps({"summary": rec.get("summary"), "error": rec.get("error"), "restore": rec["restore"]}, ensure_ascii=False))
    return 2 if not rec["restore"]["ok"] else (0 if (got_settings and got_active and got_fa) else 1)


if __name__ == "__main__":
    sys.exit(main())
