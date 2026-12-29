#!/usr/bin/env python3
"""gi_replay.py — 灰层「异尺寸重渲染」(framedump_replay) 的上机验证: 同一帧把主 3D pass 重放到多档原生尺寸, 严格配对。

平台 (--so 是本机文件, pf-node 自动上传):
    pf-node --experiment <提交> --research <研究ID> --resource device:<serial> --detach \\
      experiment dataset/gi_replay.py <serial> --so <层> [--probe] [--sig 0ed8a53d] [--heights 540,720,1080,1440]

真人游玩: --human-play --manual-entry --play-seconds 1800 --interval 12 --max-battery-c 40。全程零自动触控/按键输入，进世界后请等日志提示再操作；到时或取消会关闭游戏。

一组: 冷启动原神 → 进世界 → (可选走动) → 开一段 framedump, 命中目标 pass(sig 匹配) 时:
  --probe 只读探针: 录目标 pass 的命令流并汇总 (看 viewport/scissor 是否动态、draw 数、是否 secondary CB), 不建图不注入。
  重放模式: 把命令流重放到 540/720/1080/1440 等档的自有 FB, 读回 color+depth → f<帧>_replay_a<att>_<w>x<h>.raw + replay.json。
同时开 framedump_att(noui=ac24d328:0,depth=0ed8a53d:3) 取 sigs_seen 兜底 + 同帧参考图。
产物 ($PF_JOB_OUT/gi_replay_<时间>/): session.json summary.json index.csv replay.json f*.raw(送显/att/replay) shot.png report.json logcat。
收尾: 停会话摘层, 清 debug.knobs.*, 强停游戏, 删输出目录, 逐项回读进 report.json 的 restore。
退出码: 0 采完且(探针: 录到命令 / 重放: 出了 replay.json), 1 没采完/没命中, 2 收尾没通过。
"""
import argparse
import contextlib
import csv
import glob
import hashlib
import json
import math
import os
import random
import re
import shlex
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("PF_ROOT") or os.path.dirname(os.path.dirname(HERE))
PF = os.environ.get("PHONEFARM_BIN") or os.path.join(ROOT, "src", "target", "release", "phonefarm")
if __name__ == "__main__" and not os.environ.get("PF_LOCK_FDS") and not {"-h", "--help"}.intersection(sys.argv[1:]):
    serial = next((x for x in sys.argv[1:] if not x.startswith("-")), None)
    if not serial:
        sys.exit(__doc__)
    label = os.environ.get("DEVLOCK_LABEL", "")
    os.execv(PF, [PF, "lease", "--serial", serial, "--label", (label + "-" if label else "") + f"girep@{serial}", "--",
                  sys.executable, "-I", os.path.abspath(__file__), *sys.argv[1:]])
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "selfsr")]
import adb_root  # noqa: E402
import selfsr_ab as ab  # noqa: E402
import gi_enter  # noqa: E402
from capture_checks import GAME_OUTPUT, RAW, beauty_channels, burst_times, frame_channels, frame_problem, read_channels, repeated_frames, times_differ  # noqa: E402
from capture_run import (  # noqa: E402
    CaptureRun,
    CaptureRunError,
    confirm_process_stopped,
    device_sha256_files,
    has_device_capture_files,
    list_device_dir,
    parse_burst_read_channels,
    probe_device_segment_files,
    verify_burst_clock,
    verify_frame_tiers_and_channels,
    verify_pulled_files,
    verify_segment_metadata,
)
from cruise import BUTTON_POINTS, CAM_X, CAM_Y, RED_POINTS, REVIVE_TAP, STICK, lock_fds  # noqa: E402
from framedump_probe import game_layer  # noqa: E402
from fd_att_probe import MOVER_CMD_TIMEOUT_S, MOVER_UP_TIMEOUT_S, Mover, pull_bytes  # noqa: E402

LAND = (2688, 1216)   # 红魔横屏物理尺寸 (批量不改 wm size, 送显原生; 导航输入按此比例坐标注入)
CLIMB_Y = (0.14, 0.86)   # --burst-climb 竖直俯仰拖镜区间 (避开顶部/底部边缘手势)
CLIMB_PAN_MAX = round(CAM_X[1] - CAM_X[0], 4)   # 0.32: 右侧空白拖镜区完整宽度
CLIMB_PITCH_MAX = 0.45
CLIMB_SWEEP_MIN_S = 0.8


class _ZeroInputDevGuard:
    """Fail-closed wrapper around Dev rejecting any shell/su/adb touch, keyevent, or input-device injection."""

    _FORBIDDEN_ATTRS = frozenset({"tap", "swipe", "keyevent", "input", "sendevent", "monkey"})

    def __init__(self, inner):
        self._inner = inner

    @staticmethod
    def _assert_no_input(cmd):
        if gi_enter.contains_device_input(cmd):
            raise gi_enter.DeviceInputBlockedError(
                f"zero-input mode (--human-play/--manual-entry) forbids device input command: {cmd!r}"
            )

    def adb(self, args, *args_rest, **kwargs):
        self._assert_no_input(args)
        return self._inner.adb(args, *args_rest, **kwargs)

    def shell(self, cmd, *args, **kwargs):
        self._assert_no_input(cmd)
        return self._inner.shell(cmd, *args, **kwargs)

    def su(self, cmd, *args, **kwargs):
        self._assert_no_input(cmd)
        return self._inner.su(cmd, *args, **kwargs)

    def prop(self, name, *args, **kwargs):
        self._assert_no_input(f"getprop {name}")
        return self._inner.prop(name, *args, **kwargs)

    def __getattr__(self, name):
        if name.lower() in self._FORBIDDEN_ATTRS:
            raise gi_enter.DeviceInputBlockedError(
                f"zero-input mode forbids calling input helper Dev.{name}()"
            )
        return getattr(self._inner, name)


def _is_ab_dev(dev):
    return isinstance(dev, ab.Dev) or (
        isinstance(dev, _ZeroInputDevGuard) and isinstance(dev._inner, ab.Dev)
    )


def _parse_pre_taps(specs):
    """Parse repeatable --pre-tap X,Y[:WAIT] specs (0<=X,Y<=1, 0<=WAIT<=60, default WAIT=2.0s)."""
    taps = []
    for raw in specs or ():
        s = str(raw).strip()
        if not s:
            continue
        if ":" in s:
            coord_part, wait_part = s.rsplit(":", 1)
            try:
                wait = float(wait_part)
            except ValueError as exc:
                raise ValueError(f"invalid --pre-tap wait in {raw!r}") from exc
        else:
            coord_part, wait = s, 2.0
        if "," not in coord_part:
            raise ValueError(f"invalid --pre-tap coordinate (expected X,Y[:WAIT]): {raw!r}")
        xs, ys = coord_part.split(",", 1)
        try:
            x, y = float(xs), float(ys)
        except ValueError as exc:
            raise ValueError(f"invalid --pre-tap coordinate in {raw!r}") from exc
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(wait)):
            raise ValueError(f"non-finite --pre-tap value in {raw!r}")
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 <= wait <= 60.0):
            raise ValueError(f"--pre-tap out of range (0<=X,Y<=1, 0<=WAIT<=60): {raw!r}")
        taps.append((x, y, wait))
    return taps


class _BatchDone(Exception):
    """批量采集完成, 带退出码跳到收尾 (不是错误)。"""
    def __init__(self, result):
        self.result = result


def _dev_shell(dev, cmd, *, check=True, ok=(0,), timeout=None):
    if _is_ab_dev(dev):
        kw = {"check": check, "ok": ok}
        if timeout is not None:
            kw["timeout"] = timeout
        return dev.shell(cmd, **kw)
    return dev.shell(cmd) if timeout is None else dev.shell(cmd, timeout=timeout)


_RM_OK_TOKEN = "__GI_RM_OK__"


def _remove_verified_device_dir(dev, seg_dir, verified_names):
    """Remove ONLY the exact SHA-256 verified filenames inside `seg_dir`, then remove `seg_dir`
    via `rmdir` (NEVER `rm -rf`) so any unverified file — even one silently omitted by both `ls`
    and `tar` — prevents directory removal and stays preserved on device."""
    names = sorted(dict.fromkeys(verified_names))
    if not names:
        raise RuntimeError(f"refusing to delete {seg_dir}: empty verified file list")
    for name in names:
        if not isinstance(name, str) or not name or "/" in name or name in (".", ".."):
            raise RuntimeError(f"refusing to delete unsafe filename {name!r} in {seg_dir}")
    quoted_dir = shlex.quote(seg_dir)
    for idx in range(0, len(names), 120):
        chunk = " ".join(shlex.quote(n) for n in names[idx:idx + 120])
        out = _dev_su(dev, f"cd {quoted_dir} && rm -f -- {chunk} && echo {_RM_OK_TOKEN}", timeout=120) or ""
        if _RM_OK_TOKEN not in out.splitlines():
            raise RuntimeError(f"failed to remove verified files in {seg_dir}: {out[-200:]!r}")
    out = _dev_su(dev, f"rmdir {quoted_dir} && echo {_RM_OK_TOKEN}", timeout=60) or ""
    if _RM_OK_TOKEN not in out.splitlines():
        raise RuntimeError(f"rmdir {seg_dir} failed (unverified file(s) remain on device): {out[-200:]!r}")


def _dev_su(dev, cmd, *, check=True, ok=(0,), timeout=None):
    if _is_ab_dev(dev):
        kw = {"check": check, "ok": ok}
        if timeout is not None:
            kw["timeout"] = timeout
        return dev.su(cmd, **kw)
    return dev.su(cmd) if timeout is None else dev.su(cmd, timeout=timeout)


def lenient_in_world(serial):
    """宽松在世界判定 (残血细红条 + 白天小地图被冲淡时的兜底): 血条命中>=3 或小地图箭头>=30 (登录/加载页≈0)。
    返回 (ok, hp_good, arrow_px)。"""
    shot = gi_enter.raw_shot(serial)
    if not shot:
        return False, 0, 0.0
    lgood = sum(1 for fx, fy in gi_enter.HP_POINTS_WIDE
                for (r, g, b) in [gi_enter.pixel(shot, fx, fy)]
                if (g > 180 and 100 < r < 200 and b < 100) or (r > 220 and g < 130 and b < 130))
    lap = gi_enter.arrow_px(shot)
    # 阈值放宽 (残血细红条 hp≈2 + 白天小地图冲淡 arrow≈20 的边界态也算在世界): 假阳性无害 —— 不在 3D 世界则 beauty pass 不渲染 → no_capture, 不产坏帧。
    return (lgood >= 2 or lap >= 15), lgood, round(float(lap), 1)


def cam_turn(serial, size, frac):
    """水平拖镜头净转一个方向 (约 800°/屏宽): frac>0 右拖 (朝向增大)。单指一划, 不与摇杆混。"""
    w_, h_ = size
    cx, cy = int(sum(CAM_X) / 2 * w_), int(sum(CAM_Y) / 2 * h_)
    dx = int(frac * w_)
    subprocess.run(["adb", "-s", serial, "shell", f"input swipe {cx} {cy} {cx + dx} {cy} 700"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, pass_fds=lock_fds())


def cam_pitch(serial, size, frac):
    """竖直拖镜头改俯仰: frac>0 下拖。起点同 cam_turn 的空白区。"""
    w_, h_ = size
    cx, cy = int(sum(CAM_X) / 2 * w_), int(sum(CAM_Y) / 2 * h_)
    subprocess.run(["adb", "-s", serial, "shell", f"input swipe {cx} {cy} {cx} {cy + int(frac * h_)} 500"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, pass_fds=lock_fds())


def navigate_varied(serial, size, rng, run_prob=0.4):
    """按会话种子随机变机位: 重进游戏总回到同一出生点, 固定的一串走位会让每局拍到同一串机位。
    净转镜头左右 4–35% 屏宽 (约 30–280°), 俯仰 ±18% 屏高, 四成的段再短跑 0.6–1.4 s (方向随机)。
    跑得短: 新手号血少, 随机方向跑下坡边的摔落伤害就可能送命; 换机位主要靠转镜头和俯仰。"""
    cam_turn(serial, size, rng.choice((-1, 1)) * rng.uniform(0.04, 0.35))
    cam_pitch(serial, size, rng.uniform(-0.18, 0.18))
    if rng.random() < run_prob:
        with Mover(serial, "run", size, rng.randrange(360)):
            time.sleep(rng.uniform(0.6, 1.4))
    time.sleep(0.6)


# 红魔 (2688×1216) 上量的右下按键 (gi_nav 的坐标是别的机型的: 它的跳跃键在这台上点空, 剑的模板也对不上这个号的图标)
ATTACK = (0.800, 0.765)                 # 攻击键; 攀爬时变成「落下」
JUMP = (0.873, 0.655)                   # 跳跃键
SKILL = (0.722, 0.855)                  # 元素战技键 (E)
BURST = (0.653, 0.895)                  # 元素爆发键 (Q)
DASH = (0.875, 0.855)                   # 冲刺/闪避键
ICON_BOX = (0.765, 0.69, 0.835, 0.84)   # 攻击键图标所在的一块
# button_bits 在这台上的模板: 站在地上是剑压菱形, 攀爬时是「落下」(向下的箭头和小人)。12-08 重采第 5 局的画面取的
TPL_SWORD = 0x800081c180e3e380ffff807fff007e3e007e7e007ffe00ffff01e7f783e7e7c1ffff80ffff007ffe007f7e007f7e007ffe00ffff01c3e18181c08000000000000
TPL_DROP = 0x10700010f80005f8000cf8001ce0003fe0003fc0003de0003de0007ce0007c6001ffe000fef0007c78007c18003c180018300000300000200000000000000


def button_bits(shot, n=24):
    """攻击键那块 (ICON_BOX) 按 n×n 网格二值化: 比这块中位亮度亮 50 以上、低饱和的像素占一格三成以上记 1。
    用相对亮度, 亮背景 (岩壁、天空) 上半透明的图标也认得出。"""
    w, h, _ = shot
    W, H = max(w, h), min(w, h)
    x0, y0, x1, y1 = (int(v * s) for v, s in zip(ICON_BOX, (W, H, W, H)))
    step = max(1, H // 540)
    rows = [[gi_enter.pixel(shot, x / (W - 1), y / (H - 1)) for x in range(x0, x1, step)] for y in range(y0, y1, step)]
    lum = sorted(sum(p) / 3 for row in rows for p in row)
    cut = lum[len(lum) // 2] + 50
    on = [[sum(p) / 3 > cut and max(p) - min(p) < 50 for p in row] for row in rows]
    rh, rw = len(on), len(on[0])
    bits = 0
    for j in range(n):
        for i in range(n):
            cell = [v for row in on[j * rh // n:(j + 1) * rh // n] for v in row[i * rw // n:(i + 1) * rw // n]]
            bits = (bits << 1) | (1 if cell and sum(cell) / len(cell) >= 0.3 else 0)
    return bits


def climbing(shot):
    """攻击键是「落下」: 和落下的模板重合 55% 以上, 且比和剑的重合多。"""
    bits = button_bits(shot)
    drop, sword = (bin(bits & t).count("1") / max(1, bin(bits | t).count("1")) for t in (TPL_DROP, TPL_SWORD))
    return drop >= 0.55 and drop > sword


def swimming(shot):
    """攻击键那块既不是剑也不是「落下」: 在水里游 (12-08 e90e602c22af 的界面: 攻击键没了, 冲刺键成了游泳图标; 剑 0.00 落下 0.00,
    站着的帧剑 0.93)。"""
    bits = button_bits(shot)
    sword, drop = (bin(bits & t).count("1") / max(1, bin(bits | t).count("1")) for t in (TPL_SWORD, TPL_DROP))
    return sword < 0.3 and drop < 0.3


def leave_water(serial, size):
    """在游泳 (血条和小地图都在, 不是复苏页): 摇杆往回 (朝镜头) 按 5 秒游回岸上。层还画不出近处和浅水的水面, 这样的帧不能用。"""
    shot = gi_enter.raw_shot(serial)
    if not (shot and swimming(shot) and not revive_page(shot) and lenient_in_world(serial)[0]):
        return False
    with Mover(serial, "run", size, 180.0):
        time.sleep(5)
    return True


def navigate_roam(serial, size, rng, far=None, probe=False):
    """段间人物真的走动: 1–3 程, 每程先把镜头转到一个随机朝向, 再按住摇杆跑 3–8 s (Mover 每 3 s 在正前、左前、右前
    之间换, 撞墙会绕开), 三成的程末跳一下。走完再转镜头、调俯仰取景。返回 {"legs", "run_s", "jumps", "drops"}。
    新手区四周是崖壁, 随机方向常跑上墙: 每程跑完看一眼, 攻击键成了「落下」而血条和小地图都在, 就是在爬墙,
    点「落下」再转身 180° (gi_nav 一样的做法), 取完景采帧前再看一次; 复苏页和别的画面不点。游泳不管, 下一程换个朝向;
    摔死或淹死的复苏页由批量循环处理。
    far (--roam-far, 一局里传同一个 dict): 一局大致保持一个朝向往远处走, 离开已经采过的附近 —— 先把上一段采帧前取景转的那一下
    转回来, 2–3 程, 每程只偏 0.01–0.04 屏宽 (约 8–32°)、跑 5–10 s; 爬墙落下照样转身 180°, 之后朝反方向接着走。
    probe (--segment-run): 采帧时朝镜头前方跑, 前面是崖壁就会在采的两帧里爬墙 —— 取完景先朝前跑 1.5 s, 爬上墙就落下、转身 180°。"""
    w_, h_ = size
    done = {"legs": 0, "run_s": 0.0, "jumps": 0, "drops": 0, "swims": 0}
    if far and far.get("view"):
        cam_turn(serial, size, -far["view"])
    for _ in range(rng.randint(2, 3) if far is not None else rng.randint(1, 3)):
        cam_turn(serial, size, rng.choice((-1, 1)) * (rng.uniform(0.01, 0.04) if far is not None else rng.uniform(0.05, 0.40)))
        seconds = rng.uniform(5, 10) if far is not None else rng.uniform(3, 8)
        with Mover(serial, "run", size, rng.uniform(-40, 40)):
            time.sleep(seconds)
        done["legs"] += 1
        done["run_s"] = round(done["run_s"] + seconds, 1)
        if drop_off_wall(serial, size):
            done["drops"] += 1
            cam_turn(serial, size, 0.225)   # 约 180°: 背对墙
            continue
        if leave_water(serial, size):
            done["swims"] += 1
            continue
        if rng.random() < 0.3:
            subprocess.run(["adb", "-s", serial, "shell", f"input tap {int(JUMP[0] * w_)} {int(JUMP[1] * h_)}"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, pass_fds=lock_fds())
            done["jumps"] += 1
            time.sleep(1.0)
    view = rng.choice((-1, 1)) * rng.uniform(0.04, 0.30)
    cam_turn(serial, size, view)
    if far is not None:
        far["view"] = view
    cam_pitch(serial, size, rng.uniform(-0.18, 0.18))
    time.sleep(0.6)
    if probe:
        with Mover(serial, "run", size, 0.0):
            time.sleep(1.5)
        if drop_off_wall(serial, size):
            done["drops"] += 1
            cam_turn(serial, size, 0.225)
            if far is not None:
                far["view"] += 0.225
    if drop_off_wall(serial, size):   # 采帧前再看一眼: 还在爬就先落下, 别让爬墙帧占多数
        done["drops"] += 1
    if leave_water(serial, size):     # 在水里就先游回岸上
        done["swims"] += 1
    return done


def drop_off_wall(serial, size):
    """攻击键是「落下」、血条和小地图都在、也不是复苏页 = 在爬墙: 点「落下」, 等落地。复苏页和别的画面不点。"""
    shot = gi_enter.raw_shot(serial)
    if not (shot and climbing(shot) and not revive_page(shot) and lenient_in_world(serial)[0]):
        return False
    w_, h_ = size
    subprocess.run(["adb", "-s", serial, "shell", f"input tap {int(ATTACK[0] * w_)} {int(ATTACK[1] * h_)}"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, pass_fds=lock_fds())
    time.sleep(1.5)
    return True


def revive_page(shot):
    """摔死 / 淹死 / 全队倒下后的复苏页 (同 cruise.revive_dialog): 中央暗红遮罩 + 底部浅奶油色复苏按钮。"""
    button = sum(min(p) >= 175 and max(p) - min(p) <= 55 for p in (gi_enter.pixel(shot, x, y) for x, y in BUTTON_POINTS))
    red = sum(r > 30 and r > 1.25 * g and r > 1.15 * b and g < 120
              for r, g, b in (gi_enter.pixel(shot, x, y) for x, y in RED_POINTS))
    return button >= 9 and red >= 8


def save_shot(shot, path):
    """raw_shot 的 (w, h, rgba) 存成 PNG, 给人看停下来时屏幕上是什么。"""
    from PIL import Image
    w, h, data = shot
    Image.frombytes("RGBA", (w, h), bytes(data)).convert("RGB").save(path)


TOUCH_EVENT = struct.Struct("<qqHHi")   # arm64 input_event: timeval (内核写入时忽略), type, code, value
EV_SYN, EV_KEY, EV_ABS = 0, 1, 3
BTN_TOUCH, BTN_TOOL_FINGER = 0x14A, 0x145
ABS_MT_SLOT, ABS_MT_TOUCH_MAJOR, ABS_MT_POSITION_X, ABS_MT_POSITION_Y, ABS_MT_TRACKING_ID, ABS_MT_PRESSURE = 0x2F, 0x30, 0x35, 0x36, 0x39, 0x3A


def touchscreen(serial):
    """getevent -lp 里报 ABS_MT_POSITION_X/Y 的设备: (节点, X 最大值, Y 最大值, 是否报压力/接触面积/手指工具)。"""
    text = subprocess.run(["adb", "-s", serial, "shell", "getevent -lp"], capture_output=True, text=True, timeout=30,
                          pass_fds=lock_fds()).stdout
    for block in re.split(r"(?=add device \d+:)", text):
        node = re.search(r"add device \d+:\s*(/dev/input/event\d+)", block)
        x = re.search(r"ABS_MT_POSITION_X\s*:.*?max (\d+)", block)
        y = re.search(r"ABS_MT_POSITION_Y\s*:.*?max (\d+)", block)
        if node and x and y:
            return (node.group(1), int(x.group(1)), int(y.group(1)),
                    {"pressure": "ABS_MT_PRESSURE" in block, "major": "ABS_MT_TOUCH_MAJOR" in block, "tool": "BTN_TOOL_FINGER" in block})
    raise RuntimeError("找不到多点触控的触摸屏 (getevent -lp 里没有 ABS_MT_POSITION_X/Y)")


def pinch(serial, times, spread, frames=30):
    """双指缩放镜头 times 次 (原神手机版只能双指缩放, 单指 swipe 做不到): 两指以屏幕中心对称, 各从 spread[0] 到
    spread[1] 屏宽 (变大=张开=拉近, 变小=捏合=推远)。root 往触摸屏直接写多点触控事件 (MT 协议 B, 两个 slot)。
    屏幕中心在竖屏原始坐标里也是中心, 横屏的横向是原始 Y 轴, 所以不管横屏方向是 1 还是 3 都一样。
    事件按帧在本机排好推上手机, 每帧一次 dd 写进 /dev/input/eventX, 帧间 16 ms, 手势是连续的。"""
    node, max_x, max_y, has = touchscreen(serial)
    cx, cy = max_x // 2, max_y // 2

    def put(*events):
        return b"".join(TOUCH_EVENT.pack(0, 0, *e) for e in events)

    def fingers(offset, down=False):
        events = []
        for slot, sign in ((0, -1), (1, 1)):
            events += [(EV_ABS, ABS_MT_SLOT, slot)]
            if down:
                events += [(EV_ABS, ABS_MT_TRACKING_ID, 4600 + slot)]
                events += [(EV_ABS, ABS_MT_TOUCH_MAJOR, 8)] if has["major"] else []
                events += [(EV_ABS, ABS_MT_PRESSURE, 60)] if has["pressure"] else []
            events += [(EV_ABS, ABS_MT_POSITION_X, cx), (EV_ABS, ABS_MT_POSITION_Y, cy + sign * offset)]
        return events

    ys = [int(max_y * (spread[0] + (spread[1] - spread[0]) * k / (frames - 1))) for k in range(frames)]
    down = put(*fingers(ys[0], True), (EV_KEY, BTN_TOUCH, 1), *([(EV_KEY, BTN_TOOL_FINGER, 1)] if has["tool"] else []), (EV_SYN, 0, 0))
    moves = [put(*fingers(y), (EV_SYN, 0, 0)) for y in ys[1:]]
    up = put((EV_ABS, ABS_MT_SLOT, 0), (EV_ABS, ABS_MT_TRACKING_ID, -1), (EV_ABS, ABS_MT_SLOT, 1), (EV_ABS, ABS_MT_TRACKING_ID, -1),
             (EV_KEY, BTN_TOUCH, 0), *([(EV_KEY, BTN_TOOL_FINGER, 0)] if has["tool"] else []), (EV_SYN, 0, 0))
    remote = "/data/local/tmp/gi_pinch"
    with tempfile.TemporaryDirectory() as tmp:
        for name, data in (("down", down), ("move", b"".join(moves)), ("up", up)):
            with open(os.path.join(tmp, name), "wb") as f:
                f.write(data)
            subprocess.run(["adb", "-s", serial, "push", os.path.join(tmp, name), f"{remote}_{name}"], check=True,
                           stdout=subprocess.DEVNULL, timeout=60, pass_fds=lock_fds())
    script = (f"for n in $(seq {times}); do cat {remote}_down > {node}; for i in $(seq 0 {len(moves) - 1}); do "
              f"dd if={remote}_move of={node} bs={len(moves[0])} skip=$i count=1 2>/dev/null; sleep 0.016; done; "
              f"cat {remote}_up > {node}; sleep 0.8; done; rm -f {remote}_down {remote}_move {remote}_up")
    subprocess.run(adb_root.adb_root_argv(serial, "shell", script), check=True, stdout=subprocess.DEVNULL,
                   timeout=60 + times * 5, pass_fds=lock_fds())
    return {"device": node, "max": [max_x, max_y], "gestures": times, "frames": frames, "spread": list(spread), **has}


ZOOM_FAR, ZOOM_STEP = (0.22, 0.05), (0.10, 0.13)


def zoom_in(serial, steps, out):
    """先捏合两次把镜头推到最远 (起点和上一局留下的镜头距离无关), 再张开 steps 小步拉近; 每步后存 zoom_<k>.png。"""
    info = pinch(serial, 2, ZOOM_FAR)
    time.sleep(1)
    gi_enter.save_png(serial, os.path.join(out, "zoom_0.png"))
    for k in range(1, steps + 1):
        pinch(serial, 1, ZOOM_STEP)
        time.sleep(1)
        gi_enter.save_png(serial, os.path.join(out, f"zoom_{k}.png"))
    return {**info, "gestures": None, "spread": None, "far": list(ZOOM_FAR), "step": list(ZOOM_STEP), "steps": steps}


def navigate_between(serial, size, i):
    """两次捕获之间变机位 (跨帧场景/视角覆盖): 净转镜头 (安全, 累积覆盖方位) + 每隔一次短前冲
    (变位置, <=2s 降低掉崖/进高危区风险)。方向随 i 轮换。"""
    cam_turn(serial, size, 0.10)
    if i % 2 == 0:
        with Mover(serial, "run", size, (i * 61) % 360):
            time.sleep(1.8)
    time.sleep(0.6)


def _fixed_4bpp_raw_size(name):
    """Dataset channels (capture_checks.RAW) and tone-check game outputs (T/M) are 4 bytes/pixel;
    other diagnostic buffers (m*, N*, B*, E*, etc.) have variable formats (1/2/8 bpp) and are verified by SHA-256."""
    m = RAW.fullmatch(name) or GAME_OUTPUT.fullmatch(name)
    if not m:
        return None
    return int(m.groups()[-2]) * int(m.groups()[-1]) * 4


def _verify_staged_replay_files(stage, rep_doc, label, *, expected_sha256=None):
    """Verify every file listed in replay.json is present locally (file count, size, SHA-256) inside stage."""
    diagnostic = bool((rep_doc.get("passes") or {}).get("tone_check"))
    listed = rep_doc.get("files")
    if not isinstance(listed, list) or not all(isinstance(n, str) for n in listed):
        raise CaptureRunError(f"{label}: replay.json has invalid files list")
    if not diagnostic and not listed:
        raise CaptureRunError(f"{label}: replay.json listed no raw files")
    if not listed:
        return []
    if len(set(listed)) != len(listed):
        raise CaptureRunError(f"{label}: replay.json lists duplicate files")
    expected_sizes = {}
    for name in listed:
        sz = _fixed_4bpp_raw_size(name)
        if sz is not None:
            expected_sizes[name] = sz
    verify_pulled_files(stage, listed, expected_sizes=expected_sizes, expected_sha256=expected_sha256)
    return list(listed)


def _commit_staged_files(stage, dest):
    """Move all files from an isolated staging directory into dest, refusing to overwrite any existing file.

    If moving any file fails partway, all files already moved in this call are unlinked so retries are not blocked.
    """
    names = sorted(os.listdir(stage))
    for name in names:
        dst = os.path.join(dest, name)
        if os.path.exists(dst) or os.path.islink(dst):
            raise CaptureRunError(f"refusing to overwrite existing file {dst}")
    committed = []
    try:
        for name in names:
            dst = os.path.join(dest, name)
            os.replace(os.path.join(stage, name), dst)
            committed.append(dst)
    except BaseException:
        for dst in reversed(committed):
            try:
                os.unlink(dst)
            except OSError:
                pass
        raise
    return committed


def _commit_segment_dir(stage, sdir_out, run, label):
    """Commit staged files into sdir_out; on resume, if an untracked file (e.g. preserved after salvage EIO)
    collides in sdir_out, allocate an isolated segment directory instead of overwriting or failing."""
    names = sorted(os.listdir(stage))
    colliding = [
        n for n in names
        if os.path.exists(os.path.join(sdir_out, n)) or os.path.islink(os.path.join(sdir_out, n))
    ]
    if not colliding:
        return sdir_out, _commit_staged_files(stage, sdir_out)
    if run is not None and run.resumed_count > 0:
        sdir_rel = os.path.relpath(os.path.realpath(sdir_out), str(run.run_dir)).replace(os.sep, "/")
        if not sdir_rel.startswith("..") and not any(f"{sdir_rel}/{n}" in run.files for n in colliding):
            alt_base = f"replay_r{run.resumed_count}_{label}"
            alt_name = alt_base
            idx = 2
            while (
                os.path.exists(os.path.join(str(run.run_dir), alt_name))
                or os.path.islink(os.path.join(str(run.run_dir), alt_name))
            ):
                alt_name = f"{alt_base}_{idx}"
                idx += 1
            alt_dir = str(run.reserve_segment_dir(alt_name))
            return alt_dir, _commit_staged_files(stage, alt_dir)
    return sdir_out, _commit_staged_files(stage, sdir_out)


def _renameat2_exchange(path_a, path_b):
    """Atomically exchange two existing same-filesystem paths via Linux renameat2(RENAME_EXCHANGE)."""
    import ctypes
    import errno
    import platform

    AT_FDCWD = -100
    RENAME_EXCHANGE = 2
    libc = ctypes.CDLL(None, use_errno=True)
    enc_a = os.fsencode(path_a)
    enc_b = os.fsencode(path_b)
    fn = getattr(libc, "renameat2", None)
    if fn is not None:
        fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        rc = fn(AT_FDCWD, enc_a, AT_FDCWD, enc_b, RENAME_EXCHANGE)
    else:
        sys_nr = {"x86_64": 316, "aarch64": 276}.get(platform.machine())
        if sys_nr is None:
            raise OSError(errno.ENOSYS, "renameat2 unavailable on this platform")
        syscall = libc.syscall
        syscall.argtypes = [ctypes.c_long, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        syscall.restype = ctypes.c_long
        rc = syscall(sys_nr, AT_FDCWD, enc_a, AT_FDCWD, enc_b, RENAME_EXCHANGE)
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), path_a, None, path_b)


def _atomic_publish_dir(stage_dir, target_dir):
    """Atomically publish stage_dir at target_dir in a single syscall so target_dir is never absent.

    Returns the path holding the superseded old target_dir for post-swap cleanup, or None if target_dir was new.
    """
    import errno

    if os.path.exists(target_dir) or os.path.islink(target_dir):
        try:
            _renameat2_exchange(stage_dir, target_dir)
            return stage_dir
        except OSError as exc:
            if exc.errno != errno.ENOENT:
                raise
    os.rename(stage_dir, target_dir)
    return None


def run_sessions(a, dev, out, base, step, rec, *, run=None):
    """单帧/会话 × N (已验证路径): 每次 force-stop 游戏 → 冷启动进世界 → 采前导航(变机位) → 开一段抓 1 帧 →
    拉回 → force-stop(丢弃该段状态, 规避多段 stall)。所有帧落 out/replay/。防发热靠单帧 + 会话间冷启动留白。"""
    from framedump_probe import temps
    serial = a.serial
    ses = {"planned": a.sessions, "scene": a.scene, "pre_nav": a.pre_nav, "nav_seed": a.nav_seed, "frames": []}
    rec["sessions"] = ses
    try:
        ses["temps_before"] = temps(dev, "before")
    except Exception as e:
        ses["temps_before"] = f"err: {e}"
    if run is not None and not os.path.isdir(os.path.join(out, "replay")):
        sdir_out = str(run.reserve_segment_dir("replay"))
    else:
        sdir_out = os.path.join(out, "replay")
        os.makedirs(sdir_out, exist_ok=True)
    captured = []
    prior_offset = len(run.frames) if run is not None else 0
    if os.path.isdir(sdir_out):
        existing_s = [
            int(m.group(1))
            for fn in os.listdir(sdir_out)
            if (m := re.match(r"^s(\d+)_", fn))
        ]
        if existing_s:
            prior_offset = max(prior_offset, max(existing_s) + 1)
    if run is not None and run.resumed_count > 0 and os.path.isfile(os.path.join(out, "report.json")):
        try:
            with open(os.path.join(out, "report.json"), encoding="utf-8") as _pf:
                prev_ses = json.load(_pf).get("sessions") or {}
            if isinstance(prev_ses.get("frames"), list):
                ses["frames"] = list(prev_ses["frames"])
        except (OSError, ValueError):
            pass
    for i in range(a.sessions):
        dev.shell(f"am force-stop {a.pkg}")
        dev.shell("setprop debug.knobs.framedump_go ''")
        time.sleep(1)
        enter_kw = {
            "cold": True,
            "timeout": a.enter_timeout,
            "log": step,
            "fail_png": os.path.join(out, f"enter_fail_{prior_offset + i}.png"),
        }
        if getattr(a, "manual_entry", False):
            enter_kw["allow_input"] = False
        ok, secs, taps = gi_enter.enter_world(serial, a.pkg, **enter_kw)
        if getattr(a, "manual_entry", False) and taps != 0:
            raise gi_enter.DeviceInputBlockedError(f"manual-entry expected 0 taps, got {taps}")
        if not ok:
            okl, hp, ap = lenient_in_world(serial)
            if not okl:
                step(f"s{prior_offset + i}: 没进世界 (hp={hp} arrow={ap}), 跳过")
                ses["frames"].append({"i": prior_offset + i, "frame": None, "reason": f"enter_fail hp={hp} arrow={ap}"})
                continue
            step(f"s{prior_offset + i}: enter 漏判, 宽松兜底在世界 (hp={hp} arrow={ap})")
        time.sleep(a.settle)
        # 先抓 (进世界+稳定后的稳态, 与已验证单帧路径一致), 再导航到下一会话的机位。
        label = f"s{prior_offset + i}"
        dev_label = run.device_segment_label(label) if run is not None else label
        seg = f"{base}/{dev_label}"
        mover = Mover(a.serial, "static", LAND)   # 采集时轻点空白保持 60fps (单帧路径同款)
        mover.__enter__()
        time.sleep(2)                              # 先让游戏稳定在 60fps 再开段 (与单帧路径一致)
        if run is not None:
            run.mark_device_segment_pending(label, seg, local_dir=sdir_out)
        try:
            dev.shell(f"setprop debug.knobs.framedump_go {dev_label}")
        except BaseException as exc:
            mover.__exit__()
            if run is not None:
                run.fail_device_segment(label, f"trigger failed: {type(exc).__name__}: {exc}")
            raise
        frame, rf = None, []
        deadline = time.time() + 80
        while time.time() < deadline:
            polled = _dev_su(dev, f"ls {seg} 2>/dev/null", check=False).split()
            rf = [x.strip() for x in polled if "_replay_" in x]
            if rf:
                m = re.search(r"f(\d+)_replay_", rf[0])
                frame = m.group(1) if m else "?"
                if len(rf) >= 12 and "replay.json" in polled and "summary.json" in polled:
                    break
            time.sleep(1)
        mover.__exit__()
        if frame is None:
            dev.shell(f"am force-stop {a.pkg}")
            probe_ok, seg_ls = probe_device_segment_files(lambda c: _dev_su(dev, c, timeout=60), seg)
            if run is not None:
                if probe_ok and not has_device_capture_files(seg_ls):
                    run.defer_unwritten_device_segment(label, "missed session segment; awaiting post-stop confirmation")
                else:
                    reason = (
                        "cannot confirm device segment is empty (ls probe failed)"
                        if not probe_ok
                        else f"incomplete device segment (no replay frame; ls={seg_ls[:12]})"
                    )
                    run.fail_device_segment(label, reason)
            step(f"{label}: 未命中/未读回")
            ses["frames"].append({"i": prior_offset + i, "frame": None, "reason": "no_capture", "seg_ls": seg_ls[:12]})
            continue
        time.sleep(2)
        try:
            confirmed_ls = list_device_dir(lambda c: _dev_su(dev, c, timeout=60), seg)
        except CaptureRunError as exc:
            if run is not None:
                run.fail_device_segment(label, str(exc))
            raise
        confirmed_set = set(confirmed_ls)
        required_meta = ("replay.json", "summary.json", "index.csv")
        missing_meta = [m for m in required_meta if m not in confirmed_set]
        if missing_meta:
            err_msg = f"{label}: confirmed device listing missing required metadata {missing_meta} (ls={confirmed_ls[:12]})"
            if run is not None:
                run.fail_device_segment(label, err_msg)
            raise CaptureRunError(err_msg)
        rf = [x.strip() for x in confirmed_ls if "_replay_" in x]
        if run is not None and frame.isdigit() and run.has_frame(int(frame)):
            run.fail_device_segment(label, f"duplicate frame {frame}")
            raise CaptureRunError(f"duplicate frame {frame} in capture run {run.run_id}")
        rec["_preserve_device_files"] = True
        ses["preserved_device_dir"] = seg
        file_digests = {}
        tar_members = [*required_meta, *sorted(rf)]
        tar_cmd = f"cd {shlex.quote(seg)} && tar -cf - " + " ".join(shlex.quote(n) for n in tar_members)
        with tempfile.TemporaryDirectory(prefix=f".stage_{label}_", dir=sdir_out) as stage:
            p = subprocess.Popen(adb_root.adb_root_argv(serial, "exec-out", tar_cmd),
                                 stdout=subprocess.PIPE, pass_fds=lock_fds())
            try:
                t = subprocess.run(["tar", "-C", stage, "-xf", "-"], stdin=p.stdout, timeout=1800)
                p_rc = p.wait(timeout=120)
            except Exception as exc:
                if run is not None:
                    run.fail_device_segment(label, str(exc))
                raise
            finally:
                if p.stdout is not None:
                    p.stdout.close()
                if p.poll() is None:
                    p.kill()
            rj = os.path.join(stage, "replay.json")
            missing_staged_meta = [m for m in required_meta if not os.path.isfile(os.path.join(stage, m))]
            if p_rc != 0 or t.returncode != 0 or missing_staged_meta:
                err_msg = (
                    f"{label}: session pull failed "
                    f"(device_rc={p_rc}, tar_rc={t.returncode}, missing_meta={missing_staged_meta})"
                )
                if run is not None:
                    run.fail_device_segment(label, err_msg)
                raise RuntimeError(err_msg)
            try:
                meta_files = list(required_meta)
                meta_sha = device_sha256_files(lambda c: dev.su(c, timeout=600), seg, meta_files)
                verify_pulled_files(stage, meta_files, expected_sha256=meta_sha)
                with open(rj, encoding="utf-8") as _rf:
                    rep_doc = json.load(_rf)
                rep_frame = int(rep_doc["frame"])
                if frame.isdigit() and rep_frame != int(frame):
                    raise CaptureRunError(f"{label}: replay.json frame {rep_frame} != expected {int(frame)}")
                if run is not None and run.has_frame(rep_frame):
                    raise CaptureRunError(f"duplicate frame {rep_frame} in capture run {run.run_id}")
                listed_hint = rep_doc.get("files") if isinstance(rep_doc.get("files"), list) else []
                missing_in_dir = [n for n in listed_hint if n not in confirmed_set]
                if missing_in_dir:
                    raise CaptureRunError(
                        f"{label}: replay.json references files missing from device directory listing: {missing_in_dir[:8]}"
                    )
                dev_sha = (
                    device_sha256_files(lambda c: dev.su(c, timeout=600), seg, listed_hint)
                    if listed_hint
                    else None
                )
                listed_raws = _verify_staged_replay_files(stage, rep_doc, label, expected_sha256=dev_sha)
                verify_segment_metadata(
                    stage,
                    label,
                    rep_frame,
                    dev_label=dev_label,
                    require_last_frame=False,
                    require_summary_fields=True,
                    require_index=True,
                    dir_names=confirmed_ls,
                    expected_files=listed_raws,
                )
            except Exception as exc:
                if run is not None:
                    run.fail_device_segment(label, str(exc))
                raise
            kept_rj_stage = os.path.join(stage, f"{label}_replay.json")
            os.replace(rj, kept_rj_stage)
            kept_sum_stage = os.path.join(stage, "summary.json")
            if os.path.isfile(kept_sum_stage):
                os.replace(kept_sum_stage, os.path.join(stage, f"{label}_summary.json"))
            kept_idx_stage = os.path.join(stage, "index.csv")
            if os.path.isfile(kept_idx_stage):
                os.replace(kept_idx_stage, os.path.join(stage, f"{label}_index.csv"))
            seg_out_dir, committed_paths = _commit_segment_dir(stage, sdir_out, run, label)
            kept_rj = os.path.join(seg_out_dir, f"{label}_replay.json")
            kept_sum = os.path.join(seg_out_dir, f"{label}_summary.json")
            if run is not None:
                for cp in committed_paths:
                    run.track_attempt_file(cp)
                file_digests = run.record_frame(
                    rep_frame,
                    segment=label,
                    replay_path=kept_rj,
                    raw_paths=[os.path.join(seg_out_dir, name) for name in listed_raws],
                    summary_path=kept_sum if os.path.isfile(kept_sum) else None,
                    diagnostic=bool((rep_doc.get("passes") or {}).get("tone_check")),
                )
                run.write_manifest(status="in_progress")
        captured.append((label, frame))
        ses["frames"].append({
            "i": prior_offset + i, "label": label, "device_segment": dev_label,
            "frame": frame, "nfiles": len(rf), "enter_s": secs, "taps": taps,
            **({"files": file_digests} if file_digests else {}),
        })
        step(f"{label}: 帧 {frame}, {len(rf)} 读回文件 (enter {secs}s)")
        # 抓完后导航移到新机位 (下一会话冷启动在此位置 → 跨帧覆盖); 失败无所谓, 下会话重进
        if a.pre_nav > 0 and i < a.sessions - 1:
            try:
                for k in range(a.pre_nav):
                    navigate_between(serial, LAND, a.nav_seed * 13 + i * 3 + k)
            except Exception as e:
                step(f"{label} 采后导航异常: {e}")
        dev.shell(f"am force-stop {a.pkg}")
        if run is not None:
            run.complete_device_segment(label, lambda s=seg: dev.su(f"rm -rf {shlex.quote(s)}"))
        else:
            dev.su(f"rm -rf {seg}")   # 已拉并核验登记, 删掉省设备空间
        rec["_preserve_device_files"] = False
        ses.pop("preserved_device_dir", None)
    if run is not None:
        pulled = [rel for rel, info in run.files.items() if info.get("kind") == "raw"]
        bytes_total = sum(run.files[rel]["bytes"] for rel in pulled)
    else:
        pulled = [f for f in os.listdir(sdir_out) if "_replay_" in f and f.endswith(".raw")]
        bytes_total = sum(os.path.getsize(os.path.join(sdir_out, f)) for f in pulled)
    ses.update({"captured": len(captured), "pulled_raw": len(pulled), "bytes": bytes_total, "replay_dir": sdir_out})
    try:
        ses["temps_after"] = temps(dev, "after")
    except Exception as e:
        ses["temps_after"] = f"err: {e}"
    step(f"单帧×会话: 采 {len(captured)}/{a.sessions} 帧, 拉 {len(pulled)} raw, {bytes_total / 1e6:.0f} MB")
    return 0 if captured else 1


def pull_replay_segment(serial, seg, frame, directory, timeout=1800, present=False, manifest="replay.json"):
    extra = f" f{frame}.raw" if present else ""
    pull_tar(serial, seg, f"f{frame}_replay_*.raw{extra} {manifest} summary.json index.csv", directory, timeout)


KEEP_ROOT = "/data/local/tmp/i3dump-kept"   # 没核对过的段挪到这里: 不在 i3dump 里, 以后的采集收尾不会删


def device_sums(serial, seg, frame, manifest=None, extra=()):
    """设备上这一段里一帧的读回和清单 (再加 extra 里的文件): {文件名: sha256}。sha256sum 没全部成功 (退出码不是 0) 时
    抛 RuntimeError。"""
    cmd = f"cd {shlex.quote(seg)} && sha256sum f{frame}_replay_*.raw {manifest or f'f{frame}.replay.json'} {' '.join(extra)}"
    done = subprocess.run(adb_root.adb_root_argv(serial, "exec-out", cmd), capture_output=True, text=True,
                          timeout=600, pass_fds=lock_fds())
    if done.returncode:
        raise RuntimeError(f"设备上 sha256sum 退出码 {done.returncode}")
    return {name.strip(): sha for sha, name in (line.split(None, 1) for line in done.stdout.splitlines() if line.strip())}


def segment_sums(serial, seg, timeout=600):
    """手机上这一段目录里的所有文件 (含子目录): {相对路径: sha256}。find/sha256sum 没全部成功 (退出码不是 0) 时抛 RuntimeError,
    只列出一部分的结果不会被拿去核对。"""
    cmd = f"cd {shlex.quote(seg)} && find . -type f -exec sha256sum {{}} +"
    done = subprocess.run(adb_root.adb_root_argv(serial, "exec-out", cmd), capture_output=True, text=True,
                          timeout=timeout, pass_fds=lock_fds())
    if done.returncode:
        raise RuntimeError(f"手机上列文件或 sha256sum 退出码 {done.returncode}")
    sums = {}
    for line in done.stdout.splitlines():
        if line.strip():
            sha, name = line.split(None, 1)
            sums[os.path.normpath(name.strip())] = sha
    if not sums:
        raise RuntimeError("手机上这一段是空的")
    return sums


def file_sums(directory, names):
    """本地拉回的这些文件: {文件名: sha256} (没有的不列)。"""
    sums = {}
    for name in names:
        path = os.path.join(directory, name)
        if os.path.exists(path):
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            sums[name] = h.hexdigest()
    return sums


def check_pair_segment(serial, seg, frame, previous, directory, label, tries=3, manifest=None, present=False):
    """--segment-pairs 每段拉回之后, 和设备上的原件逐个核对 sha256: 收的那一帧 (已拉回, 清单已改名 <段>_replay.json) 的读回
    就是它清单 files 里的那些、数据集通道和拿来对照的游戏成品 / 光照每个 宽×高×4 字节、清单本身也一样; 前一帧 (这里拉, 最多 tries
    次) 同样核对。返回 dict:
    error 这一段不成对的原因; broken 收的那一帧没核对上 (采集算失败); verified 这一段可以从设备上删
    (收的那一帧核对上了, 前一帧成对、没有、或传输失败 tries 次按 TEAM.md 第 3 条的例外丢掉); files / previous_files 核对过的
    {读回: {bytes, sha256}} (写进报告, 发布再核一遍)。成对时前一帧的清单存成 <段>_prev_replay.json, 不成对时拉回的前一帧文件都删掉。"""
    # 数据集通道的读回 (capture_checks.RAW) 和 tone-check 段拿来逐像素对照的游戏成品 / 光照 (GAME_OUTPUT) 每个像素 4 字节;
    # 诊断段别的缓冲 (B*、m*、E* 这些) 格式各异, 只核 sha256
    def sized(names):
        for name in names:
            m = RAW.fullmatch(name) or GAME_OUTPUT.fullmatch(name)
            if m and os.path.getsize(os.path.join(directory, name)) != int(m.groups()[-2]) * int(m.groups()[-1]) * 4:
                return False
        return True
    def read_record(path):
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        return doc["frame"], set(doc["files"])
    evidence = lambda names: {n: {"bytes": os.path.getsize(os.path.join(directory, n)), "sha256": s}
                              for n, s in file_sums(directory, names).items()}
    result = {"error": None, "broken": False, "verified": False}
    main_json = os.path.join(directory, f"{label}_replay.json")
    try:
        manifest = manifest or f"f{frame}.replay.json"   # 单帧段的清单是 replay.json
        # 拉回的整套: 读回、清单、摘要、索引, 有送显对照时还有送显原图; 本地改了名的按改后的名字比
        local = {manifest: f"{label}_replay.json", "summary.json": f"{label}_summary.json", "index.csv": f"{label}_index.csv",
                 **({f"f{frame}.raw": f"f{frame}.raw"} if present else {})}
        device = device_sums(serial, seg, frame, manifest, [n for n in local if n != manifest])
        raws = {n: s for n, s in device.items() if "_replay_" in n and n.endswith(".raw")}
        main_frame_num, main_listed = read_record(main_json)
        ok = (
            not isinstance(main_frame_num, bool)
            and isinstance(main_frame_num, int)
            and main_frame_num == int(frame)
            and set(raws) == main_listed
            and file_sums(directory, raws) == raws
            and set(device) == set(raws) | set(local)
            and all(file_sums(directory, [mine]).get(mine) == device[name] for name, mine in local.items())
            and sized(raws)
        )
    except (RuntimeError, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        ok, raws = False, {}
        result["error"] = f"收的那一帧没法和设备上的核对: {exc}"
    if not ok:
        return {**result, "broken": True, "error": result["error"] or "收的那一帧拉回的和设备上的对不上, 或者长度不对"}
    result["files"] = evidence(raws)
    if previous is None:
        return {**result, "verified": True}
    prev_json = f"f{previous}.replay.json"

    def clear():
        for name in os.listdir(directory):
            if name.startswith(f"f{previous}_replay_") or name == prev_json:
                os.remove(os.path.join(directory, name))
    strip = lambda names, f: {n[len(f"f{f}_"):] for n in names}
    try:
        prev = device_sums(serial, seg, previous)
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        return {**result, "error": f"前一帧没法和设备上的核对: {exc}"}
    prev_raws = {n: s for n, s in prev.items() if n.endswith(".raw")}
    if prev_json not in prev or strip(prev_raws, previous) != strip(raws, frame):
        return {**result, "error": f"设备上的前一帧 {int(previous)} 不全 (没有清单或读回和这一帧的对不上)"}
    for _ in range(tries):
        clear()
        try:
            pull_tar(serial, seg, f"f{previous}_replay_*.raw {prev_json}", directory, 1800)
            if file_sums(directory, prev) == prev:
                break
            error = "拉回的和设备上的 sha256 对不上"
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            error = exc
    else:
        clear()
        return {**result, "verified": True, "error": f"前帧 {int(previous)} 缺失：传输失败 {tries} 次，已丢弃（最后一次：{error}）"}
    try:
        prev_frame_num, prev_listed = read_record(os.path.join(directory, prev_json))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        clear()
        return {**result, "error": f"前一帧清单解析失败 (设备上的就是这样): {exc}"}
    if (
        isinstance(prev_frame_num, bool)
        or not isinstance(prev_frame_num, int)
        or prev_frame_num != int(previous)
        or prev_frame_num != int(frame) - 1
    ):
        clear()
        return {
            **result,
            "error": (
                f"前一帧清单帧号不对 ({prev_frame_num!r} != 预期前帧 {int(previous)}，"
                f"主帧 {int(frame)} - 1) (设备上的就是这样)"
            ),
        }
    if prev_listed != set(prev_raws) or not sized(prev_raws):
        clear()
        return {**result, "error": "前一帧的清单和读回对不上、清单里的帧号不对, 或者长度不对 (设备上的就是这样)"}
    result["previous_files"] = evidence(prev_raws)
    os.rename(os.path.join(directory, prev_json), os.path.join(directory, f"{label}_prev_replay.json"))
    return {**result, "verified": True}


def dump_base(a):
    """层写段的目录。批量 (--batch K, 含 --segment-pairs) 和连拍 (--burst) 用本轮独占的目录: 别的采集和 restore 只删 i3dump,
    这里没核对过的段它们碰不到。"""
    base = f"/data/data/{a.pkg}/files/i3dump"
    if a.batch > 1 or a.burst:
        base += f"-{os.environ.get('PF_JOB_ID') or 'local'}-{time.strftime('%Y%m%d-%H%M%S')}"
    return base


def keep_dir(base):
    return f"{KEEP_ROOT}/{os.path.basename(base)}"


def note_dump_dirs(rec, base, step):
    """批量采集没核对过的段只会在这两处: 开工就落盘, 之后设备一直断线也能照报告去找。"""
    rec["dump_dirs"] = [base, keep_dir(base)]
    step(f"本轮的段写在 {base}, 收尾时没核对过的挪到 {keep_dir(base)}")


def pair_cleanup(dev, base, bat, step):
    """--segment-pairs 收尾: base 是本轮独占的目录 (别的采集和 restore 只删 i3dump, 碰不到它)。核对过的段已经当场删了;
    没命中的段只删空目录, 有东西的 (比如缺 summary 的半段) 和没核对上的段一样没核对过。目录空了 (或根本没建) 就算干净;
    否则整个挪到 KEEP_ROOT, 报告记实际位置。只用 rmdir 删, 设备命令失败时什么也不删。
    动手前先把原位置和要挪去的位置落盘 (step 写报告); 挪的回执丢了或超时就到设备上看哪边在, 还看不到就两个都留着, 记待核实和原因。"""
    kept = keep_dir(base)
    bat["kept_on_device"] = {"path": None, "candidates": [base, kept], "state": "待核实"}
    step(f"收尾: 本轮目录 {base}, 没核对过的段会挪到 {kept}")
    try:
        for label in bat.get("missed", []):
            _dev_su(dev, f"rmdir {shlex.quote(f'{base}/{label}')} 2>/dev/null", check=False)
        if _dev_su(dev, f"{{ [ ! -e {base} ] || rmdir {base}; }} 2>/dev/null && echo clean", check=False).strip().endswith("clean"):
            del bat["kept_on_device"]
            return
        bat["kept_on_device"]["segments"] = _dev_su(dev, f"ls {base} 2>/dev/null", check=False).split()
        moved = _dev_su(dev, f"mkdir -p {KEEP_ROOT} && mv {base} {shlex.quote(kept)} && echo moved", check=False).strip().endswith("moved")
        reason = None if moved else "挪目录没有回执"
    except (subprocess.SubprocessError, OSError, RuntimeError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
    where = kept
    if reason:
        try:
            where = {"kept": kept, "base": base}.get(
                _dev_su(dev, f"if [ -e {kept} ]; then echo kept; elif [ -e {base} ]; then echo base; fi", check=False).strip())
        except (subprocess.SubprocessError, OSError, RuntimeError):
            where = None
    entry = bat["kept_on_device"]
    if where:
        entry.update(path=where, state="已核实", **({"reason": reason} if reason else {}))
        step(f"没核对过的段 {entry.get('segments')} 在设备 {where}" + (" (可以重拉)" if where == kept else f", 没挪成 ({reason})"))
    else:
        entry["reason"] = reason
        step(f"没核对过的段的位置待核实: {base} 或 {kept} ({reason})")


def finish_device(a, dev, out, base, rec, step, fan_path):
    """收尾里碰设备的部分: 关游戏、拉连拍、清段、清 knobs、还原风扇。设备一直没响应就记下来停手, 本地报告照样写完
    (批量采集没核对过的段在哪, 开工时已经落盘在 dump_dirs)。"""
    try:
        dev.shell(f"am force-stop {a.pkg}")
        if rec.get("burst", {}).get("seg"):   # 连拍段在会话结束、游戏关掉之后才拉回
            try:
                burst_pull(a, dev, out, rec["burst"], step)
            except Exception as e:
                rec["burst"]["pull_error"] = f"{type(e).__name__}: {e}"
                step(f"连拍拉回失败: {rec['burst']['pull_error']}")
        if rec.get("batch") or rec.get("burst"):   # 核对过的段已经删了, 剩下的留着并记位置
            pair_cleanup(dev, base, rec.get("batch") or rec["burst"], step)
        else:
            dev.su(f"rm -rf {base}")
        active_knobs = re.findall(r"^\[(debug\.knobs\.[^\]]+)\]: \[.+\]$", dev.shell("getprop"), re.M)
        if active_knobs:
            dev.shell("; ".join(f"setprop {shlex.quote(k)} ''" for k in active_knobs))
        if a.fan and rec["before"].get("fan") in ("0", "1"):
            dev.su(f"echo {rec['before']['fan']} > {fan_path}")
    except (subprocess.SubprocessError, OSError, RuntimeError) as exc:
        rec["cleanup_error"] = f"{type(exc).__name__}: {exc}"
        step(f"收尾时设备没响应, 没做完: {rec['cleanup_error']}")


class Answered:
    """恢复核对用的设备读数: 每条命令后面跟一个设备端的完成标记, 标记里带这条命令的退出码。读回里没有标记 (adb 掉线时
    退出码 1、stdout 为空) 就算设备没响应; 退出码不在这条查询认可的范围里就算没读成 (都抛 RuntimeError), 不当成「什么都
    没有残留」。"""
    MARK = "__hgamey_done__"

    def __init__(self, dev):
        self.dev = dev

    def _ask(self, run, cmd, ok):
        wrapped = f"{cmd}; echo {self.MARK}$?"
        try:
            out = run(wrapped)
        except (RuntimeError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"设备没回话: {cmd} ({exc})") from exc
        head, sep, code = out.rstrip().rpartition(self.MARK)
        if not sep or not code.isdigit():
            raise RuntimeError(f"设备没回话: {cmd}")
        if int(code) not in ok:
            raise RuntimeError(f"设备上 {cmd} 退出码 {code}")
        return head

    def su(self, cmd, ok=(0,)):
        return self._ask(self.dev.su, cmd, ok)

    def shell(self, cmd, ok=(0,)):
        return self._ask(self.dev.shell, cmd, ok)

    def prop(self, name):
        return self.shell(f"getprop {name}").strip()


def restore_check(a, dev, base, rec, fan_path, cancelled):
    """回桌面并核对设备还原了没有, 写 rec["restore"]。读数都要设备回了完成标记才算 (Answered); 设备没响应时没法核对:
    ok=false, 记原因。"""
    if a.human_play:
        rec["human_play"].setdefault("end_reason", "cancelled" if cancelled.is_set() else "error")
    try:
        if not a.human_play:
            _dev_shell(dev, "input keyevent KEYCODE_HOME", check=False)
        if rec["before"]["wakefulness"] != "Awake":
            _dev_shell(dev, "cmd power sleep" if a.human_play else "input keyevent KEYCODE_SLEEP", check=False)
        if not a.human_play or rec["before"]["wakefulness"] != "Awake":
            time.sleep(2)
        chk = Answered(dev)   # 和 ab.layer_absent 查的一样, 但不经 grep -c (没找到时退出码 1, 和 ls 失败分不开)
        libs = chk.su(f"ls -d /data/app/*/{a.pkg}-*/lib/arm64").split()
        has_so = any("libVkLayer_refknobs" in n for d in libs for n in chk.su(f"ls {shlex.quote(d)}").split())
        info = {"so_present": has_so, "debug.vulkan.layers": chk.prop("debug.vulkan.layers")}
        layer_ok = not has_so and info["debug.vulkan.layers"] == ""
        rec["restore"] = {"focus": gi_enter.focus(a.serial)[-160:], "wm_size": chk.shell("wm size").strip(),
                          "layer_removed": layer_ok, "layer_info": info,
                          "knobs_left": re.findall(r"^\[(debug\.knobs\.[^\]]+)\]: \[.+\]$", chk.shell("getprop"), re.M),
                          "output_dir_left": chk.su(f"if [ -e {base} ]; then echo {base}; fi").strip(),
                          "kept_on_device": (rec.get("batch") or rec.get("burst") or {}).get("kept_on_device"),
                          "game_running": bool(chk.shell(f"pidof {a.pkg}", ok=(0, 1)).strip())}
        if a.fan:
            rec["restore"]["fan"] = chk.su(f"cat {fan_path} 2>/dev/null").strip()
        rec["restore"]["ok"] = bool(layer_ok and not rec["restore"]["knobs_left"] and not rec["restore"]["output_dir_left"]
                                    and "Override" not in rec["restore"]["wm_size"] and not rec["restore"]["game_running"]
                                    and (rec["restore"]["kept_on_device"] or {}).get("state") != "待核实")
        if a.human_play:
            after = re.search(r"mWakefulness=(\w+)", chk.shell("dumpsys power"))
            rec["restore"]["wakefulness"] = after.group(1) if after else None
            rec["restore"]["ok"] &= (bool(after) and (after.group(1) == "Awake") == (rec["before"]["wakefulness"] == "Awake")
                                     and (not a.fan or rec["restore"]["fan"] == rec["before"]["fan"]))
    except (subprocess.SubprocessError, OSError, RuntimeError) as exc:
        rec["restore"] = {**rec.get("restore", {}), "ok": False, "error": f"{type(exc).__name__}: {exc}",
                          "kept_on_device": (rec.get("batch") or rec.get("burst") or {}).get("kept_on_device")}


def pull_tar(serial, seg, members, directory, timeout):
    archive = f"cd {shlex.quote(seg)} && tar -cf - {members}"
    with subprocess.Popen(adb_root.adb_root_argv(serial, "exec-out", archive),
                          stdout=subprocess.PIPE, pass_fds=lock_fds()) as proc:
        try:
            subprocess.run(["tar", "-C", directory, "-xf", "-"], stdin=proc.stdout, check=True, timeout=timeout)
            if proc.wait(timeout=120):
                raise RuntimeError("设备归档失败")
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.kill()


def beauty_frame_means(channels, heights):
    from beauty_batch import EXPECT_BYTES
    optional = {"normal", "material", "dynamic_mask", "right_tonemapped", "right_depth", "right_lit_hdr",
                "right_albedo", "right_normal", "right_material", "right_dynamic_mask"}
    sizes = sorted(channels.get("tonemapped", {}), key=lambda size: size[1])
    if [h for w, h in sizes] != heights:
        raise ValueError(f"成品色档位 {sizes} 与要求 {heights} 不符")
    for channel, bpp in EXPECT_BYTES.items():
        if channel in optional and not channels.get(channel):
            continue
        if set(channels.get(channel, {})) != set(sizes):
            raise ValueError(f"{channel} 档位不齐")
        for (w, h), path in channels[channel].items():
            if os.path.getsize(path) != w * h * bpp:
                raise ValueError(f"{os.path.basename(path)} 字节数不符")
    means = {}
    for (w, h), path in channels["tonemapped"].items():
        with open(path, "rb") as f:
            rgba = f.read()
        total = sum(sum(rgba[c::4]) for c in range(3))
        if not total:
            raise ValueError(f"{os.path.basename(path)} 成品色全黑")
        means[f"{w}x{h}"] = round(total / (3 * w * h), 4)
    return means


def capture_play_segment(a, dev, out, base, label, deadline, cancelled, seen, *, run=None):
    from beauty_batch import group_frames, native_history
    dev_label = run.device_segment_label(label) if run is not None else label
    seg = f"{base}/{dev_label}"
    dest = os.path.join(out, label)
    if run is not None:
        run.mark_device_segment_pending(label, seg, local_dir=dest)
    try:
        dev.shell(f"setprop debug.knobs.framedump_go {dev_label}")
        names = set()
        ls_confirmed = False
        while not cancelled.is_set() and time.monotonic() < deadline:
            names = set(_dev_su(dev, f"ls {seg} 2>/dev/null", check=False).split())
            if "refused.json" in names:
                reason = pull_bytes(a.serial, seg + "/refused.json").decode().strip()
                probe_ok, probed = probe_device_segment_files(lambda c: _dev_su(dev, c, timeout=60), seg)
                if run is not None:
                    if probe_ok and not has_device_capture_files(probed) and not has_device_capture_files(names):
                        run.defer_unwritten_device_segment(label, f"refused: {reason}")
                    else:
                        run.fail_device_segment(label, f"refused with unconfirmed/present capture files: {reason}")
                raise ValueError(f"层拒绝采集：{reason}")
            if {"summary.json", "replay.json"} <= names:
                confirmed = set(list_device_dir(lambda c: _dev_su(dev, c, timeout=60), seg))
                if {"summary.json", "replay.json"} <= confirmed:
                    names = confirmed
                    ls_confirmed = True
                    break
            cancelled.wait(0.25)
        if cancelled.is_set():
            raise InterruptedError("作业取消")
        if not ls_confirmed or not {"replay.json", "summary.json"} <= names:
            if run is not None:
                probe_ok, probed = probe_device_segment_files(lambda c: _dev_su(dev, c, timeout=60), seg)
                if probe_ok and not has_device_capture_files(probed) and not has_device_capture_files(names):
                    run.defer_unwritten_device_segment(label, "timed out empty; awaiting post-stop confirmation")
                else:
                    run.fail_device_segment(
                        label,
                        "cannot confirm device segment is empty (ls probe failed)"
                        if not probe_ok
                        else f"incomplete device segment (ls={sorted(set(probed) | set(names))[:12]})",
                    )
            raise ValueError(f"采集窗口结束，缺少 {sorted({'replay.json', 'summary.json'} - names)}")
        if "index.csv" not in names:
            raise CaptureRunError(f"{label}: confirmed device listing missing index.csv (ls={sorted(names)[:12]})")

        manifest = json.loads(pull_bytes(a.serial, seg + "/replay.json"))
        number = manifest["frame"]
        if type(number) is not int or number < 0 or manifest.get("fence_ok") is not True:
            raise ValueError("重画清单的帧号或 GPU 栅栏无效")
        if number in seen:
            raise ValueError(f"帧号 {number} 重复")
        missing_in_dir = [n for n in (manifest.get("files") or []) if n not in names]
        if missing_in_dir:
            raise CaptureRunError(
                f"{label}: replay.json references files missing from device directory listing: {missing_in_dir[:8]}"
            )
        frame = f"{number:010d}"
        with tempfile.TemporaryDirectory(dir=out) as staging:
            pull_replay_segment(a.serial, seg, frame, staging, timeout=120)
            meta_files = ["replay.json", "summary.json", "index.csv"]
            meta_sha = device_sha256_files(lambda c: dev.su(c, timeout=600), seg, meta_files)
            verify_pulled_files(staging, meta_files, expected_sha256=meta_sha)
            with open(os.path.join(staging, "replay.json"), encoding="utf-8") as f:
                staged_manifest = json.load(f)
            if staged_manifest.get("frame") != number or staged_manifest.get("files") != manifest.get("files"):
                raise CaptureRunError(f"{label}: staged replay.json differs from device manifest")
            raw = sorted(name for name in os.listdir(staging) if name.endswith(".raw"))
            heights = sorted(map(int, a.heights.split(",")))
            if sorted(manifest["files"]) != raw or len(raw) != 4 * len(heights):
                raise ValueError(f"重画清单或文件数异常（拉回 {len(raw)} 个）")
            summary, _ = verify_segment_metadata(
                staging,
                label,
                number,
                dev_label=dev_label,
                require_last_frame=False,
                require_summary_fields=True,
                require_index=True,
                dir_names=names,
                expected_files=raw,
            )
            dev_sha = device_sha256_files(lambda c: dev.su(c, timeout=600), seg, raw)
            _verify_staged_replay_files(staging, manifest, label, expected_sha256=dev_sha)
            means = beauty_frame_means(group_frames(staging).get(frame, {}), heights)
            byte_count = sum(os.path.getsize(os.path.join(staging, name)) for name in raw)
            if run is not None and run.has_frame(number):
                raise CaptureRunError(f"duplicate frame {number} in capture run {run.run_id}")
            os.rename(staging, dest)
        file_digests = None
        if run is not None:
            file_digests = run.record_frame(
                number,
                segment=label,
                replay_path=os.path.join(dest, "replay.json"),
                raw_paths=[os.path.join(dest, name) for name in raw],
                summary_path=os.path.join(dest, "summary.json"),
            )
            run.write_manifest(status="in_progress")
            run.complete_device_segment(label, lambda s=seg: dev.su(f"rm -rf {shlex.quote(s)}"))
        else:
            dev.su(f"rm -rf {shlex.quote(seg)}")
    except BaseException as exc:
        if (
            run is not None
            and label in run._preserved_device_segments
            and "reason" not in run._preserved_device_segments[label]
        ):
            run.fail_device_segment(label, str(exc))
        raise
    seen.add(number)
    return {"frame": number, "device_segment": dev_label, "files": file_digests if file_digests is not None else len(raw),
            "nfiles": len(raw), "bytes": byte_count, "rgb_mean": means,
            "native_history": native_history(manifest)}


def run_burst(a, dev, out, base, step, rec, *, run=None):
    """原神连拍: 一段连续 a.burst 帧, 每帧都按档重画 (beauty 链 + 运动矢量 pass), 读回 a.burst_read 里的通道。
    角色站着不动, 采集期间镜头慢慢水平来回转 (单指慢拖, 不用变速器); --burst-roam 时改成人物一路跑着穿过场景 (burst_roam)。
    整段在手机上写完; 灰层会话结束、游戏关掉之后再
    打包拉回 (burst_pull, 拉回的时长不占会话的 3600 秒上限), 设备还原之后逐帧核对字节数、写连拍清单 (burst_finish)。"""
    bur = {"planned": a.burst, "heights": a.heights, "read": a.burst_read, "pan_frac": a.burst_pan, "pan_s": a.burst_pan_s,
           "pan_lead_s": a.burst_pan_lead, "nav_seed": a.nav_seed, "roam_far": a.roam_far}
    rec["burst"] = bur
    if a.burst_at:   # 进世界后先站着等到这一刻再开拍 (游戏里约现实 1 分钟 = 1 小时: 7–8 分钟日落, 10 分钟起夜里)
        step(f"站着等到进世界后第 {a.burst_at:g} 秒再开拍")
        time.sleep(max(0.0, a.burst_at - (time.monotonic() - a.entered_at)))
        bur["at_s"] = round(time.monotonic() - a.entered_at, 1)
        # 站这么久会被附近的怪打倒 (12-11 171e76217fd5 等到第 1200 秒时已在复苏页, 1200 帧拍的全是复苏页)
        shot = gi_enter.raw_shot(a.serial)
        if shot and revive_page(shot):
            bur["revived"] = bool(a.revive) and revive(a.serial, step, "开拍前")[0]
            if not bur["revived"]:
                save_shot(shot, os.path.join(out, "stopped_burst.png"))
                step(f"开拍前在复苏页{'' if a.revive else ' (没开 --revive)'}, 截图 stopped_burst.png, 不采连拍")
                return 1
    battery = ab.batt_temp_c(dev)
    if battery is None or battery > a.max_battery_c:
        step(f"电池 {battery} °C，超过 {a.max_battery_c:g} °C，等降温 (最多 {BATCH_COOL_S} 秒)")
        battery = ab.wait_batt_temp(dev, a.max_battery_c, rising=False, max_s=BATCH_COOL_S)
    bur["battery_c_before"] = battery
    if battery is None or battery > a.max_battery_c:
        step(f"电池 {battery} °C，不采连拍")
        return 1
    if a.nav_seed:   # 换个机位 (每局都从同一个出生点开始)
        navigate_varied(a.serial, LAND, random.Random(a.nav_seed), a.nav_run_prob)
        time.sleep(1.5)
    if a.burst_pre_run:   # 开拍前先往一个方向跑一段 (例: 180° 背对镜头跑开, 从水边跑到离水远的沙地, 镜头仍朝海)
        with Mover(a.serial, "run", LAND, a.burst_pre_angle):
            time.sleep(a.burst_pre_run)
        time.sleep(1.0)
        bur["pre_run"] = {"s": a.burst_pre_run, "angle": a.burst_pre_angle}
    pid = _dev_shell(dev, f"pidof {a.pkg}", ok=(0, 1)).strip()
    label = run.device_segment_label("burst") if run is not None else "burst"
    seg = f"{base}/{label}"
    bur["device_segment"] = label
    bur["data_free_before"] = burst_sample(dev, seg, pid)["data_free"]
    w_, h_ = LAND
    cx, cy = int(sum(CAM_X) / 2 * w_), int(sum(CAM_Y) / 2 * h_)
    stop_pan = threading.Event()

    def pan_loop():   # 一次拖 a.burst_pan 屏宽、用 a.burst_pan_s 秒, 来回拖到采完
        x, way, dist = cx, 1, int(a.burst_pan * w_)
        while not stop_pan.is_set():
            subprocess.run(["adb", "-s", a.serial, "shell", f"input swipe {x} {cy} {x + way * dist} {cy} {int(a.burst_pan_s * 1000)}"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, pass_fds=lock_fds(), timeout=a.burst_pan_s + 30)
            x, way = x + way * dist, -way
            bur["pans"] = bur.get("pans", 0) + 1

    def roam_loop():
        burst_roam(a, dev, bur, stop_pan, label, out)

    def combat_loop():
        burst_combat(a, dev, bur, stop_pan, label, out)

    def climb_loop():
        burst_climb(a, dev, bur, stop_pan, label, out)

    if (a.burst_roam or a.burst_combat) and drop_off_wall(a.serial, LAND):   # 开拍前在爬墙就先落下 (12-08 试跑 58feaa6913e0 整段贴在墙上)
        bur["dropped_before"] = True
        time.sleep(1.0)

    pan_target = climb_loop if a.burst_climb else (combat_loop if a.burst_combat else (roam_loop if a.burst_roam else pan_loop))
    pan_join_s = max(a.burst_pan_s + 30, MOVER_CMD_TIMEOUT_S + MOVER_UP_TIMEOUT_S + 10) if a.burst_climb else a.burst_pan_s + 30
    pan = threading.Thread(target=pan_target, daemon=True)
    pan.start()
    stop_pan.wait(a.burst_pan_lead)   # 镜头先转起来 / 人先跑起来 (adb 起手有延迟), 连拍里每一帧都在动
    if bur.get("input_error"):
        stop_pan.set()
        pan.join(timeout=pan_join_s)
        if pan.is_alive() and a.burst_climb:
            bur.setdefault("input_error", f"连拍输入线程停止超时 ({pan_join_s:g}s)")
        step(f"连拍输入启动失败，未开拍: {bur['input_error']}")
        return 1
    rec["_preserve_device_files"] = True
    if run is not None:
        run.mark_device_segment_pending("burst", seg, local_dir=os.path.join(out, "burst"))
    dev.shell(f"setprop debug.knobs.framedump_go {label}")
    started = time.monotonic()
    names, samples = [], []
    while time.monotonic() - started < max(120, 4 * a.burst):
        sample = burst_sample(dev, seg, pid)
        sample["t"] = round(time.monotonic() - started, 1)
        samples.append(sample)
        names = sample.pop("done")
        if "summary.json" in names or "refused.json" in names:
            break
        if bur.get("input_error") and "stopped_input_error" not in bur:
            dev.shell(f"setprop debug.knobs.framedump_stop {label}")
            bur["stopped_input_error"] = True
            step(f"连拍输入异常，提前收尾: {bur['input_error']}")
        if "stopped_hot_c" not in bur and (sample.get("battery_c") or 0) >= a.max_battery_c:
            # 电池到了上限: 层在下一帧收尾 (已采的帧照常写完、拉回), 这一局算没采满
            dev.shell(f"setprop debug.knobs.framedump_stop {label}")
            bur["stopped_hot_c"] = sample["battery_c"]
            step(f"电池 {sample['battery_c']} °C 到了上限 {a.max_battery_c:g} °C，连拍提前收尾")
        time.sleep(0.5)
    bur["seconds"] = round(time.monotonic() - started, 1)
    stop_pan.set()
    pan.join(timeout=pan_join_s)
    if pan.is_alive() and a.burst_climb:
        bur.setdefault("input_error", f"连拍输入线程停止超时 ({pan_join_s:g}s)")
    bur["samples"] = samples
    if bur.get("stopped_dead"):
        step("连拍中人物死了 (复苏页), 截图 stopped_burst.png, 层已提前收尾")
    if "refused.json" in names:
        if run is not None:
            probe_ok, probed = probe_device_segment_files(lambda c: _dev_su(dev, c, timeout=60), seg)
            if probe_ok and not has_device_capture_files(probed) and not has_device_capture_files(names):
                rec["_preserve_device_files"] = False
                run.defer_unwritten_device_segment("burst", "burst refused; awaiting post-stop confirmation")
            else:
                run.fail_device_segment("burst", "burst refused with unconfirmed/present capture files")
        elif not has_device_capture_files(names):
            rec["_preserve_device_files"] = False
        bur["refused"] = pull_bytes(a.serial, f"{seg}/refused.json").decode("utf-8", "replace")
        step(f"层拒绝连拍: {bur['refused']}")
        return 1
    if "summary.json" in names:
        bur["summary"] = json.loads(pull_bytes(a.serial, f"{seg}/summary.json"))
    if bur.get("input_error"):
        step(f"连拍因输入异常失败: {bur['input_error']}")
        return 1
    if "summary.json" not in names:
        step(f"连拍 {bur['seconds']} 秒内没收尾")
        return 1
    bur["pid_changed"] = _dev_shell(dev, f"pidof {a.pkg}", ok=(0, 1)).strip() != pid
    bur["data_free_after"] = burst_sample(dev, seg, pid)["data_free"]
    bur["seg"] = seg
    step(f"连拍采完: {bur['summary'].get('captured')}/{a.burst} 帧, {bur['seconds']} 秒, "
         f"写了 {bur['summary'].get('replay_bytes_written', 0) / 1e9:.2f} GB, err={bur['summary'].get('err')!r}; 收尾后拉回")
    return 0


def burst_roam(a, dev, bur, stop, label, out):
    """--burst-roam: 连拍期间人物一路跑着穿过场景, 只用摇杆不拖镜头: 每程按住摇杆往一个随机方向 (相对镜头左右 100° 以内)
    跑 3–5 s, 游戏的跟随镜头自己慢慢转过去; 三成的程末跳一下。快速拖镜头时游戏的后处理链会变 (连拍第一帧就认不出
    tonemap, 12-08 试跑 8c899da82fa9), 所以连拍里不拖镜头。开拍前截一次图, 在爬墙就先落下。
    --burst-roam-look N: 每 N 程跑完截一次图, 在爬墙就点「落下」、下一程往回跑, 是复苏页就让层提前收尾 (不点);
    截图时游戏卡约 1 s (d5e0914ef2b3 每程都截, 62 处约 1 s 的帧间隔)。N = 0 不截图, 连拍不卡: 每程 2–4 s,
    跑完盲按一下攻击键 (在墙上是「落下」, 在地上是挥一刀), 三成再跳一下; 这时死了不会发现。
    --roam-far: 每程只偏 ±30°, 一路大致朝一个方向跑远; 两成的程大转弯 (90–150°), 免得一直顶着同一面崖壁。"""
    w_, h_ = LAND
    rng = random.Random(a.nav_seed)
    roam = bur["roam"] = {"legs": 0, "run_s": 0.0, "jumps": 0, "drops": 0}
    tap = lambda xy: subprocess.run(["adb", "-s", a.serial, "shell", f"input tap {int(xy[0] * w_)} {int(xy[1] * h_)}"],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, pass_fds=lock_fds())
    back = False
    while not stop.is_set():
        seconds = rng.uniform(3, 5) if a.burst_roam_look else rng.uniform(2, 4)
        turn = (rng.uniform(-30, 30) if rng.random() < 0.8 else rng.choice((-1, 1)) * rng.uniform(90, 150)) if a.roam_far else \
            rng.uniform(-100, 100)
        with Mover(a.serial, "run", LAND, 180.0 if back else turn):
            stop.wait(seconds)
        back = False
        roam["legs"] += 1
        roam["run_s"] = round(roam["run_s"] + seconds, 1)
        if stop.is_set():
            return
        if not a.burst_roam_look:
            # 不截图 (连拍不卡): 每程跑完盲按一下攻击键——在墙上就是「落下」, 在地上就是挥一刀; 三成再跳一下
            tap(ATTACK)
            roam["attacks"] = roam.get("attacks", 0) + 1
            stop.wait(0.4)
            if rng.random() < 0.3:
                tap(JUMP)
                roam["jumps"] += 1
                stop.wait(0.8)
            continue
        # 每 --burst-roam-look 程跑完截一次图 (截图时游戏卡约 1 s, 12-08 d5e0914ef2b3 每程都截, 62 处约 1 s 的帧间隔)
        shot = gi_enter.raw_shot(a.serial) if a.burst_roam_look and roam["legs"] % a.burst_roam_look == 0 else None
        if shot and revive_page(shot):
            dev.shell(f"setprop debug.knobs.framedump_stop {label}")
            bur["stopped_dead"] = roam["legs"]
            save_shot(shot, os.path.join(out, "stopped_burst.png"))
            return
        if shot and climbing(shot) and lenient_in_world(a.serial)[0]:
            tap(ATTACK)
            roam["drops"] += 1
            stop.wait(1.5)
            back = True   # 下一程背对墙跑
            continue
        if rng.random() < 0.3:
            tap(JUMP)
            roam["jumps"] += 1
            stop.wait(1.0)


def burst_combat(a, dev, bur, stop, label, out):
    """--burst-combat: 连拍期间留在营地内持续战斗，不截屏不卡顿。
    每轮先短距贴近/侧移 (0.6–0.9 s，相对镜头 ±40° 以内，避免跑出怪堆)，连按 4–5 下普攻触发连段与受击/倒地动画；
    每隔一轮长按元素战技 (E, 1.1 s，风涡/元素扩散特效)，每三轮点元素爆发 (Q) 与冲刺闪避。"""
    w_, h_ = LAND
    rng = random.Random(a.nav_seed or 42)
    cbt = bur["combat"] = {"cycles": 0, "attacks": 0, "skills": 0, "bursts": 0, "dashes": 0, "move_s": 0.0}

    def tap(xy):
        subprocess.run(["adb", "-s", a.serial, "shell", f"input tap {int(xy[0] * w_)} {int(xy[1] * h_)}"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, pass_fds=lock_fds())

    def hold(xy, ms):
        x, y = int(xy[0] * w_), int(xy[1] * h_)
        subprocess.run(["adb", "-s", a.serial, "shell", f"input swipe {x} {y} {x} {y} {int(ms)}"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, pass_fds=lock_fds())

    while not stop.is_set():
        cbt["cycles"] += 1
        # 1. 短距贴近敌人（保持在怪堆内，不跑远）
        move_s = rng.uniform(0.55, 0.85)
        angle = 0.0 if cbt["cycles"] == 1 else rng.uniform(-40.0, 40.0)
        with Mover(a.serial, "run", LAND, angle):
            stop.wait(move_s)
        cbt["move_s"] = round(cbt["move_s"] + move_s, 1)
        if stop.is_set():
            return
        # 2. 普攻连段（4–5 刀）
        for _ in range(rng.randint(4, 5)):
            if stop.is_set():
                return
            tap(ATTACK)
            cbt["attacks"] += 1
            stop.wait(0.32)
        if stop.is_set():
            return
        # 3. 隔轮长按元素战技 (E) 放出明显元素漩涡/扩散特效
        if cbt["cycles"] % 2 == 1:
            hold(SKILL, 1100)
            cbt["skills"] += 1
            stop.wait(0.45)
        if stop.is_set():
            return
        # 4. 每 3 轮尝试元素爆发 (Q) + 冲刺闪避
        if cbt["cycles"] % 3 == 0:
            tap(BURST)
            cbt["bursts"] += 1
            stop.wait(0.35)
            if stop.is_set():
                return
            tap(DASH)
            cbt["dashes"] += 1
            stop.wait(0.35)


def burst_climb(a, dev, bur, stop, label, out):
    """--burst-climb: 连拍期间在城墙/悬崖上持续攀爬并叠加垂直与多轴快速甩镜，不截屏不卡顿。
    两轮一个节拍：奇数轮向上攀爬 + 攀爬跳跃 + 斜向上/斜向下快速双轴甩镜（悬停甩镜不耗体力）；
    偶数轮短爬 + 竖直俯仰甩镜 + 点落下安全回落地台回满体力（期间继续双轴甩镜）再贴墙复爬，避免耗尽体力摔落。"""
    w_, h_ = LAND
    rng = random.Random(a.nav_seed or 73)
    x_min, x_max = int(CAM_X[0] * w_), int(CAM_X[1] * w_)
    y_min, y_max = int(CLIMB_Y[0] * h_), int(CLIMB_Y[1] * h_)
    cx, cy = (x_min + x_max) // 2, (y_min + y_max) // 2
    sweep_ms = int(round(a.burst_pan_s * 1000))
    dx_mag = int(round(abs(a.burst_pan) * w_))
    dy_mag = int(round(abs(a.burst_pitch) * h_))
    clb = bur["climb"] = {
        "cycles": 0, "climb_up_s": 0.0, "jumps": 0, "sweeps": 0, "drops": 0,
        "pan_frac": a.burst_pan, "pitch_frac": a.burst_pitch, "sweep_s": a.burst_pan_s,
        "dx_px": dx_mag, "dy_px": dy_mag, "sweep_ms": sweep_ms,
    }

    def record_error(msg):
        bur.setdefault("input_error", msg)
        stop.set()

    def span_endpoints(center, lo_bound, hi_bound, mag, sign):
        start = max(lo_bound, min(hi_bound - mag, center - mag // 2))
        end = start + mag
        return (start, end) if sign >= 0 else (end, start)

    def run_adb(shell_cmd, timeout_s):
        try:
            res = subprocess.run(
                ["adb", "-s", a.serial, "shell", shell_cmd],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=timeout_s, pass_fds=lock_fds(),
            )
        except (subprocess.SubprocessError, OSError) as exc:
            record_error(f"adb `{shell_cmd}` 异常: {type(exc).__name__}: {exc}")
            return False
        if res.returncode != 0:
            record_error(f"adb `{shell_cmd}` 退出码 {res.returncode}")
            return False
        return True

    def tap(xy):
        return run_adb(f"input tap {int(xy[0] * w_)} {int(xy[1] * h_)}", 30)

    def sweep(sx_sign, sy_sign):
        if stop.is_set():
            return False
        x0, x1 = span_endpoints(cx, x_min, x_max, dx_mag, sx_sign)
        y0, y1 = span_endpoints(cy, y_min, y_max, dy_mag, sy_sign)
        if not run_adb(f"input swipe {x0} {y0} {x1} {y1} {sweep_ms}", a.burst_pan_s + 30):
            return False
        clb["sweeps"] += 1
        return True

    def climb_move(seconds, angle):
        mv = Mover(a.serial, "run", LAND, angle, on_error=record_error)
        with mv:
            stop.wait(seconds)
        if getattr(mv, "error", None) or bur.get("input_error"):
            record_error(getattr(mv, "error", None) or bur["input_error"])
            return False
        clb["climb_up_s"] = round(clb["climb_up_s"] + seconds, 1)
        return True

    yaw_dir = 1
    try:
        while not stop.is_set():
            clb["cycles"] += 1
            # 1. 向上/斜上攀爬产生真实垂直位移 (+Y)
            up_s = rng.uniform(1.5, 2.0) if clb["cycles"] % 2 == 1 else rng.uniform(1.1, 1.5)
            ang = rng.uniform(-16.0, 16.0)
            if not climb_move(up_s, ang) or stop.is_set():
                return
            # 奇数轮补一次攀爬跳跃，放大垂直瞬时位移
            if clb["cycles"] % 2 == 1:
                if not tap(JUMP):
                    return
                clb["jumps"] += 1
                stop.wait(0.45)
                if stop.is_set():
                    return
            # 2. 悬墙斜向上快速多轴甩镜（仰视高墙/天空，0 体力消耗）
            if not sweep(yaw_dir, -1) or stop.is_set():
                return
            # 3. 奇数轮继续斜上攀爬并俯视甩镜；偶数轮落下回满体力并持续双轴甩镜再贴墙
            if clb["cycles"] % 2 == 1:
                diag_s = rng.uniform(1.2, 1.6)
                diag_ang = yaw_dir * rng.uniform(15.0, 28.0)
                if not climb_move(diag_s, diag_ang) or stop.is_set():
                    return
                if not sweep(-yaw_dir, 1):
                    return
            else:
                if not tap(ATTACK):   # 攀爬态右下主按钮为「落下」，安全回落地台回满体力
                    return
                clb["drops"] += 1
                stop.wait(0.65)
                if stop.is_set():
                    return
                if not sweep(-yaw_dir, 1) or stop.is_set():   # 落地回体期间继续俯仰+偏航双轴甩镜，保持逐帧相机运动
                    return
                stop.wait(0.55)
                if stop.is_set():
                    return
                if not climb_move(1.2, 0.0):   # 向前重新贴墙起爬
                    return
            yaw_dir = -yaw_dir
    except Exception as exc:
        record_error(f"burst_climb 异常: {type(exc).__name__}: {exc}")


def burst_pull(a, dev, out, bur, step, *, run=None):
    """灰层会话结束、游戏关掉之后, 把手机上的连拍段打包拉回 out/burst, 和手机上的原件逐个核对 (文件一个不多一个不少、sha256
    相同, 长度随 sha256 一起), 再做逐帧验收 (burst_finish: 字节数、档位和通道、帧号连续、送显时间) 和发布用的索引时钟核对
    (capture_checks: 索引连续, 每帧送显时间和索引一致), 拉回的这些帧都过了就删手机上的 (TEAM.md 合并规则第 3 条)。
    采满、没出错才记 finish_rc=0; 提前收尾 (电池到上限等) 的段帧数不够, finish_rc 是 1, 但拉回的帧核对过照样删。
    哪一步不成就抛异常、不删 (finish_rc 是 1, 采集算失败); 手机上的原件收尾时挪到 KEEP_ROOT, 报告记位置。"""
    bur["finish_rc"] = 1
    local = os.path.join(out, "burst")
    if os.path.exists(local) or os.path.islink(local):
        raise CaptureRunError(f"burst segment directory already exists: {local}")
    started = time.monotonic()
    if run is not None:
        bur["device_files"] = list_device_dir(lambda c: _dev_su(dev, c, timeout=120), bur["seg"])
    written = bur["summary"].get("replay_bytes_written") or 0
    with tempfile.TemporaryDirectory(prefix=".stage_burst_", dir=out) as stage:
        pull_tar(a.serial, bur["seg"], ".", stage, max(3600, written / 5e6))
        if run is not None:
            run.assert_owned()
        if os.path.exists(local) or os.path.islink(local):
            raise CaptureRunError(f"burst segment directory already exists: {local}")
        os.rename(stage, local)
    if run is not None:
        # CaptureRun 托管路径: 外层在收尾中调用 burst_finish(..., run=run, dev=dev) 逐文件核对 sha256 与时钟后再删段
        bur["pull_s"] = round(time.monotonic() - started, 1)
        bur["pull_bytes"] = sum(os.path.getsize(os.path.join(local, f)) for f in os.listdir(local))
        step(f"连拍拉回: {bur['pull_bytes'] / 1e9:.2f} GB, {bur['pull_s']} 秒")
        return
    device = segment_sums(a.serial, bur["seg"], timeout=max(600, written / 5e7))
    pulled = {os.path.relpath(os.path.join(d, n), local) for d, _, names in os.walk(local) for n in names}
    if pulled != set(device) or file_sums(local, device) != device:
        missing, extra = sorted(set(device) - pulled), sorted(pulled - set(device))
        raise RuntimeError(f"拉回的和手机上的对不上: 少 {missing[:5]} 多 {extra[:5]} 或 sha256 不同")
    bur["pull_s"] = round(time.monotonic() - started, 1)
    bur["pull_bytes"] = sum(os.path.getsize(os.path.join(local, n)) for n in device)
    bur["pull_verified_files"] = len(device)
    rc = burst_finish(a, out, bur, step)   # 没采满也是 1; 拉回的帧有没有问题看 problems
    try:
        with open(os.path.join(local, "burst_manifest.json")) as f:
            frames = json.load(f)["frames"]
        _, times = burst_times(Path(out), dict.fromkeys(e["frame"] for e in frames), len(frames))
        late = [e["frame"] for e in frames if times_differ(times, e["frame"], e)]
        if late:
            raise ValueError(f"送显时间和索引对不上的帧 {late[:5]}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        bur["problems"] = [*bur.get("problems", []), f"索引时钟: {exc}"][:20]
    if bur["problems"]:
        raise RuntimeError(f"连拍验收没过, 手机上的原件留着: {bur['problems'][:3]}")
    bur["finish_rc"] = rc
    dev.su(f"rm -rf {bur['seg']}")
    step(f"连拍拉回: {bur['pull_bytes'] / 1e9:.2f} GB, {len(device)} 个文件和手机上的核对过, {bur['pull_s']} 秒")


GENSHIN_PKG = "com.miHoYo.Yuanshen"
MOTION_BLUR_ENTRY_TYPE = 11
MOTION_BLUR_HALFRES_FORMATS = (122, 9)  # B10G11R11_UFLOAT + R8_UNORM half-res motion blur buffers


def parse_genshin_motion_blur_pref(xml_text):
    """核对原神 playerprefs.xml 的动态模糊设置（fail-closed）：要求 globalPerfData.saveItems 中 entryType=11 且 index==0（关闭）。
    返回 (ok, info_dict, error_reason)。"""
    if not isinstance(xml_text, str) or not xml_text.strip():
        return False, {}, "playerprefs.xml 为空或不可读，无法确认动态模糊已关闭"
    m = re.search(r'name="GENERAL_DATA"[^>]*>([^<]*)<', xml_text)
    if not m:
        return False, {}, "playerprefs.xml 缺少 GENERAL_DATA，无法确认动态模糊已关闭"
    try:
        gd = json.loads(urllib.parse.unquote(m.group(1)))
    except ValueError as exc:
        return False, {}, f"playerprefs.xml GENERAL_DATA 解析失败: {exc}"
    if not isinstance(gd, dict):
        return False, {}, "playerprefs.xml GENERAL_DATA 非对象，无法确认动态模糊已关闭"
    custom_grade = None
    if isinstance(gd.get("graphicsData"), str):
        try:
            g = json.loads(gd["graphicsData"])
            for item in g.get("customVolatileGrades", []):
                if isinstance(item, dict) and item.get("key") == MOTION_BLUR_ENTRY_TYPE:
                    custom_grade = int(item["value"])
                    break
        except (ValueError, TypeError, KeyError):
            pass
    gp_raw = gd.get("globalPerfData")
    if not isinstance(gp_raw, str):
        return False, {"custom_grade": custom_grade}, "playerprefs.xml 缺少 globalPerfData，无法确认动态模糊已关闭"
    try:
        gp = json.loads(gp_raw)
    except ValueError as exc:
        return False, {"custom_grade": custom_grade}, f"playerprefs.xml globalPerfData 解析失败: {exc}"
    items = gp.get("saveItems") if isinstance(gp, dict) else None
    if not isinstance(items, list):
        return False, {"custom_grade": custom_grade}, "playerprefs.xml globalPerfData 缺少 saveItems"
    mb_item = next(
        (x for x in items if isinstance(x, dict) and x.get("entryType") == MOTION_BLUR_ENTRY_TYPE and "index" in x),
        None,
    )
    if mb_item is None:
        return False, {"custom_grade": custom_grade}, (
            f"playerprefs.xml 未记录动态模糊项 (entryType={MOTION_BLUR_ENTRY_TYPE})，fail-closed 拒绝采集"
        )
    try:
        idx = int(mb_item["index"])
    except (ValueError, TypeError):
        return False, {"custom_grade": custom_grade}, f"动态模糊项 index 非法: {mb_item.get('index')!r}"
    info = {"entry_type": MOTION_BLUR_ENTRY_TYPE, "index": idx, "custom_grade": custom_grade}
    if idx != 0:
        return False, info, (
            f"原神动态模糊未关闭 (entryType={MOTION_BLUR_ENTRY_TYPE} index={idx}, custom_grade={custom_grade}，期望 index=0=关闭)"
        )
    return True, info, None


def check_genshin_motion_blur_prefs(dev, pkg):
    """采集前在设备上读取原神 playerprefs.xml 并校验动态模糊已关闭（fail-closed）。"""
    prefs_path = f"/data/data/{pkg}/shared_prefs/{pkg}.v2.playerprefs.xml"
    try:
        xml_text = _dev_su(dev, f"cat {shlex.quote(prefs_path)}", check=True)
    except Exception as exc:
        return False, {}, f"读取 {prefs_path} 失败: {exc}"
    return parse_genshin_motion_blur_pref(xml_text)


def tonemap_motion_blur_problem(manifest):
    """采后核对单帧 replay.json：tonemap 采样读取不得包含原生半分辨率动态模糊绑定（1070x484 或原生半分辨率 B10G11R11/R8）。
    缺失 reads/tonemap 时 fail-closed 返回错误串，通过返回 None。"""
    if not isinstance(manifest, dict):
        return "replay.json 非对象，无法核对 tonemap 动态模糊绑定"
    reads = manifest.get("reads")
    if not isinstance(reads, list) or not reads:
        return "replay.json 缺少 reads，无法确认 tonemap 不含半分辨率动态模糊绑定"
    passes = manifest.get("passes") if isinstance(manifest.get("passes"), dict) else {}
    tone_atts = passes.get("tonemap") if isinstance(passes.get("tonemap"), list) else []
    nw = nh = 0
    if tone_atts and isinstance(tone_atts[0], dict):
        try:
            nw, nh = int(tone_atts[0].get("w") or 0), int(tone_atts[0].get("h") or 0)
        except (ValueError, TypeError):
            nw = nh = 0
    post_info = passes.get("post") if isinstance(passes.get("post"), dict) else {}
    post_ops = post_info.get("ops") if isinstance(post_info.get("ops"), list) else []
    half_suffix = f":{nw // 2}x{nh // 2}" if nw >= 4 and nh >= 4 else ""
    half_post_ops = sum(
        1 for op in post_ops
        if isinstance(op, str) and (op.endswith(":1070x484") or (half_suffix and op.endswith(half_suffix)))
    )
    # 实机验证：开启游戏内动态模糊时 passes.post.ops 含 ≥4 个半分辨率后处理 pass（含定向模糊 pass），
    # 而关闭动态模糊时挥剑瞬态后效仅含 2 个半分辨率 op（无定向模糊，画面清晰）。缺失 post.ops 时按 fail-closed 拦截。
    is_transient_2op_vfx = bool(post_ops) and half_post_ops <= 2
    saw_tonemap = False
    for tier_entry in reads:
        if not isinstance(tier_entry, dict):
            continue
        tm_draws = tier_entry.get("tonemap")
        if not isinstance(tm_draws, list) or not tm_draws:
            continue
        saw_tonemap = True
        for draw in tm_draws:
            if not isinstance(draw, dict):
                continue
            for r in draw.get("reads") or []:
                if not isinstance(r, dict):
                    continue
                try:
                    w, h = int(r.get("w") or 0), int(r.get("h") or 0)
                    fmt = int(r.get("fmt") or 0)
                except (ValueError, TypeError):
                    continue
                kind = str(r.get("kind") or "")
                is_1070x484 = (w == 1070 and h == 484 and kind != "tier" and fmt in MOTION_BLUR_HALFRES_FORMATS)
                is_half_mb = (
                    nw >= 4 and nh >= 4 and w == nw // 2 and h == nh // 2
                    and kind != "tier" and fmt in MOTION_BLUR_HALFRES_FORMATS
                )
                if (is_1070x484 or is_half_mb) and not is_transient_2op_vfx:
                    return (
                        f"tonemap 含半分辨率动态模糊绑定 (binding={r.get('binding')} {w}x{h} fmt={fmt} kind={kind})"
                    )
    if not saw_tonemap:
        return "replay.json 的 reads 缺少 tonemap 采样记录，无法确认无动态模糊绑定"
    return None


def _motion_blur_gate_enabled(a):
    """原神正式 beauty(full) 非探针采集默认启用动态模糊硬闸（仅显式 --allow-motion-blur 可跳过）。"""
    return (
        getattr(a, "pkg", None) == GENSHIN_PKG
        and bool(getattr(a, "beauty", False))
        and not bool(getattr(a, "probe", False))
        and getattr(a, "beauty_stage", "full") == "full"
        and not bool(getattr(a, "allow_motion_blur", False))
    )


def native_checks(local, manifest, files):
    """连拍里游戏渲染尺寸那一档的对照 (有就比): tone-check 帧里我们的成品 (t) 和游戏的成品 (T) sha 相同;
    界面画成送显尺寸的那一张 (u) 和同一帧的送显原图 (framedump_burst_present=1 时有) 逐字节相同。"""
    out = {}
    game = next((n for n in files if "_replay_T_a0_" in n), None)
    if game and (manifest.get("passes") or {}).get("tone_check"):
        ours = files.get(game.replace("_replay_T_a0_", "_replay_t_a0_"))
        out["tone_identical"] = bool(ours) and ours["sha256"] == files[game]["sha256"]
    present = os.path.join(local, f"f{manifest['frame']:010d}.raw")
    if os.path.exists(present):
        size = os.path.getsize(present)
        ui = next((n for n in files if "_replay_u_a0_" in n and files[n]["bytes"] == size), None)
        if ui:
            with open(present, "rb") as f, open(os.path.join(local, ui), "rb") as g:
                out["ui_present_identical"] = f.read() == g.read()
    return out


def burst_finish(a, out, bur, step, *, run=None, dev=None):
    """拉回的连拍段: 逐帧核对文件数、字节数与设备 sha256, 写连拍清单 burst_manifest.json: 每帧的文件 (sha256)、present 时间、
    native_history（非段首帧出现 native_history 一律 fail-closed 记入 problems，除非显式 --allow-native-history）。"""
    from beauty_batch import native_history, unreplayed_draws
    local = os.path.join(out, "burst")
    summary = bur["summary"]
    started = time.monotonic()
    frames, problems = [], []
    mb_binding_frames = []
    recorded_specs = []
    manifest_docs = []
    all_raw_names = []
    meta_names = []
    heights = sorted(int(h) for h in str(a.heights).split(",") if h.strip())   # 每帧要有的档位和通道 (层按 --burst-read 读回)
    channels = None
    try:
        eff_props = {"debug.knobs.framedump_beauty_read": a.burst_read}
        for item in getattr(a, "knob", []) or []:
            if "=" in item:
                k, v = item.split("=", 1)
                bare = k[len("debug.knobs."):] if k.startswith("debug.knobs.") else k
                eff_props[f"debug.knobs.{bare}"] = v
        channels = set(beauty_channels(eff_props))
    except ValueError as exc:
        problems.append(str(exc))
    for path in sorted(glob.glob(os.path.join(local, "f*.replay.json"))):
        meta_names.append(os.path.basename(path))
        with open(path) as f:
            manifest = json.loads(f.readline())
        manifest_docs.append((path, manifest))
        for name in manifest.get("files", []):
            if isinstance(name, str) and name and os.path.basename(name) == name and name not in (".", ".."):
                all_raw_names.append(name)
    for req_meta in ("summary.json", "index.csv"):
        meta_names.append(req_meta)
    pulled_files = sorted(
        os.path.relpath(os.path.join(d, n), local)
        for d, _, names in os.walk(local)
        for n in names
        if n != "burst_manifest.json"
    )
    dev_files = None
    if bur.get("device_files") is not None:
        dev_files = set(bur["device_files"])
        pulled_set = set(pulled_files)
        if pulled_set != dev_files:
            missing_f = sorted(dev_files - pulled_set)
            extra_f = sorted(pulled_set - dev_files)
            problems.append(
                f"拉回文件集与设备目录不一致: 少 {missing_f[:5]} 多 {extra_f[:5]}"
            )
        for req_meta in ("summary.json", "index.csv"):
            if req_meta not in dev_files:
                problems.append(f"设备目录列表缺失 {req_meta}")
        dev_replay_jsons = sorted(n for n in dev_files if re.fullmatch(r"f\d+\.replay\.json", n))
        local_replay_jsons = sorted(os.path.basename(p) for p, _ in manifest_docs)
        if dev_replay_jsons != local_replay_jsons:
            problems.append(
                f"设备目录清单与拉回清单不一致: device={len(dev_replay_jsons)} local={len(local_replay_jsons)}"
            )
        missing_in_dev_ls = [n for n in all_raw_names if n not in dev_files]
        if missing_in_dev_ls:
            problems.append(f"设备目录列表缺失读回文件: {missing_in_dev_ls[:8]}")
    dev_sha = None
    extra_device_names = sorted(dev_files - set(meta_names) - set(all_raw_names)) if dev_files is not None else []
    if dev is not None and bur.get("seg") and (all_raw_names or meta_names or extra_device_names):
        try:
            all_verify_names = list(dict.fromkeys(meta_names + all_raw_names + extra_device_names))
            dev_sha = device_sha256_files(
                lambda c: dev.su(c, timeout=1800),
                bur["seg"],
                all_verify_names,
            )
            bur["pull_verified_files"] = len(dev_sha)
            for fname in dict.fromkeys(meta_names + extra_device_names):
                fp = os.path.join(local, fname)
                if os.path.islink(fp) or not os.path.isfile(fp):
                    problems.append(f"{fname} 缺失或为符号链接")
                elif dev_sha.get(fname) != ab_sha256(fp):
                    problems.append(f"{fname} sha256 不一致 (device={dev_sha.get(fname)}, local={ab_sha256(fp)})")
        except Exception as exc:
            problems.append(f"device sha256sum failed: {exc}")
    for path, manifest in manifest_docs:
        entry = {"frame": manifest["frame"], "present_ns": manifest.get("present_ns"), "interval_ns": manifest.get("interval_ns"),
                 "fence_ok": manifest.get("fence_ok"), "err": manifest.get("err"), "files": {},
                 "native_history": native_history(manifest), "unreplayed": unreplayed_draws(manifest)}
        raw_listed = manifest.get("files")
        if not isinstance(raw_listed, list):
            problems.append(f"f{entry['frame']}: manifest files 不是列表")
            raw_listed = []
        else:
            seen_listed = set()
            for name in raw_listed:
                if isinstance(name, str) and name in seen_listed:
                    problems.append(f"f{entry['frame']}: 清单重复列出 {name}")
                elif isinstance(name, str):
                    seen_listed.add(name)
        for name in raw_listed:
            if not isinstance(name, str) or not name or os.path.basename(name) != name or name in (".", ".."):
                problems.append(f"{name!r} 文件名非法")
                continue
            m = re.search(r"_(\d+)x(\d+)\.raw$", name)
            p = os.path.join(local, name)
            size = os.path.getsize(p) if (not os.path.islink(p) and os.path.isfile(p)) else -1
            if not m or size != int(m.group(1)) * int(m.group(2)) * 4:
                problems.append(f"{name} 字节数 {size}")
                continue
            digest = ab_sha256(p)
            if dev_sha is not None and dev_sha.get(name) != digest:
                problems.append(f"{name} sha256 不一致 (device={dev_sha.get(name)}, local={digest})")
                continue
            entry["files"][name] = {"bytes": size, "sha256": digest}
        entry.update(native_checks(local, manifest, entry["files"]))
        if channels is not None:
            missing = frame_channels(raw_listed, manifest["frame"], heights, channels)
            if missing:
                problems.append(f"f{entry['frame']}: {missing}")
        if _motion_blur_gate_enabled(a):
            mb_why = tonemap_motion_blur_problem(manifest)
            if mb_why:
                if mb_why.startswith("tonemap 含半分辨率动态模糊绑定"):
                    mb_binding_frames.append((int(entry["frame"]), mb_why))
                else:
                    problems.append(f"f{entry['frame']}: {mb_why}")
        if not entry["fence_ok"] or entry["err"] or entry["unreplayed"]:
            problems.append(f"f{entry['frame']}: fence_ok={entry['fence_ok']} err={entry['err']} unreplayed={entry['unreplayed']}")
        frames.append(entry)
        recorded_specs.append((path, manifest, entry))
    if _motion_blur_gate_enabled(a) and mb_binding_frames:
        # 实机验证：关动态模糊时挥剑后效偶发 1–2 帧复用 1070x484 fmt=122/9 槽位（仅 2 个半分辨率 op，画面清晰）；
        # 开动态模糊时 100% 连续帧命中。因此仅放行长连拍(>3帧)中的短瞬态(连续 <4 帧且占比 ≤ 10%)；
        # 短连拍(≤3帧)、连续 ≥4 帧或占比 >10% 一律 fail-closed 拦截。
        mb_nums = sorted(f for f, _ in mb_binding_frames)
        max_run = cur_run = 0
        prev = None
        for fnum in mb_nums:
            cur_run = cur_run + 1 if prev is not None and fnum == prev + 1 else 1
            if cur_run > max_run:
                max_run = cur_run
            prev = fnum
        ratio = len(mb_binding_frames) / max(len(frames), 1)
        bur["tonemap_halfres_mb_frames"] = mb_nums[:20]
        if len(frames) <= 3 or max_run >= 4 or ratio > 0.10:
            for fnum, mb_why in mb_binding_frames[:5]:
                problems.append(f"f{fnum}: {mb_why}")
    numbers = [e["frame"] for e in frames]
    if numbers != list(range(summary.get("first_frame", 0), summary.get("last_frame", -1) + 1)):
        problems.append(f"帧号不连续: {numbers[:3]}…{numbers[-3:]}")
    if any(not e["present_ns"] for e in frames):
        problems.append("有帧没有送显时间")
    index_csv = os.path.join(local, "index.csv")
    try:
        _, clock_times = verify_burst_clock(index_csv, numbers, len(frames))
        for entry in frames:
            fnum = int(entry["frame"])
            if (entry.get("present_ns"), entry.get("interval_ns")) != clock_times.get(fnum):
                problems.append(f"f{fnum}: present/interval differs from index.csv")
    except (CaptureRunError, OSError, ValueError) as exc:
        problems.append(f"clock: {exc}")
    # 帧间隔: 连拍里每帧等读回槽位, 写盘跟不上时间隔变长 (第一帧的间隔是连拍开始前那一帧到它)
    gaps = sorted(e["interval_ns"] / 1e6 for e in frames[1:] if e["interval_ns"])
    if gaps:
        bur["interval_ms"] = {"median": round(gaps[len(gaps) // 2], 1), "p95": round(gaps[int(len(gaps) * 0.95)], 1),
                              "max": round(gaps[-1], 1)}
        bur["fps"] = round(len(gaps) / sum(gaps) * 1000, 2)
    non_first_nh = [e["frame"] for i, e in enumerate(frames) if e["native_history"] and (i > 0 or len(frames) == 1)]
    if non_first_nh and not getattr(a, "allow_native_history", False):
        problems.append(
            f"非段首帧存在 native_history（{len(non_first_nh)} 帧: {non_first_nh[:5]}），疑似 TAA/时域后处理泄露回原生历史"
        )
    bur["manifest_s"] = round(time.monotonic() - started, 1)
    bur.update(
        captured=len(frames),
        problems=problems[:20],
        native_history_frames=sum(bool(e["native_history"]) for e in frames),
        native_history_list=[e["frame"] for e in frames if e["native_history"]][:20],
        non_first_native_history_frames=len(non_first_nh),
        non_first_native_history_list=non_first_nh[:20],
    )
    for key in ("tone_identical", "ui_present_identical"):
        checked = [e[key] for e in frames if key in e]
        if checked:
            bur[key] = f"{sum(checked)}/{len(checked)}"
            step(f"原生档 {key}: {bur[key]} 帧")
    burst_manifest_path = os.path.join(local, "burst_manifest.json")
    with open(burst_manifest_path, "w") as f:
        json.dump({"schema": "hgamey/gi-burst@1", "heights": a.heights, "read": a.burst_read, "frames": frames,
                   "summary": summary}, f, ensure_ascii=False, indent=1)
    if run is not None:
        index_csv = os.path.join(local, "index.csv")
        if os.path.isfile(index_csv):
            run.set_clock(index_csv)
        run.record_file(burst_manifest_path, kind="burst_manifest")
        summary_json = os.path.join(local, "summary.json")
        if os.path.isfile(summary_json):
            run.record_file(summary_json, kind="summary")
        for path, manifest, entry in recorded_specs:
            run.record_frame(
                int(manifest["frame"]),
                segment="burst",
                replay_path=path,
                raw_paths=[os.path.join(local, n) for n in sorted(entry["files"])],
                diagnostic=bool((manifest.get("passes") or {}).get("tone_check")),
            )
        run.write_manifest(status="in_progress")
    step(f"连拍: {len(frames)}/{a.burst} 帧 (帧 {numbers[0] if numbers else '-'}–{numbers[-1] if numbers else '-'}), "
         f"err={summary.get('err')!r}, 带时域历史 {bur['native_history_frames']} 帧, 问题 {len(problems)} 条")
    rc = 0 if len(frames) == a.burst and not problems and not summary.get("err") and not bur["pid_changed"] and not bur.get("input_error") else 1
    if dev_sha is not None and not problems:
        bur["verified_device_files"] = sorted(dev_sha)
    else:
        bur.pop("verified_device_files", None)
    bur["finish_rc"] = rc
    return rc


def burst_sample(dev, seg, pid):
    """连拍进行中的一次采样: 段里已写好的读回文件数、/data 剩余字节、电池温度、游戏进程的常驻内存和 GPU 内存 (kgsl)。"""
    out = _dev_su(dev, f"echo files $(ls {seg} 2>/dev/null | grep -c _replay_); ls {seg} 2>/dev/null | grep -E '^(summary|refused)[.]json$'; "
                  f"echo df $(df -k /data | tail -1); echo battery $(cat /sys/class/power_supply/battery/temp); "
                  f"grep VmRSS /proc/{pid}/status; for f in /sys/class/kgsl/kgsl/proc/{pid}/gpumem*; do echo kgsl $f $(cat $f); done",
                  check=False)
    sample = {"files": None, "data_free": None, "done": []}
    for line in out.splitlines():
        cols = line.split()
        if line in ("summary.json", "refused.json"):
            sample["done"].append(line)
        elif cols[:1] == ["files"] and len(cols) == 2 and cols[1].isdigit():
            sample["files"] = int(cols[1])
        elif cols[:1] == ["df"] and len(cols) >= 5 and cols[4].isdigit():
            sample["data_free"] = int(cols[4]) * 1024   # df -k: 文件系统 1K块 已用 可用 ...
        elif cols[:1] == ["battery"] and len(cols) == 2 and cols[1].isdigit():
            sample["battery_c"] = int(cols[1]) / 10
        elif cols[:1] == ["VmRSS:"] and len(cols) >= 2:
            sample["rss_mb"] = round(int(cols[1]) / 1024)
        elif cols[:1] == ["kgsl"] and len(cols) == 3 and cols[2].isdigit():
            sample[os.path.basename(cols[1]) + "_mb"] = round(int(cols[2]) / 2**20)
    return sample


def ab_sha256(path):
    h = __import__("hashlib").sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_human_play(a, dev, out, base, step, rec, cancelled, *, run=None):
    if run is not None and not os.path.isdir(os.path.join(out, "replay")):
        directory = str(run.reserve_segment_dir("replay"))
    else:
        directory = os.path.join(out, "replay")
        os.makedirs(directory, exist_ok=True)
    start = time.monotonic()
    until = start + a.play_seconds
    play = rec["human_play"]
    play.update(handoff_at=time.time(), frames=[], captured=0)
    step("已进世界，现在可以操作。计时开始，结束或取消时会关闭游戏。")
    seen = set()
    existing_play = [
        int(m.group(1))
        for fn in os.listdir(directory)
        if (m := re.fullmatch(r"play(\d+)", fn))
    ] if os.path.isdir(directory) else []
    slot_offset = max(len(run.frames) if run is not None else 0, max(existing_play, default=0))
    slot = 1
    while not cancelled.is_set():
        due = start + slot * a.interval
        if cancelled.wait(max(0, min(due, until) - time.monotonic())) or due > until:
            break
        # If a transfer spans multiple periods, resume at the next tick without a burst.
        now = time.monotonic()
        if now >= until:
            break
        latest = max(slot, int((now - start) / a.interval))
        if latest > slot:
            step(f"上次采集占用 {latest - slot} 个采集时点，跳过这些时点")
        slot = latest
        label = f"play{slot_offset + slot:04d}"
        item = {"label": label, "scheduled_s": round(slot * a.interval, 3), "checked_at": time.time(),
                "battery_c": None}
        play["frames"].append(item)
        try:
            item["battery_c"] = ab.batt_temp_c(dev)
            if item["battery_c"] is None:
                item.update(status="paused", reason="电池温度不可读")
            elif item["battery_c"] > a.max_battery_c:
                item.update(status="paused", reason="电池温度超过阈值")
            elif _dev_shell(dev, f"pidof {a.pkg}", ok=(0, 1)).strip() != rec["session_pid"]:
                item.update(status="invalid", reason="游戏进程发生变化")
            elif not cancelled.is_set() and time.monotonic() < until:
                item["triggered_at"] = time.time()
                item.update(capture_play_segment(a, dev, directory, base, label,
                            min(until, start + (slot + 1) * a.interval), cancelled, seen, run=run))
                item["status"] = "complete"
                play["captured"] += 1
            else:
                item.update(status="skipped", reason="已到收尾时间")
        except (ValueError, TypeError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            item.update(status="cancelled" if cancelled.is_set() else "invalid", reason=str(exc))
        item["finished_at"] = time.time()
        nfiles_disp = item.get("nfiles", item.get("files"))
        step(f"{label} 电池 {item['battery_c']} °C，{item['status']}，"
             + (f"帧 {item['frame']}，{nfiles_disp} 文件" if "frame" in item else item["reason"]))
        slot += 1
    play["ended_at"] = time.time()
    play["end_reason"] = "cancelled" if cancelled.is_set() else "duration"
    step(f"真人游玩结束，完整采集 {play['captured']} 段，开始关闭游戏并恢复设备")
    return 130 if cancelled.is_set() else int(not play["captured"])


def tone_check_identical(dev, seg, raws):
    """诊断段: 原生档我们的成品 (t) 和游戏自己的成品 (T) 在设备上比 md5。"""
    game = next(x for x in raws if "_replay_T_a0_" in x)
    ours = game.replace("_replay_T_a0_", "_replay_t_a0_")
    sums = dict(reversed(line.split()) for line in dev.su(f"cd {seg} && md5sum {game} {ours}").splitlines() if line.strip())
    return ours in sums and sums.get(game) == sums[ours]


def light_check(replay_dir, frame):
    """诊断段 (拉回后): 原生档我们的光照 (l) 和游戏画完近处水面、运动矢量之后的光照 (M) 逐像素比, 返回不同的像素数和占比 (%)。"""
    (game,) = glob.glob(os.path.join(replay_dir, f"f{int(frame):010d}_replay_M_a0_*.raw"))
    with open(game, "rb") as f, open(game.replace("_replay_M_a0_", "_replay_l_a0_"), "rb") as g:
        theirs, ours = f.read(), g.read()
    pixels = len(ours) // 4   # 4 字节一个像素 (B10G11R11); 作业环境没有 numpy
    n = 0 if ours == theirs else sum(x != y for x, y in zip(memoryview(ours).cast("I"), memoryview(theirs).cast("I")))
    return {"diff_px": n, "pct": round(100 * n / pixels, 4)}


def ui_present_check(dev, seg, raws, frame):
    """诊断段: 原生档按送显尺寸重画的界面 (u) 和同一帧游戏的送显在设备上比字节。"""
    session = json.loads(dev.su(f"cat {seg}/session.json"))
    ui = next((x for x in raws if x.endswith(f"_replay_u_a0_{session['w']}x{session['h']}.raw")), None)
    present = f"f{frame}.raw"
    if not ui:
        return {"ui": None, "present": present, "identical": False}
    out = dev.su(f"cd {seg} && md5sum {ui} {present} && echo diff $(cmp -l {ui} {present} | wc -l)")
    sums = dict(reversed(line.split()) for line in out.splitlines() if line.strip() and not line.startswith("diff"))
    diff = re.search(r"^diff (\d+)", out, re.M)
    return {"ui": ui, "present": present, "identical": present in sums and sums.get(ui) == sums[present],
            "diff_bytes": int(diff.group(1)) if diff else None, "bytes": session["w"] * session["h"] * 4}


def list_segment(dev, seg):
    """一段目录里的文件名 (目录还没建是 [])。列目录没有完整成功 (退出码不是 0, adb 只交回一部分也算) 时 None: 不能拿来选帧,
    也不能当成这一段没东西。"""
    try:
        return Answered(dev).su(f"if [ -d {seg} ]; then ls {seg}; fi").split()
    except (RuntimeError, subprocess.SubprocessError, OSError):
        return None


def segment_identity(directory, label, frame, multi):
    """拉回的清单、摘要、索引核对收的那一帧是谁, 返回索引里这一段各帧的帧号 (10 位字符串)。清单里的帧号要等于收的帧;
    索引里要有它; 多帧段 (--segment-frames N) 收的是段末帧: 也要等于摘要的 last_frame 和索引末行。单帧段 (缺省 --n 个
    present 里重画命中的那一帧) 不要求是段末帧。对不上抛 ValueError。"""
    with open(os.path.join(directory, f"{label}_replay.json"), encoding="utf-8") as f:
        claimed = int(json.loads(f.readline())["frame"])
    with open(os.path.join(directory, f"{label}_summary.json"), encoding="utf-8") as f:
        summ_doc = json.load(f)
    if not isinstance(summ_doc, dict):
        raise ValueError("summary.json 不是对象")
    if summ_doc.get("err"):
        raise ValueError(f"summary.json 报错: {summ_doc['err']!r}")
    with open(os.path.join(directory, f"{label}_index.csv"), encoding="utf-8") as f:
        frames = [int(row["frame"]) for row in csv.DictReader(f)]
    if claimed != int(frame) or int(frame) not in frames:
        raise ValueError(f"收的帧 {int(frame)}: 清单里写的是 {claimed}, 索引里{'有' if int(frame) in frames else '没有'}它")
    if multi:
        last = int(summ_doc["last_frame"])
        if not (frames[-1] == last == int(frame)):
            raise ValueError(f"收的帧 {int(frame)} 不是这一段的末帧 (摘要 {last}, 索引末行 {frames[-1]})")
    return [f"{n:010d}" for n in frames]


def apply_knobs(a, props, rec):
    """--knob 另设的 debug.knobs.* 覆盖算好的属性。档位和连拍的读回通道从覆盖后实际下发的属性取 (--knob 能覆盖 --heights、
    --burst-read), 写进报告 (heights、props): 采集验收、节点 QC 和发布都按这一份。"""
    for item in a.knob:
        name, value = item.split("=", 1)
        bare = name[len("debug.knobs."):] if name.startswith("debug.knobs.") else name
        props[f"debug.knobs.{bare}"] = value
    a.heights = props["debug.knobs.framedump_replay_heights"]
    if a.burst:
        a.burst_read = props["debug.knobs.framedump_beauty_read"]
    rec.update(props=props, heights=a.heights)


def save_report(out, rec):
    """report.json 整个换掉 (先写临时文件再改名): 中途断掉时磁盘上是上一份完整的报告, 不会是半截。"""
    path = os.path.join(out, "report.json")
    with open(path + ".tmp", "w") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)


def take_failed(record, bat, stage, out, label, error, step, *, run=None):
    """这一段没收成: 暂存目录整个挪到 <out>/broken/<段> (QC 和发布都不读), 报告记 broken; 设备上的原件不删。"""
    if error:
        record.update(previous=None, previous_error=error)
        step(f"{label}: {error}")
    aside = os.path.join(out, "broken", label)
    if os.path.exists(aside) or os.path.islink(aside):
        idx = 2
        while os.path.exists(f"{aside}_{idx}") or os.path.islink(f"{aside}_{idx}"):
            idx += 1
        aside = f"{aside}_{idx}"
    os.makedirs(os.path.dirname(aside), exist_ok=True)
    os.rename(stage, aside)
    record.update(broken=True, set_aside=aside)
    if label not in bat.setdefault("broken_frames", []):
        bat["broken_frames"].append(label)
    if run is not None:
        run.fail_device_segment(label, error or record.get("previous_error") or "segment failed")


def accept_segment(stage, label, check, heights, channels, *, check_motion_blur=False):
    """和设备核对过的这一段能不能交付 (frame_problem: 栅栏、实际要的档位和通道, 和发布同一条)。收的那一帧不能交付: 整段
    没收成。成对的前一帧不能交付: 这一帧不成对, 前一帧的文件不留, 设备上的就是这样, 原件留着。"""
    def problem(name):
        with open(os.path.join(stage, name)) as f:
            doc = json.load(f)
        why = frame_problem(doc, heights, channels)
        if not why and check_motion_blur:
            why = tonemap_motion_blur_problem(doc)
        return why
    why = problem(f"{label}_replay.json")
    if why:
        return {**check, "broken": True, "verified": False, "error": f"收的那一帧不能交付: {why}"}
    if "previous_files" in check:
        why = problem(f"{label}_prev_replay.json")
        if why:
            for name in [*check["previous_files"], f"{label}_prev_replay.json"]:
                os.remove(os.path.join(stage, name))
            return {**{k: v for k, v in check.items() if k != "previous_files"}, "verified": False, "error": f"前一帧不能交付: {why}"}
    return check


def stage_segment(a, seg, label, frame, manifest, record, out, present, bat, step, accept=None, *, run=None, dev=None, seg_names=None):
    """批量的一段: 拉到这一段自己的暂存目录 <out>/staging/<段>, 核对收的那一帧是谁 (segment_identity), 再和设备上的原件
    逐个核对 sha256 (check_pair_segment / device_sha256_files; --segment-pairs 时连前一帧), accept=(档位, 通道) 时再核能不能交付
    (accept_segment, 和发布同一条)。列目录、拉取、解包、身份、核对任何一步不成, 这一段
    就算没收成 (broken: 采集返回失败, 发布不收), 暂存的整个挪到 <out>/broken/<段> (QC 和发布都不读那里), 设备上的原件留着
    (收尾挪到 KEEP_ROOT, 报告记位置)。返回核对结果; 没 broken 的留在暂存目录, 等全批核过帧号再提交 (commit_segment)。"""
    stage = os.path.join(out, "staging", label)
    os.makedirs(stage)
    previous = None
    try:
        pull_replay_segment(a.serial, seg, frame, stage, present=present, manifest=manifest)
        for name, kept in ((manifest, "replay.json"), ("summary.json", "summary.json"), ("index.csv", "index.csv")):
            os.rename(os.path.join(stage, name), os.path.join(stage, f"{label}_{kept}"))
        multi = manifest != "replay.json"
        if run is not None and dev is not None and not a.segment_pairs:
            meta_local_map = {manifest: f"{label}_replay.json", "summary.json": f"{label}_summary.json", "index.csv": f"{label}_index.csv"}
            meta_sha = device_sha256_files(lambda c: dev.su(c, timeout=600), seg, list(meta_local_map.keys()))
            for dev_name, loc_name in meta_local_map.items():
                lp = os.path.join(stage, loc_name)
                if os.path.islink(lp) or not os.path.isfile(lp) or ab_sha256(lp) != meta_sha.get(dev_name):
                    raise CaptureRunError(f"{label}: {loc_name} sha256 mismatch with device {dev_name}")
        frames = segment_identity(stage, label, frame, multi)
        if multi:   # 多帧段里有哪些帧以索引为准, 不以列目录为准
            record["segment"] = frames
            if run is not None and a.segment_pairs and seg_names is not None:
                idx_set = {int(x) for x in frames}
                dir_fnums = sorted({
                    int(m.group(1)) for n in seg_names
                    if (m := re.fullmatch(r"f(\d+)(?:\.replay\.json|_replay_.*\.raw)", n))
                })
                stray = [fn for fn in dir_fnums if fn not in idx_set]
                if stray:
                    raise CaptureRunError(
                        f"{label}: device directory contains frame(s) {stray} absent from index.csv {sorted(idx_set)}"
                    )
        if a.segment_pairs:   # 发布按这里核对: 这一段该有哪一帧前一帧, 它是不是段首 (段首读游戏原生的上一帧)
            previous = segment_previous(record)
            record.update(previous=previous, previous_is_segment_first=previous is not None and previous == record["segment"][0])
        if run is not None and dev is not None and not a.segment_pairs:
            with open(os.path.join(stage, f"{label}_replay.json"), encoding="utf-8") as _rf:
                rep_doc = json.load(_rf)
            listed_hint = rep_doc.get("files")
            if not isinstance(listed_hint, list):
                raise CaptureRunError(f"{label}: replay.json files is not a list")
            if seg_names is not None:
                missing_in_dir = [n for n in listed_hint if n not in set(seg_names)]
                if missing_in_dir:
                    raise CaptureRunError(
                        f"{label}: replay.json references files missing from device directory listing: {missing_in_dir[:8]}"
                    )
            want_raws = list(dict.fromkeys([*listed_hint, *([f"f{frame}.raw"] if present else [])]))
            dev_sha = device_sha256_files(lambda c: dev.su(c, timeout=600), seg, want_raws) if want_raws else {}
            if present:
                lp = os.path.join(stage, f"f{frame}.raw")
                if os.path.islink(lp) or not os.path.isfile(lp) or ab_sha256(lp) != dev_sha.get(f"f{frame}.raw"):
                    raise CaptureRunError(f"{label}: f{frame}.raw sha256 mismatch with device")
            listed_raws = _verify_staged_replay_files(stage, rep_doc, label, expected_sha256=dev_sha)
            evidence_files = {
                n: {"bytes": os.path.getsize(os.path.join(stage, n)), "sha256": dev_sha[n]}
                for n in listed_raws
            }
            check = {"error": None, "broken": False, "verified": True, "files": evidence_files}
        else:
            check = check_pair_segment(a.serial, seg, frame, previous, stage, label, manifest=manifest, present=present)
            if seg_names is not None and not check["broken"]:
                missing_in_dir = [n for n in (check.get("files") or ()) if n not in set(seg_names)]
                if missing_in_dir:
                    check = {
                        **check,
                        "broken": True,
                        "verified": False,
                        "error": f"{label}: replay.json references files missing from device directory listing: {missing_in_dir[:8]}",
                    }
        if accept and not check["broken"]:
            check = accept_segment(stage, label, check, *accept, check_motion_blur=_motion_blur_gate_enabled(a))
    except (RuntimeError, OSError, ValueError, KeyError, csv.Error, subprocess.SubprocessError) as exc:
        check = {"error": f"收的那一帧没收成: {exc}", "broken": True, "verified": False}
        if a.segment_pairs:
            record.update(previous=None, previous_is_segment_first=False)
    record.update({k: check[k] for k in ("files", "previous_files") if k in check})
    if check["error"]:
        record.update(previous=None, previous_error=check["error"])
        step(f"{label}: {check['error']}")
    if check["broken"]:
        take_failed(record, bat, stage, out, label, None, step, run=run)
    return check


def commit_segment(dev, seg, label, record, check, directory, out, bat, step, *, run=None, delete_on_commit=True):
    """核对过的一段提交: 暂存目录整个改名成 <directory>/<段> (一次改名, 不会挪到一半; 每段自己一个目录, 文件名不和别的段
    共用, 谁也盖不到谁)。报告记 committed 并落盘之后才删设备上的这一段 (TEAM.md 合并规则第 3 条; 中途断掉也能照报告发布)。"""
    stage = os.path.join(out, "staging", label)
    dest = os.path.join(directory, label)
    try:
        os.rename(stage, dest)
    except OSError as exc:
        return take_failed(record, bat, stage, out, label, f"收的那一帧没提交成: {exc}", step, run=run)
    if run is not None:
        for fn in sorted(os.listdir(dest)):
            run.track_attempt_file(os.path.join(dest, fn))
        kept_rj = os.path.join(dest, f"{label}_replay.json")
        kept_sum = os.path.join(dest, f"{label}_summary.json")
        with open(kept_rj, encoding="utf-8") as _rf:
            rep_doc = json.load(_rf)
        rep_frame = int(rep_doc["frame"])
        listed_raws = [n for n in rep_doc.get("files", []) if isinstance(n, str)]
        file_digests = run.record_frame(
            rep_frame,
            segment=label,
            replay_path=kept_rj,
            raw_paths=[os.path.join(dest, name) for name in listed_raws],
            summary_path=kept_sum if os.path.isfile(kept_sum) else None,
            diagnostic=bool((rep_doc.get("passes") or {}).get("tone_check")),
        )
        record["files"] = file_digests
        if record.get("previous") is not None and "previous_files" in check:
            prev_rj = os.path.join(dest, f"{label}_prev_replay.json")
            with open(prev_rj, encoding="utf-8") as _pf:
                prev_doc = json.load(_pf)
            prev_num = int(record["previous"])
            if prev_doc.get("frame") != prev_num or prev_num != rep_frame - 1:
                run.fail_device_segment(label, f"previous replay.json frame {prev_doc.get('frame')!r} != {prev_num}")
                raise CaptureRunError(f"{label}: previous replay.json frame {prev_doc.get('frame')!r} != {prev_num}")
            prev_digests = run.record_frame(
                prev_num,
                segment=label,
                replay_path=prev_rj,
                raw_paths=[os.path.join(dest, n) for n in sorted(check["previous_files"])],
                previous_of=rep_frame,
                segment_first=bool(record.get("previous_is_segment_first")),
            )
            record["previous_files"] = prev_digests
        run.write_manifest(status="in_progress")
    record["committed"] = True   # 发布只收报告里记了 committed 的段
    step(f"{label}: 帧 {int(record['frame'])} 已核对并收下" + (f", 前一帧 {int(record['previous'])}" if record.get("previous") else ""))
    if check["verified"]:
        if run is not None:
            if delete_on_commit:
                run.complete_device_segment(label, lambda s=seg: dev.su(f"rm -rf {shlex.quote(s)}"))
            else:
                run.complete_device_segment(label)
        else:
            dev.su(f"rm -rf {shlex.quote(seg)}")
    elif run is not None:
        run.fail_device_segment(label, check.get("error") or "unverified segment")


def segment_previous(record):
    """--segment-pairs: 一段收的那一帧的前一帧帧号; 段里只有一帧、最后两帧不连续或是诊断段时 None (这一段不成对)。"""
    segment = record.get("segment") or [record["frame"]]
    if "tone_check" in record or len(segment) < 2 or int(segment[-2]) != int(segment[-1]) - 1:
        return None
    return segment[-2]


def segment_frame(names):
    """一段收尾后的文件名 → (收的帧号, 它的重画清单名, 它的 raw, 这一段的各帧); 没出文件返回 None。
    批量每段一帧时清单是 replay.json。--segment-frames N 时这一段是 N 帧的连拍, 清单是 f<帧>.replay.json, 只收最后一帧:
    层在一段之内拿本档上一帧的重画当时域历史, 第一帧没有, 读的是游戏原生的上一帧 (native_history)。"""
    raws = sorted(x for x in names if "_replay_" in x and x.endswith(".raw"))
    frames = sorted({m.group(1) for x in raws if (m := re.fullmatch(r"f(\d+)_replay_.*", x))}, key=int)
    if "summary.json" not in names or not frames:
        return None
    frame = frames[-1]
    manifest = "replay.json" if "replay.json" in names else f"f{frame}.replay.json"
    if manifest not in names:
        return None
    return frame, manifest, [x for x in raws if x.startswith(f"f{frame}_replay_")], frames


def revive(serial, step, where):
    """复苏页上点「复苏」, 等回到世界 (血条和小地图箭头都认得出来, 最多 60 秒)。返回 (ok, hp, arrow)。"""
    w_, h_ = LAND
    deadline, hp, ap = time.monotonic() + 60, 0, 0.0
    while time.monotonic() < deadline:
        shot = gi_enter.raw_shot(serial)
        if shot and revive_page(shot):   # 只在认得出复苏页时点, 别的画面不点
            subprocess.run(["adb", "-s", serial, "shell", f"input tap {int(REVIVE_TAP[0] * w_)} {int(REVIVE_TAP[1] * h_)}"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, pass_fds=lock_fds())
        time.sleep(4)
        _, hp, ap = lenient_in_world(serial)
        if hp >= 2 and ap >= 15:
            step(f"{where}: 复苏后回到世界 (hp={hp} arrow={ap})")
            return True, hp, ap
    return False, hp, ap


BATCH_COOL_S = 300   # 批量里电池超过 --max-battery-c 时原地等降温的最长秒数, 等不下来就停批
# 段间不在世界、也不是复苏页时原地等它自己回来的最长秒数: 传送/复位的读图页和「重新连接服务器」都会自己过去
# (12-08/09 第 47、52、67 局因此停批, 手机空着); 检测、警告、协议之类的弹窗不会自己消失, 等完还在就照旧截图停批
BATCH_WAIT_WORLD_S = 180   # 12-11 办公室 Wi-Fi 差时重连后的加载页超过 90 秒 (35b4b5e931a7)


def run_batch(a, dev, out, base, step, rec, *, run=None):
    """一次会话抓 a.batch 帧: 每帧一个 framedump_go 段 (灰层 start_session 每段 rp_arm 重置 beauty 捕获状态),
    段间导航变机位。只抓命中的第一帧/段 (防发热), 段间留白让上一段写完 + 降温。
    每段采之前看电池: 超过 --max-battery-c 就原地等降温 (最多 BATCH_COOL_S 秒), 还降不下来就停批。
    等 replay.json 和 summary.json 确认读回与整段收尾。每段拉到 out/replay/<段>/, 各段不共用目录。
    某段未命中就记进 report (batch.missed) 接着采下一段; 一段都没出文件才算失败。"""
    from framedump_probe import temps
    serial = a.serial
    rng = random.Random(a.nav_seed) if a.nav_seed else None
    bat = {"planned": a.batch, "gap_s": a.batch_gap, "scene": a.scene, "n": a.n,
           "nav": (f"roam{'-far' if a.roam_far else ''}(seed={a.nav_seed})" if a.roam else f"varied(seed={a.nav_seed})") if rng else "cam_turn(0.10)+short_run",
           "frames": [], "roam": {"legs": 0, "run_s": 0.0, "jumps": 0, "drops": 0, "swims": 0}, "revives": 0,
           **({"segment_pairs": True} if a.segment_pairs else {}), "staged": True}
    far = {} if a.roam_far else None   # --roam-far: 段间走动在一局里保持大致朝向
    rec["batch"] = bat
    try:
        bat["temps_before"] = temps(dev, "before")
    except Exception as e:
        bat["temps_before"] = f"err: {e}"
    def game_pid():
        return _dev_shell(dev, f"pidof {a.pkg}", ok=(0, 1)).strip()

    bat["pid_start"] = game_pid()
    bat["missed"] = []
    captured = []
    prior_offset = len(run.frames) if run is not None else 0
    for scan_sub in ("replay", "broken", "staging"):
        scan_dir = os.path.join(out, scan_sub)
        if os.path.isdir(scan_dir):
            existing_b = [
                int(m.group(1))
                for fn in os.listdir(scan_dir)
                if (m := re.match(r"^b(\d+)(?:_|$)", fn))
            ]
            if existing_b:
                prior_offset = max(prior_offset, max(existing_b) + 1)
    if run is not None and run.resumed_count > 0 and os.path.isfile(os.path.join(out, "report.json")):
        try:
            with open(os.path.join(out, "report.json"), encoding="utf-8") as _pf:
                prev_bat = json.load(_pf).get("batch") or {}
            if isinstance(prev_bat.get("frames"), list):
                bat["frames"] = list(prev_bat["frames"])
                prev_b = [
                    int(m.group(1))
                    for r in bat["frames"]
                    if (m := re.fullmatch(r"b(\d+)", str(r.get("label", ""))))
                ]
                if prev_b:
                    prior_offset = max(prior_offset, max(prev_b) + 1)
        except (OSError, ValueError):
            pass
    t_batch = time.monotonic()   # 进世界后批量开始的时刻; --seg-at 和每段的 t_s 都从这里算
    for i in range(a.batch):
        if i > 0:
            time.sleep(a.batch_gap)
        battery = ab.batt_temp_c(dev)
        if battery is None or battery > a.max_battery_c:
            step(f"b{i}: 电池 {battery} °C，超过 {a.max_battery_c:g} °C，等降温 (最多 {BATCH_COOL_S} 秒)")
            battery = ab.wait_batt_temp(dev, a.max_battery_c, rising=False, max_s=BATCH_COOL_S)
        if battery is None or battery > a.max_battery_c:
            step(f"b{i}: 电池 {battery} °C，停止批量 (已采 {len(captured)})")
            bat["stopped"] = f"battery@b{i} {battery}"
            break
        # --seg-at: 不到这一段的时刻就接着走动 (游戏时间约现实 1 分钟 = 1 小时: 进世界白天, 8–9 分钟日落, 10 分钟起夜里;
        # 12-09 dab1d5e565d2 站着量的), 边等边走到别处去; 最后一程留给下面正常的走动取景
        while a.seg_at and rng and a.roam and time.monotonic() - t_batch < a.seg_at[i] - 40:
            moved = navigate_roam(serial, LAND, rng, far)
            bat["roam"] = {k: round(bat["roam"][k] + moved[k], 1) for k in moved}
            if not lenient_in_world(serial)[0]:
                shot = gi_enter.raw_shot(serial)
                if shot and revive_page(shot) and a.revive:
                    revive(serial, step, f"b{i}")
                    bat["revives"] += 1
                    continue
                # 读图页、重连: 等它回到世界再接着走到时刻 (12-11 ffc95c847de5 回来就直接采, b1/b2 在第 128/213 秒就采了)
                waited = time.monotonic()
                while not lenient_in_world(serial)[0] and time.monotonic() - waited < BATCH_WAIT_WORLD_S:
                    time.sleep(3)
                if time.monotonic() - waited >= BATCH_WAIT_WORLD_S:
                    break   # 别的画面交给下面原有的处理 (截图停批)
                bat["world_waits"] = bat.get("world_waits", 0) + 1
                step(f"b{i}: 走向时刻途中不在世界, 等 {time.monotonic() - waited:.0f} 秒回来了, 接着走")
        if i > 0 or rng:   # 随机走位从第一段前就走: 每局出生点相同, 原地第一帧各局都一样
            try:
                if a.roam and rng:
                    moved = navigate_roam(serial, LAND, rng, far, probe=a.segment_run)
                    bat["roam"] = {k: round(bat["roam"][k] + moved[k], 1) for k in moved}
                else:
                    navigate_varied(serial, LAND, rng, a.nav_run_prob) if rng else navigate_between(serial, LAND, i)
            except Exception as e:
                step(f"nav b{i} 异常: {e}")
        time.sleep(1.5)
        ok, hp, ap = lenient_in_world(serial)
        if not ok:
            shot = gi_enter.raw_shot(serial)
            dead = bool(shot) and revive_page(shot)
            if dead and a.revive:
                ok, hp, ap = revive(serial, step, f"b{i}")
                bat["revives"] += 1
            elif not dead:   # 读图页、重连: 什么都不点, 等它回到世界; 那一刻的画面留图
                if shot:
                    save_shot(shot, os.path.join(out, f"waited_b{i}.png"))
                waited = time.monotonic()
                while not ok and time.monotonic() - waited < BATCH_WAIT_WORLD_S:
                    time.sleep(3)
                    ok, hp, ap = lenient_in_world(serial)
                if ok:
                    bat["world_waits"] = bat.get("world_waits", 0) + 1
                    step(f"b{i}: 不在世界, 等 {time.monotonic() - waited:.0f} 秒回来了 (截图 waited_b{i}.png), 接着采")
                else:
                    shot = gi_enter.raw_shot(serial)
                    dead = bool(shot) and revive_page(shot)
        if not ok:
            # 复苏页 (没开 --revive) 或别的画面 (弹窗、过场, 等了 BATCH_WAIT_WORLD_S 秒还在): 截图留给人看, 不点, 停批
            if shot:
                save_shot(shot, os.path.join(out, f"stopped_b{i}.png"))
            why = "revive_page" if dead and not a.revive else "not_in_world"
            step(f"b{i}: {'复苏页' if why == 'revive_page' else '不在世界'} (hp={hp} arrow={ap}), 截图 stopped_b{i}.png, "
                 f"停止批量 (已采 {len(captured)})")
            bat["stopped"] = f"{why}@b{i} hp={hp} arrow={ap}"
            break
        label = f"b{prior_offset + i}"
        dev_label = run.device_segment_label(label) if run is not None else label
        seg = f"{base}/{dev_label}"
        tone_check = i in a.tone_check_at if a.tone_check_at else i < a.tone_check
        if a.tone_check or a.tone_check_at:   # 层每段开始时读这个开关
            dev.shell(f"setprop debug.knobs.framedump_beauty_tone_check {int(tone_check)}")
        # --segment-run: 采帧时人物在跑 (先跑 1 s 再开段, 段收尾才松手), 段里相邻两帧之间人和跟随镜头都在动, 运动矢量不是 0。
        # 只按摇杆: input 只有一个指针, 同时拖镜头会把摇杆顶掉; 快速拖镜头游戏的后处理链也会变 (认不出 tonemap)
        angle = (rng or random).uniform(-40, 40) if a.segment_run else 0.0
        with Mover(serial, "run", LAND, angle) if a.segment_run else contextlib.nullcontext() as running:
            if running:
                time.sleep(1.0)
            if run is not None:
                run.mark_device_segment_pending(label, seg, local_dir=os.path.join(out, "replay", label))
            dev.shell(f"setprop debug.knobs.framedump_go {dev_label}")
            triggered = time.monotonic()
            names, listed, ls_err = [], True, None
            if run is None:
                while time.monotonic() - triggered < max(60, a.batch_gap + 50):
                    names = list_segment(dev, seg)
                    listed, names = names is not None, names or []
                    if ("summary.json" in names and any(n.endswith("replay.json") for n in names)) or "refused.json" in names:
                        break
                    time.sleep(0.25)
                ready_s = round(time.monotonic() - triggered, 3)
                picked = segment_frame(names)
                if picked is None and not listed:   # 一直列不成目录: 不知道段里有什么, 不能当未命中; 这一段算失败, 原件留着
                    step(f"{label}: 列目录一直没成功, 这一段算失败, 设备上的留着")
                    bat["frames"].append({"label": label, "frame": None, "broken": True, "error": "列目录一直没成功",
                                          "battery_c": battery, "t_s": round(time.monotonic() - t_batch, 1)})
                    bat.setdefault("broken_frames", []).append(label)
                    continue
            else:
                ls_ok = False
                confirm_fails = 0
                while time.monotonic() - triggered < max(60, a.batch_gap + 50):
                    polled_raw = _dev_su(dev, f"ls {seg} 2>/dev/null", check=False).split()
                    if ("summary.json" in polled_raw and any(n.endswith("replay.json") for n in polled_raw)) or "refused.json" in polled_raw:
                        try:
                            confirmed = list_device_dir(lambda c: _dev_su(dev, c, timeout=60), seg)
                        except Exception as exc:
                            confirm_fails += 1
                            ls_err = f"{type(exc).__name__}: {exc}"
                            names = polled_raw
                            if confirm_fails >= 3:
                                break
                            time.sleep(0.25)
                            continue
                        if ("summary.json" in confirmed and any(n.endswith("replay.json") for n in confirmed)) or "refused.json" in confirmed:
                            names = confirmed
                            ls_ok = True
                            break
                        names = confirmed
                    time.sleep(0.25)
                ready_s = round(time.monotonic() - triggered, 3)
                picked = segment_frame(names) if ls_ok else None
                if picked is None and ls_err is not None:
                    reason = f"confirmed directory listing failed after completion marker ({ls_err}; poll_ls={names[:12]})"
                    run.fail_device_segment(label, reason)
                    step(f"{label}: 列目录一直没成功 ({ls_err}), 这一段算失败, 设备上的留着")
                    bat["frames"].append({"label": label, "frame": None, "broken": True, "error": "列目录一直没成功",
                                          "battery_c": battery, "t_s": round(time.monotonic() - t_batch, 1)})
                    bat.setdefault("broken_frames", []).append(label)
                    continue
        if picked is None:
            # 诊断: 拉本段同步写的小文件 (session.json=段已开, summary.json=已 finalize, refused.json=拒抓) —— 不信 marker
            diag = {}
            for fn in ("session.json", "summary.json", "refused.json"):
                b = pull_bytes(serial, f"{seg}/{fn}", timeout=60)
                if b:
                    try:
                        diag[fn] = json.loads(b.decode("utf-8", "replace"))
                    except Exception:
                        diag[fn] = b.decode("utf-8", "replace")[:300]
            probe_ok, ls = probe_device_segment_files(lambda c: _dev_su(dev, c, timeout=60), seg)
            if run is not None:
                if ls_err is None and probe_ok and not has_device_capture_files(ls) and not has_device_capture_files(names):
                    run.defer_unwritten_device_segment(label, "missed segment; awaiting post-stop confirmation")
                else:
                    if ls_err is not None:
                        reason = f"confirmed directory listing failed after completion marker ({ls_err}; poll_ls={names[:12]})"
                    elif not probe_ok:
                        reason = f"cannot confirm device segment is empty (ls probe failed; poll_ls={names[:12]})"
                    else:
                        reason = f"incomplete device segment (missing summary/replay; ls={(ls or names)[:12]})"
                    run.fail_device_segment(label, reason)
            step(f"b{i}: 未命中/未读回 ({seg}); 段文件={ls[:8]} diag_keys={list(diag)}, 接着采下一段")
            bat["frames"].append({"label": label, "frame": None, "nfiles": 0, "battery_c": battery, "t_s": round(time.monotonic() - t_batch, 1), "seg_ls": ls[:12],
                                  "diag": diag})
            bat["missed"].append(label)
            continue
        frame, manifest, rf, segment = picked
        pid = game_pid()
        bat["frames"].append({"label": label, "device_segment": dev_label, "frame": frame, "nfiles": len(rf), "battery_c": battery, "t_s": round(time.monotonic() - t_batch, 1),
                              "pid": pid, "ready_s": ready_s, **({"segment": segment} if len(segment) > 1 else {})})
        if not pid or pid != bat["pid_start"] or pid != rec["session_pid"]:
            step(f"{label}: 游戏进程发生变化")
            break
        captured.append((label, dev_label, frame, manifest, list(names)))
        step(f"{label}: 帧 {frame}, {len(rf)} 个读回文件, 段已收尾 ({ready_s}s)")
        if tone_check:
            same = tone_check_identical(dev, seg, rf)
            bat["frames"][-1]["tone_check"] = same
            step(f"{label}: 诊断段, 原生档 tonemap 读游戏的 TAA 输出, 和游戏成品{'逐字节相同' if same else '不一致'}")
            if not same:
                bat["stopped"] = f"tone_check_differs@{label}"
                break
            if a.ui:
                check = bat["frames"][-1]["ui_present"] = ui_present_check(dev, seg, rf, frame)
                step(f"{label}: 原生档界面 {check['ui']} 和同帧送显{'逐字节相同' if check['identical'] else '不一致'}"
                     f" (差 {check.get('diff_bytes')} / {check.get('bytes')} 字节)")
    if run is not None and not os.path.isdir(os.path.join(out, "replay")):
        sdir_out = str(run.reserve_segment_dir("replay"))
    else:
        sdir_out = os.path.join(out, "replay")
        os.makedirs(sdir_out, exist_ok=True)
    staged, accept = [], None
    if a.beauty and a.beauty_stage == "full" and not a.probe:   # 交付的批量: 收下、删原件前按发布的规则核 (实际下发的档位和通道)
        accept = ([int(h) for h in str(rec["heights"]).split(",")], beauty_channels(rec.get("props") or {}))
    for label, dev_label, frame, manifest, seg_names in captured:
        checked = next((r for r in bat["frames"] if r["label"] == label and r.get("ui_present", {}).get("ui")), None)
        record = next(r for r in bat["frames"] if r["label"] == label)
        check = stage_segment(
            a, f"{base}/{dev_label}", label, frame, manifest, record, out, bool(checked), bat, step, accept,
            run=run, dev=dev, seg_names=(seg_names if run is not None else None),
        )
        if not check["broken"]:
            staged.append((label, dev_label, record, check))
    # 全批各段 (不论收没收成) 的帧和前一帧, 帧号不能重复: 重复说明有段拿错了帧, 分不清哪份是真的。整批不收, 暂存的都挪到
    # broken/, 设备上的原件都留着 (收尾挪到 KEEP_ROOT)。发布按同一条规则查同一份报告
    repeated = repeated_frames(bat["frames"])
    if run is not None:
        for label, _dev_label, record, _check in staged:
            for key in ("frame", "previous"):
                if record.get(key) is not None and run.has_frame(int(record[key])):
                    fkey = f"{int(record[key]):010d}"
                    existing_labels = repeated.setdefault(fkey, [])
                    if label not in existing_labels:
                        existing_labels.append(label)
    if repeated:
        bat["repeated_frames"] = repeated
        for label, _dev_label, record, _check in staged:
            take_failed(record, bat, os.path.join(out, "staging", label), out, label,
                        f"这一批帧号重复 {repeated}, 整批不收", step, run=run)
        staged = []
    for label, dev_label, record, check in staged:
        commit_segment(
            dev, f"{base}/{dev_label}", label, record, check, sdir_out, out, bat, step,
            run=run, delete_on_commit=bool(a.segment_pairs and (run is None or run.resumed_count == 0)),
        )
    stage_root = os.path.join(out, "staging")
    if os.path.isdir(stage_root) and not os.listdir(stage_root):
        try:
            os.rmdir(stage_root)
        except OSError:
            pass
    if run is not None:
        pulled = [rel for rel, info in run.files.items() if info.get("kind") == "raw"]
        bytes_total = sum(run.files[rel]["bytes"] for rel in pulled)
    else:
        pulled = glob.glob(os.path.join(sdir_out, "*", "*_replay_*.raw"))
        bytes_total = sum(os.path.getsize(f) for f in pulled)
    bat.update({"captured": len(captured), "pulled_raw": len(pulled), "bytes": bytes_total, "replay_dir": sdir_out})
    for record in (r for r in bat["frames"] if "tone_check" in r and r.get("committed")):
        record["light_check"] = light_check(os.path.join(sdir_out, record["label"]), record["frame"])
        step(f"{record['label']}: 诊断段, 原生档光照和游戏的光照差 {record['light_check']['diff_px']} 像素 ({record['light_check']['pct']}%)")
    try:
        bat["temps_after"] = temps(dev, "after")
    except Exception as e:
        bat["temps_after"] = f"err: {e}"
    step(f"批量: 采 {len(captured)} 帧, 拉 {len(pulled)} raw, {bytes_total / 1e6:.0f} MB, 未命中 {bat['missed']}")
    bat["pid_end"] = game_pid()
    if bat.get("broken_frames"):
        broken_msgs = [
            f"{r.get('label')}: {r.get('previous_error') or r.get('error') or 'broken'}"
            for r in bat["frames"]
            if r.get("broken")
        ]
        if broken_msgs:
            rec.setdefault("error", "; ".join(broken_msgs[:5]))
        step(f"没收成的帧 (设备上的原件留着, 收尾挪走并记位置): {bat['broken_frames']}")
        return 1
    if a.beauty and a.beauty_stage == "full" and not a.probe:
        if not batch_frame_means(bat["frames"], sdir_out, sorted(map(int, a.heights.split(","))), step):
            return 1
    return 0 if captured else 1


def batch_frame_means(records, replay_dir, heights, step):
    """批量拉回后逐帧核档位、字节数和成品色均值 (写进 record["rgb_mean"]); 有一帧不对就返回 False。每段在
    replay_dir/<段> 里, 只看已提交的段。诊断段 (tone-check) 多画了游戏渲染尺寸那一档, 已经和游戏成品比过字节, 不在这里核。"""
    from beauty_batch import group_frames
    for record in (r for r in records if r.get("committed") and "tone_check" not in r):
        try:
            frames = group_frames(os.path.join(replay_dir, record["label"]))
            record["rgb_mean"] = beauty_frame_means(frames.get(record["frame"], {}), heights)
        except ValueError as exc:
            step(f"{record['label']}: {exc}")
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serial")
    ap.add_argument("--pkg", default="com.miHoYo.Yuanshen")
    ap.add_argument("--so", required=True, help="新层 (本机文件)")
    ap.add_argument("--sig", default="fmt43:1", help="目标 pass 匹配 (默认 fmt43:1 = 主不透明 pass 的唯一全尺寸特征, 对 sig 轮换稳健)")
    ap.add_argument("--heights", default="540,720,1080,1440")
    ap.add_argument("--knob", action="append", default=[], metavar="名=值",
                    help="另设一个 debug.knobs.<名> 属性 (层的诊断开关, 可重复); 收尾时和其余 debug.knobs.* 一起清掉")
    ap.add_argument("--atts", default="", help="要读回的附件下标 CSV (空=自动: 第0颜色+深度)")
    ap.add_argument("--att-rule", help="framedump_att 规则 (取 sigs_seen + 参考图)")
    ap.add_argument("--probe", action="store_true", help="只读探针: 录命令流并汇总, 不注入")
    ap.add_argument("--beauty", action="store_true", help="beauty 链: 捕获 G-buffer/光照/tonemap 三 pass (framedump_replay_beauty=1); 配 --probe 只读探针写 beauty.json")
    ap.add_argument("--beauty-stage", default="full", choices=["light", "full"], help="light=只到 lit-HDR(T1)+深度; full=加 tonemap(T2)")
    ap.add_argument("--n", type=int, default=16, help="framedump 段的 present 数 (重渲染只抓命中的第一帧)")
    ap.add_argument("--move", default="static", choices=["none", "run", "turn", "static"], help="采集时的运动 (static 不伤角色)")
    ap.add_argument("--settle", type=int, default=12, help="进世界后稳定秒数")
    ap.add_argument("--enter-timeout", type=int, default=900, help="进世界超时秒数")
    ap.add_argument("--batch", type=int, default=1, help="一次会话抓多少帧 (每帧一个 framedump_go 段, 段间导航变机位; 1=原单帧)")
    ap.add_argument("--batch-gap", type=float, default=8.0, help="两次捕获之间的等待秒数 (让上一段写完 + 降温)")
    ap.add_argument("--roam", action="store_true",
                    help="批量段间人物真的走动: 每次 1–3 程, 每程转到随机朝向跑 3–8 s, 有时跳; 和 --nav-seed 一起用")
    ap.add_argument("--roam-far", action="store_true",
                    help="和 --roam 一起: 一局大致保持一个朝向往远处走 (每程只偏 8–32°、跑 5–10 s, 先转回上一段取景转的角度); "
                         "和 --burst-roam 一起: 连拍每程只偏 ±30°, 两成大转弯")
    ap.add_argument("--revive", action="store_true",
                    help="段间或 --burst-at 等完开拍前碰到复苏页 (摔死/淹死/被打倒) 就点「复苏」, 回到世界接着采 (不开时截图停下, 给人先看清是什么画面)")
    ap.add_argument("--segment-run", action="store_true",
                    help="批量: 采每段时按住摇杆跑 (段里相邻帧之间有真实位移, 运动矢量不是 0)")
    ap.add_argument("--segment-frames", type=int, default=1,
                    help="批量每段连拍几帧, 只收最后一帧 (2: 第一帧给本档攒时域历史, 第二帧就不读游戏原生的上一帧)")
    ap.add_argument("--segment-pairs", action="store_true",
                    help="批量 --segment-frames 2 及以上: 每段收的那一帧的前一帧也拉回, 发布时标成它的前一帧 (运动矢量成对); "
                         "每段多一帧的读回")
    ap.add_argument("--ui", action="store_true",
                    help="beauty 批量和连拍加 ui 通道: 层把 tonemap 之后画 HUD 的送显 pass 按档重画, 读回 u (成品铺本档 tonemap); "
                         "--tone-check 诊断段的原生档画成送显尺寸, 和同一帧送显比字节")
    ap.add_argument("--ui-layer", action="store_true",
                    help="带上 --ui 读回用于抠图质检, 发布/精简默认只留无 UI tonemapped + 独立透明 ui_layer RGBA（见 dataset/ui_matte.py）；需保留合成版 ui.png 时加 --keep-composited-ui")
    ap.add_argument("--keep-composited-ui", action="store_true",
                    help="开 --ui-layer 时同时保留合成版 ui 通道（默认不保留冗余合成版 ui.png）")
    ap.add_argument("--allow-motion-blur", action="store_true",
                    help="跳过原神动态模糊采前/采后硬闸（仅限诊断对照，正式采集禁止开启）")
    ap.add_argument("--allow-native-history", action="store_true",
                    help="跳过连拍非段首帧 native_history 硬闸（仅限诊断对照，默认检测到非段首帧读原生历史直接失败）")
    ap.add_argument("--tone-check-at", type=lambda v: {int(x) for x in v.split(",") if x}, default=set(), metavar="I,J,...",
                    help="批量: 这几段 (从 0 数) 是诊断段 (代替 --tone-check N 的前 N 段; 每个时段的第一段诊断用)")
    ap.add_argument("--seg-at", type=lambda v: [float(x) for x in v.split(",")], default=None, metavar="S0,S1,...",
                    help="批量 + --roam: 第 i 段最早在批量开始后第 Si 秒采, 不到就接着走动 (按游戏时间采早晨/黄昏/夜里)")
    ap.add_argument("--tone-check", type=int, default=0,
                    help="批量: 前 N 段是诊断段 (层加游戏渲染尺寸那一档, 那一档的 tonemap 读游戏自己的 TAA 输出), 段后在设备上比"
                         "我们的成品和游戏的成品, 不是逐字节相同就停批; 这几段质检不收")
    ap.add_argument("--burst", type=int, default=0, help="连拍: 一段连续 N 帧, 每帧按档重画 (要 --beauty); 采集期间镜头慢慢水平转")
    ap.add_argument("--burst-read", default="tone,depth,mv", help="连拍读回的通道 (层 framedump_beauty_read: albedo,depth,light,tone,mv)")
    ap.add_argument("--burst-pan", type=float, default=0.12,
                    help=f"连拍时镜头水平拖动的距离 (屏宽的比例, 约 800°/屏宽; --burst-climb 下限 0、上限 {CLIMB_PAN_MAX:g})")
    ap.add_argument("--burst-pan-s", type=float, default=10,
                    help=f"连拍时拖镜头用的秒数 (--burst-climb 下限 {CLIMB_SWEEP_MIN_S:g} s)")
    ap.add_argument("--burst-check", type=int, default=0, metavar="K",
                    help="连拍: 收尾后在节点上跑 gi_mv_check, 每 K 对相邻帧查一对 (长序列用; 0=不跑)")
    ap.add_argument("--burst-roam", action="store_true", help="连拍期间人物一路跑着穿过场景 (只用摇杆, 代替原地来回转镜头)")
    ap.add_argument("--burst-combat", action="store_true",
                    help="连拍期间原位/短距拉近持续战斗: 普通攻击连段、长按元素战技 (E)、元素爆发 (Q) 与冲刺闪避, 不截屏不卡顿")
    ap.add_argument("--burst-climb", action="store_true",
                    help="连拍期间在城墙/悬崖持续攀爬 + 攀爬跳 + 垂直俯仰与水平双轴快速甩镜（隔轮安全落下回体再复爬），不截屏不卡顿")
    ap.add_argument("--burst-pitch", type=float, default=0.18,
                    help=f"--burst-climb 竖直俯仰拖镜距离（屏高比例 0–{CLIMB_PITCH_MAX:g}，默认 0.18）")
    ap.add_argument("--burst-roam-look", type=int, default=1, metavar="N",
                    help="--burst-roam 每 N 程截一次图看爬墙和复苏页 (截图时游戏卡约 1 s; 0 = 不截图: 每程 2–4 s, 跑完盲按攻击/落下)")
    ap.add_argument("--burst-pan-lead", type=float, default=1.5, help="开始拖镜头后等多少秒再开始连拍")
    ap.add_argument("--burst-pre-run", type=float, default=0, metavar="秒", help="开拍前按住摇杆往 --burst-pre-angle 跑多少秒")
    ap.add_argument("--burst-at", type=float, default=0, metavar="秒", help="进世界后站着等到第几秒再开拍 (按游戏时间采黄昏、夜里)")
    ap.add_argument("--burst-pre-angle", type=float, default=180, metavar="度", help="开拍前跑的方向, 相对镜头朝向 (0 = 往前, 180 = 背对镜头)")
    ap.add_argument("--sessions", type=int, default=0, help="单帧/会话 × N: 每次冷启动游戏→进世界→采前导航→抓 1 帧→强停 (规避多段 stall, 用已验证单帧路径)")
    ap.add_argument("--pre-nav", type=int, default=0, help="采前导航步数 (每步=净转镜头+偶尔短前冲, 变机位做跨帧覆盖)")
    ap.add_argument("--nav-seed", type=int, default=0, help="采前导航的随机种子基数 (不同会话给不同机位); 批量时非 0 = 段间按此种子随机变机位")
    ap.add_argument("--nav-run-prob", type=float, default=0.4,
                    help="随机变机位时每段短跑的概率 (0=只转镜头和俯仰, 人物站在崖边等不宜跑的地方用)")
    ap.add_argument("--zoom-in", type=int, default=0, help="进世界后、采集前先把镜头推到最远, 再双指张开拉近这么多小步 (人物放大; 0=不动镜头)")
    ap.add_argument("--pre-tap", action="append", default=[], metavar="X,Y[:秒]",
                    help="进世界并 settle 后、开拍前按顺序执行的归一化点击（可重复，0<=X,Y<=1，可选 :等待秒数默认 2s，供 3D 角色菜单等界面切换）")
    ap.add_argument("--fan", action="store_true", help="采集期间开红魔散热风扇 (/sys/kernel/fan/fan_enable), 收尾还原")
    ap.add_argument("--scene", default="", help="场景标签 (写进 report, 供登记归类)")
    ap.add_argument("--qc", action="store_true", help="批量: 收尾后在节点上逐帧 QC + 生成登记清单 (beauty_batch, 需 numpy/PIL)")
    ap.add_argument("--result-id", default="gi-native-beauty-batch")
    ap.add_argument("--dataset-name", default="原神原生多分辨率 beauty 批量")
    ap.add_argument("--version", default=time.strftime("%Y%m%d"))
    ap.add_argument("--supersedes", default="")
    ap.add_argument("--expect-tiers", type=int, default=4)
    ap.add_argument("--mindiff", type=float, default=1.5, help="批量 QC: 相邻保留帧最小档平均绝对差下限 (低于=同机位静止, 剔除)")
    ap.add_argument("--human-play", action="store_true", help="全生命周期零操控真人游玩模式（自动启用 --manual-entry，含入场、静默采集与收尾还原全程零模拟输入）")
    ap.add_argument("--manual-entry", action="store_true",
                    help="入场阶段零操控：等待进世界期间严禁任何 input/keyevent/sendevent/monkey 输入，未进世界 fail-closed 退出；与 --human-play 联用时覆盖全生命周期")
    ap.add_argument("--play-seconds", type=int, default=1800, help="从交接开始计时的真人游玩秒数（默认 1800）")
    ap.add_argument("--interval", type=float, default=12, help="真人游玩采集间隔秒数（默认 12）")
    ap.add_argument("--max-battery-c", type=float, default=40, help="超过此电池温度暂停采集（默认 40 °C）")
    ap.add_argument("--out", default=None, help="输出根目录（默认 PF_JOB_OUT 或 _runs）；自动建独占 gi_replay_<run_id> 目录")
    ap.add_argument("--run-dir", default=None, help="显式指定本轮独占目录（已存在时拒写，除非传 --resume）")
    ap.add_argument("--resume", default=None, help="显式续采已有归属标记的本轮运行 ID 或目录")
    a = ap.parse_args()
    if a.burst and (not a.beauty or a.batch != 1 or a.sessions or a.human_play or a.probe):
        ap.error("--burst 要 --beauty, 与批量、多会话、真人游玩和探针互斥")
    if a.burst_combat and (not a.burst or a.burst_roam):
        ap.error("--burst-combat 要 --burst, 与 --burst-roam 互斥")
    if a.burst_climb and (not a.burst or a.burst_roam or a.burst_combat):
        ap.error("--burst-climb 要 --burst, 与 --burst-roam、--burst-combat 互斥")
    if a.burst_climb and (not math.isfinite(a.burst_pitch) or not (0.0 <= a.burst_pitch <= CLIMB_PITCH_MAX)
                          or not math.isfinite(a.burst_pan) or not (0.0 <= a.burst_pan <= CLIMB_PAN_MAX)
                          or (a.burst_pan == 0 and a.burst_pitch == 0)
                          or not math.isfinite(a.burst_pan_s) or a.burst_pan_s < CLIMB_SWEEP_MIN_S):
        ap.error(f"--burst-climb 要求 0 <= --burst-pitch <= {CLIMB_PITCH_MAX:g}、"
                 f"0 <= --burst-pan <= {CLIMB_PAN_MAX:g}（不同时为 0）且 --burst-pan-s >= {CLIMB_SWEEP_MIN_S:g}")
    if a.keep_composited_ui and not a.ui_layer:
        ap.error("--keep-composited-ui 需配合 --ui-layer 使用")
    try:
        _parse_pre_taps(a.pre_tap)
    except ValueError as exc:
        ap.error(str(exc))
    a.ui = a.ui or a.ui_layer
    if a.ui and (not a.beauty or a.beauty_stage != "full" or a.probe):
        ap.error("--ui 要 --beauty (full), 不和探针一起用")
    if a.segment_frames < 1 or (a.segment_frames > 1 and (a.batch == 1 or a.burst or not a.beauty)):
        ap.error("--segment-frames 只用于原神 beauty 批量 (--batch K)")
    for value in [a.burst_read] + [
        v.split("=", 1)[1] for v in a.knob
        if v.startswith("framedump_beauty_read=") or v.startswith("debug.knobs.framedump_beauty_read=")
    ]:
        try:
            read_channels(value)
        except ValueError as exc:
            ap.error(str(exc))
    if a.segment_pairs and a.segment_frames < 2:
        ap.error("--segment-pairs 要 --segment-frames 2 及以上")
    if a.ui and a.burst and "ui" not in a.burst_read.split(","):
        a.burst_read += ",ui"
    if a.ui_layer and a.burst and "uimatte" not in a.burst_read.split(","):
        a.burst_read += ",uimatte"
    if a.att_rule is None:
        a.att_rule = "" if a.human_play else "noui=ac24d328:0"
    if a.human_play:
        a.manual_entry = True
        if (a.sessions or a.batch != 1 or a.burst or a.pre_nav or a.probe or a.beauty_stage != "full"
                or a.move not in ("static", "none") or a.pre_tap or a.zoom_in > 0
                or a.roam or a.roam_far or a.revive):
            ap.error("--human-play 为零操控完整成品色采集，与连拍、导航、自动点击/缩放、漫游、多会话和探针互斥")
        if not math.isfinite(a.interval) or a.interval <= 0 or a.play_seconds <= 0 or not math.isfinite(a.max_battery_c):
            ap.error("游玩时长与间隔必须为正，温度必须是有限数值")
        if a.play_seconds + a.enter_timeout + 120 > 3600:
            ap.error("灰层会话上限为 3600 秒，请给进世界和收尾预留时间（游玩秒数 + 进世界超时 + 120 ≤ 3600）")
        a.beauty = True
    if a.manual_entry and a.sessions:
        ap.error("--manual-entry 与 --sessions 多会话冷重启互斥")
    cancelled = threading.Event()
    if a.human_play:
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: cancelled.set())
    with open(a.so, "rb") as _so_fh:
        so_sha256 = __import__("hashlib").sha256(_so_fh.read()).hexdigest()
    mode = "burst" if a.burst else ("human_play" if a.human_play else ("sessions" if a.sessions else ("batch" if a.batch > 1 else "single")))

    def _build_props(base_dir):
        p = {
            "debug.knobs.framedump": "1",
            "debug.knobs.framedump_dir": base_dir,
            "debug.knobs.framedump_n": str(a.n),
            "debug.knobs.framedump_replay_heights": a.heights,
        }
        if a.beauty:
            p["debug.knobs.framedump_replay_beauty"] = "1"
            p["debug.knobs.framedump_beauty_stage"] = a.beauty_stage
        if a.burst:
            p["debug.knobs.framedump_replay_burst"] = str(a.burst)
            p["debug.knobs.framedump_beauty_read"] = a.burst_read
        elif a.ui or a.segment_pairs:   # 成对要运动矢量: 明写 mv, 这一帧没抓到运动矢量 pass 层就算失败
            p["debug.knobs.framedump_beauty_read"] = ("albedo,depth,light,tone,mv" + (",ui" if a.ui else "")
                                                      + (",uimatte" if a.ui_layer else ""))
        else:
            p["debug.knobs.framedump_replay"] = a.sig
        if a.segment_frames > 1:
            p["debug.knobs.framedump_replay_burst"] = str(a.segment_frames)
            if a.ui and (a.tone_check or a.tone_check_at):
                p["debug.knobs.framedump_burst_present"] = "1"
        if a.probe:
            p["debug.knobs.framedump_replay_probe"] = "1"
        if a.atts:
            p["debug.knobs.framedump_replay_atts"] = a.atts
        if a.att_rule:
            p["debug.knobs.framedump_att"] = a.att_rule
        reserved_knobs = {"framedump_dir", "framedump_go"}
        for item in a.knob:
            if "=" not in item:
                raise CaptureRunError(f"invalid --knob {item!r}; expected NAME=VALUE")
            name, value = item.split("=", 1)
            norm = name.strip()
            bare = norm[len("debug.knobs."):] if norm.startswith("debug.knobs.") else norm
            if not norm or any(c.isspace() for c in norm):
                raise CaptureRunError(f"invalid --knob name {name!r}")
            if bare in reserved_knobs:
                raise CaptureRunError(
                    f"--knob {bare} is managed exclusively by gi_replay.py for run isolation and cannot be overridden"
                )
            p[f"debug.knobs.{bare}"] = value
        return p

    try:
        effective_props = {k: v for k, v in _build_props("__RUN_BASE__").items() if k != "debug.knobs.framedump_dir"}
    except CaptureRunError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    a.heights = effective_props.get("debug.knobs.framedump_replay_heights", a.heights)
    if a.burst:
        a.burst_read = effective_props.get("debug.knobs.framedump_beauty_read", a.burst_read)
        try:
            parse_burst_read_channels(a.burst_read)
        except ValueError as exc:
            ap.error(str(exc))
        eff_burst_raw = effective_props.get("debug.knobs.framedump_replay_burst")
        if eff_burst_raw is not None:
            try:
                eff_burst_n = int(eff_burst_raw)
            except ValueError:
                ap.error(f"invalid framedump_replay_burst value: {eff_burst_raw!r}")
            if eff_burst_n <= 0:
                ap.error(f"invalid framedump_replay_burst value: {eff_burst_raw!r}")
            a.burst = eff_burst_n
    capture_meta = {
        "scene": a.scene,
        "heights": a.heights,
        "sig": a.sig,
        "atts": a.atts,
        "att_rule": a.att_rule,
        "effective_props": effective_props,
        "so_sha256": so_sha256,
        "beauty": bool(a.beauty),
        "ui": bool(a.ui),
        "ui_layer": bool(a.ui_layer),
        "keep_composited_ui": bool(a.keep_composited_ui),
        "allow_motion_blur": bool(a.allow_motion_blur),
        "segment_frames": int(a.segment_frames),
        "segment_pairs": bool(a.segment_pairs),
        "probe": bool(a.probe),
        "mode": mode,
    }
    if a.burst:
        capture_meta["burst_read"] = a.burst_read
    if a.beauty:
        capture_meta["beauty_stage"] = a.beauty_stage
    try:
        run = CaptureRun.open(
            out_root=a.out or os.environ.get("PF_JOB_OUT") or os.path.join(ROOT, "_runs"),
            prefix="gi_replay",
            script="gi_replay.py",
            package=a.pkg,
            run_dir=a.run_dir,
            resume=a.resume,
            device_parent=f"/data/data/{a.pkg}/files",
            device_prefix="i3d",
            allow_empty_dir=False,
            metadata=capture_meta,
            allow_resume=(mode in ("batch", "sessions", "human_play")),
        )
    except CaptureRunError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    out = str(run.run_dir)
    dev = ab.Dev(a.serial)
    rec = {"run_id": run.run_id, "pkg": a.pkg, "sig": a.sig, "heights": a.heights, "atts": a.atts, "probe": a.probe, "ui": a.ui,
           "ui_layer": a.ui_layer, "keep_composited_ui": bool(a.keep_composited_ui),
           "manual_entry": bool(a.manual_entry or a.human_play),
           "allow_motion_blur": bool(a.allow_motion_blur), "scene": a.scene,
           "experiment_commit": os.environ.get("PF_EXPERIMENT_COMMIT"),
           "so_sha256": so_sha256, "steps": []}
    run_finalized = False

    def _finish_run(ok, post_commit=None):
        nonlocal run_finalized
        if run_finalized:
            return
        run_finalized = True
        try:
            if run.has_deferred_unwritten_segments:
                run.reconcile_deferred_unwritten_segments(lambda _c: "", writer_stopped=False)
            run.finalize(ok=ok)
            run.write_report(rec)
            if ok and post_commit is not None:
                try:
                    post_commit()
                finally:
                    run.write_report(rec)
        finally:
            run.close()

    try:
        return _main_with_run(a, run, dev, out, rec, cancelled, _build_props, _finish_run)
    finally:
        if not run_finalized:
            _finish_run(ok=False)


def _main_with_run(a, run, dev, out, rec, cancelled, _build_props, _finish_run):
    def step(msg):
        rec["steps"].append({"t": round(time.time(), 1), "msg": msg})
        print(msg, flush=True)
        run.write_report(rec)

    manual_entry = bool(getattr(a, "manual_entry", False) or a.human_play)
    rec["manual_entry"] = manual_entry
    rec["zero_input_scope"] = "full_lifecycle" if a.human_play else ("entry_only" if manual_entry else "none")
    if a.human_play:
        dev = _ZeroInputDevGuard(dev)
        rec["human_play"] = {"duration_s": a.play_seconds, "interval_s": a.interval,
                             "max_battery_c": a.max_battery_c, "closes_game_on_exit": True,
                             "manual_entry": True, "zero_ai_input": True}
        step(f"真人游玩（全生命周期零操控 --manual-entry）{a.play_seconds} 秒，每 {a.interval:g} 秒采一次，电池超过 {a.max_battery_c:g} °C 暂停。"
             "全程不发送任何触控/按键输入，请在游戏启动后手动进入世界；待日志提示「现在可以操作」后开始定时静默采集。")

    m = re.search(r"versionName=(\S+)", _dev_shell(dev, f"dumpsys package {a.pkg} | grep versionName", ok=(0, 1)))
    rec["game_version"] = m.group(1) if m else None
    rec["before"] = {"wm_size": dev.shell("wm size").strip(), "debug.vulkan.layers": dev.prop("debug.vulkan.layers"),
                     "knobs": _dev_shell(dev, "getprop | grep '^\\[debug.knobs' | grep -v ': \\[\\]'", ok=(0, 1)).strip(),
                     "wakefulness": (re.search(r"mWakefulness=(\w+)", dev.shell("dumpsys power")) or [None, None])[1]}
    if rec["before"]["debug.vulkan.layers"] or rec["before"]["knobs"] or "Override" in rec["before"]["wm_size"]:
        step(f"手机上已有层/knobs/wm size 覆盖, 不动: {rec['before']}")
        _finish_run(ok=False)
        return 1
    if _motion_blur_gate_enabled(a):
        mb_ok, mb_info, mb_reason = check_genshin_motion_blur_prefs(dev, a.pkg)
        rec["motion_blur_gate"] = {"passed": mb_ok, "pref": mb_info, "reason": mb_reason}
        if not mb_ok:
            step(f"动态模糊采前硬闸拦截 (fail-closed): {mb_reason}")
            _finish_run(ok=False)
            return 1
        step(f"动态模糊采前硬闸通过: entryType={mb_info.get('entry_type')} index={mb_info.get('index')} custom_grade={mb_info.get('custom_grade')}")
    fan_path = "/sys/kernel/fan/fan_enable"
    if a.fan:
        rec["before"]["fan"] = _dev_su(dev, f"cat {fan_path} 2>/dev/null", check=False).strip()
        if a.human_play and rec["before"]["fan"] not in ("0", "1"):
            step("无法读取风扇原状态，结束真人作业")
            _finish_run(ok=False)
            return 1
    base = run.device_base
    if a.batch > 1 or a.burst:
        note_dump_dirs(rec, base, step)
    session_dir_name = "session" if run.resumed_count == 0 else f"session_r{run.resumed_count}"
    proc, sdir = None, os.path.join(out, session_dir_name)
    if cancelled.is_set():
        _finish_run(ok=False)
        return 130
    result = 1
    created_base = False
    try:
        props = _build_props(base)
        if props.get("debug.knobs.framedump_dir") != base:
            raise CaptureRunError(
                f"framedump_dir ({props.get('debug.knobs.framedump_dir')!r}) does not match run device_base ({base!r})"
            )
        if _dev_su(dev, f"test ! -e {shlex.quote(base)} && echo absent", ok=(0, 1)).strip() != "absent":
            raise RuntimeError(f"设备端采集目录已存在，拒绝复用: {base}")
        created_base = True
        dev.shell("am kill-all" if manual_entry else "input keyevent KEYCODE_WAKEUP; am kill-all")
        dev.shell(f"am force-stop {a.pkg}")
        rec["props"] = props
        rec["heights"] = a.heights
        dev.shell("; ".join(f"setprop {k} {shlex.quote(v)}" for k, v in props.items()))
        # 多会话 (--sessions) 每次冷启动进世界 ~2-3 分钟, 灰层会话上限要够长; 否则默认 1800s
        sess_max = max(1800, a.sessions * 240 + 600) if a.sessions > 0 else 1800
        if a.human_play:
            sess_max = a.play_seconds + a.enter_timeout + 120
        cmd = [PF, "gray-layer", "session", "--mode", "probe", "--package", a.pkg, "--serial", a.serial, "--out", sdir,
               "--so", a.so, "--max-seconds", str(sess_max)]
        proc = subprocess.Popen(cmd, stdout=open(sdir + ".log", "w"), stderr=subprocess.STDOUT, env=ab.SESSION_ENV, pass_fds=lock_fds())
        phase = None
        for _ in range(300):
            if cancelled.wait(2):
                raise _BatchDone(130)
            if proc.poll() is not None:
                break
            code, s = ab.pf_json(PF, "gray-layer", "session-status", "--out", sdir, "--json")
            phase = s.get("phase") if code == 0 else None
            if phase == "ready":
                break
        if phase != "ready":
            raise RuntimeError(f"session not ready (phase={phase}, exit={proc.poll()})")
        if a.fan:
            dev.su(f"echo 1 > {fan_path}")
            step(f"风扇: {rec['before'].get('fan')} -> {_dev_su(dev, f'cat {fan_path} 2>/dev/null', check=False).strip()}")
        if a.sessions > 0:   # 单帧/会话 × N: 自己做每次冷启动+进世界
            result = run_sessions(a, dev, out, base, step, rec, run=run)
            raise _BatchDone(result)
        if a.batch > 1 or a.human_play:
            rec["session_pid"] = _dev_shell(dev, f"pidof {a.pkg}", ok=(0, 1)).strip()
        enter_kw = {
            "cold": False,
            "timeout": a.enter_timeout,
            "log": step,
            "relaunch": 0 if a.batch > 1 or a.human_play else 2,
            "cancelled": cancelled,
            "fail_png": os.path.join(out, "enter_fail.png"),
            "door_png": os.path.join(out, "door.png"),
        }
        if manual_entry:
            enter_kw["allow_input"] = False
        ok, secs, taps = gi_enter.enter_world(a.serial, a.pkg, **enter_kw)
        if manual_entry and taps != 0:
            raise gi_enter.DeviceInputBlockedError(f"manual-entry 零输入模式检测到异常自动点击 (taps={taps})")
        rec["enter"] = {"ok": ok, "seconds": secs, "taps": taps, "manual_entry": manual_entry}
        a.entered_at = time.monotonic()   # 进世界的时刻: --burst-at 从这里算
        if cancelled.is_set():
            raise _BatchDone(130)
        if a.human_play:
            if not ok or not rec["session_pid"]:
                raise RuntimeError("未确认游戏已进世界，结束真人作业")
            result = run_human_play(a, dev, out, base, step, rec, cancelled, run=run)
            raise _BatchDone(result)
        if not ok:
            if manual_entry:
                raise RuntimeError("人工入场模式 (--manual-entry) 未确认游戏已进世界，拒绝执行后续采集或自动操作")
            # enter_world 的 in_world 在「血条残血成细红条 + 白天小地图箭头被冲淡」时会漏判 (真机实测 arrow_px≈56 < 阈值 133)。
            # 本地宽松兜底: 重新截一张, 血条命中 >=3 或小地图箭头 >=30 (登录/加载页箭头≈0) 就当在世界里, 不动 gi_enter。
            shot = gi_enter.raw_shot(a.serial)
            lgood = sum(1 for fx, fy in gi_enter.HP_POINTS_WIDE
                        for (r, g, b) in [gi_enter.pixel(shot, fx, fy)]
                        if (g > 180 and 100 < r < 200 and b < 100) or (r > 220 and g < 130 and b < 130)) if shot else 0
            lap = gi_enter.arrow_px(shot) if shot else 0.0
            rec["enter"]["lenient"] = {"hp_good": lgood, "arrow_px": round(lap, 1)}
            # in_world 检测对本号常双失手 (残血 50/912 细红条采样落空 + 白天小地图箭头冲淡), 但角色其实在世界。
            # 不再硬门: 只要前台是游戏就继续抓 —— 真不在世界 (loading/login) 则 beauty pass 不渲染 → no_capture, 不产坏帧。
            fg = gi_enter.focus(a.serial)
            if shot and (lgood >= 2 or lap >= 15):
                step(f"enter_world 漏判, 宽松兜底判在世界 (hp_good={lgood} arrow_px={lap:.0f})")
            elif a.pkg in fg:
                step(f"enter 检测不到在世界 (hp={lgood} arrow={lap:.0f}) 但前台是游戏, 仍尝试抓 (不在世界→no_capture)")
            else:
                raise RuntimeError(f"没进世界且前台不是游戏 ({fg[-80:]})")
        time.sleep(a.settle)
        if a.zoom_in > 0:
            rec["zoom_in"] = zoom_in(a.serial, a.zoom_in, out)
            step(f"镜头先推到最远, 再双指张开拉近 {a.zoom_in} 步 ({rec['zoom_in']['device']})")
            time.sleep(2)
        pre_taps = _parse_pre_taps(getattr(a, "pre_tap", None))
        if pre_taps:
            w_, h_ = LAND
            rec["pre_taps"] = []
            for fx, fy, wait_s in pre_taps:
                tx, ty = int(fx * w_), int(fy * h_)
                subprocess.run(
                    ["adb", "-s", a.serial, "shell", f"input tap {tx} {ty}"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, pass_fds=lock_fds(), timeout=30,
                )
                rec["pre_taps"].append({"fx": fx, "fy": fy, "x": tx, "y": ty, "wait_s": wait_s})
                step(f"采前点击 ({fx:.3f}, {fy:.3f}) -> ({tx}, {ty}), 等待 {wait_s:g}s")
                if wait_s > 0:
                    time.sleep(wait_s)
        gi_enter.save_png(a.serial, os.path.join(out, "shot.png"))
        if a.batch > 1:
            result = run_batch(a, dev, out, base, step, rec, run=run)
            raise _BatchDone(result)
        if a.burst:
            result = run_burst(a, dev, out, base, step, rec, run=run)
            raise _BatchDone(result)
        # 采前导航 (单帧/会话跨会话场景覆盖): 本会话新鲜进世界后移到不同机位再抓; 位置跨会话持久 → 累积覆盖
        if a.pre_nav > 0 and not a.probe:
            for k in range(a.pre_nav):
                try:
                    navigate_between(a.serial, LAND, a.nav_seed * 13 + k)
                except Exception as e:
                    step(f"采前导航异常: {e}")
            time.sleep(2)
            okl, hp, ap = lenient_in_world(a.serial)
            rec["pre_nav"] = {"steps": a.pre_nav, "seed": a.nav_seed, "in_world": okl, "hp": hp, "arrow": ap}
            step(f"采前导航 {a.pre_nav} 步完成 (hp={hp} arrow={ap}, 检测不到也继续抓)")
        label = "replay_probe" if a.probe else "replay"
        dev_label = run.device_segment_label(label)
        seg = f"{base}/{dev_label}"
        run.mark_device_segment_pending(label, seg, local_dir=os.path.join(out, label))
        mover = Mover(a.serial, a.move) if a.move != "none" else None
        if mover:
            mover.__enter__()
            time.sleep(2)
        dev.shell(f"setprop debug.knobs.framedump_go {dev_label}")
        # beauty probe 等 beauty.json; 单 pass replay 等 replay.json; 其余探针等 summary.json。summary 出现=段已结束(兜底)。
        want = "beauty.json" if (a.beauty and a.probe) else ("replay.json" if not a.probe else "summary.json")
        beauty_inject = a.beauty and not a.probe
        done, names = False, ""
        for _ in range(a.n // 20 + 180):
            names = _dev_su(dev, f"ls {seg} 2>/dev/null", check=False)
            # beauty 注入: 读回文件 (f*_replay_*_a*) 一旦出现即算完成 (layer 的 replay.json 写入有时滞后)
            if beauty_inject and "_replay_" in names:
                done = True
                time.sleep(3)
                break
            if want in names or "summary.json" in names or "refused.json" in names:
                done = want in names
                if done or (a.probe and "summary.json" in names):
                    break
            time.sleep(1)
        # 探针: 多等一会儿让 summary 写完; 重放: replay.json 出了就停
        time.sleep(2)
        if mover:
            mover.__exit__()
        probe_ok, allf = probe_device_segment_files(lambda c: _dev_su(dev, c, timeout=120), seg)
        if not probe_ok:
            run.fail_device_segment(label, "cannot confirm device segment contents (ls probe failed)")
            raise RuntimeError(f"{label}: failed to list device segment {seg}")
        rec["seg_files"] = len(allf)
        sdir_out = str(run.reserve_segment_dir(label))
        # 选择要拉的文件: 所有 json/csv + 所有 replay 输出; 参考帧(present/noui/depth)只取 replay 命中帧 + 兜底一帧, 避免整段几百个 raw
        rep_frame = None
        rj = [x for x in allf if x == "replay.json"]
        if rj:
            b = pull_bytes(a.serial, f"{seg}/replay.json", timeout=120)
            if b:
                open(os.path.join(sdir_out, "replay.json"), "wb").write(b)
                try:
                    rep_frame = json.load(open(os.path.join(sdir_out, "replay.json"))).get("frame")
                except Exception:
                    pass
        want = [x for x in allf if x.endswith((".json", ".csv")) or "_replay_" in x]
        ref_frames = set()
        if rep_frame is not None:
            ref_frames.add(f"f{int(rep_frame):010d}")
        # 兜底: 段中间一帧的参考图
        present = sorted(x for x in allf if re.match(r"f\d+\.raw$", x))
        if present:
            ref_frames.add(present[len(present) // 2][:11])
        for x in allf:
            if re.match(r"f\d+(_noui|_depth)?\.raw$", x) and x[:11] in ref_frames:
                want.append(x)
        want_unique = list(dict.fromkeys(want))
        pulled = []
        for f in want_unique:
            b = pull_bytes(a.serial, f"{seg}/{f}", timeout=600)
            if b:
                open(os.path.join(sdir_out, os.path.basename(f)), "wb").write(b)
                pulled.append((f, len(b)))
        rec["pulled"] = pulled
        want_sha = None
        if want_unique:
            try:
                want_sha = device_sha256_files(lambda c: dev.su(c, timeout=600), seg, want_unique)
                want_sizes = {}
                for name in want_unique:
                    sz = _fixed_4bpp_raw_size(name)
                    if sz is not None:
                        want_sizes[name] = sz
                verify_pulled_files(sdir_out, want_unique, expected_sizes=want_sizes, expected_sha256=want_sha)
            except Exception as exc:
                run.fail_device_segment(label, str(exc))
                raise
        for jf in ("session.json", "summary.json", "replay.json", "beauty.json"):
            p = os.path.join(sdir_out, jf)
            if os.path.exists(p):
                try:
                    rec[jf.replace(".json", "")] = json.load(open(p))
                except Exception as e:
                    rec[jf] = f"parse_error: {e}"
        if not a.probe and isinstance(rec.get("replay"), dict) and "frame" in rec["replay"]:
            try:
                rep_doc = rec["replay"]
                listed_hint = rep_doc.get("files") if isinstance(rep_doc.get("files"), list) else []
                missing_in_dir = [n for n in listed_hint if n not in set(allf)]
                if missing_in_dir:
                    raise CaptureRunError(
                        f"{label}: replay.json references files missing from device directory listing: {missing_in_dir[:8]}"
                    )
                missing_req_meta = [m for m in ("summary.json", "index.csv") if m not in allf]
                if missing_req_meta:
                    raise CaptureRunError(
                        f"{label}: confirmed device listing missing required metadata {missing_req_meta} (ls={allf[:12]})"
                    )
                if listed_hint and (want_sha is None or not set(listed_hint) <= set(want_sha)):
                    dev_sha = device_sha256_files(lambda c: dev.su(c, timeout=600), seg, listed_hint)
                else:
                    dev_sha = want_sha
                listed_raws = _verify_staged_replay_files(sdir_out, rep_doc, label, expected_sha256=dev_sha)
                if _motion_blur_gate_enabled(a):
                    mb_why = tonemap_motion_blur_problem(rep_doc)
                    if mb_why:
                        raise CaptureRunError(f"{label}: {mb_why}")
                sum_p = os.path.join(sdir_out, "summary.json")
                verify_segment_metadata(
                    sdir_out,
                    label,
                    int(rep_doc["frame"]),
                    dev_label=dev_label,
                    require_last_frame=False,
                    require_summary_fields=True,
                    require_index=True,
                    dir_names=allf,
                    expected_files=listed_raws,
                )
                file_digests = run.record_frame(
                    int(rep_doc["frame"]),
                    segment=label,
                    replay_path=os.path.join(sdir_out, "replay.json"),
                    raw_paths=[os.path.join(sdir_out, name) for name in listed_raws],
                    summary_path=sum_p if os.path.isfile(sum_p) else None,
                    diagnostic=bool((rep_doc.get("passes") or {}).get("tone_check")),
                )
                for extra_name in want_unique:
                    if extra_name not in ("replay.json", "summary.json") and extra_name not in listed_raws:
                        ep = os.path.join(sdir_out, extra_name)
                        if os.path.isfile(ep):
                            run.record_file(ep, kind="metadata" if extra_name.endswith((".json", ".csv")) else "artifact")
                run.write_manifest(status="in_progress")
                run.complete_device_segment(label)
                rec["frames"] = [{
                    "segment": label,
                    "device_segment": dev_label,
                    "frame": int(rep_doc["frame"]),
                    "replay": rep_doc,
                    "files": file_digests,
                }]
            except Exception as exc:
                run.fail_device_segment(label, str(exc))
                raise
        elif a.probe:
            req_probe = "beauty.json" if a.beauty else "summary.json"
            sum_obj = rec.get("summary")
            beauty_obj = rec.get("beauty")
            probe_meta_ok = (
                req_probe in allf
                and "summary.json" in allf
                and isinstance(sum_obj, dict)
                and not sum_obj.get("err")
                and (not a.beauty or (isinstance(beauty_obj, dict) and bool(beauty_obj.get("beauty_probe"))))
                and (not (sum_obj.get("captured") or 0) or "index.csv" in allf)
            )
            if done and want_unique and has_device_capture_files(want_unique) and probe_meta_ok:
                for pname in want_unique:
                    run.record_file(os.path.join(sdir_out, pname), kind="probe")
                run.write_manifest(status="in_progress")
                run.complete_device_segment(label, allow_unrecorded=True)
            elif not has_device_capture_files(allf):
                for pname in want_unique:
                    run.record_file(os.path.join(sdir_out, pname), kind="probe")
                if want_unique:
                    run.write_manifest(status="in_progress")
                run.defer_unwritten_device_segment(
                    label,
                    "probe incomplete (no probe outputs yet); awaiting post-stop confirmation",
                )
            else:
                run.fail_device_segment(
                    label,
                    f"incomplete/unverified probe device files remain (done={done}; req={req_probe}; ls={allf[:12]})",
                )
        else:
            if not done and not has_device_capture_files(allf):
                run.defer_unwritten_device_segment(label, "single-frame empty; awaiting post-stop confirmation")
            else:
                run.fail_device_segment(label, f"incomplete device segment (done={done}; ls={allf[:12]})")
        # 从灰层 marker 读 replay 段 (recorded_cmds/done) —— 红魔 logcat 是空的, 不能靠它
        marker = ""
        for mf in sorted(__import__("glob").glob(os.path.join(sdir, "**", "output-*.raw"), recursive=True)):
            try:
                marker = open(mf, "rb").read().decode("utf-8", "replace")
            except Exception:
                pass
        mm = re.search(r'"replay":\{[^{]*?"recorded_cmds":(\d+)[^{}]*(?:,"last":\{[^{}]*\})?\}', marker)
        rec["replay_marker"] = mm.group(0)[:800] if mm else None
        rec["recorded_cmds"] = int(mm.group(1)) if mm else None
        last = re.search(r'"last":(\{[^{}]*\})', marker)
        if last:
            try:
                rec["replay_last"] = json.loads(last.group(1))
            except Exception:
                rec["replay_last"] = last.group(1)
        # 判成功
        if a.beauty and a.probe:
            bj = rec.get("beauty")
            result = 0 if isinstance(bj, dict) and bj.get("beauty_probe") else 1
            if isinstance(bj, dict):
                step(f"beauty probe: gbuf_hits={bj.get('light_gbuf_hits')} taa_hits={bj.get('tone_taa_hits')} "
                     f"taa_found={bj.get('taa_out', {}).get('found')} roles(gbuf/light/tone)="
                     f"{bool(bj.get('gbuf'))}/{bool(bj.get('light'))}/{bool(bj.get('tone'))}")
        elif a.probe:
            result = 0 if (rec.get("recorded_cmds") or 0) > 0 else 1
        else:
            result = 0 if done and any("_replay_" in f for f, _ in pulled) else 1
        step(f"{label}: done={done} pulled={len(pulled)} recorded_cmds={rec.get('recorded_cmds')} result={result}")
    except _BatchDone as bd:
        result = bd.result
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        step(rec["error"])
        result = 1
    finally:
        cleanup_errors = []

        def run_cleanup(name, fn, default=None):
            try:
                return fn()
            except Exception as exc:
                cleanup_errors.append(f"{name}: {type(exc).__name__}: {exc}")
                return default

        session_stopped = (proc is None)
        if proc:
            try:
                if proc.poll() is None:
                    if a.human_play and cancelled.is_set():
                        # The gray session handles SIGINT by restoring its own device state.
                        proc.send_signal(signal.SIGINT)
                    else:
                        ab.session_action(PF, sdir, "stop")
                try:
                    wait_rc = proc.wait(timeout=300)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    wait_rc = proc.wait(timeout=60)
                session_stopped = (wait_rc is not None)
            except Exception as exc:
                cleanup_errors.append(f"stop_session: {type(exc).__name__}: {exc}")
                step(f"会话停止异常: {exc}")
                session_stopped = False
        if run.has_deferred_unwritten_segments:
            writer_stopped = session_stopped and confirm_process_stopped(dev.shell, a.pkg, force_stop=True)
            if not writer_stopped:
                run_cleanup("force_stop_fallback", lambda: dev.shell(f"am force-stop {a.pkg}"))
        else:
            run_cleanup("force_stop", lambda: dev.shell(f"am force-stop {a.pkg}"))
            writer_stopped = session_stopped and not cleanup_errors
        run.reconcile_deferred_unwritten_segments(
            lambda c: _dev_su(dev, c, timeout=60),
            writer_stopped=writer_stopped,
        )
        burst_finished = None
        burst_verified_clean = False
        if rec.get("burst", {}).get("seg"):   # 连拍段在会话结束、游戏关掉之后才拉回并本地核验，核验通过才删设备原件
            try:
                burst_pull(a, dev, out, rec["burst"], step, run=run)
            except Exception as e:
                rec["burst"]["pull_error"] = f"{type(e).__name__}: {e}"
                run.fail_device_segment("burst", rec["burst"]["pull_error"])
                step(f"连拍拉回失败: {rec['burst']['pull_error']}")
            else:
                try:
                    burst_finished = burst_finish(a, out, rec["burst"], step, run=run, dev=dev)
                except Exception as e:
                    burst_finished = 1
                    rec["burst"]["verify_error"] = f"{type(e).__name__}: {e}"
                    step(f"连拍本地校验异常: {rec['burst']['verify_error']}")
                if (
                    not rec["burst"].get("problems")
                    and not rec["burst"].get("verify_error")
                    and rec["burst"].get("captured", 0) > 0
                    and rec["burst"].get("verified_device_files")
                ):
                    burst_verified_clean = True
                    try:
                        run.complete_device_segment(
                            "burst",
                            lambda: _remove_verified_device_dir(
                                dev, rec["burst"]["seg"], rec["burst"]["verified_device_files"]
                            ),
                        )
                    except Exception as exc:
                        burst_verified_clean = False
                        err_msg = f"remove_burst_seg: {exc}"
                        cleanup_errors.append(err_msg)
                        rec["burst"]["verify_error"] = err_msg
                        run.fail_device_segment("burst", err_msg)
                        step(f"连拍删段失败，已保留设备原件: {err_msg}")
                    else:
                        if not run.should_preserve_device_base:
                            rec["_preserve_device_files"] = False
                elif "verify_error" not in rec["burst"]:
                    rec["burst"]["verify_error"] = "burst validation failed; device originals preserved"
                    run.fail_device_segment("burst", rec["burst"]["verify_error"])
                    step(rec["burst"]["verify_error"])
                else:
                    run.fail_device_segment("burst", rec["burst"]["verify_error"])
        preserve_device = bool(rec.pop("_preserve_device_files", False)) or run.should_preserve_device_base
        chk_cleanup = Answered(dev)
        props_out = run_cleanup("getprop_cleanup", lambda: chk_cleanup.shell("getprop"), default="") or ""
        active_knobs = re.findall(r"^\[(debug\.knobs\.[^\]]+)\]: \[.+\]$", props_out, re.M)
        if active_knobs:
            run_cleanup("clear_knobs", lambda: dev.shell("; ".join(f"setprop {shlex.quote(k)} ''" for k in active_knobs)))
        if a.fan and rec["before"].get("fan") in ("0", "1"):
            run_cleanup("restore_fan", lambda: dev.su(f"echo {rec['before']['fan']} > {fan_path}"))
    if not a.human_play:
        run_cleanup("keyevent_home", lambda: dev.shell("input keyevent KEYCODE_HOME"))
    if rec["before"]["wakefulness"] != "Awake":
        run_cleanup("restore_sleep", lambda: dev.shell("cmd power sleep" if a.human_play else "input keyevent KEYCODE_SLEEP"))
    if not a.human_play or rec["before"]["wakefulness"] != "Awake":
        time.sleep(2)
    chk = Answered(dev)

    def _check_layer_absent():
        libs = chk.su(f"ls -d /data/app/*/{a.pkg}-*/lib/arm64").split()
        if not libs:
            raise RuntimeError(f"未找到应用库目录: {a.pkg}")
        has_so = any("libVkLayer_refknobs" in n for d in libs for n in chk.su(f"ls {shlex.quote(d)}").split())
        dv = chk.prop("debug.vulkan.layers")
        return (not has_so and dv == ""), {"so_present": has_so, "debug.vulkan.layers": dv}

    layer_res = run_cleanup("layer_absent", _check_layer_absent, default=(False, {}))
    layer_ok, info = layer_res if isinstance(layer_res, tuple) and len(layer_res) == 2 else (False, {})
    focus_out = run_cleanup("focus", lambda: gi_enter.focus(a.serial), default="") or ""
    wm_out = (run_cleanup("wm_size", lambda: chk.shell("wm size"), default="") or "").strip()
    gp_after = run_cleanup("getprop_after", lambda: chk.shell("getprop"), default="") or ""
    pid_after = (run_cleanup("pidof_after", lambda: chk.shell(f"pidof {a.pkg}", ok=(0, 1)), default="") or "").strip()
    rec["restore"] = {"focus": focus_out[-160:], "wm_size": wm_out,
                      "layer_removed": layer_ok, "layer_info": info,
                      "knobs_left": re.findall(r"^\[(debug\.knobs\.[^\]]+)\]: \[.+\]$", gp_after, re.M),
                      "output_dir_left": "",
                      "game_running": bool(pid_after)}
    if a.fan:
        rec["restore"]["fan"] = (run_cleanup("fan_after", lambda: chk.su(f"cat {fan_path} 2>/dev/null"), default="") or "").strip()
    pre_base_ok = bool(not cleanup_errors and layer_ok and not rec["restore"]["knobs_left"]
                       and "Override" not in rec["restore"]["wm_size"] and not rec["restore"]["game_running"])
    if a.human_play:
        play = rec["human_play"]
        play.setdefault("end_reason", "cancelled" if cancelled.is_set() else "error")
        power_after = run_cleanup("dumpsys_power_after", lambda: chk.shell("dumpsys power"), default="") or ""
        after = re.search(r"mWakefulness=(\w+)", power_after)
        rec["restore"]["wakefulness"] = after.group(1) if after else None
        pre_base_ok &= (bool(after) and (after.group(1) == "Awake") == (rec["before"]["wakefulness"] == "Awake")
                        and (not a.fan or rec["restore"]["fan"] == rec["before"]["fan"]))
    if created_base:
        if not preserve_device and (not pre_base_ok or result != 0) and run.has_new_attempt_frames:
            preserve_device = True
            run.preserve_device_base_fallback("device restore verification failed; preserving device base")
        if preserve_device:
            rec["preserved_device_dir"] = base
            if isinstance(rec.get("burst"), dict) and rec["burst"].get("seg"):
                rec["burst"]["preserved_device_dir"] = rec["burst"]["seg"]
        else:
            if a.burst:
                def _remove_burst_base():
                    qbase = shlex.quote(base)
                    out_rm = _dev_su(dev, f"( [ ! -e {qbase} ] || rmdir {qbase} ) && echo {_RM_OK_TOKEN}", timeout=60) or ""
                    if _RM_OK_TOKEN not in out_rm.splitlines():
                        raise RuntimeError(f"rmdir {base} failed: {out_rm[-200:]!r}")

                run_cleanup("remove_base", _remove_burst_base)
            else:
                run_cleanup("remove_base", lambda: dev.su(f"rm -rf {shlex.quote(base)}"))
    dir_left = (run_cleanup("ls_base_after", lambda: chk.su(f"if [ -e {shlex.quote(base)} ]; then echo {shlex.quote(base)}; fi"), default="") or "").strip()
    rec["restore"]["output_dir_left"] = dir_left
    base_ok = preserve_device or (not dir_left)
    rec["restore"]["ok"] = bool(pre_base_ok and not cleanup_errors and base_ok)
    if cleanup_errors:
        rec["cleanup_errors"] = cleanup_errors
        rec["restore"]["error"] = "; ".join(cleanup_errors)
    step("收尾完成")
    print(json.dumps(rec["restore"], ensure_ascii=False))
    burst_dir = os.path.join(out, "burst")
    if a.burst and rec.get("burst", {}).get("seg"):   # 设备已还原, 只读本地文件
        finished = 1 if rec["burst"].get("pull_error") else (burst_finished if burst_finished is not None else rec["burst"].get("finish_rc", 1))
        result = result or finished
    if a.burst and a.burst_check and os.path.isfile(os.path.join(burst_dir, "burst_manifest.json")):
        started = time.monotonic()
        check = os.path.join(burst_dir, "mv_check.json")
        done = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "gi_mv_check.py"),
                               burst_dir, "--stride", str(a.burst_check), "--json", check],
                              capture_output=True, text=True, timeout=3600)
        rec["burst_check"] = {"stride": a.burst_check, "seconds": round(time.monotonic() - started, 1), "exit": done.returncode,
                              "summary": done.stdout.splitlines()[0] if done.stdout else done.stderr[-400:]}
        step(f"连拍检验 (每 {a.burst_check} 对查一对, {rec['burst_check']['seconds']} 秒): {rec['burst_check']['summary']}")
    if run.should_preserve_device_base and result == 0:
        result = 1
    burst_early_verified = bool(
        burst_verified_clean
        and not rec.get("burst", {}).get("pid_changed")
        and not rec.get("burst", {}).get("input_error")
        and rec.get("burst", {}).get("summary", {}).get("err") in (None, "", "stopped_by_request")
    )
    run_ok = bool((result == 0 or burst_early_verified) and bool(rec["restore"]["ok"]) and not run.should_preserve_device_base)

    def _post_commit_qc():
        # 批量/多会话/单帧: 仅在本次采集/续采已最终提交后, 按 capture_manifest.json 逐帧 QC 并原子替换 batch_qc
        if not a.qc or not run.frames:
            return
        if not any(info.get("kind") == "raw" for info in run.files.values()):
            return
        _rdir = rec.get("sessions", {}).get("replay_dir") or rec.get("batch", {}).get("replay_dir") or os.path.join(out, "replay")
        qc_stage = None
        try:
            import beauty_batch, shutil as _shutil
            rdir = _rdir
            jobid = os.environ.get("PF_JOB_ID") or "SELF"
            real_out = os.path.realpath(out)
            run_rel = None
            for cand_root in (os.environ.get("PF_JOB_OUT"), a.out):
                if not cand_root:
                    continue
                real_root = os.path.realpath(cand_root)
                try:
                    rel = os.path.relpath(real_out, real_root).replace(os.sep, "/")
                except ValueError:
                    rel = None
                if rel and rel != "." and rel != ".." and not rel.startswith("../"):
                    run_rel = rel
                    break
            if run_rel is None:
                run_rel = beauty_batch._infer_run_job_prefix(real_out, rdir, None, job=jobid)
            jobsub = f"{run_rel}/replay"
            # 写到 $PF_JOB_OUT/batch_qc (已知顶层路径, 便于 `pf-node out <job> batch_qc` 只下这一小块)
            qc_out = os.path.join(out, "batch_qc")
            qc_stage = tempfile.mkdtemp(prefix=".batch_qc_stage_", dir=out)
            summary, _res_m, _ds_m = beauty_batch.qc_and_manifest(
                rdir, qc_stage, jobid, a.scene, a.result_id, a.dataset_name, a.version,
                supersedes=(a.supersedes or None), expect_tiers=a.expect_tiers, mindiff=a.mindiff,
                jobsub=jobsub, run_dir=out,
            )
            # 把最小档 tonemapped 拷进 batch_qc (仅从本轮已核验清单取文件, 跨帧覆盖去重用)
            for rel in sorted(run.files):
                if run.files[rel].get("kind") == "raw" and re.fullmatch(r"f\d+_replay_t_a0_\d+x540\.raw", os.path.basename(rel)):
                    _shutil.copy(os.path.join(out, rel), qc_stage)
                    break
            qc_stage = _atomic_publish_dir(qc_stage, qc_out)
            if qc_stage and os.path.exists(qc_stage):
                _shutil.rmtree(qc_stage, ignore_errors=True)
                qc_stage = None
            rec["batch_qc"] = summary["aggregate"]
            step(f"批量 QC: 保留 {summary['aggregate']['frames_kept']}/{summary['aggregate']['frames_total']} 帧, "
                 f"档 {summary['aggregate']['tiers']}, 通道 {summary['aggregate']['channels']}")
        except Exception as e:
            rec["batch_qc_error"] = f"{type(e).__name__}: {e}"
            step(rec["batch_qc_error"])
        finally:
            if qc_stage and os.path.exists(qc_stage):
                import shutil as _shutil_cleanup
                _shutil_cleanup.rmtree(qc_stage, ignore_errors=True)

    _finish_run(ok=run_ok, post_commit=_post_commit_qc if (run_ok and a.qc) else None)
    if not rec["restore"]["ok"]:
        return 2
    return result


if __name__ == "__main__":
    sys.exit(main())
