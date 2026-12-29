"""gi_enter.py — 原神冷启动进世界, 不靠 OCR (中心节点是 Linux, phonefarm onboard 的 OCR 只能在 macOS 上编)。

判据只有一个: 角色血条左段有颜色 (原神 7.2, 横屏比例坐标 x=0.405..0.46, y=0.918; 血多时绿 150,215,34, 血少时红 255,90,90)。
没进世界就每 --tap-every 秒点一下屏幕中央: 门口「点击进入」点哪里都进; 资源下载页、白色加载页、世界里点中央都无害。
只在前台窗口是游戏时才点 (红魔的游戏空间、系统弹窗会抢前台, 盲点会点进别的应用); 游戏不在前台就拉回来, 进程没了就重新启动 (最多 --relaunch 次)。
截图用 screencap 的原始 RGBA (不解码 PNG), 一张 13 MB, 取几个像素。
"""
import os
import re
import struct
import subprocess
import time


class DeviceInputBlockedError(RuntimeError):
    """Raised fail-closed when zero-input / --manual-entry mode encounters a device input command."""


_FORBIDDEN_INPUT_RE = re.compile(
    r"""(?:^|[;&|(\n'"`]\s*|\bsu\s+(?:-\w+\s+)*|\bshell\s+)(?:(?:(?:/system)?/bin/)?(?:input|sendevent|monkey)\b)""",
    re.IGNORECASE,
)


def contains_device_input(cmd):
    """Return True if a shell command string or adb argv attempts to inject touch/key/sendevent input."""
    if isinstance(cmd, (list, tuple)):
        parts = [str(x) for x in cmd]
        if "shell" in parts:
            idx = parts.index("shell")
            payload = " ".join(parts[idx + 1:])
        else:
            payload = " ".join(parts)
    else:
        payload = str(cmd or "")
    return bool(_FORBIDDEN_INPUT_RE.search(payload))

HP_POINTS = [(0.43, 0.918), (0.44, 0.918), (0.45, 0.918), (0.46, 0.918)]
MINIMAP_C = (0.125, 0.144)    # 小地图圆心 = 角色箭头的位置 (横屏比例坐标, 红魔 2688x1216 实测), gi_nav.MINIMAP 也用它;
                              # 原来的 0.109 偏左约 0.036H, 只框到箭头左缘, 夜间门口的青色云会超过它


def _lock_fds():
    return tuple(int(fd) for fd in os.environ.get("PF_LOCK_FDS", "").split(",") if fd)


def raw_shot(serial, timeout=60):
    """(w, h, rgba bytes); 头部长度按 总长 - w*h*4 算 (安卓版本不同是 12 或 16 字节)。"""
    b = subprocess.run(["adb", "-s", serial, "exec-out", "screencap"], capture_output=True, timeout=timeout,
                       pass_fds=_lock_fds()).stdout
    if len(b) < 16:
        return None
    w, h = struct.unpack("<II", b[:8])
    head = len(b) - w * h * 4
    if w == 0 or h == 0 or head not in (12, 16):
        return None
    return w, h, memoryview(b)[head:]


def pixel(shot, fx, fy):
    """横屏比例坐标取像素; 截图是竖屏时按顺时针转 90 度后的横屏坐标换算 (红魔横屏游戏时 screencap 是横的)。"""
    w, h, px = shot
    if w >= h:
        x, y = int(fx * (w - 1)), int(fy * (h - 1))
    else:
        x, y = int((1 - fy) * (w - 1)), int(fx * (h - 1))
    o = (y * w + x) * 4
    return px[o], px[o + 1], px[o + 2]


# On ultrawide layouts a nearly empty health bar can fit entirely between x=0.42 and 0.43.
HP_POINTS_WIDE = [(x, 0.918) for x in (0.405, 0.41, 0.415, 0.42, 0.422, 0.424, 0.426, 0.428, 0.43, 0.44, 0.45, 0.46)]


def arrow_px(shot):
    """小地图圆心附近饱和纯青 (角色箭头) 的像素数, 按全分辨率折算。
    箭头是一小块孤立的青色, 外面一圈 (到 2 倍半径) 是地图; 夜间门口的青色云飘到这里时外圈也是青的, 那就不是箭头, 记 0
    (12-10 实测: 世界里箭头 400–520、外圈 ≤17; 门口云框内 189–1920、外圈 824–4341)。"""
    w, h, _ = shot
    W, H = max(w, h), min(w, h)
    cx, cy, ra = MINIMAP_C[0] * W, MINIMAP_C[1] * H, 0.03 * H
    step, n, ring = max(1, int(H / 540)), 0, 0
    for y in range(int(cy - 2 * ra), int(cy + 2 * ra), step):
        for x in range(int(cx - 2 * ra), int(cx + 2 * ra), step):
            r, g, b = pixel(shot, x / (W - 1), y / (H - 1))
            if r < 80 and g > 180 and b > 225:
                if abs(x - cx) < ra and abs(y - cy) < ra:
                    n += 1
                else:
                    ring += 1
    return 0 if ring * 4 > n else n * step * step


def in_world(shot):
    """血条在就是在大世界里: 血多时是绿的 (150,215,34), 血少时是红的 (255,90,90), 从左端 0.40 开始填。
    血只剩百分之几时红条短到采样点都落空, 这时看小地图上的角色箭头。"""
    if not shot:
        return False
    good = 0
    for fx, fy in HP_POINTS_WIDE:
        r, g, b = pixel(shot, fx, fy)
        good += (g > 180 and 100 < r < 200 and b < 100) or (r > 220 and g < 130 and b < 130)
    if good >= 3:
        return True
    return arrow_px(shot) >= 0.1 * (0.03 * min(shot[0], shot[1])) ** 2


def save_png(serial, path):
    png = subprocess.run(["adb", "-s", serial, "exec-out", "screencap -p"], capture_output=True, timeout=60,
                         pass_fds=_lock_fds()).stdout
    with open(path, "wb") as f:
        f.write(png)
    return path


def focus(serial):
    out = subprocess.run(["adb", "-s", serial, "shell", "dumpsys window | grep -m1 mCurrentFocus"], capture_output=True, text=True,
                         timeout=30, pass_fds=_lock_fds()).stdout
    return out.strip()


LOGIN_BTN = (0.50, 0.61)   # 米哈游 SDK 登录框 (已记住的账号) 的「进入游戏」按钮中心 (红魔 2688x1216 实测)


def sdk_login(shot):
    """米哈游 SDK 的登录框: 白框里一条深灰 (57,59,64) 的宽按钮「进入游戏」(x 0.345–0.655, y 0.56–0.66)。
    登录失效以后 (12-11 「网络响应超时, 是否重新登录」之后) 冷启动先出这个框, 点屏幕中间点不到按钮。
    只认这个框: 同一个 SdkActivity 里的协议、隐私弹窗不点。"""
    dark = all(max(abs(a - b) for a, b in zip(pixel(shot, x, y), (57, 59, 64))) <= 12
               for x in (0.36, 0.42, 0.58, 0.64) for y in (0.58, 0.64))
    return dark and all(min(pixel(shot, x, y)) >= 245 for x, y in ((0.32, 0.61), (0.68, 0.61), (0.5, 0.52), (0.5, 0.73)))


def enter_world(serial, pkg, cold=True, timeout=900, tap_every=6.0, first_tap_after=20.0, log=print, fail_png=None, relaunch=2, cancelled=None,
                door_png=None, allow_input=True):
    """冷启动 (cold) 或接着当前画面进世界。返回 (ok, 秒数, 点了几下)。连续两次看到血条才算进了。
    door_png: 第一次点屏幕前存一张截图 (门口/检查更新页, 左下角是客户端资源版本串)。
    allow_input=False (--manual-entry): 严格零触控/零按键/零强抢前台模式，仅被动等待真人手动进世界。"""
    def sh(c, check=True, ok=(0,)):
        if not allow_input and contains_device_input(c):
            raise DeviceInputBlockedError(f"manual-entry 零输入模式禁止执行触控/按键命令: {c!r}")
        r = subprocess.run(["adb", "-s", serial, "shell", c], capture_output=True, text=True, timeout=60,
                           pass_fds=_lock_fds())
        if check and r.returncode not in ok:
            raise RuntimeError(f"adb shell 失败 ({r.returncode}): {c}\n{r.stderr.strip()}")
        return r.stdout
    launch = lambda: sh(f"monkey -p {pkg} -c android.intent.category.LAUNCHER 1")
    t0 = time.time()
    if allow_input:
        sh("input keyevent KEYCODE_WAKEUP")
        if cold:
            sh(f"am force-stop {pkg}")
            time.sleep(1)
            launch()
        elif not sh(f"pidof {pkg}", ok=(0, 1)).strip():
            launch()
    else:
        log("人工入场模式 (--manual-entry): 零自动触控/按键输入，请在真机手动进入游戏世界")
        if cold:
            sh(f"am force-stop {pkg}")
            time.sleep(1)
    seen, taps, last_tap, launches, away = 0, 0, 0.0, 0, 0
    door_saved = False
    manual_wait_logged = False
    away_logged = False
    while time.time() - t0 < timeout:
        if cancelled is None:
            time.sleep(2)
        elif cancelled.wait(2):
            return False, round(time.time() - t0, 1), taps
        f = focus(serial)
        if pkg not in f:
            away += 1
            if away % 3 == 0:   # 连续 6 秒不在前台: 自动模式拉回前台/重启，人工模式仅被动核查进程存活
                alive = bool(sh(f"pidof {pkg}", ok=(0, 1)).strip())
                if not alive:
                    if not allow_input or launches >= relaunch:
                        log(f"游戏进程没了, 已重启 {launches} 次, 放弃 (前台: {f[-120:]})")
                        break
                    launches += 1
                if allow_input:
                    log(f"前台不是游戏 ({f[-100:]}), {'拉回前台' if alive else '重新启动'}")
                    sh("input keyevent KEYCODE_BACK") if "Picker" in f or "photopicker" in f.lower() else None
                    launch()
                elif not away_logged:
                    log(f"人工入场模式等待中：当前前台为 ({f[-100:]})，不抢占焦点，请手动切回游戏并进入世界")
                    away_logged = True
            seen = 0
            continue
        away = 0
        away_logged = False
        shot = raw_shot(serial)
        if in_world(shot):
            seen += 1
            if seen >= 2:
                log(f"进世界: {time.time() - t0:.0f} 秒, 点了 {taps} 下, 重启 {launches} 次")
                return True, round(time.time() - t0, 1), taps
            continue
        seen = 0
        if not allow_input:
            if door_png and not door_saved and shot:
                save_png(serial, door_png)
                door_saved = True
            if not manual_wait_logged and time.time() - t0 >= first_tap_after:
                log("人工入场模式等待中：零自动点击，请在真机手动点击进入游戏世界")
                manual_wait_logged = True
            continue
        if time.time() - t0 >= first_tap_after and time.time() - last_tap >= tap_every and shot:
            w, h, _ = shot
            if door_png and not taps:
                save_png(serial, door_png)
            login = "SdkActivity" in f and sdk_login(shot)   # 已记住的账号再登录一次 (不是换号)
            sh(f"input tap {int(LOGIN_BTN[0] * w) if login else w // 2} {int(LOGIN_BTN[1] * h) if login else h // 2}")
            if login:
                log("SDK 登录框: 点「进入游戏」")
            taps += 1
            last_tap = time.time()
    if fail_png:
        save_png(serial, fail_png)
    log(f"{timeout} 秒内没进世界, 点了 {taps} 下, 前台: {focus(serial)[-120:]}")
    return False, round(time.time() - t0, 1), taps
