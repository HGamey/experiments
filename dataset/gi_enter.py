"""gi_enter.py — 原神冷启动进世界, 不靠 OCR (中心节点是 Linux, phonefarm onboard 的 OCR 只能在 macOS 上编)。

判据只有一个: 角色血条左段有颜色 (原神 7.2, 横屏比例坐标 x=0.405..0.46, y=0.918; 血多时绿 150,215,34, 血少时红 255,90,90)。
没进世界就每 --tap-every 秒点一下屏幕中央: 门口「点击进入」点哪里都进; 资源下载页、白色加载页、世界里点中央都无害。
只在前台窗口是游戏时才点 (红魔的游戏空间、系统弹窗会抢前台, 盲点会点进别的应用); 游戏不在前台就拉回来, 进程没了就重新启动 (最多 --relaunch 次)。
截图用 screencap 的原始 RGBA (不解码 PNG), 一张 13 MB, 取几个像素。
"""
import os
import re
import shlex
import struct
import subprocess
import time


class DeviceInputBlockedError(RuntimeError):
    """Raised fail-closed when zero-input / --manual-entry mode encounters a device input command."""


_FORBIDDEN_EXECUTABLES = frozenset({"input", "sendevent", "monkey", "uinput"})
_WRITE_TARGET_CMDS = frozenset({"tee", "cp", "mv", "install"})
_TRANSPARENT_WRAPPERS = frozenset({"exec", "nohup", "builtin", "time", "setsid"})
_SHELL_INTERPRETERS = frozenset({"sh", "bash", "ash", "dash", "mksh"})
_STATEMENT_SEP_CHARS = frozenset(";&|()\n")
_REDIR_OPS = frozenset({">", ">>", ">|", "<>", "1>", "1>>", "&>", "&>>"})
_INPUT_DEV_PREFIXES = ("/dev/input/", "/dev/uinput")
_FALLBACK_FORBIDDEN_RE = re.compile(
    r"(?:^|[;&|(\n]\s*)(?:(?:(?:/(?:system|vendor))?/bin/)?(?:input|sendevent|monkey|uinput)\b|(?:(?:/system)?/bin/)?cmd\s+input\b)"
    r"|(?:/dev/input/|/dev/uinput\b)",
    re.IGNORECASE,
)


def _basename(tok):
    return tok.rsplit("/", 1)[-1].lower() if tok else ""


def _is_input_dev_path(tok):
    t = str(tok or "").strip()
    return t == "/dev/uinput" or t.startswith("/dev/input/") or t == "/dev/input"


def _extract_cmd_substitutions(text):
    """Extract inner snippets of unquoted/double-quoted $(...) and `...` (POSIX single quotes do not expand)."""
    subs = []
    i = 0
    n = len(text)
    in_single = False
    in_double = False
    while i < n:
        ch = text[i]
        if in_single:
            if ch == "'":
                in_single = False
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = not in_double
            i += 1
            continue
        if ch == "`":
            j = i + 1
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if text[j] == "`":
                    break
                j += 1
            if j < n:
                subs.append(text[i + 1:j])
                i = j + 1
            else:
                subs.append(text[i + 1:])
                i = n
            continue
        if ch == "$" and i + 1 < n and text[i + 1] == "(":
            depth = 1
            j = i + 2
            sub_single = False
            sub_double = False
            while j < n and depth > 0:
                c = text[j]
                if sub_single:
                    if c == "'":
                        sub_single = False
                elif c == "\\" and j + 1 < n:
                    j += 1
                elif c == "'" and not sub_double:
                    sub_single = True
                elif c == '"':
                    sub_double = not sub_double
                elif not sub_double:
                    if c == "(":
                        depth += 1
                    elif c == ")":
                        depth -= 1
                j += 1
            if depth == 0:
                subs.append(text[i + 2:j - 1])
            i = j
            continue
        i += 1
    return subs


def _check_statement_tokens(tokens, depth=0):
    """Inspect a single shell simple-command token list for forbidden device input execution."""
    if not tokens or depth > 6:
        return False
    # Check redirections (>, >>, <>) targeting /dev/input/* or /dev/uinput anywhere in statement
    for idx, tok in enumerate(tokens):
        if tok in _REDIR_OPS and idx + 1 < len(tokens) and _is_input_dev_path(tokens[idx + 1]):
            return True
        if tok.startswith((">", ">>", "<>")) and _is_input_dev_path(tok.lstrip("<>")):
            return True

    # Strip redirection pairs so command position parsing stays accurate
    args = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t in _REDIR_OPS or t in ("<", "<<", "<<<", "2>", "2>>"):
            i += 2
            continue
        if t.startswith((">", "<", "1>", "2>", "&>")):
            i += 1
            continue
        args.append(t)
        i += 1

    # Skip leading KEY=VALUE environment assignments
    while args and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", args[0]):
        args = args[1:]
    if not args:
        return False

    exe = _basename(args[0])
    rest = args[1:]

    if exe in _FORBIDDEN_EXECUTABLES:
        return True

    # dd of=/dev/input/* or /dev/uinput (only dd writes via of=..., not grep/echo literals)
    if exe == "dd":
        return any(a.lower().startswith("of=") and _is_input_dev_path(a[3:]) for a in rest)

    # cmd input ... (allow cmd power sleep, cmd activity ..., etc.)
    if exe == "cmd":
        j = 0
        while j < len(rest) and rest[j].startswith("-"):
            j += 1
        return j < len(rest) and rest[j].lower() == "input"

    # POSIX `command`: -v/-V is a read-only path lookup (does not execute); otherwise unwrap
    if exe == "command":
        j = 0
        while j < len(rest) and rest[j].startswith("-") and rest[j] != "--":
            flags = rest[j][1:]
            if "v" in flags or "V" in flags:
                return False
            j += 1
        if j < len(rest) and rest[j] == "--":
            j += 1
        return _check_statement_tokens(rest[j:], depth + 1)

    # Direct write tools targeting /dev/input/* or /dev/uinput
    if exe in _WRITE_TARGET_CMDS:
        return any(_is_input_dev_path(a) for a in rest if not a.startswith("-"))

    # Unwrap transparent wrappers: exec, nohup, builtin, time, setsid
    if exe in _TRANSPARENT_WRAPPERS:
        j = 0
        while j < len(rest) and rest[j].startswith("-"):
            j += 1
        return _check_statement_tokens(rest[j:], depth + 1)

    # Unwrap env [-i] [-u VAR] [KEY=VAL ...] cmd ...
    if exe == "env":
        j = 0
        while j < len(rest):
            if rest[j] in ("-u", "--unset", "-C", "--chdir") and j + 1 < len(rest):
                j += 2
            elif rest[j].startswith("-") or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", rest[j]):
                j += 1
            else:
                break
        return _check_statement_tokens(rest[j:], depth + 1)

    # Unwrap timeout [flags] DURATION cmd ...
    if exe == "timeout":
        j = 0
        while j < len(rest) and rest[j].startswith("-"):
            if rest[j] in ("-k", "-s", "--kill-after", "--signal") and j + 1 < len(rest):
                j += 2
            else:
                j += 1
        if j < len(rest):
            j += 1  # skip DURATION
        return _check_statement_tokens(rest[j:], depth + 1)

    # Unwrap nice / ionice
    if exe in ("nice", "ionice"):
        j = 0
        while j < len(rest) and rest[j].startswith("-"):
            if rest[j] in ("-n", "-c", "-p") and j + 1 < len(rest):
                j += 2
            else:
                j += 1
        return _check_statement_tokens(rest[j:], depth + 1)

    # Unwrap busybox / toybox applet
    if exe in ("busybox", "toybox"):
        return _check_statement_tokens(rest, depth + 1)

    # Unwrap eval <script...>
    if exe == "eval":
        return _contains_device_input_str(" ".join(rest), depth + 1)

    # Unwrap su [user] [-c <cmd>] or su -c cmd arg...
    if exe == "su":
        j = 0
        while j < len(rest):
            if rest[j] == "-c" and j + 1 < len(rest):
                tail = rest[j + 1:]
                script = tail[0] if len(tail) == 1 else " ".join(tail)
                if len(script) >= 2 and script[0] == script[-1] and script[0] in ("'", '"'):
                    script = script[1:-1]
                return _contains_device_input_str(script, depth + 1)
            if rest[j].startswith("-") or rest[j] in ("0", "root"):
                j += 1
                continue
            break
        return _check_statement_tokens(rest[j:], depth + 1)

    # Unwrap sh/bash -c <script>
    if exe in _SHELL_INTERPRETERS:
        j = 0
        while j < len(rest):
            if rest[j] in ("-c", "-lc", "-ec") and j + 1 < len(rest):
                return _contains_device_input_str(rest[j + 1], depth + 1)
            if rest[j].startswith("-"):
                j += 1
                continue
            break
        return False

    # Unwrap adb [-s SER] shell ... OR bare "shell ..." (e.g., dev.adb("shell input tap 1 2"))
    if exe == "adb":
        j = 0
        while j < len(rest):
            if rest[j] in ("-s", "-t", "-H", "-P") and j + 1 < len(rest):
                j += 2
            elif rest[j].startswith("-"):
                j += 1
            else:
                break
        if j < len(rest) and rest[j].lower() == "shell":
            tail = rest[j + 1:]
            if len(tail) == 1:
                return _contains_device_input_str(tail[0], depth + 1)
            return _check_statement_tokens(tail, depth + 1) or _contains_device_input_str(" ".join(tail), depth + 1)
        return False

    if exe == "shell":
        if len(rest) == 1:
            return _contains_device_input_str(rest[0], depth + 1)
        return _check_statement_tokens(rest, depth + 1) or _contains_device_input_str(" ".join(rest), depth + 1)

    return False


def _contains_device_input_str(text, depth=0):
    if not text or depth > 6:
        return False
    for sub in _extract_cmd_substitutions(text):
        if _contains_device_input_str(sub, depth + 1):
            return True
    try:
        lex = shlex.shlex(text, posix=True, punctuation_chars=";&|()<>\n")
        lex.whitespace = " \t\r"
        lex.whitespace_split = True
        lex.commenters = ""
        raw_tokens = list(lex)
    except ValueError:
        # Malformed quotes: fail-closed with regex fallback
        return bool(_FALLBACK_FORBIDDEN_RE.search(text))

    # Split into simple statements on control operators (;, &&, ||, |, &, \n, (, ), or combined runs like \n\n)
    stmt = []
    for tok in raw_tokens:
        if tok and all(ch in _STATEMENT_SEP_CHARS for ch in tok):
            if stmt and _check_statement_tokens(stmt, depth):
                return True
            stmt = []
        else:
            stmt.append(tok)
    if stmt and _check_statement_tokens(stmt, depth):
        return True
    return False


def contains_device_input(cmd):
    """Return True if a shell command string or adb argv attempts to inject touch/key/uinput/sendevent/monkey input."""
    if isinstance(cmd, (list, tuple)):
        parts = [str(x) for x in cmd if x is not None]
        if not parts:
            return False
        if _check_statement_tokens(parts):
            return True
        if "shell" in parts:
            idx = parts.index("shell")
            tail = parts[idx + 1:]
            if len(tail) == 1:
                return _contains_device_input_str(tail[0])
            return _check_statement_tokens(tail) or _contains_device_input_str(" ".join(tail))
        return False
    return _contains_device_input_str(str(cmd or ""))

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
    ever_seen_alive = not (not allow_input and cold)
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
                if alive:
                    ever_seen_alive = True
                if not alive:
                    if not allow_input:
                        if ever_seen_alive:
                            log(f"游戏进程没了, 已重启 {launches} 次, 放弃 (前台: {f[-120:]})")
                            break
                        if not away_logged:
                            log("人工入场模式等待中：游戏尚未启动，请在真机手动打开游戏并进入世界")
                            away_logged = True
                        seen = 0
                        continue
                    if launches >= relaunch:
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
        ever_seen_alive = True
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
