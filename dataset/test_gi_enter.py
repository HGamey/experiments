"""gi_enter tests: sdk_login recognition and allow_input=False (--manual-entry) zero-input guarantees."""
import os
import tempfile
import threading
import types
import unittest
from unittest import mock

import gi_enter
from gi_enter import DeviceInputBlockedError, contains_device_input, enter_world, sdk_login

W, H = 400, 181


def screen(boxes):
    """Landscape RGBA screen: dark blue, then each (x0, y0, x1, y1, rgb) box painted in order (fractions of the screen)."""
    px = bytearray(bytes((20, 50, 85, 255)) * W * H)
    for x0, y0, x1, y1, rgb in boxes:
        for y in range(int(y0 * H), int(y1 * H)):
            for x in range(int(x0 * W), int(x1 * W)):
                px[(y * W + x) * 4:(y * W + x) * 4 + 3] = bytes(rgb)
    return W, H, bytes(px)


WHITE, BUTTON = (255, 255, 255), (57, 59, 64)
GREEN_HP = (150, 215, 34)


class SdkLoginTests(unittest.TestCase):
    def test_the_login_sheet_is_recognised(self):
        self.assertTrue(sdk_login(screen([(0.30, 0.11, 0.70, 0.82, WHITE), (0.345, 0.55, 0.655, 0.67, BUTTON)])))

    def test_other_sheets_are_not(self):
        # 协议弹窗一类: 白框, 按钮在别的高度
        self.assertFalse(sdk_login(screen([(0.30, 0.11, 0.70, 0.82, WHITE), (0.345, 0.70, 0.49, 0.78, BUTTON),
                                           (0.51, 0.70, 0.655, 0.78, BUTTON)])))
        self.assertFalse(sdk_login(screen([(0.30, 0.11, 0.70, 0.82, WHITE)])))
        self.assertFalse(sdk_login(screen([])))


class ZeroInputDetectorTests(unittest.TestCase):
    def test_detects_forbidden_input_commands(self):
        for cmd in (
            "input tap 500 500",
            "   input tap 1 2",
            "\tinput swipe 100 100 200 200 500",
            "input keyevent KEYCODE_WAKEUP",
            "input text hello",
            "am kill-all; input keyevent KEYCODE_BACK",
            "/system/bin/input tap 1 2",
            "/vendor/bin/sendevent /dev/input/event1 3 57 0",
            "cmd input keyevent 26",
            "/system/bin/cmd input tap 1 2",
            ["adb", "-s", "SER", "shell", "cmd", "input", "tap", "1", "2"],
            ["adb", "-s", "SER", "shell", "cmd input tap 1 2"],
            "uinput /tmp/foo.json",
            "/system/bin/uinput /tmp/foo.json",
            "printf '\\x01' > /dev/input/event0",
            "dd if=/tmp/ev of=/dev/input/event2",
            "cat /tmp/ev > /dev/uinput",
            "tee /dev/input/event1",
            "env FOO=1 input tap 1 2",
            "exec input tap 1 2",
            "busybox sendevent /dev/input/event0 0 0 0",
            "timeout 5 input tap 1 2",
            "nohup monkey -p com.miHoYo.Yuanshen 1",
            "eval input tap 1 2",
            "eval 'input tap 1 2'",
            "su -c 'input tap 10 20'",
            "su -c input keyevent 4",
            "shell 'input tap 1 2'",
            "shell su -c \"'input tap 1 2'\"",
            "monkey -p com.miHoYo.Yuanshen -c android.intent.category.LAUNCHER 1",
            ["adb", "-s", "SER", "shell", "input", "tap", "100", "200"],
            ["adb", "-s", "SER", "shell", "input keyevent KEYCODE_HOME"],
            "adb -s SER shell input tap 1 2",
            "echo $(input tap 1 2)",
            "echo \"$(input tap 1 2)\"",
            "echo `input tap 1 2`",
            "echo ok\ninput tap 1 2",
            "echo ok\n\n  cmd input keyevent 26",
            "command input tap 1 2",
            "command -p sendevent /dev/input/event0 0 0 0",
            "busybox dd if=/tmp/ev of=/dev/uinput",
        ):
            self.assertTrue(contains_device_input(cmd), f"expected forbidden: {cmd!r}")

    def test_allows_benign_readonly_and_lifecycle_commands(self):
        for cmd in (
            "am kill-all",
            "am force-stop com.miHoYo.Yuanshen",
            "pidof com.miHoYo.Yuanshen",
            "dumpsys window | grep -m1 mCurrentFocus",
            "dumpsys input",
            "dumpsys input | grep 'Input Dispatcher'",
            "dumpsys input_method",
            "settings get secure default_input_method",
            "getevent -lp",
            "cmd power sleep",
            "getprop debug.vulkan.layers",
            "setprop debug.knobs.framedump_dir /data/data/pkg/files/input_dir",
            "echo 'input tap 1 2'",
            "echo 'line1\ninput tap 1 2'",
            "echo '$(input tap 1 2)'",
            "echo '`input tap 1 2`'",
            "command -v input",
            "command -V sendevent",
            "grep of=/dev/input/event0 /tmp/log",
            "grep 'of=/dev/uinput' /tmp/log",
            ["adb", "-s", "SER", "exec-out", "screencap"],
        ):
            self.assertFalse(contains_device_input(cmd), f"false positive on benign cmd: {cmd!r}")


class ManualEntryEnterWorldTests(unittest.TestCase):
    def _world_shot(self):
        return screen([(0.40, 0.90, 0.50, 0.94, GREEN_HP)])

    def _title_shot(self):
        return screen([])

    def test_manual_entry_zero_input_even_past_first_tap_after_and_picker_focus(self):
        """With allow_input=False, enter_world must never send input/keyevent/monkey,
        even when waiting past first_tap_after or when focus briefly leaves the game."""
        adb_cmds = []
        now = [0.0]

        def fake_time():
            return now[0]

        def fake_sleep(sec):
            now[0] += sec

        def fake_subproc_run(cmd, **_kw):
            adb_cmds.append(cmd)
            cstr = " ".join(str(x) for x in cmd)
            if "pidof" in cstr:
                return types.SimpleNamespace(returncode=0, stdout="12345\n", stderr="")
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        # Focus sequence: 3 cycles away (Picker dialog -> would trigger KEYCODE_BACK + monkey in auto mode),
        # then back in game for 15 title cycles (> 20s first_tap_after), then 2 in-world cycles.
        focus_seq = (
            ["mCurrentFocus=Window{PickerActivity}"] * 3
            + ["mCurrentFocus=Window{com.miHoYo.Yuanshen/MainActivity}"] * 20
        )
        focus_idx = [0]

        def fake_focus(_serial):
            idx = min(focus_idx[0], len(focus_seq) - 1)
            focus_idx[0] += 1
            return focus_seq[idx]

        shot_calls = [0]

        def fake_raw_shot(_serial):
            shot_calls[0] += 1
            # Stay on title screen for 14 shots (28s > 20s first_tap_after), then human enters world
            return self._title_shot() if shot_calls[0] <= 14 else self._world_shot()

        logs = []
        saved_doors = []
        with tempfile.TemporaryDirectory() as td:
            door_path = os.path.join(td, "door.png")
            with mock.patch.object(gi_enter.subprocess, "run", side_effect=fake_subproc_run), \
                 mock.patch.object(gi_enter, "focus", side_effect=fake_focus), \
                 mock.patch.object(gi_enter, "raw_shot", side_effect=fake_raw_shot), \
                 mock.patch.object(gi_enter, "save_png", side_effect=lambda _s, p: saved_doors.append(p)), \
                 mock.patch.object(gi_enter.time, "time", side_effect=fake_time), \
                 mock.patch.object(gi_enter.time, "sleep", side_effect=fake_sleep):
                ok, _secs, taps = enter_world(
                    "TESTSER", "com.miHoYo.Yuanshen",
                    cold=False, timeout=120, tap_every=6.0, first_tap_after=20.0,
                    log=logs.append, relaunch=0, door_png=door_path, allow_input=False,
                )

        self.assertTrue(ok)
        self.assertEqual(taps, 0)
        self.assertEqual(saved_doors, [door_path])
        for cmd in adb_cmds:
            self.assertFalse(contains_device_input(cmd), f"forbidden input command sent in manual-entry: {cmd!r}")
        self.assertTrue(any("--manual-entry" in m for m in logs))

    def test_manual_entry_exits_cleanly_when_process_dies(self):
        adb_cmds = []
        now = [0.0]

        def fake_subproc_run(cmd, **_kw):
            adb_cmds.append(cmd)
            return types.SimpleNamespace(returncode=1, stdout="", stderr="")

        with mock.patch.object(gi_enter.subprocess, "run", side_effect=fake_subproc_run), \
             mock.patch.object(gi_enter, "focus", return_value="mCurrentFocus=Window{Launcher}"), \
             mock.patch.object(gi_enter.time, "time", side_effect=lambda: now[0]), \
             mock.patch.object(gi_enter.time, "sleep", side_effect=lambda s: now.__setitem__(0, now[0] + s)):
            ok, _secs, taps = enter_world(
                "TESTSER", "com.miHoYo.Yuanshen",
                cold=False, timeout=60, relaunch=0, log=lambda _m: None, allow_input=False,
            )

        self.assertFalse(ok)
        self.assertEqual(taps, 0)
        for cmd in adb_cmds:
            self.assertFalse(contains_device_input(cmd), f"forbidden input command sent: {cmd!r}")

    def test_manual_entry_cold_waits_patiently_for_human_launch_past_7s(self):
        """With cold=True and allow_input=False, enter_world must NOT give up at ~6-7s while waiting
        for the human to manually launch the app; it waits patiently until launch + world entry."""
        adb_cmds = []
        now = [0.0]
        logs = []

        def fake_subproc_run(cmd, **_kw):
            adb_cmds.append(cmd)
            cstr = " ".join(str(x) for x in cmd)
            if "pidof" in cstr:
                # App stays not-yet-launched for the first 16s (> 6-7s), then human launches it
                if now[0] >= 16.0:
                    return types.SimpleNamespace(returncode=0, stdout="5678\n", stderr="")
                return types.SimpleNamespace(returncode=1, stdout="", stderr="")
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        def fake_focus(_serial):
            if now[0] < 16.0:
                return "mCurrentFocus=Window{Launcher}"
            return "mCurrentFocus=Window{com.miHoYo.Yuanshen/MainActivity}"

        def fake_raw_shot(_serial):
            return self._world_shot() if now[0] >= 20.0 else self._title_shot()

        with mock.patch.object(gi_enter.subprocess, "run", side_effect=fake_subproc_run), \
             mock.patch.object(gi_enter, "focus", side_effect=fake_focus), \
             mock.patch.object(gi_enter, "raw_shot", side_effect=fake_raw_shot), \
             mock.patch.object(gi_enter.time, "time", side_effect=lambda: now[0]), \
             mock.patch.object(gi_enter.time, "sleep", side_effect=lambda s: now.__setitem__(0, now[0] + s)):
            ok, secs, taps = enter_world(
                "TESTSER", "com.miHoYo.Yuanshen",
                cold=True, timeout=90, relaunch=0, log=logs.append, allow_input=False,
            )

        self.assertTrue(ok)
        self.assertEqual(taps, 0)
        self.assertGreaterEqual(secs, 16.0)
        for cmd in adb_cmds:
            self.assertFalse(contains_device_input(cmd), f"forbidden input command sent: {cmd!r}")
        self.assertTrue(any("游戏尚未启动" in m for m in logs))

    def test_default_allow_input_true_still_taps_backward_compatible(self):
        """Regression guard: omitting allow_input keeps existing auto-tap behavior unchanged."""
        adb_cmds = []
        now = [0.0]

        def fake_subproc_run(cmd, **_kw):
            adb_cmds.append(cmd)
            cstr = " ".join(str(x) for x in cmd)
            if "pidof" in cstr:
                return types.SimpleNamespace(returncode=0, stdout="12345\n", stderr="")
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        shot_calls = [0]

        def fake_raw_shot(_serial):
            shot_calls[0] += 1
            return self._title_shot() if shot_calls[0] <= 12 else self._world_shot()

        with mock.patch.object(gi_enter.subprocess, "run", side_effect=fake_subproc_run), \
             mock.patch.object(gi_enter, "focus", return_value="mCurrentFocus=Window{com.miHoYo.Yuanshen/MainActivity}"), \
             mock.patch.object(gi_enter, "raw_shot", side_effect=fake_raw_shot), \
             mock.patch.object(gi_enter.time, "time", side_effect=lambda: now[0]), \
             mock.patch.object(gi_enter.time, "sleep", side_effect=lambda s: now.__setitem__(0, now[0] + s)):
            ok, _secs, taps = enter_world(
                "TESTSER", "com.miHoYo.Yuanshen",
                cold=False, timeout=120, tap_every=6.0, first_tap_after=20.0,
                log=lambda _m: None, relaunch=0,
            )

        self.assertTrue(ok)
        self.assertGreaterEqual(taps, 1)
        shell_strs = [cmd[-1] for cmd in adb_cmds if len(cmd) >= 4 and cmd[3] == "shell"]
        self.assertIn("input keyevent KEYCODE_WAKEUP", shell_strs)
        self.assertTrue(any(s.startswith("input tap ") for s in shell_strs))


if __name__ == "__main__":
    unittest.main()
