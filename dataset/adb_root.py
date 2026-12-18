"""ADB root-command helpers compatible with both `su -c` and direct-root (`uid=0`) devices.

Devices where `adbd` already runs as `uid=0(root)` without a `su` binary fail if commands
are wrapped in `su -c`. We probe `adb -s <serial> shell id -u` once per serial and cache
the result:
- `0` (or `uid=0(...)`) -> direct root, omit `su -c`
- non-zero uid -> `su -c` wrapping as before
- probe failure / non-numeric output -> fall back to `su -c` without poisoning the cache.
"""
import os
import shlex
import subprocess

_DIRECT_ROOT_CACHE = {}
# Bind the real subprocess.Popen at import time so probing `adb shell id -u` never
# hijacks or pollutes `subprocess.run` / `subprocess.Popen` mocks in unrelated tests.
_POPEN = subprocess.Popen


def _run_id_probe(serial, timeout):
    argv = ["adb", "-s", serial, "shell", "id -u"]
    proc = _POPEN(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        pass_fds=_lock_fds(),
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise
    return subprocess.CompletedProcess(argv, proc.returncode, out, err)


def _lock_fds():
    return tuple(int(fd) for fd in os.environ.get("PF_LOCK_FDS", "").split(",") if fd)


def clear_direct_root_cache(serial=None):
    if serial is None:
        _DIRECT_ROOT_CACHE.clear()
    else:
        _DIRECT_ROOT_CACHE.pop(serial, None)


def _parse_uid_is_root(stdout):
    text = (stdout or "").strip()
    if not text:
        return None
    first = text.splitlines()[0].strip()
    if first == "0" or first.startswith("uid=0("):
        return True
    if first.isdigit() or first.startswith("uid="):
        return False
    return None


def is_direct_root(serial, *, timeout=5, probe=None):
    """Return True iff `adb -s <serial> shell` is already uid=0 (no `su -c` needed)."""
    if not serial:
        return False
    if serial in _DIRECT_ROOT_CACHE:
        return _DIRECT_ROOT_CACHE[serial]
    try:
        res = probe(serial) if probe is not None else _run_id_probe(serial, timeout)
    except (OSError, subprocess.SubprocessError):
        return False
    if getattr(res, "returncode", 1) != 0:
        return False
    parsed = _parse_uid_is_root(getattr(res, "stdout", ""))
    if parsed is None:
        return False
    _DIRECT_ROOT_CACHE[serial] = parsed
    return parsed


def root_shell_arg(serial, cmd, *, direct_root=None):
    """Build the single remote command argument for `adb shell` / `adb exec-out`."""
    direct = is_direct_root(serial) if direct_root is None else bool(direct_root)
    return cmd if direct else f"su -c {shlex.quote(cmd)}"


def root_interactive_shell(serial, *, direct_root=None):
    """Build the remote interactive shell command for `adb shell <cmd>` (e.g. Touch stdin)."""
    direct = is_direct_root(serial) if direct_root is None else bool(direct_root)
    return "sh" if direct else "su -c sh"


def adb_root_argv(serial, subcmd, cmd, *, direct_root=None):
    """Return `['adb', '-s', serial, subcmd, <root_shell_arg>]`."""
    return ["adb", "-s", serial, subcmd, root_shell_arg(serial, cmd, direct_root=direct_root)]
