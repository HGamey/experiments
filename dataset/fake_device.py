"""Reusable fake Android device for the capture entry points (gi_replay, yh_replay, roco_replay).

The fake is a real `adb` executable placed first on PATH, so every `subprocess.run(["adb", "-s", ...])`
and `Popen(...)` in the entry points reaches it without patching. `adb shell` and `adb exec-out` run the
command in a REAL `sh` against a temp-directory device filesystem (device paths /data, /sdcard, /storage,
/mnt are mapped into it), so globs, `cd`, pipes, `find -exec`, `tar`, `sha256sum` and `ls` behave like the
real thing. Faults are injected by PATH shims (ls/find/sha256sum/stat/cat/tar) and by the adb layer.

    dev = FakeDevice(tmpdir)
    dev.add_file("/data/local/tmp/i3dump/seg1/f1_replay_a0_4x4.raw", b"...")
    dev.inject("partial_output", cmd="ls", keep=1)       # ls prints one line, exits 1
    with dev.active():                                    # PATH + env for this process
        ...call the entry point...
    assert dev.snapshot("/data/local/tmp/i3dump/seg1") == before   # originals untouched

Faults (name, parameters; every fault takes `times=N` to apply to the first N matching calls only):
  partial_output  cmd=ls|find|sha256sum|stat|cat, keep=N   prints only the first N lines, exit 1
  tar_abort       bytes=N                                   exec-out tar stream cut after N bytes, adb exit 255
  hang            bytes=N                                   exec-out tar stream stalls after N bytes (never ends)
  drop_files      names=[glob,...], where=[tar,sha256sum,pull,ls]  silently omit these, exit 0 (default: tar, sha256sum,
                                                            pull; where=["tar","pull"] loses them in transfer only,
                                                            where=["ls"] lists everything but them)
  pull_abort      files=N                                   adb pull copies N files then exits 1
  corrupt         names=[glob,...]                          adb pull flips one bit in these files, exit 0
  swallow_rc      -                                         adb exits 0 even when the device command failed
  lie_sentinel    -                                         the `__hgamey_done__<rc>` marker always reports 0
"""
import contextlib
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEVICE_ROOTS = ("data", "sdcard", "storage", "mnt")
_PATH_RE = re.compile(r"(?<![\w./-])/(" + "|".join(DEVICE_ROOTS) + r")(?=[/\s'\"]|$)")
SENTINEL_RE = re.compile(rb"(__hgamey_done__)(\d+)")
_SHIMMED = ("ls", "find", "sha256sum", "stat", "cat", "tar")

_SHIM_SOURCE = '''#!{python}
import fnmatch, json, os, subprocess, sys
name = os.path.basename(sys.argv[0])
real = {real}[name]
args = sys.argv[1:]
faults = json.loads(os.environ.get("FAKE_FAULTS", "[]"))
for f in faults:
    if f["kind"] == "drop_files" and name == "tar" and "tar" in f.get("where", ["tar", "sha256sum", "pull"]):
        args = [a for a in args if not any(fnmatch.fnmatch(os.path.basename(a), g) for g in f["names"])]
partial = [f for f in faults if f["kind"] == "partial_output" and f["cmd"] == name]
drops = [f for f in faults if f["kind"] == "drop_files" and name in ("sha256sum", "ls") and name in f.get("where", ["tar", "sha256sum", "pull"])]
if not partial and not drops:
    os.execv(real, [real] + args)
done = subprocess.run([real] + args, stdout=subprocess.PIPE)
lines = done.stdout.splitlines(True)
for f in drops:
    lines = [l for l in lines if not any(fnmatch.fnmatch(os.path.basename(l.decode(errors="replace").split(None, 1)[-1].strip()), g) for g in f["names"])]
rc = done.returncode
if partial:
    lines = lines[: partial[0]["keep"]]
    rc = rc or 1
sys.stdout.buffer.write(b"".join(lines))
sys.stdout.flush()
sys.exit(rc)
'''

_ADB_SOURCE = '''#!{python}
import sys
sys.path.insert(0, {here!r})
import fake_device
sys.exit(fake_device.adb_main({base!r}, sys.argv[1:]))
'''


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


class FakeDevice:
    def __init__(self, base, serial="FAKE0001"):
        self.base = Path(base)
        self.serial = serial
        self.root = self.base / "device"
        self.bin = self.base / "bin"
        self.state = self.base / "state"
        for d in (self.root, self.bin, self.state):
            d.mkdir(parents=True, exist_ok=True)
        for r in DEVICE_ROOTS:
            (self.root / r).mkdir(exist_ok=True)
        real = {n: shutil.which(n) for n in _SHIMMED}
        for n, path in real.items():
            if not path:
                raise RuntimeError(f"host has no {n}")
            self._write_exec(self.bin / n, _SHIM_SOURCE.format(python=sys.executable, real=json.dumps(real)))
        self._write_exec(self.bin / "adb", _ADB_SOURCE.format(python=sys.executable, here=str(Path(__file__).resolve().parent), base=str(self.base)))
        self._faults = []
        self._save()

    @staticmethod
    def _write_exec(path, text):
        path.write_text(text, encoding="utf-8")
        path.chmod(0o755)

    def _save(self):
        (self.base / "faults.json").write_text(json.dumps(self._faults), encoding="utf-8")

    # -- device filesystem ---------------------------------------------------------------------------------
    def path(self, device_path):
        return Path(map_path(str(self.root), device_path))

    def alias(self, pattern, device_path):
        """Map every device path matching regex `pattern` onto the fixed `device_path` (e.g. rb_<pid>_<time>)."""
        f = self.base / "aliases.json"
        items = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
        items.append([pattern, device_path])
        f.write_text(json.dumps(items), encoding="utf-8")

    def on_command(self, pattern, files):
        """When a device command matching regex `pattern` has run, create `files` ({device path: bytes}) on the
        device: how the game 'writes' a capture after the trigger property is set."""
        f = self.base / "triggers.json"
        items = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
        items.append({"pattern": pattern, "files": {k: v.hex() for k, v in files.items()}})
        f.write_text(json.dumps(items), encoding="utf-8")

    def clear_triggers(self):
        (self.base / "triggers.json").unlink(missing_ok=True)

    def add_file(self, device_path, data):
        p = self.path(device_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if isinstance(data, bytes) else data.encode())
        return p

    def snapshot(self, device_dir):
        """{relative path: sha256} of every regular file under a device directory (the 'originals')."""
        base = self.path(device_dir)
        out = {}
        if base.is_dir():
            for p in sorted(base.rglob("*")):
                if p.is_file():
                    out[str(p.relative_to(base))] = sha256_bytes(p.read_bytes())
        return out

    # -- faults ----------------------------------------------------------------------------------------------
    def inject(self, kind, **params):
        self._faults.append({"kind": kind, "id": len(self._faults), **params})
        self._save()

    def clear_faults(self):
        self._faults = []
        for f in self.state.glob("count_*"):
            f.unlink()
        self._save()

    def calls(self):
        """Every adb invocation so far, as [argv, ...] (for 'did it ever delete the original' style checks)."""
        log = self.base / "calls.log"
        return [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []

    def device_commands(self):
        return [" ".join(c[2:]) if c[:1] == ["-s"] else " ".join(c) for c in self.calls()]

    @contextlib.contextmanager
    def active(self, timeout_clamp=None):
        """Put the fake adb first on PATH for this process (and children). timeout_clamp=N caps every
        subprocess.run/Popen.wait timeout at N seconds so a `hang` fault ends quickly."""
        old_path = os.environ.get("PATH", "")
        os.environ["PATH"] = f"{self.bin}{os.pathsep}{old_path}"
        patches = []
        if timeout_clamp is not None:
            real_run, real_wait = subprocess.run, subprocess.Popen.wait

            def run(*a, **kw):
                t = kw.get("timeout")
                kw["timeout"] = timeout_clamp if t is None else min(t, timeout_clamp)
                return real_run(*a, **kw)

            def wait(self_, timeout=None):
                return real_wait(self_, timeout=timeout_clamp if timeout is None else min(timeout, timeout_clamp))

            subprocess.run, subprocess.Popen.wait = run, wait
            patches = [real_run, real_wait]
        try:
            yield self
        finally:
            os.environ["PATH"] = old_path
            if patches:
                subprocess.run, subprocess.Popen.wait = patches


def map_path(root, text):
    """Rewrite device-absolute paths (/data/..., /sdcard/...) inside a command or path into the temp root.
    Aliases (FakeDevice.alias) are applied first, for directories whose name embeds a pid or timestamp."""
    aliases = Path(root).parent / "aliases.json"
    if aliases.exists():
        for pattern, target in json.loads(aliases.read_text(encoding="utf-8")):
            text = re.sub(pattern, lambda _m, t=target: f"{root}/{t.lstrip('/')}", text)
    return _PATH_RE.sub(lambda m: f"{root}/{m.group(1)}", text)


# ===== the fake adb ============================================================================================
def _load(base):
    base = Path(base)
    return json.loads((base / "faults.json").read_text(encoding="utf-8"))


def _applies(base, fault, matched):
    """Count matching calls and decide whether a `times`-limited fault is still active."""
    if not matched:
        return False
    times = fault.get("times")
    if times is None:
        return True
    counter = Path(base) / "state" / f"count_{fault['id']}"
    n = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(n + 1))
    return n < times


def _log(base, argv):
    with open(Path(base) / "calls.log", "a", encoding="utf-8") as f:
        f.write(json.dumps(argv) + "\n")


def _glob_hit(name, patterns):
    return any(fnmatch.fnmatch(name, g) for g in patterns)


def adb_main(base, argv):
    base = Path(base)
    root = str(base / "device")
    args = list(argv)
    _log(base, args)
    if args[:1] == ["-s"]:
        args = args[2:]
    faults = _load(base)
    sub, rest = (args[0], args[1:]) if args else ("", [])
    if sub in ("devices",):
        print("List of devices attached\nFAKE0001\tdevice")
        return 0
    if sub in ("get-state",):
        print("device")
        return 0
    if sub in ("wait-for-device", "start-server", "forward", "reverse", "kill-server", "logcat"):
        return 0
    if sub in ("shell", "exec-out"):
        return _run_shell(base, root, faults, sub, " ".join(rest))
    if sub == "pull":
        return _pull(base, root, faults, rest)
    if sub == "push":
        src, dst = rest[-2], rest[-1]
        target = Path(map_path(root, dst))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target if not target.is_dir() else target / Path(src).name)
        return 0
    sys.stderr.write(f"fake adb: unsupported command {args!r}\n")
    return 1


_DEVICE_PRELUDE = r"""
su() { if [ "$1" = "-c" ]; then shift; fi; sh -c "$1"; }
getprop() { cat "$FAKE_PROPS/$1" 2>/dev/null; return 0; }
setprop() { mkdir -p "$FAKE_PROPS"; printf '%s' "$2" > "$FAKE_PROPS/$1"; }
pidof() { echo 33333; }
screencap() { printf '\211PNG\r\n\032\n'; }
input() { return 0; }
am() { return 0; }
wm() { echo "Physical size: 1272x2800"; }
"""


def _run_shell(base, root, faults, sub, cmd):
    cmd = map_path(root, cmd)
    active = []
    for f in faults:
        if f["kind"] == "partial_output":
            matched = re.search(rf"(?<![\w-]){f['cmd']}(?![\w-])", cmd) is not None
        elif f["kind"] == "drop_files":
            wh = f.get("where", ["tar", "sha256sum", "pull"])
            matched = any(re.search(rf"(?<![\w-]){w}(?![\w-])", cmd) for w in wh if w != "pull")
        elif f["kind"] in ("tar_abort", "hang"):
            matched = sub == "exec-out" and re.search(r"\btar\b.*-c", cmd) is not None
        else:
            matched = True
        if f["kind"] in ("partial_output", "drop_files", "tar_abort", "hang") and _applies(base, f, matched):
            active.append(f)
        elif f["kind"] in ("swallow_rc", "lie_sentinel"):
            active.append(f)
    env = dict(os.environ)
    env["PATH"] = f"{base / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    env["FAKE_FAULTS"] = json.dumps(active)
    env["FAKE_PROPS"] = str(base / "props")
    sh_cmd = f"{_DEVICE_PRELUDE}\n{cmd}"
    cut = next((f for f in active if f["kind"] in ("tar_abort", "hang")), None)
    proc = subprocess.Popen(["sh", "-c", sh_cmd], stdout=subprocess.PIPE, env=env, cwd=root)
    out = sys.stdout.buffer
    sent = 0
    limit = cut["bytes"] if cut else None
    while True:
        chunk = proc.stdout.read(4096 if limit is None else min(4096, max(limit - sent, 1)))
        if not chunk:
            break
        if any(f["kind"] == "lie_sentinel" for f in active):
            chunk = SENTINEL_RE.sub(rb"\g<1>0", chunk)
        if limit is not None and sent + len(chunk) >= limit:
            out.write(chunk[: limit - sent])
            out.flush()
            proc.kill()
            if cut["kind"] == "hang":
                while True:
                    time.sleep(3600)
            return 255
        out.write(chunk)
        sent += len(chunk)
    out.flush()
    rc = proc.wait()
    _fire_triggers(base, root, cmd)
    if any(f["kind"] == "swallow_rc" for f in active):
        return 0
    return rc


def _fire_triggers(base, root, cmd):
    path = Path(base) / "triggers.json"
    if not path.exists():
        return
    for t in json.loads(path.read_text(encoding="utf-8")):
        if re.search(t["pattern"], cmd):
            for dev_path, hexdata in t["files"].items():
                target = Path(map_path(root, dev_path))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(bytes.fromhex(hexdata))


def _pull(base, root, faults, rest):
    rest = [a for a in rest if a not in ("-a", "-z", "-Z")]
    src, dst = rest[-2], Path(rest[-1])
    src_host = Path(map_path(root, src))
    whole_dir = src.endswith("/.")
    if whole_dir:
        src_host = Path(map_path(root, src[:-2]))
    if not src_host.exists():
        sys.stderr.write(f"adb: error: failed to stat remote object '{src}': No such file or directory\n")
        return 1
    files = sorted(p for p in src_host.rglob("*") if p.is_file()) if src_host.is_dir() else [src_host]
    base_dir = src_host if whole_dir or src_host.is_dir() else src_host.parent
    pull_fault = next((f for f in faults if f["kind"] == "pull_abort" and _applies(base, f, True)), None)
    drop = [f for f in faults if f["kind"] == "drop_files" and "pull" in f.get("where", ["tar", "sha256sum", "pull"]) and _applies(base, f, True)]
    corrupt = [f for f in faults if f["kind"] == "corrupt" and _applies(base, f, True)]
    copied = 0
    for p in files:
        rel = p.relative_to(base_dir)
        if any(_glob_hit(p.name, f["names"]) for f in drop):
            continue
        if pull_fault is not None and copied >= pull_fault["files"]:
            sys.stderr.write("adb: error: connection lost mid-transfer\n")
            return 1
        target = dst / rel if (whole_dir or src_host.is_dir() or dst.is_dir()) else dst
        target.parent.mkdir(parents=True, exist_ok=True)
        data = p.read_bytes()
        if any(_glob_hit(p.name, f["names"]) for f in corrupt) and data:
            data = bytes([data[0] ^ 1]) + data[1:]
        target.write_bytes(data)
        copied += 1
    print(f"{copied} files pulled")
    return 0
