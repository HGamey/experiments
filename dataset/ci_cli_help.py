"""CI smoke test: every dataset/ CLI entry point must start with `--help`.

An entry point is a non-test dataset/*.py that has a `__main__` block. A normal entry must exit 0 and print
help text. Eleven older device scripts print their module docstring and exit 1 when called without a
serial; they are listed in LEGACY_DOC_EXIT_1 and must keep doing exactly that (exit 1 and the docstring's
first line). Anything else fails: a crash (Traceback, SyntaxError...), a hang, a rejected `--help`, a
silent exit, or touching adb. `adb` resolves to a stub that records the call and fails, so a script that
ignores `--help` cannot reach a device, and the check notices that it tried.

Self-tests with the failure cases: dataset/test_ci_cli_help.py.
"""
import ast
import os
import pathlib
import stat
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
CRASH_MARKERS = ("Traceback", "SyntaxError", "IndentationError", "TabError")
# Older scripts that print their docstring and exit 1 without a serial. Do not add new entries.
LEGACY_DOC_EXIT_1 = frozenset({
    "fa_probe.py", "fd_att_probe.py", "fd_res_probe.py", "fps_cap_audit.py", "framedump_probe.py", "gi_capture.py",
    "graphics_preset_ab.py", "mip_bias_audit.py", "phone_state.py", "rd_capture.py", "ui_2k_audit.py",
})
ADB_STUB = '#!/bin/sh\necho "$@" >> "$ADB_STUB_LOG"\necho "adb must not be called by --help" >&2\nexit 99\n'


def entries():
    for p in sorted(HERE.glob("*.py")):
        if p.name.startswith("test_") or p.name == pathlib.Path(__file__).name:
            continue
        if "__main__" in p.read_text(encoding="utf-8", errors="replace"):
            yield p


def make_env(workdir):
    """Environment where `adb` is a failing stub placed first on PATH (other system tools stay usable)."""
    stub_dir = pathlib.Path(workdir) / "stub-bin"
    stub_dir.mkdir()
    stub = stub_dir / "adb"
    stub.write_text(ADB_STUB, encoding="utf-8")
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    log = pathlib.Path(workdir) / "adb-calls.log"
    env = dict(os.environ, PATH=os.pathsep.join([str(stub_dir), str(pathlib.Path(sys.executable).parent), "/usr/bin", "/bin"]), ADB_STUB_LOG=str(log))
    return env, log


def docstring_first_line(path):
    doc = ast.get_docstring(ast.parse(pathlib.Path(path).read_text(encoding="utf-8")))
    return (doc or "").strip().splitlines()[0].strip() if doc else ""


def check_script(path, env, log, cwd, legacy=False):
    """Return None when `path --help` behaves, else a short reason."""
    path = pathlib.Path(path)
    try:
        r = subprocess.run([sys.executable, str(path), "--help"], capture_output=True, text=True, timeout=30, env=env, cwd=cwd)
    except subprocess.TimeoutExpired:
        return "timeout"
    out = (r.stdout or "") + (r.stderr or "")
    if log.exists() and log.read_text().strip():
        return "called adb under --help"
    for marker in CRASH_MARKERS:
        if marker in out:
            lines = out.strip().splitlines()
            return f"crashed ({next((l for l in reversed(lines) if marker in l), lines[-1])[:140]})"
    if legacy:
        first = docstring_first_line(path)
        if r.returncode != 1:
            return f"expected the documented exit 1, got {r.returncode}"
        if not first or first not in out:
            return "expected its docstring on output"
        return None
    if r.returncode != 0:
        return f"exit {r.returncode} (a normal entry must accept --help and exit 0)"
    if not (r.stdout or "").strip():
        return "exit 0 but printed no help text"
    return None


def main():
    work = tempfile.mkdtemp()
    env, log = make_env(work)
    bad, count = [], 0
    for p in entries():
        count += 1
        if log.exists():
            log.unlink()
        why = check_script(p, env, log, work, legacy=p.name in LEGACY_DOC_EXIT_1)
        if why:
            bad.append((p.name, why))
    stale = sorted(n for n in LEGACY_DOC_EXIT_1 if not (HERE / n).exists())
    for n in stale:
        bad.append((n, "listed in LEGACY_DOC_EXIT_1 but does not exist"))
    for name, why in bad:
        print(f"::error file=dataset/{name}::--help failed: {why}")
    print(f"{count} CLI entry points, {len(bad)} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
