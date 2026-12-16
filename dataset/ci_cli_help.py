"""CI smoke test: every dataset/ CLI entry point must start with `--help`.

An entry point is a non-test dataset/*.py that has a `__main__` block. Passing means: exit 0, or a
usage text with a non-zero exit (many device scripts print their docstring when the serial is
missing). Failing means: a traceback or syntax error, a hang, or no output at all. adb is removed from PATH so that
a script that ignores `--help` cannot reach a device.
"""
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
# A syntax error prints no "Traceback" line, so list those markers explicitly.
CRASH_MARKERS = ("Traceback", "SyntaxError", "IndentationError", "TabError")


def entries():
    for p in sorted(HERE.glob("*.py")):
        if p.name.startswith("test_") or p.name == pathlib.Path(__file__).name:
            continue
        if "__main__" in p.read_text(encoding="utf-8", errors="replace"):
            yield p


def main():
    empty = tempfile.mkdtemp()
    env = dict(os.environ, PATH=empty + os.pathsep + str(pathlib.Path(sys.executable).parent) + os.pathsep + "/usr/bin" + os.pathsep + "/bin")
    bad = []
    count = 0
    for p in entries():
        count += 1
        try:
            r = subprocess.run([sys.executable, str(p), "--help"], capture_output=True, text=True, timeout=30, env=env, cwd=empty)
        except subprocess.TimeoutExpired:
            bad.append((p.name, "timeout"))
            continue
        out = (r.stdout or "") + (r.stderr or "")
        if any(m in out for m in CRASH_MARKERS):
            bad.append((p.name, out.strip().splitlines()[-1][:160]))
        elif r.returncode != 0 and not out.strip():
            bad.append((p.name, f"exit {r.returncode} with no output"))
    for name, why in bad:
        print(f"::error file=dataset/{name}::--help failed: {why}")
    print(f"{count} CLI entry points, {len(bad)} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
