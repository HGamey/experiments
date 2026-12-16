"""The --help smoke check must itself reject sloppy entry points (review of experiments#97)."""
import pathlib
import tempfile
import textwrap
import unittest

import ci_cli_help as smoke

GOOD_ARGPARSE = '''
import argparse
if __name__ == "__main__":
    argparse.ArgumentParser(description="does a thing").parse_args()
'''


class SmokeCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = pathlib.Path(self.tmp.name)
        self.env, self.log = smoke.make_env(self.work)

    def verdict(self, source, name="entry.py", legacy=False):
        path = self.work / name
        path.write_text(textwrap.dedent(source), encoding="utf-8")
        if self.log.exists():
            self.log.unlink()
        return smoke.check_script(path, self.env, self.log, self.work, legacy=legacy)

    def test_a_normal_argparse_entry_passes(self):
        self.assertIsNone(self.verdict(GOOD_ARGPARSE))

    def test_config_error_printed_then_exit_1_fails(self):
        why = self.verdict('''
            import sys
            if __name__ == "__main__":
                print("config error: no serial"); sys.exit(1)
            ''')
        self.assertIn("exit 1", why)

    def test_argparse_rejecting_help_with_usage_and_exit_2_fails(self):
        why = self.verdict('''
            import argparse
            if __name__ == "__main__":
                p = argparse.ArgumentParser(add_help=False); p.add_argument("serial"); p.parse_args()
            ''')
        self.assertIn("exit 2", why)

    def test_printing_one_line_then_being_killed_fails(self):
        why = self.verdict('''
            import os, signal
            if __name__ == "__main__":
                print("usage: x", flush=True); os.kill(os.getpid(), signal.SIGTERM)
            ''')
        self.assertIsNotNone(why)

    def test_silent_exit_0_fails(self):
        self.assertIn("no help text", self.verdict('if __name__ == "__main__":\n    pass\n'))

    def test_traceback_and_syntax_error_fail(self):
        self.assertIn("crashed", self.verdict('if __name__ == "__main__":\n    raise RuntimeError("boom")\n'))
        self.assertIn("crashed", self.verdict('def f(:\n  pass\nif __name__ == "__main__":\n    f()\n', name="bad.py"))

    def test_hang_fails(self):
        import ci_cli_help
        original = ci_cli_help.subprocess.run

        def quick(*a, **kw):
            kw["timeout"] = 1
            return original(*a, **kw)
        ci_cli_help.subprocess.run = quick
        try:
            self.assertEqual(self.verdict('import time\nif __name__ == "__main__":\n    time.sleep(60)\n'), "timeout")
        finally:
            ci_cli_help.subprocess.run = original

    def test_calling_adb_is_caught_even_though_a_system_adb_may_exist(self):
        why = self.verdict('''
            import subprocess
            if __name__ == "__main__":
                subprocess.run(["adb", "devices"])
                print("usage: x")
            ''')
        self.assertEqual(why, "called adb under --help")

    def test_adb_resolves_to_the_stub_first(self):
        import shutil
        self.assertEqual(shutil.which("adb", path=self.env["PATH"]), str(self.work / "stub-bin" / "adb"))

    def test_legacy_entry_must_keep_exit_1_and_its_docstring(self):
        doc = '"""legacy.py — does old things."""\nimport sys\nif __name__ == "__main__":\n    print(__doc__); sys.exit(1)\n'
        self.assertIsNone(self.verdict(doc, name="legacy.py", legacy=True))
        self.assertIn("documented exit 1", self.verdict('"""legacy.py — x."""\nif __name__ == "__main__":\n    print(__doc__)\n', name="l2.py", legacy=True))
        self.assertIn("docstring", self.verdict('"""legacy.py — x."""\nimport sys\nif __name__ == "__main__":\n    print("other"); sys.exit(1)\n', name="l3.py", legacy=True))

    def test_the_real_entries_pass_and_the_legacy_list_is_current(self):
        env, log = smoke.make_env(tempfile.mkdtemp())
        names = {p.name for p in smoke.entries()}
        self.assertTrue(smoke.LEGACY_DOC_EXIT_1 <= names)
        self.assertEqual(smoke.main(), 0)


if __name__ == "__main__":
    unittest.main()
