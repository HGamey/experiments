"""Unit tests for yh_replay.pull_files() /data/local/tmp staging + atomic adb pull."""

import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import yh_replay


class YhFastPullTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.work = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_pull_stages_pulls_atomically_and_cleans_stage_dir(self):
        dev_src = {"a.raw": b"\x01\x02\x03\x04", "b.raw": b"\x05\x06\x07\x08"}
        stages = {}
        cleaned = []

        def fake_adb(serial, *args, **kwargs):
            self.assertEqual(serial, "DEV123")
            self.assertEqual(args[0], "shell")
            inner = shlex.split(args[1])[2]
            if inner.startswith("mkdir -p "):
                stage_dir = shlex.split(inner.split(" && ")[0])[2]
                stages[stage_dir] = dict(dev_src)
                return ""
            if inner.startswith("rm -rf "):
                stage_dir = shlex.split(inner)[2]
                cleaned.append(stage_dir)
                stages.pop(stage_dir, None)
                return ""
            raise AssertionError(f"unexpected adb shell cmd: {inner}")

        def fake_run(cmd, **kwargs):
            self.assertEqual(cmd[:4], ["adb", "-s", "DEV123", "pull"])
            stage_src, dst = cmd[4], Path(cmd[5])
            self.assertTrue(stage_src.endswith("/."))
            stage_dir = stage_src[:-2]
            for name, payload in stages[stage_dir].items():
                (dst / name).write_bytes(payload)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        out = self.work / "local"
        with mock.patch.object(yh_replay, "adb", side_effect=fake_adb), \
             mock.patch.object(yh_replay.subprocess, "run", side_effect=fake_run):
            yh_replay.pull_files("DEV123", "/data/data/pkg/files/run/burst", out, ["a.raw", "b.raw", "a.raw"])

        self.assertEqual((out / "a.raw").read_bytes(), b"\x01\x02\x03\x04")
        self.assertEqual((out / "b.raw").read_bytes(), b"\x05\x06\x07\x08")
        self.assertEqual(stages, {})
        self.assertEqual(len(cleaned), 1)
        self.assertFalse(any(p.name.startswith(".yh_pull_") for p in out.iterdir()))

    def test_stale_local_file_cannot_hide_missing_pulled_file_and_stage_is_cleaned(self):
        out = self.work / "local"
        out.mkdir()
        (out / "b.raw").write_bytes(b"STALE")
        cleaned = []

        def fake_adb(serial, *args, **kwargs):
            inner = shlex.split(args[1])[2]
            if inner.startswith("rm -rf "):
                cleaned.append(shlex.split(inner)[2])
            return ""

        def fake_run(cmd, **kwargs):
            dst = Path(cmd[5])
            (dst / "a.raw").write_bytes(b"NEW_A")
            # Intentionally omit b.raw
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch.object(yh_replay, "adb", side_effect=fake_adb), \
             mock.patch.object(yh_replay.subprocess, "run", side_effect=fake_run):
            with self.assertRaisesRegex(RuntimeError, "adb pull missing files: b.raw"):
                yh_replay.pull_files("DEV123", "/data/data/pkg/files/run/burst", out, ["a.raw", "b.raw"])

        # Atomic: neither a.raw nor stale b.raw was overwritten, temp dir cleaned, stage cleaned
        self.assertFalse((out / "a.raw").exists())
        self.assertEqual((out / "b.raw").read_bytes(), b"STALE")
        self.assertEqual(len(cleaned), 1)
        self.assertFalse(any(p.name.startswith(".yh_pull_") for p in out.iterdir()))

    def test_adb_pull_failure_cleans_stage_and_leaves_no_partial_files(self):
        out = self.work / "local"
        cleaned = []

        def fake_adb(serial, *args, **kwargs):
            inner = shlex.split(args[1])[2]
            if inner.startswith("rm -rf "):
                cleaned.append(shlex.split(inner)[2])
            return ""

        def fake_run(cmd, **kwargs):
            dst = Path(cmd[5])
            (dst / "a.raw").write_bytes(b"PARTIAL")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="protocol fault")

        with mock.patch.object(yh_replay, "adb", side_effect=fake_adb), \
             mock.patch.object(yh_replay.subprocess, "run", side_effect=fake_run):
            with self.assertRaisesRegex(RuntimeError, "protocol fault"):
                yh_replay.pull_files("DEV123", "/data/data/pkg/files/run/burst", out, ["a.raw"])

        self.assertFalse((out / "a.raw").exists())
        self.assertEqual(len(cleaned), 1)
        self.assertFalse(any(p.name.startswith(".yh_pull_") for p in out.iterdir()))

    def test_invalid_filenames_rejected_before_touching_device(self):
        with mock.patch.object(yh_replay, "adb") as m_adb:
            for bad in ("", ".", "..", "../a.raw", "sub/a.raw", "a\\b.raw"):
                with self.assertRaises(ValueError):
                    yh_replay.pull_files("DEV123", "/data/data/pkg/files/run", self.work / "o", [bad])
            m_adb.assert_not_called()

    def test_empty_names_is_noop(self):
        with mock.patch.object(yh_replay, "adb") as m_adb:
            yh_replay.pull_files("DEV123", "/data/data/pkg/files/run", self.work / "o", [])
            m_adb.assert_not_called()


if __name__ == "__main__":
    unittest.main()
