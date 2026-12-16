"""End to end: the real roco_replay.capture (burst) on the fake device under device faults.

Only the gray-layer session (a host-side process) is stubbed. The device is the fake adb with a real sh.
Contract (TEAM.md): for every original the phone had, either it is still on the phone unchanged, or it was
published locally with the same sha256. Nothing may be lost, and nothing unverified may be published.
Pattern from the one-off review driver for experiments#87.
"""
import contextlib
import hashlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import roco_replay as roco
import test_roco_release as fixture
from fake_device import FakeDevice

BASE_DEV = "/data/data/com.tencent.nrc/files/rb_1_1"
BURST = f"{BASE_DEV}/burst"


class _Session:
    rc = None

    def __init__(self, ctrl):
        self.ctrl = Path(ctrl)

    def poll(self):
        return self.rc

    def send_signal(self, _sig):
        self.rc = 0
        self.ctrl.mkdir(parents=True, exist_ok=True)
        (self.ctrl / "session-control.json").write_text(json.dumps({"recovery": {"status": "reported_complete"}}))

    def wait(self, timeout=None):
        return 0


class RocoCaptureFaultTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dev = FakeDevice(self.root / "fake")
        self.dev.alias(r"/data/data/com\.tencent\.nrc/files/rb_[A-Za-z0-9._-]+", BASE_DEV)
        # synthetic burst the phone "captured": two frames, one tier
        self.dev.add_file(f"/storage/emulated/0/Android/data/{roco.PACKAGE}/files/gles_layer_out.json", json.dumps({"frames": 100, "last_frame_draws": 220}))
        self.expected = self.game_writes_burst(frames=(1000, 1001))
        self.jid = self.root / "b1c2d3e4f5a6"
        self.out = self.jid / "roco_replay"

    def game_writes_burst(self, frames):
        """The game writes this burst once the trigger property is set; returns {name: sha256} of the originals."""
        host_src = self.root / f"src_{frames[0]}"
        fixture.RocoReleasePipelineTests()._make_fake_burst_device_files(host_src, [(44, 20)], frames=frames)
        files = {f"{BURST}/{p.name}": p.read_bytes() for p in sorted(host_src.iterdir()) if p.is_file()}
        self.dev.on_command(r"setprop debug\.knobs\.gles_replay_go burst", files)
        digests = {Path(k).name: hashlib.sha256(v).hexdigest() for k, v in files.items()}
        self.assertTrue(any(n.endswith(".raw") for n in digests))
        return digests

    def capture(self):
        ctrl = self.jid / "roco_replay_control"
        real_popen = subprocess.Popen

        def popen(argv, *a, **kw):
            if list(argv[1:3]) == ["gray-layer", "session"]:
                return _Session(ctrl)
            return real_popen(argv, *a, **kw)

        args = fixture._base_args(None, direct_mount=False, stay_title=True, heights=(20,), burst=2, burst_motion="static")
        with self.dev.active(timeout_clamp=8), \
                patch.object(roco, "phonefarm_supports_gles_api", return_value=True), \
                patch.object(roco.replay.ab, "pf_json", return_value=(0, {"phase": "ready", "session_id": "local-fixture"})), \
                patch.object(subprocess, "Popen", side_effect=popen), \
                patch.dict(os.environ, {"PF_LOCK_FDS": ""}), \
                contextlib.redirect_stdout(io.StringIO()):
            rc = roco.capture(args, self.out)
        report = json.loads((self.out / "report.json").read_text())
        return rc, report

    def local_burst(self):
        d = self.out / "burst"
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir() if p.is_file()} if d.is_dir() else {}

    def assert_contract(self, rc, report):
        on_phone, local = self.dev.snapshot(BURST), self.local_burst()
        for name, digest in self.expected.items():
            if name in on_phone:
                self.assertEqual(on_phone[name], digest, f"{name} on the phone was altered")
            else:
                self.assertEqual(local.get(name), digest, f"{name} is gone from the phone and was not published intact")
        for name, digest in local.items():
            if name in self.expected:
                self.assertEqual(digest, self.expected[name], f"published {name} differs from the phone's original")
        if rc == 0 and not report.get("error"):
            self.assertEqual(on_phone, {}, "a clean success removes the verified segment from the phone")
            self.assertTrue(all(local.get(n) == d for n, d in self.expected.items()), "success but not everything was published")

    def run_case(self, expect_success):
        rc, report = self.capture()
        self.assert_contract(rc, report)
        if expect_success:
            self.assertEqual((rc, report.get("error")), (0, None))
        else:
            self.assertTrue(rc != 0 or report.get("error"), "a faulty phone must not be reported as a clean capture")
            self.assertTrue(self.dev.snapshot(BURST), "failed capture must keep the phone's originals")
        return rc, report

    def test_control_normal_capture_publishes_and_clears_the_phone(self):
        self.run_case(expect_success=True)

    def test_ls_prints_part_of_the_directory_and_exits_1(self):
        self.dev.inject("partial_output", cmd="ls", keep=1)
        self.run_case(expect_success=False)

    def test_ls_succeeds_but_omits_a_raw(self):
        raw = next(n for n in self.expected if n.endswith(".raw"))
        self.dev.inject("drop_files", names=[raw], where=["ls"])
        self.run_case(expect_success=False)

    def test_transfer_exits_1_after_part_of_the_files(self):
        self.dev.inject("pull_abort", files=1)
        self.run_case(expect_success=False)

    def test_transfer_exits_0_but_loses_a_raw(self):
        raw = next(n for n in self.expected if n.endswith(".raw"))
        self.dev.inject("drop_files", names=[raw], where=["pull", "tar"])
        self.run_case(expect_success=False)

    def test_transfer_exits_0_with_a_flipped_bit(self):
        raw = next(n for n in self.expected if n.endswith(".raw"))
        self.dev.inject("corrupt", names=[raw])
        self.run_case(expect_success=False)

    def test_device_exit_codes_swallowed_by_adb_and_a_file_lost(self):
        raw = next(n for n in self.expected if n.endswith(".raw"))
        self.dev.inject("swallow_rc")
        self.dev.inject("drop_files", names=[raw], where=["pull", "tar"])
        self.run_case(expect_success=False)

    def test_second_capture_into_the_same_job_directory_is_refused_and_mixes_nothing_in(self):
        self.run_case(expect_success=True)
        first_files = {p.name: p.read_bytes() for p in (self.out / "burst").iterdir() if p.is_file()}
        # the same job directory again while the phone would write a different burst
        self.dev.clear_triggers()
        second = self.game_writes_burst(frames=(2000, 2001))
        rc, _report = self.capture()
        self.assertNotEqual(rc, 0, "a used capture directory must not be reused")
        now = {p.name: p.read_bytes() for p in (self.out / "burst").iterdir() if p.is_file()}
        self.assertEqual(now, first_files, "the first run's published files changed")
        self.assertFalse([n for n in second if n.startswith("f00000020") and n in now], "second burst's frames leaked into the first run's directory")


if __name__ == "__main__":
    unittest.main()
