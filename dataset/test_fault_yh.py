"""yh_replay.pull_files under device faults. Real sh/ls/tar/sha256sum behind a fake adb: see fake_device.py."""
import tempfile
import unittest
from pathlib import Path

import yh_replay
from fake_device import FakeDevice
from fault_contract import assert_pull_contract

SEG = "/data/local/tmp/i3dump/yh_seg"
NAMES = [f"f{i:010d}_replay_a0_8x8.raw" for i in range(1, 6)]


class YhPullFaultTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dev = FakeDevice(self.tmp.name)
        for i, n in enumerate(NAMES):
            self.dev.add_file(f"{SEG}/{n}", bytes([i + 1]) * 256)
        self.out = Path(self.tmp.name) / "out"
        self.before = self.dev.snapshot(SEG)

    def run_pull(self, stale=(), names=NAMES):
        for s in stale:
            self.out.mkdir(exist_ok=True)
            (self.out / s).write_bytes(b"STALE")
        outcome = exc = None
        with self.dev.active(timeout_clamp=5):
            try:
                outcome = yh_replay.pull_files(self.dev.serial, SEG, self.out, names)
            except Exception as e:  # noqa: BLE001 - the contract covers any failure type
                exc = e
        assert_pull_contract(self, self.dev, SEG, self.out, names, self.before, outcome, exc, stale=stale)
        return outcome, exc

    def test_control_normal_pull_publishes_every_file(self):
        outcome, exc = self.run_pull()
        self.assertIsNone(exc)
        self.assertEqual(sorted(outcome), sorted(NAMES))

    def test_ls_partial_exit_1_never_reaches_a_silent_success(self):
        self.dev.inject("partial_output", cmd="stat", keep=2)
        _, exc = self.run_pull()
        self.assertIsNotNone(exc, "a partial stat listing (exit 1) must fail the segment")

    def test_sha256sum_partial_exit_1_fails(self):
        self.dev.inject("partial_output", cmd="sha256sum", keep=2)
        _, exc = self.run_pull()
        self.assertIsNotNone(exc)

    def test_adb_pull_aborts_midway_fails_and_keeps_originals(self):
        self.dev.inject("pull_abort", files=2)
        _, exc = self.run_pull()
        self.assertIsNotNone(exc)

    def test_adb_pull_exit_0_but_missing_file_fails(self):
        self.dev.inject("drop_files", names=[NAMES[2]])
        _, exc = self.run_pull()
        self.assertIsNotNone(exc)

    def test_transfer_loses_a_file_with_exit_0_while_the_phone_still_lists_it(self):
        self.dev.inject("drop_files", names=[NAMES[2]], where=["pull"])
        _, exc = self.run_pull()
        self.assertIsNotNone(exc)

    def test_adb_pull_exit_0_but_corrupted_file_fails(self):
        self.dev.inject("corrupt", names=[NAMES[1]])
        _, exc = self.run_pull()
        self.assertIsNotNone(exc)

    def test_device_exit_code_swallowed_by_adb_still_detected(self):
        self.dev.inject("swallow_rc")
        self.dev.inject("drop_files", names=[NAMES[0]])
        _, exc = self.run_pull()
        self.assertIsNotNone(exc)

    def test_stale_files_from_a_previous_run_are_not_published_or_reported(self):
        outcome, exc = self.run_pull(stale=["f9999999999_replay_a0_8x8.raw"])
        self.assertIsNone(exc)
        self.assertNotIn("f9999999999_replay_a0_8x8.raw", outcome)

    def test_two_consecutive_runs_only_publish_their_own_files(self):
        first, exc1 = self.run_pull()
        self.assertIsNone(exc1)
        self.dev.add_file(f"{SEG}/extra.raw", b"E" * 64)
        self.before = self.dev.snapshot(SEG)
        second, exc2 = self.run_pull(names=["extra.raw"])
        self.assertIsNone(exc2)
        self.assertEqual(sorted(second), ["extra.raw"])


if __name__ == "__main__":
    unittest.main()
