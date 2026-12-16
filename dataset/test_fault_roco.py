"""roco_replay pull paths under device faults.

Production runs `pull_files` (tar|gzip) or `pull_files_staged`, then ALWAYS the shared verification
(`device_sha256_files` + `verify_pulled_files`) before `complete_device_segment` may delete the segment on the
phone. These tests run that same sequence on the fake device: the whole flow must fail, or publish only files
that equal the phone's originals, and the phone's files must stay untouched.
"""
import os
import subprocess
import shlex
import tempfile
import unittest
from pathlib import Path

import roco_replay
from capture_run import device_sha256_files, verify_pulled_files
from fake_device import FakeDevice
from fault_contract import assert_pull_contract

SEG = "/data/local/tmp/i3dump/roco_seg"
NAMES = [f"f{i:010d}_replay_a0_8x8.raw" for i in range(1, 6)]
BIG = os.urandom(200000)  # incompressible, so gzip cannot shrink it below the injected cut point


def root(serial):
    def run(cmd):
        done = subprocess.run(["adb", "-s", serial, "shell", f"su -c {shlex.quote(cmd)}"], capture_output=True, text=True, timeout=30, check=True)
        return done.stdout
    return run


class _RocoBase:
    pull = None  # set by subclasses

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dev = FakeDevice(self.tmp.name)
        for i, n in enumerate(NAMES):
            self.dev.add_file(f"{SEG}/{n}", bytes([i + 1]) * 256)
        self.out = Path(self.tmp.name) / "out"
        self.out.mkdir()
        self.before = self.dev.snapshot(SEG)

    def use_big_first_file(self):
        self.dev.add_file(f"{SEG}/{NAMES[0]}", BIG)
        self.before = self.dev.snapshot(SEG)

    def flow(self, stale=(), names=NAMES, strict_local_on_failure=True):
        """pull, then the verification production performs before deleting. Returns (pull result, exception)."""
        for s in stale:
            (self.out / s).write_bytes(b"STALE")
        outcome = exc = None
        with self.dev.active(timeout_clamp=4):
            try:
                outcome = type(self).pull(self.dev.serial, SEG, self.out, names)
                sha = device_sha256_files(root(self.dev.serial), SEG, list(names))
                verify_pulled_files(self.out, list(names), expected_sha256=sha)
            except Exception as e:  # noqa: BLE001 - the contract covers every failure type
                exc = e
        assert_pull_contract(self, self.dev, SEG, self.out, names, self.before, None if exc else outcome, exc, stale=stale,
                             strict_local_on_failure=strict_local_on_failure)
        return outcome, exc

    def test_control_normal_flow_publishes_every_file(self):
        outcome, exc = self.flow()
        self.assertIsNone(exc)
        self.assertEqual(sorted(outcome), sorted(NAMES))

    def test_exit_0_but_one_file_missing_fails_the_flow(self):
        self.dev.inject("drop_files", names=[NAMES[3]])
        _, exc = self.flow()
        self.assertIsNotNone(exc, "success reported although a requested file never arrived")

    def test_transfer_loses_one_file_with_exit_0_while_the_phone_still_lists_it(self):
        # the phone's own sha256sum lists every file; only the transfer drops one. Only the local
        # verification (verify_pulled_files) can notice.
        self.dev.inject("drop_files", names=[NAMES[3]], where=["tar", "pull"])
        _, exc = self.flow()
        self.assertIsNotNone(exc, "a file lost in transfer (exit 0) must fail the flow before the phone's copy is deleted")

    def test_device_exit_code_swallowed_still_fails_on_missing_file(self):
        self.dev.inject("swallow_rc")
        self.dev.inject("drop_files", names=[NAMES[0]])
        _, exc = self.flow()
        self.assertIsNotNone(exc)

    def test_sha256sum_partial_listing_exit_1_fails_the_flow(self):
        self.dev.inject("partial_output", cmd="sha256sum", keep=2)
        _, exc = self.flow()
        self.assertIsNotNone(exc)

    def two_runs(self):
        _, exc1 = self.flow()
        self.assertIsNone(exc1)
        self.dev.add_file(f"{SEG}/extra.raw", b"E" * 64)
        self.before = self.dev.snapshot(SEG)
        _, exc2 = self.flow(names=["extra.raw"])
        self.assertIsNone(exc2)


class RocoStagedPullFaultTests(_RocoBase, unittest.TestCase):
    pull = staticmethod(roco_replay.pull_files_staged)

    def test_two_consecutive_runs_only_publish_their_own_files(self):
        self.two_runs()

    def test_adb_pull_aborts_midway_fails(self):
        self.dev.inject("pull_abort", files=2)
        _, exc = self.flow()
        self.assertIsNotNone(exc)

    def test_exit_0_but_corrupted_file_fails(self):
        self.dev.inject("corrupt", names=[NAMES[1]])
        _, exc = self.flow()
        self.assertIsNotNone(exc)

    def test_partial_stat_listing_exit_1_fails(self):
        self.dev.inject("partial_output", cmd="stat", keep=2)
        _, exc = self.flow()
        self.assertIsNotNone(exc)

    def test_stale_files_from_a_previous_run_are_not_reported_as_pulled(self):
        outcome, exc = self.flow(stale=["f9999999999_replay_a0_8x8.raw"])
        self.assertIsNone(exc)
        self.assertNotIn("f9999999999_replay_a0_8x8.raw", outcome)


class RocoTarPullFaultTests(_RocoBase, unittest.TestCase):
    pull = staticmethod(roco_replay.pull_files)

    def test_adb_stream_cut_midway_fails_the_flow(self):
        self.use_big_first_file()
        self.dev.inject("tar_abort", bytes=4096)
        _, exc = self.flow(strict_local_on_failure=False)
        self.assertIsNotNone(exc)

    @unittest.expectedFailure
    def test_adb_stream_cut_midway_leaves_no_unverified_file_behind(self):
        # FINDING: tar unpacks straight into the destination, so a stream cut mid-file leaves a truncated
        # f...raw next to the verified ones in the failed segment's directory (yh's staged pull uses a temp dir
        # and leaves nothing). It is never published (the manifest only lists recorded files), but the leftover
        # is unverified bytes. Remove expectedFailure once the tar pull unpacks into a temp dir and moves.
        self.use_big_first_file()
        self.dev.inject("tar_abort", bytes=4096)
        self.flow()

    def test_unpack_hang_times_out_and_fails_the_flow(self):
        self.use_big_first_file()
        self.dev.inject("hang", bytes=4096)
        _, exc = self.flow(strict_local_on_failure=False)
        self.assertIsNotNone(exc)

    @unittest.expectedFailure
    def test_two_consecutive_runs_only_publish_their_own_files(self):
        # FINDING: same cause as the stale-file case below: the result lists every file in the directory.
        self.two_runs()

    @unittest.expectedFailure
    def test_stale_files_from_a_previous_run_are_not_reported_as_pulled(self):
        # FINDING: pull_files returns every file in the local directory, not the requested names, so a leftover
        # from an earlier run is reported as pulled. Harmless today (verification re-checks the requested names and
        # each segment has its own directory); remove expectedFailure once pull_files returns only what it pulled.
        outcome, exc = self.flow(stale=["f9999999999_replay_a0_8x8.raw"])
        self.assertIsNone(exc)
        self.assertNotIn("f9999999999_replay_a0_8x8.raw", outcome)


if __name__ == "__main__":
    unittest.main()
