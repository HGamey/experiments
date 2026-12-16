"""The shared capture path (CaptureRun + list/sha256/verify helpers) under device faults.

`segment_flow` is the order every entry point uses before a phone segment may be deleted:
list (fail-closed) -> pull -> sha256 on the phone -> local verification -> record -> complete_device_segment(delete).
"""
import json
import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

import capture_run
import yh_replay
from capture_run import CaptureRunError, device_sha256_files, list_device_dir, probe_device_segment_files, verify_pulled_files
from fake_device import FakeDevice

PARENT = "/data/local/tmp/i3dump"
RAW = "f0000000040_replay_a0_8x8.raw"


def root_fn(serial):
    def run(cmd):
        done = subprocess.run(["adb", "-s", serial, "shell", f"su -c {shlex.quote(cmd)}"], capture_output=True, text=True, timeout=30, check=True)
        return done.stdout
    return run


class CaptureRunFaultTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dev = FakeDevice(self.tmp.name)
        self.out_root = Path(self.tmp.name) / "runs"
        self.out_root.mkdir()
        self.root = root_fn(self.dev.serial)
        ctx = self.dev.active(timeout_clamp=4)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def open_run(self):
        return capture_run.CaptureRun.open(self.out_root, prefix="fault", script="fault_test.py", package="com.test.game",
                                           device_parent=PARENT, device_prefix="cap")

    def put_segment(self, run, segment, raw_bytes, frame=40):
        d = run.device_segment_dir(segment)
        self.dev.add_file(f"{d}/{RAW.replace('40', str(frame))}", raw_bytes)
        self.dev.add_file(f"{d}/replay.json", json.dumps({"frame": frame, "files": [RAW.replace("40", str(frame))]}))
        return d

    def segment_flow(self, run, segment, frame=40):
        seg_dir = run.device_segment_dir(segment)
        local = run.reserve_segment_dir(segment)
        run.mark_device_segment_pending(segment, seg_dir, local_dir=local)
        files = list_device_dir(self.root, seg_dir)
        yh_replay.pull_files(self.dev.serial, seg_dir, local, files)
        sha = device_sha256_files(self.root, seg_dir, files)
        verify_pulled_files(local, files, expected_sha256=sha)
        raw = RAW.replace("40", str(frame))
        run.record_frame(frame, segment=segment, replay_path=local / "replay.json", raw_paths=[local / raw])
        run.complete_device_segment(segment, lambda: self.root(f"rm -rf {shlex.quote(seg_dir)}"))
        return local

    def test_control_segment_is_deleted_from_the_phone_only_after_verification(self):
        run = self.open_run()
        seg_dir = self.put_segment(run, "seg1", os.urandom(256))
        local = self.segment_flow(run, "seg1")
        self.assertTrue((local / RAW).is_file())
        self.assertEqual(self.dev.snapshot(seg_dir), {}, "verified segment may be removed from the phone")

    def test_same_file_name_in_two_segments_never_overwrites(self):
        # `replay.json` exists in every segment with different content: each must be published into its own
        # directory and recorded under its own path with its own sha256.
        run = self.open_run()
        da = self.put_segment(run, "seg_a", os.urandom(256), frame=40)
        db = self.put_segment(run, "seg_b", os.urandom(256), frame=41)
        doc_a, doc_b = self.dev.path(f"{da}/replay.json").read_bytes(), self.dev.path(f"{db}/replay.json").read_bytes()
        self.assertNotEqual(doc_a, doc_b)
        la = self.segment_flow(run, "seg_a", frame=40)
        lb = self.segment_flow(run, "seg_b", frame=41)
        self.assertNotEqual(la, lb)
        self.assertEqual((la / "replay.json").read_bytes(), doc_a)
        self.assertEqual((lb / "replay.json").read_bytes(), doc_b)
        recorded = {f["segment"]: f["replay_json"] for f in run.frames}
        self.assertEqual(len(set(recorded.values())), 2)
        self.assertEqual(run.files[recorded["seg_a"]]["sha256"], capture_run.sha256_file(la / "replay.json")[1])
        self.assertEqual(run.files[recorded["seg_b"]]["sha256"], capture_run.sha256_file(lb / "replay.json")[1])

    def test_reserving_an_existing_segment_directory_is_refused_and_leaves_it_alone(self):
        run = self.open_run()
        stale = run.run_dir / "seg1"
        stale.mkdir()
        (stale / "old.raw").write_bytes(b"previous attempt")
        with self.assertRaises(CaptureRunError):
            run.reserve_segment_dir("seg1")
        self.assertEqual((stale / "old.raw").read_bytes(), b"previous attempt")

    def test_two_consecutive_runs_use_separate_directories_and_only_publish_their_own(self):
        r1, r2 = self.open_run(), self.open_run()
        self.assertNotEqual(r1.run_dir, r2.run_dir)
        self.assertNotEqual(r1.device_segment_dir("seg1"), r2.device_segment_dir("seg1"))
        d1 = self.put_segment(r1, "seg1", b"A" * 256)
        d2 = self.put_segment(r2, "seg1", b"B" * 256)
        l1 = self.segment_flow(r1, "seg1")
        l2 = self.segment_flow(r2, "seg1")
        self.assertEqual((l1 / RAW).read_bytes(), b"A" * 256)
        self.assertEqual((l2 / RAW).read_bytes(), b"B" * 256)
        self.assertEqual(sorted(p.name for p in l2.iterdir()), sorted(["replay.json", RAW]))
        self.assertEqual((self.dev.snapshot(d1), self.dev.snapshot(d2)), ({}, {}))

    def test_ls_partial_output_exit_1_fails_closed_before_anything_is_pulled_or_deleted(self):
        run = self.open_run()
        seg_dir = self.put_segment(run, "seg1", os.urandom(256))
        before = self.dev.snapshot(seg_dir)
        self.dev.inject("partial_output", cmd="ls", keep=1)
        with self.assertRaises(CaptureRunError):
            list_device_dir(self.root, seg_dir)
        with self.assertRaises(CaptureRunError):
            self.segment_flow(run, "seg1")
        self.assertEqual(self.dev.snapshot(seg_dir), before)
        self.assertEqual(probe_device_segment_files(self.root, seg_dir)[0], False, "a failing ls must not be read as 'empty or absent'")

    def test_device_exit_code_swallowed_by_adb_is_still_caught_by_the_completion_marker(self):
        run = self.open_run()
        seg_dir = self.put_segment(run, "seg1", os.urandom(256))
        before = self.dev.snapshot(seg_dir)
        self.dev.inject("swallow_rc")
        self.dev.inject("partial_output", cmd="ls", keep=1)
        with self.assertRaises(CaptureRunError):
            list_device_dir(self.root, seg_dir)
        with self.assertRaises(CaptureRunError):
            self.segment_flow(run, "seg1")
        self.assertEqual(self.dev.snapshot(seg_dir), before)

    def test_transfer_loses_a_file_with_exit_0_and_the_phone_segment_is_kept(self):
        run = self.open_run()
        seg_dir = self.put_segment(run, "seg1", os.urandom(256))
        before = self.dev.snapshot(seg_dir)
        self.dev.inject("drop_files", names=[RAW], where=["pull"])
        with self.assertRaises(Exception):
            self.segment_flow(run, "seg1")
        self.assertEqual(self.dev.snapshot(seg_dir), before, "the phone's originals must survive a failed verification")

    def test_cannot_delete_a_segment_that_was_never_recorded(self):
        run = self.open_run()
        seg_dir = self.put_segment(run, "seg1", os.urandom(256))
        run.mark_device_segment_pending("seg1", seg_dir)
        with self.assertRaises(CaptureRunError):
            run.complete_device_segment("seg1", lambda: self.root(f"rm -rf {shlex.quote(seg_dir)}"))
        self.assertTrue(self.dev.snapshot(seg_dir))


if __name__ == "__main__":
    unittest.main()
