"""gi_replay.check_pair_segment / pull_tar under device faults, with no patching of the device layer.

check_pair_segment decides whether a segment may be deleted from the phone (`verified`). Contract:
verified=True  =>  every file it reports is published locally and equals the phone's original (size + sha256);
broken=True    =>  not verified (the phone's original stays).
"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import gi_replay
from fake_device import FakeDevice
from fault_contract import local_digests

SEG = "/data/local/tmp/i3dump/b0"
META = {"summary.json": b'{"first_frame":40,"last_frame":41}\n',
        "index.csv": b"seq,frame,t_ns,dt_ns,gap_before,file,write_us\n0,40,1,0,0,a,1\n1,41,2,1,0,b,1\n"}


def frame(n, mv=2048, fill=0):
    raws = {f"f00000000{n}_replay_t_a0_32x16.raw": bytes([n + fill]) * 2048, f"f00000000{n}_replay_v_a0_32x16.raw": bytes([n + 1 + fill]) * mv}
    record = json.dumps({"frame": n, "files": sorted(raws)}).encode() + b"\n"
    return {**raws, f"f00000000{n}.replay.json": record}


class GiPairSegmentFaultTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dev = FakeDevice(self.tmp.name)
        for name, data in {**META, **frame(40), **frame(41)}.items():
            self.dev.add_file(f"{SEG}/{name}", data)
        self.before = self.dev.snapshot(SEG)
        self.work = Path(self.tmp.name) / "stage"
        self.work.mkdir()
        # what the kept frame's own pull brought back (its record is renamed to <label>_*)
        renamed = {"f0000000041.replay.json": "b0_replay.json", "summary.json": "b0_summary.json", "index.csv": "b0_index.csv"}
        for name, data in {**META, **frame(41)}.items():
            (self.work / renamed.get(name, name)).write_bytes(data)

    def check(self, **kw):
        with self.dev.active(timeout_clamp=5):
            result = gi_replay.check_pair_segment(self.dev.serial, SEG, "0000000041", "0000000040", str(self.work), "b0", **kw)
        self.assert_contract(result)
        return result

    def assert_contract(self, result):
        self.assertEqual(self.dev.snapshot(SEG), self.before, "check_pair_segment must never touch the phone's files")
        if result["broken"]:
            self.assertFalse(result["verified"], "a broken segment must not be deletable")
        if result["verified"]:
            got = local_digests(self.work)
            for group in ("files", "previous_files"):
                for name, info in (result.get(group) or {}).items():
                    self.assertIn(name, got, f"{name} reported as verified but not published")
                    self.assertEqual(got[name], self.before[name], f"{name} published differs from the phone's original")
                    self.assertEqual(info["sha256"], self.before[name])

    def test_control_paired_and_verified(self):
        result = self.check()
        self.assertEqual((result["error"], result["broken"], result["verified"]), (None, False, True))
        self.assertEqual(sorted(result["previous_files"]), ["f0000000040_replay_t_a0_32x16.raw", "f0000000040_replay_v_a0_32x16.raw"])

    def test_sha256sum_exit_1_on_the_kept_frame_is_broken_and_kept(self):
        self.dev.inject("partial_output", cmd="sha256sum", keep=1)
        result = self.check()
        self.assertEqual((result["broken"], result["verified"]), (True, False))

    def test_sha256sum_exit_code_swallowed_but_files_missing_is_not_verified(self):
        self.dev.inject("swallow_rc")
        self.dev.inject("drop_files", names=["f0000000041_replay_v_*"])
        result = self.check()
        self.assertEqual((result["broken"], result["verified"]), (True, False))

    def test_previous_frame_transfer_aborts_once_then_succeeds(self):
        self.dev.inject("tar_abort", bytes=300, times=1)
        result = self.check()
        self.assertEqual((result["error"], result["broken"], result["verified"]), (None, False, True))
        self.assertEqual(len(result["previous_files"]), 2)

    def test_previous_frame_transfer_fails_three_times_is_dropped_with_an_explicit_note(self):
        self.dev.inject("tar_abort", bytes=300)
        result = self.check()
        self.assertTrue(result["error"].startswith("前帧 40 缺失：传输失败 3 次，已丢弃"), result["error"])
        self.assertEqual((result["broken"], result["verified"]), (False, True))
        self.assertFalse([n for n in local_digests(self.work) if n.startswith("f0000000040")], "dropped frame must leave no files")

    def test_previous_frame_unpack_hang_is_treated_as_a_failed_transfer(self):
        self.dev.inject("hang", bytes=300)
        result = self.check()
        self.assertTrue(result["error"].startswith("前帧 40 缺失"), result["error"])
        self.assertFalse([n for n in local_digests(self.work) if n.startswith("f0000000040")])

    def test_previous_frame_transfer_loses_a_file_with_exit_0_is_dropped_not_published_short(self):
        # the phone's sha256sum lists both previous-frame raws; only the tar stream omits one (exit 0)
        self.dev.inject("drop_files", names=["f0000000040_replay_v_*"], where=["tar"])
        result = self.check()
        self.assertTrue(result["error"].startswith("前帧 40 缺失：传输失败 3 次，已丢弃"), result["error"])
        self.assertEqual((result["broken"], result["verified"]), (False, True))
        self.assertFalse([n for n in local_digests(self.work) if n.startswith("f0000000040")])

    def test_kept_frame_pull_check_notices_a_file_lost_in_transfer(self):
        # the kept frame's local copy is missing one raw although the phone has it: broken, kept on the phone
        (self.work / "f0000000041_replay_v_a0_32x16.raw").unlink()
        result = self.check()
        self.assertEqual((result["broken"], result["verified"]), (True, False))

    def test_previous_frame_pulled_with_a_missing_file_exit_0_is_not_paired(self):
        self.dev.inject("drop_files", names=["f0000000040_replay_v_*"], times=None)
        # sha256sum for the previous frame also omits it, so the device side disagrees with the frame at hand
        result = self.check()
        self.assertIsNotNone(result["error"], "a short previous frame must be reported, not silently accepted")
        self.assertNotIn("previous_files", result)
        self.assertFalse([n for n in local_digests(self.work) if n.startswith("f0000000040")])

    def test_stale_previous_frame_files_from_an_earlier_attempt_are_cleared(self):
        (self.work / "f0000000040_replay_t_a0_32x16.raw").write_bytes(b"STALE-FROM-LAST-RUN")
        (self.work / "f0000000040.replay.json").write_bytes(b"{}")
        result = self.check()
        self.assertEqual((result["error"], result["verified"]), (None, True))
        got = local_digests(self.work)
        self.assertEqual(got["f0000000040_replay_t_a0_32x16.raw"], self.before["f0000000040_replay_t_a0_32x16.raw"])

    def test_two_consecutive_segments_only_publish_their_own_files(self):
        first = self.check()
        self.assertTrue(first["verified"])
        other = Path(self.tmp.name) / "stage2"
        other.mkdir()
        # a second segment on the same phone reuses the frame numbers with different bytes
        for name, data in {**frame(40, fill=100), **frame(41, fill=100)}.items():
            self.dev.add_file(f"{SEG.replace('b0', 'b1')}/{name}", data)
        for name, data in META.items():
            self.dev.add_file(f"{SEG.replace('b0', 'b1')}/{name}", data)
        renamed = {"f0000000041.replay.json": "b1_replay.json", "summary.json": "b1_summary.json", "index.csv": "b1_index.csv"}
        for name, data in {**META, **frame(41, fill=100)}.items():
            (other / renamed.get(name, name)).write_bytes(data)
        with self.dev.active(timeout_clamp=5):
            second = gi_replay.check_pair_segment(self.dev.serial, SEG.replace("b0", "b1"), "0000000041", "0000000040", str(other), "b1")
        self.assertTrue(second["verified"], second)
        b1 = self.dev.snapshot(SEG.replace("b0", "b1"))
        got = local_digests(other)
        self.assertEqual(got["f0000000041_replay_v_a0_32x16.raw"], b1["f0000000041_replay_v_a0_32x16.raw"])
        self.assertEqual(local_digests(self.work)["f0000000041_replay_v_a0_32x16.raw"], self.before["f0000000041_replay_v_a0_32x16.raw"])


class GiPullTarFaultTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dev = FakeDevice(self.tmp.name)
        import os
        self.payload = {f"f{i}.raw": os.urandom(30000) for i in range(3)}
        for n, d in self.payload.items():
            self.dev.add_file(f"{SEG}/{n}", d)
        self.out = Path(self.tmp.name) / "out"
        self.out.mkdir()
        self.before = self.dev.snapshot(SEG)

    def pull(self):
        with self.dev.active(timeout_clamp=4):
            gi_replay.pull_tar(self.dev.serial, SEG, "f*.raw", str(self.out), 4)

    def test_control(self):
        self.pull()
        self.assertEqual(local_digests(self.out), self.before)

    def test_stream_cut_midway_raises_and_keeps_originals(self):
        self.dev.inject("tar_abort", bytes=5000)
        with self.assertRaises(Exception):
            self.pull()
        self.assertEqual(self.dev.snapshot(SEG), self.before)

    def test_hang_raises_instead_of_blocking_forever(self):
        self.dev.inject("hang", bytes=5000)
        with self.assertRaises(Exception):
            self.pull()
        self.assertEqual(self.dev.snapshot(SEG), self.before)


if __name__ == "__main__":
    unittest.main()
