"""The fake device must itself behave: normal commands work, and every fault does what its name says."""
import subprocess
import tempfile
import unittest
from pathlib import Path

from fake_device import FakeDevice

SEG = "/data/local/tmp/i3dump/seg1"
FILES = {f"f{i}_replay_a0_4x4.raw": bytes([i]) * 64 for i in range(1, 4)}


def adb(serial, *args, **kw):
    return subprocess.run(["adb", "-s", serial, *args], capture_output=True, timeout=30, **kw)


class FakeDeviceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dev = FakeDevice(self.tmp.name)
        for n, d in FILES.items():
            self.dev.add_file(f"{SEG}/{n}", d)
        ctx = self.dev.active(timeout_clamp=3)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        self.out = Path(self.tmp.name) / "out"
        self.out.mkdir()

    def su(self, cmd):
        return adb(self.dev.serial, "shell", f"su -c '{cmd}'")

    def test_normal_ls_sha_tar_roundtrip(self):
        r = self.su(f"ls {SEG}; echo __hgamey_done__$?")
        self.assertEqual(r.returncode, 0)
        self.assertEqual(r.stdout.decode().split(), sorted(FILES) + ["__hgamey_done__0"])
        r = self.su(f"cd {SEG} && sha256sum f*_replay_*.raw")
        self.assertEqual(len(r.stdout.decode().splitlines()), 3)
        tar = adb(self.dev.serial, "exec-out", f"su -c 'cd {SEG} && tar -cf - f1_replay_a0_4x4.raw'")
        self.assertEqual(tar.returncode, 0)
        x = subprocess.run(["tar", "-C", str(self.out), "-xf", "-"], input=tar.stdout, check=True)
        self.assertEqual((self.out / "f1_replay_a0_4x4.raw").read_bytes(), FILES["f1_replay_a0_4x4.raw"])
        self.assertEqual(x.returncode, 0)

    def test_pull_whole_dir(self):
        r = adb(self.dev.serial, "pull", f"{SEG}/.", str(self.out))
        self.assertEqual(r.returncode, 0)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), sorted(FILES))

    def test_ls_partial_exits_1(self):
        self.dev.inject("partial_output", cmd="ls", keep=1)
        r = self.su(f"ls {SEG}; echo __hgamey_done__$?")
        names = r.stdout.decode().split()
        self.assertEqual(names, [sorted(FILES)[0], "__hgamey_done__1"])

    def test_times_limits_a_fault_to_the_first_calls(self):
        self.dev.inject("partial_output", cmd="ls", keep=0, times=1)
        first = self.su(f"ls {SEG}; echo __hgamey_done__$?").stdout.decode().split()
        second = self.su(f"ls {SEG}; echo __hgamey_done__$?").stdout.decode().split()
        self.assertEqual(first, ["__hgamey_done__1"])
        self.assertEqual(second[-1], "__hgamey_done__0")
        self.assertEqual(len(second), 4)

    def test_sha256sum_partial_exits_1(self):
        self.dev.inject("partial_output", cmd="sha256sum", keep=1)
        r = self.su(f"cd {SEG} && sha256sum f*.raw; echo __hgamey_done__$?")
        lines = r.stdout.decode().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[-1], "__hgamey_done__1")

    def test_drop_files_exit_zero_tar_and_sha_and_pull(self):
        self.dev.inject("drop_files", names=["f2_*"])
        tar = adb(self.dev.serial, "exec-out", f"su -c 'cd {SEG} && tar -cf - f1_replay_a0_4x4.raw f2_replay_a0_4x4.raw f3_replay_a0_4x4.raw'")
        self.assertEqual(tar.returncode, 0)
        listing = subprocess.run(["tar", "-tf", "-"], input=tar.stdout, capture_output=True, check=True).stdout.decode().split()
        self.assertEqual(sorted(listing), ["f1_replay_a0_4x4.raw", "f3_replay_a0_4x4.raw"])
        r = self.su(f"cd {SEG} && sha256sum f*.raw; echo __hgamey_done__$?")
        self.assertNotIn("f2_replay", r.stdout.decode())
        self.assertIn("__hgamey_done__0", r.stdout.decode())
        p = adb(self.dev.serial, "pull", f"{SEG}/.", str(self.out))
        self.assertEqual(p.returncode, 0)
        self.assertEqual(sorted(x.name for x in self.out.iterdir()), ["f1_replay_a0_4x4.raw", "f3_replay_a0_4x4.raw"])

    def test_tar_abort_cuts_the_stream_and_exits_nonzero(self):
        self.dev.add_file(f"{SEG}/big.raw", b"x" * 100000)
        self.dev.inject("tar_abort", bytes=2048)
        tar = adb(self.dev.serial, "exec-out", f"su -c 'cd {SEG} && tar -cf - big.raw'")
        self.assertNotEqual(tar.returncode, 0)
        self.assertEqual(len(tar.stdout), 2048)

    def test_hang_stalls_until_the_timeout(self):
        self.dev.add_file(f"{SEG}/big.raw", b"x" * 100000)
        self.dev.inject("hang", bytes=1024)
        with self.assertRaises(subprocess.TimeoutExpired):
            subprocess.run(["adb", "-s", self.dev.serial, "exec-out", f"su -c 'cd {SEG} && tar -cf - big.raw'"],
                           capture_output=True, timeout=2)

    def test_pull_abort_and_corrupt(self):
        self.dev.inject("pull_abort", files=1)
        r = adb(self.dev.serial, "pull", f"{SEG}/.", str(self.out))
        self.assertEqual(r.returncode, 1)
        self.assertEqual(len(list(self.out.iterdir())), 1)
        self.dev.clear_faults()
        other = Path(self.tmp.name) / "out2"
        other.mkdir()
        self.dev.inject("corrupt", names=["f3_*"])
        self.assertEqual(adb(self.dev.serial, "pull", f"{SEG}/.", str(other)).returncode, 0)
        self.assertEqual((other / "f1_replay_a0_4x4.raw").read_bytes(), FILES["f1_replay_a0_4x4.raw"])
        got = (other / "f3_replay_a0_4x4.raw").read_bytes()
        self.assertEqual(len(got), 64)
        self.assertNotEqual(got, FILES["f3_replay_a0_4x4.raw"])

    def test_swallow_rc_and_lie_sentinel(self):
        self.dev.inject("swallow_rc")
        r = self.su("ls /data/no/such/dir")
        self.assertEqual(r.returncode, 0)
        self.dev.clear_faults()
        self.assertNotEqual(self.su("ls /data/no/such/dir").returncode, 0)
        self.dev.inject("lie_sentinel")
        r = self.su("ls /data/no/such/dir; echo __hgamey_done__$?")
        self.assertIn("__hgamey_done__0", r.stdout.decode())

    def test_ls_omits_a_file_with_exit_0(self):
        self.dev.inject("drop_files", names=["f2_*"], where=["ls"])
        r = self.su(f"ls {SEG}; echo __hgamey_done__$?")
        names = r.stdout.decode().split()
        self.assertNotIn("f2_replay_a0_4x4.raw", names)
        self.assertEqual(names[-1], "__hgamey_done__0")
        # transfer-only drops leave ls alone
        self.dev.clear_faults()
        self.dev.inject("drop_files", names=["f2_*"], where=["tar", "pull"])
        self.assertIn("f2_replay_a0_4x4.raw", self.su(f"ls {SEG}").stdout.decode())

    def test_alias_maps_pid_and_time_stamped_directories(self):
        self.dev.alias(r"/data/data/app/files/rb_[A-Za-z0-9._-]+", "/data/data/app/files/rb_fixed")
        self.dev.add_file("/data/data/app/files/rb_fixed/a.txt", b"hi")
        r = self.su("cat /data/data/app/files/rb_20261216-1-abcdef/a.txt")
        self.assertEqual(r.stdout, b"hi")

    def test_on_command_creates_files_after_the_trigger_runs(self):
        self.dev.on_command(r"setprop debug\.go burst", {"/data/local/tmp/out/x.raw": b"X" * 8})
        self.assertEqual(self.dev.snapshot("/data/local/tmp/out"), {})
        self.su("setprop debug.go burst")
        self.assertEqual(list(self.dev.snapshot("/data/local/tmp/out")), ["x.raw"])

    def test_snapshot_reports_originals(self):
        snap = self.dev.snapshot(SEG)
        self.assertEqual(sorted(snap), sorted(FILES))
        self.su(f"rm {SEG}/f1_replay_a0_4x4.raw")
        self.assertEqual(sorted(self.dev.snapshot(SEG)), sorted(FILES)[1:])


if __name__ == "__main__":
    unittest.main()
