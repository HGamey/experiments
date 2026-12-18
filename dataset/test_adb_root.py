import shlex
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

DATASET_DIR = Path(__file__).resolve().parent
GFRC_DIR = DATASET_DIR.parent / "gfrc"
for p in (str(DATASET_DIR), str(GFRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import adb_root  # noqa: E402
import gfrc_ab  # noqa: E402
import gi_nav  # noqa: E402
import gi_replay  # noqa: E402
import roco_replay  # noqa: E402
import yh_replay  # noqa: E402


class TestAdbRoot(unittest.TestCase):
    def setUp(self):
        adb_root.clear_direct_root_cache()

    def tearDown(self):
        adb_root.clear_direct_root_cache()

    def test_is_direct_root_uid_zero_and_cached(self):
        cp = subprocess.CompletedProcess(["adb"], 0, "0\n", "")
        with patch("adb_root._run_id_probe", return_value=cp) as mock_probe:
            self.assertTrue(adb_root.is_direct_root("HARMONY_SER"))
            self.assertTrue(adb_root.is_direct_root("HARMONY_SER"))
            self.assertEqual(mock_probe.call_count, 1)
            self.assertEqual(mock_probe.call_args.args[0], "HARMONY_SER")

    def test_is_direct_root_uid_full_id_format(self):
        cp = subprocess.CompletedProcess(["adb"], 0, "uid=0(root) gid=0(root) context=u:r:su:s0\n", "")
        with patch("adb_root._run_id_probe", return_value=cp):
            self.assertTrue(adb_root.is_direct_root("HARMONY_ID"))

    def test_is_direct_root_non_root_and_cached(self):
        cp = subprocess.CompletedProcess(["adb"], 0, "2000\n", "")
        with patch("adb_root._run_id_probe", return_value=cp) as mock_probe:
            self.assertFalse(adb_root.is_direct_root("REDMAGIC_SER"))
            self.assertFalse(adb_root.is_direct_root("REDMAGIC_SER"))
            self.assertEqual(mock_probe.call_count, 1)

    def test_probe_failure_falls_back_without_poisoning_cache(self):
        with patch("adb_root._run_id_probe", side_effect=FileNotFoundError("no adb")):
            self.assertFalse(adb_root.is_direct_root("FLAKY_SER"))
        with patch("adb_root._run_id_probe", return_value=subprocess.CompletedProcess(["adb"], 1, "", "offline")):
            self.assertFalse(adb_root.is_direct_root("FLAKY_SER"))
        with patch("adb_root._run_id_probe", return_value=subprocess.CompletedProcess(["adb"], 0, "", "")):
            self.assertFalse(adb_root.is_direct_root("FLAKY_SER"))
        # Next healthy probe succeeds and caches True
        with patch("adb_root._run_id_probe", return_value=subprocess.CompletedProcess(["adb"], 0, "0\n", "")) as m:
            self.assertTrue(adb_root.is_direct_root("FLAKY_SER"))
            self.assertTrue(adb_root.is_direct_root("FLAKY_SER"))
            self.assertEqual(m.call_count, 1)

    def test_independent_serial_caches_and_clear(self):
        def fake_probe(ser, timeout):
            return subprocess.CompletedProcess(["adb"], 0, "0\n" if ser == "HM" else "2000\n", "")

        with patch("adb_root._run_id_probe", side_effect=fake_probe):
            self.assertTrue(adb_root.is_direct_root("HM"))
            self.assertFalse(adb_root.is_direct_root("RM"))
            cmd_with_quotes = "ls '/data/a b'"
            self.assertEqual(adb_root.root_shell_arg("HM", cmd_with_quotes), cmd_with_quotes)
            self.assertEqual(
                adb_root.root_shell_arg("RM", cmd_with_quotes),
                "su -c " + shlex.quote(cmd_with_quotes),
            )
            self.assertEqual(adb_root.root_interactive_shell("HM"), "sh")
            self.assertEqual(adb_root.root_interactive_shell("RM"), "su -c sh")

        adb_root.clear_direct_root_cache("HM")
        with patch("adb_root._run_id_probe", return_value=subprocess.CompletedProcess(["adb"], 0, "2000\n", "")) as m:
            self.assertFalse(adb_root.is_direct_root("HM"))
            self.assertFalse(adb_root.is_direct_root("RM"))
            self.assertEqual(m.call_count, 1)

    def test_dev_su_direct_root_vs_su_wrapping(self):
        seen = []

        def fake_sh(cmd, timeout=120, check=True, ok=(0,)):
            seen.append(cmd)
            return "ok\n"

        with patch("gfrc_ab.sh", side_effect=fake_sh):
            with patch("adb_root.is_direct_root", return_value=True):
                dev_hm = gfrc_ab.Dev("HM_DEV")
                self.assertEqual(dev_hm.su("echo 'hi' && id"), "ok\n")
            with patch("adb_root.is_direct_root", return_value=False):
                dev_rm = gfrc_ab.Dev("RM_DEV")
                self.assertEqual(dev_rm.su("echo 'hi' && id"), "ok\n")

        self.assertEqual(len(seen), 2)
        self.assertNotIn("su -c", seen[0])
        self.assertEqual(shlex.split(seen[0]), ["adb", "-s", "HM_DEV", "shell", "echo 'hi' && id"])
        self.assertIn("su -c", seen[1])
        toks_rm = shlex.split(seen[1])
        self.assertEqual(toks_rm[:6], ["adb", "-s", "RM_DEV", "shell", "su", "-c"])
        self.assertEqual(shlex.split(toks_rm[6])[0], "echo 'hi' && id")

    def test_dev_su_explicit_override_skips_probe(self):
        with patch("adb_root.is_direct_root", side_effect=AssertionError("should not probe")):
            with patch("gfrc_ab.sh", return_value="ok\n") as m_sh:
                gfrc_ab.Dev("HM", direct_root=True).su("id")
                self.assertNotIn("su -c", m_sh.call_args.args[0])
                gfrc_ab.Dev("RM", direct_root=False).su("id")
                self.assertIn("su -c", m_sh.call_args.args[0])

    def test_gi_replay_device_sums_direct_root(self):
        cp = subprocess.CompletedProcess(["adb"], 0, "abc123  f0001_replay_t_a0.raw\n", "")
        with patch("adb_root.is_direct_root", return_value=True):
            with patch("gi_replay.subprocess.run", return_value=cp) as m_run:
                sums = gi_replay.device_sums("HM", "/data/seg", "0001")
                self.assertEqual(sums, {"f0001_replay_t_a0.raw": "abc123"})
                argv = m_run.call_args.args[0]
                self.assertEqual(argv[:4], ["adb", "-s", "HM", "exec-out"])
                self.assertNotIn("su -c", argv[4])
                self.assertIn("sha256sum", argv[4])

    def test_gi_nav_touch_uses_direct_sh_when_direct_root(self):
        fake_proc = MagicMock()
        fake_proc.stdin = MagicMock()
        with patch("adb_root.is_direct_root", return_value=True), \
                patch("gi_nav.find_touch", return_value={"dev": "/dev/input/event3", "xmax": 1000, "ymax": 2000}), \
                patch("gi_nav.viewport", return_value={"orientation": 1, "physical_frame": [0, 0, 2000, 1000], "natural": (1000, 2000)}), \
                patch("gi_nav.subprocess.Popen", return_value=fake_proc) as m_popen:
            gi_nav.Touch("HM")
            self.assertEqual(m_popen.call_args.args[0], ["adb", "-s", "HM", "shell", "sh"])

    def test_yh_and_roco_adb_root_cmd_direct_root(self):
        with patch("adb_root.is_direct_root", return_value=True):
            with patch("yh_replay.adb", return_value="ok") as m_yh:
                yh_replay._adb_root_cmd("HM", "ls /data")
                self.assertEqual(m_yh.call_args.args, ("HM", "shell", "ls /data"))
            with patch("roco_replay.adb", return_value="ok") as m_roco:
                roco_replay._adb_root_cmd("HM", "ls /data")
                self.assertEqual(m_roco.call_args.args, ("HM", "shell", "ls /data"))


    def test_run_id_probe_invokes_popen_and_kills_on_timeout(self):
        fake_proc = MagicMock()
        fake_proc.returncode = 0
        fake_proc.communicate.return_value = ("0\n", "")
        with patch("adb_root._POPEN", return_value=fake_proc) as m_popen:
            cp = adb_root._run_id_probe("SER1", 5)
            self.assertEqual(m_popen.call_args.args[0], ["adb", "-s", "SER1", "shell", "id -u"])
            self.assertEqual((cp.returncode, cp.stdout), (0, "0\n"))

        stuck_proc = MagicMock()
        stuck_proc.communicate.side_effect = [subprocess.TimeoutExpired(["adb"], 5), ("", "")]
        with patch("adb_root._POPEN", return_value=stuck_proc):
            self.assertFalse(adb_root.is_direct_root("STUCK_SER"))
            stuck_proc.kill.assert_called_once()


if __name__ == "__main__":
    unittest.main()
