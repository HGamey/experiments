import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frame_exclude  # noqa: E402


def frame(job, n, *, split=None, scene="s", t0=1_000_000_000, step=100_000_000):
    return {
        "job": job, "frame": n, "scene": scene, "split": split, "segment": "burst-01",
        "present_ns": t0 + (n - 1) * step, "interval_ns": step,
        "tiers": {"1194x540": {"tonemapped": {"bytes": 10, "raw": {"bytes": 40, "sha256": "x"}}}},
    }


def manifest(frames, **extra):
    return {"version": "v1", "frames": frames, "scenes": ["s"], "jobs": ["aaaaaaaa1111"], "limitations": [],
            "compact": {"raw_size_bytes": 0}, "timing": {}, **extra}


class FrameExcludeTest(unittest.TestCase):
    def burst(self):
        return manifest([frame("aaaaaaaa1111", n) for n in range(1, 11)])

    def test_burst_segments_recut_and_sizes(self):
        dm = self.burst()
        new, _, _, s = frame_exclude.exclude_frames(dm, {"aaaaaaaa-4": "遮挡", "aaaaaaaa-5": "遮挡", "aaaaaaaa-10": "拖影"}, new_version="v2")
        self.assertEqual(s["kept_frames"], 7)
        self.assertEqual([(x["segment"], x["start_frame"], x["end_frame"]) for x in new["segments"]],
                         [("burst-01", 1, 3), ("burst-02", 6, 9)])
        self.assertEqual(new["size_bytes"], 70)
        self.assertEqual(new["compact"]["raw_size_bytes"], 280)
        self.assertEqual([e["name"] for e in new["excluded_frames"]], ["aaaaaaaa-4", "aaaaaaaa-5", "aaaaaaaa-10"])
        self.assertTrue(all(e["tags"] == [frame_exclude.TAG_VISUAL] for e in new["excluded_frames"]))
        self.assertEqual(new["visual_exclusion"]["kept_frames"], 7)
        self.assertEqual(len(dm["frames"]), 10)  # input untouched
        # elapsed_ns restarts at each recut segment
        self.assertEqual(new["frames"][3]["elapsed_ns"], 0)

    def test_previous_exclusions_are_kept(self):
        dm = self.burst()
        dm["excluded_frames"] = [{"name": "aaaaaaaa-99"}]
        new, *_ = frame_exclude.exclude_frames(dm, {"aaaaaaaa-1": "x"}, new_version="v2")
        self.assertEqual([e["name"] for e in new["excluded_frames"]], ["aaaaaaaa-99", "aaaaaaaa-1"])

    def test_splits_and_non_burst(self):
        frames = [frame("aaaaaaaa1111", n, split="train" if n < 4 else "val") for n in range(1, 7)]
        for f in frames:
            f.pop("present_ns"), f.pop("interval_ns")
        dm = manifest(frames, splits={"train": ["aaaaaaaa1111"], "val": ["aaaaaaaa1111"]})
        dm.pop("timing")
        new, _, _, s = frame_exclude.exclude_frames(dm, {"aaaaaaaa-2": "x", "aaaaaaaa-6": "y"}, new_version="v2")
        self.assertEqual(s["splits"], {"train": 2, "val": 2, "test": 0})
        self.assertNotIn("segments", new)
        self.assertEqual(new["excluded_frames"][0]["original_split"], "train")
        self.assertIsNone(new["excluded_frames"][0]["split"])

    def test_previews_and_qc(self):
        dm = self.burst()
        previews = {"version": "v1", "frames": [{"key": f"aaaaaaaa-{n}"} for n in range(1, 11)],
                    "files": [f"frames/aaaaaaaa-{n}/1194x540.tonemapped.jpg" for n in range(1, 11)]
                    + ["job:bbbbbbbbbbbb:frames/aaaaaaaa-3/x.png"]}
        qc = {"frames": [{"job": "aaaaaaaa1111", "frame": f"f{n}", "keep": True} for n in range(1, 11)], "kept": 10}
        new, npv, nqc, _ = frame_exclude.exclude_frames(
            dm, {"aaaaaaaa-3": "a", "aaaaaaaa-4": "b"}, new_version="v2",
            previews=previews, old_previews_job="cccccccccccc", release_qc=qc)
        self.assertEqual(len(npv["frames"]), 8)
        self.assertEqual(len(npv["files"]), 8)
        self.assertTrue(all(f.startswith("job:cccccccccccc:frames/") for f in npv["files"]))
        self.assertEqual(nqc["kept"], 8)
        dropped = [q for q in nqc["frames"] if not q["keep"]]
        self.assertEqual([q["frame"] for q in dropped], ["f3", "f4"])
        self.assertIn("visual_audit_excluded", dropped[0]["tags"])
        self.assertEqual(npv["frames"][0]["elapsed_ns"], new["frames"][0]["elapsed_ns"])

    def test_rejects_unknown_empty_and_all(self):
        dm = self.burst()
        with self.assertRaisesRegex(ValueError, "不存在"):
            frame_exclude.exclude_frames(dm, {"aaaaaaaa-99": "x"}, new_version="v2")
        with self.assertRaisesRegex(ValueError, "为空"):
            frame_exclude.exclude_frames(dm, {}, new_version="v2")
        with self.assertRaisesRegex(ValueError, "全部"):
            frame_exclude.exclude_frames(dm, {f"aaaaaaaa-{n}": "x" for n in range(1, 11)}, new_version="v2")

    def test_cli_manifest_mode(self):
        import subprocess, tempfile
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "dm.json").write_text(json.dumps(self.burst()))
            (d / "ex.json").write_text(json.dumps({"aaaaaaaa-2": "x"}))
            r = subprocess.run([sys.executable, str(Path(frame_exclude.__file__)), "--manifest", str(d / "dm.json"),
                                "--exclude", str(d / "ex.json"), "--filter-version", "v2", "--out", str(d / "o")],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(json.loads((d / "o" / "filter-summary.json").read_text())["kept_frames"], 9)
            r = subprocess.run([sys.executable, str(Path(frame_exclude.__file__)), "--manifest", str(d / "dm.json"),
                                "--exclude", '{"aaaaaaaa-2": "x", "aaaaaaaa-3": "y"}', "--filter-version", "v3",
                                "--out", str(d / "o2")], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(json.loads((d / "o2" / "filter-summary.json").read_text())["kept_frames"], 8)

    def test_release_manifest_exclude_drops_non_beauty_frames_without_qc(self):
        import tempfile
        import release_manifest as rm
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            jid = "abcdef012345"
            job_dir = d / jid
            job_dir.mkdir()
            tpl = d / "tpl.json"
            tpl.write_text(json.dumps({
                "dataset": {"name": "yh-nonbeauty-test", "version": "20261224"},
                "labels": {"game_id": "com.hottagames.yh.laohu", "device": "HM43"},
            }), encoding="utf-8")
            excl = d / "excl.json"
            excl.write_text(json.dumps({f"{jid}:2": "manual exclude"}), encoding="utf-8")
            fake_frames = [
                {"job": jid, "frame": 1, "scene": "s", "tiers": {"16x8": {"tonemapped": {"size": [16, 8], "format": "R8G8B8A8_UNORM(37)", "bytes": 512, "sha256": "a" * 64, "path": f"job:{jid}:a"}}}},
                {"job": jid, "frame": 2, "scene": "s", "tiers": {"16x8": {"tonemapped": {"size": [16, 8], "format": "R8G8B8A8_UNORM(37)", "bytes": 512, "sha256": "b" * 64, "path": f"job:{jid}:b"}}}},
            ]
            out_m = d / "out" / "dataset-manifest.json"
            out_m.parent.mkdir()
            args = type("A", (), {
                "job": [str(job_dir)], "run_ids": None, "template": tpl, "scene": None,
                "include_rejected": False, "workers": 1, "keep_composited_ui": False,
                "sparse_3d_menu": False, "exclude": excl, "dedupe": 0.0, "out": out_m,
                "previous": None, "supersedes": None, "notes": None,
            })()
            with patch.object(rm, "capture", return_value=(fake_frames, [], None, None, "com.hottagames.yh.laohu")):
                rm.make_manifest(args)
            doc = json.loads(out_m.read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in doc["frames"]], [1])


if __name__ == "__main__":
    unittest.main()
