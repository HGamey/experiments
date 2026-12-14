"""Tests for dataset/translucent_qc.py and read_frame.read_dynamic_mask."""
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read_frame  # noqa: E402
import translucent_qc as tqc  # noqa: E402

try:
    import OpenEXR
except ImportError:
    OpenEXR = None


def _write_exr(path, channels):
    stored = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in channels.items()}
    with OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, stored) as f:
        f.write(str(path))


class TranslucentQcTests(unittest.TestCase):
    def test_score_arrays_separates_solid_bayer_and_sparse_dither(self):
        h, w = 120, 200
        # Background depth = 0.05, close character depth = 0.45 with smooth linear tilt
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        bg = np.full((h, w), 0.05, dtype=np.float32)
        char_d = 0.40 + 0.0005 * yy + 0.0003 * xx
        mask = np.zeros((h, w), dtype=bool)
        mask[30:100, 60:140] = True

        # 1) Solid close character -> smooth linear depth inside mask -> lap_frac ~ 0
        depth_solid = np.where(mask, char_d, bg)
        res_solid = tqc.score_arrays(depth_solid, mask)
        self.assertFalse(res_solid["translucent"], res_solid)
        self.assertLess(res_solid["lap_frac_005"], 0.005)
        self.assertFalse(res_solid["ghost_candidate"])

        # 2) Checkerboard 50% dither -> nearly 100% of interior pixels jump
        cb = ((yy.astype(np.int32) + xx.astype(np.int32)) % 2) == 0
        depth_cb = np.where(mask & cb, char_d, bg)
        res_cb = tqc.score_arrays(depth_cb, mask)
        self.assertTrue(res_cb["translucent"], res_cb)
        self.assertGreater(res_cb["lap_frac_005"], 0.90)
        self.assertGreater(res_cb["depth_cb_mean"], 0.5)

        # 3) Sparse 4x4 Bayer (1/16 opacity, like heavily faded character) -> ~31% interior pixels jump
        sparse = ((yy.astype(np.int32) % 4) == 0) & ((xx.astype(np.int32) % 4) == 0)
        depth_sparse = np.where(mask & sparse, char_d, bg)
        res_sparse = tqc.score_arrays(depth_sparse, mask)
        self.assertTrue(res_sparse["translucent"], res_sparse)
        self.assertGreater(res_sparse["lap_frac_005"], 0.25)

        # 4) Barely faded 4x4 Bayer (15/16 opacity, only 1/16 holes) -> ~31% interior pixels jump
        almost_solid = ~sparse
        depth_barely = np.where(mask & almost_solid, char_d, bg)
        res_barely = tqc.score_arrays(depth_barely, mask)
        self.assertTrue(res_barely["translucent"], res_barely)
        self.assertGreater(res_barely["lap_frac_005"], 0.25)

        # 5) Empty dynamic mask -> not translucent
        res_empty = tqc.score_arrays(bg, np.zeros((h, w), dtype=bool))
        self.assertFalse(res_empty["translucent"])
        self.assertEqual(res_empty["dyn_pixels"], 0)

    def test_read_dynamic_mask_raw_and_compact_and_cli_end_to_end(self):
        if OpenEXR is None:
            self.skipTest("OpenEXR not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Test raw A2R10G10B10_UNORM dynamic mask reading (bottom-up row order, low 10 bits = B)
            h, w = 40, 60
            expected_mask = np.zeros((h, w), dtype=bool)
            expected_mask[10:30, 15:45] = True
            raw_words = np.where(expected_mask[::-1], np.uint32(1023), np.uint32(0))
            raw_mv = root / "mv.raw"
            raw_mv.write_bytes(raw_words.astype("<u4").tobytes())
            got_raw = read_frame.read_dynamic_mask({"file": "mv.raw", "size": [w, h]}, raw_mv)
            self.assertTrue(np.array_equal(got_raw, expected_mask))

            # End-to-end CLI with --result reading center-like _results/index.sqlite3 + archive
            archive = root / "archive"
            data_root = root / "data"
            jobs_dir = data_root / "_jobs"
            (data_root / "_results").mkdir(parents=True)
            pub_job = "abcdef012345"
            pub_out = jobs_dir / pub_job / "out"
            pub_out.mkdir(parents=True)

            frames_meta = []
            yy, xx = np.mgrid[0:h, 0:w]
            cb = ((yy + xx) % 2) == 0
            for idx, is_dither in enumerate((False, True, False, True), start=1):
                fdir = archive / "frames" / f"11111111-{idx}" / f"{w}x{h}"
                fdir.mkdir(parents=True)
                depth = np.where(expected_mask & (cb if is_dither else True), 0.45, 0.05).astype(np.float32)
                b_ch = expected_mask.astype(np.float32)
                zeros = np.zeros((h, w), dtype=np.float32)
                _write_exr(fdir / "depth.exr", {"Y": depth})
                _write_exr(fdir / "motion_vectors.exr", {"R": zeros, "G": zeros, "B": b_ch})
                rgb = np.full((h, w, 3), 180 if is_dither else 80, dtype=np.uint8)
                Image.fromarray(rgb).save(fdir / "tonemapped.png")
                frames_meta.append({
                    "job": "11111111aaaa",
                    "frame": idx,
                    "tiers": {
                        f"{w}x{h}": {
                            "depth": {"path": f"archive:frames/11111111-{idx}/{w}x{h}/depth.exr", "size": [w, h]},
                            "motion_vectors": {"path": f"archive:frames/11111111-{idx}/{w}x{h}/motion_vectors.exr", "size": [w, h]},
                            "tonemapped": {"path": f"archive:frames/11111111-{idx}/{w}x{h}/tonemapped.png", "size": [w, h]},
                        }
                    },
                })
            dm_path = pub_out / "dataset-manifest.json"
            dm_path.write_text(json.dumps({"dataset": "test", "version": "1", "frames": frames_meta}), encoding="utf-8")

            reg_manifest = {
                "result_id": "test-compact-v1",
                "sources": [{"name": "dataset-manifest", "kind": "job_output", "job_id": pub_job, "path": "dataset-manifest.json"}],
            }
            with sqlite3.connect(data_root / "_results" / "index.sqlite3") as db:
                db.execute("CREATE TABLE results (result_id TEXT PRIMARY KEY, manifest TEXT NOT NULL)")
                db.execute("INSERT INTO results VALUES (?, ?)", ("test-compact-v1", json.dumps(reg_manifest)))

            out_dir = root / "out"
            rc = tqc.main([
                "--result", "test-compact-v1",
                "--data-root", str(data_root),
                "--jobs-dir", str(jobs_dir),
                "--archive", str(archive),
                "--workers", "1",
                "--preview-count", "2",
                "--out", str(out_dir),
            ])
            self.assertEqual(rc, 0)
            rep = json.loads((out_dir / "translucent_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["summary"]["total_frames"], 4)
            self.assertEqual(rep["summary"]["translucent_count"], 2)
            self.assertEqual(rep["summary"]["normal_count"], 2)
            self.assertTrue((out_dir / "preview_20_comparison.png").is_file())
            self.assertTrue((out_dir / "preview_translucent_10.png").is_file())
            self.assertTrue((out_dir / "preview_borderline_normal_10.png").is_file())

    def test_filter_manifest_multiscene_splits_and_burst_segments(self):
        # 1) Multiscene manifest with train/val/test splits
        dm = {
            "schema": "hgamey/dataset-manifest@1",
            "dataset": "gi-multi",
            "version": "20261214",
            "game_id": "com.miHoYo.Yuanshen",
            "scenes": ["S1"],
            "scene_frame_counts": {"S1": 3},
            "jobs": ["aaaaaaaa1111", "bbbbbbbb2222"],
            "splits": {"train": ["aaaaaaaa1111"], "val": ["bbbbbbbb2222"], "test": []},
            "limitations": ["近景角色半透明帧予以保留"],
            "compact": {"raw_size_bytes": 300},
            "frames": [
                {
                    "job": "aaaaaaaa1111", "frame": 10, "scene": "S1", "segment": "b0", "split": "train",
                    "qc": {"keep": True, "reasons": []},
                    "tiers": {"1194x540": {"depth": {"path": "archive:frames/aaaaaaaa-10/1194x540/depth.exr", "bytes": 50, "raw": {"bytes": 100}}}},
                },
                {
                    "job": "aaaaaaaa1111", "frame": 20, "scene": "S1", "segment": "b1", "split": "train",
                    "qc": {"keep": True, "reasons": []},
                    "tiers": {"1194x540": {"depth": {"path": "archive:frames/aaaaaaaa-20/1194x540/depth.exr", "bytes": 50, "raw": {"bytes": 100}}}},
                },
                {
                    "job": "bbbbbbbb2222", "frame": 30, "scene": "S1", "segment": "b0", "split": "val",
                    "qc": {"keep": True, "reasons": []},
                    "tiers": {"1194x540": {"depth": {"path": "archive:frames/bbbbbbbb-30/1194x540/depth.exr", "bytes": 50, "raw": {"bytes": 100}}}},
                },
            ],
            "size_bytes": 150,
        }
        report = {
            "params": {"tier": "1194x540", "lap_eps": 0.005, "threshold": 0.05, "min_interior": 200},
            "unreadable_frames": [],
            "frames": [
                {"name": "aaaaaaaa-10", "tier": "1194x540", "lap_frac_005": 0.001, "depth_cb_mean": 0.0001, "dyn_area_frac": 0.02, "interior_pixels": 5000, "depth_dyn_p90": 0.1, "translucent": False},
                {"name": "aaaaaaaa-20", "tier": "1194x540", "lap_frac_005": 0.65, "depth_cb_mean": 0.12, "dyn_area_frac": 0.15, "interior_pixels": 30000, "depth_dyn_p90": 0.45, "translucent": True},
                {"name": "bbbbbbbb-30", "tier": "1194x540", "lap_frac_005": 0.002, "depth_cb_mean": 0.0001, "dyn_area_frac": 0.03, "interior_pixels": 6000, "depth_dyn_p90": 0.12, "translucent": False},
            ],
        }
        previews = {
            "dataset": "gi-multi", "version": "20261214",
            "frames": [
                {"job": "aaaaaaaa1111", "frame": 10, "key": "aaaaaaaa-10"},
                {"job": "aaaaaaaa1111", "frame": 20, "key": "aaaaaaaa-20"},
                {"job": "bbbbbbbb2222", "frame": 30, "key": "bbbbbbbb-30"},
            ],
            "files": [
                "job:1234567890ab:frames/aaaaaaaa-10/1194x540.tonemapped.jpg",
                "job:1234567890ab:frames/aaaaaaaa-20/1194x540.tonemapped.jpg",
                "frames/bbbbbbbb-30/1194x540.tonemapped.jpg",
            ],
        }
        qc_doc = {
            "kept": 3,
            "frames": [
                {"job": "aaaaaaaa1111", "frame": 10, "keep": True, "reasons": []},
                {"job": "aaaaaaaa1111", "frame": 20, "keep": True, "reasons": []},
                {"job": "bbbbbbbb2222", "frame": 30, "keep": True, "reasons": []},
            ],
        }
        new_dm, new_pv, new_qc, summary = tqc.filter_dataset_manifest(
            dm, report, new_version="20261214b", previews=previews,
            old_previews_job="999999999999", release_qc=qc_doc, scan_job="abcd12345678",
        )
        self.assertEqual(len(new_dm["frames"]), 2)
        self.assertEqual(len(new_dm["excluded_frames"]), 1)
        self.assertEqual(new_dm["excluded_frames"][0]["name"], "aaaaaaaa-20")
        self.assertEqual(new_dm["excluded_frames"][0]["tags"], ["near_camera_translucent"])
        self.assertIsNone(new_dm["excluded_frames"][0]["split"])
        self.assertEqual(new_dm["excluded_frames"][0]["original_split"], "train")
        self.assertEqual(new_dm["excluded_frames"][0]["translucent_qc"]["lap_frac_005"], 0.65)
        self.assertEqual(summary["splits"], {"train": 1, "val": 1, "test": 0})
        self.assertEqual(new_dm["size_bytes"], 100)
        self.assertEqual(new_dm["compact"]["raw_size_bytes"], 200)
        self.assertEqual(len(new_pv["frames"]), 2)
        self.assertEqual(
            new_pv["files"],
            [
                "job:1234567890ab:frames/aaaaaaaa-10/1194x540.tonemapped.jpg",
                "job:999999999999:frames/bbbbbbbb-30/1194x540.tonemapped.jpg",
            ],
        )
        self.assertEqual(new_qc["kept"], 2)
        self.assertFalse(new_qc["frames"][1]["keep"])
        self.assertEqual(new_qc["frames"][1]["tags"], ["near_camera_translucent"])

        # 2) Burst sequence splits into 2 contiguous segments when middle frame is excluded
        burst_dm = {
            "dataset": "gi-burst", "version": "20261213", "scenes": ["B"], "scene_frame_counts": {"B": 4},
            "jobs": ["cccccccc3333"], "timing": {"unit": "ns"},
            "frames": [
                {"job": "cccccccc3333", "frame": n, "scene": "B", "segment": "burst",
                 "present_ns": 1000 + (n - 100) * 16, "interval_ns": 16, "elapsed_ns": (n - 100) * 16,
                 "qc": {"keep": True, "reasons": []},
                 "tiers": {"1194x540": {"depth": {"path": f"archive:frames/cccccccc-{n}/1194x540/depth.exr", "bytes": 10}}}}
                for n in (100, 101, 102, 103)
            ],
            "size_bytes": 40,
        }
        burst_rep = {
            "params": {"tier": "1194x540", "lap_eps": 0.005, "threshold": 0.05, "min_interior": 200},
            "unreadable_frames": [],
            "frames": [
                {"name": f"cccccccc-{n}", "tier": "1194x540", "lap_frac_005": 0.5 if n == 102 else 0.0,
                 "depth_cb_mean": 0.1 if n == 102 else 0.0, "dyn_area_frac": 0.1, "interior_pixels": 5000,
                 "depth_dyn_p90": 0.4, "translucent": (n == 102)}
                for n in (100, 101, 102, 103)
            ],
        }
        new_bdm, _, _, bsum = tqc.filter_dataset_manifest(burst_dm, burst_rep, new_version="20261214")
        self.assertEqual(len(new_bdm["frames"]), 3)
        self.assertEqual([f["segment"] for f in new_bdm["frames"]], ["burst-01", "burst-01", "burst-02"])
        self.assertEqual([f["elapsed_ns"] for f in new_bdm["frames"]], [0, 16, 0])
        self.assertEqual(len(new_bdm["segments"]), 2)
        self.assertEqual(new_bdm["segments"][0]["frames"], 2)
        self.assertEqual(new_bdm["segments"][1]["frames"], 1)
        self.assertEqual(bsum["excluded_names"], ["cccccccc-102"])


if __name__ == "__main__":
    unittest.main()
