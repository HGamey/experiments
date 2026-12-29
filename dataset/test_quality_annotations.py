#!/usr/bin/env python3
"""Regression tests for dataset/quality_annotations.py and non-destructive annotation integration
across adversarial_audit.py, repack_compact.py, and export_compact.py."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import adversarial_audit as aa  # noqa: E402
import delivery_audit as da  # noqa: E402
import quality_annotations as qa  # noqa: E402
import repack_compact as rc  # noqa: E402
from test_adversarial_audit import _build_clean_redteam_dataset  # noqa: E402


def _save_png_bytes(path: Path, arr: np.ndarray, mode: str = "RGB"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode=mode).save(path, format="PNG")
    data = path.read_bytes()
    return len(data), hashlib.sha256(data).hexdigest()


class TestQualityAnnotations(unittest.TestCase):
    def test_clean_dataset_and_single_middle_frame_defect_no_drop(self):
        """A bad middle frame must NOT be dropped: all 12 frames stay in order, only frame 5 is flagged,
        default CLI still exits 1 while --annotate-only exits 0 and writes structured JSON annotations."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ds_clean = td_p / "roco-clean-seq-compact"
            _build_clean_redteam_dataset(ds_clean, n_frames=12, hi_size=(320, 180), seed_offset=0)
            ds_ref = td_p / "roco-far-ref-compact"
            _build_clean_redteam_dataset(ds_ref, n_frames=12, hi_size=(320, 180), seed_offset=300, cam_origin=(50000.0, 1.5, 50000.0))
            cat_idx = td_p / "catalog.json"
            aa.build_catalog_index([ds_ref], out_path=cat_idx)

            mc_reasons = {
                "lit_hdr": "UE4 Mobile Forward 前向管线无独立 HDR 光照缓冲",
                "motion_vectors": "UE4 Mobile Forward 前向管线未开启速度缓冲",
                "normal": "UE4 Mobile Forward 前向管线无 G-Buffer 法线通道",
                "material": "UE4 Mobile Forward 前向管线无 G-Buffer 材质通道",
                "ui_layer": "本批次未开启独立 ui_layer 开关",
            }
            mc_path = td_p / "missing_channels.json"
            mc_path.write_text(json.dumps(mc_reasons, ensure_ascii=False, indent=2), encoding="utf-8")

            rep_ok = aa.run_adversarial_audit([ds_clean], catalog_index_path=cat_idx, missing_channel_reasons=mc_path)
            self.assertEqual(rep_ok["verdict"], "PASS", rep_ok["failed_gates"])
            ann_ok = rep_ok["quality_annotations"]
            self.assertEqual(ann_ok["schema"], qa.QUALITY_ANNOTATIONS_SCHEMA)
            self.assertEqual(ann_ok["policy"], qa.POLICY_ANNOTATE_NO_DROP)
            self.assertTrue(ann_ok["dataset"]["passed"])
            self.assertEqual(ann_ok["dataset"]["tags"], [])
            self.assertEqual(ann_ok["dataset"]["missing_channels"], mc_reasons)
            self.assertEqual(ann_ok["dataset"]["unexplained_missing_channels"], [])
            self.assertEqual(ann_ok["dataset"]["total_frames"], 12)
            self.assertEqual(ann_ok["dataset"]["passed_frames"], 12)
            self.assertEqual(ann_ok["dataset"]["flagged_frames"], 0)
            self.assertIn("全部门禁通过", ann_ok["dataset"]["summary_zh"])
            self.assertEqual(len(ann_ok["frames"]), 12)
            self.assertTrue(all(f["pass"] is True and f["flags"] == [] and f["reason_zh"] == "" for f in ann_ok["frames"]))

            # Inject 1px checkerboard dither ONLY on middle frame idx=5 (abcd1234-1005)
            def inject_mid_checker(state, _fdir):
                if state["idx"] == 5:
                    h, w = state["tm_hi"].shape[:2]
                    yy, xx = np.mgrid[0:h, 0:w]
                    im = state["tm_hi"].copy()
                    box = (yy >= 40) & (yy < 130) & (xx >= 100) & (xx < 220)
                    im[box] = 200
                    im[box & (((yy + xx) & 1) == 1)] = 45
                    state["tm_hi"] = im

            ds_mid = td_p / "roco-mid-checker-compact"
            _build_clean_redteam_dataset(ds_mid, n_frames=12, hi_size=(320, 180), seed_offset=20, mutate_fn=inject_mid_checker)

            ann_out = td_p / "annotations.json"
            # Default CLI MUST keep exiting 1 on FAIL (backward compatible!)
            p_fail = subprocess.run(
                [
                    sys.executable, str(HERE / "adversarial_audit.py"), str(ds_mid),
                    "--catalog-index", str(cat_idx),
                    "--missing-channel-reasons", str(mc_path),
                    "--write-annotations", str(ann_out),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_fail.returncode, 1, p_fail.stdout + p_fail.stderr)
            self.assertTrue(ann_out.is_file())

            # --annotate-only downgrades rejection to annotations and exits 0 without dropping frames!
            ann_out2 = td_p / "annotations_only.json"
            p_ann = subprocess.run(
                [
                    sys.executable, str(HERE / "adversarial_audit.py"), str(ds_mid),
                    "--catalog-index", str(cat_idx),
                    "--missing-channel-reasons", str(mc_path),
                    "--write-annotations", str(ann_out2),
                    "--annotate-only",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_ann.returncode, 0, p_ann.stdout + p_ann.stderr)
            ann = qa.load_quality_annotations(ann_out2)
            self.assertFalse(ann["dataset"]["passed"])
            self.assertEqual(ann["dataset"]["failed_gates"], ["G-RT9"])
            self.assertEqual(ann["dataset"]["tags"], ["checkerboard_dither"])
            self.assertEqual(ann["dataset"]["total_frames"], 12)
            self.assertEqual(ann["dataset"]["passed_frames"], 11)
            self.assertEqual(ann["dataset"]["flagged_frames"], 1)
            self.assertIn("保留完整连续帧未剔除", ann["dataset"]["summary_zh"])
            self.assertIn("棋盘格", ann["dataset"]["summary_zh"])

            # Verify continuous frame sequence preserved (0..11) and ONLY idx=5 is flagged
            self.assertEqual([f["frame"] for f in ann["frames"]], list(range(1000, 1012)))
            flagged = [f for f in ann["frames"] if not f["pass"]]
            self.assertEqual([f["name"] for f in flagged], ["abcd1234-1005"])
            self.assertEqual(flagged[0]["flags"], ["checkerboard_dither"])
            self.assertEqual(flagged[0]["failed_gates"], ["G-RT9"])
            self.assertIn("G-RT9", flagged[0]["reason_zh"])
            self.assertIn("棋盘格", flagged[0]["reason_zh"])

    def test_untruncated_per_frame_annotations_beyond_10_frames_and_multigate_dataset_tags(self):
        """Verify > 10 bad frames are ALL tagged (zero [:10] truncation) and dataset-level tags
        (e.g. G-RT6 cross_set_overlap) coexist cleanly with per-frame tags."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # 1. 14 bad frames out of 16 -> ALL 14 must be flagged (not truncated to 10!)
            def inject_14_checker(state, _fdir):
                if state["idx"] < 14:
                    h, w = state["tm_hi"].shape[:2]
                    yy, xx = np.mgrid[0:h, 0:w]
                    im = state["tm_hi"].copy()
                    box = (yy >= 40) & (yy < 130) & (xx >= 100) & (xx < 220)
                    im[box] = 200
                    im[box & (((yy + xx) & 1) == 1)] = 45
                    state["tm_hi"] = im

            ds_many = td_p / "roco-many-bad-compact"
            _build_clean_redteam_dataset(ds_many, n_frames=16, hi_size=(320, 180), seed_offset=40, mutate_fn=inject_14_checker)
            ds_ref = td_p / "roco-far-ref2-compact"
            _build_clean_redteam_dataset(ds_ref, n_frames=12, hi_size=(320, 180), seed_offset=500, cam_origin=(90000.0, 1.5, 90000.0))

            rep_many = aa.run_adversarial_audit([ds_many], reference_datasets=[ds_ref])
            ann_many = rep_many["quality_annotations"]
            self.assertEqual(ann_many["dataset"]["total_frames"], 16)
            self.assertEqual(ann_many["dataset"]["flagged_frames"], 14)
            self.assertEqual(ann_many["dataset"]["passed_frames"], 2)
            flagged_names = [f["name"] for f in ann_many["frames"] if not f["pass"]]
            self.assertEqual(len(flagged_names), 14)
            self.assertEqual(flagged_names[-1], "abcd1234-1013")

            # 2. Multi-gate: frame 3 RGBA alpha defect (G-RT1) + frame 7 time regression (G-RT10) + dataset-level G-RT6 overlap!
            ds_base = td_p / "yh-origin-base-compact"
            _build_clean_redteam_dataset(ds_base, n_frames=12, hi_size=(320, 180), seed_offset=60, cam_origin=(10.0, 1.5, 10.0))

            def inject_multi(state, _fdir):
                if state["idx"] == 3:
                    # Force RGBA tonemapped with A=0 (G-RT1)
                    h, w = state["tm_hi"].shape[:2]
                    rgba = np.zeros((h, w, 4), dtype=np.uint8)
                    rgba[..., :3] = state["tm_hi"]
                    state["tm_hi"] = rgba
                    state["tm_hi_mode"] = "RGBA"
                if state["idx"] == 7:
                    # Engine time regression on frame 7 (G-RT10): frame 6 is 10.198s, 9.0s strictly regresses
                    state["extra_meta"]["engine_time_s"] = 9.0

            ds_multi = td_p / "yh-origin-multi-compact"
            _build_clean_redteam_dataset(
                ds_multi, n_frames=12, hi_size=(320, 180), seed_offset=60,
                cam_origin=(10.2, 1.5, 10.2), mutate_fn=inject_multi,
            )
            rep_m = aa.run_adversarial_audit([ds_multi], reference_datasets=[ds_base])
            ann_m = rep_m["quality_annotations"]
            self.assertFalse(ann_m["dataset"]["passed"])
            self.assertIn("G-RT1", ann_m["dataset"]["failed_gates"])
            self.assertIn("G-RT6", ann_m["dataset"]["failed_gates"])
            self.assertIn("G-RT10", ann_m["dataset"]["failed_gates"])
            self.assertIn("alpha_channel_defect", ann_m["dataset"]["tags"])
            self.assertIn("cross_set_overlap", ann_m["dataset"]["tags"])
            self.assertIn("timing_anomaly", ann_m["dataset"]["tags"])
            self.assertIn("cross_set_overlap", ann_m["dataset"]["dataset_level_tags"])

            by_name = {f["name"]: f for f in ann_m["frames"]}
            self.assertFalse(by_name["abcd1234-1003"]["pass"])
            self.assertIn("alpha_channel_defect", by_name["abcd1234-1003"]["flags"])
            self.assertFalse(by_name["abcd1234-1007"]["pass"])
            self.assertIn("timing_anomaly", by_name["abcd1234-1007"]["flags"])
            # Clean frames stay pass=True even though dataset failed G-RT6 cross_set_overlap
            self.assertTrue(by_name["abcd1234-1000"]["pass"])
            self.assertEqual(by_name["abcd1234-1000"]["flags"], [])

    def test_repack_compact_and_export_compact_preserve_sequence_with_quality_annotations(self):
        """Verify repack_compact.py and export_compact.py merge quality_annotations non-destructively
        without dropping any middle frames, and annotated outputs pass delivery_audit cleanly."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. Build a 6-frame compact stage + old dataset-manifest.json for repack_compact
            src_stage = td_p / "src_stage"
            out_dir = td_p / "repack_out"
            manifest_frames = []
            for i in range(6):
                fname = f"abcd1234-{1000 + i}"
                rgb = np.full((32, 48, 3), 40 + i * 25, dtype=np.uint8)
                rgba = np.concatenate([rgb, np.zeros((32, 48, 1), dtype=np.uint8)], axis=-1)
                nbytes, sha = _save_png_bytes(src_stage / fname / "48x32" / "tonemapped.png", rgba, mode="RGBA")
                manifest_frames.append({
                    "job": "abcd12345678",
                    "frame": 1000 + i,
                    "scene": "test-scene",
                    "segment": "burst-01",
                    "tiers": {
                        "48x32": {
                            "tonemapped": {
                                "path": f"archive:frames/{fname}/48x32/tonemapped.png",
                                "bytes": nbytes,
                                "sha256": sha,
                                "format": "PNG 8 位 RGBA",
                                "size": [48, 32],
                                "row_order": "top_first",
                            }
                        }
                    },
                })
            old_manifest = td_p / "old_manifest.json"
            old_manifest.write_text(json.dumps({
                "schema": "hgamey/dataset-manifest@1",
                "dataset": "test-annotate-ds",
                "version": "v1",
                "channels": {"tonemapped": "PNG 8 位 RGBA"},
                "frames": manifest_frames,
                "size_bytes": sum(f["tiers"]["48x32"]["tonemapped"]["bytes"] for f in manifest_frames),
            }, indent=2), encoding="utf-8")

            # Synthetic quality_annotations flagging middle frame abcd1234-1002
            ann_doc = {
                "schema": qa.QUALITY_ANNOTATIONS_SCHEMA,
                "policy": qa.POLICY_ANNOTATE_NO_DROP,
                "dataset_id": "test-annotate-ds",
                "generated_at": "2026-12-29T00:00:00Z",
                "dataset": {
                    "passed": False,
                    "verdict": "FAIL",
                    "failed_gates": ["G-RT9"],
                    "incomplete_gates": [],
                    "pending_vlm_gates": [],
                    "tags": ["checkerboard_dither"],
                    "dataset_level_tags": [],
                    "total_frames": 6,
                    "passed_frames": 5,
                    "flagged_frames": 1,
                    "summary_zh": "不通过（共 6 帧，1 帧带缺陷标签；保留完整连续帧未剔除）：G-RT9 1px 棋盘格近距淡出伪影（1 帧）",
                },
                "frames": [
                    {
                        "index": i,
                        "name": f"abcd1234-{1000 + i}",
                        "job": "abcd12345678",
                        "frame": 1000 + i,
                        "segment": "burst-01",
                        "pass": (i != 2),
                        "flags": ["checkerboard_dither"] if i == 2 else [],
                        "failed_gates": ["G-RT9"] if i == 2 else [],
                        "reason_zh": "G-RT9：1px 棋盘格近距淡出伪影" if i == 2 else "",
                    }
                    for i in range(6)
                ],
            }
            ann_path = td_p / "quality_annotations.json"
            qa.write_quality_annotations(ann_path, ann_doc)

            out_manifest = td_p / "new_manifest.json"
            out_readme = td_p / "README.md"
            out_report = td_p / "report.json"
            rep = rc.repack_manifest(
                old_manifest_path=old_manifest,
                src_stage=src_stage,
                out_dir=out_dir,
                archive_prefix="repack/test/frames",
                out_manifest_path=out_manifest,
                out_readme_path=out_readme,
                out_report_path=out_report,
                split_rgba_channels=True,
                quality_annotations=ann_path,
            )
            self.assertEqual(rep["frames"], 6)
            self.assertEqual(rep["excluded_frames"], 0)
            self.assertEqual(rep["annotated_frames"], 6)
            self.assertEqual(rep["flagged_frames"], 1)

            new_m = json.loads(out_manifest.read_text(encoding="utf-8"))
            self.assertEqual(len(new_m["frames"]), 6)  # Zero middle frames dropped!
            self.assertEqual(new_m["quality_annotations"]["schema"], qa.QUALITY_ANNOTATIONS_SCHEMA)
            self.assertFalse(new_m["quality_annotations"]["passed"])
            self.assertEqual(new_m["quality_annotations"]["flagged_frames"], 1)
            self.assertEqual(new_m["frames"][2]["quality_pass"], False)
            self.assertEqual(new_m["frames"][2]["quality_flags"], ["checkerboard_dither"])
            self.assertIn("棋盘格", new_m["frames"][2]["quality_reason_zh"])
            self.assertEqual(new_m["frames"][0]["quality_pass"], True)
            self.assertEqual(new_m["frames"][0]["quality_flags"], [])

            # 2. Verify export_compact.py --repack-compact --quality-annotations keeps all frames & stamps frame.json
            compact_in = td_p / "compact_in"
            _build_clean_redteam_dataset(compact_in, n_frames=6, hi_size=(160, 90), seed_offset=80)
            # Populate minimal raw metadata required by export_compact --repack-compact and seed a pre-existing
            # manual_excluded tag on frame 4 to verify union-merge preservation!
            for fj in sorted(compact_in.glob("*/frame.json")):
                fmeta = json.loads(fj.read_text(encoding="utf-8"))
                for tmembers in fmeta["tiers"].values():
                    for ch_name, ch_item in tmembers.items():
                        fp = fj.parent / ch_item["file"]
                        data = fp.read_bytes()
                        ch_item.setdefault("bytes", len(data))
                        ch_item.setdefault("sha256", hashlib.sha256(data).hexdigest())
                        ch_item.setdefault("row_order", "top_first")
                        if ch_name == "depth":
                            ch_item.setdefault("format", "OpenEXR ZIP, Y float32")
                            raw_fmt = "D24_UNORM_S8_UINT"
                        else:
                            ch_item.setdefault("format", "PNG 8 位 RGB")
                            raw_fmt = "R8G8B8A8_UNORM"
                        ch_item["raw"] = {
                            "format": raw_fmt,
                            "bytes": len(data),
                            "sha256": ch_item["sha256"],
                            "row_order": "top_first",
                        }
                if fj.parent.name == "abcd1234-1004":
                    fmeta["quality_pass"] = False
                    fmeta["quality_flags"] = ["manual_excluded"]
                    fmeta["quality_reason_zh"] = "人工标记：过渡帧"
                fj.write_text(json.dumps(fmeta, ensure_ascii=False, indent=2), encoding="utf-8")

            compact_out = td_p / "compact_out"
            p_exp = subprocess.run(
                [
                    sys.executable, str(HERE / "export_compact.py"),
                    str(compact_in), "--out", str(compact_out),
                    "--repack-compact", "--quality-annotations", str(ann_path), "--workers", "1",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_exp.returncode, 0, p_exp.stdout + p_exp.stderr)
            self.assertTrue((compact_out / "quality_annotations.json").is_file())
            f2_meta = json.loads((compact_out / "abcd1234-1002" / "frame.json").read_text(encoding="utf-8"))
            f4_meta = json.loads((compact_out / "abcd1234-1004" / "frame.json").read_text(encoding="utf-8"))
            f0_meta = json.loads((compact_out / "abcd1234-1000" / "frame.json").read_text(encoding="utf-8"))
            self.assertFalse(f2_meta["quality_pass"])
            self.assertEqual(f2_meta["quality_flags"], ["checkerboard_dither"])
            self.assertIn("棋盘格", f2_meta["quality_reason_zh"])
            # Pre-existing manual_excluded on frame 4 MUST survive union-merge!
            self.assertFalse(f4_meta["quality_pass"])
            self.assertEqual(f4_meta["quality_flags"], ["manual_excluded"])
            self.assertTrue(f0_meta["quality_pass"])
            self.assertEqual(f0_meta["quality_flags"], [])
            # Annotated output MUST still pass delivery_audit cleanly!
            da_rep = da.run_audit([compact_out])
            self.assertTrue(da_rep["overall_pass"], da_rep)

    def test_standalone_cli_union_merge_and_fail_closed_validation(self):
        """Verify quality_annotations.py CLI union-merges with pre-existing manual_excluded tags
        and rejects malformed annotations JSON fail-closed (exit code 2)."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            manifest_p = td_p / "dataset-manifest.json"
            manifest_p.write_text(json.dumps({
                "schema": "hgamey/dataset-manifest@1",
                "frames": [
                    {"job": "abcd12345678", "frame": 1000, "quality_pass": False, "quality_flags": ["manual_excluded"], "quality_reason_zh": "人工标记：过渡帧"},
                    {"job": "abcd12345678", "frame": 1001},
                ],
            }), encoding="utf-8")
            ann_p = td_p / "ann.json"
            qa.write_quality_annotations(ann_p, {
                "schema": qa.QUALITY_ANNOTATIONS_SCHEMA,
                "policy": qa.POLICY_ANNOTATE_NO_DROP,
                "dataset_id": "ds",
                "generated_at": "2026-12-29T00:00:00Z",
                "dataset": {
                    "passed": True, "verdict": "PASS", "failed_gates": [],
                    "incomplete_gates": [], "pending_vlm_gates": [],
                    "tags": [], "dataset_level_tags": [],
                    "total_frames": 2, "passed_frames": 2, "flagged_frames": 0,
                    "summary_zh": "全部门禁通过（共 2 帧，0 帧带缺陷标签）",
                },
                "frames": [
                    {"index": 0, "name": "abcd1234-1000", "job": "abcd12345678", "frame": 1000, "segment": "s1", "pass": True, "flags": [], "failed_gates": [], "reason_zh": ""},
                    {"index": 1, "name": "abcd1234-1001", "job": "abcd12345678", "frame": 1001, "segment": "s1", "pass": True, "flags": [], "failed_gates": [], "reason_zh": ""},
                ],
            })
            merged_p = td_p / "merged.json"
            p_cli = subprocess.run(
                [sys.executable, str(HERE / "quality_annotations.py"), "--annotations", str(ann_p), "--merge-manifest", str(manifest_p), "--out", str(merged_p)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_cli.returncode, 0, p_cli.stdout + p_cli.stderr)
            mdoc = json.loads(merged_p.read_text(encoding="utf-8"))
            self.assertEqual(len(mdoc["frames"]), 2)
            # Pre-existing manual_excluded flag on frame 0 MUST be preserved (union merge)!
            self.assertFalse(mdoc["frames"][0]["quality_pass"])
            self.assertEqual(mdoc["frames"][0]["quality_flags"], ["manual_excluded"])
            self.assertTrue(mdoc["frames"][1]["quality_pass"])
            self.assertFalse(mdoc["quality_annotations"]["passed"])
            self.assertEqual(mdoc["quality_annotations"]["flagged_frames"], 1)
            self.assertIn("manual_excluded", mdoc["quality_annotations"]["tags"])

            # Fail-closed validation on malformed annotation files
            for bad_name, bad_obj in (
                ("bad_null.json", None),
                ("bad_schema.json", {"schema": "wrong", "dataset": {}, "frames": []}),
                ("bad_pass.json", {"schema": qa.QUALITY_ANNOTATIONS_SCHEMA, "dataset": {"passed": "yes", "tags": [], "summary_zh": ""}, "frames": []}),
                ("bad_frame.json", {"schema": qa.QUALITY_ANNOTATIONS_SCHEMA, "dataset": {"passed": True, "tags": [], "summary_zh": "ok"}, "frames": [{"name": "f0", "pass": "no", "flags": [], "failed_gates": [], "reason_zh": ""}]}),
                ("bad_bool_count.json", {"schema": qa.QUALITY_ANNOTATIONS_SCHEMA, "dataset": {"passed": True, "tags": [], "total_frames": True, "summary_zh": "ok"}, "frames": []}),
                ("bad_dup_frame.json", {"schema": qa.QUALITY_ANNOTATIONS_SCHEMA, "dataset": {"passed": True, "tags": [], "summary_zh": "ok"}, "frames": [
                    {"name": "f0", "pass": True, "flags": [], "failed_gates": [], "reason_zh": ""},
                    {"name": "f0", "pass": False, "flags": ["wall_clip"], "failed_gates": ["G-RT9"], "reason_zh": "x"},
                ]}),
            ):
                bp = td_p / bad_name
                bp.write_text(json.dumps(bad_obj), encoding="utf-8")
                with self.assertRaises(qa.QualityAnnotationError):
                    qa.load_quality_annotations(bp)
                p_bad = subprocess.run(
                    [sys.executable, str(HERE / "quality_annotations.py"), "--annotations", str(bp)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_bad.returncode, 2, p_bad.stdout + p_bad.stderr)

    def test_release_manifest_keep_excluded_as_tags_and_quality_annotations(self):
        """Verify release_manifest.make_manifest with keep_excluded_as_tags=True preserves continuous
        frame sequences (no middle holes), tags manual exclusions and QC rejections, union-merges
        external quality_annotations, and preserves default drop behavior when disabled."""
        from types import SimpleNamespace
        from unittest.mock import patch
        import copy
        import release_manifest as rm

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            jid = "abcdef012345"
            job_dir = d / jid
            job_dir.mkdir()
            tpl = d / "tpl.json"
            tpl.write_text(json.dumps({
                "dataset": {"name": "yh-nodrop-test", "version": "20261229"},
                "labels": {"game_id": "com.hottagames.yh.laohu", "device": "HM43"},
            }), encoding="utf-8")
            excl = d / "excl.json"
            excl.write_text(json.dumps({f"{jid}:2": "中间过渡帧"}), encoding="utf-8")

            def _make_fake_frames():
                return [
                    {
                        "job": jid, "frame": n, "scene": "s",
                        "qc": (
                            {"keep": False, "reasons": ["translucent_occluder: high lap"]}
                            if n == 3
                            else {"keep": True, "reasons": []}
                        ),
                        "tiers": {"16x8": {"tonemapped": {
                            "size": [16, 8], "format": "R8G8B8A8_UNORM(37)",
                            "bytes": 512, "sha256": f"{n:064x}", "path": f"job:{jid}:f{n}",
                        }}},
                    }
                    for n in (1, 2, 3, 4)
                ]

            # 1. Default behavior (keep_excluded_as_tags=False) still drops frame 2 (excluded) and frame 3 (QC rejected)
            out_drop = d / "out_drop" / "dataset-manifest.json"
            args_drop = SimpleNamespace(
                job=[str(job_dir)], run_ids=None, template=tpl, scene=None,
                include_rejected=False, workers=1, keep_composited_ui=False,
                sparse_3d_menu=False, exclude=excl, dedupe=0.0, out=out_drop,
                render_description=None,
            )
            with patch.object(rm, "capture", return_value=(_make_fake_frames(), [], None, None, "com.hottagames.yh.laohu")):
                rm.make_manifest(args_drop)
            doc_drop = json.loads(out_drop.read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in doc_drop["frames"]], [1, 4])

            # 2. keep_excluded_as_tags=True + quality_annotations preserves ALL 4 frames [1, 2, 3, 4] and union-merges tags!
            ann_p = d / "audit_ann.json"
            qa.write_quality_annotations(ann_p, {
                "schema": qa.QUALITY_ANNOTATIONS_SCHEMA,
                "policy": qa.POLICY_ANNOTATE_NO_DROP,
                "dataset_id": "yh-nodrop-test",
                "generated_at": "2026-12-29T00:00:00Z",
                "dataset": {
                    "passed": False, "verdict": "FAIL", "failed_gates": ["G-RT9"],
                    "incomplete_gates": [], "pending_vlm_gates": [],
                    "tags": ["checkerboard_dither"], "dataset_level_tags": [],
                    "total_frames": 4, "passed_frames": 3, "flagged_frames": 1,
                    "summary_zh": "不通过（共 4 帧，1 帧带缺陷标签；保留完整连续帧未剔除）：G-RT9 1px 棋盘格近距淡出伪影（1 帧）",
                },
                "frames": [
                    {
                        "index": i, "name": f"{jid[:8]}-{n}", "job": jid, "frame": n, "segment": "s",
                        "pass": (n != 2),
                        "flags": ["checkerboard_dither"] if n == 2 else [],
                        "failed_gates": ["G-RT9"] if n == 2 else [],
                        "reason_zh": "G-RT9：1px 棋盘格近距淡出伪影" if n == 2 else "",
                    }
                    for i, n in enumerate((1, 2, 3, 4))
                ],
            })
            out_keep = d / "out_keep" / "dataset-manifest.json"
            args_keep = SimpleNamespace(
                job=[str(job_dir)], run_ids=None, template=tpl, scene=None,
                include_rejected=False, workers=1, keep_composited_ui=False,
                sparse_3d_menu=False, exclude=excl, dedupe=0.0, out=out_keep,
                render_description=None, keep_excluded_as_tags=True,
                quality_annotations=ann_p,
            )
            with patch.object(rm, "capture", return_value=(copy.deepcopy(_make_fake_frames()), [], None, None, "com.hottagames.yh.laohu")):
                rm.make_manifest(args_keep)
            doc_keep = json.loads(out_keep.read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in doc_keep["frames"]], [1, 2, 3, 4])
            by_f = {f["frame"]: f for f in doc_keep["frames"]}
            self.assertTrue(by_f[1]["quality_pass"])
            self.assertEqual(by_f[1]["quality_flags"], [])
            # Frame 2 union-merges manual_excluded + checkerboard_dither!
            self.assertFalse(by_f[2]["quality_pass"])
            self.assertEqual(by_f[2]["quality_flags"], ["checkerboard_dither", "manual_excluded"])
            self.assertIn("中间过渡帧", by_f[2]["quality_reason_zh"])
            self.assertIn("棋盘格", by_f[2]["quality_reason_zh"])
            # Frame 3 keeps QC translucent_occluder tag!
            self.assertFalse(by_f[3]["quality_pass"])
            self.assertEqual(by_f[3]["quality_flags"], ["translucent_occluder"])
            self.assertTrue(by_f[4]["quality_pass"])
            # Dataset summary reflects all 2 flagged frames and all tags!
            qmeta = doc_keep["quality_annotations"]
            self.assertFalse(qmeta["passed"])
            self.assertEqual(qmeta["total_frames"], 4)
            self.assertEqual(qmeta["flagged_frames"], 2)
            self.assertEqual(qmeta["passed_frames"], 2)
            self.assertEqual(
                qmeta["tags"],
                ["checkerboard_dither", "manual_excluded", "missing_channel_unexplained", "translucent_occluder"],
            )
            self.assertIn("半透明遮挡", qmeta["summary_zh"])
            self.assertIn("missing_channels", doc_keep)
            self.assertIn("lit_hdr", doc_keep["missing_channels"])

    def test_standard_8_channel_baseline_and_missing_channels_accountability(self):
        """Verify the cross-platform 8-channel baseline (tonemapped/lit_hdr/depth/motion_vectors/
        albedo/normal/material/ui_layer) and mandatory missing_channels explanations across
        adversarial_audit, repack_compact, release_manifest, and quality_annotations."""
        from types import SimpleNamespace
        from unittest.mock import patch
        import release_manifest as rm

        # 1. Full 8-channel baseline (+ extra dynamic_mask + albedo_alpha sidecar) -> 0 missing channels, passed=True
        full_frames = [
            {
                "name": f"abcd1234-{1000 + i}",
                "meta": {
                    "job": "abcd12345678",
                    "frame": 1000 + i,
                    "segment": "seg0",
                    "tiers": {
                        "1280x720": {
                            "tonemapped": {"file": "1280x720/tonemapped.png"},
                            "lit_hdr": {"file": "1280x720/lit_hdr.exr"},
                            "depth": {"file": "1280x720/depth.exr"},
                            "motion_vectors": {"file": "1280x720/motion_vectors.exr"},
                            "albedo": {"file": "1280x720/albedo.png"},
                            "albedo_alpha": {"file": "1280x720/albedo_alpha.png", "raw_channel": "albedo"},
                            "normal": {"file": "1280x720/normal.png"},
                            "material": {"file": "1280x720/material.png"},
                            "ui_layer": {"file": "1280x720/ui_layer.png"},
                            "dynamic_mask": {"file": "1280x720/dynamic_mask.png"},
                        }
                    },
                },
            }
            for i in range(4)
        ]
        ann_full = qa.build_quality_annotations({}, full_frames, dataset_id="full-8ch", verdict="PASS")
        self.assertTrue(ann_full["dataset"]["passed"])
        self.assertEqual(ann_full["dataset"]["baseline_channels"], list(qa.STANDARD_BASELINE_CHANNELS))
        self.assertEqual(ann_full["dataset"]["missing_channels"], {})
        self.assertEqual(ann_full["dataset"]["unexplained_missing_channels"], [])
        self.assertEqual(ann_full["dataset"]["tags"], [])
        self.assertIn("dynamic_mask", ann_full["dataset"]["present_channels"])

        # 2. Partial-frame dropout (ui_layer missing ONLY on middle frame idx=2 with no reason)
        partial_frames = json.loads(json.dumps(full_frames))
        del partial_frames[2]["meta"]["tiers"]["1280x720"]["ui_layer"]
        ann_partial = qa.build_quality_annotations({}, partial_frames, dataset_id="partial-ui", verdict="PASS")
        self.assertFalse(ann_partial["dataset"]["passed"])
        self.assertEqual(ann_partial["dataset"]["missing_channels"], {"ui_layer": ""})
        self.assertEqual(ann_partial["dataset"]["unexplained_missing_channels"], ["ui_layer"])
        self.assertIn("missing_channel_unexplained", ann_partial["dataset"]["tags"])
        self.assertEqual(ann_partial["dataset"]["flagged_frames"], 1)
        self.assertFalse(ann_partial["frames"][2]["pass"])
        self.assertEqual(ann_partial["frames"][2]["flags"], ["missing_channel_unexplained"])
        self.assertTrue(ann_partial["frames"][0]["pass"])

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ds = td_p / "roco-missing-ch-compact"
            _build_clean_redteam_dataset(ds, n_frames=12, hi_size=(320, 180), seed_offset=10)
            ds_ref = td_p / "roco-missing-ref-compact"
            _build_clean_redteam_dataset(ds_ref, n_frames=12, hi_size=(320, 180), seed_offset=200, cam_origin=(60000.0, 1.5, 60000.0))

            # 3. Unexplained missing channels on adversarial_audit:
            #    default verdict remains PASS (backward compatible), quality_annotations tags missing_channel_unexplained!
            rep_unexp = aa.run_adversarial_audit([ds], reference_datasets=[ds_ref])
            self.assertEqual(rep_unexp["verdict"], "PASS")
            self.assertEqual(
                rep_unexp["unexplained_missing_channels"],
                ["lit_hdr", "motion_vectors", "normal", "material", "ui_layer"],
            )
            self.assertFalse(rep_unexp["quality_annotations"]["dataset"]["passed"])
            self.assertIn("missing_channel_unexplained", rep_unexp["quality_annotations"]["dataset"]["tags"])
            self.assertIn("需补充缺失通道原因", rep_unexp["quality_annotations"]["dataset"]["summary_zh"])

            # Strict --require-missing-channel-reasons fails closed (exit 1) when reasons are missing
            p_strict_fail = subprocess.run(
                [
                    sys.executable, str(HERE / "adversarial_audit.py"), str(ds),
                    "--reference-datasets", str(ds_ref),
                    "--require-missing-channel-reasons",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_strict_fail.returncode, 1, p_strict_fail.stdout + p_strict_fail.stderr)

            # Auto-discovery from dataset-manifest.json inside dataset dir clears unexplained tag and passes strict mode!
            reasons_map = {
                "lit_hdr": "UE4 Mobile Forward 前向管线无独立 HDR 光照缓冲",
                "motion_vectors": "UE4 Mobile Forward 前向管线无速度缓冲",
                "normal": "UE4 Mobile Forward 前向管线无 G-Buffer 法线",
                "material": "UE4 Mobile Forward 前向管线无 G-Buffer 材质",
                "ui_layer": "本批次未开启独立 ui_layer 开关",
            }
            (ds / "dataset-manifest.json").write_text(
                json.dumps({"schema": "hgamey/dataset-manifest@1", "missing_channels": reasons_map}, ensure_ascii=False),
                encoding="utf-8",
            )
            p_strict_ok = subprocess.run(
                [
                    sys.executable, str(HERE / "adversarial_audit.py"), str(ds),
                    "--reference-datasets", str(ds_ref),
                    "--require-missing-channel-reasons",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_strict_ok.returncode, 0, p_strict_ok.stdout + p_strict_ok.stderr)
            rep_exp = aa.run_adversarial_audit([ds], reference_datasets=[ds_ref], require_missing_channel_reasons=True)
            self.assertTrue(rep_exp["quality_annotations"]["dataset"]["passed"])
            self.assertEqual(rep_exp["missing_channels"], reasons_map)
            self.assertEqual(rep_exp["unexplained_missing_channels"], [])

            # 4. release_manifest with template.missing_channels writes top-level missing_channels and passes strict mode;
            #    without reasons, require_missing_channel_reasons=True raises ValueError fail-closed!
            jid = "112233445566"
            jdir = td_p / jid
            jdir.mkdir()
            all_but_ui = {
                ch: {"size": [16, 8], "format": "R8G8B8A8_UNORM(37)", "bytes": 512, "sha256": "a" * 64, "path": f"job:{jid}:{ch}"}
                for ch in ("tonemapped", "lit_hdr", "depth", "motion_vectors", "albedo", "normal", "material")
            }
            fake_7ch = [{"job": jid, "frame": 1, "scene": "s", "tiers": {"16x8": all_but_ui}}]
            tpl_no_mc = td_p / "tpl_no_mc.json"
            tpl_no_mc.write_text(json.dumps({
                "dataset": {"name": "hm-7ch", "version": "20261229"},
                "labels": {"game_id": "com.hottagames.yh.laohu", "device": "HM43"},
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                with patch.object(rm, "capture", return_value=(fake_7ch, [], None, None, "com.hottagames.yh.laohu")):
                    rm.make_manifest(SimpleNamespace(
                        job=[str(jdir)], run_ids=None, template=tpl_no_mc, scene=None,
                        include_rejected=False, workers=1, keep_composited_ui=False,
                        sparse_3d_menu=False, exclude=None, dedupe=0.0,
                        out=td_p / "out_fail" / "dataset-manifest.json",
                        render_description=None, require_missing_channel_reasons=True,
                    ))

            tpl_mc = td_p / "tpl_mc.json"
            tpl_mc.write_text(json.dumps({
                "dataset": {"name": "hm-7ch", "version": "20261229"},
                "labels": {"game_id": "com.hottagames.yh.laohu", "device": "HM43"},
                "missing_channels": {"ui_layer": "纯血鸿蒙 GLES 本批次未开 ui_layer 开关"},
            }, ensure_ascii=False), encoding="utf-8")
            out_mc = td_p / "out_ok" / "dataset-manifest.json"
            with patch.object(rm, "capture", return_value=(fake_7ch, [], None, None, "com.hottagames.yh.laohu")):
                rm.make_manifest(SimpleNamespace(
                    job=[str(jdir)], run_ids=None, template=tpl_mc, scene=None,
                    include_rejected=False, workers=1, keep_composited_ui=False,
                    sparse_3d_menu=False, exclude=None, dedupe=0.0, out=out_mc,
                    render_description=None, require_missing_channel_reasons=True,
                ))
            doc_mc = json.loads(out_mc.read_text(encoding="utf-8"))
            self.assertEqual(doc_mc["missing_channels"], {"ui_layer": "纯血鸿蒙 GLES 本批次未开 ui_layer 开关"})
            self.assertTrue(doc_mc["quality_annotations"]["passed"])
            self.assertEqual(doc_mc["quality_annotations"]["unexplained_missing_channels"], [])

            # 5. Malformed missing_channels rejected fail-closed
            for bad_mc in ([], {"": "x"}, {"lit_hdr": 123}, {"lit_hdr": None}):
                with self.assertRaises(qa.QualityAnnotationError):
                    qa.validate_missing_channel_reasons(bad_mc)


if __name__ == "__main__":
    unittest.main()
