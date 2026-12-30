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
                fmeta["job"] = "abcd12345678"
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
            for bad_mc in ([], {"": "x"}, {"lit_hdr": 123}, {"lit_hdr": None}, {"UI_LAYER": "大写错误"}, {"noraml": "拼写错误"}, {"not_a_channel": "未知通道"}, {"ui_layer": "   "}, {"ui_layer": "x"}, {"ui_layer": "--"}):
                with self.assertRaises(qa.QualityAnnotationError):
                    qa.validate_missing_channel_reasons(bad_mc)
            with self.assertRaises(qa.QualityAnnotationError):
                qa.load_missing_channel_reasons({"ui_layer": ""})

    def test_r2_deterministic_frame_identity_and_collision_proof(self):
        """Verify 8-char job prefix collisions and multi-dir/tar duplicate folder basenames ('0007')
        never cross-contaminate, never depend on hash order, and never fail validation."""
        import tarfile

        # 1. 8-char prefix collision: (A, 12345678aaaa, 7) defective vs (B, 12345678bbbb, 7) clean
        ann = {
            "schema": qa.QUALITY_ANNOTATIONS_SCHEMA,
            "policy": qa.POLICY_ANNOTATE_NO_DROP,
            "dataset_id": "prefix-collision",
            "generated_at": "2026-12-29T00:00:00Z",
            "dataset": {
                "passed": False, "verdict": "FAIL", "failed_gates": ["G-RT9"],
                "incomplete_gates": [], "pending_vlm_gates": [],
                "tags": ["wall_clip"], "dataset_level_tags": [],
                "total_frames": 2, "passed_frames": 1, "flagged_frames": 1,
                "summary_zh": "不通过",
            },
            "frames": [
                {"index": 0, "name": "A", "job": "12345678aaaa", "frame": 7, "segment": "s", "pass": False, "flags": ["wall_clip"], "failed_gates": ["G-RT9"], "reason_zh": "G-RT9：穿岩"},
                {"index": 1, "name": "B", "job": "12345678bbbb", "frame": 7, "segment": "s", "pass": True, "flags": [], "failed_gates": [], "reason_zh": ""},
            ],
        }
        manifest = {
            "schema": "hgamey/dataset-manifest@1",
            "frames": [
                {"name": "A", "job": "12345678aaaa", "frame": 7, "tiers": {}},
                {"name": "B", "job": "12345678bbbb", "frame": 7, "tiers": {}},
            ],
        }
        merged, _ = qa.apply_annotations_to_manifest(manifest, ann, strict_match=True)
        self.assertFalse(merged["frames"][0]["quality_pass"])
        self.assertEqual(merged["frames"][0]["quality_flags"], ["wall_clip"])
        self.assertTrue(merged["frames"][1]["quality_pass"])
        self.assertEqual(merged["frames"][1]["quality_flags"], [])

        # Contradictory job with same frame/name MUST fail closed under strict_match=True
        manifest_conflict = {
            "schema": "hgamey/dataset-manifest@1",
            "frames": [{"name": "A", "job": "12345678cccc", "frame": 7, "tiers": {}}],
        }
        with self.assertRaises(qa.QualityAnnotationError):
            qa.apply_annotations_to_manifest(manifest_conflict, ann, strict_match=True)

        # 2. Multi-dir & tar duplicate folder basenames ('0007') across two different jobs:
        #    job1/0007 missing ui_layer, job2/0007 has all 8 channels -> zero crash, zero cross-contamination!
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for jdir, jid, has_ui in (("job1", "aaaa11110001", False), ("job2", "bbbb22220002", True)):
                fdir = td_p / jdir / "0007"
                rgb = np.full((32, 48, 3), 120, dtype=np.uint8)
                nb, sha = _save_png_bytes(fdir / "48x32" / "tonemapped.png", rgb, mode="RGB")
                tmap = {
                    ch: {"file": "48x32/tonemapped.png", "size": [48, 32], "bytes": nb, "sha256": sha}
                    for ch in ("tonemapped", "lit_hdr", "depth", "motion_vectors", "albedo", "normal", "material")
                }
                if has_ui:
                    rgba = np.zeros((32, 48, 4), dtype=np.uint8)
                    rgba[:4, :4, :] = [200, 200, 200, 128]
                    unb, usha = _save_png_bytes(fdir / "48x32" / "ui_layer.png", rgba, mode="RGBA")
                    tmap["ui_layer"] = {"file": "48x32/ui_layer.png", "size": [48, 32], "bytes": unb, "sha256": usha}
                (fdir / "frame.json").write_text(json.dumps({
                    "frame": 7, "job": jid, "segment": "seg0", "tiers": {"48x32": tmap},
                }), encoding="utf-8")

            # Test directory input, uncompressed tar, and tar.gz identically
            tar_p = td_p / "dup.tar"
            tgz_p = td_p / "dup.tar.gz"
            for apath, mode in ((tar_p, "w"), (tgz_p, "w:gz")):
                with tarfile.open(apath, mode) as tf:
                    tf.add(td_p / "job1", arcname="job1")
                    tf.add(td_p / "job2", arcname="job2")

            for inp in ([td_p / "job1", td_p / "job2"], [tar_p], [tgz_p]):
                tmp_dirs = []
                discovered = da.discover_frames(inp, tmp_dirs)
                try:
                    uids = qa.assign_unique_frame_uids(discovered)
                    for rec, uid in zip(discovered, uids):
                        rec["_uid"] = uid
                    built = qa.build_quality_annotations({}, discovered, dataset_id="dup-0007", verdict="PASS")
                    qa.validate_quality_annotations(built)
                    self.assertEqual(len(built["frames"]), 2)
                    by_job = {f["job"]: f for f in built["frames"]}
                    self.assertFalse(by_job["aaaa11110001"]["pass"])
                    self.assertEqual(by_job["aaaa11110001"]["flags"], ["missing_channel_unexplained"])
                    self.assertTrue(by_job["bbbb22220002"]["pass"])
                    self.assertEqual(by_job["bbbb22220002"]["flags"], [])
                finally:
                    import shutil
                    for d in tmp_dirs:
                        shutil.rmtree(d, ignore_errors=True)

    def test_r2_grt3_grt4_grt2_per_frame_attribution_completeness(self):
        """Verify:
        1) G-RT3 tags 61/61 native_history frames (not 0/61),
        2) G-RT4 tags ONLY the 5 blurred frames and does NOT misattribute the clear tail frame,
        3) G-RT2 early return without OpenEXR tags 61/61 camera convention mismatches (not truncated to 50)."""
        from PIL import ImageFilter
        from unittest.mock import patch

        # 1. G-RT3: 61 frames with native_history=["bad"] -> 61/61 tagged
        frames_61 = [
            {
                "name": f"abcd1234-{1000 + i}",
                "job": "abcd1234",
                "frame": 1000 + i,
                "segment": "seg0",
                "meta": {
                    "frame": 1000 + i,
                    "job": "abcd1234",
                    "qc": {"native_history": ["bad_history_tex"]},
                    "gl_errors": 0,
                    "restore": {"ok": True},
                    "camera_meta": {"reverse_z": False},
                    "tiers": {},
                },
                "source": ("dir", "."),
            }
            for i in range(61)
        ]
        g3 = aa.evaluate_grt3_engine_anomalies(frames_61)
        self.assertEqual(g3["status"], "FAIL")
        self.assertEqual(len(g3["frame_issues"]), 61)
        ann_g3 = qa.build_quality_annotations({"G-RT3_engine_anomalies": g3}, frames_61, dataset_id="g3-61", verdict="FAIL", failed_gates=["G-RT3_engine_anomalies"])
        tagged_g3 = [f for f in ann_g3["frames"] if "taa_or_history_leak" in f["flags"]]
        self.assertEqual(len(tagged_g3), 61)

        # 2. G-RT2 early return with OpenEXR=None: 61 camera_meta mismatches -> 61/61 tagged (zero [:50] truncation)
        with patch.object(aa, "OpenEXR", None):
            g2 = aa.evaluate_grt2_depth(frames_61, expected_convention="reverse_z")
        self.assertEqual(g2["status"], "FAIL")
        self.assertEqual(len(g2.get("frame_issues") or {}), 61)
        ann_g2 = qa.build_quality_annotations({"G-RT2_depth_convention": g2}, frames_61, dataset_id="g2-61", verdict="FAIL", failed_gates=["G-RT2_depth_convention"])
        tagged_g2 = [f for f in ann_g2["frames"] if "depth_convention_mismatch" in f["flags"]]
        self.assertEqual(len(tagged_g2), 61)

        # 3. G-RT4: blur ONLY first 5 of 12 frames -> clear tail frame (idx=11) MUST NOT get blur tags!
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ds_g4 = td_p / "yh-grt4-first5-blur-compact"

            def blur_first_5(state, _fdir):
                if state["idx"] < 5:
                    im = Image.fromarray(state["tm_hi"], mode="RGB").filter(ImageFilter.GaussianBlur(radius=3.5))
                    state["tm_hi"] = np.asarray(im, dtype=np.uint8)

            _build_clean_redteam_dataset(ds_g4, n_frames=12, hi_size=(320, 180), seed_offset=11, mutate_fn=blur_first_5)
            tmp_dirs = []
            frames_12 = da.discover_frames([ds_g4], tmp_dirs)
            g4 = aa.evaluate_grt4_local_sharpness(frames_12)
            self.assertEqual(g4["status"], "FAIL")
            ann_g4 = qa.build_quality_annotations(
                {"G-RT4_local_shadow_edge_sharpness": g4},
                aa._order_frames(frames_12),
                dataset_id="g4-first5",
                verdict="FAIL",
                failed_gates=["G-RT4_local_shadow_edge_sharpness"],
            )
            by_name = {f["name"]: f for f in ann_g4["frames"]}
            # Clear tail frame abcd1234-1011 MUST remain completely clean!
            self.assertTrue(by_name["abcd1234-1011"]["pass"], by_name["abcd1234-1011"])
            self.assertEqual(by_name["abcd1234-1011"]["flags"], [])
            # First 5 frames MUST be flagged!
            for i in range(5):
                self.assertFalse(by_name[f"abcd1234-{1000 + i}"]["pass"])

    def test_r2_nested_tar_export_sidecar_consistency_and_tar_corrupt_json(self):
        """Verify:
        1) Whole-version tar nested layout <version>/<frame>/frame.json works with export_compact --require-missing-channel-reasons,
        2) Strict pre-check writes zero files on failure,
        3) Rebuilt quality_annotations.json matches every exported frame.json including pre-existing manual_excluded,
        4) Corrupt manifest JSON inside .tar/.tar.gz fails closed identically to directory mode."""
        import tarfile

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. Build a nested raw tar layout: ds-test/123456ab-40/frame.json + 48x32/tonemapped.raw
            raw_root = td_p / "raw_stage"
            fdir = raw_root / "ds-test" / "123456ab-40"
            (fdir / "48x32").mkdir(parents=True)
            rgba = np.full((32, 48, 4), 180, dtype=np.uint8)
            raw_bytes = rgba.tobytes()
            (fdir / "48x32" / "tonemapped.raw").write_bytes(raw_bytes)
            (fdir / "frame.json").write_text(json.dumps({
                "name": "123456ab-40",
                "job": "123456ab0000",
                "frame": 40,
                "segment": "seg0",
                "tiers": {
                    "48x32": {
                        "tonemapped": {
                            "file": "48x32/tonemapped.raw",
                            "format": "R8G8B8A8_UNORM(37)",
                            "size": [48, 32],
                            "row_order": "top_first",
                            "bytes": len(raw_bytes),
                            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                        }
                    }
                },
            }), encoding="utf-8")
            tar_in = td_p / "whole_ver.tar"
            with tarfile.open(tar_in, "w") as tf:
                tf.add(raw_root / "ds-test", arcname="ds-test")

            seven_reasons = {
                ch: f"单通道测试集未采集 {ch}"
                for ch in ("lit_hdr", "depth", "motion_vectors", "albedo", "normal", "material", "ui_layer")
            }
            mc_p = td_p / "seven_mc.json"
            mc_p.write_text(json.dumps(seven_reasons, ensure_ascii=False), encoding="utf-8")

            # Strict check missing reasons MUST fail BEFORE creating/writing any output files!
            out_fail = td_p / "out_fail_strict"
            p_pre_fail = subprocess.run(
                [sys.executable, str(HERE / "export_compact.py"), str(tar_in), "--out", str(out_fail), "--require-missing-channel-reasons", "--workers", "1"],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p_pre_fail.returncode, 0)
            self.assertFalse(out_fail.exists())

            # With all 7 reasons supplied, nested tar export succeeds and stamps nested frame.json!
            out_ok = td_p / "out_nested_ok"
            p_ok = subprocess.run(
                [sys.executable, str(HERE / "export_compact.py"), str(tar_in), "--out", str(out_ok),
                 "--missing-channel-reasons", str(mc_p), "--require-missing-channel-reasons", "--workers", "1"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_ok.returncode, 0, p_ok.stdout + p_ok.stderr)
            nested_fj = out_ok / "ds-test" / "123456ab-40" / "frame.json"
            self.assertTrue(nested_fj.is_file())
            nested_meta = json.loads(nested_fj.read_text(encoding="utf-8"))
            self.assertTrue(nested_meta["quality_pass"])
            sidecar_ok = qa.load_quality_annotations(out_ok / "quality_annotations.json")
            self.assertTrue(sidecar_ok["dataset"]["passed"])
            self.assertEqual(sidecar_ok["dataset"]["missing_channels"], seven_reasons)
            self.assertEqual(len(sidecar_ok["frames"]), 1)

            # 2. Export 3 frames with 1-row clean incoming annotation + pre-existing manual_excluded on middle frame:
            #    rebuilt sidecar MUST have all 3 frames and reflect manual_excluded consistently!
            c_in = td_p / "c3_in"
            _build_clean_redteam_dataset(c_in, n_frames=3, hi_size=(160, 90), seed_offset=5)
            for fj in sorted(c_in.glob("*/frame.json")):
                fm = json.loads(fj.read_text(encoding="utf-8"))
                for tmembers in fm["tiers"].values():
                    for ch_name, ch_item in tmembers.items():
                        fp = fj.parent / ch_item["file"]
                        data = fp.read_bytes()
                        ch_item.setdefault("bytes", len(data))
                        ch_item.setdefault("sha256", hashlib.sha256(data).hexdigest())
                        ch_item.setdefault("row_order", "top_first")
                        ch_item.setdefault("format", "OpenEXR ZIP, Y float32" if ch_name == "depth" else "PNG 8 位 RGB")
                        ch_item["raw"] = {"format": "D24_UNORM_S8_UINT" if ch_name == "depth" else "R8G8B8A8_UNORM", "bytes": len(data), "sha256": ch_item["sha256"], "row_order": "top_first"}
                if fj.parent.name == "abcd1234-1001":
                    fm["quality_pass"] = False
                    fm["quality_flags"] = ["manual_excluded"]
                    fm["quality_reason_zh"] = "人工标记：中间问题帧"
                fj.write_text(json.dumps(fm, ensure_ascii=False, indent=2), encoding="utf-8")

            one_row_ann = td_p / "one_row_ann.json"
            qa.write_quality_annotations(one_row_ann, {
                "schema": qa.QUALITY_ANNOTATIONS_SCHEMA,
                "policy": qa.POLICY_ANNOTATE_NO_DROP,
                "dataset_id": "c3",
                "generated_at": "2026-12-29T00:00:00Z",
                "dataset": {
                    "passed": True, "verdict": "PASS", "failed_gates": [],
                    "incomplete_gates": [], "pending_vlm_gates": [],
                    "tags": [], "dataset_level_tags": [],
                    "total_frames": 1, "passed_frames": 1, "flagged_frames": 0,
                    "summary_zh": "全部门禁通过",
                },
                "frames": [
                    {"index": 0, "name": "abcd1234-1000", "job": "abcd1234", "frame": 1000, "segment": "seg0", "pass": True, "flags": [], "failed_gates": [], "reason_zh": ""},
                ],
            })
            c_out = td_p / "c3_out"
            five_reasons = {ch: f"测试集未采集 {ch}" for ch in ("lit_hdr", "motion_vectors", "normal", "material", "ui_layer")}
            five_mc_p = td_p / "five_mc.json"
            five_mc_p.write_text(json.dumps(five_reasons, ensure_ascii=False), encoding="utf-8")
            p_c3 = subprocess.run(
                [sys.executable, str(HERE / "export_compact.py"), str(c_in), "--out", str(c_out),
                 "--repack-compact", "--quality-annotations", str(one_row_ann),
                 "--missing-channel-reasons", str(five_mc_p), "--workers", "1"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_c3.returncode, 0, p_c3.stdout + p_c3.stderr)
            sc3 = qa.load_quality_annotations(c_out / "quality_annotations.json")
            self.assertEqual(len(sc3["frames"]), 3)
            self.assertFalse(sc3["dataset"]["passed"])
            self.assertEqual(sc3["dataset"]["flagged_frames"], 1)
            self.assertEqual(sc3["dataset"]["tags"], ["manual_excluded"])
            self.assertFalse(sc3["frames"][1]["pass"])
            self.assertEqual(sc3["frames"][1]["flags"], ["manual_excluded"])

            # 3. Corrupt dataset-manifest.json inside .tar AND .tar.gz fails closed identically to directory!
            bad_dir = td_p / "bad_json_ds"
            bad_dir.mkdir()
            (bad_dir / "dataset-manifest.json").write_text("{corrupt json", encoding="utf-8")
            bad_tar = td_p / "bad_json_ds.tar"
            bad_tgz = td_p / "bad_json_ds.tar.gz"
            for apath, mode in ((bad_tar, "w"), (bad_tgz, "w:gz")):
                with tarfile.open(apath, mode) as tf:
                    tf.add(bad_dir / "dataset-manifest.json", arcname="dataset-manifest.json")
            for target in (bad_dir, bad_tar, bad_tgz):
                with self.assertRaises(aa.AdversarialAuditError):
                    aa._discover_input_missing_channel_reasons([target])

    def test_r2_channel_resolution_repeat_merge_compound_qc_and_legacy_compat(self):
        """Verify:
        1) Supplying missing_channel_reasons clears stale frame/dataset missing_channel_unexplained and refreshes summary_zh,
        2) Repeat merge is idempotent and preserves manual_excluded reason text,
        3) release_manifest --keep-excluded-as-tags preserves compound QC + --exclude tags and flags partial-frame dropout,
        4) Zero-new-arg legacy calls preserve exit 0 on legacy manifest.json {'missing_channels': []} and legacy manifest keys."""
        from types import SimpleNamespace
        from unittest.mock import patch
        import copy
        import release_manifest as rm

        # 1. Supplying ui_layer reason clears prior frame-1-only ui_layer dropout in BOTH apply_annotations_to_manifest and CLI!
        all8_tiers = {
            "16x8": {ch: {"file": f"16x8/{ch}.png"} for ch in qa.STANDARD_BASELINE_CHANNELS}
        }
        no_ui_tiers = {
            "16x8": {ch: {"file": f"16x8/{ch}.png"} for ch in qa.STANDARD_BASELINE_CHANNELS if ch != "ui_layer"}
        }
        frames_p = [
            {"name": "abcd1234-1000", "meta": {"job": "abcd1234", "frame": 1000, "segment": "s", "tiers": all8_tiers}},
            {"name": "abcd1234-1001", "meta": {"job": "abcd1234", "frame": 1001, "segment": "s", "tiers": no_ui_tiers}},
        ]
        ann_unexp = qa.build_quality_annotations({}, frames_p, dataset_id="ui-drop", verdict="PASS")
        self.assertFalse(ann_unexp["dataset"]["passed"])
        self.assertFalse(ann_unexp["frames"][1]["pass"])
        self.assertEqual(ann_unexp["frames"][1]["flags"], ["missing_channel_unexplained"])

        manifest_p = {
            "schema": "hgamey/dataset-manifest@1",
            "frames": [
                {"job": "abcd1234", "frame": 1000, "tiers": all8_tiers},
                {"job": "abcd1234", "frame": 1001, "tiers": no_ui_tiers},
            ],
        }
        resolved_m, _ = qa.apply_annotations_to_manifest(
            manifest_p, ann_unexp, missing_channel_reasons={"ui_layer": "本帧处于纯过场无 UI 绘制"}
        )
        self.assertTrue(resolved_m["frames"][1]["quality_pass"])
        self.assertEqual(resolved_m["frames"][1]["quality_flags"], [])
        self.assertTrue(resolved_m["quality_annotations"]["passed"])
        self.assertEqual(resolved_m["quality_annotations"]["tags"], [])
        self.assertEqual(resolved_m["quality_annotations"]["flagged_frames"], 0)
        self.assertIn("全部门禁通过", resolved_m["quality_annotations"]["summary_zh"])

        # Same resolution via standalone quality_annotations.py CLI
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_ann = td_p / "in_ann.json"
            out_ann = td_p / "out_ann.json"
            qa.write_quality_annotations(in_ann, ann_unexp)
            p_res = subprocess.run(
                [sys.executable, str(HERE / "quality_annotations.py"), "--annotations", str(in_ann),
                 "--missing-channel-reasons", json.dumps({"ui_layer": "纯过场无 UI 绘制"}, ensure_ascii=False),
                 "--out", str(out_ann)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_res.returncode, 0, p_res.stdout + p_res.stderr)
            res_doc = qa.load_quality_annotations(out_ann)
            self.assertTrue(res_doc["dataset"]["passed"])
            self.assertEqual(res_doc["dataset"]["flagged_frames"], 0)
            self.assertTrue(res_doc["frames"][1]["pass"])
            self.assertIn("全部门禁通过", res_doc["dataset"]["summary_zh"])

            # 2. Repeat merge idempotency: merging G-RT9 twice over manual_excluded keeps original manual reason!
            entry = {
                "quality_pass": False,
                "quality_flags": ["manual_excluded"],
                "quality_failed_gates": [],
                "quality_reason_zh": "人工标记：过场黑屏",
            }
            g9_ann = {"pass": False, "flags": ["wall_clip"], "failed_gates": ["G-RT9"], "reason_zh": "G-RT9：穿岩/贴墙"}
            qa._merge_frame_quality_fields(entry, g9_ann)
            qa._merge_frame_quality_fields(entry, g9_ann)
            self.assertEqual(entry["quality_flags"], ["manual_excluded", "wall_clip"])
            self.assertIn("人工标记：过场黑屏", entry["quality_reason_zh"])
            self.assertIn("G-RT9：穿岩/贴墙", entry["quality_reason_zh"])
            self.assertEqual(entry["quality_reason_zh"].count("G-RT9：穿岩/贴墙"), 1)

            # 3. release_manifest --keep-excluded-as-tags: compound QC + --exclude union merge + partial normal dropout!
            jid = "aabbccddeeff"
            jdir = td_p / jid
            jdir.mkdir()
            tpl = td_p / "tpl.json"
            tpl.write_text(json.dumps({
                "dataset": {"name": "compound-qc", "version": "20261229"},
                "labels": {"game_id": "com.hottagames.yh.laohu", "device": "HM43"},
            }), encoding="utf-8")
            excl = td_p / "excl.json"
            excl.write_text(json.dumps({f"{jid}:1": "人工复核排除"}), encoding="utf-8")

            def _make_tier(drop_ch=None):
                return {"16x8": {
                    ch: {"size": [16, 8], "format": "R8G8B8A8_UNORM(37)", "bytes": 512, "sha256": "a" * 64, "path": f"job:{jid}:{ch}"}
                    for ch in qa.STANDARD_BASELINE_CHANNELS if ch != drop_ch
                }}

            compound_frames = [
                {"job": jid, "frame": 1, "scene": "s", "qc": {"keep": False, "reasons": ["translucent_occluder: high lap"]}, "tiers": _make_tier()},
                {"job": jid, "frame": 2, "scene": "s", "qc": {"keep": True, "reasons": []}, "tiers": _make_tier(drop_ch="normal")},
                {"job": jid, "frame": 3, "scene": "s", "qc": {"keep": True, "reasons": []}, "tiers": _make_tier()},
            ]
            out_cmp = td_p / "out_cmp" / "dataset-manifest.json"
            with patch.object(rm, "capture", return_value=(copy.deepcopy(compound_frames), [], None, None, "com.hottagames.yh.laohu")):
                rm.make_manifest(SimpleNamespace(
                    job=[str(jdir)], run_ids=None, template=tpl, scene=None,
                    include_rejected=False, workers=1, keep_composited_ui=False,
                    sparse_3d_menu=False, exclude=excl, dedupe=0.0, out=out_cmp,
                    render_description=None, keep_excluded_as_tags=True,
                ))
            doc_cmp = json.loads(out_cmp.read_text(encoding="utf-8"))
            self.assertEqual([f["frame"] for f in doc_cmp["frames"]], [1, 2, 3])
            # Frame 1 has BOTH manual_excluded AND translucent_occluder!
            self.assertEqual(doc_cmp["frames"][0]["quality_flags"], ["manual_excluded", "translucent_occluder"])
            self.assertIn("人工复核排除", doc_cmp["frames"][0]["quality_reason_zh"])
            self.assertIn("translucent_occluder", doc_cmp["frames"][0]["quality_reason_zh"])
            # Frame 2 (partial normal dropout) is flagged missing_channel_unexplained!
            self.assertFalse(doc_cmp["frames"][1]["quality_pass"])
            self.assertEqual(doc_cmp["frames"][1]["quality_flags"], ["missing_channel_unexplained"])
            # Frame 3 stays clean!
            self.assertTrue(doc_cmp["frames"][2]["quality_pass"])

            # 4. Zero-new-arg backward compatibility:
            #    a) release_manifest with zero new flags does NOT inject missing_channels / quality_annotations
            out_leg = td_p / "out_leg" / "dataset-manifest.json"
            with patch.object(rm, "capture", return_value=(copy.deepcopy(compound_frames[1:]), [], None, None, "com.hottagames.yh.laohu")):
                rm.make_manifest(SimpleNamespace(
                    job=[str(jdir)], run_ids=None, template=tpl, scene=None,
                    include_rejected=False, workers=1, keep_composited_ui=False,
                    sparse_3d_menu=False, exclude=None, dedupe=0.0, out=out_leg,
                    render_description=None,
                ))
            doc_leg = json.loads(out_leg.read_text(encoding="utf-8"))
            self.assertNotIn("missing_channels", doc_leg)
            self.assertNotIn("quality_annotations", doc_leg)

            #    b) adversarial_audit with legacy manifest.json {"missing_channels": []} still exits 0!
            ds_leg = td_p / "yh-legacy-mc-compact"
            _build_clean_redteam_dataset(ds_leg, n_frames=12, hi_size=(320, 180), seed_offset=2)
            (ds_leg / "manifest.json").write_text(json.dumps({"missing_channels": []}), encoding="utf-8")
            ds_leg_ref = td_p / "yh-legacy-ref-compact"
            _build_clean_redteam_dataset(ds_leg_ref, n_frames=12, hi_size=(320, 180), seed_offset=200, cam_origin=(500.0, 1.5, 500.0))
            cat_leg = td_p / "cat_leg.json"
            aa.build_catalog_index([ds_leg_ref], out_path=cat_leg)
            p_leg = subprocess.run(
                [sys.executable, str(HERE / "adversarial_audit.py"), str(ds_leg), "--catalog-index", str(cat_leg)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_leg.returncode, 0, p_leg.stdout + p_leg.stderr)

    def test_r3_tar_unlisted_png_nested_basename_and_reconcile_edge_cases(self):
        """Verify all R3 fixes:
        1) Uncompressed tar G-RT1 unlisted PNGs keyed by full member parent path (dir == tar == tar.gz),
        2) Nested tar export without job ID matches globally unique flat basename (and blocks collisions),
        3) Standalone CLI partial missing_channel_reasons resolves only frames missing explained channels,
        4) Repacking an already-annotated manifest with --missing-channel-reasons refreshes embedded summary_zh,
        5) Strict resume in export_compact preflights union of existing + incoming frames before writing,
        6) Natural numeric sequence order (9, 10, 11) in rebuilt export sidecar,
        7) Zero-new-arg repack on legacy missing_channels=[] and audit on ambient non-baseline manifest key stay exit 0."""
        import tarfile

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # 1. P1-1: ds/job0/0000..0001 and ds/job1/0000..0001 with unlisted RGBA normal.png ONLY in job0/0001
            #    (and then moved ONLY to job1/0001): dir, uncompressed .tar, and .tar.gz MUST agree 100%!
            for bad_job in ("job0", "job1"):
                root_u = td_p / f"unlisted_{bad_job}"
                for jname, jid in (("job0", "aaaa00001111"), ("job1", "bbbb00002222")):
                    for idx in range(2):
                        fdir = root_u / "ds" / jname / f"{idx:04d}"
                        rgb = np.full((32, 48, 3), 100 + idx * 20, dtype=np.uint8)
                        nb, sha = _save_png_bytes(fdir / "48x32" / "tonemapped.png", rgb, mode="RGB")
                        (fdir / "frame.json").write_text(json.dumps({
                            "frame": idx, "job": jid, "segment": "s0",
                            "tiers": {"48x32": {"tonemapped": {"file": "48x32/tonemapped.png", "size": [48, 32], "bytes": nb, "sha256": sha}}},
                        }), encoding="utf-8")
                        if jname == bad_job and idx == 1:
                            bad_rgba = np.full((32, 48, 4), 255, dtype=np.uint8)
                            bad_rgba[:10, :10, 3] = 0
                            _save_png_bytes(fdir / "48x32" / "normal.png", bad_rgba, mode="RGBA")
                tar_u = td_p / f"unlisted_{bad_job}.tar"
                tgz_u = td_p / f"unlisted_{bad_job}.tar.gz"
                for apath, mode in ((tar_u, "w"), (tgz_u, "w:gz")):
                    with tarfile.open(apath, mode) as tf:
                        tf.add(root_u / "ds", arcname="ds")
                want_uid = f"{'aaaa00001111' if bad_job == 'job0' else 'bbbb00002222'}:1"
                for container in (root_u, tar_u, tgz_u):
                    tmp_dirs = []
                    frames_u = da.discover_frames([container], tmp_dirs)
                    try:
                        for fr, uid in zip(frames_u, qa.assign_unique_frame_uids(frames_u)):
                            fr["_uid"] = uid
                        g1 = aa.evaluate_grt1_png_alpha(frames_u)
                        self.assertEqual(g1["status"], "FAIL", f"{bad_job} {container}")
                        self.assertEqual(sorted(g1.get("frame_issues", {}).keys()), [want_uid], f"{bad_job} {container}")
                    finally:
                        import shutil
                        for d in tmp_dirs:
                            shutil.rmtree(d, ignore_errors=True)

            # 2. P1-2: Nested tar ds-test/123456ab-40 WITHOUT job ID matches flat annotation name='123456ab-40'
            seven_reasons = {
                ch: f"单通道测试集未采集 {ch}"
                for ch in ("lit_hdr", "depth", "motion_vectors", "albedo", "normal", "material", "ui_layer")
            }
            seven_p = td_p / "seven_r3.json"
            seven_p.write_text(json.dumps(seven_reasons, ensure_ascii=False), encoding="utf-8")
            raw_nojob = td_p / "raw_nojob"
            fdir_nj = raw_nojob / "ds-test" / "123456ab-40"
            (fdir_nj / "48x32").mkdir(parents=True)
            rb = np.full((32, 48, 4), 180, dtype=np.uint8).tobytes()
            (fdir_nj / "48x32" / "tonemapped.raw").write_bytes(rb)
            (fdir_nj / "frame.json").write_text(json.dumps({
                "name": "123456ab-40", "frame": 40, "segment": "s0",
                "tiers": {"48x32": {"tonemapped": {
                    "file": "48x32/tonemapped.raw", "format": "R8G8B8A8_UNORM(37)",
                    "size": [48, 32], "row_order": "top_first", "bytes": len(rb), "sha256": hashlib.sha256(rb).hexdigest(),
                }}},
            }), encoding="utf-8")
            tar_nj = td_p / "nojob_nested.tar"
            with tarfile.open(tar_nj, "w") as tf:
                tf.add(raw_nojob / "ds-test", arcname="ds-test")
            flat_ann = td_p / "flat_ann.json"
            qa.write_quality_annotations(flat_ann, {
                "schema": qa.QUALITY_ANNOTATIONS_SCHEMA,
                "policy": qa.POLICY_ANNOTATE_NO_DROP,
                "dataset_id": "nojob",
                "generated_at": "2026-12-29T00:00:00Z",
                "dataset": {
                    "passed": False, "verdict": "FAIL", "failed_gates": ["G-RT9"],
                    "incomplete_gates": [], "pending_vlm_gates": [],
                    "tags": ["checkerboard_dither"], "dataset_level_tags": [],
                    "total_frames": 1, "passed_frames": 0, "flagged_frames": 1,
                    "summary_zh": "不通过",
                },
                "frames": [
                    {"index": 0, "name": "123456ab-40", "job": None, "frame": 40, "segment": "s0",
                     "pass": False, "flags": ["checkerboard_dither"], "failed_gates": ["G-RT9"], "reason_zh": "G-RT9：棋盘格"},
                ],
            })
            out_nj = td_p / "out_nj"
            p_nj = subprocess.run(
                [sys.executable, str(HERE / "export_compact.py"), str(tar_nj), "--out", str(out_nj),
                 "--quality-annotations", str(flat_ann), "--missing-channel-reasons", str(seven_p), "--workers", "1"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_nj.returncode, 0, p_nj.stdout + p_nj.stderr)
            nj_meta = json.loads((out_nj / "ds-test" / "123456ab-40" / "frame.json").read_text(encoding="utf-8"))
            self.assertFalse(nj_meta["quality_pass"])
            self.assertEqual(nj_meta["quality_flags"], ["checkerboard_dither"])
            nj_sc = qa.load_quality_annotations(out_nj / "quality_annotations.json")
            self.assertEqual(nj_sc["dataset"]["flagged_frames"], 1)

            # Query-side basename collision (j1/0007 + j2/0007 without job) MUST NOT attach a single flat annotation '0007'!
            coll_ann = {
                "schema": qa.QUALITY_ANNOTATIONS_SCHEMA, "policy": qa.POLICY_ANNOTATE_NO_DROP,
                "dataset_id": "c", "generated_at": "2026-12-29T00:00:00Z",
                "dataset": {"passed": False, "verdict": "FAIL", "failed_gates": ["G-RT9"], "incomplete_gates": [], "pending_vlm_gates": [], "tags": ["wall_clip"], "dataset_level_tags": [], "total_frames": 1, "passed_frames": 0, "flagged_frames": 1, "summary_zh": "不通过"},
                "frames": [{"index": 0, "name": "0007", "job": None, "frame": 7, "segment": "s", "pass": False, "flags": ["wall_clip"], "failed_gates": ["G-RT9"], "reason_zh": "G-RT9：穿岩"}],
            }
            with self.assertRaises(qa.QualityAnnotationError):
                qa.reconcile_frame_annotations(
                    [("j1/0007", {"frame": 7, "tiers": {}}), ("j2/0007", {"frame": 7, "tiers": {}})],
                    coll_ann, strict_match=True,
                )

            # 3. P2-1: Standalone CLI partial missing_channel_reasons resolves ONLY frame 1 (ui_layer), leaving ONLY frame 2 (normal)!
            def _t_drop(drop):
                return {"16x8": {ch: {"file": f"16x8/{ch}.png"} for ch in qa.STANDARD_BASELINE_CHANNELS if ch != drop}}
            part3_frames = [
                {"name": "f1", "meta": {"job": "j", "frame": 1, "segment": "s", "tiers": _t_drop("ui_layer")}},
                {"name": "f2", "meta": {"job": "j", "frame": 2, "segment": "s", "tiers": _t_drop("normal")}},
                {"name": "f3", "meta": {"job": "j", "frame": 3, "segment": "s", "tiers": _t_drop(None)}},
            ]
            ann_p3 = qa.build_quality_annotations({}, part3_frames, dataset_id="p3", verdict="PASS")
            self.assertEqual(ann_p3["dataset"]["flagged_frames"], 2)
            p3_in = td_p / "p3_in.json"
            p3_out = td_p / "p3_out.json"
            qa.write_quality_annotations(p3_in, ann_p3)
            r_p3 = subprocess.run(
                [sys.executable, str(HERE / "quality_annotations.py"), "--annotations", str(p3_in),
                 "--missing-channel-reasons", json.dumps({"ui_layer": "本批次未开 ui_layer"}, ensure_ascii=False),
                 "--out", str(p3_out)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_p3.returncode, 0, r_p3.stdout + r_p3.stderr)
            p3_res = qa.load_quality_annotations(p3_out)
            self.assertEqual(p3_res["dataset"]["flagged_frames"], 1)
            self.assertTrue(p3_res["frames"][0]["pass"])
            self.assertFalse(p3_res["frames"][1]["pass"])
            self.assertTrue(p3_res["frames"][2]["pass"])
            self.assertIn("局部缺失 1 帧", p3_res["dataset"]["summary_zh"])

            # 4. P2-2 + P2-5(a): Repack already-annotated manifest with --missing-channel-reasons refreshes summary_zh,
            #    AND legacy manifest with "missing_channels": [] exits 0 with zero new options!
            src_rp = td_p / "src_rp"
            rgb_rp = np.full((32, 48, 3), 90, dtype=np.uint8)
            rgba_rp = np.concatenate([rgb_rp, np.zeros((32, 48, 1), dtype=np.uint8)], axis=-1)
            rnb, rsha = _save_png_bytes(src_rp / "abcd1234-1" / "48x32" / "tonemapped.png", rgba_rp, mode="RGBA")
            base_m = {
                "schema": "hgamey/dataset-manifest@1", "dataset": "rp", "version": "v1",
                "channels": {"tonemapped": "PNG 8 位 RGBA"},
                "frames": [{
                    "job": "abcd12345678", "frame": 1, "scene": "s", "segment": "b0",
                    "tiers": {"48x32": {"tonemapped": {
                        "path": "archive:frames/abcd1234-1/48x32/tonemapped.png", "bytes": rnb, "sha256": rsha,
                        "format": "PNG 8 位 RGBA", "size": [48, 32], "row_order": "top_first",
                    }}},
                }],
                "size_bytes": rnb,
            }
            # 4a. Already-annotated manifest with 7 unexplained channels -> repacked with 7 reasons + strict mode!
            ann_m = json.loads(json.dumps(base_m))
            ann_m["missing_channels"] = {ch: "" for ch in seven_reasons}
            ann_m["quality_annotations"] = {
                "schema": qa.QUALITY_ANNOTATIONS_SCHEMA, "policy": qa.POLICY_ANNOTATE_NO_DROP,
                "passed": False, "verdict": "PASS", "failed_gates": [], "incomplete_gates": [], "pending_vlm_gates": [],
                "tags": ["missing_channel_unexplained"], "dataset_level_tags": ["missing_channel_unexplained"],
                "missing_channels": {ch: "" for ch in seven_reasons},
                "unexplained_missing_channels": list(seven_reasons.keys()),
                "total_frames": 1, "passed_frames": 1, "flagged_frames": 0,
                "summary_zh": "需补充缺失通道原因（旧）",
            }
            ann_m_p = td_p / "ann_m.json"
            ann_m_p.write_text(json.dumps(ann_m, ensure_ascii=False), encoding="utf-8")
            rp_out_m = td_p / "rp_out_m.json"
            rc.repack_manifest(
                old_manifest_path=ann_m_p, src_stage=src_rp, out_dir=td_p / "rp_out1",
                archive_prefix="repack/t1/frames", out_manifest_path=rp_out_m,
                out_readme_path=td_p / "r1.md", out_report_path=td_p / "rep1.json",
                split_rgba_channels=True, missing_channel_reasons=seven_p, require_missing_channel_reasons=True,
            )
            rp_doc = json.loads(rp_out_m.read_text(encoding="utf-8"))
            self.assertTrue(rp_doc["quality_annotations"]["passed"])
            self.assertEqual(rp_doc["quality_annotations"]["unexplained_missing_channels"], [])
            self.assertIn("全部门禁通过", rp_doc["quality_annotations"]["summary_zh"])

            # 4b. Legacy manifest with "missing_channels": [] and zero new switches -> succeeds cleanly!
            leg_m = json.loads(json.dumps(base_m))
            leg_m["missing_channels"] = []
            leg_m_p = td_p / "leg_m.json"
            leg_m_p.write_text(json.dumps(leg_m, ensure_ascii=False), encoding="utf-8")
            rc.repack_manifest(
                old_manifest_path=leg_m_p, src_stage=src_rp, out_dir=td_p / "rp_out_leg",
                archive_prefix="repack/leg/frames", out_manifest_path=td_p / "rp_leg_out.json",
                out_readme_path=td_p / "rl.md", out_report_path=td_p / "repl.json",
                split_rgba_channels=True,
            )

            # 5. P2-3 + P2-4: Strict resume preflight over union of existing + incoming frames AND natural numeric order (9, 10, 11)!
            six_reasons = {ch: f"未采集 {ch}" for ch in ("lit_hdr", "depth", "motion_vectors", "normal", "material", "ui_layer")}
            six_p = td_p / "six_r3.json"
            six_p.write_text(json.dumps(six_reasons, ensure_ascii=False), encoding="utf-8")

            def _make_raw_frame(base_dir, fno, with_albedo=False):
                fd = base_dir / f"123456ab-{fno}"
                (fd / "48x32").mkdir(parents=True)
                raw_b = np.full((32, 48, 4), 120 + fno, dtype=np.uint8).tobytes()
                (fd / "48x32" / "tonemapped.raw").write_bytes(raw_b)
                tiers = {"48x32": {"tonemapped": {
                    "file": "48x32/tonemapped.raw", "format": "R8G8B8A8_UNORM(37)",
                    "size": [48, 32], "row_order": "top_first", "bytes": len(raw_b), "sha256": hashlib.sha256(raw_b).hexdigest(),
                }}}
                if with_albedo:
                    (fd / "48x32" / "albedo.raw").write_bytes(raw_b)
                    tiers["48x32"]["albedo"] = {
                        "file": "48x32/albedo.raw", "format": "R8G8B8A8_UNORM(37)",
                        "size": [48, 32], "row_order": "top_first", "bytes": len(raw_b), "sha256": hashlib.sha256(raw_b).hexdigest(),
                    }
                (fd / "frame.json").write_text(json.dumps({"name": f"123456ab-{fno}", "job": "123456ab0000", "frame": fno, "segment": "s0", "tiers": tiers}), encoding="utf-8")
                return fd

            f10_raw = _make_raw_frame(td_p / "res_in1", 10, with_albedo=False)
            f11_raw = _make_raw_frame(td_p / "res_in2", 11, with_albedo=True)
            res_out = td_p / "res_out"
            # First run: frame 10 with all 7 missing channels explained -> succeeds
            r1 = subprocess.run(
                [sys.executable, str(HERE / "export_compact.py"), str(f10_raw), "--out", str(res_out),
                 "--missing-channel-reasons", str(seven_p), "--require-missing-channel-reasons", "--workers", "1"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            # Second run (strict resume): frame 11 has albedo, only 6 reasons supplied (no albedo reason) ->
            # MUST fail in preflight BEFORE writing frame 11 to disk!
            r2 = subprocess.run(
                [sys.executable, str(HERE / "export_compact.py"), str(f11_raw), "--out", str(res_out),
                 "--missing-channel-reasons", str(six_p), "--require-missing-channel-reasons", "--workers", "1"],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(r2.returncode, 0)
            self.assertFalse((res_out / "123456ab-11").exists())
            self.assertEqual(len(qa.load_quality_annotations(res_out / "quality_annotations.json")["frames"]), 1)

            # Natural numeric sequence order: 9, 10, 11 (NOT 10, 11, 9!)
            ord_in = td_p / "ord_in"
            for fno in (9, 10, 11):
                _make_raw_frame(ord_in, fno, with_albedo=False)
            ord_out = td_p / "ord_out"
            r_ord = subprocess.run(
                [sys.executable, str(HERE / "export_compact.py"), str(ord_in), "--out", str(ord_out),
                 "--missing-channel-reasons", str(seven_p), "--workers", "1"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_ord.returncode, 0, r_ord.stdout + r_ord.stderr)
            ord_ann = qa.load_quality_annotations(ord_out / "quality_annotations.json")
            self.assertEqual([f["frame"] for f in ord_ann["frames"]], [9, 10, 11])

            # 6. P2-5(b): Ambient manifest.json with non-baseline key stays exit 0 on default audit,
            #    while --require-missing-channel-reasons fails closed!
            ds_nb = td_p / "yh-ambient-nonbase-compact"
            _build_clean_redteam_dataset(ds_nb, n_frames=12, hi_size=(320, 180), seed_offset=3)
            (ds_nb / "manifest.json").write_text(json.dumps({"missing_channels": {"legacy_custom": "old"}}), encoding="utf-8")
            ds_nb_ref = td_p / "yh-ambient-ref-compact"
            _build_clean_redteam_dataset(ds_nb_ref, n_frames=12, hi_size=(320, 180), seed_offset=203, cam_origin=(500.0, 1.5, 500.0))
            cat_nb = td_p / "cat_nb.json"
            aa.build_catalog_index([ds_nb_ref], out_path=cat_nb)
            p_nb_def = subprocess.run(
                [sys.executable, str(HERE / "adversarial_audit.py"), str(ds_nb), "--catalog-index", str(cat_nb)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_nb_def.returncode, 0, p_nb_def.stdout + p_nb_def.stderr)
            p_nb_strict = subprocess.run(
                [sys.executable, str(HERE / "adversarial_audit.py"), str(ds_nb), "--catalog-index", str(cat_nb), "--require-missing-channel-reasons"],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p_nb_strict.returncode, 0)

    def test_r4_manifest_one_to_one_uniqueness_and_repack_legacy_dict_passthrough(self):
        """Verify R4 fixes:
        1) apply_annotations_to_manifest / CLI --merge-manifest --strict-match / repack_compact --quality-annotations
           enforce target-side one-to-one uniqueness (blocking basename collisions j1/0007 vs j2/0007 AND
           derived 8-char job-prefix collisions), while still matching single unique targets cleanly;
        2) repack_compact with zero new switches preserves legacy missing_channels dicts verbatim
           (dynamic_mask, {}, or single key) without exit 1 or expanding to 7 blank keys."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # 1a. CLI --merge-manifest --strict-match with j1/0007 + j2/0007 and single jobless '0007' annotation -> exit 2, unchanged!
            ann_0007 = td_p / "a0007.json"
            qa.write_quality_annotations(ann_0007, {
                "schema": qa.QUALITY_ANNOTATIONS_SCHEMA, "policy": qa.POLICY_ANNOTATE_NO_DROP,
                "dataset_id": "dup-m", "generated_at": "2026-12-29T00:00:00Z",
                "dataset": {
                    "passed": False, "verdict": "FAIL", "failed_gates": ["G-RT9"],
                    "incomplete_gates": [], "pending_vlm_gates": [],
                    "tags": ["wall_clip"], "dataset_level_tags": [],
                    "total_frames": 1, "passed_frames": 0, "flagged_frames": 1, "summary_zh": "不通过",
                },
                "frames": [
                    {"index": 0, "name": "0007", "job": None, "frame": 7, "segment": "s",
                     "pass": False, "flags": ["wall_clip"], "failed_gates": ["G-RT9"], "reason_zh": "G-RT9：穿岩"},
                ],
            })
            m_dup = td_p / "m_dup.json"
            m_dup_orig = json.dumps({
                "schema": "hgamey/dataset-manifest@1",
                "frames": [
                    {"name": "j1/0007", "job": "aaaa11110001", "frame": 7, "tiers": {}},
                    {"name": "j2/0007", "job": "bbbb22220002", "frame": 7, "tiers": {}},
                ],
            }, indent=2)
            m_dup.write_text(m_dup_orig, encoding="utf-8")

            p_strict = subprocess.run(
                [sys.executable, str(HERE / "quality_annotations.py"), "--annotations", str(ann_0007),
                 "--merge-manifest", str(m_dup), "--strict-match"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_strict.returncode, 2, p_strict.stdout + p_strict.stderr)
            self.assertEqual(m_dup.read_text(encoding="utf-8"), m_dup_orig)

            # Permissive merge leaves BOTH colliding rows unmatched (zero duplicate wall_clip tags, explicit clean quality fields!)
            merged_perm, stats_perm = qa.apply_annotations_to_manifest(json.loads(m_dup_orig), qa.load_quality_annotations(ann_0007))
            self.assertEqual(stats_perm["matched_frames"], 0)
            self.assertTrue(merged_perm["frames"][0]["quality_pass"])
            self.assertEqual(merged_perm["frames"][0]["quality_flags"], [])
            self.assertTrue(merged_perm["frames"][1]["quality_pass"])
            self.assertEqual(merged_perm["frames"][1]["quality_flags"], [])

            # Single target j1/0007 matches cleanly!
            merged_one, stats_one = qa.apply_annotations_to_manifest(
                {"schema": "hgamey/dataset-manifest@1", "frames": [{"name": "j1/0007", "job": "aaaa11110001", "frame": 7, "tiers": {}}]},
                qa.load_quality_annotations(ann_0007),
                strict_match=True,
            )
            self.assertEqual(stats_one["matched_frames"], 1)
            self.assertEqual(merged_one["frames"][0]["quality_flags"], ["wall_clip"])

            # 1b. Derived 8-char job-prefix collision (no explicit name, shared prefix 12345678, jobless short annotation '12345678-7')
            ann_short = {
                "schema": qa.QUALITY_ANNOTATIONS_SCHEMA, "policy": qa.POLICY_ANNOTATE_NO_DROP,
                "dataset_id": "short-col", "generated_at": "2026-12-29T00:00:00Z",
                "dataset": {
                    "passed": False, "verdict": "FAIL", "failed_gates": ["G-RT9"],
                    "incomplete_gates": [], "pending_vlm_gates": [],
                    "tags": ["wall_clip"], "dataset_level_tags": [],
                    "total_frames": 1, "passed_frames": 0, "flagged_frames": 1, "summary_zh": "不通过",
                },
                "frames": [
                    {"index": 0, "name": "12345678-7", "job": None, "frame": 7, "segment": "s",
                     "pass": False, "flags": ["wall_clip"], "failed_gates": ["G-RT9"], "reason_zh": "G-RT9：穿岩"},
                ],
            }
            m_derived = {
                "schema": "hgamey/dataset-manifest@1",
                "frames": [
                    {"job": "12345678aaaa", "frame": 7, "tiers": {}},
                    {"job": "12345678bbbb", "frame": 7, "tiers": {}},
                ],
            }
            with self.assertRaises(qa.QualityAnnotationError):
                qa.apply_annotations_to_manifest(m_derived, ann_short, strict_match=True)
            merged_d, stats_d = qa.apply_annotations_to_manifest(m_derived, ann_short, strict_match=False)
            self.assertEqual(stats_d["matched_frames"], 0)
            self.assertTrue(merged_d["frames"][0]["quality_pass"])
            self.assertEqual(merged_d["frames"][0]["quality_flags"], [])
            self.assertTrue(merged_d["frames"][1]["quality_pass"])
            self.assertEqual(merged_d["frames"][1]["quality_flags"], [])

            # 1c. repack_compact --quality-annotations with j1/0007 + j2/0007 does NOT duplicate wall_clip across both jobs!
            src_rp = td_p / "src_rp_r4"
            rgb = np.full((32, 48, 3), 100, dtype=np.uint8)
            rgba = np.concatenate([rgb, np.zeros((32, 48, 1), dtype=np.uint8)], axis=-1)
            nb1, sha1 = _save_png_bytes(src_rp / "aaaa1111-7" / "48x32" / "tonemapped.png", rgba, mode="RGBA")
            nb2, sha2 = _save_png_bytes(src_rp / "bbbb2222-7" / "48x32" / "tonemapped.png", rgba, mode="RGBA")
            m_rp_dup = td_p / "m_rp_dup.json"
            m_rp_dup.write_text(json.dumps({
                "schema": "hgamey/dataset-manifest@1", "dataset": "rp-dup", "version": "v1",
                "channels": {"tonemapped": "PNG 8 位 RGBA"},
                "frames": [
                    {"name": "j1/0007", "job": "aaaa11110001", "frame": 7, "scene": "s", "segment": "b0",
                     "tiers": {"48x32": {"tonemapped": {"path": "archive:frames/aaaa1111-7/48x32/tonemapped.png", "bytes": nb1, "sha256": sha1, "format": "PNG 8 位 RGBA", "size": [48, 32], "row_order": "top_first"}}}},
                    {"name": "j2/0007", "job": "bbbb22220002", "frame": 7, "scene": "s", "segment": "b0",
                     "tiers": {"48x32": {"tonemapped": {"path": "archive:frames/bbbb2222-7/48x32/tonemapped.png", "bytes": nb2, "sha256": sha2, "format": "PNG 8 位 RGBA", "size": [48, 32], "row_order": "top_first"}}}},
                ],
                "size_bytes": nb1 + nb2,
            }), encoding="utf-8")
            # Stage using frame_name convention (repack_compact uses frame_name = job[:8]-frame)
            rp_out_m = td_p / "rp_dup_out.json"
            rep_dup = rc.repack_manifest(
                old_manifest_path=m_rp_dup, src_stage=src_rp, out_dir=td_p / "rp_dup_dir",
                archive_prefix="repack/dup/frames", out_manifest_path=rp_out_m,
                out_readme_path=td_p / "rdup.md", out_report_path=td_p / "repdup.json",
                split_rgba_channels=True, quality_annotations=ann_0007,
            )
            self.assertEqual(rep_dup["annotated_frames"], 0)
            rp_dup_doc = json.loads(rp_out_m.read_text(encoding="utf-8"))
            self.assertTrue(rp_dup_doc["frames"][0]["quality_pass"])
            self.assertEqual(rp_dup_doc["frames"][0]["quality_flags"], [])
            self.assertTrue(rp_dup_doc["frames"][1]["quality_pass"])
            self.assertEqual(rp_dup_doc["frames"][1]["quality_flags"], [])

            # 2. repack_compact with ZERO new switches preserves legacy missing_channels dicts verbatim!
            for tag, legacy_mc in (
                ("dynamic_mask", {"dynamic_mask": "旧版渲染器不输出动态遮罩"}),
                ("empty_dict", {}),
                ("single_ui", {"ui_layer": "本批次未开 ui_layer"}),
            ):
                leg_m = td_p / f"leg_{tag}.json"
                leg_m.write_text(json.dumps({
                    "schema": "hgamey/dataset-manifest@1", "dataset": f"leg-{tag}", "version": "v1",
                    "channels": {"tonemapped": "PNG 8 位 RGBA"},
                    "missing_channels": legacy_mc,
                    "frames": [
                        {"job": "aaaa11110001", "frame": 7, "scene": "s", "segment": "b0",
                         "tiers": {"48x32": {"tonemapped": {"path": "archive:frames/aaaa1111-7/48x32/tonemapped.png", "bytes": nb1, "sha256": sha1, "format": "PNG 8 位 RGBA", "size": [48, 32], "row_order": "top_first"}}}},
                    ],
                    "size_bytes": nb1,
                }, ensure_ascii=False), encoding="utf-8")
                out_leg_m = td_p / f"out_leg_{tag}.json"
                rc.repack_manifest(
                    old_manifest_path=leg_m, src_stage=src_rp, out_dir=td_p / f"out_dir_{tag}",
                    archive_prefix=f"repack/{tag}/frames", out_manifest_path=out_leg_m,
                    out_readme_path=td_p / f"r_{tag}.md", out_report_path=td_p / f"rep_{tag}.json",
                    split_rgba_channels=True,
                )
                out_doc = json.loads(out_leg_m.read_text(encoding="utf-8"))
                self.assertEqual(out_doc["missing_channels"], legacy_mc, tag)

    def test_r5_priority_tiered_exact_match_beats_short_alias_both_orders(self):
        """Verify R5 fix: a weak short-alias row (Target B: name='aaaa1111-7', job=None) NEVER cancels
        a unique exact job:frame match (Target A: name='0007', job='aaaa11110001', frame=7) in either
        order (A+B or B+A) across manifest merge, export reconciliation, and repack_compact;
        strict mode still rejects the unmatched row B (exit 2) before writing."""
        seven_reasons = {
            ch: f"单通道测试集未采集 {ch}"
            for ch in ("lit_hdr", "depth", "motion_vectors", "albedo", "normal", "material", "ui_layer")
        }
        ann_doc = {
            "schema": qa.QUALITY_ANNOTATIONS_SCHEMA,
            "policy": qa.POLICY_ANNOTATE_NO_DROP,
            "dataset_id": "priority-tier",
            "generated_at": "2026-12-29T00:00:00Z",
            "dataset": {
                "passed": False, "verdict": "FAIL", "failed_gates": ["G-RT9"],
                "incomplete_gates": [], "pending_vlm_gates": [],
                "tags": ["wall_clip"], "dataset_level_tags": [],
                "missing_channels": seven_reasons,
                "unexplained_missing_channels": [],
                "total_frames": 1, "passed_frames": 0, "flagged_frames": 1,
                "summary_zh": "不通过（共 1 帧，1 帧带缺陷标签；保留完整连续帧未剔除）：G-RT9 穿岩/贴墙（1 帧）",
            },
            "frames": [
                {
                    "index": 0, "name": "0007", "job": "aaaa11110001", "frame": 7, "segment": "s0",
                    "pass": False, "flags": ["wall_clip"], "failed_gates": ["G-RT9"], "reason_zh": "G-RT9：穿岩/贴墙",
                },
            ],
        }
        tm_tier = {"48x32": {"tonemapped": {"file": "48x32/tonemapped.png"}}}
        row_a = {"name": "0007", "job": "aaaa11110001", "frame": 7, "segment": "s0", "tiers": tm_tier}
        row_b = {"name": "aaaa1111-7", "frame": 7, "segment": "s0", "tiers": tm_tier}

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ann_p = td_p / "ann_r5.json"
            qa.write_quality_annotations(ann_p, ann_doc)

            for order_name, pair in (("A_then_B", [row_a, row_b]), ("B_then_A", [row_b, row_a])):
                # 1. Permissive manifest merge: A keeps wall_clip, B stays unmatched!
                m_doc = {"schema": "hgamey/dataset-manifest@1", "frames": json.loads(json.dumps(pair))}
                merged, stats = qa.apply_annotations_to_manifest(m_doc, ann_doc, strict_match=False)
                self.assertEqual(stats["matched_frames"], 1, order_name)
                self.assertEqual(stats["flagged_frames"], 1, order_name)
                by_nm = {f["name"]: f for f in merged["frames"]}
                self.assertFalse(by_nm["0007"]["quality_pass"], order_name)
                self.assertEqual(by_nm["0007"]["quality_flags"], ["wall_clip"], order_name)
                self.assertTrue(by_nm["aaaa1111-7"]["quality_pass"], order_name)
                self.assertEqual(by_nm["aaaa1111-7"]["quality_flags"], [], order_name)

                # 2. Strict CLI --merge-manifest --strict-match: exits 2 before modifying manifest!
                m_p = td_p / f"m_{order_name}.json"
                orig_txt = json.dumps(m_doc, indent=2)
                m_p.write_text(orig_txt, encoding="utf-8")
                p_st = subprocess.run(
                    [sys.executable, str(HERE / "quality_annotations.py"), "--annotations", str(ann_p),
                     "--merge-manifest", str(m_p), "--strict-match"],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_st.returncode, 2, order_name + ": " + p_st.stdout + p_st.stderr)
                self.assertEqual(m_p.read_text(encoding="utf-8"), orig_txt, order_name)

                # 3. Export reconciliation (permissive): A keeps wall_clip, B stays pass=True; sidecar matches 100%!
                f_items = [(r["name"], json.loads(json.dumps(r))) for r in pair]
                u_metas, rebuilt, r_stats = qa.reconcile_frame_annotations(
                    f_items, ann_doc, dataset_id="r5", missing_channel_reasons=seven_reasons, strict_match=False,
                )
                self.assertEqual(r_stats["matched_frames"], 1, order_name)
                self.assertEqual(r_stats["flagged_frames"], 1, order_name)
                self.assertEqual(rebuilt["dataset"]["flagged_frames"], 1, order_name)
                meta_by_nm = {m["name"]: m for m in u_metas}
                self.assertFalse(meta_by_nm["0007"]["quality_pass"], order_name)
                self.assertEqual(meta_by_nm["0007"]["quality_flags"], ["wall_clip"], order_name)
                self.assertTrue(meta_by_nm["aaaa1111-7"]["quality_pass"], order_name)
                self.assertEqual(meta_by_nm["aaaa1111-7"]["quality_flags"], [], order_name)

    def test_grt5_auto_frame_issues_explicit_quality_fields_and_metadata_disclosure(self):
        """Regression test for G-RT5 per-frame static_or_duplicate auto-tagging, always-explicit
        quality_pass/quality_flags on every frames[] entry (even when flagged_frames == 0), and
        explicit missing_engine_time_frames / missing_camera_pos_frames disclosure."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ds_ref = td_p / "roco-far-ref-grt5-compact"
            _build_clean_redteam_dataset(
                ds_ref, n_frames=12, hi_size=(320, 180), seed_offset=700, cam_origin=(50000.0, 1.5, 50000.0)
            )
            cat_idx = td_p / "catalog.json"
            aa.build_catalog_index([ds_ref], out_path=cat_idx)

            mc_reasons = {
                "lit_hdr": "UE4 Mobile Forward 前向管线无独立 HDR 光照缓冲",
                "motion_vectors": "UE4 Mobile Forward 前向管线未开启速度缓冲",
                "normal": "UE4 Mobile Forward 前向管线无 G-Buffer 法线通道",
                "material": "UE4 Mobile Forward 前向管线无 G-Buffer 材质通道",
                "ui_layer": "本批次未开启独立 ui_layer 开关",
            }
            mc_path = td_p / "mc.json"
            mc_path.write_text(json.dumps(mc_reasons, ensure_ascii=False, indent=2), encoding="utf-8")

            # 1. Build 20-frame continuous dataset with 6 exact stationary pause frames (idx 1, 5, 6, 7, 13, 14 -> 6/19=31.6% > 20%)
            #    plus omitted camera_pos on idx 16, 17 and omitted engine_time_s on idx 18!
            ds_pause = td_p / "roco-mid-pauses-compact"
            saved_tm_hi = {}
            saved_tm_lo = {}
            pause_src = {1: 0, 5: 4, 6: 4, 7: 4, 13: 12, 14: 12}

            def mutate_pauses(state, _fdir):
                idx = state["idx"]
                if idx in pause_src:
                    src_i = pause_src[idx]
                    state["tm_hi"] = saved_tm_hi[src_i].copy()
                    state["tm_lo"] = saved_tm_lo[src_i].copy()
                else:
                    saved_tm_hi[idx] = state["tm_hi"].copy()
                    saved_tm_lo[idx] = state["tm_lo"].copy()

            _build_clean_redteam_dataset(ds_pause, n_frames=20, hi_size=(320, 180), seed_offset=10, mutate_fn=mutate_pauses)
            for omit_cp_idx in (16, 17):
                fj = ds_pause / f"abcd1234-{1000 + omit_cp_idx}" / "frame.json"
                doc = json.loads(fj.read_text(encoding="utf-8"))
                doc.pop("camera_pos", None)
                fj.write_text(json.dumps(doc, indent=2), encoding="utf-8")
            fj18 = ds_pause / "abcd1234-1018" / "frame.json"
            doc18 = json.loads(fj18.read_text(encoding="utf-8"))
            doc18.pop("engine_time_s", None)
            fj18.write_text(json.dumps(doc18, indent=2), encoding="utf-8")

            ann_out = td_p / "pause_ann.json"
            rep_out = td_p / "pause_rep.json"
            p_run = subprocess.run(
                [
                    sys.executable, str(HERE / "adversarial_audit.py"), str(ds_pause),
                    "--catalog-index", str(cat_idx),
                    "--missing-channel-reasons", str(mc_path),
                    "--write-annotations", str(ann_out),
                    "--annotate-only",
                    "--json", str(rep_out),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_run.returncode, 0, p_run.stdout + p_run.stderr)
            rep = json.loads(rep_out.read_text(encoding="utf-8"))
            g5 = rep["gates"]["G-RT5_intradataset_dedup_density"]
            self.assertEqual(g5["status"], "FAIL", g5)
            expected_pause_uids = [f"abcd1234-{1000 + i}" for i in (1, 5, 6, 7, 13, 14)]
            self.assertEqual(g5["near_dup_count"], 6)
            self.assertEqual(g5["near_dup_frames"], expected_pause_uids)
            self.assertEqual(sorted(g5["frame_issues"].keys()), sorted(expected_pause_uids))

            ann = qa.load_quality_annotations(ann_out)
            self.assertEqual(len(ann["frames"]), 20)
            self.assertEqual(ann["dataset"]["missing_camera_pos_frames"], ["abcd1234-1016", "abcd1234-1017"])
            self.assertEqual(ann["dataset"]["missing_engine_time_frames"], ["abcd1234-1018"])
            by_name = {f["name"]: f for f in ann["frames"]}
            for fr in ann["frames"]:
                # Every frame must explicitly carry BOTH pass/flags and quality_pass/quality_flags!
                self.assertIn("quality_pass", fr)
                self.assertIn("quality_flags", fr)
                self.assertEqual(fr["quality_pass"], fr["pass"])
                self.assertEqual(fr["quality_flags"], fr["flags"])
            for uid in expected_pause_uids:
                self.assertFalse(by_name[uid]["pass"], uid)
                self.assertFalse(by_name[uid]["quality_pass"], uid)
                self.assertIn("static_or_duplicate", by_name[uid]["flags"], uid)
                self.assertIn("static_or_duplicate", by_name[uid]["quality_flags"], uid)
                self.assertIn("G-RT5", by_name[uid]["failed_gates"], uid)
            # Moving anchor frames (e.g. idx 0, 4, 12) remain clean!
            for clean_idx in (0, 2, 4, 8, 12, 15):
                uid = f"abcd1234-{1000 + clean_idx}"
                self.assertTrue(by_name[uid]["pass"], uid)
                self.assertTrue(by_name[uid]["quality_pass"], uid)
                self.assertEqual(by_name[uid]["quality_flags"], [], uid)

            # 2. 100% clean dataset (flagged_frames == 0): --write-annotations AND release_manifest.py
            #    (even without --quality-annotations or --keep-excluded-as-tags) MUST still write explicit
            #    quality_pass=True / quality_flags=[] on every frames[] entry!
            ds_clean = td_p / "roco-clean-explicit-compact"
            _build_clean_redteam_dataset(ds_clean, n_frames=12, hi_size=(320, 180), seed_offset=200)
            ann_clean_p = td_p / "clean_ann.json"
            p_cl = subprocess.run(
                [
                    sys.executable, str(HERE / "adversarial_audit.py"), str(ds_clean),
                    "--catalog-index", str(cat_idx),
                    "--missing-channel-reasons", str(mc_path),
                    "--write-annotations", str(ann_clean_p),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_cl.returncode, 0, p_cl.stdout + p_cl.stderr)
            ann_clean = qa.load_quality_annotations(ann_clean_p)
            self.assertTrue(ann_clean["dataset"]["passed"])
            self.assertEqual(ann_clean["dataset"]["flagged_frames"], 0)
            self.assertEqual(ann_clean["dataset"]["missing_engine_time_frames"], [])
            self.assertEqual(ann_clean["dataset"]["missing_camera_pos_frames"], [])
            for fr in ann_clean["frames"]:
                self.assertIs(fr["pass"], True)
                self.assertIs(fr["quality_pass"], True)
                self.assertEqual(fr["flags"], [])
                self.assertEqual(fr["quality_flags"], [])

            # 3. release_manifest.make_manifest path with template missing_channels & flagged_frames == 0 (no --quality-annotations):
            #    verify every manifest frames[] entry still has explicit quality_pass & quality_flags + metadata disclosure!
            from types import SimpleNamespace
            from unittest.mock import patch
            import release_manifest as rm

            jid = "abcd12345678"
            job_dir = td_p / jid
            job_dir.mkdir()
            seven_mc = {
                ch: f"本测试未采集 {ch} 通道"
                for ch in qa.STANDARD_BASELINE_CHANNELS
                if ch != "tonemapped"
            }
            tpl_p = td_p / "tpl.json"
            tpl_p.write_text(json.dumps({
                "dataset": {"name": "roco-explicit-fields-test", "version": "20261229"},
                "labels": {"game_id": "com.tencent.nrc", "device": "TEST"},
                "missing_channels": seven_mc,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            fake_frames = []
            for i in range(4):
                fr_d = {
                    "job": jid,
                    "frame": 100 + i,
                    "scene": "meadow",
                    "qc": {"keep": True, "reasons": []},
                    "tiers": {
                        "48x32": {
                            "tonemapped": {
                                "size": [48, 32],
                                "format": "PNG 8 位 RGB",
                                "bytes": 512,
                                "sha256": f"{i + 1:064x}",
                                "path": f"job:{jid}:f{100 + i}",
                            }
                        }
                    },
                }
                if i != 2:
                    fr_d["engine_time_s"] = 1.0 + i * 0.1
                if i != 3:
                    fr_d["camera_pos"] = [float(i), 2.0, 3.0]
                fake_frames.append(fr_d)

            rel_out = td_p / "rel_out" / "dataset-manifest.json"
            rel_args = SimpleNamespace(
                job=[str(job_dir)], run_ids=None, template=tpl_p, scene=None,
                include_rejected=False, workers=1, keep_composited_ui=False,
                sparse_3d_menu=False, exclude=None, dedupe=0.0, out=rel_out,
                render_description=None,
            )
            with patch.object(rm, "capture", return_value=(fake_frames, [], None, None, "com.tencent.nrc")):
                rm.make_manifest(rel_args)
            rel_doc = json.loads(rel_out.read_text(encoding="utf-8"))
            self.assertEqual(rel_doc["quality_annotations"]["flagged_frames"], 0)
            self.assertEqual(len(rel_doc["frames"]), 4)
            for fr in rel_doc["frames"]:
                self.assertIn("quality_pass", fr)
                self.assertIn("quality_flags", fr)
                self.assertIs(fr["quality_pass"], True)
                self.assertEqual(fr["quality_flags"], [])
            self.assertEqual(rel_doc["quality_annotations"]["missing_engine_time_frames"], ["abcd1234-102"])
            self.assertEqual(rel_doc["quality_annotations"]["missing_camera_pos_frames"], ["abcd1234-103"])

            # 4. Contradictory quality_pass / quality_flags / pass+flags in annotations JSON MUST be rejected fail-closed!
            bad_ann = json.loads(ann_clean_p.read_text(encoding="utf-8"))
            bad_ann["frames"][0]["quality_pass"] = False
            with self.assertRaises(qa.QualityAnnotationError):
                qa.validate_quality_annotations(bad_ann)
            bad_ann2 = json.loads(ann_clean_p.read_text(encoding="utf-8"))
            bad_ann2["frames"][0]["quality_flags"] = ["wall_clip"]
            with self.assertRaises(qa.QualityAnnotationError):
                qa.validate_quality_annotations(bad_ann2)
            # Even when pass == quality_pass == True AND flags == quality_flags == ["wall_clip"], reject contradiction!
            bad_ann3 = json.loads(ann_clean_p.read_text(encoding="utf-8"))
            bad_ann3["frames"][0]["pass"] = True
            bad_ann3["frames"][0]["quality_pass"] = True
            bad_ann3["frames"][0]["flags"] = ["wall_clip"]
            bad_ann3["frames"][0]["quality_flags"] = ["wall_clip"]
            with self.assertRaises(qa.QualityAnnotationError):
                qa.validate_quality_annotations(bad_ann3)
            # Legacy v1 annotation (without quality_pass/quality_flags aliases) with pass=True & non-empty flags -> reject!
            bad_legacy = json.loads(ann_clean_p.read_text(encoding="utf-8"))
            for fr in bad_legacy["frames"]:
                fr.pop("quality_pass", None)
                fr.pop("quality_flags", None)
            # Clean legacy without aliases MUST still pass validation
            qa.validate_quality_annotations(bad_legacy)
            bad_legacy["frames"][0]["flags"] = ["wall_clip"]
            with self.assertRaises(qa.QualityAnnotationError):
                qa.validate_quality_annotations(bad_legacy)

    def test_grt5_segment_isolated_sliding_window_orphan_segments_and_bigint_metadata(self):
        """Regression tests for R2 findings:
        (1) Two clean 6-frame segments whose boundary pairs are repeats ([0,24,48,72,96,96] + [120,120,144,168,192,216])
            MUST NOT stitch a fake cross-segment low_motion_window (both same-job multi-segment and multi-job
            duplicate frame numbers), and --write-annotations produces 0 false static_or_duplicate tags;
        (2) 8 identical single-frame segments MUST have intra_segment_pairs=0 and max_consecutive_low_mae_run=0
            (no fallback cross-segment frozen_frame_run), while cross-time clustering still flags duplicates;
        (3) Huge integer 10**309 in engine_time_s / camera_pos[2] MUST NOT raise OverflowError in
            evaluate_metadata_completeness or build_quality_annotations (disclosed as missing metadata instead)."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # (1a) Two 6-frame segments in the same job: seg-a [0,24,48,72,96,96], seg-b [120,120,144,168,192,216]
            luma_seq = [0, 24, 48, 72, 96, 96, 120, 120, 144, 168, 192, 216]
            ds_two_seg = td_p / "roco-two-seg-window-compact"
            for i, val in enumerate(luma_seq):
                seg = "burst-01" if i < 6 else "burst-02"
                fdir = ds_two_seg / f"abcd1234-{1000 + i}"
                arr = np.full((90, 160, 3), val, dtype=np.uint8)
                nb, sha = _save_png_bytes(fdir / "160x90" / "tonemapped.png", arr, mode="RGB")
                (fdir / "frame.json").write_text(json.dumps({
                    "job": "abcd12345678",
                    "frame": 1000 + i,
                    "segment": seg,
                    "engine_time_s": 1.0 + i * 0.1,
                    "camera_pos": [float(i), 1.5, 2.0],
                    "tiers": {"160x90": {"tonemapped": {"file": "160x90/tonemapped.png", "size": [160, 90], "bytes": nb, "sha256": sha}}},
                }), encoding="utf-8")

            frames_two = da.discover_frames([ds_two_seg], [])
            g5_two = aa.evaluate_grt5_intradataset_dedup(frames_two, dataset_role="training")
            self.assertEqual(g5_two["status"], "PASS", g5_two)
            self.assertEqual(g5_two["intra_segment_pairs"], 10)
            self.assertEqual(g5_two["near_dup_count"], 2)
            self.assertNotIn("frame_issues", g5_two)

            # End-to-end --annotate-only --write-annotations: 0 static_or_duplicate tags on 1005 / 1007!
            ann_two = td_p / "two_seg_ann.json"
            p_two = subprocess.run(
                [sys.executable, str(HERE / "adversarial_audit.py"), str(ds_two_seg), "--annotate-only", "--write-annotations", str(ann_two)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_two.returncode, 0, p_two.stdout + p_two.stderr)
            ann_two_doc = qa.load_quality_annotations(ann_two)
            static_flagged = [f["name"] for f in ann_two_doc["frames"] if "static_or_duplicate" in f["flags"]]
            self.assertEqual(static_flagged, [], ann_two_doc["frames"])

            # (1b) Same pattern across two distinct jobs sharing duplicate frame numbers 0..5 -> still PASS!
            ds_two_job = td_p / "roco-two-job-dupnum-compact"
            for i, val in enumerate(luma_seq):
                job_id = "aaaa11110001" if i < 6 else "bbbb22220002"
                fnum = i if i < 6 else (i - 6)
                fdir = ds_two_job / f"{job_id[:8]}-{fnum}"
                arr = np.full((90, 160, 3), val, dtype=np.uint8)
                nb, sha = _save_png_bytes(fdir / "160x90" / "tonemapped.png", arr, mode="RGB")
                (fdir / "frame.json").write_text(json.dumps({
                    "job": job_id,
                    "frame": fnum,
                    "segment": "burst-01",
                    "tiers": {"160x90": {"tonemapped": {"file": "160x90/tonemapped.png", "size": [160, 90], "bytes": nb, "sha256": sha}}},
                }), encoding="utf-8")
            g5_two_job = aa.evaluate_grt5_intradataset_dedup(da.discover_frames([ds_two_job], []), dataset_role="training")
            self.assertEqual(g5_two_job["status"], "PASS", g5_two_job)
            self.assertEqual(g5_two_job["intra_segment_pairs"], 10)

            # (2) 8 identical single-frame segments -> intra_segment_pairs=0, max_consecutive_low_mae_run=0,
            #     NO frozen_frame_run / excessive_near_duplicates, caught cleanly by excessive_cross_time_duplicates!
            ds_orphans = td_p / "roco-8-single-segs-compact"
            for i in range(8):
                fdir = ds_orphans / f"abcd1234-{2000 + i}"
                arr = np.full((90, 160, 3), 80, dtype=np.uint8)
                nb, sha = _save_png_bytes(fdir / "160x90" / "tonemapped.png", arr, mode="RGB")
                (fdir / "frame.json").write_text(json.dumps({
                    "job": "abcd12345678",
                    "frame": 2000 + i,
                    "segment": f"solo-{i}",
                    "tiers": {"160x90": {"tonemapped": {"file": "160x90/tonemapped.png", "size": [160, 90], "bytes": nb, "sha256": sha}}},
                }), encoding="utf-8")
            g5_orph = aa.evaluate_grt5_intradataset_dedup(da.discover_frames([ds_orphans], []), dataset_role="training")
            self.assertEqual(g5_orph["status"], "FAIL", g5_orph)
            self.assertEqual(g5_orph["intra_segment_pairs"], 0)
            self.assertEqual(g5_orph["max_consecutive_low_mae_run"], 0)
            self.assertEqual(g5_orph["near_dup_frames"], [])
            kinds_orph = {v["kind"] for v in g5_orph["violations"]}
            self.assertNotIn("frozen_frame_run", kinds_orph)
            self.assertNotIn("excessive_near_duplicates", kinds_orph)
            self.assertIn("excessive_cross_time_duplicates", kinds_orph)
            self.assertEqual(len(g5_orph["frame_issues"]), 7)

            # (3) Huge JSON integer 10**309 in engine_time_s / camera_pos[2] MUST NOT crash with OverflowError!
            huge_int = 10 ** 309
            big_frames = [
                {
                    "name": "abcd1234-0", "job": "abcd12345678", "frame": 0, "segment": "s0",
                    "meta": {"job": "abcd12345678", "frame": 0, "engine_time_s": huge_int, "camera_pos": [1.0, 2.0, 3.0], "tiers": {"160x90": {"tonemapped": {}}}},
                },
                {
                    "name": "abcd1234-1", "job": "abcd12345678", "frame": 1, "segment": "s0",
                    "meta": {"job": "abcd12345678", "frame": 1, "engine_time_s": 1.0, "camera_pos": [1.0, 2.0, huge_int], "tiers": {"160x90": {"tonemapped": {}}}},
                },
                {
                    "name": "abcd1234-2", "job": "abcd12345678", "frame": 2, "segment": "s0",
                    "meta": {"job": "abcd12345678", "frame": 2, "engine_time_s": 1.1, "camera_pos": [1.5, 2.0, 3.0], "tiers": {"160x90": {"tonemapped": {}}}},
                },
            ]
            meta_cov = qa.evaluate_metadata_completeness(big_frames)
            self.assertEqual(meta_cov["missing_engine_time_frames"], ["abcd1234-0"])
            self.assertEqual(meta_cov["missing_camera_pos_frames"], ["abcd1234-1"])
            ann_big = qa.build_quality_annotations({}, big_frames, dataset_id="bigint-test", verdict="PASS")
            self.assertEqual(ann_big["dataset"]["missing_engine_time_frames"], ["abcd1234-0"])
            self.assertEqual(ann_big["dataset"]["missing_camera_pos_frames"], ["abcd1234-1"])
            # G-RT10 also handles 10**309 cleanly as invalid_engine_time_s (no OverflowError!)
            g10_big = aa.evaluate_grt10_segment_time_integrity(big_frames, dataset_id="bigint-test", dataset_role="training")
            self.assertEqual(g10_big["status"], "FAIL")
            self.assertIn("invalid_engine_time_s", {v["kind"] for v in g10_big["violations"]})

            # (4) 100%-static sample dataset MUST tag ALL duplicate follower frames 1001..1007 regardless of segment partitioning!
            expected_static_followers = [f"abcd1234-{1000 + i}" for i in range(1, 8)]
            for seg_label, seg_pattern in (
                ("all_same", list("AAAAAAAA")),
                ("all_solo", list("ABCDEFGH")),
                ("mixed_head_pair", list("AABCDEFG")),
                ("mixed_pairs", list("AABBCCDD")),
            ):
                ds_samp = td_p / f"roco-sample-static-{seg_label}-compact"
                for i, seg_ch in enumerate(seg_pattern):
                    fdir = ds_samp / f"abcd1234-{1000 + i}"
                    arr = np.full((90, 160, 3), 90, dtype=np.uint8)
                    nb, sha = _save_png_bytes(fdir / "160x90" / "tonemapped.png", arr, mode="RGB")
                    (fdir / "frame.json").write_text(json.dumps({
                        "job": "abcd12345678",
                        "frame": 1000 + i,
                        "segment": f"seg-{seg_ch}",
                        "tiers": {"160x90": {"tonemapped": {"file": "160x90/tonemapped.png", "size": [160, 90], "bytes": nb, "sha256": sha}}},
                    }), encoding="utf-8")
                ann_samp_p = td_p / f"ann_samp_{seg_label}.json"
                p_samp = subprocess.run(
                    [
                        sys.executable, str(HERE / "adversarial_audit.py"), str(ds_samp),
                        "--dataset-role", "sample",
                        "--annotate-only", "--write-annotations", str(ann_samp_p),
                    ],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_samp.returncode, 0, f"{seg_label}: {p_samp.stdout + p_samp.stderr}")
                ann_samp = qa.load_quality_annotations(ann_samp_p)
                flagged_static = [f["name"] for f in ann_samp["frames"] if "static_or_duplicate" in f["flags"]]
                self.assertEqual(flagged_static, expected_static_followers, f"{seg_label}: {flagged_static}")
                # First anchor frame stays unflagged for static_or_duplicate
                self.assertNotIn("static_or_duplicate", ann_samp["frames"][0]["flags"], seg_label)

            # (5) release_manifest.capture_frame handles huge integer 10**309 without OverflowError
            import release_manifest as rm
            raw_root = td_p / "abcd12345678"
            raw_dir = raw_root / "gi_replay_big"
            raw_dir.mkdir(parents=True)
            raw_file = raw_dir / "f0000000001_replay_t_a1_4x4.raw"
            raw_file.write_bytes(bytes(4 * 4 * 4))
            replay_p = raw_dir / "f0000000001.replay.json"
            replay_doc = {
                "frame": 1,
                "fence_ok": True,
                "engine_time_s": huge_int,
                "camera_pos": [0, 0, huge_int],
                "files": [raw_file.name],
            }
            replay_p.write_text(json.dumps(replay_doc), encoding="utf-8")
            cap_frame, _cap_rec = rm.capture_frame(
                raw_root, replay_p, replay_doc, {}, ("tonemapped",), [4],
                False, False, "s0", {}, None, job_id="abcd12345678",
            )
            self.assertIsNotNone(cap_frame)
            self.assertNotIn("engine_time_s", cap_frame)
            self.assertNotIn("camera_pos", cap_frame)

    def test_grt1_dynamic_mask_all_zero_severe_dropout_empty_scene_and_annotations(self):
        """Regression tests for G-RT1 dynamic_mask all-zero & severe-dropout gate:
        (1) All-zero frames (0.000%) & severe relative+absolute dropout (<10% of median & <0.2%, e.g. 0.0725% vs 4.7%)
            FAIL G-RT1 and automatically write per-frame 'dynamic_mask_dropout' tags via --write-annotations;
        (2) Legitimate empty / low-dynamic scenes (median < 0.3%) PASS without false positives;
        (3) Exact rational boundaries (exact 10% of median 14/10000 vs 14/1000, exact 0.2% = 2/1000, 16-bit I;16 val=1)
            have zero IEEE-754 ULP drift;
        (4) Single-tier corruption, stereo right_dynamic_mask, .tar archives, >10 bad frames (untruncated),
            and multi-batch duplicate basenames are all accurately attributed."""
        import tarfile

        def _make_dm_dataset(root: Path, mask_specs, *, mode="L", add_right=False, right_specs=None, single_tier_corrupt=None):
            """mask_specs: list of (frame_idx, nonzero_pixels_100x100) for 100x100 (10,000 px) masks."""
            root.mkdir(parents=True, exist_ok=True)
            for idx, (fnum, nz_px) in enumerate(mask_specs):
                fdir = root / f"abcd1234-{fnum}"
                # Crisp moving RGB tonemapped
                tm = np.full((100, 100, 3), 40 + (idx * 17) % 180, dtype=np.uint8)
                tm[:40, :40, 0] = 200
                tm_b, tm_sha = _save_png_bytes(fdir / "100x100" / "tonemapped.png", tm, mode="RGB")

                # Build mask with exact nz_px nonzero pixels
                if mode == "I;16":
                    dm_arr = np.zeros((100, 100), dtype=np.uint16)
                    if nz_px > 0:
                        dm_arr.reshape(-1)[:nz_px] = 1
                    p_dm = fdir / "100x100" / "dynamic_mask.png"
                    p_dm.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(dm_arr).save(p_dm, format="PNG")
                    dm_bytes = p_dm.read_bytes()
                    dm_b, dm_sha = len(dm_bytes), hashlib.sha256(dm_bytes).hexdigest()
                else:
                    dm_arr = np.zeros((100, 100), dtype=np.uint8)
                    if nz_px > 0:
                        dm_arr.reshape(-1)[:nz_px] = 12
                    dm_b, dm_sha = _save_png_bytes(fdir / "100x100" / "dynamic_mask.png", dm_arr, mode="L")

                tiers = {
                    "100x100": {
                        "tonemapped": {"file": "100x100/tonemapped.png", "size": [100, 100], "bytes": tm_b, "sha256": tm_sha},
                        "dynamic_mask": {"file": "100x100/dynamic_mask.png", "size": [100, 100], "bytes": dm_b, "sha256": dm_sha},
                    }
                }
                if add_right and right_specs is not None:
                    r_nz = right_specs[idx]
                    r_arr = np.zeros((100, 100), dtype=np.uint8)
                    if r_nz > 0:
                        r_arr.reshape(-1)[:r_nz] = 12
                    rb, rsha = _save_png_bytes(fdir / "100x100" / "right_dynamic_mask.png", r_arr, mode="L")
                    tiers["100x100"]["right_dynamic_mask"] = {
                        "file": "100x100/right_dynamic_mask.png", "size": [100, 100], "bytes": rb, "sha256": rsha,
                    }
                if single_tier_corrupt is not None:
                    tm2 = tm[::2, ::2].copy()
                    t2b, t2sha = _save_png_bytes(fdir / "50x50" / "tonemapped.png", tm2, mode="RGB")
                    dm2 = np.zeros((50, 50), dtype=np.uint8)
                    if idx != single_tier_corrupt:
                        dm2.reshape(-1)[:120] = 12  # 4.8%
                    d2b, d2sha = _save_png_bytes(fdir / "50x50" / "dynamic_mask.png", dm2, mode="L")
                    tiers["50x50"] = {
                        "tonemapped": {"file": "50x50/tonemapped.png", "size": [50, 50], "bytes": t2b, "sha256": t2sha},
                        "dynamic_mask": {"file": "50x50/dynamic_mask.png", "size": [50, 50], "bytes": d2b, "sha256": d2sha},
                    }
                (fdir / "frame.json").write_text(json.dumps({
                    "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                    "engine_time_s": 1.0 + idx * 0.1, "camera_pos": [float(idx), 1.5, 2.0],
                    "tiers": tiers,
                }), encoding="utf-8")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # 1. All-zero (3 frames: 1004..1006) + severe dropout (1 frame: 1003 at 7px/10000 = 0.07% vs 4.7% median)
            specs_drop = [(1000 + i, 470) for i in range(12)]
            specs_drop[3] = (1003, 7)    # 0.07% < 0.47% AND < 0.20% -> severe dropout!
            specs_drop[4] = (1004, 0)    # 0.00% -> all zero!
            specs_drop[5] = (1005, 0)
            specs_drop[6] = (1006, 0)
            ds_drop = td_p / "roco-dm-drop-compact"
            _make_dm_dataset(ds_drop, specs_drop)

            frames_drop = da.discover_frames([ds_drop], [])
            g1_drop = aa.evaluate_grt1_png_alpha(frames_drop)
            self.assertEqual(g1_drop["status"], "FAIL", g1_drop)
            self.assertEqual(g1_drop["dynamic_mask_checked"], 12)
            self.assertEqual(g1_drop["frame_issues"], {
                "abcd1234-1003": ["dynamic_mask_severe_dropout"],
                "abcd1234-1004": ["dynamic_mask_all_zero"],
                "abcd1234-1005": ["dynamic_mask_all_zero"],
                "abcd1234-1006": ["dynamic_mask_all_zero"],
            })

            # End-to-end CLI --annotate-only --write-annotations flags exact 4 frames as dynamic_mask_dropout!
            ann_drop_p = td_p / "dm_drop_ann.json"
            p_dm = subprocess.run(
                [sys.executable, str(HERE / "adversarial_audit.py"), str(ds_drop), "--annotate-only", "--write-annotations", str(ann_drop_p)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_dm.returncode, 0, p_dm.stdout + p_dm.stderr)
            ann_drop = qa.load_quality_annotations(ann_drop_p)
            dm_flagged = [f["name"] for f in ann_drop["frames"] if "dynamic_mask_dropout" in f["flags"]]
            self.assertEqual(dm_flagged, ["abcd1234-1003", "abcd1234-1004", "abcd1234-1005", "abcd1234-1006"])
            self.assertIn("动态掩码通道", ann_drop["dataset"]["summary_zh"])

            # Verify identical detection inside a .tar archive!
            tar_drop = td_p / "roco-dm-drop-compact.tar"
            with tarfile.open(tar_drop, "w") as tf:
                for fp in sorted(ds_drop.rglob("*")):
                    if fp.is_file():
                        tf.add(fp, arcname=str(fp.relative_to(ds_drop)))
            g1_tar = aa.evaluate_grt1_png_alpha(da.discover_frames([tar_drop], []))
            self.assertEqual(g1_tar["status"], "FAIL", g1_tar)
            self.assertEqual(g1_tar["frame_issues"], g1_drop["frame_issues"])

            # 2. Legitimate empty / low-dynamic scenes (median < 0.3%) -> PASS (0 false positives!)
            ds_empty_all = td_p / "roco-dm-empty-all-compact"
            _make_dm_dataset(ds_empty_all, [(1000 + i, 0) for i in range(10)])
            g1_ea = aa.evaluate_grt1_png_alpha(da.discover_frames([ds_empty_all], []))
            self.assertEqual(g1_ea["status"], "PASS", g1_ea)

            # Sparse sample (7/12 zero, 5/12 at 2.1% -> median=0.0% < 0.3%) -> PASS!
            specs_sparse = [(1000 + i, 0 if i < 7 else 210) for i in range(12)]
            ds_sparse = td_p / "roco-dm-sparse-compact"
            _make_dm_dataset(ds_sparse, specs_sparse)
            g1_sp = aa.evaluate_grt1_png_alpha(da.discover_frames([ds_sparse], []))
            self.assertEqual(g1_sp["status"], "PASS", g1_sp)

            # Median just below 0.3% (29/10000 = 0.29%) with one 0 frame -> PASS!
            specs_sub = [(1000 + i, 0 if i == 0 else 29) for i in range(9)]
            ds_sub = td_p / "roco-dm-sub03-compact"
            _make_dm_dataset(ds_sub, specs_sub)
            self.assertEqual(aa.evaluate_grt1_png_alpha(da.discover_frames([ds_sub], []))["status"], "PASS")

            # 3. Exact rational boundaries (zero IEEE-754 drift!):
            #    (a) median = 140/10000 (1.4% >= 0.3%), frame 0 = 14/10000 (EXACTLY 10% of median, < 0.2%) -> MUST PASS!
            #        (In float64, 0.10 * 0.014 = 0.0014000000000000002 > 0.0014 would falsely fail!)
            specs_exact_10 = [(1000 + i, 14 if i == 0 else 140) for i in range(7)]
            ds_e10 = td_p / "roco-dm-exact10-compact"
            _make_dm_dataset(ds_e10, specs_exact_10)
            self.assertEqual(aa.evaluate_grt1_png_alpha(da.discover_frames([ds_e10], []))["status"], "PASS")
            #    (b) frame 0 = 13/10000 (strictly < 10% of 140/10000 AND < 20/10000) -> MUST FAIL!
            specs_lt10 = [(1000 + i, 13 if i == 0 else 140) for i in range(7)]
            ds_lt10 = td_p / "roco-dm-lt10-compact"
            _make_dm_dataset(ds_lt10, specs_lt10)
            g1_lt10 = aa.evaluate_grt1_png_alpha(da.discover_frames([ds_lt10], []))
            self.assertEqual(g1_lt10["status"], "FAIL", g1_lt10)
            self.assertEqual(g1_lt10["frame_issues"], {"abcd1234-1000": ["dynamic_mask_severe_dropout"]})
            #    (c) median = 500/10000 (5.0%), frame 0 = 20/10000 (EXACTLY 0.20%, NOT < 0.20%) -> MUST PASS!
            specs_exact_02 = [(1000 + i, 20 if i == 0 else 500) for i in range(7)]
            ds_e02 = td_p / "roco-dm-exact02-compact"
            _make_dm_dataset(ds_e02, specs_exact_02)
            self.assertEqual(aa.evaluate_grt1_png_alpha(da.discover_frames([ds_e02], []))["status"], "PASS")
            #    (d) 16-bit I;16 mask with instance ID=1 (470 px) MUST NOT be downshifted to 0 -> PASS!
            ds_i16 = td_p / "roco-dm-i16-compact"
            _make_dm_dataset(ds_i16, [(1000 + i, 470) for i in range(6)], mode="I;16")
            self.assertEqual(aa.evaluate_grt1_png_alpha(da.discover_frames([ds_i16], []))["status"], "PASS")

            # 4. Single-tier-only dropout (50x50 drops to 0 on idx=2 while 100x100 is fine) + stereo right_dynamic_mask dropout!
            ds_tier = td_p / "roco-dm-tier-only-compact"
            _make_dm_dataset(ds_tier, [(1000 + i, 470) for i in range(6)], single_tier_corrupt=2)
            g1_tier = aa.evaluate_grt1_png_alpha(da.discover_frames([ds_tier], []))
            self.assertEqual(g1_tier["status"], "FAIL", g1_tier)
            self.assertEqual(g1_tier["frame_issues"], {"abcd1234-1002": ["dynamic_mask_all_zero"]})

            ds_stereo_dm = td_p / "roco-dm-stereo-compact"
            _make_dm_dataset(
                ds_stereo_dm,
                [(1000 + i, 470) for i in range(6)],
                add_right=True,
                right_specs=[470, 470, 470, 0, 470, 470],
            )
            g1_st = aa.evaluate_grt1_png_alpha(da.discover_frames([ds_stereo_dm], []))
            self.assertEqual(g1_st["status"], "FAIL", g1_st)
            self.assertEqual(g1_st["frame_issues"], {"abcd1234-1003": ["dynamic_mask_all_zero"]})

            # 5. >10 dropout frames (12 zero out of 30 -> median=4.7%) MUST ALL be in frame_issues (untruncated!)
            specs_many = [(1000 + i, 0 if i < 12 else 470) for i in range(30)]
            ds_many = td_p / "roco-dm-many-compact"
            _make_dm_dataset(ds_many, specs_many)
            g1_many = aa.evaluate_grt1_png_alpha(da.discover_frames([ds_many], []))
            self.assertEqual(g1_many["status"], "FAIL", g1_many)
            self.assertEqual(len(g1_many["frame_issues"]), 12)
            self.assertEqual(sorted(g1_many["frame_issues"].keys()), [f"abcd1234-{1000 + i}" for i in range(12)])

            # 6. Exact 0.30% baseline activation (30/10000 == 0.003) MUST catch a 0-pixel frame
            specs_at03 = [(1000 + i, 0 if i == 0 else 30) for i in range(9)]
            ds_at03 = td_p / "roco-dm-at03-compact"
            _make_dm_dataset(ds_at03, specs_at03)
            g1_at03 = aa.evaluate_grt1_png_alpha(da.discover_frames([ds_at03], []))
            self.assertEqual(g1_at03["status"], "FAIL", g1_at03)
            self.assertEqual(g1_at03["frame_issues"], {"abcd1234-1000": ["dynamic_mask_all_zero"]})

            # 7. Palette (mode="P", no tRNS) all-black mask using non-zero palette index 1 -> (0,0,0)
            #    MUST still be caught as dynamic_mask_all_zero (not fooled by non-zero palette indices!)
            ds_pal = td_p / "roco-dm-palette-compact"
            _make_dm_dataset(ds_pal, [(1000 + i, 470) for i in range(6)])
            p_pal = ds_pal / "abcd1234-1002" / "100x100" / "dynamic_mask.png"
            pal_img = Image.fromarray(np.ones((100, 100), dtype=np.uint8), mode="P")
            # Palette index 0 = white, index 1 = pure black (0,0,0)
            pal = [255, 255, 255, 0, 0, 0] + [0, 0, 0] * 254
            pal_img.putpalette(pal)
            pal_img.save(p_pal, format="PNG")
            g1_pal = aa.evaluate_grt1_png_alpha(da.discover_frames([ds_pal], []))
            self.assertEqual(g1_pal["status"], "FAIL", g1_pal)
            self.assertEqual(g1_pal["frame_issues"], {"abcd1234-1002": ["dynamic_mask_all_zero"]})

    def test_grt1_dynamic_mask_archive_tier_nested_case_and_16bit_parity(self):
        """Regression suite covering duplicate-copy baseline dilution, nested-dir tier inference,
        nested frame.json ownership, case-insensitive .PNG discovery, and lossless 16-bit PNGs
        across dir / .tar / .tar.gz inputs.
        """
        import io
        import shutil
        import struct
        import tarfile
        import zlib

        def _png_chunk(ctype: bytes, data: bytes) -> bytes:
            crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

        def _encode_png_16bit(u16_hwc: np.ndarray, color_type: int, *, filter_type: int = 0, interlace: int = 0, trns: bytes = None) -> bytes:
            h, w, spp = u16_hwc.shape
            bpp = spp * 2
            ihdr = struct.pack(">IIBBBBB", w, h, 16, color_type, 0, 0, interlace)

            def _filter_block(sub_hwc: np.ndarray) -> bytes:
                sh, sw, _ = sub_hwc.shape
                be = np.ascontiguousarray(sub_hwc, dtype=">u2").view(np.uint8).reshape(sh, sw * bpp)
                out = bytearray()
                for y in range(sh):
                    row = be[y]
                    prev = be[y - 1] if y > 0 else np.zeros_like(row)
                    out.append(filter_type)
                    if filter_type == 0:
                        out.extend(row.tobytes())
                    elif filter_type == 1:
                        left = np.concatenate([np.zeros(bpp, dtype=np.uint8), row[:-bpp]])
                        out.extend(((row.astype(np.int32) - left.astype(np.int32)) & 0xFF).astype(np.uint8).tobytes())
                    elif filter_type == 2:
                        out.extend(((row.astype(np.int32) - prev.astype(np.int32)) & 0xFF).astype(np.uint8).tobytes())
                    elif filter_type == 3:
                        left = np.concatenate([np.zeros(bpp, dtype=np.uint8), row[:-bpp]])
                        pred = ((left.astype(np.int32) + prev.astype(np.int32)) >> 1)
                        out.extend(((row.astype(np.int32) - pred) & 0xFF).astype(np.uint8).tobytes())
                    elif filter_type == 4:
                        for i in range(sw * bpp):
                            a = int(row[i - bpp]) if i >= bpp else 0
                            b = int(prev[i])
                            c = int(prev[i - bpp]) if i >= bpp else 0
                            p = a + b - c
                            pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                            pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                            out.append((int(row[i]) - pr) & 0xFF)
                    else:
                        raise ValueError(filter_type)
                return bytes(out)

            if interlace == 0:
                payload = _filter_block(u16_hwc)
            else:
                parts = []
                for x0, y0, dx, dy in aa._ADAM7_PASSES:
                    sub = u16_hwc[y0::dy, x0::dx, :]
                    if sub.shape[0] > 0 and sub.shape[1] > 0:
                        parts.append(_filter_block(sub))
                payload = b"".join(parts)

            chunks = [b"\x89PNG\r\n\x1a\n", _png_chunk(b"IHDR", ihdr)]
            if trns is not None:
                chunks.append(_png_chunk(b"tRNS", trns))
            chunks.append(_png_chunk(b"IDAT", zlib.compress(payload)))
            chunks.append(_png_chunk(b"IEND", b""))
            return b"".join(chunks)

        def _pack_variants(src_dir: Path, stem: Path):
            tar_p = stem.with_suffix(".tar")
            tgz_p = stem.with_suffix(".tar.gz")
            with tarfile.open(tar_p, "w") as tf:
                for fp in sorted(src_dir.rglob("*")):
                    if fp.is_file():
                        tf.add(fp, arcname=fp.relative_to(src_dir).as_posix())
            with tarfile.open(tgz_p, "w:gz") as tf:
                for fp in sorted(src_dir.rglob("*")):
                    if fp.is_file():
                        tf.add(fp, arcname=fp.relative_to(src_dir).as_posix())
            return [("dir", src_dir), ("tar", tar_p), ("tar.gz", tgz_p)]

        def _run_g1_all_formats(src_dir: Path, stem: Path):
            out = {}
            for kind, path in _pack_variants(src_dir, stem):
                tmp_dirs = []
                try:
                    frames = da.discover_frames([path], tmp_dirs)
                    out[kind] = aa.evaluate_grt1_png_alpha(frames)
                finally:
                    for td_tmp in tmp_dirs:
                        shutil.rmtree(td_tmp, ignore_errors=True)
            return out

        def _write_basic_frame(fdir: Path, *, job: str, fnum: int, tier_rel_dir: str, tier_key: str, dm_bytes: bytes, dm_filename: str = "dynamic_mask.png", list_dm: bool = True, dm_ch_name: str = "dynamic_mask"):
            tm = np.full((80, 160, 3), 90 + (fnum * 7) % 120, dtype=np.uint8)
            tm[:30, :30, 0] = 210
            tm_rel = f"{tier_rel_dir}/tonemapped.png"
            tm_b, tm_sha = _save_png_bytes(fdir / tm_rel, tm, mode="RGB")
            dm_rel = f"{tier_rel_dir}/{dm_filename}"
            (fdir / dm_rel).parent.mkdir(parents=True, exist_ok=True)
            (fdir / dm_rel).write_bytes(dm_bytes)
            tier_map = {
                "tonemapped": {"file": tm_rel, "size": [160, 80], "bytes": tm_b, "sha256": tm_sha},
            }
            if list_dm:
                tier_map[dm_ch_name] = {
                    "file": dm_rel, "size": [160, 80], "bytes": len(dm_bytes),
                    "sha256": hashlib.sha256(dm_bytes).hexdigest(),
                }
            (fdir / "frame.json").write_text(json.dumps({
                "job": job, "frame": fnum, "segment": "burst-01",
                "engine_time_s": 1.0 + (fnum - 1000) * 0.1,
                "camera_pos": [float(fnum - 1000), 1.5, 2.0],
                "tiers": {tier_key: tier_map},
            }), encoding="utf-8")

        def _mask_u8_bytes(nz_px: int) -> bytes:
            arr = np.zeros((80, 160), dtype=np.uint8)
            if nz_px > 0:
                arr.reshape(-1)[:nz_px] = 12
            buf = io.BytesIO()
            Image.fromarray(arr, mode="L").save(buf, format="PNG")
            return buf.getvalue()

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            healthy_dm = _mask_u8_bytes(640)  # 640 / 12800 = 5.0%
            zero_dm = _mask_u8_bytes(0)

            # 1. Extra unlisted zero copy per frame MUST NOT dilute the listed 5% median baseline!
            ds_dup = td_p / "ds_dup_copy"
            for i in range(12):
                fnum = 1000 + i
                fdir = ds_dup / f"abcd1234-{fnum}"
                _write_basic_frame(
                    fdir, job="abcd12345678", fnum=fnum, tier_rel_dir="160x80", tier_key="160x80",
                    dm_bytes=zero_dm if i == 1 else healthy_dm, list_dm=True,
                )
                extra_p = fdir / "160x80" / "old" / "dynamic_mask.png"
                extra_p.parent.mkdir(parents=True, exist_ok=True)
                extra_p.write_bytes(zero_dm)
            res_dup = _run_g1_all_formats(ds_dup, td_p / "pack_dup")
            for kind, g1 in res_dup.items():
                self.assertEqual(g1["status"], "FAIL", (kind, g1))
                self.assertAlmostEqual(g1["dynamic_mask_baselines"]["dynamic_mask@160x80"], 0.05, places=6)
                self.assertIn("abcd1234-1001", g1["frame_issues"], (kind, g1))
                self.assertEqual(g1["frame_issues"]["abcd1234-1001"], ["dynamic_mask_all_zero"])

            # 2. Nested tier path (tiers/160x80/) with unlisted dynamic_mask on frame 1001 MUST merge into tier 160x80!
            ds_nested_tier = td_p / "ds_nested_tier"
            for i in range(12):
                fnum = 1000 + i
                fdir = ds_nested_tier / f"abcd1234-{fnum}"
                _write_basic_frame(
                    fdir, job="abcd12345678", fnum=fnum, tier_rel_dir="tiers/160x80", tier_key="160x80",
                    dm_bytes=zero_dm if i == 1 else healthy_dm, list_dm=(i != 1),
                )
            res_nt = _run_g1_all_formats(ds_nested_tier, td_p / "pack_nt")
            for kind, g1 in res_nt.items():
                self.assertEqual(g1["status"], "FAIL", (kind, g1))
                self.assertEqual(list(g1["dynamic_mask_baselines"].keys()), ["dynamic_mask@160x80"], (kind, g1))
                self.assertAlmostEqual(g1["dynamic_mask_baselines"]["dynamic_mask@160x80"], 0.05, places=6)
                self.assertEqual(g1["frame_issues"], {"abcd1234-1001": ["dynamic_mask_all_zero"]}, (kind, g1))

            # 3. Nested <n>/frame.json (parent job) + <n>/version/frame.json (child job):
            #    child's dynamic_mask MUST NEVER bleed into parent job in dir / tar / tar.gz!
            ds_nested_job = td_p / "ds_nested_job"
            for i in range(3):
                fnum = 1000 + i
                pdir = ds_nested_job / str(fnum)
                cdir = pdir / "version"
                tm_p = np.full((80, 160, 3), 100 + i * 20, dtype=np.uint8)
                tmb, tmsha = _save_png_bytes(pdir / "160x80" / "tonemapped.png", tm_p, mode="RGB")
                (pdir / "frame.json").write_text(json.dumps({
                    "job": "parent000001", "frame": fnum, "segment": "seg-p",
                    "tiers": {"160x80": {"tonemapped": {"file": "160x80/tonemapped.png", "size": [160, 80], "bytes": tmb, "sha256": tmsha}}},
                }), encoding="utf-8")
                _write_basic_frame(
                    cdir, job="child0000002", fnum=fnum, tier_rel_dir="160x80", tier_key="160x80",
                    dm_bytes=zero_dm if i == 1 else healthy_dm, list_dm=True,
                )
            res_nj = _run_g1_all_formats(ds_nested_job, td_p / "pack_nj")
            for kind, g1 in res_nj.items():
                self.assertEqual(g1["status"], "FAIL", (kind, g1))
                self.assertEqual(g1["dynamic_mask_checked"], 3, (kind, g1))
                self.assertEqual(len(g1["frame_issues"]), 1, (kind, g1))
                sole_uid = next(iter(g1["frame_issues"].keys()))
                self.assertIn("child0000002", sole_uid, (kind, g1))
                self.assertNotIn("parent000001", sole_uid, (kind, g1))

            # 4. Case-insensitive unlisted .PNG extension (dynamic_mask.PNG + RIGHT_DYNAMIC_MASK.Png) across dir/tar/tar.gz
            ds_case = td_p / "ds_case_png"
            for i in range(6):
                fnum = 1000 + i
                fdir = ds_case / f"abcd1234-{fnum}"
                _write_basic_frame(
                    fdir, job="abcd12345678", fnum=fnum, tier_rel_dir="160x80", tier_key="160x80",
                    dm_bytes=zero_dm if i == 1 else healthy_dm,
                    dm_filename="dynamic_mask.PNG" if i == 1 else "dynamic_mask.png",
                    list_dm=(i != 1),
                )
                # Also add right_dynamic_mask with frame 2 unlisted uppercase RIGHT_DYNAMIC_MASK.Png = 0
                rdm_name = "RIGHT_DYNAMIC_MASK.Png" if i == 2 else "right_dynamic_mask.png"
                rdm_bytes = zero_dm if i == 2 else healthy_dm
                (fdir / "160x80" / rdm_name).write_bytes(rdm_bytes)
                if i != 2:
                    fj = json.loads((fdir / "frame.json").read_text(encoding="utf-8"))
                    fj["tiers"]["160x80"]["right_dynamic_mask"] = {
                        "file": f"160x80/{rdm_name}", "size": [160, 80],
                        "bytes": len(rdm_bytes), "sha256": hashlib.sha256(rdm_bytes).hexdigest(),
                    }
                    (fdir / "frame.json").write_text(json.dumps(fj), encoding="utf-8")
            res_case = _run_g1_all_formats(ds_case, td_p / "pack_case")
            for kind, g1 in res_case.items():
                self.assertEqual(g1["status"], "FAIL", (kind, g1))
                self.assertEqual(g1["dynamic_mask_checked"], 12, (kind, g1))
                self.assertEqual(g1["frame_issues"], {
                    "abcd1234-1001": ["dynamic_mask_all_zero"],
                    "abcd1234-1002": ["dynamic_mask_all_zero"],
                }, (kind, g1))

            # 5. 16-bit RGB (color_type=2) with low-bit value (1, 0, 0) MUST NOT truncate to 0!
            #    Verify across all 5 PNG filter types (0..4) + Adam7 interlaced + RGBA16/LA16/Gray16+tRNS.
            rgb16_low = np.zeros((80, 160, 3), dtype=np.uint16)
            rgb16_low.reshape(-1, 3)[:640, 0] = 1  # (1, 0, 0) in 16-bit -> 0 in 8-bit!
            rgb16_zero = np.zeros((80, 160, 3), dtype=np.uint16)
            ds_rgb16 = td_p / "ds_rgb16"
            for i in range(6):
                fnum = 1000 + i
                fdir = ds_rgb16 / f"abcd1234-{fnum}"
                if i == 1:
                    dm_b16 = _encode_png_16bit(rgb16_zero, color_type=2, filter_type=0)
                else:
                    # Cycle through PNG filters 0, 1, 2, 3, 4 and Adam7 interlace on i==5
                    dm_b16 = _encode_png_16bit(
                        rgb16_low, color_type=2, filter_type=(i % 5), interlace=(1 if i == 5 else 0),
                    )
                _write_basic_frame(
                    fdir, job="abcd12345678", fnum=fnum, tier_rel_dir="160x80", tier_key="160x80",
                    dm_bytes=dm_b16, list_dm=True,
                )
            res_rgb16 = _run_g1_all_formats(ds_rgb16, td_p / "pack_rgb16")
            for kind, g1 in res_rgb16.items():
                self.assertEqual(g1["status"], "FAIL", (kind, g1))
                self.assertAlmostEqual(g1["dynamic_mask_baselines"]["dynamic_mask@160x80"], 0.05, places=6)
                self.assertEqual(g1["frame_issues"], {"abcd1234-1001": ["dynamic_mask_all_zero"]}, (kind, g1))

            # All-healthy 16-bit RGB (1,0,0) dataset MUST PASS (no false all-zero!)
            ds_rgb16_ok = td_p / "ds_rgb16_ok"
            for i in range(6):
                fnum = 1000 + i
                fdir = ds_rgb16_ok / f"abcd1234-{fnum}"
                dm_b16 = _encode_png_16bit(rgb16_low, color_type=2, filter_type=(i % 5), interlace=(1 if i == 5 else 0))
                _write_basic_frame(
                    fdir, job="abcd12345678", fnum=fnum, tier_rel_dir="160x80", tier_key="160x80",
                    dm_bytes=dm_b16, list_dm=True,
                )
            self.assertEqual(aa.evaluate_grt1_png_alpha(da.discover_frames([ds_rgb16_ok], []))["status"], "PASS")

            # Verify direct 16-bit decoder on RGBA16, LA16, RGB16+tRNS, and Gray16+tRNS
            rgba16 = np.zeros((16, 16, 4), dtype=np.uint16)
            rgba16[0, :10, 0] = 1
            rgba16[0, :10, 3] = 65535  # opaque low-bit (1,0,0,65535) -> nonzero
            rgba16[1, :10, 0] = 65535
            rgba16[1, :10, 3] = 0      # transparent -> 0 over black
            nz_rgba16 = aa._dynamic_mask_nonzero_mask_16bit(_encode_png_16bit(rgba16, color_type=6, filter_type=4))
            self.assertEqual(int(nz_rgba16.sum()), 10)

            la16 = np.zeros((16, 16, 2), dtype=np.uint16)
            la16[0, :7, 0] = 1
            la16[0, :7, 1] = 65535
            la16[1, :7, 0] = 65535
            la16[1, :7, 1] = 0
            nz_la16 = aa._dynamic_mask_nonzero_mask_16bit(_encode_png_16bit(la16, color_type=4, filter_type=3, interlace=1))
            self.assertEqual(int(nz_la16.sum()), 7)

            rgb16_tr = np.zeros((16, 16, 3), dtype=np.uint16)
            rgb16_tr[0, :5, 0] = 1
            rgb16_tr[1, :5, 0] = 2  # matches tRNS key (2,0,0) -> transparent -> 0
            nz_tr = aa._dynamic_mask_nonzero_mask_16bit(
                _encode_png_16bit(rgb16_tr, color_type=2, filter_type=1, trns=struct.pack(">HHH", 2, 0, 0))
            )
            self.assertEqual(int(nz_tr.sum()), 5)

            # 6. Higher-tier unlisted mask MUST NOT be hijacked by a lower-tier ancestor directory:
            #    80x40 files in tiers/, 160x80 visual in tiers/160x80/visual/, 160x80 mask in tiers/160x80/dynamic_mask.png;
            #    remove ONLY frame 1001's 160x80 mask manifest entry -> MUST still resolve to 160x80 (dir/tar/tar.gz)!
            ds_anc = td_p / "ds_ancestor_hijack"
            lo_dm = np.zeros((40, 80), dtype=np.uint8)
            lo_dm.reshape(-1)[:160] = 12  # 5.0%
            buf_lo = io.BytesIO()
            Image.fromarray(lo_dm, mode="L").save(buf_lo, format="PNG")
            lo_dm_bytes = buf_lo.getvalue()
            for i in range(12):
                fnum = 1000 + i
                fdir = ds_anc / f"abcd1234-{fnum}"
                tm_lo = np.full((40, 80, 3), 80 + i * 5, dtype=np.uint8)
                tm_hi = np.full((80, 160, 3), 80 + i * 5, dtype=np.uint8)
                tl_b, tl_sha = _save_png_bytes(fdir / "tiers" / "tonemapped.png", tm_lo, mode="RGB")
                (fdir / "tiers" / "dynamic_mask.png").write_bytes(lo_dm_bytes)
                th_b, th_sha = _save_png_bytes(fdir / "tiers" / "160x80" / "visual" / "tonemapped.png", tm_hi, mode="RGB")
                hi_bytes = zero_dm if i == 1 else healthy_dm
                (fdir / "tiers" / "160x80" / "dynamic_mask.png").write_bytes(hi_bytes)
                tiers_doc = {
                    "80x40": {
                        "tonemapped": {"file": "tiers/tonemapped.png", "size": [80, 40], "bytes": tl_b, "sha256": tl_sha},
                        "dynamic_mask": {"file": "tiers/dynamic_mask.png", "size": [80, 40], "bytes": len(lo_dm_bytes), "sha256": hashlib.sha256(lo_dm_bytes).hexdigest()},
                    },
                    "160x80": {
                        "tonemapped": {"file": "tiers/160x80/visual/tonemapped.png", "size": [160, 80], "bytes": th_b, "sha256": th_sha},
                    },
                }
                if i != 1:
                    tiers_doc["160x80"]["dynamic_mask"] = {
                        "file": "tiers/160x80/dynamic_mask.png", "size": [160, 80],
                        "bytes": len(hi_bytes), "sha256": hashlib.sha256(hi_bytes).hexdigest(),
                    }
                (fdir / "frame.json").write_text(json.dumps({
                    "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                    "engine_time_s": 1.0 + i * 0.1, "camera_pos": [float(i), 1.5, 2.0],
                    "tiers": tiers_doc,
                }), encoding="utf-8")
            res_anc = _run_g1_all_formats(ds_anc, td_p / "pack_anc")
            for kind, g1 in res_anc.items():
                self.assertEqual(g1["status"], "FAIL", (kind, g1))
                self.assertAlmostEqual(g1["dynamic_mask_baselines"]["dynamic_mask@160x80"], 0.05, places=6)
                self.assertAlmostEqual(g1["dynamic_mask_baselines"]["dynamic_mask@80x40"], 0.05, places=6)
                self.assertEqual(g1["frame_issues"], {"abcd1234-1001": ["dynamic_mask_all_zero"]}, (kind, g1))

            # Explicit tier/size conflict (80x40 mask dropped unlisted inside 160x80/ dir) -> fail-closed ambiguous_tier!
            ds_conf = td_p / "ds_tier_conflict"
            for i in range(6):
                fnum = 1000 + i
                fdir = ds_conf / f"abcd1234-{fnum}"
                tm_lo = np.full((40, 80, 3), 85 + i * 5, dtype=np.uint8)
                tm_hi = np.full((80, 160, 3), 85 + i * 5, dtype=np.uint8)
                tl_b, tl_sha = _save_png_bytes(fdir / "80x40" / "tonemapped.png", tm_lo, mode="RGB")
                th_b, th_sha = _save_png_bytes(fdir / "160x80" / "tonemapped.png", tm_hi, mode="RGB")
                tiers_doc = {
                    "80x40": {"tonemapped": {"file": "80x40/tonemapped.png", "size": [80, 40], "bytes": tl_b, "sha256": tl_sha}},
                    "160x80": {"tonemapped": {"file": "160x80/tonemapped.png", "size": [160, 80], "bytes": th_b, "sha256": th_sha}},
                }
                if i == 1:
                    (fdir / "160x80" / "dynamic_mask.png").write_bytes(lo_dm_bytes)  # 80x40 image inside 160x80 dir!
                else:
                    (fdir / "160x80" / "dynamic_mask.png").write_bytes(healthy_dm)
                    tiers_doc["160x80"]["dynamic_mask"] = {
                        "file": "160x80/dynamic_mask.png", "size": [160, 80],
                        "bytes": len(healthy_dm), "sha256": hashlib.sha256(healthy_dm).hexdigest(),
                    }
                (fdir / "frame.json").write_text(json.dumps({
                    "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                    "tiers": tiers_doc,
                }), encoding="utf-8")
            g1_conf = aa.evaluate_grt1_png_alpha(da.discover_frames([ds_conf], []))
            self.assertEqual(g1_conf["status"], "FAIL", g1_conf)
            self.assertIn("dynamic_mask_ambiguous_tier", g1_conf["frame_issues"].get("abcd1234-1001", []))

            # 7. 16-bit PNG chunk CRC mismatch on frame 1001 MUST fail-closed (dir/tar/tar.gz)!
            valid_rgb16 = _encode_png_16bit(rgb16_low, color_type=2, filter_type=0)
            # Flip 1 bit in IDAT CRC (4 bytes immediately preceding the final 12-byte IEND chunk)
            bad_crc_ba = bytearray(valid_rgb16)
            bad_crc_ba[-13] ^= 0x01
            bad_crc_rgb16 = bytes(bad_crc_ba)
            ds_crc = td_p / "ds_rgb16_bad_crc"
            for i in range(6):
                fnum = 1000 + i
                fdir = ds_crc / f"abcd1234-{fnum}"
                _write_basic_frame(
                    fdir, job="abcd12345678", fnum=fnum, tier_rel_dir="160x80", tier_key="160x80",
                    dm_bytes=bad_crc_rgb16 if i == 1 else valid_rgb16, list_dm=True,
                )
            res_crc = _run_g1_all_formats(ds_crc, td_p / "pack_crc")
            for kind, g1 in res_crc.items():
                self.assertEqual(g1["status"], "FAIL", (kind, g1))
                self.assertEqual(g1["frame_issues"], {"abcd1234-1001": ["dynamic_mask_unreadable_16bit"]}, (kind, g1))

            # 8. Bounded 16-bit PNG decompression & budget checks (extra byte, trailing zlib stream, Adam7 extra, budget cap)
            def _make_raw_rgb16_with_payload(w, h, idat_bytes, *, interlace=0):
                ihdr = struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, interlace)
                return b"".join([
                    b"\x89PNG\r\n\x1a\n",
                    _png_chunk(b"IHDR", ihdr),
                    _png_chunk(b"IDAT", idat_bytes),
                    _png_chunk(b"IEND", b""),
                ])

            exp_8x8 = aa._expected_png_16bit_decomp_len(8, 8, 3, 0)
            # (a) +1 extra decompressed byte -> rejected
            extra_png = _make_raw_rgb16_with_payload(8, 8, zlib.compress(bytes(exp_8x8 + 1)))
            with self.assertRaises(ValueError):
                aa._decode_png_16bit_exact(extra_png)
            # (b) trailing concatenated zlib stream -> rejected (unused_data)
            trailing_png = _make_raw_rgb16_with_payload(8, 8, zlib.compress(bytes(exp_8x8)) + zlib.compress(b"junk"))
            with self.assertRaises(ValueError):
                aa._decode_png_16bit_exact(trailing_png)
            # (c) Adam7 +1 extra byte -> rejected before full allocation
            exp_adam7 = aa._expected_png_16bit_decomp_len(9, 7, 3, 1)
            extra_adam7 = _make_raw_rgb16_with_payload(9, 7, zlib.compress(bytes(exp_adam7 + 1)), interlace=1)
            with self.assertRaises(ValueError):
                aa._decode_png_16bit_exact(extra_adam7)
            # (d) decoded byte budget cap -> rejected before decompression
            valid_8x8 = _make_raw_rgb16_with_payload(8, 8, zlib.compress(bytes(exp_8x8)))
            with self.assertRaises(ValueError):
                aa._decode_png_16bit_exact(valid_8x8, max_decode_bytes=exp_8x8 - 1)

            # 9. Truncated IDAT & 1-byte-short scanline MUST NOT crash --annotate-only --write-annotations (dir/tar/tar.gz)!
            trunc_idat = valid_rgb16[:-20]
            exp_160x80 = aa._expected_png_16bit_decomp_len(160, 80, 3, 0)
            short_scan = _make_raw_rgb16_with_payload(160, 80, zlib.compress(bytes(exp_160x80 - 1)))
            for case_label, bad_bytes in (("trunc_idat", trunc_idat), ("short_scanline", short_scan)):
                ds_bad = td_p / f"ds_{case_label}"
                for i in range(6):
                    fnum = 1000 + i
                    fdir = ds_bad / f"abcd1234-{fnum}"
                    _write_basic_frame(
                        fdir, job="abcd12345678", fnum=fnum, tier_rel_dir="160x80", tier_key="160x80",
                        dm_bytes=bad_bytes if i == 1 else valid_rgb16, list_dm=True,
                    )
                for kind, path in _pack_variants(ds_bad, td_p / f"pack_{case_label}"):
                    ann_out = td_p / f"ann_{case_label}_{kind.replace('.', '_')}.json"
                    rep_out = td_p / f"rep_{case_label}_{kind.replace('.', '_')}.json"
                    p_ann = subprocess.run(
                        [
                            sys.executable, str(HERE / "adversarial_audit.py"), str(path),
                            "--annotate-only", "--write-annotations", str(ann_out), "--json", str(rep_out),
                        ],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(p_ann.returncode, 0, (case_label, kind, p_ann.stdout, p_ann.stderr))
                    self.assertTrue(ann_out.is_file() and rep_out.is_file(), (case_label, kind))
                    rep_doc = json.loads(rep_out.read_text(encoding="utf-8"))
                    self.assertEqual(rep_doc["gates"]["G-RT1_png_alpha_blackblock"]["status"], "FAIL")
                    ann_doc = qa.load_quality_annotations(ann_out)
                    dm_bad_frames = [f["name"] for f in ann_doc["frames"] if "dynamic_mask_dropout" in f["flags"]]
                    self.assertEqual(dm_bad_frames, ["abcd1234-1001"], (case_label, kind, dm_bad_frames))

                    # Strict mode (without --annotate-only) MUST exit 1 and STILL write report/annotations!
                    ann_strict = td_p / f"ann_strict_{case_label}_{kind.replace('.', '_')}.json"
                    p_strict = subprocess.run(
                        [
                            sys.executable, str(HERE / "adversarial_audit.py"), str(path),
                            "--write-annotations", str(ann_strict),
                        ],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(p_strict.returncode, 1, (case_label, kind, p_strict.stdout, p_strict.stderr))
                    self.assertTrue(ann_strict.is_file(), (case_label, kind))

            # 10. Conflicting dynamic_mask records MUST NEVER pollute any tier's authoritative baseline (dir/tar/tar.gz):
            #     (a) Forward: 1000..1002 listed 160x80 = 640/0/640 (5% baseline -> 1001 all-zero) +
            #         1003..1004 unlisted 80x40 all-zero inside 160x80/ -> MUST flag 1001 AND 1003..1004!
            lo_zero_dm = np.zeros((40, 80), dtype=np.uint8)
            buf_lo_z = io.BytesIO()
            Image.fromarray(lo_zero_dm, mode="L").save(buf_lo_z, format="PNG")
            lo_zero_bytes = buf_lo_z.getvalue()

            ds_conf_fwd = td_p / "ds_conf_fwd"
            for i in range(5):
                fnum = 1000 + i
                fdir = ds_conf_fwd / f"abcd1234-{fnum}"
                tm_lo = np.full((40, 80, 3), 85 + i * 5, dtype=np.uint8)
                tm_hi = np.full((80, 160, 3), 85 + i * 5, dtype=np.uint8)
                tl_b, tl_sha = _save_png_bytes(fdir / "80x40" / "tonemapped.png", tm_lo, mode="RGB")
                th_b, th_sha = _save_png_bytes(fdir / "160x80" / "tonemapped.png", tm_hi, mode="RGB")
                tiers_doc = {
                    "80x40": {"tonemapped": {"file": "80x40/tonemapped.png", "size": [80, 40], "bytes": tl_b, "sha256": tl_sha}},
                    "160x80": {"tonemapped": {"file": "160x80/tonemapped.png", "size": [160, 80], "bytes": th_b, "sha256": th_sha}},
                }
                if i < 3:
                    dmb = zero_dm if i == 1 else healthy_dm
                    (fdir / "160x80" / "dynamic_mask.png").write_bytes(dmb)
                    tiers_doc["160x80"]["dynamic_mask"] = {
                        "file": "160x80/dynamic_mask.png", "size": [160, 80],
                        "bytes": len(dmb), "sha256": hashlib.sha256(dmb).hexdigest(),
                    }
                else:
                    # Conflicting 80x40 all-zero mask dropped unlisted inside 160x80/
                    (fdir / "160x80" / "dynamic_mask.png").write_bytes(lo_zero_bytes)
                (fdir / "frame.json").write_text(json.dumps({
                    "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                    "tiers": tiers_doc,
                }), encoding="utf-8")
            res_cf = _run_g1_all_formats(ds_conf_fwd, td_p / "pack_conf_fwd")
            for kind, g1 in res_cf.items():
                self.assertEqual(g1["status"], "FAIL", (kind, g1))
                self.assertAlmostEqual(g1["dynamic_mask_baselines"]["dynamic_mask@160x80"], 0.05, places=6)
                self.assertEqual(g1["frame_issues"], {
                    "abcd1234-1001": ["dynamic_mask_all_zero"],
                    "abcd1234-1003": ["dynamic_mask_ambiguous_tier"],
                    "abcd1234-1004": ["dynamic_mask_ambiguous_tier"],
                }, (kind, g1))

            #     (b) Reverse: 1000..1002 listed 160x80 static all-zero (0/0/0) +
            #         1003..1006 unlisted 80x40 5% masks inside 160x80/ -> 1000..1002 MUST NOT be falsely flagged!
            ds_conf_rev = td_p / "ds_conf_rev"
            for i in range(7):
                fnum = 1000 + i
                fdir = ds_conf_rev / f"abcd1234-{fnum}"
                tm_lo = np.full((40, 80, 3), 85 + i * 5, dtype=np.uint8)
                tm_hi = np.full((80, 160, 3), 85 + i * 5, dtype=np.uint8)
                tl_b, tl_sha = _save_png_bytes(fdir / "80x40" / "tonemapped.png", tm_lo, mode="RGB")
                th_b, th_sha = _save_png_bytes(fdir / "160x80" / "tonemapped.png", tm_hi, mode="RGB")
                tiers_doc = {
                    "80x40": {"tonemapped": {"file": "80x40/tonemapped.png", "size": [80, 40], "bytes": tl_b, "sha256": tl_sha}},
                    "160x80": {"tonemapped": {"file": "160x80/tonemapped.png", "size": [160, 80], "bytes": th_b, "sha256": th_sha}},
                }
                if i < 3:
                    (fdir / "160x80" / "dynamic_mask.png").write_bytes(zero_dm)
                    tiers_doc["160x80"]["dynamic_mask"] = {
                        "file": "160x80/dynamic_mask.png", "size": [160, 80],
                        "bytes": len(zero_dm), "sha256": hashlib.sha256(zero_dm).hexdigest(),
                    }
                else:
                    (fdir / "160x80" / "dynamic_mask.png").write_bytes(lo_dm_bytes)
                (fdir / "frame.json").write_text(json.dumps({
                    "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                    "tiers": tiers_doc,
                }), encoding="utf-8")
            res_cr = _run_g1_all_formats(ds_conf_rev, td_p / "pack_conf_rev")
            for kind, g1 in res_cr.items():
                self.assertEqual(g1["status"], "FAIL", (kind, g1))
                self.assertAlmostEqual(g1["dynamic_mask_baselines"]["dynamic_mask@160x80"], 0.0, places=6)
                self.assertEqual(g1["frame_issues"], {
                    f"abcd1234-{1000 + k}": ["dynamic_mask_ambiguous_tier"] for k in range(3, 7)
                }, (kind, g1))

            # 11. Non-mask unlisted ui_layer.png under hi/overlays/ shrunk to 80x40 MUST stay bound to hi/
            #     and trigger ui_layer_size_mismatch (NEVER reassigned to 80x40 by own size!) across dir/tar/tar.gz.
            ui_hi = np.zeros((80, 160, 4), dtype=np.uint8)
            ui_hi[:12, :30] = [255, 255, 255, 255]  # small opaque HUD (<15%), >85% transparent
            ui_lo = np.zeros((40, 80, 4), dtype=np.uint8)
            ui_lo[:6, :15] = [255, 255, 255, 255]
            ds_ui = td_p / "ds_ui_size_reg"
            for i in range(6):
                fnum = 1000 + i
                fdir = ds_ui / f"abcd1234-{fnum}"
                tm_lo = np.full((40, 80, 3), 90 + i * 5, dtype=np.uint8)
                tm_hi = np.full((80, 160, 3), 90 + i * 5, dtype=np.uint8)
                tl_b, tl_sha = _save_png_bytes(fdir / "80x40" / "tonemapped.png", tm_lo, mode="RGB")
                th_b, th_sha = _save_png_bytes(fdir / "hi" / "tonemapped.png", tm_hi, mode="RGB")
                tiers_doc = {
                    "80x40": {"tonemapped": {"file": "80x40/tonemapped.png", "size": [80, 40], "bytes": tl_b, "sha256": tl_sha}},
                    "160x80": {"tonemapped": {"file": "hi/tonemapped.png", "size": [160, 80], "bytes": th_b, "sha256": th_sha}},
                }
                if i == 1:
                    # Unlisted 80x40 ui_layer inside hi/overlays/ -> MUST still check against 160x80 -> ui_layer_size_mismatch!
                    _save_png_bytes(fdir / "hi" / "overlays" / "ui_layer.png", ui_lo, mode="RGBA")
                else:
                    ub, usha = _save_png_bytes(fdir / "hi" / "ui_layer.png", ui_hi, mode="RGBA")
                    tiers_doc["160x80"]["ui_layer"] = {
                        "file": "hi/ui_layer.png", "size": [160, 80], "bytes": ub, "sha256": usha,
                    }
                (fdir / "frame.json").write_text(json.dumps({
                    "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                    "tiers": tiers_doc,
                }), encoding="utf-8")
            res_ui = _run_g1_all_formats(ds_ui, td_p / "pack_ui")
            for kind, g1 in res_ui.items():
                self.assertEqual(g1["status"], "FAIL", (kind, g1))
                self.assertEqual(g1["frame_issues"], {"abcd1234-1001": ["ui_layer_size_mismatch"]}, (kind, g1))

            # 12. Unlisted 64x32 mask (matching NO declared tier size!) inside 160x80/ MUST fail-closed (dir/tar/tar.gz)
            dm_64 = np.zeros((32, 64), dtype=np.uint8)
            dm_64.reshape(-1)[:100] = 12
            buf_64 = io.BytesIO()
            Image.fromarray(dm_64, mode="L").save(buf_64, format="PNG")
            dm_64_bytes = buf_64.getvalue()
            ds_64 = td_p / "ds_64x32_conflict"
            for i in range(6):
                fnum = 1000 + i
                fdir = ds_64 / f"abcd1234-{fnum}"
                tm_lo = np.full((40, 80, 3), 85 + i * 5, dtype=np.uint8)
                tm_hi = np.full((80, 160, 3), 85 + i * 5, dtype=np.uint8)
                tl_b, tl_sha = _save_png_bytes(fdir / "80x40" / "tonemapped.png", tm_lo, mode="RGB")
                th_b, th_sha = _save_png_bytes(fdir / "160x80" / "tonemapped.png", tm_hi, mode="RGB")
                tiers_doc = {
                    "80x40": {"tonemapped": {"file": "80x40/tonemapped.png", "size": [80, 40], "bytes": tl_b, "sha256": tl_sha}},
                    "160x80": {"tonemapped": {"file": "160x80/tonemapped.png", "size": [160, 80], "bytes": th_b, "sha256": th_sha}},
                }
                if i == 1:
                    (fdir / "160x80" / "dynamic_mask.png").write_bytes(dm_64_bytes)
                else:
                    (fdir / "160x80" / "dynamic_mask.png").write_bytes(healthy_dm)
                    tiers_doc["160x80"]["dynamic_mask"] = {
                        "file": "160x80/dynamic_mask.png", "size": [160, 80],
                        "bytes": len(healthy_dm), "sha256": hashlib.sha256(healthy_dm).hexdigest(),
                    }
                (fdir / "frame.json").write_text(json.dumps({
                    "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                    "tiers": tiers_doc,
                }), encoding="utf-8")
            res_64 = _run_g1_all_formats(ds_64, td_p / "pack_64")
            for kind, g1 in res_64.items():
                self.assertEqual(g1["status"], "FAIL", (kind, g1))
                self.assertEqual(g1["frame_issues"], {"abcd1234-1001": ["dynamic_mask_ambiguous_tier"]}, (kind, g1))

            # 13. Shared IHDR pixel budget pre-check MUST reject 9x7 RGB16 (63 px > MAX_IMAGE_PIXELS=62)
            #     BEFORE Pillow ever decodes pixels (both non-interlaced and Adam7)!
            rgb16_9x7 = np.zeros((7, 9, 3), dtype=np.uint16)
            rgb16_9x7[0, :4, 0] = 1
            for ilace in (0, 1):
                ds_bud = td_p / f"ds_budget_ilace_{ilace}"
                dm_over = _encode_png_16bit(rgb16_9x7, color_type=2, filter_type=0, interlace=ilace)
                fdir = ds_bud / "abcd1234-1000"
                tm_small = np.full((6, 8, 3), 120, dtype=np.uint8)  # 48 px <= 62
                ts_b, ts_sha = _save_png_bytes(fdir / "8x6" / "tonemapped.png", tm_small, mode="RGB")
                (fdir / "9x7").mkdir(parents=True, exist_ok=True)
                (fdir / "9x7" / "dynamic_mask.png").write_bytes(dm_over)
                (fdir / "frame.json").write_text(json.dumps({
                    "job": "abcd12345678", "frame": 1000, "segment": "burst-01",
                    "tiers": {
                        "8x6": {
                            "tonemapped": {"file": "8x6/tonemapped.png", "size": [8, 6], "bytes": ts_b, "sha256": ts_sha},
                        },
                        "9x7": {
                            "dynamic_mask": {"file": "9x7/dynamic_mask.png", "size": [9, 7], "bytes": len(dm_over), "sha256": hashlib.sha256(dm_over).hexdigest()},
                        },
                    },
                }), encoding="utf-8")

                orig_limit = Image.MAX_IMAGE_PIXELS
                orig_decode = aa._decode_png_pil
                decoded_sizes = []

                def _spy_decode(raw_b):
                    info = aa._png_ihdr_info(raw_b)
                    if info is not None:
                        decoded_sizes.append((info[0], info[1]))
                    return orig_decode(raw_b)

                try:
                    Image.MAX_IMAGE_PIXELS = 62
                    aa._decode_png_pil = _spy_decode
                    g1_b = aa.evaluate_grt1_png_alpha(da.discover_frames([ds_bud], []))
                finally:
                    Image.MAX_IMAGE_PIXELS = orig_limit
                    aa._decode_png_pil = orig_decode

                self.assertEqual(g1_b["status"], "FAIL", (ilace, g1_b))
                self.assertEqual(g1_b["frame_issues"], {"abcd1234-1000": ["dynamic_mask_unreadable_16bit"]}, (ilace, g1_b))
                self.assertEqual(g1_b["dynamic_mask_checked"], 1, (ilace, g1_b))
                self.assertNotIn((9, 7), decoded_sizes, (ilace, decoded_sizes))
                self.assertIn((8, 6), decoded_sizes, (ilace, decoded_sizes))

            # 14. Unrecognized 64x32 unlisted mask placed at frame root, masks/, or 64x32/ (no dir match!)
            #     MUST STILL fail-closed as dynamic_mask_ambiguous_tier and NEVER create a clean baseline (dir/tar/tar.gz)!
            for loc_label, rel_dm in (("root", "dynamic_mask.png"), ("masks", "masks/dynamic_mask.png"), ("64x32", "64x32/dynamic_mask.png")):
                ds_u64 = td_p / f"ds_u64_{loc_label}"
                for i in range(6):
                    fnum = 1000 + i
                    fdir = ds_u64 / f"abcd1234-{fnum}"
                    tm_lo = np.full((40, 80, 3), 85 + i * 5, dtype=np.uint8)
                    tm_hi = np.full((80, 160, 3), 85 + i * 5, dtype=np.uint8)
                    tl_b, tl_sha = _save_png_bytes(fdir / "80x40" / "tonemapped.png", tm_lo, mode="RGB")
                    th_b, th_sha = _save_png_bytes(fdir / "160x80" / "tonemapped.png", tm_hi, mode="RGB")
                    tiers_doc = {
                        "80x40": {"tonemapped": {"file": "80x40/tonemapped.png", "size": [80, 40], "bytes": tl_b, "sha256": tl_sha}},
                        "160x80": {"tonemapped": {"file": "160x80/tonemapped.png", "size": [160, 80], "bytes": th_b, "sha256": th_sha}},
                    }
                    if i == 1:
                        p_u64 = fdir / rel_dm
                        p_u64.parent.mkdir(parents=True, exist_ok=True)
                        p_u64.write_bytes(dm_64_bytes)
                    else:
                        (fdir / "160x80" / "dynamic_mask.png").write_bytes(healthy_dm)
                        tiers_doc["160x80"]["dynamic_mask"] = {
                            "file": "160x80/dynamic_mask.png", "size": [160, 80],
                            "bytes": len(healthy_dm), "sha256": hashlib.sha256(healthy_dm).hexdigest(),
                        }
                    (fdir / "frame.json").write_text(json.dumps({
                        "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                        "tiers": tiers_doc,
                    }), encoding="utf-8")
                res_u64 = _run_g1_all_formats(ds_u64, td_p / f"pack_u64_{loc_label}")
                for kind, g1 in res_u64.items():
                    self.assertEqual(g1["status"], "FAIL", (loc_label, kind, g1))
                    self.assertEqual(g1["frame_issues"], {"abcd1234-1001": ["dynamic_mask_ambiguous_tier"]}, (loc_label, kind, g1))
                    self.assertEqual(list(g1["dynamic_mask_baselines"].keys()), ["dynamic_mask@160x80"], (loc_label, kind, g1))

            # 15. Non-PNG content (BMP bytes disguised as .png) MUST fail-closed as dynamic_mask_corrupt_png
            #     BEFORE Pillow auto-detection, for both normal 160x80 (dir/tar/tar.gz) and shrunk-budget 9x7!
            bmp_arr = np.zeros((80, 160), dtype=np.uint8)
            bmp_arr.reshape(-1)[:640] = 12
            buf_bmp = io.BytesIO()
            Image.fromarray(bmp_arr, mode="L").save(buf_bmp, format="BMP")
            bmp_160_bytes = buf_bmp.getvalue()

            ds_bmp = td_p / "ds_bmp_disguised"
            for i in range(6):
                fnum = 1000 + i
                fdir = ds_bmp / f"abcd1234-{fnum}"
                _write_basic_frame(
                    fdir, job="abcd12345678", fnum=fnum, tier_rel_dir="160x80", tier_key="160x80",
                    dm_bytes=bmp_160_bytes if i == 1 else healthy_dm, list_dm=(i != 1),
                )
            res_bmp = _run_g1_all_formats(ds_bmp, td_p / "pack_bmp")
            for kind, g1 in res_bmp.items():
                self.assertEqual(g1["status"], "FAIL", (kind, g1))
                self.assertEqual(g1["frame_issues"], {"abcd1234-1001": ["dynamic_mask_corrupt_png"]}, (kind, g1))
                self.assertEqual(g1["dynamic_mask_checked"], 6, (kind, g1))

            # 9x7 BMP disguised as .png under MAX_IMAGE_PIXELS=62 MUST NEVER reach Pillow decode!
            buf_bmp9 = io.BytesIO()
            Image.fromarray(np.zeros((7, 9), dtype=np.uint8), mode="L").save(buf_bmp9, format="BMP")
            bmp_9x7_bytes = buf_bmp9.getvalue()
            ds_bmp9 = td_p / "ds_bmp_9x7"
            fdir_b9 = ds_bmp9 / "abcd1234-1000"
            tm_small = np.full((6, 8, 3), 120, dtype=np.uint8)
            ts_b, ts_sha = _save_png_bytes(fdir_b9 / "8x6" / "tonemapped.png", tm_small, mode="RGB")
            (fdir_b9 / "8x6" / "dynamic_mask.png").write_bytes(bmp_9x7_bytes)
            (fdir_b9 / "frame.json").write_text(json.dumps({
                "job": "abcd12345678", "frame": 1000, "segment": "burst-01",
                "tiers": {"8x6": {"tonemapped": {"file": "8x6/tonemapped.png", "size": [8, 6], "bytes": ts_b, "sha256": ts_sha}}},
            }), encoding="utf-8")
            orig_limit = Image.MAX_IMAGE_PIXELS
            orig_decode = aa._decode_png_pil
            bmp_pil_calls = []

            def _spy_bmp_decode(raw_b):
                bmp_pil_calls.append(raw_b[:2])
                return orig_decode(raw_b)

            try:
                Image.MAX_IMAGE_PIXELS = 62
                aa._decode_png_pil = _spy_bmp_decode
                g1_b9 = aa.evaluate_grt1_png_alpha(da.discover_frames([ds_bmp9], []))
            finally:
                Image.MAX_IMAGE_PIXELS = orig_limit
                aa._decode_png_pil = orig_decode
            self.assertEqual(g1_b9["status"], "FAIL", g1_b9)
            self.assertEqual(g1_b9["frame_issues"], {"abcd1234-1000": ["dynamic_mask_corrupt_png"]}, g1_b9)
            self.assertEqual(g1_b9["dynamic_mask_checked"], 1, g1_b9)
            self.assertNotIn(b"BM", bmp_pil_calls, bmp_pil_calls)

            # 16. Single-frame RGB16 dynamic_mask_checked MUST be uniformly 1 regardless of failure stage
            #     (IDAT truncation vs IDAT CRC mismatch vs missing IEND)!
            no_iend_rgb16 = valid_rgb16[:-12]
            for stg_label, stg_bytes in (
                ("trunc_idat", trunc_idat),
                ("bad_crc", bad_crc_rgb16),
                ("missing_iend", no_iend_rgb16),
            ):
                ds_stg = td_p / f"ds_dm_cnt_{stg_label}"
                fdir_s = ds_stg / "abcd1234-1000"
                _write_basic_frame(
                    fdir_s, job="abcd12345678", fnum=1000, tier_rel_dir="160x80", tier_key="160x80",
                    dm_bytes=stg_bytes, list_dm=True,
                )
                g1_s = aa.evaluate_grt1_png_alpha(da.discover_frames([ds_stg], []))
                self.assertEqual(g1_s["status"], "FAIL", (stg_label, g1_s))
                self.assertEqual(g1_s["dynamic_mask_checked"], 1, (stg_label, g1_s))
                self.assertEqual(g1_s["frame_issues"], {"abcd1234-1000": ["dynamic_mask_unreadable_16bit"]}, (stg_label, g1_s))

            # 17. Partial tier `size` metadata MUST NOT false-positive healthy unlisted masks (dir/tar/tar.gz):
            #     (a) Dual-tier 80x40 + 160x80 with ONLY frame 1000 low-tier tonemapped having explicit `size: [80, 40]`;
            #         test both single-frame 1001 unlisted in masks/ AND all 12/12 unlisted in masks/ & frame root -> PASS!
            for mode_lbl, all_unlisted, rel_dm in (
                ("one_masks", False, "masks/dynamic_mask.png"),
                ("all_masks", True, "masks/dynamic_mask.png"),
                ("all_root", True, "dynamic_mask.png"),
            ):
                ds_ps = td_p / f"ds_partial_size_{mode_lbl}"
                for i in range(6):
                    fnum = 1000 + i
                    fdir = ds_ps / f"abcd1234-{fnum}"
                    tm_lo = np.full((40, 80, 3), 85 + i * 5, dtype=np.uint8)
                    tm_hi = np.full((80, 160, 3), 85 + i * 5, dtype=np.uint8)
                    tl_b, tl_sha = _save_png_bytes(fdir / "80x40" / "tonemapped.png", tm_lo, mode="RGB")
                    th_b, th_sha = _save_png_bytes(fdir / "160x80" / "tonemapped.png", tm_hi, mode="RGB")
                    lo_tm_item = {"file": "80x40/tonemapped.png", "bytes": tl_b, "sha256": tl_sha}
                    if i == 0:
                        lo_tm_item["size"] = [80, 40]
                    tiers_doc = {
                        "80x40": {"tonemapped": lo_tm_item},
                        "160x80": {"tonemapped": {"file": "160x80/tonemapped.png", "bytes": th_b, "sha256": th_sha}},
                    }
                    if all_unlisted or i == 1:
                        p_m = fdir / rel_dm
                        p_m.parent.mkdir(parents=True, exist_ok=True)
                        p_m.write_bytes(healthy_dm)
                    else:
                        (fdir / "160x80" / "dynamic_mask.png").write_bytes(healthy_dm)
                        tiers_doc["160x80"]["dynamic_mask"] = {
                            "file": "160x80/dynamic_mask.png", "bytes": len(healthy_dm),
                            "sha256": hashlib.sha256(healthy_dm).hexdigest(),
                        }
                    (fdir / "frame.json").write_text(json.dumps({
                        "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                        "tiers": tiers_doc,
                    }), encoding="utf-8")
                res_ps = _run_g1_all_formats(ds_ps, td_p / f"pack_ps_{mode_lbl}")
                for kind, g1 in res_ps.items():
                    self.assertEqual(g1["status"], "PASS", (mode_lbl, kind, g1))
                    self.assertAlmostEqual(g1["dynamic_mask_baselines"]["dynamic_mask@160x80"], 0.05, places=6)

            #     (b) Non-WxH tier keys (lo/hi): only `lo` has explicit `size`, `hi` has listed PNGs ->
            #         160x80 unlisted in masks/ cleanly resolves to `hi` (PASS), while 64x32 in masks/ is STILL rejected!
            for probe_lbl, probe_bytes, expect_pass in (("hi_ok", healthy_dm, True), ("bad_64x32", dm_64_bytes, False)):
                ds_lohi = td_p / f"ds_lohi_{probe_lbl}"
                for i in range(6):
                    fnum = 1000 + i
                    fdir = ds_lohi / f"abcd1234-{fnum}"
                    tm_lo = np.full((40, 80, 3), 85 + i * 5, dtype=np.uint8)
                    tm_hi = np.full((80, 160, 3), 85 + i * 5, dtype=np.uint8)
                    tl_b, tl_sha = _save_png_bytes(fdir / "lo" / "tonemapped.png", tm_lo, mode="RGB")
                    th_b, th_sha = _save_png_bytes(fdir / "hi" / "tonemapped.png", tm_hi, mode="RGB")
                    lo_tm_item = {"file": "lo/tonemapped.png", "bytes": tl_b, "sha256": tl_sha}
                    if i == 0:
                        lo_tm_item["size"] = [80, 40]
                    tiers_doc = {
                        "lo": {"tonemapped": lo_tm_item},
                        "hi": {"tonemapped": {"file": "hi/tonemapped.png", "bytes": th_b, "sha256": th_sha}},
                    }
                    if i == 1:
                        p_m = fdir / "masks" / "dynamic_mask.png"
                        p_m.parent.mkdir(parents=True, exist_ok=True)
                        p_m.write_bytes(probe_bytes)
                    else:
                        (fdir / "hi" / "dynamic_mask.png").write_bytes(healthy_dm)
                        tiers_doc["hi"]["dynamic_mask"] = {
                            "file": "hi/dynamic_mask.png", "bytes": len(healthy_dm),
                            "sha256": hashlib.sha256(healthy_dm).hexdigest(),
                        }
                    (fdir / "frame.json").write_text(json.dumps({
                        "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                        "tiers": tiers_doc,
                    }), encoding="utf-8")
                res_lh = _run_g1_all_formats(ds_lohi, td_p / f"pack_lh_{probe_lbl}")
                for kind, g1 in res_lh.items():
                    if expect_pass:
                        self.assertEqual(g1["status"], "PASS", (probe_lbl, kind, g1))
                        self.assertAlmostEqual(g1["dynamic_mask_baselines"]["dynamic_mask@hi"], 0.05, places=6)
                    else:
                        self.assertEqual(g1["status"], "FAIL", (probe_lbl, kind, g1))
                        self.assertEqual(g1["frame_issues"], {"abcd1234-1001": ["dynamic_mask_ambiguous_tier"]}, (probe_lbl, kind, g1))

            #     (c) Non-WxH tier keys (lo/hi) where `hi` has NO explicit `size` AND NO listed PNGs ->
            #         MUST NOT false-positive healthy unlisted 160x80 mask in masks/ (cannot rule out `hi`)!
            ds_unk_hi = td_p / "ds_unk_hi"
            for i in range(6):
                fnum = 1000 + i
                fdir = ds_unk_hi / f"abcd1234-{fnum}"
                tm_lo = np.full((40, 80, 3), 85 + i * 5, dtype=np.uint8)
                tl_b, tl_sha = _save_png_bytes(fdir / "lo" / "tonemapped.png", tm_lo, mode="RGB")
                tiers_doc = {
                    "lo": {"tonemapped": {"file": "lo/tonemapped.png", "size": [80, 40], "bytes": tl_b, "sha256": tl_sha}},
                    "hi": {},
                }
                p_m = fdir / "masks" / "dynamic_mask.png"
                p_m.parent.mkdir(parents=True, exist_ok=True)
                p_m.write_bytes(healthy_dm)
                (fdir / "frame.json").write_text(json.dumps({
                    "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                    "tiers": tiers_doc,
                }), encoding="utf-8")
            res_uh = _run_g1_all_formats(ds_unk_hi, td_p / "pack_unk_hi")
            for kind, g1 in res_uh.items():
                self.assertEqual(g1["status"], "PASS", (kind, g1))
                self.assertAlmostEqual(g1["dynamic_mask_baselines"]["dynamic_mask@hi[size=160x80]"], 0.05, places=6)

            # 18. Unrelated frame adding an unknown tier ("extra": {} or size-less EXR) MUST NOT weaken
            #     frame 1001's 64x32 rejection (dir/tar/tar.gz)!
            for extra_kind in ("empty", "exr_nosize"):
                ds_ex = td_p / f"ds_unrelated_extra_{extra_kind}"
                for i in range(6):
                    fnum = 1000 + i
                    fdir = ds_ex / f"abcd1234-{fnum}"
                    tm_lo = np.full((40, 80, 3), 85 + i * 5, dtype=np.uint8)
                    tm_hi = np.full((80, 160, 3), 85 + i * 5, dtype=np.uint8)
                    tl_b, tl_sha = _save_png_bytes(fdir / "80x40" / "tonemapped.png", tm_lo, mode="RGB")
                    th_b, th_sha = _save_png_bytes(fdir / "160x80" / "tonemapped.png", tm_hi, mode="RGB")
                    tiers_doc = {
                        "80x40": {"tonemapped": {"file": "80x40/tonemapped.png", "size": [80, 40], "bytes": tl_b, "sha256": tl_sha}},
                        "160x80": {"tonemapped": {"file": "160x80/tonemapped.png", "size": [160, 80], "bytes": th_b, "sha256": th_sha}},
                    }
                    if i == 1:
                        p_m = fdir / "masks" / "dynamic_mask.png"
                        p_m.parent.mkdir(parents=True, exist_ok=True)
                        p_m.write_bytes(dm_64_bytes)
                    else:
                        (fdir / "160x80" / "dynamic_mask.png").write_bytes(healthy_dm)
                        tiers_doc["160x80"]["dynamic_mask"] = {
                            "file": "160x80/dynamic_mask.png", "size": [160, 80],
                            "bytes": len(healthy_dm), "sha256": hashlib.sha256(healthy_dm).hexdigest(),
                        }
                    if i == 5:
                        if extra_kind == "empty":
                            tiers_doc["extra"] = {}
                        else:
                            exr_p = fdir / "extra" / "depth.exr"
                            exr_p.parent.mkdir(parents=True, exist_ok=True)
                            exr_p.write_bytes(b"fake-exr-placeholder")
                            tiers_doc["extra"] = {"depth": {"file": "extra/depth.exr", "bytes": 20}}
                    (fdir / "frame.json").write_text(json.dumps({
                        "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                        "tiers": tiers_doc,
                    }), encoding="utf-8")
                res_ex = _run_g1_all_formats(ds_ex, td_p / f"pack_ex_{extra_kind}")
                for kind, g1 in res_ex.items():
                    self.assertEqual(g1["status"], "FAIL", (extra_kind, kind, g1))
                    self.assertEqual(g1["frame_issues"], {"abcd1234-1001": ["dynamic_mask_ambiguous_tier"]}, (extra_kind, kind, g1))

            # 19. Corrupt/mismatched listed mask on frame 1000 (64x32 or 33-byte truncated header) when high tier
            #     lacks manifest `size` MUST NOT pollute tier_sizes["160x80"] -> frame 1001 64x32 STILL rejected (dir/tar/tar.gz)!
            trunc33_64 = dm_64_bytes[:33]
            for f0_kind, f0_bytes in (("mismatched_64x32", dm_64_bytes), ("trunc33_64x32", trunc33_64)):
                ds_pol = td_p / f"ds_mask_pollute_{f0_kind}"
                for i in range(6):
                    fnum = 1000 + i
                    fdir = ds_pol / f"abcd1234-{fnum}"
                    tm_lo = np.full((40, 80, 3), 85 + i * 5, dtype=np.uint8)
                    tm_hi = np.full((80, 160, 3), 85 + i * 5, dtype=np.uint8)
                    tl_b, tl_sha = _save_png_bytes(fdir / "80x40" / "tonemapped.png", tm_lo, mode="RGB")
                    th_b, th_sha = _save_png_bytes(fdir / "160x80" / "tonemapped.png", tm_hi, mode="RGB")
                    tiers_doc = {
                        "80x40": {"tonemapped": {"file": "80x40/tonemapped.png", "size": [80, 40], "bytes": tl_b, "sha256": tl_sha}},
                        "160x80": {"tonemapped": {"file": "160x80/tonemapped.png", "bytes": th_b, "sha256": th_sha}},
                    }
                    if i == 1:
                        p_m = fdir / "masks" / "dynamic_mask.png"
                        p_m.parent.mkdir(parents=True, exist_ok=True)
                        p_m.write_bytes(dm_64_bytes)
                    else:
                        dmb = f0_bytes if i == 0 else healthy_dm
                        (fdir / "160x80" / "dynamic_mask.png").write_bytes(dmb)
                        tiers_doc["160x80"]["dynamic_mask"] = {
                            "file": "160x80/dynamic_mask.png", "bytes": len(dmb),
                            "sha256": hashlib.sha256(dmb).hexdigest(),
                        }
                    (fdir / "frame.json").write_text(json.dumps({
                        "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                        "tiers": tiers_doc,
                    }), encoding="utf-8")
                res_pol = _run_g1_all_formats(ds_pol, td_p / f"pack_pol_{f0_kind}")
                for kind, g1 in res_pol.items():
                    self.assertEqual(g1["status"], "FAIL", (f0_kind, kind, g1))
                    self.assertIn("dynamic_mask_ambiguous_tier", g1["frame_issues"].get("abcd1234-1001", []), (f0_kind, kind, g1))
                    if f0_kind == "trunc33_64x32":
                        self.assertIn("dynamic_mask_corrupt_png", g1["frame_issues"].get("abcd1234-1000", []), (f0_kind, kind, g1))

            # 20. Sole unknown-size candidate tier (lo={(80,40)}, hi={}): moving frame 1001's all-zero 160x80 mask
            #     between masks/, frame root, and hi/ MUST deterministically group into `hi` and catch 1001 (dir/tar/tar.gz)!
            for loc_lbl, rel_1001 in (("masks", "masks/dynamic_mask.png"), ("root", "dynamic_mask.png"), ("hi", "hi/dynamic_mask.png")):
                ds_su = td_p / f"ds_sole_unknown_{loc_lbl}"
                for i in range(6):
                    fnum = 1000 + i
                    fdir = ds_su / f"abcd1234-{fnum}"
                    tm_lo = np.full((40, 80, 3), 85 + i * 5, dtype=np.uint8)
                    tl_b, tl_sha = _save_png_bytes(fdir / "lo" / "tonemapped.png", tm_lo, mode="RGB")
                    tiers_doc = {
                        "lo": {"tonemapped": {"file": "lo/tonemapped.png", "size": [80, 40], "bytes": tl_b, "sha256": tl_sha}},
                        "hi": {},
                    }
                    p_m = fdir / (rel_1001 if i == 1 else "masks/dynamic_mask.png")
                    p_m.parent.mkdir(parents=True, exist_ok=True)
                    p_m.write_bytes(zero_dm if i == 1 else healthy_dm)
                    (fdir / "frame.json").write_text(json.dumps({
                        "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                        "tiers": tiers_doc,
                    }), encoding="utf-8")
                res_su = _run_g1_all_formats(ds_su, td_p / f"pack_su_{loc_lbl}")
                for kind, g1 in res_su.items():
                    self.assertEqual(g1["status"], "FAIL", (loc_lbl, kind, g1))
                    self.assertEqual(list(g1["dynamic_mask_baselines"].keys()), ["dynamic_mask@hi[size=160x80]"], (loc_lbl, kind, g1))
                    self.assertAlmostEqual(g1["dynamic_mask_baselines"]["dynamic_mask@hi[size=160x80]"], 0.05, places=6)
                    self.assertEqual(g1["frame_issues"], {"abcd1234-1001": ["dynamic_mask_all_zero"]}, (loc_lbl, kind, g1))

            # 21. Unknown-size tier with BOTH 160x80 and 64x32 copies per frame MUST bucket by actual (w, h):
            #     symmetric under swapping masks/ <-> root, ONLY frame 1001 is flagged (dir/tar/tar.gz)!
            dm_64_zero = np.zeros((32, 64), dtype=np.uint8)
            buf_64z = io.BytesIO()
            Image.fromarray(dm_64_zero, mode="L").save(buf_64z, format="PNG")
            dm_64_zero_bytes = buf_64z.getvalue()

            for swap_lbl, rel_160, rel_64 in (
                ("160_in_masks_64_in_root", "masks/dynamic_mask.png", "dynamic_mask.png"),
                ("160_in_root_64_in_masks", "dynamic_mask.png", "masks/dynamic_mask.png"),
            ):
                ds_sw = td_p / f"ds_unk_res_bucket_{swap_lbl}"
                for i in range(6):
                    fnum = 1000 + i
                    fdir = ds_sw / f"abcd1234-{fnum}"
                    tm_lo = np.full((40, 80, 3), 85 + i * 5, dtype=np.uint8)
                    tl_b, tl_sha = _save_png_bytes(fdir / "base" / "tonemapped.png", tm_lo, mode="RGB")
                    exr_p = fdir / "hi" / "depth.exr"
                    exr_p.parent.mkdir(parents=True, exist_ok=True)
                    exr_p.write_bytes(b"fake-exr")
                    tiers_doc = {
                        "base": {"tonemapped": {"file": "base/tonemapped.png", "bytes": tl_b, "sha256": tl_sha}},
                        "hi": {"depth": {"file": "hi/depth.exr", "bytes": 8}},
                    }
                    p160 = fdir / rel_160
                    p160.parent.mkdir(parents=True, exist_ok=True)
                    p160.write_bytes(zero_dm if i == 1 else healthy_dm)
                    p64 = fdir / rel_64
                    p64.parent.mkdir(parents=True, exist_ok=True)
                    p64.write_bytes(dm_64_zero_bytes)
                    (fdir / "frame.json").write_text(json.dumps({
                        "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                        "tiers": tiers_doc,
                    }), encoding="utf-8")
                res_sw = _run_g1_all_formats(ds_sw, td_p / f"pack_sw_{swap_lbl}")
                for kind, g1 in res_sw.items():
                    self.assertEqual(g1["status"], "FAIL", (swap_lbl, kind, g1))
                    self.assertAlmostEqual(g1["dynamic_mask_baselines"]["dynamic_mask@hi[size=160x80]"], 0.05, places=6)
                    self.assertAlmostEqual(g1["dynamic_mask_baselines"]["dynamic_mask@hi[size=64x32]"], 0.0, places=6)
                    self.assertEqual(g1["frame_issues"], {"abcd1234-1001": ["dynamic_mask_all_zero"]}, (swap_lbl, kind, g1))

            # 22. Global lookup intersection with frame_tier_keys: frame 1011 registering undeclared tier at
            #     root (`depth.exr`), `masks/depth.exr`, `masks/nested/depth.exr`, or `"masks": {}` MUST NOT
            #     hijack frame 1001's unlisted `masks/dynamic_mask.png` (both 64x32 conflict AND 160x80 all-zero)!
            for hijack_lbl in ("root_exr", "masks_exr", "masks_nested_exr", "masks_empty_tier"):
                for probe_lbl, probe_b, exp_kind in (
                    ("64x32", dm_64_bytes, "dynamic_mask_ambiguous_tier"),
                    ("160_zero", zero_dm, "dynamic_mask_all_zero"),
                ):
                    ds_hj = td_p / f"ds_hj_{hijack_lbl}_{probe_lbl}"
                    for i in range(6):
                        fnum = 1000 + i
                        fdir = ds_hj / f"abcd1234-{fnum}"
                        tm_lo = np.full((40, 80, 3), 85 + i * 5, dtype=np.uint8)
                        tm_hi = np.full((80, 160, 3), 85 + i * 5, dtype=np.uint8)
                        tl_b, tl_sha = _save_png_bytes(fdir / "80x40" / "tonemapped.png", tm_lo, mode="RGB")
                        th_b, th_sha = _save_png_bytes(fdir / "160x80" / "tonemapped.png", tm_hi, mode="RGB")
                        tiers_doc = {
                            "80x40": {"tonemapped": {"file": "80x40/tonemapped.png", "size": [80, 40], "bytes": tl_b, "sha256": tl_sha}},
                            "160x80": {"tonemapped": {"file": "160x80/tonemapped.png", "size": [160, 80], "bytes": th_b, "sha256": th_sha}},
                        }
                        if i == 1:
                            p_m = fdir / "masks" / "dynamic_mask.png"
                            p_m.parent.mkdir(parents=True, exist_ok=True)
                            p_m.write_bytes(probe_b)
                        else:
                            (fdir / "160x80" / "dynamic_mask.png").write_bytes(healthy_dm)
                            tiers_doc["160x80"]["dynamic_mask"] = {
                                "file": "160x80/dynamic_mask.png", "size": [160, 80],
                                "bytes": len(healthy_dm), "sha256": hashlib.sha256(healthy_dm).hexdigest(),
                            }
                        if i == 5:
                            if hijack_lbl == "root_exr":
                                (fdir / "depth.exr").write_bytes(b"fake-exr")
                                tiers_doc["extra"] = {"depth": {"file": "depth.exr", "bytes": 8}}
                            elif hijack_lbl == "masks_exr":
                                (fdir / "masks").mkdir(parents=True, exist_ok=True)
                                (fdir / "masks" / "depth.exr").write_bytes(b"fake-exr")
                                tiers_doc["extra"] = {"depth": {"file": "masks/depth.exr", "bytes": 8}}
                            elif hijack_lbl == "masks_nested_exr":
                                (fdir / "masks" / "nested").mkdir(parents=True, exist_ok=True)
                                (fdir / "masks" / "nested" / "depth.exr").write_bytes(b"fake-exr")
                                tiers_doc["extra"] = {"depth": {"file": "masks/nested/depth.exr", "bytes": 8}}
                            else:
                                tiers_doc["masks"] = {}
                        (fdir / "frame.json").write_text(json.dumps({
                            "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                            "tiers": tiers_doc,
                        }), encoding="utf-8")
                    res_hj = _run_g1_all_formats(ds_hj, td_p / f"pack_hj_{hijack_lbl}_{probe_lbl}")
                    for kind, g1 in res_hj.items():
                        self.assertEqual(g1["status"], "FAIL", (hijack_lbl, probe_lbl, kind, g1))
                        self.assertEqual(g1["frame_issues"], {"abcd1234-1001": [exp_kind]}, (hijack_lbl, probe_lbl, kind, g1))

            # 23. Listed 64x32 all-zero mask on frame 1000 inside 160x80 tier MUST be flagged as
            #     dynamic_mask_ambiguous_tier and excluded from 160x80 median so frame 1001 all-zero is STILL caught
            #     (both with explicit manifest size and with manifest size removed, across dir/tar/tar.gz)!
            for sz_lbl, keep_size in (("with_size", True), ("no_size", False)):
                ds_lm = td_p / f"ds_listed_mismatch_{sz_lbl}"
                for i in range(3):
                    fnum = 1000 + i
                    fdir = ds_lm / f"abcd1234-{fnum}"
                    tm_lo = np.full((40, 80, 3), 85 + i * 5, dtype=np.uint8)
                    tm_hi = np.full((80, 160, 3), 85 + i * 5, dtype=np.uint8)
                    tl_b, tl_sha = _save_png_bytes(fdir / "80x40" / "tonemapped.png", tm_lo, mode="RGB")
                    th_b, th_sha = _save_png_bytes(fdir / "160x80" / "tonemapped.png", tm_hi, mode="RGB")
                    hi_tm = {"file": "160x80/tonemapped.png", "bytes": th_b, "sha256": th_sha}
                    if keep_size:
                        hi_tm["size"] = [160, 80]
                    tiers_doc = {
                        "80x40": {"tonemapped": {"file": "80x40/tonemapped.png", "size": [80, 40], "bytes": tl_b, "sha256": tl_sha}},
                        "160x80": {"tonemapped": hi_tm},
                    }
                    if i == 0:
                        (fdir / "160x80" / "dynamic_mask.png").write_bytes(dm_64_zero_bytes)
                        dm_ent = {"file": "160x80/dynamic_mask.png", "bytes": len(dm_64_zero_bytes), "sha256": hashlib.sha256(dm_64_zero_bytes).hexdigest()}
                        if keep_size:
                            dm_ent["size"] = [64, 32]
                        tiers_doc["160x80"]["dynamic_mask"] = dm_ent
                    elif i == 1:
                        (fdir / "160x80" / "dynamic_mask.png").write_bytes(zero_dm)  # unlisted 160x80 all-zero
                    else:
                        (fdir / "160x80" / "dynamic_mask.png").write_bytes(healthy_dm)
                        dm_ent = {"file": "160x80/dynamic_mask.png", "bytes": len(healthy_dm), "sha256": hashlib.sha256(healthy_dm).hexdigest()}
                        if keep_size:
                            dm_ent["size"] = [160, 80]
                        tiers_doc["160x80"]["dynamic_mask"] = dm_ent
                    (fdir / "frame.json").write_text(json.dumps({
                        "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                        "tiers": tiers_doc,
                    }), encoding="utf-8")
                res_lm = _run_g1_all_formats(ds_lm, td_p / f"pack_lm_{sz_lbl}")
                for kind, g1 in res_lm.items():
                    self.assertEqual(g1["status"], "FAIL", (sz_lbl, kind, g1))
                    self.assertAlmostEqual(g1["dynamic_mask_baselines"]["dynamic_mask@160x80"], 0.025, places=6)
                    self.assertEqual(g1["frame_issues"], {
                        "abcd1234-1000": ["dynamic_mask_ambiguous_tier"],
                        "abcd1234-1001": ["dynamic_mask_all_zero"],
                    }, (sz_lbl, kind, g1))

            # 24. Structured 3-tuple dm_groups key MUST NEVER collide with literal tier names like "hi@160x80"
            #     (forward, reverse, AND reversed manifest tier order, across dir/tar/tar.gz)!
            for col_lbl, hi_all_zero, lit_all_zero, rev_order in (
                ("fwd_normal_order", False, True, False),
                ("fwd_rev_order", False, True, True),
                ("rev_no_fp", True, False, False),
            ):
                ds_col = td_p / f"ds_tier_name_collision_{col_lbl}"
                for i in range(6):
                    fnum = 1000 + i
                    fdir = ds_col / f"abcd1234-{fnum}"
                    tm_lo = np.full((40, 80, 3), 85 + i * 5, dtype=np.uint8)
                    tm_hi = np.full((80, 160, 3), 85 + i * 5, dtype=np.uint8)
                    tl_b, tl_sha = _save_png_bytes(fdir / "base" / "tonemapped.png", tm_lo, mode="RGB")
                    th_b, th_sha = _save_png_bytes(fdir / "lit" / "tonemapped.png", tm_hi, mode="RGB")
                    exr_p = fdir / "hi" / "depth.exr"
                    exr_p.parent.mkdir(parents=True, exist_ok=True)
                    exr_p.write_bytes(b"fake-exr")
                    # Unlisted 160x80 mask in hi/ (unknown-size tier)
                    hi_dm_b = zero_dm if (hi_all_zero or i == 1) else healthy_dm
                    (fdir / "hi" / "dynamic_mask.png").write_bytes(hi_dm_b)
                    # Listed 160x80 mask in literal tier named "hi@160x80"
                    lit_dm_b = zero_dm if lit_all_zero else healthy_dm
                    (fdir / "lit" / "dynamic_mask.png").write_bytes(lit_dm_b)
                    pairs = [
                        ("base", {"tonemapped": {"file": "base/tonemapped.png", "bytes": tl_b, "sha256": tl_sha}}),
                        ("hi", {"depth": {"file": "hi/depth.exr", "bytes": 8}}),
                        ("hi@160x80", {
                            "tonemapped": {"file": "lit/tonemapped.png", "size": [160, 80], "bytes": th_b, "sha256": th_sha},
                            "dynamic_mask": {"file": "lit/dynamic_mask.png", "size": [160, 80], "bytes": len(lit_dm_b), "sha256": hashlib.sha256(lit_dm_b).hexdigest()},
                        }),
                    ]
                    if rev_order:
                        pairs = list(reversed(pairs))
                    (fdir / "frame.json").write_text(json.dumps({
                        "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                        "tiers": dict(pairs),
                    }), encoding="utf-8")
                res_col = _run_g1_all_formats(ds_col, td_p / f"pack_col_{col_lbl}")
                for kind, g1 in res_col.items():
                    self.assertIn("dynamic_mask@hi@160x80", g1["dynamic_mask_baselines"], (col_lbl, kind, g1))
                    self.assertIn("dynamic_mask@hi[size=160x80]", g1["dynamic_mask_baselines"], (col_lbl, kind, g1))
                    if hi_all_zero:
                        self.assertEqual(g1["status"], "PASS", (col_lbl, kind, g1))
                        self.assertAlmostEqual(g1["dynamic_mask_baselines"]["dynamic_mask@hi@160x80"], 0.05, places=6)
                        self.assertAlmostEqual(g1["dynamic_mask_baselines"]["dynamic_mask@hi[size=160x80]"], 0.0, places=6)
                    else:
                        self.assertEqual(g1["status"], "FAIL", (col_lbl, kind, g1))
                        self.assertAlmostEqual(g1["dynamic_mask_baselines"]["dynamic_mask@hi@160x80"], 0.0, places=6)
                        self.assertAlmostEqual(g1["dynamic_mask_baselines"]["dynamic_mask@hi[size=160x80]"], 0.05, places=6)
                        self.assertEqual(g1["frame_issues"], {"abcd1234-1001": ["dynamic_mask_all_zero"]}, (col_lbl, kind, g1))

            # 25. Per-frame tier size evidence takes precedence over global same-name tier sizes (dir/tar/tar.gz):
            #     (a) Leak test: frame 1000 hi=160x80 lists 128x64 zero mask, frame 1001 unlisted 160x80 zero,
            #         frame 1002 listed 160x80 5%, frame 1003 hi=128x64 (no mask) -> 1000 STILL isolated & 1001 caught
            #         (both with explicit size, without any explicit size, and with swapped tier order)!
            dm_128_z_arr = np.zeros((64, 128), dtype=np.uint8)
            buf_128z = io.BytesIO()
            Image.fromarray(dm_128_z_arr, mode="L").save(buf_128z, format="PNG")
            dm_128_zero = buf_128z.getvalue()

            dm_128_ok_arr = np.zeros((64, 128), dtype=np.uint8)
            dm_128_ok_arr.reshape(-1)[:410] = 12  # ~5.0% of 8192
            buf_128ok = io.BytesIO()
            Image.fromarray(dm_128_ok_arr, mode="L").save(buf_128ok, format="PNG")
            dm_128_ok = buf_128ok.getvalue()

            for vr_lbl, keep_sz, swap_ord in (("with_size", True, False), ("no_size", False, False), ("swapped_order", True, True)):
                ds_vr = td_p / f"ds_var_res_leak_{vr_lbl}"
                for i in range(4):
                    fnum = 1000 + i
                    fdir = ds_vr / f"abcd1234-{fnum}"
                    tm_lo = np.full((40, 80, 3), 85 + i * 5, dtype=np.uint8)
                    tl_b, tl_sha = _save_png_bytes(fdir / "base" / "tonemapped.png", tm_lo, mode="RGB")
                    if i == 3:
                        tm_hi = np.full((64, 128, 3), 85 + i * 5, dtype=np.uint8)
                        hi_wh = [128, 64]
                    else:
                        tm_hi = np.full((80, 160, 3), 85 + i * 5, dtype=np.uint8)
                        hi_wh = [160, 80]
                    th_b, th_sha = _save_png_bytes(fdir / "hi" / "tonemapped.png", tm_hi, mode="RGB")
                    lo_ent = {"file": "base/tonemapped.png", "bytes": tl_b, "sha256": tl_sha}
                    hi_ent = {"file": "hi/tonemapped.png", "bytes": th_b, "sha256": th_sha}
                    if keep_sz:
                        lo_ent["size"] = [80, 40]
                        hi_ent["size"] = hi_wh
                    hi_map = {"tonemapped": hi_ent}
                    if i == 0:
                        (fdir / "hi" / "dynamic_mask.png").write_bytes(dm_128_zero)
                        dm_e = {"file": "hi/dynamic_mask.png", "bytes": len(dm_128_zero), "sha256": hashlib.sha256(dm_128_zero).hexdigest()}
                        if keep_sz:
                            dm_e["size"] = [128, 64]
                        hi_map["dynamic_mask"] = dm_e
                    elif i == 1:
                        (fdir / "hi" / "dynamic_mask.png").write_bytes(zero_dm)  # unlisted 160x80 zero
                    elif i == 2:
                        (fdir / "hi" / "dynamic_mask.png").write_bytes(healthy_dm)
                        dm_e = {"file": "hi/dynamic_mask.png", "bytes": len(healthy_dm), "sha256": hashlib.sha256(healthy_dm).hexdigest()}
                        if keep_sz:
                            dm_e["size"] = [160, 80]
                        hi_map["dynamic_mask"] = dm_e
                    pairs = [("base", {"tonemapped": lo_ent}), ("hi", hi_map)]
                    if swap_ord:
                        pairs = list(reversed(pairs))
                    (fdir / "frame.json").write_text(json.dumps({
                        "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                        "tiers": dict(pairs),
                    }), encoding="utf-8")
                res_vr = _run_g1_all_formats(ds_vr, td_p / f"pack_vr_{vr_lbl}")
                for kind, g1 in res_vr.items():
                    self.assertEqual(g1["status"], "FAIL", (vr_lbl, kind, g1))
                    self.assertAlmostEqual(g1["dynamic_mask_baselines"]["dynamic_mask@hi"], 0.025, places=6)
                    self.assertEqual(g1["frame_issues"], {
                        "abcd1234-1000": ["dynamic_mask_ambiguous_tier"],
                        "abcd1234-1001": ["dynamic_mask_all_zero"],
                    }, (vr_lbl, kind, g1))

            #     (b) Zero false positive: frame 1005 hi has readable 128x64 tonemapped (explicit size removed!)
            #         + healthy 128x64 mask while frames 1000..1004 have 160x80 hi with explicit size -> PASS!
            ds_vrfp = td_p / "ds_var_res_no_fp"
            for i in range(6):
                fnum = 1000 + i
                fdir = ds_vrfp / f"abcd1234-{fnum}"
                tm_lo = np.full((40, 80, 3), 85 + i * 5, dtype=np.uint8)
                tl_b, tl_sha = _save_png_bytes(fdir / "base" / "tonemapped.png", tm_lo, mode="RGB")
                if i == 5:
                    tm_hi = np.full((64, 128, 3), 85 + i * 5, dtype=np.uint8)
                    th_b, th_sha = _save_png_bytes(fdir / "hi" / "tonemapped.png", tm_hi, mode="RGB")
                    (fdir / "hi" / "dynamic_mask.png").write_bytes(dm_128_ok)
                    hi_map = {
                        "tonemapped": {"file": "hi/tonemapped.png", "bytes": th_b, "sha256": th_sha},  # no explicit size!
                        "dynamic_mask": {"file": "hi/dynamic_mask.png", "size": [128, 64], "bytes": len(dm_128_ok), "sha256": hashlib.sha256(dm_128_ok).hexdigest()},
                    }
                else:
                    tm_hi = np.full((80, 160, 3), 85 + i * 5, dtype=np.uint8)
                    th_b, th_sha = _save_png_bytes(fdir / "hi" / "tonemapped.png", tm_hi, mode="RGB")
                    (fdir / "hi" / "dynamic_mask.png").write_bytes(healthy_dm)
                    hi_map = {
                        "tonemapped": {"file": "hi/tonemapped.png", "size": [160, 80], "bytes": th_b, "sha256": th_sha},
                        "dynamic_mask": {"file": "hi/dynamic_mask.png", "size": [160, 80], "bytes": len(healthy_dm), "sha256": hashlib.sha256(healthy_dm).hexdigest()},
                    }
                (fdir / "frame.json").write_text(json.dumps({
                    "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                    "tiers": {
                        "base": {"tonemapped": {"file": "base/tonemapped.png", "size": [80, 40], "bytes": tl_b, "sha256": tl_sha}},
                        "hi": hi_map,
                    },
                }), encoding="utf-8")
            res_vrfp = _run_g1_all_formats(ds_vrfp, td_p / "pack_vrfp")
            for kind, g1 in res_vrfp.items():
                self.assertEqual(g1["status"], "PASS", (kind, g1))

            # 26. Corresponding-eye primary tonemapped MUST take precedence over auxiliary channels
            #     (ui_layer.png / thumbnail.png) for BOTH listed and unlisted masks, left & right eyes (dir/tar/tar.gz):
            #     (a) Leak prevention: frame 1000 has 160x80 tonemapped (no size) + 128x64 aux (ui_layer or thumbnail)
            #         + 128x64 zero mask (listed or unlisted) -> 1000 isolated & 1001 zero mask caught!
            ui_128 = np.zeros((64, 128, 4), dtype=np.uint8)
            ui_128[:8, :16] = [255, 255, 255, 128]
            thumb_128 = np.full((64, 128, 3), 120, dtype=np.uint8)

            for aux_kind, dm_listed, is_right_eye, rev_frames in (
                ("ui_layer", True, False, False),
                ("thumbnail", True, False, False),
                ("thumbnail", False, False, False),
                ("thumbnail", True, False, True),
                ("ui_layer", True, True, False),
            ):
                tag = f"{aux_kind}_{'L' if dm_listed else 'U'}_{'R' if is_right_eye else 'L'}_{'rev' if rev_frames else 'fwd'}"
                ds_aux = td_p / f"ds_aux_primary_{tag}"
                tm_ch = "right_tonemapped" if is_right_eye else "tonemapped"
                dm_ch = "right_dynamic_mask" if is_right_eye else "dynamic_mask"
                ui_ch = "right_ui_layer" if is_right_eye else "ui_layer"
                frame_indices = [2, 1, 0] if rev_frames else [0, 1, 2]
                for i in frame_indices:
                    fnum = 1000 + i
                    fdir = ds_aux / f"abcd1234-{fnum}"
                    tm_hi = np.full((80, 160, 3), 85 + i * 5, dtype=np.uint8)
                    th_b, th_sha = _save_png_bytes(fdir / "160x80" / f"{tm_ch}.png", tm_hi, mode="RGB")
                    tm_ent = {"file": f"160x80/{tm_ch}.png", "bytes": th_b, "sha256": th_sha}
                    if i != 0:
                        tm_ent["size"] = [160, 80]
                    tier_map = {tm_ch: tm_ent}
                    if i == 0:
                        if aux_kind == "ui_layer":
                            ab, asha = _save_png_bytes(fdir / "160x80" / f"{ui_ch}.png", ui_128, mode="RGBA")
                            tier_map[ui_ch] = {"file": f"160x80/{ui_ch}.png", "bytes": ab, "sha256": asha}
                        else:
                            ab, asha = _save_png_bytes(fdir / "160x80" / "thumbnail.png", thumb_128, mode="RGB")
                            tier_map["thumbnail"] = {"file": "160x80/thumbnail.png", "bytes": ab, "sha256": asha}
                        (fdir / "160x80" / f"{dm_ch}.png").write_bytes(dm_128_zero)
                        if dm_listed:
                            tier_map[dm_ch] = {
                                "file": f"160x80/{dm_ch}.png", "bytes": len(dm_128_zero),
                                "sha256": hashlib.sha256(dm_128_zero).hexdigest(),
                            }
                    elif i == 1:
                        (fdir / "160x80" / f"{dm_ch}.png").write_bytes(zero_dm)
                    else:
                        (fdir / "160x80" / f"{dm_ch}.png").write_bytes(healthy_dm)
                        tier_map[dm_ch] = {
                            "file": f"160x80/{dm_ch}.png", "size": [160, 80],
                            "bytes": len(healthy_dm), "sha256": hashlib.sha256(healthy_dm).hexdigest(),
                        }
                    (fdir / "frame.json").write_text(json.dumps({
                        "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                        "tiers": {"160x80": tier_map},
                    }), encoding="utf-8")
                res_aux = _run_g1_all_formats(ds_aux, td_p / f"pack_aux_{tag}")
                for kind, g1 in res_aux.items():
                    self.assertEqual(g1["status"], "FAIL", (tag, kind, g1))
                    self.assertAlmostEqual(g1["dynamic_mask_baselines"][f"{dm_ch}@160x80"], 0.025, places=6)
                    self.assertIn("dynamic_mask_ambiguous_tier", g1["frame_issues"].get("abcd1234-1000", []), (tag, kind, g1))
                    self.assertEqual(g1["frame_issues"].get("abcd1234-1001"), ["dynamic_mask_all_zero"], (tag, kind, g1))

            #     (b) Zero false positive: thumbnail.png carries explicit size=[128, 64] while 160x80 tonemapped
            #         and 160x80 healthy mask have no explicit size -> tonemapped IHDR still wins -> PASS (dir/tar/tar.gz)!
            ds_thumb_fp = td_p / "ds_thumb_size_no_fp"
            for i in range(3):
                fnum = 1000 + i
                fdir = ds_thumb_fp / f"abcd1234-{fnum}"
                tm_hi = np.full((80, 160, 3), 85 + i * 5, dtype=np.uint8)
                th_b, th_sha = _save_png_bytes(fdir / "160x80" / "tonemapped.png", tm_hi, mode="RGB")
                (fdir / "160x80" / "dynamic_mask.png").write_bytes(healthy_dm)
                tier_map = {
                    "tonemapped": {"file": "160x80/tonemapped.png", "bytes": th_b, "sha256": th_sha},
                    "dynamic_mask": {"file": "160x80/dynamic_mask.png", "bytes": len(healthy_dm), "sha256": hashlib.sha256(healthy_dm).hexdigest()},
                }
                if i == 0:
                    ab, asha = _save_png_bytes(fdir / "160x80" / "thumbnail.png", thumb_128, mode="RGB")
                    tier_map["thumbnail"] = {"file": "160x80/thumbnail.png", "size": [128, 64], "bytes": ab, "sha256": asha}
                (fdir / "frame.json").write_text(json.dumps({
                    "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                    "tiers": {"160x80": tier_map},
                }), encoding="utf-8")
            res_tfp = _run_g1_all_formats(ds_thumb_fp, td_p / "pack_tfp")
            for kind, g1 in res_tfp.items():
                self.assertEqual(g1["status"], "PASS", (kind, g1))

            #     (c) Single-pass zero-duplicate header read check: 3 no-size frames read tonemapped header once each (3 reads total, not 6!)
            orig_hdr = aa._read_png_header_33
            hdr_calls = []

            def _spy_hdr(src, rel_p):
                hdr_calls.append((src[1], rel_p))
                return orig_hdr(src, rel_p)

            try:
                aa._read_png_header_33 = _spy_hdr
                g1_once = aa.evaluate_grt1_png_alpha(da.discover_frames([ds_thumb_fp], []))
            finally:
                aa._read_png_header_33 = orig_hdr
            self.assertEqual(g1_once["status"], "PASS", g1_once)
            self.assertEqual(len(hdr_calls), 3, hdr_calls)

            # 27. Auxiliary thumbnail sharing a primary filename (160x80/thumb/tonemapped.png or
            #     160x80/thumb/right_tonemapped.png) MUST NEVER override or relax canonical primary
            #     tonemapped/right_tonemapped dimensions (full strict CLI across dir/tar/tar.gz):
            #     - Leakage checks: both left & right eyes, thumbnail with/without explicit size,
            #       frame 1000 128x64 zero mask listed/unlisted -> exit 1, median 2.5%,
            #       frame 1000 dynamic_mask_ambiguous_tier & frame 1001 dynamic_mask_all_zero annotated.
            #     - Reverse control: all 12 frames healthy 160x80 masks + frame 1000 thumbnail at
            #       160x80/thumb/[right_]tonemapped.png with size=[128, 64] -> exit 0, PASS, median 5.0%, 0 flagged.
            ds_far_mono = td_p / "ds_far_mono_r11"
            _build_clean_redteam_dataset(ds_far_mono, n_frames=12, hi_size=(160, 80), seed_offset=410, cam_origin=(50000.0, 1.5, 50000.0))
            cat_mono = td_p / "cat_mono_r11.json"
            aa.build_catalog_index([ds_far_mono], out_path=cat_mono)

            ds_far_stereo = td_p / "ds_far_stereo_r11"
            _build_clean_redteam_dataset(ds_far_stereo, n_frames=12, hi_size=(160, 80), seed_offset=510, stereo=True, cam_origin=(60000.0, 1.5, 60000.0))
            cat_stereo = td_p / "cat_stereo_r11.json"
            aa.build_catalog_index([ds_far_stereo], out_path=cat_stereo)

            for is_right_eye, thumb_has_size, dm0_listed in (
                (False, False, True),
                (False, True, False),
                (True, False, True),
                (True, True, False),
            ):
                r11_tag = f"{'R' if is_right_eye else 'L'}_sz{int(thumb_has_size)}_lst{int(dm0_listed)}"
                ds_r11 = td_p / f"ds_r11_leak_{r11_tag}"
                _build_clean_redteam_dataset(ds_r11, n_frames=12, hi_size=(160, 80), seed_offset=70, stereo=is_right_eye)
                tm_ch = "right_tonemapped" if is_right_eye else "tonemapped"
                dm_ch = "right_dynamic_mask" if is_right_eye else "dynamic_mask"
                cat_use = cat_stereo if is_right_eye else cat_mono
                for i in range(3):
                    fdir = ds_r11 / f"abcd1234-{1000 + i}"
                    fj_p = fdir / "frame.json"
                    fj = json.loads(fj_p.read_text(encoding="utf-8"))
                    tmap = fj["tiers"]["160x80"]
                    if i == 0:
                        tmap[tm_ch].pop("size", None)
                        tb, tsha = _save_png_bytes(fdir / "160x80" / "thumb" / f"{tm_ch}.png", thumb_128, mode="RGB")
                        thumb_ent = {"file": f"160x80/thumb/{tm_ch}.png", "bytes": tb, "sha256": tsha}
                        if thumb_has_size:
                            thumb_ent["size"] = [128, 64]
                        tmap["thumbnail"] = thumb_ent
                        (fdir / "160x80" / f"{dm_ch}.png").write_bytes(dm_128_zero)
                        if dm0_listed:
                            tmap[dm_ch] = {
                                "file": f"160x80/{dm_ch}.png", "bytes": len(dm_128_zero),
                                "sha256": hashlib.sha256(dm_128_zero).hexdigest(),
                            }
                    elif i == 1:
                        (fdir / "160x80" / f"{dm_ch}.png").write_bytes(zero_dm)
                    else:
                        (fdir / "160x80" / f"{dm_ch}.png").write_bytes(healthy_dm)
                        tmap[dm_ch] = {
                            "file": f"160x80/{dm_ch}.png", "size": [160, 80],
                            "bytes": len(healthy_dm), "sha256": hashlib.sha256(healthy_dm).hexdigest(),
                        }
                    fj_p.write_text(json.dumps(fj), encoding="utf-8")

                for kind, path in _pack_variants(ds_r11, td_p / f"pack_r11_{r11_tag}"):
                    out_ann = td_p / f"ann_r11_{r11_tag}_{kind.replace('.', '_')}.json"
                    out_rep = td_p / f"rep_r11_{r11_tag}_{kind.replace('.', '_')}.json"
                    proc = subprocess.run(
                        [
                            sys.executable, str(HERE / "adversarial_audit.py"), str(path),
                            "--catalog-index", str(cat_use), "--require-catalog-index",
                            "--write-annotations", str(out_ann), "--json", str(out_rep),
                        ],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(proc.returncode, 1, (r11_tag, kind, proc.stdout, proc.stderr))
                    rep_doc = json.loads(out_rep.read_text(encoding="utf-8"))
                    g1_doc = rep_doc["gates"]["G-RT1_png_alpha_blackblock"]
                    self.assertEqual(g1_doc["status"], "FAIL", (r11_tag, kind, g1_doc))
                    self.assertAlmostEqual(g1_doc["dynamic_mask_baselines"][f"{dm_ch}@160x80"], 0.025, places=6)
                    self.assertIn("dynamic_mask_ambiguous_tier", g1_doc["frame_issues"].get("abcd1234-1000", []), (r11_tag, kind, g1_doc))
                    self.assertEqual(g1_doc["frame_issues"].get("abcd1234-1001"), ["dynamic_mask_all_zero"], (r11_tag, kind, g1_doc))
                    ann_doc = qa.load_quality_annotations(out_ann)
                    by_name = {fr["name"]: fr for fr in ann_doc["frames"]}
                    self.assertFalse(by_name["abcd1234-1000"]["pass"], (r11_tag, kind, by_name["abcd1234-1000"]))
                    self.assertIn("dynamic_mask_dropout", by_name["abcd1234-1000"]["flags"])
                    self.assertFalse(by_name["abcd1234-1001"]["pass"], (r11_tag, kind, by_name["abcd1234-1001"]))
                    self.assertIn("dynamic_mask_dropout", by_name["abcd1234-1001"]["flags"])
                    self.assertTrue(by_name["abcd1234-1002"]["pass"], (r11_tag, kind, by_name["abcd1234-1002"]))

            # Reverse control: 12 healthy 160x80 masks + frame 1000 thumbnail at thumb/[right_]tonemapped.png with size=[128,64] -> PASS!
            for is_right_eye in (False, True):
                rc_tag = "R" if is_right_eye else "L"
                ds_rc = td_p / f"ds_r11_revctrl_{rc_tag}"
                _build_clean_redteam_dataset(ds_rc, n_frames=12, hi_size=(160, 80), seed_offset=90, stereo=is_right_eye)
                tm_ch = "right_tonemapped" if is_right_eye else "tonemapped"
                dm_ch = "right_dynamic_mask" if is_right_eye else "dynamic_mask"
                cat_use = cat_stereo if is_right_eye else cat_mono
                for i in range(12):
                    fdir = ds_rc / f"abcd1234-{1000 + i}"
                    fj_p = fdir / "frame.json"
                    fj = json.loads(fj_p.read_text(encoding="utf-8"))
                    tmap = fj["tiers"]["160x80"]
                    (fdir / "160x80" / f"{dm_ch}.png").write_bytes(healthy_dm)
                    tmap[dm_ch] = {
                        "file": f"160x80/{dm_ch}.png", "size": [160, 80],
                        "bytes": len(healthy_dm), "sha256": hashlib.sha256(healthy_dm).hexdigest(),
                    }
                    if i == 0:
                        tmap[tm_ch].pop("size", None)
                        tb, tsha = _save_png_bytes(fdir / "160x80" / "thumb" / f"{tm_ch}.png", thumb_128, mode="RGB")
                        tmap["thumbnail"] = {
                            "file": f"160x80/thumb/{tm_ch}.png", "size": [128, 64], "bytes": tb, "sha256": tsha,
                        }
                    fj_p.write_text(json.dumps(fj), encoding="utf-8")
                for kind, path in _pack_variants(ds_rc, td_p / f"pack_r11_rc_{rc_tag}"):
                    out_ann = td_p / f"ann_r11_rc_{rc_tag}_{kind.replace('.', '_')}.json"
                    out_rep = td_p / f"rep_r11_rc_{rc_tag}_{kind.replace('.', '_')}.json"
                    proc = subprocess.run(
                        [
                            sys.executable, str(HERE / "adversarial_audit.py"), str(path),
                            "--catalog-index", str(cat_use), "--require-catalog-index",
                            "--write-annotations", str(out_ann), "--json", str(out_rep),
                        ],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(proc.returncode, 0, (rc_tag, kind, proc.stdout, proc.stderr))
                    rep_doc = json.loads(out_rep.read_text(encoding="utf-8"))
                    self.assertEqual(rep_doc["verdict"], "PASS", (rc_tag, kind, rep_doc.get("failed_gates")))
                    g1_doc = rep_doc["gates"]["G-RT1_png_alpha_blackblock"]
                    self.assertEqual(g1_doc["status"], "PASS", (rc_tag, kind, g1_doc))
                    self.assertAlmostEqual(g1_doc["dynamic_mask_baselines"][f"{dm_ch}@160x80"], 0.05, places=6)
                    ann_doc = qa.load_quality_annotations(out_ann)
                    self.assertEqual(ann_doc["dataset"]["failed_gates"], [], (rc_tag, kind, ann_doc["dataset"]))
                    self.assertEqual(ann_doc["dataset"]["flagged_frames"], 0, (rc_tag, kind, ann_doc["dataset"]))
                    self.assertTrue(all(fr["pass"] and fr["flags"] == [] for fr in ann_doc["frames"]))

            # 28. Right-eye filename fallback consistency: non-aux key stereo_rgb -> right_tonemapped.png (128x64)
            #     with left tonemapped (160x80) and unlisted right_dynamic_mask.png (128x64) -> G-RT1 PASS (0 conflicts)!
            ds_srgb = td_p / "ds_r11_stereo_rgb_fname"
            for i in range(3):
                fnum = 1000 + i
                fdir = ds_srgb / f"abcd1234-{fnum}"
                tm_l = np.full((80, 160, 3), 85 + i * 5, dtype=np.uint8)
                tm_r = np.full((64, 128, 3), 95 + i * 5, dtype=np.uint8)
                lb, lsha = _save_png_bytes(fdir / "160x80" / "tonemapped.png", tm_l, mode="RGB")
                rb, rsha = _save_png_bytes(fdir / "160x80" / "right_tonemapped.png", tm_r, mode="RGB")
                (fdir / "160x80" / "right_dynamic_mask.png").write_bytes(dm_128_ok)
                (fdir / "frame.json").write_text(json.dumps({
                    "job": "abcd12345678", "frame": fnum, "segment": "burst-01",
                    "tiers": {
                        "160x80": {
                            "tonemapped": {"file": "160x80/tonemapped.png", "bytes": lb, "sha256": lsha},
                            "stereo_rgb": {"file": "160x80/right_tonemapped.png", "bytes": rb, "sha256": rsha},
                        },
                    },
                }), encoding="utf-8")
            res_srgb = _run_g1_all_formats(ds_srgb, td_p / "pack_r11_srgb")
            for kind, g1 in res_srgb.items():
                self.assertEqual(g1["status"], "PASS", (kind, g1))
                self.assertAlmostEqual(g1["dynamic_mask_baselines"]["right_dynamic_mask@160x80"], 410 / (128 * 64), places=5)

            # 29. Canonical primary channel key (tonemapped / right_tonemapped) named preview.png / right_preview.png
            #     on a non-WxH tier ("hi") MUST NOT be filtered out by aux filename heuristics!
            #     Full strict CLI across dir/.tar/.tar.gz for both mono (left) and stereo (right), with & without explicit size.
            for is_right_eye, keep_tm_size in ((False, True), (False, False), (True, True)):
                p_tag = f"{'R' if is_right_eye else 'L'}_sz{int(keep_tm_size)}"
                ds_prev = td_p / f"ds_r12_prim_preview_{p_tag}"
                _build_clean_redteam_dataset(ds_prev, n_frames=12, hi_size=(160, 80), seed_offset=110, stereo=is_right_eye)
                dm_ch = "right_dynamic_mask" if is_right_eye else "dynamic_mask"
                cat_use = cat_stereo if is_right_eye else cat_mono
                for i in range(12):
                    fdir = ds_prev / f"abcd1234-{1000 + i}"
                    fj_p = fdir / "frame.json"
                    fj = json.loads(fj_p.read_text(encoding="utf-8"))
                    old_hi = fj["tiers"].pop("160x80")
                    hi_dir = fdir / "hi"
                    hi_dir.mkdir(parents=True, exist_ok=True)
                    new_hi = {}
                    # Move canonical primary tonemapped -> hi/preview.png (and right_tonemapped -> hi/right_preview.png)
                    src_l = fdir / old_hi["tonemapped"]["file"]
                    dst_l = hi_dir / "preview.png"
                    dst_l.write_bytes(src_l.read_bytes())
                    src_l.unlink()
                    l_ent = dict(old_hi["tonemapped"])
                    l_ent["file"] = "hi/preview.png"
                    if not keep_tm_size:
                        l_ent.pop("size", None)
                    new_hi["tonemapped"] = l_ent
                    # Keep depth EXR on hi tier (without explicit size) so G-RT2/G-RT8 stay valid for full CLI
                    for dkey in ("depth", "right_depth"):
                        if dkey in old_hi:
                            src_d = fdir / old_hi[dkey]["file"]
                            dst_d = hi_dir / src_d.name
                            dst_d.write_bytes(src_d.read_bytes())
                            src_d.unlink()
                            d_ent = dict(old_hi[dkey])
                            d_ent["file"] = f"hi/{dst_d.name}"
                            d_ent.pop("size", None)
                            new_hi[dkey] = d_ent
                    if is_right_eye and "right_tonemapped" in old_hi:
                        src_r = fdir / old_hi["right_tonemapped"]["file"]
                        dst_r = hi_dir / "right_preview.png"
                        dst_r.write_bytes(src_r.read_bytes())
                        src_r.unlink()
                        r_ent = dict(old_hi["right_tonemapped"])
                        r_ent["file"] = "hi/right_preview.png"
                        if not keep_tm_size:
                            r_ent.pop("size", None)
                        new_hi["right_tonemapped"] = r_ent
                    # Clean up remaining unused files under old 160x80/ directory
                    shutil.rmtree(fdir / "160x80", ignore_errors=True)
                    if i == 0:
                        (hi_dir / f"{dm_ch}.png").write_bytes(dm_128_zero)
                        new_hi[dm_ch] = {
                            "file": f"hi/{dm_ch}.png", "size": [128, 64],
                            "bytes": len(dm_128_zero), "sha256": hashlib.sha256(dm_128_zero).hexdigest(),
                        }
                    elif i == 1:
                        (hi_dir / f"{dm_ch}.png").write_bytes(zero_dm)
                    elif i == 2:
                        (hi_dir / f"{dm_ch}.png").write_bytes(healthy_dm)
                        new_hi[dm_ch] = {
                            "file": f"hi/{dm_ch}.png", "size": [160, 80],
                            "bytes": len(healthy_dm), "sha256": hashlib.sha256(healthy_dm).hexdigest(),
                        }
                    fj["tiers"]["hi"] = new_hi
                    fj_p.write_text(json.dumps(fj), encoding="utf-8")

                for kind, path in _pack_variants(ds_prev, td_p / f"pack_r12_{p_tag}"):
                    out_ann = td_p / f"ann_r12_{p_tag}_{kind.replace('.', '_')}.json"
                    out_rep = td_p / f"rep_r12_{p_tag}_{kind.replace('.', '_')}.json"
                    proc = subprocess.run(
                        [
                            sys.executable, str(HERE / "adversarial_audit.py"), str(path),
                            "--catalog-index", str(cat_use), "--require-catalog-index",
                            "--write-annotations", str(out_ann), "--json", str(out_rep),
                        ],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(proc.returncode, 1, (p_tag, kind, proc.stdout, proc.stderr))
                    rep_doc = json.loads(out_rep.read_text(encoding="utf-8"))
                    g1_doc = rep_doc["gates"]["G-RT1_png_alpha_blackblock"]
                    self.assertEqual(g1_doc["status"], "FAIL", (p_tag, kind, g1_doc))
                    self.assertAlmostEqual(g1_doc["dynamic_mask_baselines"][f"{dm_ch}@hi"], 0.025, places=6)
                    self.assertIn("dynamic_mask_ambiguous_tier", g1_doc["frame_issues"].get("abcd1234-1000", []), (p_tag, kind, g1_doc))
                    self.assertEqual(g1_doc["frame_issues"].get("abcd1234-1001"), ["dynamic_mask_all_zero"], (p_tag, kind, g1_doc))
                    ann_doc = qa.load_quality_annotations(out_ann)
                    by_name = {fr["name"]: fr for fr in ann_doc["frames"]}
                    self.assertFalse(by_name["abcd1234-1000"]["pass"], (p_tag, kind, by_name["abcd1234-1000"]))
                    self.assertIn("dynamic_mask_dropout", by_name["abcd1234-1000"]["flags"])
                    self.assertFalse(by_name["abcd1234-1001"]["pass"], (p_tag, kind, by_name["abcd1234-1001"]))
                    self.assertIn("dynamic_mask_dropout", by_name["abcd1234-1001"]["flags"])
                    self.assertTrue(by_name["abcd1234-1002"]["pass"], (p_tag, kind, by_name["abcd1234-1002"]))


if __name__ == "__main__":
    unittest.main()
