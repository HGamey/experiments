"""Tests for YH (UE5 Mobile Deferred, top-first a0=lit_hdr / a4=depth) release pipeline support."""

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import read_frame  # noqa: E402
import release_images  # noqa: E402


def _pack_b10g11r11(r, g, b):
    """Pack simple positive floats (powers of 2 or 0) into B10G11R11_UFLOAT_PACK32."""
    def enc(val, mbits):
        if val <= 0.0:
            return 0
        import math
        m, e = math.frexp(val)  # val = m * 2^e, m in [0.5, 1)
        m *= 2.0
        e -= 1
        exp = max(1, min(30, e + 15))
        mant = int(round((m - 1.0) * (1 << mbits)))
        return (exp << mbits) | min((1 << mbits) - 1, mant)
    return enc(r, 6) | (enc(g, 6) << 11) | (enc(b, 5) << 22)


def _make_top_bright_hdr(w, h):
    """Top half bright (1.0), bottom half dark (0.0) in top-first row order."""
    words = np.zeros((h, w), dtype="<u4")
    words[: h // 2, :] = _pack_b10g11r11(1.0, 0.5, 0.25)
    return words.tobytes()


def _make_top_near_depth(w, h):
    """Top half near (0.8), bottom half far (0.1) in top-first row order (stencil=0)."""
    words = np.zeros((h, w), dtype="<u4")
    words[: h // 2, :] = int(0.8 * 0xFFFFFF)
    words[h // 2 :, :] = int(0.1 * 0xFFFFFF)
    return words.tobytes()


class YhReleasePipelineTests(unittest.TestCase):
    def _write_yh_job(self, root, job_id, legacy_report=False):
        job_dir = root / job_id
        seg = job_dir / "yh_replay" / "seg_1"
        seg.mkdir(parents=True)
        tiers = [(32, 16), (64, 32)]
        replay_files = []
        checks = {}
        file_digests = {}
        for w, h in tiers:
            for att, data in [("0", _make_top_bright_hdr(w, h)), ("4", _make_top_near_depth(w, h))]:
                name = f"f0000000100_replay_a{att}_{w}x{h}.raw"
                (seg / name).write_bytes(data)
                sha = hashlib.sha256(data).hexdigest()
                replay_files.append(name)
                checks[name] = {"w": w, "h": h, "bytes": len(data), "sha256": sha}
                file_digests[name] = {"bytes": len(data), "sha256": sha}
        replay_doc = {"frame": 100, "fence_ok": True, "files": replay_files, "wall_ns": 1797312430580877795}
        (seg / "replay.json").write_text(json.dumps(replay_doc), encoding="utf-8")
        if legacy_report:
            report = {
                "package": "com.hottagames.yh.laohu",
                "sig": "3c1aa2d4cfdfbccc",
                "probe": False,
                "heights": [16, 32],
                "atts": "0,4",
                "frames": [{"segment": "seg_1", "replay": replay_doc, "checks": checks}],
            }
        else:
            report = {
                "package": "com.hottagames.yh.laohu",
                "sig": "3c1aa2d4cfdfbccc",
                "pass_signature": "3c1aa2d4cfdfbccc",
                "samples": 1,
                "row_order": "top_first",
                "attachment_roles": {"0": "lit_hdr", "4": "depth"},
                "height_tiers": [16, 32],
                "heights": [16, 32],
                "atts": "0,4",
                "scene": "新手城",
                "frames": [{"segment": "seg_1", "frame": 100, "replay": replay_doc, "files": file_digests, "checks": checks}],
            }
        (job_dir / "yh_replay" / "report.json").write_text(json.dumps(report), encoding="utf-8")
        return job_dir

    def _template(self, root):
        tpl = root / "template.json"
        tpl.write_text(
            json.dumps({
                "result_id": "yh-test-v1",
                "title": "异环测试",
                "labels": {"game_id": "com.hottagames.yh.laohu"},
                "dataset": {"name": "异环新手城", "version": "20261215", "purpose": "多档原生重渲染"},
                "limitations": ["仅主 3D pass Lit HDR + Depth"],
            }),
            encoding="utf-8",
        )
        return tpl

    def test_yh_manifest_previews_and_top_first_decoding(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                job_dir = self._write_yh_job(root, "2da0bf3214c7", legacy_report=legacy)
                tpl = self._template(root)
                out_dir = root / "pub"
                manifest = out_dir / "dataset-manifest.json"
                cmd = [
                    sys.executable, str(HERE / "release.py"), "manifest",
                    "--template", str(tpl), "--job", str(job_dir), "--out", str(manifest),
                ]
                if legacy:
                    cmd.extend(["--scene", "新手城"])
                subprocess.run(cmd, check=True)
                doc = json.loads(manifest.read_text(encoding="utf-8"))
                self.assertEqual(doc["channels"], {
                    "lit_hdr": "B10G11R11_UFLOAT_PACK32(122)",
                    "depth": "D24_UNORM_S8_UINT(129) depth aspect",
                })
                self.assertEqual(list(doc["tiers"]), ["32x16", "64x32"])
                self.assertIn("top_first", doc["render"]["raw_layout"])
                frame = doc["frames"][0]
                for tier_members in frame["tiers"].values():
                    for ch_item in tier_members.values():
                        self.assertEqual(ch_item["row_order"], "top_first")

                # Verify read_frame.decode respects top_first (top half brighter / nearer than bottom half)
                item_hdr = frame["tiers"]["64x32"]["lit_hdr"]
                rel_hdr = item_hdr["path"].split(":", 2)[2]
                arr_hdr = read_frame.decode("lit_hdr", item_hdr, (job_dir / rel_hdr).read_bytes())
                self.assertGreater(arr_hdr[:16].mean(), arr_hdr[16:].mean() + 0.3)

                item_d = frame["tiers"]["64x32"]["depth"]
                rel_d = item_d["path"].split(":", 2)[2]
                arr_d = read_frame.decode("depth", item_d, (job_dir / rel_d).read_bytes())
                self.assertGreater(arr_d[:16].mean(), arr_d[16:].mean() + 0.5)

                # Verify release.py previews generates top-first display PNGs
                subprocess.run([
                    sys.executable, str(HERE / "release.py"), "previews",
                    "--manifest", str(manifest), "--job", str(job_dir),
                ], check=True)
                prev_hdr = np.asarray(Image.open(out_dir / "frames/2da0bf32-100/64x32.lit_hdr.original.png"))
                self.assertGreater(prev_hdr[:16].mean(), prev_hdr[16:].mean() + 80.0)
                prev_d = np.asarray(Image.open(out_dir / "frames/2da0bf32-100/64x32.depth.original.png"))
                self.assertGreater(prev_d[:16].mean(), prev_d[16:].mean() + 80.0)

                # Verify display() produces identical orientation when given already-decoded arrays (compact path)
                imgs_from_arr = release_images.display(
                    {"64x32": {"lit_hdr": item_hdr, "depth": item_d}},
                    lambda _t, c: arr_hdr if c == "lit_hdr" else arr_d,
                )
                np.testing.assert_array_equal(np.asarray(imgs_from_arr["64x32"]["lit_hdr"]), prev_hdr)
                np.testing.assert_array_equal(np.asarray(imgs_from_arr["64x32"]["depth"]), prev_d)

    def test_yh_dedupe_without_tonemapped(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            j1 = self._write_yh_job(root, "111111111111")
            j2 = self._write_yh_job(root, "222222222222")
            tpl = self._template(root)
            manifest = root / "pub" / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(j1), "--job", str(j2),
                "--dedupe", "10", "--out", str(manifest),
            ], check=True)
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(len(doc["frames"]), 1)

    def test_top_first_motion_vectors_rejected(self):
        import export_compact

        item = {
            "file": "4x2/motion_vectors.raw",
            "size": [4, 2],
            "format": "A2R10G10B10_UNORM(64)",
            "row_order": "top_first",
        }
        raw = bytes(4 * 2 * 4)
        with self.assertRaises(ValueError):
            read_frame.decode("motion_vectors", item, raw)
        with self.assertRaises(ValueError):
            release_images.display({"4x2": {"motion_vectors": item}}, lambda _t, _c: raw)
        with self.assertRaises(export_compact.ExportError):
            export_compact.motion_vectors(item, raw)

    def test_yh_burst_manifest_and_timing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "abcdef012345"
            burst = job_dir / "yh_replay" / "burst"
            burst.mkdir(parents=True)
            tiers = [(32, 16), (64, 32)]
            csv_lines = ["seq,frame,t_ns,dt_ns,gap_before,file,write_us"]
            frames_report = []
            t0 = 1_000_000_000
            dt = 200_000_000
            for idx, fnum in enumerate([500, 501, 502]):
                ts = t0 + idx * dt
                rfiles, digests = [], {}
                for w, h in tiers:
                    for att, data in [("0", _make_top_bright_hdr(w, h)), ("4", _make_top_near_depth(w, h))]:
                        name = f"f{fnum:010d}_replay_a{att}_{w}x{h}.raw"
                        (burst / name).write_bytes(data)
                        rfiles.append(name)
                        digests[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                rdoc = {
                    "frame": fnum,
                    "fence_ok": True,
                    "present_ns": ts,
                    "interval_ns": dt,
                    "wall_ns": 1797330000000000000 + idx * dt,
                    "files": rfiles,
                }
                (burst / f"f{fnum:010d}.replay.json").write_text(json.dumps(rdoc), encoding="utf-8")
                csv_lines.append(f"{idx},{fnum},{ts},{dt},0,f{fnum:010d}.replay.json,0")
                frames_report.append({"frame": fnum, "present_ns": ts, "interval_ns": dt, "files": digests})
            (burst / "index.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
            report = {
                "package": "com.hottagames.yh.laohu",
                "sig": "3c1aa2d4cfdfbccc",
                "pass_signature": "3c1aa2d4cfdfbccc",
                "samples": 1,
                "row_order": "top_first",
                "attachment_roles": {"0": "lit_hdr", "4": "depth"},
                "height_tiers": [16, 32],
                "heights": [16, 32],
                "atts": "0,4",
                "scene": "新手城连拍",
                "burst": 3,
                "frames": frames_report,
            }
            (job_dir / "yh_replay" / "report.json").write_text(json.dumps(report), encoding="utf-8")
            tpl = self._template(root)
            manifest = root / "pub" / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir), "--out", str(manifest),
            ], check=True)
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(len(doc["frames"]), 3)
            self.assertIn("timing", doc)
            self.assertEqual(len(doc["segments"]), 1)
            self.assertEqual([f["elapsed_ns"] for f in doc["frames"]], [0, dt, 2 * dt])
            self.assertTrue(all(f["tiers"]["64x32"]["lit_hdr"]["row_order"] == "top_first" for f in doc["frames"]))

    def test_yh_replay_cli_help_runs(self):
        done = subprocess.run([sys.executable, "-I", str(HERE / "yh_replay.py"), "--help"], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("--burst", done.stdout)


if __name__ == "__main__":
    unittest.main()
