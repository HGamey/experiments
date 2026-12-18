"""Unit tests for dataset/gi_gles_replay.py and GLES Genshin release_manifest compatibility."""
import argparse
import csv
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import capture_run  # noqa: E402
import gi_gles_replay as mod  # noqa: E402
import read_frame  # noqa: E402
import release_manifest  # noqa: E402


def _make_raw(w, h, channel, seed=1):
    buf = bytearray(w * h * 4)
    for y in range(h):
        for x in range(w):
            off = (y * w + x) * 4
            if channel == "depth":
                # Standard-Z GLES depth in [0.90, 0.99]
                val = int((0.90 + 0.08 * ((x + y + seed) % 17) / 16.0) * 16777215)
                struct.pack_into("<I", buf, off, val & 0xFFFFFF)
            elif channel == "motion_vectors":
                # A2R10G10B10_UNORM around zero point 509
                r = 509 + ((seed + x) % 5)
                g = 509 - ((seed + y) % 3)
                b = 0
                word = ((r & 1023) << 20) | ((g & 1023) << 10) | (b & 1023)
                struct.pack_into("<I", buf, off, word)
            elif channel == "lit_hdr":
                struct.pack_into("<I", buf, off, (100 + ((x + y) & 0xFF)) | ((120 + (y & 0xFF)) << 11) | (60 << 22))
            else:
                buf[off] = (30 + x * 7 + seed * 3) & 0xFF
                buf[off + 1] = (60 + y * 9 + seed * 5) & 0xFF
                buf[off + 2] = (90 + (x + y) * 5) & 0xFF
                buf[off + 3] = 4 if channel == "material" else 255
    return bytes(buf)


class GiGlesReplayUnitTests(unittest.TestCase):
    def test_parse_heights_and_channels(self):
        self.assertEqual(mod.parse_heights("1440,540,720,1080,540"), (540, 720, 1080, 1440))
        with self.assertRaises(ValueError):
            mod.parse_heights("")
        with self.assertRaises(ValueError):
            mod.parse_heights("32")

        names, roles, fmts = mod.parse_channels("default")
        self.assertEqual(names, mod.DEFAULT_CHANNELS)
        self.assertEqual(roles["v0"], "motion_vectors")
        self.assertEqual(roles["g3"], "depth")
        self.assertEqual(fmts["motion_vectors"], "A2R10G10B10_UNORM")

        all_names, all_roles, _ = mod.parse_channels("all")
        self.assertIn("hdr", all_names)
        self.assertEqual(all_roles["l0"], "lit_hdr")

        light_names, _, _ = mod.parse_channels("tone,light,depth")
        self.assertEqual(light_names, ("tone", "hdr", "depth"))

        with self.assertRaises(ValueError):
            mod.parse_channels("depth,mv")  # missing tone
        with self.assertRaises(ValueError):
            mod.parse_channels("tone,bogus")

    def test_parse_raw_name(self):
        self.assertEqual(
            mod.parse_raw_name("f0000002046_replay_v_a0_1206x540.raw"),
            (2046, "v0", "motion_vectors", 1206, 540),
        )
        self.assertEqual(
            mod.parse_raw_name("f0000002046_replay_g_a3_3216x1440.raw"),
            (2046, "g3", "depth", 3216, 1440),
        )
        with self.assertRaises(ValueError):
            mod.parse_raw_name("f0000002046_replay_m_a0_1206x540.raw")
        with self.assertRaises(ValueError):
            mod.parse_raw_name("f0000002046_replay_t_a0_0x540.raw")

    def test_validate_native_compare(self):
        good = {
            "gl_errors": 0,
            "compare": {k: {"byte_identical": True, "diff_bytes": 0} for k in mod.REQUIRED_COMPARE_KEYS},
        }
        ok, err = mod.validate_native_compare(good)
        self.assertTrue(ok)
        self.assertIsNone(err)

        bad_err = dict(good, gl_errors=1)
        ok, err = mod.validate_native_compare(bad_err)
        self.assertFalse(ok)
        self.assertIn("gl_errors=1", err)

        bad_stage = {
            "gl_errors": 0,
            "compare": {
                k: {"byte_identical": (k != "gi_gbuf_depth")}
                for k in mod.REQUIRED_COMPARE_KEYS
            },
        }
        ok, err = mod.validate_native_compare(bad_stage)
        self.assertFalse(ok)
        self.assertIn("gi_gbuf_depth", err)

    def test_parse_screen_height_pref(self):
        xml = '<map><int name="Screenmanager Resolution Height" value="860" /></map>'
        self.assertEqual(mod.parse_screen_height_pref(xml), 860)
        self.assertIsNone(mod.parse_screen_height_pref("<map/>"))

    def test_preview_grid_and_offset(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "f0000000001_replay_t_a0_64x32.raw"
            p.write_bytes(_make_raw(64, 32, "tonemapped", seed=3))
            g = mod.sample_preview_grid(p, 64, 32, "tonemapped")
            self.assertEqual(len(g), 32 * 16)
            self.assertGreater(max(g), min(g))
            self.assertEqual(mod.grid_rmse(g, g, "tonemapped"), 0.0)
            self.assertEqual(mod.best_grid_offset(g, g), [0, 0])

    def test_release_manifest_roundtrip_and_fail_closed(self):
        """End-to-end synthetic 2-tier 6-channel GLES Genshin burst -> release_manifest + read_frame."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "a1b2c3d4e5f6"
            root.mkdir()
            names, roles, fmts = mod.parse_channels("default")
            tiers = [(32, 16), (64, 32)]
            heights = [16, 32]
            run = capture_run.CaptureRun.open(
                out_root=root,
                prefix="gi_gles",
                script="gi_gles_replay.py",
                package=mod.PACKAGE,
                device_parent="/storage/emulated/0/Android/data/com.miHoYo.Yuanshen/files",
                device_prefix="gg",
                allow_empty_dir=False,
                metadata={"heights": heights, "channels": list(names)},
            )
            local = run.reserve_segment_dir("burst")
            frames_meta = []
            idx_rows = []
            t0 = 1_000_000_000
            for seq, fnum in enumerate((100, 101)):
                t_ns = t0 + seq * 16_666_667
                dt_ns = 16_666_667
                raw_paths = []
                raw_names = []
                for w, h in tiers:
                    for rkey, ch in roles.items():
                        sc, ai = rkey[0], rkey[1]
                        fname = f"f{fnum:010d}_replay_{sc}_a{ai}_{w}x{h}.raw"
                        p = local / fname
                        p.write_bytes(_make_raw(w, h, ch, seed=fnum))
                        raw_paths.append(p)
                        raw_names.append(fname)
                mname = f"f{fnum:010d}.replay.json"
                mpath = local / mname
                mpath.write_text(
                    json.dumps({
                        "frame": fnum,
                        "present_ns": t_ns,
                        "interval_ns": dt_ns,
                        "wall_ns": 1_797_600_000_000_000_000 + seq * dt_ns,
                        "fence_ok": True,
                        "native_size": [1920, 860],
                        "row_order": "bottom_first",
                        "gl_errors": 0,
                        "files": raw_names,
                    }),
                    encoding="utf-8",
                )
                digests = run.record_frame(fnum, segment="burst", replay_path=mpath, raw_paths=raw_paths)
                frames_meta.append({"frame": fnum, "present_ns": t_ns, "interval_ns": dt_ns, "files": digests})
                idx_rows.append([seq, fnum, t_ns, dt_ns, 0, mname, 1000])

            csv_path = local / "index.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                wcsv = csv.writer(f)
                wcsv.writerow(["seq", "frame", "t_ns", "dt_ns", "gap_before", "file", "write_us"])
                wcsv.writerows(idx_rows)
            run.set_clock(csv_path)
            run.finalize(ok=True)
            report = {
                "package": mod.PACKAGE,
                "scene": "hm43-grass-pan",
                "height_tiers": heights,
                "channels": list(names),
                "attachment_roles": roles,
                "channel_formats": fmts,
                "row_order": "bottom_first",
                "samples": 1,
                "pass_signature": mod.DEFAULT_SIG,
                "source_size": [1920, 860],
                "burst": {"requested": 2, "captured": 2, "first_frame": 100, "last_frame": 101},
                "frames": frames_meta,
                "restored": True,
                "error": None,
            }
            run.write_report(report)
            run.close()

            args = argparse.Namespace(
                job=[str(root)],
                run_ids=None,
                scene=None,
                template=None,
                out=Path(td) / "dataset-manifest.json",
                render_description=None,
                dedupe=None,
                exclude=None,
                include_rejected=False,
                keep_composited_ui=False,
                max_gap_s=2.0,
                workers=1,
            )
            tpl = {
                "dataset": {"name": "gi-hm43-test", "version": "1.0.0"},
                "title": "HM4.3 Test",
                "description": "test",
                "labels": {"game_id": mod.PACKAGE},
                "channels": list(roles.values()),
            }
            tpl_path = Path(td) / "tpl.json"
            tpl_path.write_text(json.dumps(tpl), encoding="utf-8")
            args.template = tpl_path

            release_manifest.make_manifest(args)
            manifest = json.loads(args.out.read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["frames"]), 2)
            self.assertIn("eglSwapBuffers", manifest["timing"]["present_ns"])
            f0 = manifest["frames"][0]
            t32 = f0["tiers"]["32x16"]
            self.assertEqual(set(t32.keys()), set(roles.values()))
            # Offscreen bottom_first -> no top_first tag; normal/material carry encoding docs
            for ch in roles.values():
                self.assertNotIn("row_order", t32[ch])
            self.assertIn("encoding", t32["normal"])
            self.assertIn("encoding", t32["material"])

            # Verify read_frame.decode works on every channel
            for ch, item in t32.items():
                rel = item["path"].split(":", 2)[2]
                arr = read_frame.decode(ch, item, (root / rel).read_bytes())
                self.assertEqual(arr.shape[:2], (16, 32))

            # Fail-closed check: restored=False must be refused by release_manifest
            rep_path = next(root.glob("gi_gles_*/report.json"))
            bad_rep = json.loads(rep_path.read_text(encoding="utf-8"))
            bad_rep["restored"] = False
            rep_path.write_text(json.dumps(bad_rep), encoding="utf-8")
            with self.assertRaises(ValueError):
                release_manifest.make_manifest(args)


if __name__ == "__main__":
    unittest.main()
