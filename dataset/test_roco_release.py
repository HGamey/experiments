"""Tests for Roco Kingdom World (UE4 Mobile GLES 4-tier t_a0/l_a0/g_a3) release pipeline."""

import hashlib
import json
import math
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
import roco_replay  # noqa: E402


def _pack_b10g11r11(r, g, b):
    def enc(val, mbits):
        if val <= 0.0:
            return 0
        m, e = math.frexp(val)
        m *= 2.0
        e -= 1
        exp = max(1, min(30, e + 15))
        mant = int(round((m - 1.0) * (1 << mbits)))
        return (exp << mbits) | min((1 << mbits) - 1, mant)
    return enc(r, 6) | (enc(g, 6) << 11) | (enc(b, 5) << 22)


def _make_top_bright_rgba8(w, h):
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[: h // 2, :, :] = (220, 180, 120, 255)
    arr[h // 2 :, :, :] = (30, 50, 90, 255)
    return arr.tobytes()


def _make_top_bright_hdr(w, h):
    words = np.zeros((h, w), dtype="<u4")
    words[: h // 2, :] = _pack_b10g11r11(1.5, 0.75, 0.25)
    words[h // 2 :, :] = _pack_b10g11r11(0.125, 0.125, 0.25)
    return words.tobytes()


def _make_top_near_depth(w, h):
    words = np.zeros((h, w), dtype="<u4")
    words[: h // 2, :] = int(0.04 * 0xFFFFFF)
    words[h // 2 :, :] = int(0.001 * 0xFFFFFF)
    return words.tobytes()


class RocoReleasePipelineTests(unittest.TestCase):
    def _write_roco_job(self, root, job_id):
        job_dir = root / job_id
        seg = job_dir / "roco_replay" / "seg_1"
        seg.mkdir(parents=True)
        tiers = [(44, 20), (88, 40)]
        replay_files = []
        checks = {}
        file_digests = {}
        for w, h in tiers:
            for suffix, ch, data in [
                ("t_a0", "tonemapped", _make_top_bright_rgba8(w, h)),
                ("l_a0", "lit_hdr", _make_top_bright_hdr(w, h)),
                ("g_a3", "depth", _make_top_near_depth(w, h)),
            ]:
                name = f"f0000000900_replay_{suffix}_{w}x{h}.raw"
                p = seg / name
                p.write_bytes(data)
                roco_replay.check_raw(p, w, h, ch)
                sha = hashlib.sha256(data).hexdigest()
                replay_files.append(name)
                checks[name] = {"channel": ch, "w": w, "h": h, "bytes": len(data), "sha256": sha}
                file_digests[name] = {"bytes": len(data), "sha256": sha}
        replay_doc = {
            "frame": 900,
            "fence_ok": True,
            "wall_ns": 1797316186855757467,
            "native_size": [44, 20],
            "row_order": "top_first",
            "files": replay_files,
        }
        (seg / "replay.json").write_text(json.dumps(replay_doc), encoding="utf-8")
        report = {
            "package": roco_replay.PACKAGE,
            "sig": roco_replay.DEFAULT_SIG,
            "pass_signature": roco_replay.DEFAULT_SIG,
            "api": "gles",
            "samples": 4,
            "row_order": "top_first",
            "attachment_roles": dict(roco_replay.ATTACHMENT_ROLES),
            "height_tiers": [20, 40],
            "heights": [20, 40],
            "scene": "新手湖",
            "frames": [{
                "segment": "seg_1",
                "frame": 900,
                "replay": replay_doc,
                "files": file_digests,
                "checks": checks,
            }],
        }
        (job_dir / "roco_replay" / "report.json").write_text(json.dumps(report), encoding="utf-8")
        return job_dir

    def test_roco_manifest_previews_and_decoding(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_dir = self._write_roco_job(root, "a1b2c3d4e5f6")
            tpl = root / "template.json"
            tpl.write_text(json.dumps({
                "result_id": "roco-test-v1",
                "title": "洛克王国世界测试",
                "labels": {"game_id": "com.tencent.nrc"},
                "dataset": {"name": "洛克王国世界新手湖", "version": "20261215", "purpose": "GLES四档原生重渲染"},
                "limitations": ["UE4 Mobile Forward+4xMSAA，三通道(tonemapped/lit_hdr/depth)"],
            }), encoding="utf-8")
            out_dir = root / "pub"
            manifest = out_dir / "dataset-manifest.json"
            subprocess.run([
                sys.executable, str(HERE / "release.py"), "manifest",
                "--template", str(tpl), "--job", str(job_dir), "--out", str(manifest),
            ], check=True)
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(list(doc["tiers"]), ["44x20", "88x40"])
            self.assertEqual(set(doc["channels"]), {"tonemapped", "lit_hdr", "depth"})
            frame = doc["frames"][0]
            for tier_members in frame["tiers"].values():
                for ch_item in tier_members.values():
                    self.assertEqual(ch_item["row_order"], "top_first")

            t88 = frame["tiers"]["88x40"]
            for ch in ("tonemapped", "lit_hdr", "depth"):
                item = t88[ch]
                rel = item["path"].split(":", 2)[2]
                arr = read_frame.decode(ch, item, (job_dir / rel).read_bytes())
                self.assertGreater(arr[:20].mean(), arr[20:].mean())

            subprocess.run([
                sys.executable, str(HERE / "release.py"), "previews",
                "--manifest", str(manifest), "--job", str(job_dir),
            ], check=True)
            for ch in ("tonemapped", "lit_hdr", "depth"):
                prev = np.asarray(Image.open(out_dir / f"frames/a1b2c3d4-900/88x40.{ch}.original.png"))
                self.assertGreater(prev[:20].mean(), prev[20:].mean() + 40.0)


if __name__ == "__main__":
    unittest.main()
