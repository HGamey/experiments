"""ui_matte on synthetic tiers: HUD drawn the way a GPU blends into an 8-bit target (each draw rounded once)."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import ui_matte
from ui_matte import check_tier, composite, matte, summarize


def draw(dst, color, alpha, additive=False):
    """One HUD draw blended into an 8-bit target and rounded, as the GPU does: over (src·α + dst·(1-α)) or additive."""
    d = dst.astype(np.float64) / 255
    c = np.asarray(color, np.float64)
    out = d + c * alpha if additive else c * alpha + d * (1 - alpha)
    return np.clip(np.rint(out * 255), 0, 255).astype(np.uint8)


def frame(scene, draws):
    """The present pass over a background: scene copied, then every (y0, y1, x0, x1, color, alpha, additive) draw."""
    out = scene.copy()
    for y0, y1, x0, x1, color, alpha, additive in draws:
        out[y0:y1, x0:x1] = draw(out[y0:y1, x0:x1], color, alpha, additive)
    return out


class UiMatteTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.scene = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)

    def tier(self, draws):
        """(scene, ui, layer) as the layer writes them: the layer is packed from the black and the white redraw."""
        black, white = np.zeros_like(self.scene), np.full_like(self.scene, 255)
        return self.scene, frame(self.scene, draws), matte(frame(black, draws), frame(white, draws))

    def test_opaque_draw_composites_exactly_and_translucent_within_three(self):
        scene, ui, layer = self.tier([(1, 3, 1, 4, (0.9, 0.2, 0.1), 1.0, False), (4, 6, 2, 7, (0.1, 0.8, 0.6), 0.5, False)])
        row = check_tier(scene, ui, layer)
        self.assertEqual((row["ui_pixels"], row["opaque"], row["translucent"]), (2 * 3 + 2 * 5, 2 * 3, 2 * 5))
        self.assertEqual(row["opaque_exact"], row["opaque"])
        self.assertEqual(row["translucent_within"], row["translucent"])
        self.assertLessEqual(row["max_diff"], 1)
        self.assertEqual((row["no_ui_differs"], row["premult_over_alpha"]), (0, 0))
        self.assertEqual(summarize([row, row])["opaque_exact"], 1.0)

    def test_alpha_is_255_only_where_white_minus_black_sums_to_zero_or_less(self):
        # mean rounded down; white darker than black (not from an over blend) or channels cancelling clamp to 255
        black = np.array([[[10, 20, 30], [10, 20, 30], [10, 20, 30], [200, 200, 200], [0, 0, 0], [129, 130, 85], [129, 130, 85],
                           [100, 100, 100]]], np.uint8)
        white = np.array([[[138, 148, 158], [138, 149, 159], [138, 148, 159], [100, 100, 100], [255, 255, 255], [129, 131, 85],
                           [129, 130, 85], [99, 101, 100]]], np.uint8)
        layer = matte(black, white)
        self.assertEqual(layer[0, :, 3].tolist(), [127, 126, 126, 255, 0, 254, 255, 255])
        self.assertTrue((layer[..., :3] == black).all())

    def test_matte_is_the_layers_pack(self):
        """The same pixels as the layer's host tests (internal framedump_burst_test.cpp ui_matte_pack_*), same results."""
        px = lambda *rows: np.array(rows, np.uint8)
        # clipped: (0,0) glow clips R and G; (1,0) all three; (0,1) all three and ui too; (1,1) plain white UI on exact 255
        black = px([[200, 180, 60], [150, 140, 130]], [[240, 240, 240], [128, 128, 128]])
        white = px([[255, 255, 162], [255, 255, 255]], [[255, 255, 255], [255, 255, 255]])
        ui = px([[200, 180, 60], [200, 200, 200]], [[255, 255, 255], [173, 173, 173]])
        scene = px([[0, 0, 0], [100, 120, 140]], [[200, 200, 200], [90, 90, 90]])
        self.assertEqual(matte(black, white, scene, ui)[..., 3].tolist(), [[153, 127], [235, 127]])
        self.assertEqual(matte(black, white)[..., 3].tolist(), [[153, 130], [240, 128]])
        self.assertTrue((matte(black, white, scene, ui)[..., :3] == black).all())
        # fitted (wave 11): a glow clipped part way on white, a faint over draw bringing white back under 255
        black, white = px([[91, 91, 91], [116, 128, 151], [100, 100, 100]]), px([[254, 254, 254], [180, 192, 215], [200, 200, 200]])
        scene, ui = px([[60, 135, 158], [60, 135, 159], [10, 10, 10]]), px([[150, 225, 248], [155, 192, 215], [120, 120, 120]])
        layer = matte(black, white, scene, ui)
        self.assertEqual(layer.tolist(), [[[90, 91, 91, 2], [127, 128, 140, 135], [116, 116, 116, 155]]])
        self.assertTrue((composite(layer, scene) == ui).all())
        self.assertEqual(matte(black, white).tolist(), [[[91, 91, 91, 92], [116, 128, 151, 191], [100, 100, 100, 155]]])

    def test_glow_then_faint_over_is_fitted_to_ui(self):
        # the draws as the GPU blends them (additive glow, then over at alpha 2/255): white stops at 254, not 255
        draws = [(0, 6, 0, 8, (90 / 255,) * 3, 1.0, True), (0, 6, 0, 8, (128 / 255,) * 3, 2 / 255, False)]
        black, white = np.zeros_like(self.scene), np.full_like(self.scene, 255)
        b, w, ui = frame(black, draws), frame(white, draws), frame(self.scene, draws)
        self.assertEqual(int(w.max()), 254)
        plain, fitted = matte(b, w), matte(b, w, self.scene, ui)
        self.assertGreater(np.abs(composite(plain, self.scene).astype(int) - ui).max(), 3)   # the white redraw alone misses ui
        self.assertTrue((composite(fitted, self.scene) == ui).all())

    def test_additive_draw_saturates_white_and_is_counted(self):
        # an additive draw on white clips at 255, so its alpha comes out as its colour, not 0: counted, not hidden
        scene, ui, layer = self.tier([(0, 2, 0, 2, (0.4, 0.2, 0.2), 1.0, True)])
        self.assertEqual(check_tier(scene, ui, layer)["premult_over_alpha"], 4)

    def test_composite_of_an_empty_layer_is_the_scene(self):
        empty = np.zeros(self.scene.shape[:2] + (4,), np.uint8)
        self.assertTrue((composite(empty, self.scene) == self.scene).all())


    def test_reads_each_committed_segment_as_it_read_the_flat_directory(self):
        # gi_replay batches keep each segment in replay/<label>/ and say in the report which are committed: the check
        # reads those, finds the tiers the flat layout of the same files gives, and leaves an uncommitted one out
        rgba = lambda a: np.dstack([a[..., :3], np.full(a.shape[:2], 255, np.uint8)]) if a.shape[2] == 3 else a
        draws = [(1, 3, 1, 4, (0.9, 0.2, 0.1), 1.0, False), (4, 6, 2, 7, (0.1, 0.8, 0.6), 0.5, False)]
        black, white = np.zeros_like(self.scene), np.full_like(self.scene, 255)
        files = {"t": rgba(self.scene)[::-1], "u": rgba(frame(self.scene, draws)), "h": matte(frame(black, draws), frame(white, draws))}
        with tempfile.TemporaryDirectory() as work:
            def run(replay):
                out = Path(work, "out.json")
                with patch.object(sys, "argv", ["ui_matte.py", str(replay), "--json", str(out)]), patch("builtins.print"):
                    ui_matte.main()
                return json.loads(out.read_text())

            def lay(replay, label, number):
                """One segment as gi_replay commits it: the readbacks, its record, and the report entry with their digests."""
                (replay / label).mkdir(parents=True, exist_ok=True)
                names = [f"f{number:010d}_replay_{role}_a0_8x6.raw" for role in files]
                for name, image in zip(names, files.values()):
                    (replay / label / name).write_bytes(image.tobytes())
                (replay / label / f"{label}_replay.json").write_text(json.dumps({"frame": number, "files": names, "fence_ok": True}) + "\n")
                return {"label": label, "frame": f"{number:010d}", "files": {
                    n: {"bytes": 8 * 6 * 4, "sha256": hashlib.sha256((replay / label / n).read_bytes()).hexdigest()} for n in names}}
            segmented, flat = Path(work, "seg", "replay"), Path(work, "flat", "replay")
            records = [lay(segmented, label, number) for label, number in (("b0", 41), ("b1", 51), ("b2", 61))]
            report = {"heights": "6", "props": {"debug.knobs.framedump_beauty_read": "tone,ui,uimatte"},
                      "batch": {"staged": True, "frames": [{**r, "committed": r["label"] != "b2"} for r in records]}}
            Path(work, "seg", "report.json").write_text(json.dumps(report))
            for label in ("b0", "b1"):
                for raw in (segmented / label).glob("*.raw"):
                    flat.mkdir(parents=True, exist_ok=True)
                    (flat / raw.name).write_bytes(raw.read_bytes())
            for role, image in files.items():   # readbacks of a frame no record lists, left in a committed segment
                (segmented / "b0" / f"f0000000077_replay_{role}_a0_8x6.raw").write_bytes(image.tobytes())
            (segmented / "b0" / "b0_w1_replay.json").write_text(json.dumps({"frame": 77, "files": []}) + "\n")
            rows = run(segmented)
            self.assertEqual([(r["frame"], r["tier"]) for r in rows["tiers"]], [(41, "8x6"), (51, "8x6")])
            self.assertEqual(rows, run(flat))
            self.assertEqual(run(segmented / "b1")["tiers"], rows["tiers"][1:])   # one committed segment given on its own
            with self.assertRaises(SystemExit) as stop:   # an uncommitted one has nothing to check, and that is not a pass
                run(segmented / "b2")
            self.assertIn("没有可查的档", str(stop.exception.code))
            (segmented / "b0" / "f0000000041_replay_u_a0_8x6.raw").write_bytes(bytes(8 * 6 * 4))   # not what was captured
            with self.assertRaisesRegex(ValueError, "capture digest mismatch"):
                run(segmented)


if __name__ == "__main__":
    unittest.main()
