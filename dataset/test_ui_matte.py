"""ui_matte on synthetic tiers: HUD drawn the way a GPU blends into an 8-bit target (each draw rounded once)."""
import unittest

import numpy as np

from ui_matte import check_tier, composite, matte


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
        rgba = lambda rgb, a: np.concatenate([rgb, np.full(rgb.shape[:2] + (1,), a, np.uint8)], axis=2)
        black, white = np.zeros_like(self.scene), np.full_like(self.scene, 255)
        t = rgba(self.scene, 255)[::-1]   # the tonemap raw is stored bottom row first
        return t, rgba(frame(self.scene, draws), 255), rgba(frame(black, draws), 0), rgba(frame(white, draws), 255)

    def test_one_opaque_and_one_translucent_draw_composite_exactly(self):
        t, u, i, j = self.tier([(1, 3, 1, 4, (0.9, 0.2, 0.1), 1.0, False), (4, 6, 2, 7, (0.1, 0.8, 0.6), 0.5, False)])
        row = check_tier(t, u, i, j)
        self.assertLessEqual(row["alpha_spread_max"], 1)   # each channel's alpha comes out of its own rounding
        self.assertEqual(row["premult_over_alpha"], 0.0)
        self.assertEqual(row["no_ui_u_equals_t"], 1.0)
        self.assertLessEqual(row["composite_vs_u"]["max_diff"], 1)
        self.assertAlmostEqual(row["ui_pixels"], (2 * 3 + 2 * 5) / 48, places=5)

    def test_additive_draw_saturates_white_and_is_reported(self):
        # an additive draw on white clips at 255, so its alpha comes out as its colour, not 0: flagged, not hidden
        t, u, i, j = self.tier([(0, 2, 0, 2, (0.2, 0.2, 0.2), 1.0, True)])
        _, alpha, _ = matte(i[..., :3], j[..., :3])
        self.assertTrue((alpha[:2, :2] == 51).all() and (alpha[2:] == 0).all())
        self.assertEqual(check_tier(t, u, i, j)["premult_over_alpha"], 0.0)   # 51 == 51: colour equals alpha, at the edge
        t, u, i, j = self.tier([(0, 2, 0, 2, (0.4, 0.2, 0.2), 1.0, True)])
        self.assertAlmostEqual(check_tier(t, u, i, j)["premult_over_alpha"], 4 / 48, places=5)

    def test_composite_of_an_empty_layer_is_the_scene(self):
        empty = np.zeros_like(self.scene)
        self.assertTrue((composite(empty, np.zeros(self.scene.shape[:2], np.uint8), self.scene) == self.scene).all())


if __name__ == "__main__":
    unittest.main()
