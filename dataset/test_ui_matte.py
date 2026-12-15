"""ui_matte on synthetic tiers: HUD drawn the way a GPU blends into an 8-bit target (each draw rounded once)."""
import unittest

import numpy as np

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

    def test_additive_draw_saturates_white_and_is_counted(self):
        # an additive draw on white clips at 255, so its alpha comes out as its colour, not 0: counted, not hidden
        scene, ui, layer = self.tier([(0, 2, 0, 2, (0.4, 0.2, 0.2), 1.0, True)])
        self.assertEqual(check_tier(scene, ui, layer)["premult_over_alpha"], 4)

    def test_composite_of_an_empty_layer_is_the_scene(self):
        empty = np.zeros(self.scene.shape[:2] + (4,), np.uint8)
        self.assertTrue((composite(empty, self.scene) == self.scene).all())


if __name__ == "__main__":
    unittest.main()
