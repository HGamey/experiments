"""Unit tests for dataset/ui_2k_audit.py (pure host, no device required)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ui_2k_audit as u2k  # noqa: E402


class TestUi2kAudit(unittest.TestCase):
    def _sample_fa(self, sw, sh, glyph_dim=1024, ui_dim=1024):
        return {
            "swapchain": {"w": sw, "h": sh, "fmt": 37},
            "images": [
                {"id": 5, "w": sw, "h": sh, "fmt": 37, "usage": 16, "mips": 1, "swap": True},
                {"id": 10, "w": sw - 1, "h": sh - 1, "fmt": 37, "usage": 151, "mips": 1, "swap": False},
                {"id": 20, "w": glyph_dim, "h": glyph_dim, "fmt": 9, "usage": 7, "mips": 1, "swap": False},
                {"id": 30, "w": ui_dim, "h": ui_dim, "fmt": 165, "usage": 7, "mips": 1, "swap": False},
            ],
            "frames": [{
                "frame": 100,
                "present": 5,
                "submits": [{
                    "cbs": [{
                        "ev": [
                            {"k": "pass", "w": sw - 1, "h": sh - 1, "att": [{"i": 10}], "rd": [], "dr": 100},
                            {"k": "pass", "w": sw, "h": sh, "att": [{"i": 5}], "rd": [[10], [20], [30]], "dri": 36},
                        ]
                    }]
                }],
            }],
        }

    def test_summarize_and_compare_capped_at_207mp(self):
        base = u2k.summarize_frameaudit_ui(self._sample_fa(2141, 969, 1024, 1024))
        enlarged = u2k.summarize_frameaudit_ui(self._sample_fa(2141, 969, 1024, 1024))
        self.assertEqual(base["max_glyph_atlas_px"], 1024)
        self.assertEqual(base["max_ui_atlas_px"], 1024)
        cmp = u2k.compare_arms(base, enlarged)
        self.assertFalse(cmp["swapchain_grew"])
        self.assertFalse(cmp["glyph_atlas_grew"])
        self.assertTrue(cmp["cap_is_game_enforced"])
        self.assertFalse(cmp["native_2k_ui_via_wm_size_possible"])

    def test_compare_detects_growth(self):
        base = u2k.summarize_frameaudit_ui(self._sample_fa(2141, 969, 1024, 1024))
        enlarged = u2k.summarize_frameaudit_ui(self._sample_fa(3184, 1440, 2048, 2048))
        cmp = u2k.compare_arms(base, enlarged)
        self.assertTrue(cmp["swapchain_grew"])
        self.assertTrue(cmp["glyph_atlas_grew"])
        self.assertFalse(cmp["cap_is_game_enforced"])
        self.assertTrue(cmp["native_2k_ui_via_wm_size_possible"])


if __name__ == "__main__":
    unittest.main()
