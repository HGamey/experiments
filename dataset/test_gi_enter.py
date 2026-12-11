"""gi_enter.sdk_login on synthetic screens laid out like the miHoYo SDK login sheet (no game screenshots in the repo)."""
import unittest

from gi_enter import sdk_login

W, H = 400, 181


def screen(boxes):
    """Landscape RGBA screen: dark blue, then each (x0, y0, x1, y1, rgb) box painted in order (fractions of the screen)."""
    px = bytearray(bytes((20, 50, 85, 255)) * W * H)
    for x0, y0, x1, y1, rgb in boxes:
        for y in range(int(y0 * H), int(y1 * H)):
            for x in range(int(x0 * W), int(x1 * W)):
                px[(y * W + x) * 4:(y * W + x) * 4 + 3] = bytes(rgb)
    return W, H, bytes(px)


WHITE, BUTTON = (255, 255, 255), (57, 59, 64)


class SdkLoginTests(unittest.TestCase):
    def test_the_login_sheet_is_recognised(self):
        self.assertTrue(sdk_login(screen([(0.30, 0.11, 0.70, 0.82, WHITE), (0.345, 0.55, 0.655, 0.67, BUTTON)])))

    def test_other_sheets_are_not(self):
        # 协议弹窗一类: 白框, 按钮在别的高度
        self.assertFalse(sdk_login(screen([(0.30, 0.11, 0.70, 0.82, WHITE), (0.345, 0.70, 0.49, 0.78, BUTTON),
                                           (0.51, 0.70, 0.655, 0.78, BUTTON)])))
        self.assertFalse(sdk_login(screen([(0.30, 0.11, 0.70, 0.82, WHITE)])))
        self.assertFalse(sdk_login(screen([])))


if __name__ == "__main__":
    unittest.main()
