"""read_frame.py on synthetic downloads: each format's decoding, row order, motion vector direction and units, sha256
checks, tar inputs, the image outputs and the native self-check, and the same for frames export_compact.py converted to
PNG / OpenEXR."""

import hashlib
import io
import json
import shutil
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import export_compact
import read_frame
from beauty_batch import ALBEDO_FMT, DEPTH_FMT, LIT_FMT, MV_FMT, TONE_FMT
from read_frame import frames, load_frame, main
from release_manifest import capture, save

try:
    import OpenEXR
except ImportError:
    OpenEXR = None

FORMATS = {"tonemapped": TONE_FMT, "lit_hdr": LIT_FMT, "depth": DEPTH_FMT, "albedo": ALBEDO_FMT, "ui": TONE_FMT,
           "ui_layer": TONE_FMT, "motion_vectors": MV_FMT}


def rgba(top_first_rgb, bottom_first=True):
    """(h, w, 3) uint8 picture, top row first -> raw RGBA8 bytes (stored bottom row first unless told otherwise)."""
    h, w, _ = top_first_rgb.shape
    pixels = np.concatenate([top_first_rgb, np.full((h, w, 1), 255, np.uint8)], 2)
    return (pixels[::-1] if bottom_first else pixels).tobytes()


def words(top_first, bottom_first=True):
    return np.ascontiguousarray((top_first[::-1] if bottom_first else top_first).astype("<u4")).tobytes()


def mv_word(dx, dy, w, h):
    """The manual's encoding (guide 4.4b): file rows bottom first, y up, UV units, previous = current − v·(W, H). A
    screen-space move of (dx right, dy down) pixels since the previous frame is v = (dx / W, −dy / H)."""
    def code(v):
        return int(round(509 + np.sign(v) * 511.5 * np.sqrt(abs(v))))
    return (code(dx / w) << 20) | (code(-dy / h) << 10)


def write_frame(folder, tiers, name="123456ab-40"):
    """tiers: {(w, h): {channel: raw bytes}} -> the platform's download layout (frame.json + <W>x<H>/<channel>.raw)."""
    entry = {"dataset": "ds-test", "name": name, "job": "123456abcdef", "frame": 40, "tiers": {}}
    for (w, h), channels in tiers.items():
        tier = entry["tiers"][f"{w}x{h}"] = {}
        for channel, data in channels.items():
            file = f"{w}x{h}/{channel}.raw"
            (folder / file).parent.mkdir(parents=True, exist_ok=True)
            (folder / file).write_bytes(data)
            tier[channel] = {"path": f"job:123456abcdef:replay/f40_{channel}_{w}x{h}.raw", "size": [w, h],
                             "format": FORMATS[channel], "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                             "file": file}
            if channel in ("ui", "ui_layer"):
                tier[channel]["row_order"] = "top_first"
    (folder / "frame.json").write_text(json.dumps(entry), encoding="utf-8")
    return folder


def run(*argv):
    out = io.StringIO()
    with redirect_stdout(out):
        code = main([str(a) for a in argv])
    return code, out.getvalue()


class ReadFrameTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)

    def test_rgba8_channels_come_out_top_row_first(self):
        w, h = 4, 3
        picture = np.zeros((h, w, 3), np.uint8)
        picture[0] = (200, 10, 20)     # top row of the screen
        picture[-1] = (5, 6, 7)        # bottom row
        frame = write_frame(self.work / "f", {(w, h): {
            "tonemapped": rgba(picture), "albedo": rgba(picture), "ui": rgba(picture, bottom_first=False)}})
        tier = load_frame(frame)["4x3"]
        for channel in ("tonemapped", "albedo", "ui"):
            self.assertEqual(tier[channel].dtype, np.uint8)
            self.assertEqual(tier[channel].shape, (h, w, 3))
            np.testing.assert_array_equal(tier[channel], picture, err_msg=channel)

    def test_lit_hdr_depth_formats_and_row_order(self):
        w, h = 3, 2
        # B10G11R11_UFLOAT: R 1.0 (exp 15), G 2.0 (exp 16), B 0.5 (exp 14) on the top row; R 1.5 (mantissa 32/64) below.
        top = (15 << 6) | ((16 << 6) << 11) | ((14 << 5) << 22)
        bottom = (15 << 6) | 32
        lit = np.array([[top] * w, [bottom] * w])
        depth = np.array([[0xAB800000] * w, [0x00000001] * w])   # stencil bits on top: ignored
        tier = load_frame(write_frame(self.work / "f", {(w, h): {"lit_hdr": words(lit), "depth": words(depth)}}))["3x2"]
        self.assertEqual(tier["lit_hdr"].dtype, np.float32)
        np.testing.assert_allclose(tier["lit_hdr"][0], [[1.0, 2.0, 0.5]] * w)
        np.testing.assert_allclose(tier["lit_hdr"][1], [[1.5, 0.0, 0.0]] * w)
        self.assertEqual(tier["depth"].dtype, np.float32)
        np.testing.assert_allclose(tier["depth"][0], 0x800000 / 0xFFFFFF)
        np.testing.assert_allclose(tier["depth"][1], 1 / 0xFFFFFF)

    def test_motion_vectors_are_tier_pixels_pointing_back_to_the_previous_frame(self):
        rng = np.random.default_rng(1)
        canvas = {k: rng.integers(0, 256, (64 * k, 128 * k, 3), dtype=np.uint8) for k in (1, 2)}
        folders = []
        for i in (0, 1):
            tiers = {}
            for w, h in ((64, 32), (128, 64)):
                k = w // 64
                # The picture moves 3 right and 2 down per frame at the low tier (6 and 4 at twice the size).
                y, x = (16 - 2 * i) * k, (32 - 3 * i) * k
                mv = np.full((h, w), mv_word(3 * k, 2 * k, w, h))
                tiers[w, h] = {"tonemapped": rgba(canvas[k][y:y + h, x:x + w]), "motion_vectors": words(mv)}
            folders.append(write_frame(self.work / f"f{i}", tiers, name=f"123456ab-{40 + i}"))
        prev, cur = load_frame(folders[0]), load_frame(folders[1])
        for tier, k in (("64x32", 1), ("128x64", 2)):
            mv = cur[tier]["motion_vectors"]
            self.assertEqual((mv.dtype, mv.shape), (np.float32, cur[tier]["tonemapped"].shape[:2] + (2,)))
            np.testing.assert_allclose(mv[..., 0], 3 * k, atol=0.05 * k)   # right is +x
            np.testing.assert_allclose(mv[..., 1], 2 * k, atol=0.05 * k)   # down the screen is +y
            # previous position = current − mv: sampling the previous frame there gives back the current frame
            h, w = mv.shape[:2]
            ys, xs = np.mgrid[0:h, 0:w]
            px, py = np.rint(xs - mv[..., 0]).astype(int), np.rint(ys - mv[..., 1]).astype(int)
            inside = (px >= 0) & (py >= 0)
            warped = prev[tier]["tonemapped"][py.clip(0), px.clip(0)]
            np.testing.assert_array_equal(warped[inside], cur[tier]["tonemapped"][inside])
            self.assertFalse((prev[tier]["tonemapped"] == cur[tier]["tonemapped"]).all())

    def test_check_reports_sha256_and_size_mismatches(self):
        picture = np.full((2, 2, 3), 9, np.uint8)
        frame = write_frame(self.work / "f", {(2, 2): {"tonemapped": rgba(picture), "albedo": rgba(picture)}})
        self.assertEqual(run(frame, "--check")[0], 0)
        raw = frame / "2x2" / "albedo.raw"
        raw.write_bytes(b"\x00" + raw.read_bytes()[1:])   # same size, different content
        with self.assertRaisesRegex(ValueError, "2x2/albedo: sha256"):
            load_frame(frame, check=True)
        load_frame(frame)   # without check only the size matters
        code, out = run(frame, "--check")
        self.assertEqual(code, 1)
        self.assertIn("不一致 2x2/albedo: sha256", out)
        raw.write_bytes(raw.read_bytes()[:-4])
        with self.assertRaisesRegex(ValueError, "12 字节, frame.json 写的是 16"):
            load_frame(frame, check=True)
        with self.assertRaisesRegex(ValueError, "12 字节, 2x2 应是 16"):
            load_frame(frame)
        raw.unlink()
        self.assertIn("缺文件", run(frame, "--check")[1])

    def test_frame_and_whole_version_tars(self):
        pictures = [np.full((2, 4, 3), v, np.uint8) for v in (30, 60)]
        version = self.work / "ds-test"
        for i, picture in enumerate(pictures):
            write_frame(version / f"123456ab-{40 + i}", {(4, 2): {"tonemapped": rgba(picture)}}, f"123456ab-{40 + i}")
        save(version / "dataset-manifest.json", {"frames": []})
        whole = self.work / "ds-test.tar"
        with tarfile.open(whole, "w") as tar:
            tar.add(version, "ds-test")
        one = self.work / "ds-test-123456ab-41.tar"
        with tarfile.open(one, "w") as tar:
            tar.add(version / "123456ab-41", "ds-test-123456ab-41")
        np.testing.assert_array_equal(load_frame(one)["4x2"]["tonemapped"], pictures[1])
        for source in (whole, version):
            read = list(frames(source, check=True))
            self.assertEqual([m["name"] for m, _ in read], ["123456ab-40", "123456ab-41"])
            for (_, tiers), picture in zip(read, pictures):
                np.testing.assert_array_equal(tiers["4x2"]["tonemapped"], picture)
            with self.assertRaisesRegex(ValueError, "有 2 帧"):
                load_frame(source)

    def test_png_and_npy_outputs(self):
        w, h = 32, 16
        tone = np.zeros((h, w, 3), np.uint8)
        tone[:4] = (240, 120, 0)
        depth = np.tile(np.linspace(0, 0x00FFFFFF, w, dtype=np.uint32), (h, 1))
        mv = np.full((h, w), mv_word(4, 0, w, h))   # moving right
        frame = write_frame(self.work / "f", {(w, h): {"tonemapped": rgba(tone), "depth": words(depth),
                                                       "motion_vectors": words(mv)}})
        code, _ = run(frame, "--png", self.work / "png", "--npy", self.work / "npy")
        self.assertEqual(code, 0)
        arrays = load_frame(frame)["32x16"]
        for channel, array in arrays.items():
            np.testing.assert_array_equal(np.load(self.work / f"npy/123456ab-40/32x16.{channel}.npy"), array)
        with Image.open(self.work / "png/123456ab-40/32x16.tonemapped.png") as image:
            np.testing.assert_array_equal(np.asarray(image), tone)
        with Image.open(self.work / "png/123456ab-40/32x16.motion_vectors.png") as image:
            r, g, b = image.getpixel((5, 5))
            self.assertTrue(r > 200 and g < 30 and b < 30)   # the preview's hue for moving right is red
        with Image.open(self.work / "png/123456ab-40/32x16.depth.png") as image:
            self.assertLess(image.getpixel((2, 8)), image.getpixel((29, 8)))   # nearer (larger) is brighter
        code, out = run(frame)
        self.assertIn("motion_vectors  float32  (16, 32, 2)", out)

    def test_reads_what_the_release_manifest_declares(self):
        """The manifest entry made by release_manifest.capture, laid out as the platform's download does."""
        root = self.work / "123456abcdef"
        replay = root / "gi_replay_sample" / "replay"
        replay.mkdir(parents=True)
        save(replay.parent / "report.json", {
            "pkg": "com.miHoYo.Yuanshen", "heights": "16", "ui": True,
            "props": {"debug.knobs.framedump_beauty_read": "albedo,depth,light,tone,mv,ui"},
            "batch": {"scene": "sample", "frames": [{"label": "b0", "frame": "0000000040"}]}})
        bottom_first = bytes(32 * 15 * 4) + bytes([8, 16, 32, 255]) * 32
        top_first = bytes([99, 44, 11, 255]) * 32 + bytes(32 * 15 * 4)
        names = []
        for key in ("t_a0", "l_a0", "g_a3", "g_a1", "u_a0", "v_a0"):
            names.append(f"f0000000040_replay_{key}_32x16.raw")
            (replay / names[-1]).write_bytes(top_first if key == "u_a0" else bottom_first)
        save(replay / "b0_replay.json", {"frame": 40, "files": names, "fence_ok": True})
        with patch("release_manifest.beauty.qc_frame", side_effect=lambda *args: (True, {"reasons": []}, {})):
            (entry,), *_ = capture(root, "com.miHoYo.Yuanshen", None, False)
        folder = self.work / "download"
        for tier, members in entry["tiers"].items():
            for channel, item in members.items():
                item["file"] = f"{tier}/{channel}.raw"
                (folder / tier).mkdir(parents=True, exist_ok=True)
                shutil.copy(root / item["path"].split(":", 2)[2], folder / item["file"])
        save(folder / "frame.json", {"dataset": "ds-test", "name": "123456ab-40", **entry})
        tier = load_frame(folder, check=True)["32x16"]
        self.assertEqual(list(tier), ["tonemapped", "lit_hdr", "depth", "albedo", "ui", "motion_vectors"])
        self.assertEqual(tuple(tier["ui"][0, 0]), (99, 44, 11))
        self.assertEqual(tuple(tier["tonemapped"][0, 0]), (8, 16, 32))
        self.assertEqual(tuple(tier["albedo"][0, 0]), (8, 16, 32))


class NativeCheckTests(unittest.TestCase):
    """--native uses the platform QC's ratio and pass line (beauty_batch.native_ratios / native_shortfall)."""

    TEXTURE = np.random.default_rng(7).integers(0, 256, (384, 768), dtype=np.uint8)   # finer than the top tier
    LO, HI = (64, 32), (192, 96)

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)

    def render(self, w, h):
        """The scene drawn at w×h: the texture point-sampled at each pixel centre, as a renderer does at that size."""
        ys = ((np.arange(h) + 0.5) * self.TEXTURE.shape[0] / h).astype(int)
        xs = ((np.arange(w) + 0.5) * self.TEXTURE.shape[1] / w).astype(int)
        return self.TEXTURE[ys][:, xs]

    @staticmethod
    def channels(gray):
        lit = (15 << 6) | (gray.astype(np.uint32) >> 2)   # 1.0–2.0 with the texture in the mantissa
        rgb = np.repeat(gray[..., None], 3, 2)
        return {"tonemapped": rgba(rgb), "lit_hdr": words(lit | (lit << 11) | ((lit >> 1) << 22))}

    def check(self, shaded):
        tiers = {(w, h): {"albedo": rgba(np.repeat(self.render(w, h)[..., None], 3, 2)), **self.channels(shaded(w, h))}
                 for w, h in (self.LO, self.HI)}
        return run(write_frame(self.work / "f", tiers), "--native")

    def test_every_tier_drawn_at_its_own_size_passes(self):
        code, out = self.check(self.render)
        self.assertEqual(code, 0, out)
        self.assertIn("通过: 光照/成品都不低于物体本色的 0.5 倍", out)

    def test_lighting_resampled_from_one_lower_resolution_fails(self):
        # The failure the platform QC is there for: lighting and the final image drawn once at the game's own size
        # (between the tiers here) and resized to every tier, so the top tier has no detail of its own.
        game = Image.fromarray(self.render(96, 48))
        code, out = self.check(lambda w, h: np.asarray(game.resize((w, h), Image.Resampling.BICUBIC)))
        self.assertEqual(code, 1, out)
        self.assertIn("不通过: lit_hdr, tonemapped 低于物体本色的 0.5 倍", out)

    def test_without_albedo_there_is_no_reference(self):
        tiers = {(w, h): {"tonemapped": rgba(np.repeat(self.render(w, h)[..., None], 3, 2))} for w, h in (self.LO, self.HI)}
        code, out = run(write_frame(self.work / "f", tiers), "--native")
        self.assertEqual(code, 0)
        self.assertIn("无法判定", out)


class CompactTests(unittest.TestCase):
    """A frame export_compact.py converted (<channel>.png / .exr) reads as the very arrays of its raw frame, and the
    image outputs and the native self-check come out the same."""

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.rng = np.random.default_rng(11)

    def raw_frame(self, channels=None):
        """Two tiers with random pixels: alpha not all 255 (but for tonemapped), every lit code (the all-ones exponent
        only at the top tier, so it is stored as float32 there and half below), motion vectors with B bits, and A bits
        at the top tier only."""
        tiers = {}
        for w, h in ((64, 32), (96, 48)):
            top = w == 96
            n = np.arange(w * h, dtype=np.uint32)
            r11 = n % (2048 if top else 1984)
            px = self.rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
            opaque = px.copy()
            opaque[..., 3] = 255
            mv = ((n % 1024) << 20) | (((n * 7) % 1024) << 10) | ((n * 13) % 1024) | (((n % 4) << 30) if top else 0)
            every = {"tonemapped": opaque.tobytes(), "albedo": px.tobytes(), "ui": px.tobytes(),
                     "lit_hdr": (r11 | (((2047 - r11) % 1984) << 11) | ((n % 992) << 22)).astype("<u4").tobytes(),
                     "depth": self.rng.integers(0, 1 << 24, w * h, dtype=np.uint32).astype("<u4").tobytes(),
                     "motion_vectors": mv.astype("<u4").tobytes()}
            tiers[w, h] = {c: every[c] for c in channels or every}
        return write_frame(self.work / "raw", tiers)

    def converted(self, raw):
        """raw frame -> the frame export_compact writes, one process (as main does for each frame)."""
        (job,) = export_compact.find_frames(raw)
        export_compact.convert_frame(job, self.work / "compact")
        return self.work / "compact" / job[0]

    def assert_same_arrays(self, raw, compact):
        want, got = load_frame(raw), load_frame(compact, check=True)
        self.assertEqual({t: list(c) for t, c in got.items()}, {t: list(c) for t, c in want.items()})
        for tier, channels in want.items():
            for channel, array in channels.items():
                back = got[tier][channel]
                self.assertEqual((back.dtype, back.shape), (array.dtype, array.shape), f"{tier}/{channel}")
                self.assertEqual(back.tobytes(), array.tobytes(), f"{tier}/{channel}")

    def test_png_channels_read_without_openexr(self):
        raw = self.raw_frame(("tonemapped", "albedo", "ui"))
        compact = self.converted(raw)
        self.assertEqual(sorted(p.name for p in (compact / "96x48").iterdir()),
                         ["albedo.png", "albedo_alpha.png", "tonemapped.png", "ui.png", "ui_alpha.png"])
        with patch.object(read_frame, "OpenEXR", None):
            self.assert_same_arrays(raw, compact)

    def test_missing_declared_alpha_sidecar_fails_closed(self):
        """P0 #2: If frame.json declares alpha_sidecar but the file is missing, read_file MUST raise FileNotFoundError
        instead of silently fabricating an all-255 alpha channel."""
        w, h = 8, 4
        tdir = self.work / "missing_sc" / f"{w}x{h}"
        tdir.mkdir(parents=True)
        rgb = np.full((h, w, 3), 120, dtype=np.uint8)
        png_path = tdir / "material.png"
        Image.fromarray(rgb).save(png_path, format="PNG")
        item = {
            "file": f"{w}x{h}/material.png",
            "size": [w, h],
            "format": "PNG 8 位 RGB",
            "alpha_sidecar": f"{w}x{h}/material_alpha.png",
            "alpha_sidecar_channel": "material_alpha",
        }
        with self.assertRaises(FileNotFoundError):
            read_frame.read_file("material", item, png_path)

    @unittest.skipIf(OpenEXR is None, export_compact.NO_OPENEXR)
    def test_every_channel_reads_as_the_raw_arrays(self):
        raw = self.raw_frame()
        compact = self.converted(raw)
        entry = json.loads((compact / "frame.json").read_text(encoding="utf-8"))
        self.assertEqual([entry["tiers"][t]["lit_hdr"]["format"] for t in ("64x32", "96x48")],
                         ["OpenEXR ZIP, R G B half", "OpenEXR ZIP, R G B float32 (有 half 表示不了的值)"])
        self.assertEqual([entry["tiers"][t]["motion_vectors"]["format"] for t in ("64x32", "96x48")],
                         ["OpenEXR ZIP, R G B float32", "OpenEXR ZIP, R G B A float32"])
        self.assert_same_arrays(raw, compact)
        # As the platform sends a converted frame: a tar of the frame folder, frame.json naming the .png / .exr files.
        tar = self.work / "ds-test-123456ab-40.tar"
        with tarfile.open(tar, "w") as archive:
            archive.add(compact, "ds-test-123456ab-40")
        self.assert_same_arrays(raw, tar)
        self.assertEqual(run(compact, "--check"), (0, "123456ab-40: 2 档 64x32, 96x48\n  sha256 核对通过: 16 个文件\n"))
        self.assertEqual(run(compact)[1], run(raw)[1])
        with patch.object(read_frame, "OpenEXR", None):
            with self.assertRaisesRegex(ValueError, "pip install OpenEXR"):
                load_frame(compact)

    @unittest.skipIf(OpenEXR is None, export_compact.NO_OPENEXR)
    def test_images_and_the_native_check_come_out_the_same(self):
        raw = self.raw_frame()
        compact = self.converted(raw)
        self.assertEqual(run(compact, "--png", self.work / "png-compact"), run(raw, "--png", self.work / "png-raw"))
        made = {folder: sorted(p.relative_to(self.work / folder) for p in (self.work / folder).rglob("*.png"))
                for folder in ("png-raw", "png-compact")}
        self.assertEqual((len(made["png-raw"]), made["png-compact"]), (12, made["png-raw"]))
        for rel in made["png-raw"]:
            with Image.open(self.work / "png-raw" / rel) as want, Image.open(self.work / "png-compact" / rel) as got:
                np.testing.assert_array_equal(np.asarray(got), np.asarray(want), err_msg=str(rel))
        native = run(raw, "--native")
        self.assertIn("原生自检 (96x48 对 64x32 放大, 拉普拉斯方差比): albedo", native[1])
        self.assertEqual(run(compact, "--native"), native)

    def test_ue5_r16g16_motion_vectors_decode_mask_and_preview(self):
        from release_images import display
        w, h = 4, 2
        # Row 0: static sentinel (0,0), zero-vel dynamic (32768,32768), +X/-Y motion, -X/+Y motion
        # Row 1: half-zero dynamic (0,32768), static sentinel (0,0), max +X, min -Y
        raw_u16 = np.array([
            [[0, 0], [32768, 32768], [32768 + 6554, 32768 + 3277], [32768 - 3277, 32768 - 6554]],
            [[0, 32768], [0, 0], [49152, 32768], [32768, 16384]],
        ], dtype="<u2")
        data = raw_u16.tobytes()
        item = {"file": "4x2/motion_vectors.raw", "size": [w, h], "format": "R16G16_UNORM(77)", "row_order": "top_first"}
        mv = read_frame.decode("motion_vectors", item, data)
        self.assertEqual(mv.shape, (h, w, 2))
        self.assertEqual(mv.dtype, np.float32)
        # Static sentinels -> (0, 0)
        np.testing.assert_array_equal(mv[0, 0], [0.0, 0.0])
        np.testing.assert_array_equal(mv[1, 1], [0.0, 0.0])
        # Zero-velocity dynamic pixel -> (0, 0)
        np.testing.assert_array_equal(mv[0, 1], [0.0, 0.0])
        # Positive encoded u -> +dx (prev_x = x - dx), positive encoded v -> -dy (prev_y = y - dy = y + |dy|)
        self.assertAlmostEqual(float(mv[0, 2, 0]), (6554 / 65535.0) * (2.0 * w), places=5)
        self.assertAlmostEqual(float(mv[0, 2, 1]), -(3277 / 65535.0) * (2.0 * h), places=5)
        self.assertAlmostEqual(float(mv[0, 3, 0]), -(3277 / 65535.0) * (2.0 * w), places=5)
        self.assertAlmostEqual(float(mv[0, 3, 1]), (6554 / 65535.0) * (2.0 * h), places=5)
        # Dynamic mask: (0,0) -> False, any non-zero (including (0, 32768)) -> True
        p = self.work / "ue5_mv.raw"
        p.write_bytes(data)
        mask = read_frame.read_dynamic_mask(item, p)
        expected_mask = np.array([[False, True, True, True], [True, False, True, True]])
        np.testing.assert_array_equal(mask, expected_mask)
        # Preview image renders without error
        shown = display({"4x2": {"motion_vectors": item}}, lambda _t, _c: data)
        self.assertEqual(shown["4x2"]["motion_vectors"].size, (w, h))
        # Mismatched row_order or format must be rejected
        with self.assertRaisesRegex(ValueError, "row_order=top_first"):
            read_frame.decode("motion_vectors", {"size": [w, h], "format": "R16G16_UNORM(77)"}, data)
        with self.assertRaisesRegex(ValueError, "row_order=top_first"):
            read_frame.decode("motion_vectors", {"size": [w, h], "format": "A2R10G10B10_UNORM(58)", "row_order": "top_first"}, data)
        with self.assertRaisesRegex(ValueError, "row_order=top_first"):
            read_frame.read_dynamic_mask({"file": "m.raw", "size": [w, h], "format": "R16G16_UNORM(77)"}, p)
        with self.assertRaisesRegex(ValueError, "row_order=top_first"):
            display({"4x2": {"motion_vectors": {"size": [w, h], "format": "R16G16_UNORM(77)"}}}, lambda _t, _c: data)

    def test_ue5_a2b10g10r10_normal_decode_compact_and_preview(self):
        from release_images import display
        w, h = 4, 2
        # Pack distinct 10-bit R,G,B + 2-bit A values into A2B10G10R10_UNORM_PACK32
        words_u32 = np.array([
            [
                (0 << 30) | (512 << 20) | (512 << 10) | 1023,
                (1 << 30) | (1023 << 20) | (0 << 10) | 512,
                (2 << 30) | (256 << 20) | (768 << 10) | 128,
                (3 << 30) | (1023 << 20) | (1023 << 10) | 1023,
            ],
            [
                (0 << 30) | (0 << 20) | (0 << 10) | 0,
                (1 << 30) | (341 << 20) | (682 << 10) | 100,
                (2 << 30) | (900 << 20) | (100 << 10) | 500,
                (3 << 30) | (500 << 20) | (500 << 10) | 500,
            ],
        ], dtype="<u4")
        data = words_u32.tobytes()
        item = {
            "file": "4x2/normal.raw",
            "size": [w, h],
            "format": "A2B10G10R10_UNORM_PACK32(64)",
            "row_order": "top_first",
        }
        norm = read_frame.decode("normal", item, data)
        self.assertEqual(norm.shape, (h, w, 4))
        self.assertEqual(norm.dtype, np.float32)
        np.testing.assert_allclose(norm[0, 0], [1.0, 512 / 1023.0, 512 / 1023.0, 0.0], rtol=0, atol=1e-6)
        np.testing.assert_allclose(norm[0, 3], [1.0, 1.0, 1.0, 1.0], rtol=0, atol=1e-6)
        np.testing.assert_allclose(norm[1, 0], [0.0, 0.0, 0.0, 0.0], rtol=0, atol=1e-6)
        # Raw preview renders cleanly
        shown_raw = display({"4x2": {"normal": item}}, lambda _t, _c: data)
        self.assertEqual(shown_raw["4x2"]["normal"].size, (w, h))
        # Compact export produces lossless normal.exr and reads back bit-identical,
        # and resume (refresh_meanings) preserves UE5 G-Buffer encodings on albedo/material.
        import export_compact
        if export_compact.OpenEXR is not None:
            rgba_px = np.zeros((h, w, 4), dtype=np.uint8)
            rgba_px[..., :3] = 128
            rgba_px[..., 3] = 200
            rgba_bytes = rgba_px.tobytes()
            in_dir = self.work / "in_norm10" / "f1"
            (in_dir / "4x2").mkdir(parents=True)
            (in_dir / "4x2" / "normal.raw").write_bytes(data)
            (in_dir / "4x2" / "albedo.raw").write_bytes(rgba_bytes)
            (in_dir / "4x2" / "material.raw").write_bytes(rgba_bytes)
            alb_enc = "UE5 GBufferC a3 (R8G8B8A8_SRGB, top_first): RGB=BaseColor/Albedo (sRGB)"
            mat_enc = "UE5 GBufferB a2 (R8G8B8A8_UNORM, top_first): R=Metallic, G=Specular, B=Roughness"
            meta = {
                "frame": 1,
                "tiers": {
                    "4x2": {
                        "normal": item,
                        "albedo": {"file": "4x2/albedo.raw", "size": [w, h], "format": "R8G8B8A8_SRGB(43)", "row_order": "top_first", "encoding": alb_enc},
                        "material": {"file": "4x2/material.raw", "size": [w, h], "format": "R8G8B8A8_UNORM(37)", "row_order": "top_first", "encoding": mat_enc},
                    }
                },
            }
            (in_dir / "frame.json").write_text(json.dumps(meta), encoding="utf-8")
            out_dir = self.work / "out_norm10"
            export_compact.main([str(in_dir), "--out", str(out_dir), "--workers", "1"])
            # Resume run triggers refresh_meanings() on already-exported f1; UE5 encodings must be preserved
            export_compact.main([str(in_dir), "--out", str(out_dir), "--workers", "1"])
            cmeta = json.loads((out_dir / "f1" / "frame.json").read_text(encoding="utf-8"))
            citem = cmeta["tiers"]["4x2"]["normal"]
            self.assertEqual(citem["file"], "4x2/normal.exr")
            self.assertEqual(citem["format"], "OpenEXR ZIP, R G B A float32")
            self.assertEqual(cmeta["tiers"]["4x2"]["albedo"]["raw"]["encoding"], alb_enc)
            self.assertIn("UE5 GBufferC", cmeta["tiers"]["4x2"]["albedo"]["meaning"])
            self.assertNotIn("g_a1", cmeta["tiers"]["4x2"]["albedo"]["meaning"])
            self.assertEqual(cmeta["tiers"]["4x2"]["material"]["raw"]["encoding"], mat_enc)
            self.assertIn("UE5 GBufferB", cmeta["tiers"]["4x2"]["material"]["meaning"])
            self.assertNotIn("g_a2", cmeta["tiers"]["4x2"]["material"]["meaning"])
            back = read_frame.read_file("normal", citem, out_dir / "f1" / citem["file"])
            self.assertEqual(back.tobytes(), norm.tobytes())
            shown_compact = display({"4x2": {"normal": citem}}, lambda _t, _c: back)
            self.assertEqual(shown_compact["4x2"]["normal"].size, (w, h))


if __name__ == "__main__":
    unittest.main()
