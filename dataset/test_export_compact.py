"""export_compact.py on synthetic downloads: every channel round-trips bit for bit (checked against read_frame's arrays
and by rebuilding the raw bytes from the PNG/EXR files), row order, alpha, tar inputs, resuming, and the failures that
must stop the run instead of losing data."""

import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import export_compact
from export_compact import ExportError, main
from read_frame import decode, load_frame
from test_read_frame import write_frame, words

try:
    import OpenEXR
except ImportError:
    OpenEXR = None


def run(*argv):
    out = io.StringIO()
    with redirect_stdout(out):
        code = main([str(a) for a in argv])
    return code, out.getvalue()


def small_float(values, mantissa_bits):
    """Non-negative floats -> the unsigned small-float codes (5-bit exponent, bias 15) of B10G11R11."""
    v = values.astype(np.float64)
    fraction, exponent = np.frexp(v)                 # v = fraction · 2^exponent, fraction in [0.5, 1)
    exp = np.where(v >= 2.0 ** -14, exponent + 14, 0)
    man = np.where(exp > 0, (2 * fraction - 1), v / 2.0 ** -14) * 2 ** mantissa_bits
    assert (man == np.rint(man)).all() and (exp < 32).all(), "not a small-float value"
    return (exp.astype(np.uint32) << mantissa_bits) | man.astype(np.uint32)


def mv_codes(values, item, axis):
    """Motion vector floats -> their 10-bit codes, by decoding every code with read_frame at this tier's size."""
    w, h = item["size"]
    raw = np.zeros(w * h, "<u4")
    raw[:1024] = [(c << 20) | (c << 10) for c in range(1024)]
    lut = decode("motion_vectors", item, raw.tobytes())[::-1].reshape(-1, 2)[:1024, axis]
    code = {bits: c for c, bits in enumerate(lut.view(np.uint32).tolist())}
    assert len(code) == 1024, "two codes decode to the same float"
    return np.vectorize(code.__getitem__, otypes=[np.uint32])(values.view(np.uint32))


def rebuild_raw(entry, folder):
    """One exported file -> the raw bytes it came from. Equal bytes prove the export kept every bit."""
    w, h = entry["size"]
    path, raw = folder / entry["file"], entry["raw"]
    bottom_first = raw.get("row_order") != "top_first"
    if path.suffix == ".png":
        with Image.open(path) as image:
            px = np.asarray(image)
        if px.ndim == 3 and px.shape[2] == 3:
            if entry.get("alpha_sidecar"):
                with Image.open(folder / entry["alpha_sidecar"]) as sc_im:
                    alpha = np.asarray(sc_im)
                px = np.dstack([px, alpha])
            else:
                const_a = entry.get("alpha_omitted_constant", 255)
                px = np.dstack([px, np.full((h, w), const_a, np.uint8)])
        return (px[::-1] if bottom_first else px).tobytes()
    with OpenEXR.File(str(path), separate_channels=True) as f:
        ch = {name: c.pixels.astype(np.float32) for name, c in f.channels().items()}
    if raw["format"].startswith("D24"):
        word = np.rint(ch["Y"].astype(np.float64) * 0xFFFFFF).astype(np.uint32)
        if "S" in ch:
            word |= np.rint(ch["S"]).astype(np.uint32) << 24
        return np.ascontiguousarray((word[::-1] if bottom_first else word).astype("<u4")).tobytes()
    elif raw["format"].startswith("B10G11R11"):
        word = small_float(ch["R"], 6) | (small_float(ch["G"], 6) << 11) | (small_float(ch["B"], 5) << 22)
    else:
        item = {"size": [w, h], "format": raw["format"]}
        word = (mv_codes(ch["R"], item, 0) << 20) | (mv_codes(ch["G"], item, 1) << 10) | \
            np.rint(ch["B"] * 1023).astype(np.uint32)
    return np.ascontiguousarray(word[::-1].astype("<u4")).tobytes()


def exported(out, name):
    folder = out / name
    return folder, json.loads((folder / "frame.json").read_text(encoding="utf-8"))


@unittest.skipIf(OpenEXR is None, export_compact.NO_OPENEXR)
class ExportTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.rng = np.random.default_rng(5)

    def rgba(self, w, h, alpha=None):
        px = self.rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
        px[..., 3] = 255 if alpha is None else alpha
        return px

    def full_frame(self, folder, name="123456ab-40"):
        """Two tiers, all six channels, with every code of the float formats somewhere in the frame."""
        tiers = {}
        for w, h in ((64, 32), (96, 48)):
            n = np.arange(w * h, dtype=np.uint32)
            r11 = n % 1984                     # every 11-bit code but the all-ones exponent (Inf/NaN)
            lit = r11 | (((1983 - r11) % 1984) << 11) | ((n % 992) << 22)
            mv = ((n % 1024) << 20) | (((n * 7) % 1024) << 10) | ((n * 13) % 1024)
            tiers[w, h] = {
                "tonemapped": self.rgba(w, h).tobytes(),
                "albedo": self.rgba(w, h, self.rng.integers(0, 114, (h, w))).tobytes(),
                "ui": self.rgba(w, h, self.rng.choice([108, 200, 255], (h, w))).tobytes(),
                "lit_hdr": lit.astype("<u4").tobytes(),
                "depth": self.rng.integers(0, 1 << 24, w * h, dtype=np.uint32).astype("<u4").tobytes(),
                "motion_vectors": mv.astype("<u4").tobytes()}
        return write_frame(folder, tiers, name), tiers

    def assert_lossless(self, source, out_folder, entry):
        """The export equals read_frame's arrays and gives back every raw byte."""
        arrays = load_frame(source)
        for tier, channels in entry["tiers"].items():
            for channel, item in channels.items():
                self.assertEqual(item["row_order"], "top_first")
                if export_compact.is_alpha_sidecar_channel(channel, item):
                    with Image.open(out_folder / item["file"]) as sc_img:
                        self.assertEqual(sc_img.mode, "L")
                    continue
                original = (source / tier / f"{channel}.raw").read_bytes()
                self.assertEqual(rebuild_raw(item, out_folder), original, f"{tier}/{channel}")
                path = out_folder / item["file"]
                if path.suffix == ".png":
                    with Image.open(path) as image:
                        back = np.asarray(image)[..., :3]
                elif channel == "depth":
                    back = OpenEXR.File(str(path)).channels()["Y"].pixels
                else:
                    back = OpenEXR.File(str(path)).channels()["RGB"].pixels.astype(np.float32)
                    back = back[..., :2] if channel == "motion_vectors" else back
                want = arrays[tier][channel]
                self.assertEqual((back.dtype, back.shape), (want.dtype, want.shape), f"{tier}/{channel}")
                self.assertEqual(back.tobytes(), want.tobytes(), f"{tier}/{channel}")

    def test_every_channel_round_trips_bit_for_bit(self):
        frame, _ = self.full_frame(self.work / "in" / "ds-test-123456ab-40")
        code, out = run(frame, "--out", self.work / "out", "--workers", 1)
        self.assertEqual(code, 0, out)
        folder, entry = exported(self.work / "out", "ds-test-123456ab-40")
        self.assert_lossless(frame, folder, entry)
        tier = entry["tiers"]["96x48"]
        self.assertEqual({c: (i["file"], i["format"]) for c, i in tier.items()}, {
            "tonemapped": ("96x48/tonemapped.png", "PNG 8 位 RGB"),
            "albedo": ("96x48/albedo.png", "PNG 8 位 RGB"),
            "albedo_alpha": ("96x48/albedo_alpha.png", "PNG 8 位灰度"),
            "ui": ("96x48/ui.png", "PNG 8 位 RGB"),
            "ui_alpha": ("96x48/ui_alpha.png", "PNG 8 位灰度"),
            "lit_hdr": ("96x48/lit_hdr.exr", "OpenEXR ZIP, R G B half"),
            "depth": ("96x48/depth.exr", "OpenEXR ZIP, Y float32"),
            "motion_vectors": ("96x48/motion_vectors.exr", "OpenEXR ZIP, R G B float32")})
        self.assertEqual(tier["albedo"]["alpha_sidecar"], "96x48/albedo_alpha.png")
        self.assertEqual(tier["albedo_alpha"]["raw_channel"], "albedo")
        self.assertEqual(tier["ui"]["alpha_sidecar"], "96x48/ui_alpha.png")
        self.assertEqual(tier["ui_alpha"]["raw_channel"], "ui")
        self.assertEqual(entry["name"], "123456ab-40")
        self.assertEqual(tier["depth"]["size"], [96, 48])
        self.assertIn("reverse-Z", tier["depth"]["meaning"])
        self.assertIn("OPENCV_IO_ENABLE_OPENEXR", (self.work / "out" / "README.md").read_text(encoding="utf-8"))
        readme = (self.work / "out" / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("ui_layer", readme, "only channels exported")
        self.assertNotIn("previous_of", readme, "only when previous frames are exported")
        with OpenEXR.File(str(folder / tier["lit_hdr"]["file"])) as f:
            self.assertEqual(f.header()["compression"], OpenEXR.ZIP_COMPRESSION)
            self.assertEqual(f.channels()["RGB"].pixels.dtype, np.float16)
        self.assertIn("motion_vectors", out)

    def test_ui_layer_keeps_its_alpha(self):
        layer = self.rgba(8, 4, self.rng.integers(0, 256, (4, 8)))   # premultiplied UI colour, alpha: both kept as they are
        frame = write_frame(self.work / "in" / "ds-test-123456ab-40", {(8, 4): {"ui_layer": layer.tobytes()}})
        code, out = run(frame, "--out", self.work / "out", "--workers", 1)
        self.assertEqual(code, 0, out)
        folder, entry = exported(self.work / "out", "ds-test-123456ab-40")
        item = entry["tiers"]["8x4"]["ui_layer"]
        self.assertEqual((item["file"], item["format"]), ("8x4/ui_layer.png", "PNG 8 位 RGBA"))
        self.assertEqual(rebuild_raw(item, folder), layer.tobytes())
        for source in (frame, folder):
            self.assertEqual(load_frame(source)["8x4"]["ui_layer"].tobytes(), layer.tobytes())
        readme = (self.work / "out" / "README.md").read_text(encoding="utf-8")
        self.assertIn("ui_layer.png", readme)
        self.assertNotIn("= ui.png", readme)   # the composite is checked against ui.png in the limitations, not promised
        # a frame converted by an earlier version keeps its PNG on a later run, and its description is the current one:
        # whether the later run is given only new frames or this one again
        meta = json.loads((folder / "frame.json").read_text(encoding="utf-8"))
        kept = dict(meta["tiers"]["8x4"]["ui_layer"])
        png = (folder / "8x4" / "ui_layer.png").read_bytes()
        new = write_frame(self.work / "in" / "ds-test-123456ab-41", {(8, 4): {"tonemapped": self.rgba(8, 4).tobytes()}},
                          "123456ab-41")
        for source in (new, frame):
            meta["tiers"]["8x4"]["ui_layer"]["meaning"] = "只有界面的一层: A=255-(叠在白底上-叠在黑底上) 三通道之和除以 3 向下取整"
            (folder / "frame.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            code, out = run(source, "--out", self.work / "out", "--workers", 1)
            self.assertEqual(code, 0, out)
            again = exported(self.work / "out", "ds-test-123456ab-40")[1]["tiers"]["8x4"]["ui_layer"]
            self.assertEqual(again, kept)
            self.assertEqual((folder / "8x4" / "ui_layer.png").read_bytes(), png)

    def test_previous_frames_are_explained_while_the_output_has_one(self):
        plain = write_frame(self.work / "in" / "ds-test-123456ab-39", {(8, 4): {"tonemapped": self.rgba(8, 4).tobytes()}}, "123456ab-39")
        frame = write_frame(self.work / "in" / "ds-test-123456ab-40", {(8, 4): {"tonemapped": self.rgba(8, 4).tobytes()}})
        meta = json.loads((frame / "frame.json").read_text(encoding="utf-8"))
        (frame / "frame.json").write_text(json.dumps({**meta, "previous_of": 41}), encoding="utf-8")
        for source, explained in ((plain, False), (frame, True), (plain, True)):   # the last run skips its converted frame
            code, out = run(source, "--out", self.work / "out", "--workers", 1)
            self.assertEqual(code, 0, out)
            self.assertEqual("previous_of" in (self.work / "out" / "README.md").read_text(encoding="utf-8"), explained)
        self.assertEqual(exported(self.work / "out", "ds-test-123456ab-40")[1]["previous_of"], 41)

    def test_the_readme_covers_every_frame_in_the_output_including_earlier_runs(self):
        layer = self.rgba(8, 4, self.rng.integers(0, 256, (4, 8))).tobytes()
        with_layer = write_frame(self.work / "in" / "ds-test-123456ab-41", {(8, 4): {"ui_layer": layer}}, "123456ab-41")
        plain = write_frame(self.work / "in" / "ds-test-123456ab-40", {(8, 4): {"tonemapped": self.rgba(8, 4).tobytes()}})
        for first, second in ((with_layer, plain), (plain, with_layer)):
            out = self.work / f"out-{first.name}"
            for frame in (first, second, first):   # the last run skips the frame it already converted
                code, log = run(frame, "--out", out, "--workers", 1)
                self.assertEqual(code, 0, log)
                if frame is with_layer or (out / "ds-test-123456ab-41").exists():
                    self.assertIn("ui_layer.png", (out / "README.md").read_text(encoding="utf-8"))

    def test_every_depth_code_survives_float32(self):
        """All 2^24 depth codes in one 4096×4096 tier: float32 of code / (2^24 − 1) tells every code apart."""
        depth = np.arange(1 << 24, dtype=np.uint32).reshape(4096, 4096)
        frame = write_frame(self.work / "in" / "d", {(4096, 4096): {"depth": words(depth, bottom_first=False)}})
        self.assertEqual(run(frame, "--out", self.work / "out", "--workers", 1)[0], 0)
        folder, entry = exported(self.work / "out", "d")
        rebuilt = rebuild_raw(entry["tiers"]["4096x4096"]["depth"], folder)
        self.assertEqual(rebuilt, (frame / "4096x4096" / "depth.raw").read_bytes())

    def test_lit_hdr_codes_half_cannot_hold_are_stored_as_float32(self):
        # read_frame decodes the all-ones exponent (Inf/NaN in the spec) as 65536–130048, past half's 65504.
        lit = np.array([[(31 << 6) | 63, (30 << 6) | 63], [15 << 6, 1]], np.uint32)
        frame = write_frame(self.work / "in" / "f", {(2, 2): {"lit_hdr": words(lit)}})
        self.assertEqual(run(frame, "--out", self.work / "out", "--workers", 1)[0], 0)
        folder, entry = exported(self.work / "out", "f")
        item = entry["tiers"]["2x2"]["lit_hdr"]
        self.assertEqual(item["format"], "OpenEXR ZIP, R G B float32 (有 half 表示不了的值)")
        self.assertEqual(OpenEXR.File(str(folder / item["file"])).channels()["RGB"].pixels.dtype, np.float32)
        self.assertEqual(rebuild_raw(item, folder), (frame / "2x2" / "lit_hdr.raw").read_bytes())
        self.assertEqual(load_frame(frame)["2x2"]["lit_hdr"][0, 0, 0], 130048.0)

    def test_outputs_are_top_row_first(self):
        w, h = 6, 4
        top = self.rgba(w, h)
        top[0, :, :3] = (250, 0, 0)
        depth = np.zeros((h, w), np.uint32)
        depth[0] = 0xFFFFFF
        lit = np.zeros((h, w), np.uint32)
        lit[0] = 15 << 6                                # R = 1.0 on the top row only
        mv = np.full((h, w), (509 << 20) | (509 << 10), np.uint32)
        mv[0] = (600 << 20) | (509 << 10) | 1023        # the top row moves right and is flagged
        frame = write_frame(self.work / "in" / "f", {(w, h): {
            "tonemapped": top[::-1].tobytes(), "ui": top.tobytes(), "depth": words(depth), "lit_hdr": words(lit),
            "motion_vectors": words(mv)}})            # ui is stored top row first, the rest bottom row first
        self.assertEqual(run(frame, "--out", self.work / "out", "--workers", 1)[0], 0)
        tier = self.work / "out" / "f" / f"{w}x{h}"
        for name in ("tonemapped.png", "ui.png"):
            with Image.open(tier / name) as image:
                np.testing.assert_array_equal(np.asarray(image)[0], top[0, :, :3], err_msg=name)
                self.assertFalse((np.asarray(image)[1:, :, 0] == 250).all())
        self.assertEqual(OpenEXR.File(str(tier / "depth.exr")).channels()["Y"].pixels[:, 0].tolist(), [1, 0, 0, 0])
        lit_red = OpenEXR.File(str(tier / "lit_hdr.exr")).channels()["RGB"].pixels[:, 0, 0]
        self.assertEqual(lit_red.tolist(), [1, 0, 0, 0])
        moves = OpenEXR.File(str(tier / "motion_vectors.exr")).channels()["RGB"].pixels[:, 0]
        self.assertGreater(moves[0, 0], 0)            # right is +x, as read_frame says
        self.assertEqual(moves[:, 2].tolist(), [1, 0, 0, 0])
        self.assertEqual(moves[1:, :2].tolist(), [[0, 0]] * 3)

    def test_tar_inputs_and_parallel_workers(self):
        version = self.work / "ds-test"
        for i in (0, 1):
            self.full_frame(version / f"123456ab-{40 + i}", f"123456ab-{40 + i}")
        whole = self.work / "ds-test.tar"
        with tarfile.open(whole, "w") as tar:
            tar.add(version, "ds-test")
        one = self.work / "ds-test-123456ab-41.tar"
        with tarfile.open(one, "w") as tar:
            tar.add(version / "123456ab-41", "ds-test-123456ab-41")
        code, out = run(whole, one, "--out", self.work / "out", "--workers", 2)
        self.assertEqual(code, 0, out)
        for name, source in (("ds-test/123456ab-40", version / "123456ab-40"),
                             ("ds-test/123456ab-41", version / "123456ab-41"),
                             ("ds-test-123456ab-41", version / "123456ab-41")):
            self.assert_lossless(source, *exported(self.work / "out", name))
        gz = self.work / "ds-test.tar.gz"
        with tarfile.open(gz, "w:gz") as tar:
            tar.add(version, "ds-test")
        with self.assertRaisesRegex(ExportError, "压缩过的 tar"):
            run(gz, "--out", self.work / "out2")

    def test_resume_skips_finished_frames_and_redoes_partial_ones(self):
        for i in (0, 1):
            self.full_frame(self.work / "in" / f"f{i}", f"123456ab-{40 + i}")
        out = self.work / "out"
        self.assertEqual(run(self.work / "in", "--out", out, "--workers", 2)[0], 0)
        done = (out / "f0" / "frame.json").stat().st_mtime_ns
        # f1 was cut off half way: its finished folder is gone and a .partial one is left.
        (out / "f1").rename(out / ".f1.partial")
        (out / ".f1.partial" / "frame.json").unlink()
        code, text = run(self.work / "in", "--out", out, "--workers", 2)
        self.assertEqual(code, 0)
        self.assertIn("2 帧: 1 帧已经转好, 跳过; 转 1 帧", text)
        self.assertIn("[1/1] f1", text)
        self.assertEqual((out / "f0" / "frame.json").stat().st_mtime_ns, done)
        self.assertFalse((out / ".f1.partial").exists())
        self.assert_lossless(self.work / "in" / "f1", *exported(out, "f1"))
        self.assertIn("2 帧: 2 帧已经转好, 跳过; 转 0 帧", run(self.work / "in", "--out", out)[1])
        # Different raw data under the same frame name is not taken as already done.
        self.full_frame(self.work / "in" / "f0", "123456ab-40")
        with self.assertRaisesRegex(ExportError, "不是同一份 raw"):
            run(self.work / "in", "--out", out)

    def test_a_readback_that_differs_stops_the_run(self):
        frame, _ = self.full_frame(self.work / "in" / "f")
        real = export_compact.OpenEXR.File

        def tampered(*args, **kwargs):
            f = real(*args, **kwargs)
            if args and isinstance(args[0], str) and args[0].endswith("depth.exr"):
                f.channels()["Y"].pixels[0, 0] += 1e-3
            return f
        with patch.object(export_compact.OpenEXR, "File", side_effect=tampered):
            with self.assertRaisesRegex(ExportError, r"f: .*depth.exr: EXR 读回来和 raw 解码的数组不一致"):
                run(frame, "--out", self.work / "out", "--workers", 1)
        self.assertEqual(sorted(p.name for p in (self.work / "out").iterdir()), ["README.md"])   # no half frame
        png = Image.Image.save

        def lossy(image, path, *args, **kwargs):
            png(image.point(lambda v: v // 2 * 2) if str(path).endswith("albedo.png") else image, path, *args, **kwargs)
        with patch.object(Image.Image, "save", lossy):
            with self.assertRaisesRegex(ExportError, "albedo.png: PNG 读回来和 raw 解码的数组不一致"):
                run(frame, "--out", self.work / "out", "--workers", 1)

    def test_bad_downloads_stop_the_run(self):
        frame, _ = self.full_frame(self.work / "in" / "c")
        raw = frame / "64x32" / "depth.raw"
        raw.write_bytes(b"\x01" + raw.read_bytes()[1:])
        with self.assertRaisesRegex(ExportError, "c: 64x32/depth.raw: sha256 和 frame.json 不一致"):
            run(frame, "--out", self.work / "out", "--workers", 2)   # an error in a worker process stops the run too
        script = Path(export_compact.__file__)
        done = subprocess.run([sys.executable, "-I", script, frame, "--out", self.work / "out"],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 1)
        self.assertIn("64x32/depth.raw: sha256 和 frame.json 不一致", done.stderr)
        self.assertFalse(any(p.name.endswith(".partial") for p in (self.work / "out").iterdir()))

    def test_depth_stencil_bits_get_their_own_channel(self):
        # words() encodes screen-order (top_first) into bottom-first raw bytes
        depth_screen = np.array([[0x01000005, 0xFF000010], [0x00000020, 0x10000030]], np.uint32)
        raw_bytes = words(depth_screen)
        frame = write_frame(self.work / "in" / "s", {(2, 2): {"depth": raw_bytes}})
        run(frame, "--out", self.work / "out")
        entry = json.loads((self.work / "out" / "s" / "frame.json").read_text(encoding="utf-8"))
        self.assertEqual(entry["tiers"]["2x2"]["depth"]["format"], "OpenEXR ZIP, Y S float32")
        self.assertIn("stencil", entry["tiers"]["2x2"]["depth"]["meaning"])
        channels = OpenEXR.File(str(self.work / "out" / "s" / "2x2" / "depth.exr"),
                                separate_channels=True).channels()
        self.assertEqual(sorted(channels), ["S", "Y"])
        self.assertEqual(channels["S"].pixels.tolist(), [[1.0, 255.0], [0.0, 16.0]])
        self.assertEqual(rebuild_raw(entry["tiers"]["2x2"]["depth"], self.work / "out" / "s"), raw_bytes)
        loaded = load_frame(self.work / "out" / "s")["2x2"]["depth"]
        expected_y = decode("depth", {"size": [2, 2], "format": "D24_UNORM_S8_UINT(129)"}, raw_bytes)
        np.testing.assert_array_equal(loaded, expected_y)

    def test_depth_stencil_top_first_unit(self):
        # Pure unit check (also runs without OpenEXR): top_first keeps row order for both Y and S, all-zero stencil omits S.
        d_nz = np.array([[0x01000005, 0xFF000010], [0x00000020, 0x10000030]], "<u4")
        item_tf = {"file": "2x2/depth.raw", "size": [2, 2], "format": "D24_UNORM_S8_UINT(129) depth aspect", "row_order": "top_first"}
        chans, dtype, (fmt, meaning) = export_compact.depth(item_tf, d_nz.tobytes())
        self.assertEqual(dtype, np.float32)
        self.assertEqual(fmt, "OpenEXR ZIP, Y S float32")
        self.assertEqual(sorted(chans), ["S", "Y"])
        self.assertEqual(chans["S"].tolist(), [[1.0, 255.0], [0.0, 16.0]])
        self.assertIn("stencil", meaning)
        # bottom-first flips S to match Y
        item_bf = {"file": "2x2/depth.raw", "size": [2, 2], "format": "D24_UNORM_S8_UINT(129)"}
        chans_bf, _, (fmt_bf, _) = export_compact.depth(item_bf, d_nz.tobytes())
        self.assertEqual(fmt_bf, "OpenEXR ZIP, Y S float32")
        self.assertEqual(chans_bf["S"].tolist(), [[0.0, 16.0], [1.0, 255.0]])
        # all-zero stencil omits S channel (unchanged for existing datasets)
        d_zero = np.array([[0x00000005, 0x00000010]], "<u4")
        chans_z, _, (fmt_z, meaning_z) = export_compact.depth(
            {"file": "2x1/depth.raw", "size": [2, 1], "format": "D24_UNORM_S8_UINT(129)", "row_order": "top_first"},
            d_zero.tobytes(),
        )
        self.assertEqual(fmt_z, "OpenEXR ZIP, Y float32")
        self.assertEqual(list(chans_z), ["Y"])
        self.assertIn("stencil 全是 0", meaning_z)

    def test_motion_vector_alpha_bits_get_their_own_channel(self):
        mv = np.array([[(3 << 30) | (509 << 20) | (509 << 10), (509 << 20) | (509 << 10) | 1023]], np.uint32)
        frame = write_frame(self.work / "in" / "m", {(2, 1): {"motion_vectors": words(mv)}})
        run(frame, "--out", self.work / "out")
        entry = json.loads((self.work / "out" / "m" / "frame.json").read_text(encoding="utf-8"))
        self.assertEqual(entry["tiers"]["2x1"]["motion_vectors"]["format"], "OpenEXR ZIP, R G B A float32")
        channels = OpenEXR.File(str(self.work / "out" / "m" / "2x1" / "motion_vectors.exr"),
                                separate_channels=True).channels()
        self.assertEqual(channels["A"].pixels.tolist(), [[1.0, 0.0]])
        self.assertEqual(channels["B"].pixels.tolist(), [[0.0, 1.0]])

    def test_missing_openexr_says_how_to_install_it(self):
        frame, _ = self.full_frame(self.work / "in" / "f")
        with patch.object(export_compact, "OpenEXR", None):
            with self.assertRaisesRegex(ExportError, "pip install -i https://mirrors.aliyun.com/pypi/simple OpenEXR"):
                run(frame, "--out", self.work / "out")

    def test_ue5_r16g16_motion_vectors_export_and_reject_mismatched_row_order(self):
        raw_u16 = np.array([
            [[0, 0], [32768 + 6554, 32768 - 3277]],
        ], dtype="<u2")
        data = raw_u16.tobytes()
        item_ok = {"file": "2x1/motion_vectors.raw", "size": [2, 1], "format": "R16G16_UNORM(77)", "row_order": "top_first"}
        chans, dtype, (fmt, meaning) = export_compact.motion_vectors(item_ok, data)
        self.assertEqual(dtype, np.float32)
        self.assertEqual(fmt, "OpenEXR ZIP, R G B float32")
        self.assertIn("UE5 SceneVelocity", meaning)
        self.assertEqual(chans["B"].tolist(), [[0.0, 1.0]])
        self.assertAlmostEqual(float(chans["R"][0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(chans["R"][0, 1]), (6554 / 65535.0) * 4.0, places=5)
        self.assertAlmostEqual(float(chans["G"][0, 1]), (3277 / 65535.0) * 2.0, places=5)
        # Reject R16G16_UNORM without top_first and A2R10G10B10_UNORM with top_first
        with self.assertRaisesRegex(ExportError, "row_order=top_first"):
            export_compact.motion_vectors(
                {"file": "2x1/motion_vectors.raw", "size": [2, 1], "format": "R16G16_UNORM(77)"}, data
            )
        with self.assertRaisesRegex(ExportError, "row_order=top_first"):
            export_compact.motion_vectors(
                {"file": "2x1/motion_vectors.raw", "size": [2, 1], "format": "A2R10G10B10_UNORM(58)", "row_order": "top_first"},
                data,
            )

    def test_already_done_rejects_raw_format_row_order_or_size_change(self):
        raw_u16 = np.array([[[0, 0], [32768 + 6554, 32768 - 3277]]], dtype="<u2")
        data = raw_u16.tobytes()
        sha = hashlib.sha256(data).hexdigest()
        src_item = {
            "file": "2x1/motion_vectors.raw",
            "size": [2, 1],
            "format": "R16G16_UNORM(77)",
            "row_order": "top_first",
            "bytes": len(data),
            "sha256": sha,
        }
        src_meta = {"frame": 1, "tiers": {"2x1": {"motion_vectors": src_item}}}
        out_root = self.work / "out_mv_reuse"
        done_dir = out_root / "f1"
        done_dir.mkdir(parents=True)
        done_entry = {
            "frame": 1,
            "tiers": {
                "2x1": {
                    "motion_vectors": {
                        "file": "2x1/motion_vectors.exr",
                        "size": [2, 1],
                        "format": "OpenEXR ZIP, R G B float32",
                        "row_order": "top_first",
                        "raw": {k: src_item[k] for k in ("format", "bytes", "sha256", "row_order")},
                    }
                }
            },
        }
        (done_dir / "2x1").mkdir(parents=True)
        (done_dir / "2x1" / "motion_vectors.exr").write_bytes(b"FAKE_EXR_CONTENT")
        (done_dir / "frame.json").write_text(json.dumps(done_entry), encoding="utf-8")

        # Identical source metadata AND intact disk output -> skip cleanly
        self.assertTrue(export_compact.already_done(out_root, "f1", src_meta))

        # Codex A3: deleting the output EXR on disk MUST cause already_done to return False!
        (done_dir / "2x1" / "motion_vectors.exr").unlink()
        self.assertFalse(export_compact.already_done(out_root, "f1", src_meta))
        (done_dir / "2x1" / "motion_vectors.exr").write_bytes(b"FAKE_EXR_CONTENT")

        # Removing row_order while keeping identical bytes/sha256 -> refuse reuse
        no_row_order = json.loads(json.dumps(src_meta))
        del no_row_order["tiers"]["2x1"]["motion_vectors"]["row_order"]
        with self.assertRaisesRegex(ExportError, "不是同一份 raw"):
            export_compact.already_done(out_root, "f1", no_row_order)

        # Switching format to Unity A2R10G10B10_UNORM (same bytes/sha256) -> refuse reuse
        unity_meta = json.loads(json.dumps(no_row_order))
        unity_meta["tiers"]["2x1"]["motion_vectors"]["format"] = "A2R10G10B10_UNORM(58)"
        with self.assertRaisesRegex(ExportError, "不是同一份 raw"):
            export_compact.already_done(out_root, "f1", unity_meta)

        # End-to-end run() verification when OpenEXR is available
        if OpenEXR is not None:
            in_dir = self.work / "in_mv_reuse" / "f1"
            (in_dir / "2x1").mkdir(parents=True)
            (in_dir / "2x1" / "motion_vectors.raw").write_bytes(data)
            (in_dir / "frame.json").write_text(json.dumps(src_meta), encoding="utf-8")
            exr_out = self.work / "out_mv_exr"
            self.assertEqual(run(in_dir, "--out", exr_out)[0], 0)
            self.assertEqual(run(in_dir, "--out", exr_out)[0], 0)  # identical rerun skips cleanly
            (in_dir / "frame.json").write_text(json.dumps(no_row_order), encoding="utf-8")
            with self.assertRaisesRegex(ExportError, "不是同一份 raw"):
                run(in_dir, "--out", exr_out)
            (in_dir / "frame.json").write_text(json.dumps(unity_meta), encoding="utf-8")
            with self.assertRaisesRegex(ExportError, "不是同一份 raw"):
                run(in_dir, "--out", exr_out)

    def test_readme_omits_ui_row_when_only_ui_layer_present(self):
        rm_only = export_compact.readme({"tonemapped", "ui_layer"})
        self.assertIn("| ui_layer.png |", rm_only)
        self.assertNotIn("| ui.png |", rm_only)
        rm_both = export_compact.readme({"tonemapped", "ui", "ui_layer"})
        self.assertIn("| ui_layer.png |", rm_both)
        self.assertIn("| ui.png |", rm_both)

    def test_tonemapped_constant_zero_alpha_exports_rgb_losslessly(self):
        w, h = 16, 8
        tm_a0 = self.rgba(w, h, alpha=0)
        tm_mixed = self.rgba(w, h, alpha=0)
        tm_mixed[0, 0, 3] = 128
        alb_a0 = self.rgba(w, h, alpha=0)
        ui_layer_a0 = self.rgba(w, h, alpha=0)

        frame_a0 = write_frame(
            self.work / "in" / "roco-a0",
            {(w, h): {"tonemapped": tm_a0.tobytes(), "albedo": alb_a0.tobytes(), "ui_layer": ui_layer_a0.tobytes()}},
            "roco-a0",
        )
        # Mark top_first on tonemapped as GLES Roco does
        meta = json.loads((frame_a0 / "frame.json").read_text(encoding="utf-8"))
        meta["tiers"][f"{w}x{h}"]["tonemapped"]["row_order"] = "top_first"
        (frame_a0 / "frame.json").write_text(json.dumps(meta), encoding="utf-8")

        out = self.work / "out_a0"
        code, log = run(frame_a0, "--out", out, "--workers", 1)
        self.assertEqual(code, 0, log)
        folder, entry = exported(out, "roco-a0")
        tier = entry["tiers"][f"{w}x{h}"]
        self.assertEqual(tier["tonemapped"]["format"], "PNG 8 位 RGB")
        self.assertEqual(tier["tonemapped"]["alpha_omitted_constant"], 0)
        self.assertIn("alpha 全是 0", tier["tonemapped"]["meaning"])
        with Image.open(folder / tier["tonemapped"]["file"]) as im:
            self.assertEqual(im.mode, "RGB")
            np.testing.assert_array_equal(np.asarray(im), tm_a0[..., :3])
        self.assertEqual(rebuild_raw(tier["tonemapped"], folder), tm_a0.tobytes())
        # Only ui_layer keeps RGBA; albedo with constant A=0 exports pure 8-bit RGB (zero black-patch trap)
        self.assertEqual(tier["albedo"]["format"], "PNG 8 位 RGB")
        self.assertEqual(tier["albedo"]["alpha_omitted_constant"], 0)
        self.assertEqual(rebuild_raw(tier["albedo"], folder), alb_a0.tobytes())
        self.assertEqual(tier["ui_layer"]["format"], "PNG 8 位 RGBA")
        self.assertNotIn("alpha_omitted_constant", tier["ui_layer"])
        # refresh_meanings preserves the alpha=0 description on rerun
        export_compact.refresh_meanings(out, "roco-a0")
        refreshed = exported(out, "roco-a0")[1]["tiers"][f"{w}x{h}"]["tonemapped"]
        self.assertIn("alpha 全是 0", refreshed["meaning"])
        self.assertEqual(refreshed["alpha_omitted_constant"], 0)

        # Mixed alpha on tonemapped exports pure 8-bit RGB + lossless 8-bit grayscale sidecar
        frame_mix = write_frame(self.work / "in" / "roco-mix", {(w, h): {"tonemapped": tm_mixed.tobytes()}}, "roco-mix")
        self.assertEqual(run(frame_mix, "--out", out, "--workers", 1)[0], 0)
        folder_mix, entry_mix = exported(out, "roco-mix")
        tm_mix_item = entry_mix["tiers"][f"{w}x{h}"]["tonemapped"]
        self.assertEqual(tm_mix_item["format"], "PNG 8 位 RGB")
        self.assertEqual(tm_mix_item["alpha_sidecar"], f"{w}x{h}/tonemapped_alpha.png")
        self.assertNotIn("alpha_omitted_constant", tm_mix_item)
        self.assertEqual(rebuild_raw(tm_mix_item, folder_mix), tm_mixed.tobytes())

    def test_repack_compact_converts_alpha0_rgba_to_rgb_losslessly(self):
        w, h = 16, 8
        tm_a0 = self.rgba(w, h, alpha=0)
        alb_a0 = self.rgba(w, h, alpha=0)
        # Build a synthetic old compact directory (where tonemapped.png was saved as RGBA with A=0)
        old_root = self.work / "old_compact"
        fdir = old_root / "f0001"
        tdir = fdir / f"{w}x{h}"
        tdir.mkdir(parents=True)
        tm_path = tdir / "tonemapped.png"
        alb_path = tdir / "albedo.png"
        depth_path = tdir / "depth.exr"
        Image.fromarray(tm_a0, "RGBA").save(tm_path, format="PNG")
        Image.fromarray(alb_a0, "RGBA").save(alb_path, format="PNG")
        depth_fake = b"FAKE-EXR-PAYLOAD-0123456789"
        depth_path.write_bytes(depth_fake)

        tm_raw_sha = hashlib.sha256(tm_a0.tobytes()).hexdigest()
        alb_raw_sha = hashlib.sha256(alb_a0.tobytes()).hexdigest()
        old_meta = {
            "frame": 1001,
            "tiers": {
                f"{w}x{h}": {
                    "tonemapped": {
                        "file": f"{w}x{h}/tonemapped.png",
                        "size": [w, h],
                        "format": "PNG 8 位 RGBA",
                        "meaning": "成品色 (tonemapped): R G B 是画面颜色, A 按 raw 原样保留",
                        "row_order": "top_first",
                        "bytes": tm_path.stat().st_size,
                        "sha256": hashlib.sha256(tm_path.read_bytes()).hexdigest(),
                        "raw": {"format": "R8G8B8A8_UNORM(37)", "bytes": len(tm_a0.tobytes()), "sha256": tm_raw_sha, "row_order": "top_first"},
                    },
                    "albedo": {
                        "file": f"{w}x{h}/albedo.png",
                        "size": [w, h],
                        "format": "PNG 8 位 RGBA",
                        "meaning": "固有色",
                        "row_order": "top_first",
                        "bytes": alb_path.stat().st_size,
                        "sha256": hashlib.sha256(alb_path.read_bytes()).hexdigest(),
                        "raw": {"format": "R8G8B8A8_UNORM(37)", "bytes": len(alb_a0.tobytes()), "sha256": alb_raw_sha, "row_order": "top_first"},
                    },
                    "depth": {
                        "file": f"{w}x{h}/depth.exr",
                        "size": [w, h],
                        "format": "OpenEXR ZIP, Y float32",
                        "meaning": "深度",
                        "row_order": "top_first",
                        "bytes": len(depth_fake),
                        "sha256": hashlib.sha256(depth_fake).hexdigest(),
                        "raw": {"format": "D24_UNORM_S8_UINT(129)", "bytes": w * h * 4, "sha256": "0" * 64, "row_order": "top_first"},
                    },
                }
            },
        }
        (fdir / "frame.json").write_text(json.dumps(old_meta, ensure_ascii=False), encoding="utf-8")

        new_root = self.work / "new_compact"
        # Works even without OpenEXR installed
        with patch.object(export_compact, "OpenEXR", None):
            code, log = run("--repack-compact", old_root, "--out", new_root, "--workers", 1)
        self.assertEqual(code, 0, log)
        folder, entry = exported(new_root, "f0001")
        tier = entry["tiers"][f"{w}x{h}"]
        self.assertEqual(tier["tonemapped"]["format"], "PNG 8 位 RGB")
        self.assertEqual(tier["tonemapped"]["alpha_omitted_constant"], 0)
        self.assertIn("alpha 全是 0", tier["tonemapped"]["meaning"])
        self.assertEqual(tier["tonemapped"]["raw"]["sha256"], tm_raw_sha)
        with Image.open(folder / tier["tonemapped"]["file"]) as im:
            self.assertEqual(im.mode, "RGB")
            np.testing.assert_array_equal(np.asarray(im), tm_a0[..., :3])
        self.assertEqual(rebuild_raw(tier["tonemapped"], folder), tm_a0.tobytes())
        # albedo with constant A=0 is also converted to pure 8-bit RGB, depth copied bit-exact
        self.assertEqual(tier["albedo"]["format"], "PNG 8 位 RGB")
        self.assertEqual(tier["albedo"]["alpha_omitted_constant"], 0)
        self.assertEqual(rebuild_raw(tier["albedo"], folder), alb_a0.tobytes())
        self.assertEqual((folder / tier["depth"]["file"]).read_bytes(), depth_fake)
        # README includes NDC formulas
        readme = (new_root / "README.md").read_text(encoding="utf-8")
        self.assertIn("P[1, 1] < 0", readme)
        self.assertIn("2.0 * (v + 0.5) / H - 1.0", readme)
        self.assertIn("1.0 - 2.0 * (v + 0.5) / H", readme)
        # Resume skips already repacked frame cleanly
        code2, log2 = run("--repack-compact", old_root, "--out", new_root, "--workers", 1)
        self.assertEqual(code2, 0, log2)
        self.assertIn("1 帧已经转好, 跳过; 转 0 帧", log2)
        # In-place overwrite is rejected
        with self.assertRaisesRegex(ExportError, "原地覆盖"):
            run("--repack-compact", old_root, "--out", old_root, "--workers", 1)
        # Tampered compact PNG is rejected
        tm_path.write_bytes(tm_path.read_bytes() + b"\x00")
        with self.assertRaisesRegex(ExportError, "frame.json 写的是"):
            run("--repack-compact", old_root, "--out", self.work / "new_compact_bad", "--workers", 1)

    def test_readme_documents_ndc_convention_and_alpha0(self):
        rm_text = export_compact.readme({"tonemapped", "depth"}, pairs=True)
        self.assertIn("previous_of", rm_text)
        self.assertIn("P[1, 1] < 0", rm_text)
        self.assertIn("P[1, 1] > 0", rm_text)
        self.assertIn("2.0 * (v + 0.5) / H - 1.0", rm_text)
        self.assertIn("1.0 - 2.0 * (v + 0.5) / H", rm_text)
        self.assertIn("alpha_omitted_constant", rm_text)
        self.assertIn("albedo_alpha.png", rm_text)
        self.assertIn("normal_alpha.png", rm_text)
        self.assertIn("material_alpha.png", rm_text)

    def test_repack_compact_splits_gbuffer_rgba_and_unifies_standard_z_depth_with_pose_invariance(self):
        import camera_pose_qc

        w, h = 48, 24
        old_root = self.work / "old_hm71"
        n_near, f_far = 0.25, 6000.0
        # OpenGL ES [0,1]-normalized standard-Z projection (P[1,1]>0, P[2,2]=-f/(f-n), P[2,3]=-f*n/(f-n))
        P_std = np.array([
            [2.41 / (w / float(h)), 0.0, 0.0, 0.0],
            [0.0, 2.41, 0.0, 0.0],
            [0.0, 0.0, -f_far / (f_far - n_near), -f_far * n_near / (f_far - n_near)],
            [0.0, 0.0, -1.0, 0.0],
        ], dtype=np.float64)
        V0 = np.eye(4, dtype=np.float64)
        V1 = np.eye(4, dtype=np.float64)
        V1[0, 3] = 0.15  # 15 cm horizontal camera shift

        # Synthetic 3D plane at z_eye = -5.0 m -> standard-Z depth in [0.85, 0.99]
        z_eye = np.linspace(-3.0, -25.0, w, dtype=np.float64)[None, :].repeat(h, axis=0)
        d_std = ((-f_far / (f_far - n_near)) * z_eye - f_far * n_near / (f_far - n_near)) / (-z_eye)
        d_std = d_std.astype(np.float32)
        stencil = np.zeros((h, w), dtype=np.float32)
        stencil[2, 3] = 7.0

        # Ground-truth static MV under Standard-Z
        mv_gt, valid_gt = camera_pose_qc.predict_static_mv_from_depth(d_std, V1, P_std, V0, P_std)
        self.assertTrue(valid_gt.all())

        alb = self.rgba(w, h, self.rng.choice([0, 1, 57], (h, w)))
        norm = self.rgba(w, h, self.rng.integers(0, 256, (h, w)))
        mat = self.rgba(w, h, self.rng.choice([0, 2, 4, 5], (h, w)))
        ui_l = self.rgba(w, h, self.rng.integers(0, 256, (h, w)))

        for idx, (fname, V) in enumerate([("f0001", V0), ("f0002", V1)]):
            fdir = old_root / fname
            tdir = fdir / f"{w}x{h}"
            tdir.mkdir(parents=True)
            tiers = {}
            for ch, arr in [("albedo", alb), ("normal", norm), ("material", mat), ("ui_layer", ui_l)]:
                p = tdir / f"{ch}.png"
                Image.fromarray(arr, "RGBA").save(p, format="PNG")
                b = p.read_bytes()
                tiers[ch] = {
                    "file": f"{w}x{h}/{ch}.png",
                    "size": [w, h],
                    "format": "PNG 8 位 RGBA",
                    "meaning": ch,
                    "row_order": "top_first",
                    "bytes": len(b),
                    "sha256": hashlib.sha256(b).hexdigest(),
                    "raw": {"format": "R8G8B8A8_UNORM(37)", "bytes": arr.size, "sha256": hashlib.sha256(arr.tobytes()).hexdigest(), "row_order": "top_first"},
                }
            dp = tdir / "depth.exr"
            export_compact.write_exr(dp, {"Y": d_std, "S": stencil}, np.float32)
            db = dp.read_bytes()
            tiers["depth"] = {
                "file": f"{w}x{h}/depth.exr",
                "size": [w, h],
                "format": "OpenEXR ZIP, Y S float32",
                "meaning": "standard-Z",
                "row_order": "top_first",
                "depth_convention": "standard_z_gles",
                "bytes": len(db),
                "sha256": hashlib.sha256(db).hexdigest(),
                "raw": {"format": "D24_UNORM_S8_UINT(129)", "bytes": w * h * 4, "sha256": "1" * 64, "row_order": "top_first"},
            }
            meta = {
                "frame": 100 + idx,
                "camera_view": [float(x) for x in V.reshape(16)],
                "camera_proj": [float(x) for x in P_std.reshape(16)],
                "camera_vp": [float(x) for x in (P_std @ V).reshape(16)],
                "camera_zbuffer_params": [1.0 - f_far / n_near, f_far / n_near, (1.0 - f_far / n_near) / f_far, 1.0 / n_near],
                "camera_meta": {"reverse_z": False},
                "tiers": {f"{w}x{h}": tiers},
            }
            # Simulate RT6-02 (HM 7.1 stereo): frame 0 relies solely on camera_meta.reverse_z=False (no depth_convention)
            if idx == 0:
                tiers["depth"].pop("depth_convention", None)
            (fdir / "frame.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

        new_root = self.work / "new_hm71_revz"
        code, log = run(
            "--repack-compact", "--unify-depth-reverse-z", "--png-compress-level", "3",
            old_root, "--out", new_root, "--workers", 1,
        )
        self.assertEqual(code, 0, log)

        # Verify pure RGB PNG + lossless grayscale sidecar + hardlink reuse + read_frame roundtrip (dir & tar)
        f1_dir, e1 = exported(new_root, "f0001")
        f2_dir, e2 = exported(new_root, "f0002")
        t1 = e1["tiers"][f"{w}x{h}"]
        t2 = e2["tiers"][f"{w}x{h}"]
        # RT6-02: frame 0 had depth_convention=None & camera_meta.reverse_z=False -> must still convert & set reverse_z=True
        self.assertEqual(e1["depth_convention"], "reverse_z")
        self.assertTrue(e1["camera_meta"]["reverse_z"])
        self.assertEqual(t1["depth"]["depth_convention"], "reverse_z")
        # Unchanged ui_layer.png is hardlinked (zero extra NVMe blocks); rewritten albedo.png gets a fresh inode
        self.assertEqual(
            (old_root / "f0002" / f"{w}x{h}" / "ui_layer.png").stat().st_ino,
            (f2_dir / t2["ui_layer"]["file"]).stat().st_ino,
        )
        self.assertNotEqual(
            (old_root / "f0002" / f"{w}x{h}" / "albedo.png").stat().st_ino,
            (f2_dir / t2["albedo"]["file"]).stat().st_ino,
        )
        readme_text = (new_root / "README.md").read_text(encoding="utf-8")
        self.assertIn("无外层 frames/ 子目录", readme_text)
        self.assertIn("standard_z_gles", readme_text)
        self.assertIn("reverse-Z", readme_text)
        for ch, orig in [("albedo", alb), ("normal", norm), ("material", mat)]:
            self.assertEqual(t2[ch]["format"], "PNG 8 位 RGB")
            self.assertEqual(t2[ch]["alpha_sidecar"], f"{w}x{h}/{ch}_alpha.png")
            self.assertEqual(t2[f"{ch}_alpha"]["raw_channel"], ch)
            with Image.open(f2_dir / t2[ch]["file"]) as im:
                self.assertEqual(im.mode, "RGB")
                np.testing.assert_array_equal(np.asarray(im), orig[..., :3])
            with Image.open(f2_dir / t2[f"{ch}_alpha"]["file"]) as sc_im:
                self.assertEqual(sc_im.mode, "L")
                np.testing.assert_array_equal(np.asarray(sc_im), orig[..., 3])
            self.assertEqual(rebuild_raw(t2[ch], f2_dir), orig.tobytes())
        # ui_layer stays RGBA
        self.assertEqual(t2["ui_layer"]["format"], "PNG 8 位 RGBA")
        # load_frame reconstructs 4-ch normal/material & 3-ch albedo losslessly from dir AND tar!
        loaded_dir = load_frame(f2_dir, check=True)[f"{w}x{h}"]
        np.testing.assert_array_equal(loaded_dir["normal"], norm)
        np.testing.assert_array_equal(loaded_dir["material"], mat)
        np.testing.assert_array_equal(loaded_dir["albedo"], alb[..., :3])
        tar_path = self.work / "f0002.tar"
        with tarfile.open(tar_path, "w") as tar:
            tar.add(f2_dir, "f0002")
        loaded_tar = load_frame(tar_path, check=True)[f"{w}x{h}"]
        np.testing.assert_array_equal(loaded_tar["normal"], norm)
        np.testing.assert_array_equal(loaded_tar["material"], mat)

        # Verify Reverse-Z depth + stencil preservation + exact camera reprojection invariance!
        self.assertEqual(e2["depth_convention"], "reverse_z")
        self.assertEqual(e2["depth_converted_from"], "standard_z_gles")
        self.assertTrue(e2["camera_meta"]["reverse_z"])
        self.assertEqual(t2["depth"]["depth_convention"], "reverse_z")
        with OpenEXR.File(str(f2_dir / t2["depth"]["file"]), separate_channels=True) as exr:
            y_rev = exr.channels()["Y"].pixels
            s_rev = exr.channels()["S"].pixels
        np.testing.assert_array_equal(y_rev, (np.float32(1.0) - d_std).astype(np.float32))
        np.testing.assert_array_equal(s_rev, stencil)
        self.assertLess(float(y_rev.max()), 0.2)
        self.assertGreater(float(y_rev.min()), 0.0)

        alg = camera_pose_qc.check_pose_algebra(e2, width=w, height=h)
        self.assertTrue(alg["ok"], alg)
        P_rev = np.array(e2["camera_proj"], dtype=np.float64).reshape(4, 4)
        mv_rev, valid_rev = camera_pose_qc.predict_static_mv_from_depth(y_rev, V1, P_rev, V0, P_rev)
        self.assertTrue(valid_rev.all())
        max_mv_diff = float(np.max(np.abs(mv_rev - mv_gt)))
        self.assertLess(max_mv_diff, 1e-4, f"Reverse-Z reprojection drift={max_mv_diff}")

        # Idempotency + --no-hardlink-unchanged: repacking an already-converted reverse_z folder must NOT flip depth a second time!
        new_root2 = self.work / "new_hm71_revz_again"
        code2, log2 = run(
            "--repack-compact", "--unify-depth-reverse-z", "--no-hardlink-unchanged",
            new_root, "--out", new_root2, "--workers", 1,
        )
        self.assertEqual(code2, 0, log2)
        self.assertNotEqual(
            (f2_dir / t2["ui_layer"]["file"]).stat().st_ino,
            (new_root2 / "f0002" / t2["ui_layer"]["file"]).stat().st_ino,
        )

        # --exclude-frames (JSON dict) skips excluded frame cleanly
        excl_json = self.work / "excl.json"
        excl_json.write_text(json.dumps({"f0001": "bad frame"}), encoding="utf-8")
        new_root3 = self.work / "new_hm71_excl"
        code3, log3 = run(
            "--repack-compact", "--unify-depth-reverse-z", "--exclude-frames", excl_json,
            old_root, "--out", new_root3, "--workers", 1,
        )
        self.assertEqual(code3, 0, log3)
        self.assertFalse((new_root3 / "f0001").exists())
        self.assertTrue((new_root3 / "f0002" / "frame.json").is_file())

        # already_done_repack returns False if existing output still has legacy RGBA on a non-FORCE_RGBA8 channel
        stale_meta = json.loads((new_root3 / "f0002" / "frame.json").read_text(encoding="utf-8"))
        stale_meta["tiers"][f"{w}x{h}"]["albedo"]["format"] = "PNG 8 位 RGBA"
        (new_root3 / "f0002" / "frame.json").write_text(json.dumps(stale_meta, ensure_ascii=False), encoding="utf-8")
        old_meta_f2 = json.loads((old_root / "f0002" / "frame.json").read_text(encoding="utf-8"))
        self.assertFalse(export_compact.already_done_repack(new_root3, "f0002", old_meta_f2, unify_depth_reverse_z=True))
        f2_dir2, e2_again = exported(new_root2, "f0002")
        self.assertEqual(e2_again["camera_proj"], e2["camera_proj"])
        with OpenEXR.File(str(f2_dir2 / e2_again["tiers"][f"{w}x{h}"]["depth"]["file"]), separate_channels=True) as exr2:
            np.testing.assert_array_equal(exr2.channels()["Y"].pixels, y_rev)

    def test_raw_export_defaults_to_unify_depth_reverse_z_and_supports_opt_out(self):
        import OpenEXR

        w, h = 16, 8
        stage = self.work / "raw_hm71_stdz"
        fdir = stage / "f0001"
        tdir = fdir / f"{w}x{h}"
        tdir.mkdir(parents=True)

        # Raw GLES D24_UNORM_S8_UINT(129): depth in [0.1, 0.9] (Standard-Z) + stencil 0x05
        d24 = np.linspace(int(0.1 * 0xFFFFFF), int(0.9 * 0xFFFFFF), w * h, dtype=np.uint32).reshape(h, w)
        raw_ds = ((d24 & 0xFFFFFF) | (np.uint32(0x05) << 24)).tobytes()
        (tdir / "depth.raw").write_bytes(raw_ds)
        n_near, f_far = 0.25, 6000.0
        P_std = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, -(f_far + n_near) / (f_far - n_near), -2.0 * f_far * n_near / (f_far - n_near)],
                [0.0, 0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )
        V = np.eye(4, dtype=np.float64)
        meta = {
            "frame": 1,
            "camera_view": [float(x) for x in V.reshape(16)],
            "camera_proj": [float(x) for x in P_std.reshape(16)],
            "camera_vp": [float(x) for x in (P_std @ V).reshape(16)],
            "camera_zbuffer_params": [1.0 - f_far / n_near, f_far / n_near, (1.0 - f_far / n_near) / f_far, 1.0 / n_near],
            "camera_meta": {"reverse_z": False},
            "tiers": {
                f"{w}x{h}": {
                    "depth": {
                        "file": f"{w}x{h}/depth.raw",
                        "size": [w, h],
                        "format": "D24_UNORM_S8_UINT(129)",
                        "row_order": "top_first",
                        "depth_convention": "standard_z_gles",
                        "bytes": len(raw_ds),
                        "sha256": hashlib.sha256(raw_ds).hexdigest(),
                    }
                }
            },
        }
        (fdir / "frame.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

        # 1. Default raw CLI export (no --unify-depth-reverse-z flag): auto-unifies Standard-Z -> Reverse-Z
        out_def = self.work / "out_default_revz"
        code, log = run(stage, "--out", out_def, "--workers", 1)
        self.assertEqual(code, 0, log)
        f1_dir, e1 = exported(out_def, "f0001")
        self.assertEqual(e1["depth_convention"], "reverse_z")
        self.assertEqual(e1["depth_converted_from"], "standard_z_gles")
        self.assertTrue(e1["camera_meta"]["reverse_z"])
        d_item = e1["tiers"][f"{w}x{h}"]["depth"]
        self.assertEqual(d_item["depth_convention"], "reverse_z")
        self.assertEqual(d_item["depth_converted_from"], "standard_z_gles")
        expected_std = d24.astype(np.float32) / float(0xFFFFFF)
        with OpenEXR.File(str(f1_dir / d_item["file"]), separate_channels=True) as exr:
            np.testing.assert_allclose(exr.channels()["Y"].pixels, 1.0 - expected_std, atol=1e-6)
            np.testing.assert_array_equal(exr.channels()["S"].pixels, np.full((h, w), 5.0, dtype=np.float32))

        # 2. Explicit --no-unify-depth-reverse-z preserves Standard-Z verbatim
        out_optout = self.work / "out_optout_stdz"
        code2, log2 = run(stage, "--out", out_optout, "--workers", 1, "--no-unify-depth-reverse-z")
        self.assertEqual(code2, 0, log2)
        f1_dir2, e2 = exported(out_optout, "f0001")
        self.assertNotIn("depth_converted_from", e2)
        self.assertFalse(e2["camera_meta"]["reverse_z"])
        d_item2 = e2["tiers"][f"{w}x{h}"]["depth"]
        self.assertEqual(d_item2["depth_convention"], "standard_z_gles")
        with OpenEXR.File(str(f1_dir2 / d_item2["file"]), separate_channels=True) as exr2:
            np.testing.assert_allclose(exr2.channels()["Y"].pixels, expected_std, atol=1e-6)

    def test_w2_channel_vs_frame_depth_convention_conflict_raises(self):
        """Codex A3: explicit reverse_z channel inside standard_z_gles frame MUST fail-closed (never silently flip)."""
        raw_dir = self.work / "raw_conflict"
        raw_dir.mkdir()
        raw_data = np.array([[int(0.25 * (2**24 - 1)), int(0.75 * (2**24 - 1))]], dtype="<u4").tobytes()
        (raw_dir / "depth.raw").write_bytes(raw_data)
        raw_item = {
            "file": "depth.raw",
            "size": [2, 1],
            "format": "D24_UNORM_S8_UINT",
            "row_order": "top_first",
            "depth_convention": "reverse_z",
            "bytes": len(raw_data),
            "sha256": hashlib.sha256(raw_data).hexdigest(),
        }
        raw_meta = {"depth_convention": "standard_z_gles", "tiers": {"2x1": {"depth": raw_item}}}
        out = self.work / "out_conflict"
        out.mkdir()
        with self.assertRaisesRegex(ExportError, "深度约定冲突"):
            export_compact.convert_frame(("frame0", raw_meta, ("dir", str(raw_dir))), out, unify_depth_reverse_z=True)


if __name__ == "__main__":
    unittest.main()
