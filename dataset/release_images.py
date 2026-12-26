"""Paired display images. The lossless full-size PNG uses the same transform as the viewer."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from beauty_batch import decode_lit, decode_rgba8, decode_rgba16f, tonemap_png
from gi_mv_check import mv_pixels
from read_frame import decode_a2b10g10r10, ue5_mv_pixels
from PIL import Image, ImageDraw
from release_manifest import CHANNELS, job_roots, read, save
from ui_matte import composite

MOTION_FULL_PX = 16   # 运动矢量预览: 折成 1080p 的位移达到这么多像素时最亮
# 带界面的画面里显示游戏账号的位置 (相对宽高的 x0, y0, x1, y1): 预览里盖掉, raw 不动。原神是右下角的 UID。
GENSHIN_UID = (0.845, 0.955, 0.955, 1.0)
ACCOUNT_ID_BOX = {"com.miHoYo.Yuanshen": GENSHIN_UID, "genshin": GENSHIN_UID}   # 清单的 game_id: 包名或平台的游戏 ID
HUD_CHANNELS = ("ui", "ui_layer")   # 画着界面的通道, 预览里都盖掉账号


def checker(h, w, cell=None):
    """只有界面的一层贴在这个棋盘格上预览 (透明的地方看得出来): 两种灰, 格子边长约为档高的 1/36。"""
    cell = cell or max(h // 36, 2)
    y, x = np.indices((h, w)) // cell
    return np.where(((y + x) % 2 == 0)[..., None], np.uint8(96), np.uint8(160)).repeat(3, axis=2)


def motion_png(v, h):
    """运动矢量预览 (v 是 mv_pixels 给的位移, h 是档高): 色相是运动方向, 亮度是位移 (折成 1080p 像素, MOTION_FULL_PX
    及以上最亮), 不动的地方是黑的。"""
    dx, dy = v[..., 0], v[..., 1]   # 翻正后的屏幕坐标, y 向下
    value = np.clip(np.hypot(dx, dy) * 1080 / h / MOTION_FULL_PX, 0, 1)
    hue = np.arctan2(dy, dx) / (2 * np.pi) % 1
    hsv = np.stack([hue * 255, np.full_like(value, 255), value * 255], -1).astype(np.uint8)
    return np.asarray(Image.fromarray(hsv, "HSV").convert("RGB"))


def dynamic_mask_png(mask):
    """动态骨骼实例掩码 (H, W) uint8 预览: 0 为深灰背景, 1..255 按实例 ID 映射高对比度伪彩色。"""
    palette = np.array([
        [20, 20, 24],
        [46, 230, 92],
        [255, 92, 64],
        [64, 180, 255],
        [255, 214, 48],
        [224, 96, 255],
        [64, 240, 210],
        [255, 148, 48],
        [176, 255, 64],
    ], dtype=np.uint8)
    idx = np.where(mask == 0, 0, ((mask.astype(np.int32) - 1) % (len(palette) - 1)) + 1)
    return palette[idx]


def laplacian(image):
    pixels = np.asarray(image, dtype=float)
    if pixels.ndim == 3:
        pixels = pixels @ [0.299, 0.587, 0.114]
    lap = np.zeros_like(pixels)
    lap[1:-1, 1:-1] = np.abs(
        4 * pixels[1:-1, 1:-1] - pixels[:-2, 1:-1] - pixels[2:, 1:-1] - pixels[1:-1, :-2] - pixels[1:-1, 2:]
    )
    return lap


def detail_box(low, reference):
    """Find the common crop with the greatest 1080p detail gain over upscaled 540p."""
    w, h = low.size
    rw, rh = reference.size
    up = low.resize(reference.size, Image.Resampling.BICUBIC)
    gain = laplacian(reference) - laplacian(up)
    integral = np.pad(gain.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    # Use the historical 540p crop and six-pixel grid. Bound the grid on small images.
    width, height = min(120, w), min(108, h)
    mx, my = min(18, (w - width) // 2), min(18, (h - height) // 2)
    x, y = np.meshgrid(np.arange(mx, w - width - mx + 1, 6), np.arange(my, h - height - my + 1, 6))
    x0, x1 = np.rint(x * rw / w).astype(int), np.rint((x + width) * rw / w).astype(int)
    y0, y1 = np.rint(y * rh / h).astype(int), np.rint((y + height) * rh / h).astype(int)
    score = integral[y1, x1] - integral[y1, x0] - integral[y0, x1] + integral[y0, x0]
    at = np.unravel_index(score.argmax(), score.shape)
    left, top = int(x[at]), int(y[at])
    return (left / w, top / h, (left + width) / w, (top + height) / h)


def pictures(frame, roots, hide=None):
    def read(tier, channel):
        artifact = frame["tiers"][tier][channel]
        kind, job, rel = artifact["path"].split(":", 2)
        w, h = artifact["size"]
        if kind != "job" or job != frame["job"] or channel not in CHANNELS or tier != f"{w}x{h}":
            raise ValueError(f"invalid {tier}/{channel} artifact: {artifact['path']}")
        path = (roots[job] / rel).resolve()
        if not path.is_relative_to(roots[job].resolve()):
            raise ValueError(f"raw path outside job output: {rel}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != artifact["sha256"]:
            raise ValueError(f"{path}: SHA-256 differs from manifest")
        return data

    return display(frame["tiers"], read, hide)


def display(tiers, read, hide=None):
    """一帧的显示图 {档: {通道: PIL 图}}。tiers 是清单里这一帧的 tiers, read(档, 通道) 返回那个 raw 的字节, 或者
    read_frame 解出的数组 (读 export_compact 转好的 PNG / EXR 时)。read_frame.py --png 也用它, 出的图和平台预览一样。"""
    decoded = {}
    depths = {}
    for tier, members in tiers.items():
        decoded[tier] = {}
        for channel, artifact in members.items():
            if artifact.get("raw_channel"):
                continue
            w, h = artifact["size"]
            data = read(tier, channel)
            array = isinstance(data, np.ndarray)   # 行序已是从上往下
            top_first = artifact.get("row_order") == "top_first"
            if channel in ("depth", "right_depth"):   # 深度统一转成 0..0xFFFFFF 整数做百分位拉伸; 未知格式/非有限值 fail-closed
                if array:
                    if not np.all(np.isfinite(data)):
                        raise ValueError(f"{tier}/{channel}: non-finite depth values in array")
                    depths[(tier, channel)] = np.rint(np.clip(data.astype(np.float64), 0.0, 1.0) * 0xFFFFFF).astype(np.uint32)
                else:
                    from read_frame import depth_format_kind
                    dkind = depth_format_kind(artifact.get("format", "D24_UNORM_S8_UINT"))
                    if dkind == "d32f":
                        arr = np.frombuffer(data, "<f4").reshape(h, w)
                        if not np.all(np.isfinite(arr)):
                            raise ValueError(f"{tier}/{channel}: non-finite D32_SFLOAT depth pixels")
                        arr = arr if top_first else arr[::-1]
                        depths[(tier, channel)] = np.rint(np.clip(arr.astype(np.float64), 0.0, 1.0) * 0xFFFFFF).astype(np.uint32)
                    else:
                        words = np.frombuffer(data, "<u4").reshape(h, w)
                        depths[(tier, channel)] = (words if top_first else words[::-1]) & 0xFFFFFF
            elif channel in ("lit_hdr", "right_lit_hdr"):   # tonemap_png 收从下往上的行序并翻成从上往下
                if array:
                    lit = data[::-1].astype(np.float64)
                else:
                    raw_lit = (
                        decode_rgba16f(data, w, h)
                        if artifact.get("format", "").startswith("R16G16B16A16_SFLOAT")
                        else decode_lit(data, w, h)
                    )
                    lit = raw_lit[::-1] if top_first else raw_lit
                decoded[tier][channel] = Image.fromarray(tonemap_png(lit))
            elif channel == "motion_vectors":
                if array:
                    mv = data.astype(np.float64)
                else:
                    fmt = artifact.get("format", "")
                    if fmt.startswith("R16G16_UNORM"):
                        if not top_first:
                            raise ValueError("motion_vectors R16G16_UNORM 需要 row_order=top_first")
                        mv = ue5_mv_pixels(data, w, h).astype(np.float64)
                    else:
                        if top_first:
                            raise ValueError("motion_vectors 暂不支持 row_order=top_first（当前 A2R10G10B10 解码仅适用于 Unity 编码）")
                        mv = mv_pixels(data, w, h)
                decoded[tier][channel] = Image.fromarray(motion_png(mv, h))
            elif channel == "ui_layer":
                layer = data if array else np.frombuffer(data, np.uint8).reshape(h, w, 4)
                decoded[tier][channel] = Image.fromarray(composite(layer, checker(h, w)))
            elif channel in ("dynamic_mask", "right_dynamic_mask"):
                mask = data if array else np.frombuffer(data, np.uint8).reshape(h, w)
                if not array and not top_first:
                    mask = mask[::-1]
                decoded[tier][channel] = Image.fromarray(dynamic_mask_png(mask))
            elif channel in ("normal", "right_normal") and (
                (array and np.issubdtype(data.dtype, np.floating))
                or (not array and artifact.get("format", "").startswith("A2B10G10R10_UNORM"))
            ):
                norm = data if array else decode_a2b10g10r10(data, w, h, top_first=top_first)
                rgb = np.clip(np.rint(norm[..., :3] * 255.0), 0, 255).astype(np.uint8)
                decoded[tier][channel] = Image.fromarray(rgb)
            elif array or top_first:
                if array:
                    decoded[tier][channel] = Image.fromarray(data[..., :3] if data.ndim == 3 and data.shape[-1] == 4 else data)
                elif artifact.get("format", "").startswith("B8G8R8A8_"):
                    arr = np.frombuffer(data, np.uint8).reshape(h, w, 4)[..., [2, 1, 0]].copy()
                    decoded[tier][channel] = Image.fromarray(arr)
                else:
                    decoded[tier][channel] = Image.frombytes("RGBA", (w, h), data).convert("RGB")
            else:
                rgb = decode_rgba8(data, w, h)
                if artifact.get("format", "").startswith("B8G8R8A8_"):
                    rgb = rgb[..., ::-1].copy()
                decoded[tier][channel] = Image.fromarray(rgb)
            if channel in HUD_CHANNELS and hide:
                x0, y0, x1, y1 = hide
                ImageDraw.Draw(decoded[tier][channel]).rectangle(
                    (round(x0 * w), round(y0 * h), round(x1 * w) - 1, round(y1 * h) - 1), fill=(32, 32, 32))
    if depths:
        base_depths = [a for (_, ch), a in depths.items() if ch == "depth"] or list(depths.values())
        ref = min(base_depths, key=lambda a: abs(a.shape[0] - 1080))
        valid = ref[ref > 0]
        lo, hi = np.percentile(valid, [1, 99.5]) if valid.size else (0, 1)
        for (tier, channel), values in depths.items():
            scaled = np.clip((values.astype(float) - lo) / max(hi - lo, 1), 0, 1) ** 0.6
            scaled[values == 0] = 0
            decoded[tier][channel] = Image.fromarray((scaled * 255).astype(np.uint8))
    return decoded


def frame_previews(frame, roots, out, channels, whole_format, legacy, hide=None):
    """One frame's pictures: per tier and channel a 960-wide whole image, the detail crop and (unless legacy) the
    full-size PNG. Returns the detail box and the written files relative to out."""
    folder = out / "frames" / f"{frame['job'][:8]}-{frame['frame']}"
    folder.mkdir(parents=True, exist_ok=True)
    images = pictures(frame, roots, hide)
    channel = next(c for c in channels if c in next(iter(images.values())))
    ordered = sorted(images, key=lambda t: images[t][channel].height)
    native = min(ordered, key=lambda t: abs(images[t][channel].height - 1080))
    box = detail_box(images[ordered[0]][channel], images[native][channel])
    files = []
    for tier in ordered:
        for channel in frame["tiers"][tier]:
            im = images[tier][channel]
            prefix = folder / f"{tier}.{channel}"
            w, h = im.size
            thumb = im.resize((960, round(960 * h / w)), Image.Resampling.LANCZOS)
            if whole_format == "jpeg":
                whole = Path(str(prefix) + ".jpg")
                thumb.convert("RGB").save(whole, quality=85, optimize=True, progressive=True)
            else:
                whole = Path(str(prefix) + ".png")
                thumb.save(whole)
            crop = tuple(round(v * s) for v, s in zip(box, (w, h, w, h)))
            detail = Path(str(prefix) + ".detail.png")
            im.crop(crop).save(detail, optimize=True)
            paths = [whole, detail]
            if not legacy:
                original = Path(str(prefix) + ".original.png")
                im.save(original)
                paths.append(original)
            files.extend(p.relative_to(out).as_posix() for p in paths)
    return box, files


def make_previews(args):
    doc = read(args.manifest)
    out = args.manifest.parent
    if (out / "previews.json").exists():
        raise ValueError(f"{out}: generate previews in a fresh directory to avoid mixing versions")
    roots = job_roots(args.job)
    keys = set()
    for frame in doc["frames"]:
        job, number = frame["job"], frame["frame"]
        if job not in roots or type(number) is not int:
            raise ValueError(f"invalid frame identifier: {job}/{number}")
        key = f"{job[:8]}-{number}"
        if key in keys:
            raise ValueError(f"duplicate dashboard frame key: {key}")
        keys.add(key)
    shown = [c for c in HUD_CHANNELS if c in doc["channels"]]
    hide = ACCOUNT_ID_BOX.get(doc["game_id"]) if shown else None
    work = [(frame, roots, out, doc["channels"], args.whole_format, args.legacy_previews, hide) for frame in doc["frames"]]
    if args.workers > 1:   # 长连拍上千帧: 逐帧出图分到多个进程, 索引按清单顺序
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(frame_previews, *zip(*work), chunksize=2))
    else:
        results = [frame_previews(*item) for item in work]
    indices, files, sequence = [], [], {}
    for frame, (box, written) in zip(doc["frames"], results):
        job, number = frame["job"], frame["frame"]
        files.extend(written)
        index = {
            k: frame[k]
            for k in ("frame", "job", "scene", "present_ns", "interval_ns", "elapsed_ns")
            if k in frame
        }
        label = f"{frame['scene']} · f{number}"
        if "elapsed_ns" in frame:
            seq = sequence[job] = sequence.get(job, 0) + 1
            label = f"连拍 {seq:02d} · f{number} · +{frame['elapsed_ns'] / 1e9:.3f} s"
        indices.append({**index, "key": f"{job[:8]}-{number}", "label": label, "detail": [round(v, 6) for v in box]})
    full = {"width": 960, "format": args.whole_format}
    if args.whole_format == "jpeg":
        full["quality"] = 85
    save(
        out / "previews.json",
        {
            "schema": "hgamey/dataset-previews@1",
            "dataset": doc["dataset"],
            "version": doc["version"],
            "tiers": list(doc["tiers"]),
            "channels": list(doc["channels"]),
            "full": full,
            "detail": {"format": "png", "pixels": "native tier pixels from the same rectangle"},
            **({"hidden": {c: {"box": list(hide), "reason": "game account ID; the raw files are unchanged"} for c in shown}} if hide else {}),
            "frames": indices,
            "files": files,
        },
    )
    print(f"{out}/previews.json: {len(files)} images")
