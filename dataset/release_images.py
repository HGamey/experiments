"""Paired display images. The lossless full-size PNG uses the same transform as the viewer."""

import hashlib
from pathlib import Path

import numpy as np
from beauty_batch import decode_lit, decode_rgba8, tonemap_png
from PIL import Image
from release_manifest import CHANNELS, job_roots, read, save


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


def pictures(frame, roots):
    decoded = {}
    depths = {}
    for tier, members in frame["tiers"].items():
        decoded[tier] = {}
        for channel, artifact in members.items():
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
            if channel == "depth":
                depths[tier] = np.frombuffer(data, "<u4").reshape(h, w)[::-1] & 0xFFFFFF
            elif channel == "lit_hdr":
                decoded[tier][channel] = Image.fromarray(tonemap_png(decode_lit(data, w, h)))
            elif artifact.get("row_order") == "top_first":
                decoded[tier][channel] = Image.frombytes("RGBA", (w, h), data).convert("RGB")
            else:
                decoded[tier][channel] = Image.fromarray(decode_rgba8(data, w, h))
    if depths:
        ref = min(depths.values(), key=lambda a: abs(a.shape[0] - 1080))
        valid = ref[ref > 0]
        lo, hi = np.percentile(valid, [1, 99.5]) if valid.size else (0, 1)
        for tier, values in depths.items():
            scaled = np.clip((values.astype(float) - lo) / max(hi - lo, 1), 0, 1) ** 0.6
            scaled[values == 0] = 0
            decoded[tier]["depth"] = Image.fromarray((scaled * 255).astype(np.uint8))
    return decoded


def make_previews(args):
    doc = read(args.manifest)
    out = args.manifest.parent
    if (out / "previews.json").exists():
        raise ValueError(f"{out}: generate previews in a fresh directory to avoid mixing versions")
    roots = job_roots(args.job)
    indices, files, sequence = [], [], {}
    keys = set()
    for frame in doc["frames"]:
        job, number = frame["job"], frame["frame"]
        if job not in roots or type(number) is not int:
            raise ValueError(f"invalid frame identifier: {job}/{number}")
        key = f"{job[:8]}-{number}"
        if key in keys:
            raise ValueError(f"duplicate dashboard frame key: {key}")
        keys.add(key)
        folder = out / "frames" / key
        folder.mkdir(parents=True, exist_ok=True)
        images = pictures(frame, roots)
        channel = next(c for c in doc["channels"] if c in next(iter(images.values())))
        ordered = sorted(images, key=lambda t: images[t][channel].height)
        native = min(ordered, key=lambda t: abs(images[t][channel].height - 1080))
        box = detail_box(images[ordered[0]][channel], images[native][channel])
        for tier in ordered:
            for channel in frame["tiers"][tier]:
                im = images[tier][channel]
                prefix = folder / f"{tier}.{channel}"
                w, h = im.size
                thumb = im.resize((960, round(960 * h / w)), Image.Resampling.LANCZOS)
                if args.whole_format == "jpeg":
                    whole = Path(str(prefix) + ".jpg")
                    thumb.convert("RGB").save(whole, quality=85, optimize=True, progressive=True)
                else:
                    whole = Path(str(prefix) + ".png")
                    thumb.save(whole)
                crop = tuple(round(v * s) for v, s in zip(box, (w, h, w, h)))
                detail = Path(str(prefix) + ".detail.png")
                im.crop(crop).save(detail, optimize=True)
                paths = [whole, detail]
                if not args.legacy_previews:
                    original = Path(str(prefix) + ".original.png")
                    im.save(original)
                    paths.append(original)
                files.extend(p.relative_to(out).as_posix() for p in paths)
        index = {
            k: frame[k]
            for k in ("frame", "job", "scene", "present_ns", "interval_ns", "elapsed_ns")
            if k in frame
        }
        label = f"{frame['scene']} · f{number}"
        if "elapsed_ns" in frame:
            seq = sequence[job] = sequence.get(job, 0) + 1
            label = f"连拍 {seq:02d} · f{number} · +{frame['elapsed_ns'] / 1e9:.3f} s"
        indices.append({**index, "key": key, "label": label, "detail": [round(v, 6) for v in box]})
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
            "frames": indices,
            "files": files,
        },
    )
    print(f"{out}/previews.json: {len(files)} images")
