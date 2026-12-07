#!/usr/bin/env python3
"""Measure forward HDR detail and depth coverage for a captured Metro flight."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beauty_batch import align, decode_lit, sharp, tonemap_png


def central_half(image):
    h, w = image.shape[:2]
    return image[h//4:3*h//4, w//4:3*w//4]


def high_frequency(image):
    gray = image.mean(2)
    power = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean())))**2
    h, w = gray.shape
    y, x = np.ogrid[:h, :w]
    radius_squared = ((y-h/2)/(h/2))**2 + ((x-w/2)/(w/2))**2
    return float(power[radius_squared > .25**2].sum() / (power.sum()+1e-12))


def measure(directory, preview):
    manifest = json.loads((directory/"replay.json").read_text())
    if not manifest["fence_ok"]:
        raise ValueError("replay fence incomplete")
    tiers, stats = {}, {}
    for h in (540, 720, 1080, 1440):
        w = ((h*2000+909//2)//909+1) & ~1
        prefix = f'f{manifest["frame"]:010}_replay_a'
        paths = [directory/f"{prefix}{a}_{w}x{h}.raw" for a in range(2)]
        if any(p.name not in manifest["files"] or p.stat().st_size != w*h*4 for p in paths):
            raise ValueError(f"incomplete tier {w}x{h}")
        depth = np.fromfile(paths[0], dtype="<u4") & 0xffffff
        raw = paths[1].read_bytes()
        packed = np.frombuffer(raw, dtype="<u4")
        invalid = ((packed >> 6 & 31) == 31) | ((packed >> 17 & 31) == 31) | ((packed >> 27) == 31)
        if invalid.any():
            raise ValueError(f"{w}x{h}: {invalid.sum()} pixels with nonfinite HDR")
        rgb = decode_lit(raw, w, h)
        stats[h] = {"w": w, "h": h, "bytes_per_channel": w*h*4, "mean_linear_rgb": rgb.mean((0,1)).tolist(),
                    "lit_fraction": float(np.count_nonzero(packed)/packed.size),
                    "depth_min": int(depth.min()), "depth_max": int(depth.max()),
                    "depth_levels": int(np.unique(depth).size)}
        tiers[w,h] = tonemap_png(rgb)
        del rgb
    sizes = sorted(tiers, key=lambda wh:wh[1])
    small, _, native, large = sizes
    up = np.asarray(Image.fromarray(tiers[small]).resize(native, Image.Resampling.BICUBIC))
    n, u = central_half(tiers[native]), central_half(up)
    lap = [sharp(n), sharp(u)]
    hf = [high_frequency(n), high_frequency(u)]
    comparison = align({large: tiers[large], native: tiers[native]})[0]
    if preview:
        image = Image.fromarray(tiers[native])
        image.thumbnail((1000,550))
        image.save(preview)
    return {"frame":manifest["frame"], "tiers":stats, "native_up_lap":lap, "native_up_hf":hf,
            "native_sharper": bool(lap[0]>lap[1] and hf[0]>hf[1]), "alignment":comparison}


def measure_tone(directory, manifest):
    """Measure the scene before HUD and compare the separate full replay with the present."""
    prefix = f'f{manifest["frame"]:010d}'
    tiers = {}
    if not manifest["fence_ok"]:
        raise ValueError("replay fence incomplete")
    for name in manifest["files"]:
        if name.startswith(prefix + "_replay_t_a1_"):
            w, h = map(int, Path(name).stem.rsplit("_", 1)[1].split("x"))
            data = np.fromfile(directory / name, np.uint8)
            if data.size != w * h * 4:
                raise ValueError(f"{name}: incorrect byte count")
            tiers[w, h] = data.reshape(h, w, 4)[:, :, :3]
    if not tiers:
        raise ValueError(f"{prefix}: no tone channel")
    smallest = min(tiers, key=lambda size: size[1])
    reference = Image.fromarray(tiers[smallest])
    detail = {}
    for (w, h), rgb in tiers.items():
        bicubic = central_half(np.asarray(reference.resize((w, h), Image.Resampling.BICUBIC)))
        native = central_half(rgb)
        denom = sharp(bicubic)
        detail[f"{w}x{h}"] = {
            "laplacian_ratio": sharp(native) / denom if denom else None,
            "native_hf": high_frequency(native), "bicubic_hf": high_frequency(bicubic),
        }
    result = {"frame": manifest["frame"], "reference_size": smallest, "tone_detail": detail}
    full_name = prefix + "_replay_u_a1_2000x909.raw"
    if full_name in manifest["files"]:
        present = directory / (prefix + "_present_2000x909.rgba8")
        if not present.exists():
            present = directory / (prefix + ".raw")
        if present.exists():
            original = np.fromfile(present, np.uint8).reshape(909, 2000, 4)
            full = np.fromfile(directory / full_name, np.uint8).reshape(original.shape)
            delta = np.abs(original.astype(np.int16) - full)
            result["with_ui_vs_present"] = {
                "bytes": int(delta.size), "different_bytes": int(np.count_nonzero(delta)),
                "different_pixels": int(np.count_nonzero(delta.any(axis=2))),
                "mae_rgba": delta.mean(axis=(0, 1)).tolist(), "max": int(delta.max()),
                "histogram": np.bincount(delta.ravel(), minlength=256).tolist(),
            }
    return result


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directories",type=Path,nargs="+")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--tone", action="store_true", help="Measure pre-HUD tone detail and the available same-frame present")
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    results=[]
    for directory in args.directories:
        if args.tone:
            files = sorted(directory.glob("*replay.json"))
            if not files:
                raise ValueError(f"{directory}: missing replay manifest")
            results.extend(measure_tone(directory, json.loads(p.read_text())) for p in files)
            continue
        label=directory.parent.name+"-"+directory.name
        frame=json.loads((directory/"replay.json").read_text())["frame"]
        results.append(measure(directory,args.out/f"{label}-f{frame}-hdr.png"))
    (args.out/"qc.json").write_text(json.dumps(results,indent=2))
    for row in results:
        if args.tone:
            print(row["frame"], row["tone_detail"])
        else:
            print(row["frame"],row["native_up_lap"],row["native_up_hf"],row["alignment"])
