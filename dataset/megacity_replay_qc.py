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


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directories",type=Path,nargs="+")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    results=[]
    for directory in args.directories:
        label=directory.parent.name+"-"+directory.name
        frame=json.loads((directory/"replay.json").read_text())["frame"]
        results.append(measure(directory,args.out/f"{label}-f{frame}-hdr.png"))
    (args.out/"qc.json").write_text(json.dumps(results,indent=2))
    for row in results:
        print(row["frame"],row["native_up_lap"],row["native_up_hf"],row["alignment"])
