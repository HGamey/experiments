#!/usr/bin/env python3
"""Camera pose QC: algebraic sanity + 2-frame depth unprojection vs captured MV verification.

Works on:
  - Raw gi_replay burst/batch directories containing `f*.replay.json` + `_replay_g_a3_` + `_replay_v_a0_`
  - Released `dataset-manifest.json` directories

Convention (exported by gray layer in `replay.json` and propagated by `release_manifest.py`):
  - `camera_view` (16 floats): canonical row-major 4x4 world -> view matrix V
  - `camera_proj` (16 floats): canonical row-major 4x4 view -> clip matrix P
  - `camera_vp`   (16 floats): canonical row-major 4x4 world -> clip matrix VP (= P @ V)
  - Column-vector convention: `p_clip = P @ V @ [x, y, z, 1]^T`, `ndc = p_clip[:3] / p_clip[3]`.
  - Top-down screen pixel `(u, v)` (0 <= u < W, 0 <= v < H, v=0 at top):
      x_ndc = 2 * (u + 0.5) / W - 1
      y_ndc = (2 * (v + 0.5) / H - 1) if P[1, 1] < 0 else (1 - 2 * (v + 0.5) / H)
  - Unproject frame `t` pixel `(u, v, d_t)` to world, reproject with `VP_{t-1}` into frame `t-1`,
    and compare predicted static motion `(u - u_prev, v - v_prev)` against captured MV[t] (`v_a0`).
"""
import argparse
import fnmatch
import glob
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beauty_batch import decode_depth  # noqa: E402
from capture_checks import committed_frames  # noqa: E402
from gi_mv_check import mv_pixels  # noqa: E402


def _as_mat4(arr) -> np.ndarray:
    if not isinstance(arr, (list, tuple)) or len(arr) != 16:
        raise ValueError("Expected 16-element matrix")
    m = np.asarray(arr, dtype=np.float64).reshape(4, 4)
    if not np.all(np.isfinite(m)):
        raise ValueError("Non-finite matrix entry")
    return m


def check_pose_algebra(meta: dict, width: int | None = None, height: int | None = None) -> dict:
    """Verify SE(3) orthonormality of V, perspective structure of P, and P @ V == VP."""
    out = {
        "has_view": False,
        "has_proj": False,
        "has_vp": False,
        "ok": False,
    }
    if "camera_view" not in meta or "camera_proj" not in meta:
        return out
    V = _as_mat4(meta["camera_view"])
    P = _as_mat4(meta["camera_proj"])
    out["has_view"] = True
    out["has_proj"] = True

    R = V[:3, :3]
    ortho_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
    det_r = float(np.linalg.det(R))
    bottom_err = float(np.max(np.abs(V[3, :] - np.array([0.0, 0.0, 0.0, 1.0]))))
    cam_pos = -(R.T @ V[:3, 3])
    aspect = float(abs(P[1, 1] / P[0, 0])) if abs(P[0, 0]) > 1e-9 else 0.0
    fov_y_deg = float(2.0 * math.degrees(math.atan(1.0 / abs(P[1, 1])))) if abs(P[1, 1]) > 1e-9 else 0.0

    vp_err = None
    if "camera_vp" in meta:
        VP = _as_mat4(meta["camera_vp"])
        out["has_vp"] = True
        prod = P @ V
        denom = np.maximum(1.0, np.abs(VP))
        vp_err = float(np.max(np.abs(prod - VP) / denom))

    aspect_err = None
    if width and height and height > 0:
        img_asp = width / float(height)
        aspect_err = abs(aspect - img_asp) / img_asp

    ok = (
        ortho_err < 5e-3
        and abs(abs(det_r) - 1.0) < 1e-2
        and bottom_err < 1e-3
        and abs(P[3, 3]) < 1e-3
        and abs(abs(P[3, 2]) - 1.0) < 1e-2
        and (vp_err is None or vp_err < 1e-2)
        and (aspect_err is None or aspect_err < 0.08)
    )
    out.update(
        ok=bool(ok),
        ortho_err=round(ortho_err, 7),
        det_r=round(det_r, 6),
        bottom_err=round(bottom_err, 7),
        aspect=round(aspect, 6),
        aspect_err=round(aspect_err, 6) if aspect_err is not None else None,
        fov_y_deg=round(fov_y_deg, 3),
        vp_err=round(vp_err, 7) if vp_err is not None else None,
        cam_pos=[round(float(x), 5) for x in cam_pos],
    )
    return out


def predict_static_mv_from_depth(
    depth_curr: np.ndarray,
    V_curr: np.ndarray,
    P_curr: np.ndarray,
    V_prev: np.ndarray,
    P_prev: np.ndarray,
    y_flip: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject every pixel of frame `curr` using depth + (V_curr, P_curr) and reproject into `prev`.

    Returns:
      mv_pred: (H, W, 2) float32 predicted motion vector in pixels: (u_curr - u_prev, v_curr - v_prev)
      valid:   (H, W) bool where reprojection has positive clip-W and finite coordinates
    """
    H, W = depth_curr.shape
    if y_flip is None:
        # P[1,1] < 0 means Vulkan NDC y=-1 is top (v=0); P[1,1] > 0 means OpenGL/Unity NDC y=+1 is top (v=0)
        y_flip = bool(P_curr[1, 1] < 0.0)

    u = np.arange(W, dtype=np.float64)
    v = np.arange(H, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)
    x_ndc = 2.0 * (uu + 0.5) / W - 1.0
    y_ndc = (2.0 * (vv + 0.5) / H - 1.0) if y_flip else (1.0 - 2.0 * (vv + 0.5) / H)
    z_ndc = depth_curr.astype(np.float64)

    VP_curr = P_curr @ V_curr
    VP_prev = P_prev @ V_prev
    # Direct clip_curr -> clip_prev homography-in-3D avoids precision loss at large world coordinates
    T = VP_prev @ np.linalg.inv(VP_curr)

    cx = T[0, 0] * x_ndc + T[0, 1] * y_ndc + T[0, 2] * z_ndc + T[0, 3]
    cy = T[1, 0] * x_ndc + T[1, 1] * y_ndc + T[1, 2] * z_ndc + T[1, 3]
    cw = T[3, 0] * x_ndc + T[3, 1] * y_ndc + T[3, 2] * z_ndc + T[3, 3]

    valid = np.isfinite(cw) & (np.abs(cw) > 1e-7) & (cw > 0.0)
    safe_w = np.where(valid, cw, 1.0)
    x_prev_ndc = cx / safe_w
    y_prev_ndc = cy / safe_w

    u_prev = (x_prev_ndc * 0.5 + 0.5) * W - 0.5
    v_prev = ((y_prev_ndc * 0.5 + 0.5) * H - 0.5) if y_flip else ((0.5 - y_prev_ndc * 0.5) * H - 0.5)

    mv_pred = np.stack([uu - u_prev, vv - v_prev], axis=-1).astype(np.float32)
    valid &= np.isfinite(mv_pred[..., 0]) & np.isfinite(mv_pred[..., 1])
    return mv_pred, valid


def decode_mv_and_dyn_mask(mv_bytes: bytes, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    mv = mv_pixels(mv_bytes, w, h).astype(np.float32)
    # A2R10G10B10_UNORM_PACK32: R=bits 20..29 (mv_x), G=bits 10..19 (mv_y), B=bits 0..9 (dynamic mask)
    u32 = np.frombuffer(mv_bytes, dtype=np.uint32).reshape(h, w)[::-1]
    dyn_mask = (u32 & 0x3FF) >= 512
    return mv, dyn_mask


def evaluate_pair(
    depth_curr: np.ndarray,
    mv_curr: np.ndarray,
    dyn_mask: np.ndarray,
    V_curr: np.ndarray,
    P_curr: np.ndarray,
    V_prev: np.ndarray,
    P_prev: np.ndarray,
    zbuffer_params: list[float] | None = None,
    border: int = 16,
) -> dict:
    """Compare depth+camera reprojection MV against captured MV on static pixels."""
    H, W = depth_curr.shape
    # Compute with canonical y_flip and also check opposite y_flip for diagnostic proof
    canonical_y_flip = bool(P_curr[1, 1] < 0.0)
    mv_pred, valid_proj = predict_static_mv_from_depth(depth_curr, V_curr, P_curr, V_prev, P_prev, y_flip=canonical_y_flip)
    mv_pred_alt, valid_alt = predict_static_mv_from_depth(depth_curr, V_curr, P_curr, V_prev, P_prev, y_flip=not canonical_y_flip)

    # Edge-safe static mask (exclude dynamic objects, border, skybox d==0, depth edges)
    grad_x = np.abs(np.diff(depth_curr, axis=1, prepend=depth_curr[:, :1]))
    grad_y = np.abs(np.diff(depth_curr, axis=0, prepend=depth_curr[:1, :]))
    smooth_depth = (grad_x < 1e-3) & (grad_y < 1e-3)

    in_bounds = np.zeros((H, W), dtype=bool)
    in_bounds[border:H - border, border:W - border] = True

    static_mask = (~dyn_mask) & in_bounds & smooth_depth & valid_proj & (depth_curr > 1e-4) & (depth_curr < 0.9999)
    n_static = int(np.sum(static_mask))
    if n_static < 50:
        return {"ok": False, "reason": f"too_few_static_pixels({n_static})"}

    err_vec = mv_pred - mv_curr
    err_mag = np.hypot(err_vec[..., 0], err_vec[..., 1])
    mv_mag = np.hypot(mv_curr[..., 0], mv_curr[..., 1])
    pred_mag = np.hypot(mv_pred[..., 0], mv_pred[..., 1])

    e_st = err_mag[static_mask]
    m_st = mv_mag[static_mask]
    p_st = pred_mag[static_mask]

    alt_mask = (~dyn_mask) & in_bounds & smooth_depth & valid_alt & (depth_curr > 1e-4) & (depth_curr < 0.9999)
    alt_med = float(np.median(np.hypot(mv_pred_alt[alt_mask, 0] - mv_curr[alt_mask, 0],
                                       mv_pred_alt[alt_mask, 1] - mv_curr[alt_mask, 1]))) if np.any(alt_mask) else None

    def _corr(a, b):
        if np.std(a) < 1e-6 or np.std(b) < 1e-6:
            return None
        return round(float(np.corrcoef(a, b)[0, 1]), 6)

    # Check camera motion delta
    R_c, R_p = V_curr[:3, :3], V_prev[:3, :3]
    pos_c = -(R_c.T @ V_curr[:3, 3])
    pos_p = -(R_p.T @ V_prev[:3, 3])
    trans_m = float(np.linalg.norm(pos_c - pos_p))
    dR = R_c @ R_p.T
    tr = float(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))
    rot_deg = float(math.degrees(math.acos(tr)))

    # Optional depth strata (near / mid / far) if zbuffer_params available
    strata = {}
    if zbuffer_params and len(zbuffer_params) == 4 and abs(zbuffer_params[2]) > 1e-6:
        zz, zw = float(zbuffer_params[2]), float(zbuffer_params[3])
        lin_eye = 1.0 / np.maximum(depth_curr.astype(np.float64) * zz + zw, 1e-6)
        for name, lo, hi in (("near_lt15m", 0.25, 15.0), ("mid_15_80m", 15.0, 80.0), ("far_gt80m", 80.0, 5000.0)):
            sm = static_mask & (lin_eye >= lo) & (lin_eye < hi)
            if int(np.sum(sm)) >= 100:
                strata[name] = {
                    "n_px": int(np.sum(sm)),
                    "err_med_px": round(float(np.median(err_mag[sm])), 4),
                    "err_p90_px": round(float(np.percentile(err_mag[sm], 90)), 4),
                    "mv_med_px": round(float(np.median(mv_mag[sm])), 4),
                    "pred_med_px": round(float(np.median(pred_mag[sm])), 4),
                }

    # Dynamic object check (should have HIGHER discrepancy vs rigid camera reprojection!)
    dyn_only = dyn_mask & in_bounds & valid_proj & (depth_curr > 1e-4)
    dyn_err_med = round(float(np.median(err_mag[dyn_only])), 4) if int(np.sum(dyn_only)) >= 20 else None

    med_err = float(np.median(e_st))
    p90_err = float(np.percentile(e_st, 90))
    mv_med = float(np.median(m_st))
    rel_err = (med_err / mv_med) if mv_med > 0.25 else None

    # Pass criterion: sub-pixel median error (< 0.75 px) OR relative error < 10% for large camera motion
    passed = (med_err < 0.75) or (rel_err is not None and rel_err < 0.10 and med_err < 1.5)
    return {
        "ok": bool(passed),
        "n_static_px": n_static,
        "y_flip_used": canonical_y_flip,
        "camera_trans_m": round(trans_m, 5),
        "camera_rot_deg": round(rot_deg, 5),
        "mv_mag_med_px": round(mv_med, 4),
        "pred_mag_med_px": round(float(np.median(p_st)), 4),
        "err_med_px": round(med_err, 4),
        "err_mean_px": round(float(np.mean(e_st)), 4),
        "err_p90_px": round(p90_err, 4),
        "err_p95_px": round(float(np.percentile(e_st, 95)), 4),
        "err_x_med_px": round(float(np.median(err_vec[static_mask, 0])), 4),
        "err_y_med_px": round(float(np.median(err_vec[static_mask, 1])), 4),
        "rel_err": round(rel_err, 5) if rel_err is not None else None,
        "alt_y_flip_err_med_px": round(alt_med, 4) if alt_med is not None else None,
        "corr_x": _corr(mv_pred[static_mask, 0], mv_curr[static_mask, 0]),
        "corr_y": _corr(mv_pred[static_mask, 1], mv_curr[static_mask, 1]),
        "dyn_err_med_px": dyn_err_med,
        "strata": strata,
        "_arrays": (mv_curr, mv_pred, err_mag, static_mask),
    }


def _mv_to_rgb(mv: np.ndarray, scale: float) -> np.ndarray:
    mag = np.hypot(mv[..., 0], mv[..., 1])
    ang = (np.arctan2(mv[..., 1], mv[..., 0]) + math.pi) / (2.0 * math.pi)
    v = np.clip(mag / max(scale, 1e-3), 0.0, 1.0)
    h6 = ang * 6.0
    i = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    p = np.zeros_like(v)
    q = v * (1.0 - f)
    t = v * f
    r = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [v, q, p, p, t, v])
    g = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [t, v, v, q, p, p])
    b = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [p, p, t, v, v, q])
    return np.clip(np.stack([r, g, b], axis=-1) * 255.0, 0, 255).astype(np.uint8)


def save_diagnostic_panel(out_png: Path, mv_curr: np.ndarray, mv_pred: np.ndarray, err_mag: np.ndarray,
                          static_mask: np.ndarray, title_info: str) -> None:
    scale = max(float(np.percentile(np.hypot(mv_curr[..., 0], mv_curr[..., 1]), 98)), 2.0)
    rgb_cap = _mv_to_rgb(mv_curr, scale)
    rgb_pred = _mv_to_rgb(mv_pred, scale)
    err_vis = np.clip(err_mag / 2.0, 0.0, 1.0)
    err_rgb = np.zeros_like(rgb_cap)
    err_rgb[..., 0] = np.clip(err_vis * 255.0, 0, 255).astype(np.uint8)
    err_rgb[..., 1] = np.clip((1.0 - np.abs(err_vis - 0.5) * 2.0) * 180.0, 0, 255).astype(np.uint8)
    err_rgb[..., 2] = np.clip((1.0 - err_vis) * 120.0, 0, 255).astype(np.uint8)
    err_rgb[~static_mask] = (err_rgb[~static_mask] * 0.25).astype(np.uint8)

    panel = np.concatenate([rgb_cap, rgb_pred, err_rgb], axis=1)
    # Resize if very wide so PNG stays crisp and compact
    H, W, _ = panel.shape
    if W > 2400:
        new_w = 2400
        new_h = max(1, int(round(H * new_w / W)))
        img = Image.fromarray(panel).resize((new_w, new_h), Image.BILINEAR)
    else:
        img = Image.fromarray(panel)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)


def _find_tier_raw(directory: Path, frame: int, tag: str, height: int | None, names=None) -> tuple[Path | None, int, int]:
    """names: 只在这些文件里找 (分段批量清单列的读回); None 时扫目录。"""
    pat = f"f{frame:010d}_replay_{tag}_*x*.raw"
    cands = sorted(directory.glob(pat)) if names is None else sorted(directory / n for n in names if fnmatch.fnmatch(n, pat))
    best = None
    for p in cands:
        m = re.search(r"_(\d+)x(\d+)\.raw$", p.name)
        if not m:
            continue
        w, h = int(m.group(1)), int(m.group(2))
        if height is None or h == height:
            best = (p, w, h)
            if height is not None:
                break
    return best if best else (None, 0, 0)


def run_raw_dir(directory: Path, height: int | None, out_dir: Path | None) -> dict:
    # gi_replay 批量每段在 replay/<段>/ 里: 只用已提交段的清单和清单列的读回 (committed_frames, 和发布同一份核对);
    # 平铺的采集扫目录。每帧的 raw 在它清单所在的目录
    staged = committed_frames(directory)
    if staged is None:
        frames = []
        for rp in sorted(directory.glob("*replay.json")):
            with open(rp, encoding="utf-8") as f:
                frames.append((rp, json.loads(f.readline())))
    else:
        frames = [(Path(item["path"]), item["manifest"]) for item in staged[1]]
    if not frames:
        raise FileNotFoundError(f"No *replay.json found in {directory}")
    frames.sort(key=lambda x: x[1]["frame"])
    names = (lambda mj: None) if staged is None else (lambda mj: mj["files"])

    pose_checks = []
    for rp, mj in frames:
        _, w, h = _find_tier_raw(rp.parent, mj["frame"], "g_a3", height, names(mj))
        chk = check_pose_algebra(mj, w or None, h or None)
        chk["frame"] = mj["frame"]
        pose_checks.append(chk)

    pairs = []
    best_vis = None
    for idx in range(1, len(frames)):
        _, m_prev = frames[idx - 1]
        rp_curr, m_curr = frames[idx]
        if m_curr["frame"] != m_prev["frame"] + 1:
            continue
        if "camera_view" not in m_curr or "camera_view" not in m_prev:
            continue
        dp, w, h = _find_tier_raw(rp_curr.parent, m_curr["frame"], "g_a3", height, names(m_curr))
        mp, mw, mh = _find_tier_raw(rp_curr.parent, m_curr["frame"], "v_a0", height, names(m_curr))
        if not dp or not mp or (w, h) != (mw, mh):
            continue
        depth = decode_depth(dp.read_bytes(), w, h)
        mv, dyn = decode_mv_and_dyn_mask(mp.read_bytes(), w, h)
        ev = evaluate_pair(
            depth, mv, dyn,
            _as_mat4(m_curr["camera_view"]), _as_mat4(m_curr["camera_proj"]),
            _as_mat4(m_prev["camera_view"]), _as_mat4(m_prev["camera_proj"]),
            zbuffer_params=m_curr.get("camera_zbuffer_params"),
        )
        arrays = ev.pop("_arrays", None)
        ev["frame_prev"] = m_prev["frame"]
        ev["frame_curr"] = m_curr["frame"]
        ev["size"] = [w, h]
        pairs.append(ev)
        if arrays is not None and (best_vis is None or ev.get("mv_mag_med_px", 0) > best_vis[0]):
            best_vis = (ev.get("mv_mag_med_px", 0), ev, arrays)

    panel_path = None
    if out_dir and best_vis is not None:
        _, ev, (mv_c, mv_p, err_m, smask) = best_vis
        panel_path = str(out_dir / f"camera_reproj_f{ev['frame_prev']}_to_f{ev['frame_curr']}.png")
        save_diagnostic_panel(Path(panel_path), mv_c, mv_p, err_m, smask,
                              f"f{ev['frame_prev']}->{ev['frame_curr']} err={ev['err_med_px']}px")

    n_pose_ok = sum(1 for c in pose_checks if c["ok"])
    moving_pairs = [p for p in pairs if p.get("mv_mag_med_px", 0.0) >= 0.5]
    eval_pairs = moving_pairs if moving_pairs else pairs
    med_errs = [p["err_med_px"] for p in eval_pairs if "err_med_px" in p]
    p90_errs = [p["err_p90_px"] for p in eval_pairs if "err_p90_px" in p]
    overall_pass = bool(
        len(pose_checks) > 0
        and n_pose_ok == len(pose_checks)
        and len(pairs) > 0
        and all(p["ok"] for p in eval_pairs)
    )
    return {
        "overall_pass": overall_pass,
        "directory": str(directory),
        "n_frames": len(pose_checks),
        "pose_ok_frames": n_pose_ok,
        "n_pairs": len(pairs),
        "n_moving_pairs": len(moving_pairs),
        "pair_err_med_px": round(float(np.median(med_errs)), 4) if med_errs else None,
        "pair_err_p90_med_px": round(float(np.median(p90_errs)), 4) if p90_errs else None,
        "panel_png": panel_path,
        "pose_checks": pose_checks[:10],
        "pairs": pairs,
    }


def main():
    ap = argparse.ArgumentParser(description="Verify GPU-extracted camera_view / camera_proj via depth-to-MV reprojection")
    ap.add_argument("capture_dir", type=Path, help="Directory with *replay.json + _replay_g_a3_/_replay_v_a0_ raws")
    ap.add_argument("--height", type=int, default=None, help="Tier height to evaluate (e.g. 540 or 1080)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for JSON report and visual panel")
    args = ap.parse_args()

    res = run_raw_dir(args.capture_dir, args.height, args.out_dir)
    txt = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "camera_pose_qc.json").write_text(txt, encoding="utf-8")
    print(txt)
    return 0 if res["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
