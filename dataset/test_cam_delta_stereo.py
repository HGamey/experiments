"""Tests for opt-in frozen-frame stereo multi-view (cam_delta pair) channels across capture, manifest, preview, and compact export."""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import beauty_batch as beauty
import capture_checks as cc
import export_compact
import read_frame
import release_images
import release_manifest


def test_cam_delta_pair_active_and_beauty_channels():
    assert not cc.cam_delta_pair_active({})
    assert not cc.cam_delta_pair_active({"debug.knobs.framedump_cam_delta": ""})
    assert not cc.cam_delta_pair_active({"debug.knobs.framedump_cam_delta": "off"})
    assert not cc.cam_delta_pair_active({"debug.knobs.framedump_cam_delta": "0,0,0,0,0"})
    assert not cc.cam_delta_pair_active({"debug.knobs.framedump_cam_delta": "0.15,0,0,0,0,replace"})
    assert not cc.cam_delta_pair_active({"debug.knobs.framedump_cam_delta": "nan,0,0,0,pair"})
    assert cc.cam_delta_pair_active({"debug.knobs.framedump_cam_delta": "0.15,0,0,0"})
    assert cc.cam_delta_pair_active({"debug.knobs.framedump_cam_delta": "0.15,0,0,0,0,pair"})
    assert cc.cam_delta_pair_active({"debug.knobs.framedump_cam_delta": "0,0,0,2.0,0,pair"})

    base_props = {"debug.knobs.framedump_beauty_read": "tone,depth,albedo,mv"}
    assert cc.beauty_channels(base_props) == ("tonemapped", "depth", "albedo", "motion_vectors")

    pair_props = {**base_props, "debug.knobs.framedump_cam_delta": "0.15,0,0,0,0,pair"}
    assert cc.beauty_channels(pair_props) == (
        "tonemapped", "depth", "albedo", "motion_vectors",
        "right_tonemapped", "right_depth", "right_albedo",
    )

    replace_props = {**base_props, "debug.knobs.framedump_cam_delta": "0.15,0,0,0,0,replace"}
    assert cc.beauty_channels(replace_props) == ("tonemapped", "depth", "albedo", "motion_vectors")


def test_inventory_decode_preview_and_readme_with_cam_delta(tmp_path):
    root = tmp_path / "job1"
    bdir = root / "run1" / "burst"
    bdir.mkdir(parents=True)
    w, h = 8, 4
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = 120
    rgba[..., 1] = 180
    rgba[..., 2] = 60
    rgba[..., 3] = 255
    depth_u32 = np.full((h, w), 0x00400000, dtype="<u4")

    raw_specs = {
        f"f0000000010_replay_t_a0_{w}x{h}.raw": rgba.tobytes(),
        f"f0000000010_replay_g_a1_{w}x{h}.raw": rgba.tobytes(),
        f"f0000000010_replay_g_a3_{w}x{h}.raw": depth_u32.tobytes(),
        f"f0000000010_replay_p_a0_{w}x{h}.raw": rgba.tobytes(),
        f"f0000000010_replay_q_a1_{w}x{h}.raw": rgba.tobytes(),
        f"f0000000010_replay_q_a3_{w}x{h}.raw": depth_u32.tobytes(),
    }
    evidence = {}
    for fn, payload in raw_specs.items():
        p = bdir / fn
        p.write_bytes(payload)
        evidence[fn] = {"bytes": len(payload), "sha256": beauty.sha256_of(p)}

    replay_doc = {
        "frame": 10,
        "fence_ok": True,
        "files": list(raw_specs.keys()),
        "camera_view": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        "camera_proj": [1, 0, 0, 0, 0, -2, 0, 0, 0, 0, 0, 0.25, 0, 0, -1, 0],
        "camera_vp": [1, 0, 0, 0, 0, -2, 0, 0, 0, 0, 0, 0.25, 0, 0, -1, 0],
        "camera_pos": [0, 0, 0],
        "camera_meta": {"has_view": True, "has_proj": True, "has_vp": True, "vp_err": 1e-8},
        "cam_delta": {
            "mode": "pair",
            "applied": True,
            "dx": 0.15, "dy": 0.0, "dz": 0.0, "yaw_deg": 0.0, "pitch_deg": 0.0,
            "perturbed_view": [1, 0, 0, -0.15, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
            "perturbed_proj": [1, 0, 0, 0, 0, -2, 0, 0, 0, 0, 0, 0.25, 0, 0, -1, 0],
            "perturbed_vp": [1, 0, 0, -0.15, 0, -2, 0, 0, 0, 0, 0, 0.25, 0, 0, -1, 0],
            "perturbed_pos": [0.15, 0.0, 0.0],
        },
    }
    rpath = bdir / "f0000000010.replay.json"
    rpath.write_text(json.dumps(replay_doc), encoding="utf-8")

    channels = ("tonemapped", "depth", "albedo", "right_tonemapped", "right_depth", "right_albedo")
    tiers, _ = release_manifest.inventory(
        root, rpath, replay_doc, channels, [h], beauty_pass=True, evidence=evidence, job_id="job1",
    )
    tier_items = tiers[f"{w}x{h}"]
    assert set(tier_items) == set(channels)
    assert "encoding" in tier_items["right_albedo"]

    # Decode left and right channels with read_frame.decode
    for ch, fn in [("right_tonemapped", f"f0000000010_replay_p_a0_{w}x{h}.raw"),
                   ("right_albedo", f"f0000000010_replay_q_a1_{w}x{h}.raw"),
                   ("right_depth", f"f0000000010_replay_q_a3_{w}x{h}.raw")]:
        arr = read_frame.decode(ch, tier_items[ch], raw_specs[fn])
        assert arr.shape[:2] == (h, w)

    # Preview rendering handles both depth and right_depth
    frame_doc = {"job": "job1", "frame": 10, "tiers": tiers}
    imgs = release_images.pictures(frame_doc, {"job1": root})
    assert set(imgs[f"{w}x{h}"]) == set(channels)

    # capture_frame passes cam_delta pose metadata cleanly into dataset-manifest frame (including beauty_qc)
    cf, _ = release_manifest.capture_frame(
        root, rpath, replay_doc, {"files": evidence}, channels, [h],
        is_beauty=True, burst=True, scene="test-stereo", times=None, first=0, job_id="job1",
    )
    assert cf["cam_delta"]["applied"] is True
    assert cf["cam_delta"]["dx"] == 0.15
    assert cf["cam_delta"]["perturbed_pos"] == [0.15, 0.0, 0.0]
    assert len(cf["cam_delta"]["perturbed_vp"]) == 16

    # Compact export PNG round-trip for right_tonemapped and right_albedo
    exp_dir = tmp_path / "compact_out"
    exp_dir.mkdir()
    for ch, fn in [("right_tonemapped", f"f0000000010_replay_p_a0_{w}x{h}.raw"),
                   ("right_albedo", f"f0000000010_replay_q_a1_{w}x{h}.raw")]:
        item = {**tier_items[ch], "file": f"{w}x{h}/{ch}.raw"}
        res = export_compact.export_file(ch, item, raw_specs[fn], exp_dir)
        assert res["file"] == f"{w}x{h}/{ch}.png"
        arr_png = read_frame.read_file(ch, res, exp_dir / res["file"])
        arr_raw = read_frame.decode(ch, item, raw_specs[fn])
        assert np.array_equal(arr_png, arr_raw)

    # README includes stereo cam_delta section iff right_* channels are present
    readme_no_stereo = export_compact.readme({"tonemapped", "depth"})
    assert "cam_delta" not in readme_no_stereo
    readme_stereo = export_compact.readme(set(channels))
    assert "零时间差双视角立体配对" in readme_stereo
    assert "right_tonemapped.png" in readme_stereo
