"""File-only regression cases for burst timing, beauty batch misses, partitioned previews and the manifest of a
version kept as lossless compact files."""

import csv
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import export_compact
from export_compact import convert_frame, find_frames
from release import compact_manifest, link, plan, result
from release_manifest import burst_times, capture, dedupe_image, make_manifest, read, save
from test_read_frame import write_frame

JOB, OLD_INDEX, NEW_INDEX = "123456abcdef", "0123456789ab", "ba9876543210"


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)

    def test_burst_matches_present_order_and_measured_deltas(self):
        burst = self.work / "burst"
        burst.mkdir()
        index = burst / "index.csv"

        def write(second_interval):
            with index.open("w") as f:
                writer = csv.writer(f)
                writer.writerow(["frame", "t_ns", "dt_ns", "gap_before"])
                writer.writerows([(41, 107, second_interval, 0), (40, 100, 13, 0)])

        write(7)
        _, times = burst_times(self.work, {40: {}, 41: {}}, 2)
        self.assertEqual(times, {40: (100, 13), 41: (107, 7)})
        write(6)
        with self.assertRaisesRegex(ValueError, "discontinuity"):
            burst_times(self.work, {40: {}, 41: {}}, 2)

    def test_missed_batch_segment_and_rejected_replay(self):
        root = self.work / "123456abcdef"
        base = root / "gi_replay_sample"
        replay = base / "replay"
        replay.mkdir(parents=True)
        save(
            base / "report.json",
            {
                "pkg": "sample",
                "heights": "16",
                "props": {},
                "batch": {
                    "scene": "sample",
                    "frames": [{"label": "b0", "frame": "0000000040"}, {"label": "b1", "frame": None, "nfiles": 0}],
                },
            },
        )
        names = []
        for key in ("t_a0", "l_a0", "g_a3", "g_a1"):
            name = f"f0000000040_replay_{key}_32x16.raw"
            (replay / name).write_bytes(bytes(32 * 16 * 4))
            names.append(name)
        source = {
            "frame": 40,
            "files": names,
            "fence_ok": True,
            "passes": {"gbuffer": [{"w": 32, "h": 16}]},
            "reads": [{"light": [{"replayed": False, "reads": [{"kind": "native", "w": 32, "h": 16}]}]}],
        }
        save(replay / "b0_replay.json", source)
        with patch("release_manifest.beauty.qc_frame", side_effect=lambda *args: (True, {"reasons": []}, {})):
            kept, qc, *_ = capture(root, "sample", None, False)
            audit, *_ = capture(root, "sample", None, True)
        self.assertEqual(kept, [])
        self.assertEqual(qc[0]["native_history"], [(32, 16, "native")])
        self.assertEqual(qc[0]["unreplayed"], 1)
        self.assertFalse(audit[0]["qc"]["keep"])
        self.assertEqual(list(audit[0]["tiers"]["32x16"]), ["tonemapped", "lit_hdr", "depth", "albedo"])

    def test_genshin_segment_warmup_frame_is_kept_in_the_job_and_rejected(self):
        root = self.work / "123456abcdef"
        replay = root / "gi_replay_sample" / "replay"
        replay.mkdir(parents=True)
        save(replay.parent / "report.json", {"pkg": "com.miHoYo.Yuanshen", "heights": "16", "props": {},
                                             "batch": {"scene": "s", "frames": [
                                                 {"label": "b0", "frame": "0000000041", "segment": ["0000000040", "0000000041"]}]}})
        for number, name in ((40, "b0_w1_replay.json"), (41, "b0_replay.json")):
            names = []
            for key in ("t_a0", "l_a0", "g_a3", "g_a1"):
                raw = f"f{number:010d}_replay_{key}_32x16.raw"
                (replay / raw).write_bytes(bytes(32 * 16 * 4))
                names.append(raw)
            save(replay / name, {"frame": number, "files": names, "fence_ok": True})
        with patch("release_manifest.beauty.qc_frame", side_effect=lambda *args: (True, {"reasons": []}, {})):
            frames, qc, *_ = capture(root, "com.miHoYo.Yuanshen", None, True)
        self.assertEqual([(d["frame"], d["keep"], d["reasons"]) for d in qc],
                         [(40, False, ["segment warm-up"]), (41, True, [])])
        self.assertEqual([f["segment"] for f in frames], ["b0_w1", "b0"])
        # An earlier version pulled only the last frame of each segment; its report still lists the whole segment.
        (replay / "b0_w1_replay.json").unlink()
        with patch("release_manifest.beauty.qc_frame", side_effect=lambda *args: (True, {"reasons": []}, {})):
            frames, qc, *_ = capture(root, "com.miHoYo.Yuanshen", None, True)
        self.assertEqual([(d["frame"], d["keep"]) for d in qc], [(41, True)])

    def segment_pairs(self, pairs=True, read="albedo,depth,light,tone,mv", staged=False):
        """Three two-frame segments (40/41, 50/51, 60/61) captured with --segment-pairs; b2 looks the same as b0. staged: as
        gi_replay batches lay them out now, each committed segment in its own replay/<label>/ (else flat, as before)."""
        root = self.work / "123456abcdef"
        replay = root / "gi_replay_sample" / "replay"
        replay.mkdir(parents=True, exist_ok=True)
        records = [{"label": f"b{i}", "frame": f"00000000{n + 1}", "segment": [f"00000000{n}", f"00000000{n + 1}"],
                    **({"previous": f"00000000{n}", "previous_is_segment_first": True} if pairs else {}),
                    **({"committed": True} if staged else {})}
                   for i, n in enumerate((40, 50, 60))]
        left = bytes([200, 200, 200, 255] * 16 + [20, 20, 20, 255] * 16) * 16
        keys = ("t_a0", "l_a0", "g_a3", "g_a1") + (("v_a0",) if "mv" in read else ())
        for i, (first, tone) in enumerate({40: left, 50: left[::-1], 60: left}.items()):
            here = replay / f"b{i}" if staged else replay
            here.mkdir(exist_ok=True)
            for number, name, key in ((first, f"b{i}_prev_replay.json", "previous_files"), (first + 1, f"b{i}_replay.json", "files")):
                names = []
                for att in keys:
                    raw = f"f{number:010d}_replay_{att}_32x16.raw"
                    (here / raw).write_bytes(tone if att == "t_a0" else bytes(32 * 16 * 4))
                    names.append(raw)
                save(here / name, {"frame": number, "files": names, "fence_ok": True})
                if staged:   # what the capture checked against the phone, as it writes it into the report
                    records[i][key] = {n: {"bytes": (here / n).stat().st_size, "sha256": hashlib.sha256((here / n).read_bytes()).hexdigest()}
                                       for n in names}
        save(replay.parent / "report.json", {"pkg": "com.miHoYo.Yuanshen", "heights": "16",
                                             "props": {"debug.knobs.framedump_beauty_read": read},
                                             "batch": {"scene": "s", "frames": records, **({"segment_pairs": True} if pairs else {}),
                                                       **({"staged": True} if staged else {})}})
        return root, replay

    def publish_pairs(self, root, include_rejected=False):
        template, exclude = self.work / "template.json", self.work / "exclude.json"
        save(template, {"labels": {"game_id": "com.miHoYo.Yuanshen"}, "dataset": {"name": "d", "version": "v"}})
        save(exclude, {"123456abcdef:51": "known bad"})
        out = self.work / "publish/dataset-manifest.json"
        # the first frame of a segment reads the game's own previous frame: as a previous frame that is expected, not a reject
        history = lambda replay: [(32, 16, "light")] if replay["frame"] % 10 == 0 else []
        with patch("release_manifest.beauty.qc_frame", side_effect=lambda *args: (True, {"reasons": []}, {})), \
                patch("release_manifest.beauty.native_history", side_effect=history):
            make_manifest(SimpleNamespace(template=template, job=[str(root)], scene=None, include_rejected=include_rejected,
                                          workers=1, out=out, render_description=None, dedupe=16, exclude=exclude))
        return read(out), {d["frame"]: d["reasons"] for d in read(out.parent / "release-qc.json")["frames"]}

    def test_genshin_segment_previous_frame_goes_with_its_frame(self):
        root, _ = self.segment_pairs()
        doc, reasons = self.publish_pairs(root)
        self.assertEqual([(f["frame"], f.get("previous_of"), f.get("previous")) for f in doc["frames"]], [(40, 41, None), (41, None, 40)])
        self.assertEqual(doc["frames"][0]["qc"]["native_history"], [[32, 16, "light"]])
        self.assertEqual(doc["previous_frames"]["pairs"], 1)
        self.assertEqual(reasons[50], ["previous_of 51 not kept"])
        self.assertEqual(reasons[60], ["previous_of 61 not kept"])
        self.assertTrue(reasons[61][0].startswith("near_duplicate of 123456abcdef f41"), reasons[61])
        # the inspection manifest keeps the rejected pairs too: both sides point at each other, one pair is kept
        doc, _ = self.publish_pairs(root, include_rejected=True)
        self.assertEqual([(f["frame"], f.get("previous_of"), f.get("previous")) for f in doc["frames"]],
                         [(40, 41, None), (41, None, 40), (50, 51, None), (51, None, 50), (60, 61, None), (61, None, 60)])
        self.assertEqual(doc["previous_frames"]["pairs"], 1)

    def test_genshin_a_dropped_previous_frame_leaves_its_frame_unpaired(self):
        root, replay = self.segment_pairs()
        report = read(replay.parent / "report.json")
        report["batch"]["frames"][1].update(previous=None, previous_error="前帧 50 缺失：传输失败 3 次，已丢弃")
        save(replay.parent / "report.json", report)
        for path in replay.glob("f0000000050_*"):
            path.unlink()
        (replay / "b1_prev_replay.json").unlink()
        template = self.work / "template.json"
        save(template, {"labels": {"game_id": "com.miHoYo.Yuanshen"}, "dataset": {"name": "d", "version": "v"}})
        out = self.work / "publish/dataset-manifest.json"
        history = lambda replay: [(32, 16, "light")] if replay["frame"] % 10 == 0 else []
        with patch("release_manifest.beauty.qc_frame", side_effect=lambda *args: (True, {"reasons": []}, {})), \
                patch("release_manifest.beauty.native_history", side_effect=history):
            make_manifest(SimpleNamespace(template=template, job=[str(root)], scene=None, include_rejected=False,
                                          workers=1, out=out, render_description=None, dedupe=None, exclude=None))
        doc = read(out)
        self.assertEqual([(f["frame"], f.get("previous_of"), f.get("previous")) for f in doc["frames"]],
                         [(40, 41, None), (41, None, 40), (51, None, None), (60, 61, None), (61, None, 60)])
        self.assertEqual(doc["previous_frames"]["pairs"], 2)

    def test_genshin_frames_that_failed_the_capture_check_are_not_published(self):
        import hashlib
        root, replay = self.segment_pairs()
        report = read(replay.parent / "report.json")
        report["batch"]["frames"][2].update(broken=True, previous=None, previous_error="收的那一帧拉回的和设备上的对不上")
        digest = lambda name: {"bytes": (replay / name).stat().st_size, "sha256": hashlib.sha256((replay / name).read_bytes()).hexdigest()}
        report["batch"]["frames"][0]["files"] = {p.name: digest(p.name) for p in replay.glob("f0000000041_replay_*.raw")}
        report["batch"]["frames"][0]["previous_files"] = {p.name: digest(p.name) for p in replay.glob("f0000000040_replay_*.raw")}
        save(replay.parent / "report.json", report)
        (replay / "b2_prev_replay.json").unlink()
        for path in replay.glob("f0000000060_*"):
            path.unlink()
        frames, qc, *_ = self.capture_quietly(root)
        self.assertEqual([f["frame"] for f in frames], [40, 41, 50, 51])
        self.assertEqual({d["frame"]: d["reasons"] for d in qc}[61], ["capture: local copy did not match the device"])
        # the digests checked against the phone at capture are checked again: a local copy changed since stops the release
        (replay / "f0000000040_replay_v_a0_32x16.raw").write_bytes(b"\1" * 2048)
        with self.assertRaisesRegex(ValueError, "capture digest mismatch"):
            self.capture_quietly(root)

    def test_genshin_staged_captures_publish_committed_segments_only(self):
        # gi_replay pulls each segment into staging/<segment> and renames the whole directory to replay/<segment> only once
        # checked, marking it committed in the report; a failed one goes to broken/<segment>. The release takes committed
        # segments only, never reads staging/ or broken/, and every published file is the replay/<segment>/ one with the
        # digest checked at capture.
        import hashlib
        import shutil
        for case in ("broken", "broken-corrupt", "stopped-in-staging"):
            shutil.rmtree(self.work / "123456abcdef", ignore_errors=True)   # the sample capture is rebuilt for each case
            root, replay = self.segment_pairs(staged=True)
            report = read(replay.parent / "report.json")
            b0 = report["batch"]["frames"][0]
            b0.pop("committed")
            if case.startswith("broken"):
                b0.update(broken=True, previous=None, previous_error="收的那一帧没收成: 设备归档失败",
                          set_aside=str(replay.parent / "broken" / "b0"))
                where = replay.parent / "broken" / "b0"
            else:   # the run stopped before b0 was checked
                where = replay.parent / "staging" / "b0"
            where.parent.mkdir()
            (replay / "b0").rename(where)
            raw = where / "f0000000041_replay_t_a0_32x16.raw"
            raw.write_bytes(bytes([raw.read_bytes()[0] ^ 1]) + raw.read_bytes()[1:])   # not what the phone has
            if case == "broken-corrupt":
                (where / "b0_replay.json").write_text('{"frame": 41, "fil')
            save(replay.parent / "report.json", report)
            # a re-pull of some segment lies next to it (half written here): not read
            (replay.parent / "repull").mkdir()
            (replay.parent / "repull" / "b9_replay.json").write_text('{"frame": 51, "fi')
            frames, *_ = self.capture_quietly(root)
            self.assertEqual([f["frame"] for f in frames], [50, 51, 60, 61], case)
            for frame in frames:
                for tier in frame["tiers"].values():
                    for member in tier.values():
                        path = root / member["path"].split(":", 2)[2]
                        self.assertEqual(path.parent, replay / f"b{frame['frame'] // 10 - 4}", case)
                        self.assertEqual(member["sha256"], hashlib.sha256(path.read_bytes()).hexdigest(), case)

    def test_genshin_staged_captures_read_each_committed_segment_by_its_label(self):
        # a committed segment's record is replay/<label>/<label>_replay.json, nothing else: when it is gone, the same
        # frame's record elsewhere (a re-pull, a loose copy in replay/) does not stand in for it; a read list with an
        # empty item is refused, as at capture
        import shutil
        root, replay = self.segment_pairs(staged=True)
        (replay.parent / "repull").mkdir()
        shutil.copy(replay / "b0" / "b0_replay.json", replay.parent / "repull" / "b9_replay.json")
        shutil.move(str(replay / "b0" / "b0_replay.json"), str(replay / "b0_replay.json"))
        with self.assertRaisesRegex(ValueError, "b0/b0_replay.json: committed segment record missing"):
            self.capture_quietly(root)
        shutil.move(str(replay / "b0_replay.json"), str(replay / "b0" / "b0_replay.json"))
        report = read(replay.parent / "report.json")
        report["props"]["debug.knobs.framedump_beauty_read"] += ","
        save(replay.parent / "report.json", report)
        with self.assertRaisesRegex(ValueError, "空项或不认识的通道"):
            self.capture_quietly(root)

    def test_genshin_staged_captures_with_a_frame_in_two_segments_are_not_published(self):
        # two committed segments that both took a frame number (as a kept frame or as a previous frame): nothing of the
        # batch is published, even though each copy sits in its own directory
        import shutil
        root, replay = self.segment_pairs(staged=True)
        self.capture_quietly(root)
        report = read(replay.parent / "report.json")
        shutil.copytree(replay / "b0", replay / "b3")
        for path in (replay / "b3").glob("b0_*"):
            path.rename(path.with_name(path.name.replace("b0_", "b3_")))
        save(replay.parent / "report.json", {**report, "batch": {**report["batch"], "frames": [
            *report["batch"]["frames"], {**report["batch"]["frames"][0], "label": "b3"}]}})
        with self.assertRaisesRegex(ValueError, r"frames taken by more than one segment \{'0000000040': \['b0', 'b3'\], "
                                                r"'0000000041': \['b0', 'b3'\]\}"):
            self.capture_quietly(root)
        report["batch"]["frames"][1]["previous"] = "0000000041"   # b1 says its previous frame is b0's kept 41
        save(replay.parent / "report.json", report)
        with self.assertRaisesRegex(ValueError, r"\{'0000000041': \['b0', 'b1'\]\}"):
            self.capture_quietly(root)
        # b0 committed 40/41 and b1, also 40/41, failed and was set aside: the batch is still refused, b1's broken record
        # does not make b0's 41 drop out of an otherwise published release
        shutil.copytree(replay / "b3", replay.parent / "broken" / "b1")
        b1 = {**report["batch"]["frames"][0], "label": "b1", "broken": True, "previous": None,
              "previous_error": "收的那一帧没收成: 设备归档失败", "set_aside": str(replay.parent / "broken" / "b1")}
        b1.pop("committed")
        shutil.rmtree(replay / "b1")
        shutil.rmtree(replay / "b3")
        save(replay.parent / "report.json", {**report, "batch": {**report["batch"], "frames": [
            report["batch"]["frames"][0], b1, report["batch"]["frames"][2]]}})
        with self.assertRaisesRegex(ValueError, r"\{'0000000041': \['b0', 'b1'\]\}"):
            self.capture_quietly(root)

    def capture_quietly(self, root):
        with patch("release_manifest.beauty.qc_frame", side_effect=lambda *args: (True, {"reasons": []}, {})), \
                patch("release_manifest.beauty.native_history", return_value=[]):
            return capture(root, "com.miHoYo.Yuanshen", None, False)

    def test_genshin_segment_pairs_are_checked_against_the_capture_report(self):
        root, replay = self.segment_pairs()
        # a previous frame that is not right before its frame is a broken pull, not a pair
        save(replay / "b0_prev_replay.json", {**read(replay / "b0_prev_replay.json"), "frame": 39})
        with self.assertRaisesRegex(ValueError, "b0 should have previous frame 0000000040 of 41, found 39"):
            capture(root, "com.miHoYo.Yuanshen", None, True)
        # the report says b0 was pulled with its previous frame: a missing one stops the release
        (replay / "b0_prev_replay.json").unlink()
        with self.assertRaisesRegex(ValueError, "found None"):
            capture(root, "com.miHoYo.Yuanshen", None, True)

    def test_node_qc_leaves_previous_frames_out(self):
        import json
        import shutil
        import beauty_batch
        for staged in (False, True):
            shutil.rmtree(self.work / "123456abcdef", ignore_errors=True)
            _, replay = self.segment_pairs(staged=staged)
            for path in replay.rglob("*replay.json"):   # the layer writes the replay record on one line
                path.write_text(json.dumps(read(path)) + "\n")
            with patch("beauty_batch.qc_frame", side_effect=lambda fr, *_: (True, {"frame": f"f{fr}", "reasons": []}, {})):
                summary, _, dataset = beauty_batch.qc_and_manifest(str(replay), str(self.work / "qc"), "123456abcdef", "s", "rid",
                                                                   "ds", "v", expect_tiers=1, make_sheets=False)
            self.assertEqual(summary["aggregate"]["frames_total"], 3)
            self.assertEqual(sorted(f["frame"] for f in summary["per_frame"]), ["f0000000041", "f0000000051", "f0000000061"])
            paths = {m["path"] for f in dataset["frames"] for t in f["tiers"].values() for m in t.values()}
            self.assertTrue(paths)
            for path in paths:   # each file where it is, under its segment's directory in the batch layout
                self.assertTrue((replay.parent.parent / path).is_file(), path)
                self.assertEqual(path.split("/")[2].startswith("b"), staged, path)
        # the run stopped after b1's directory was renamed into replay/ and before the report said committed: the node QC
        # takes the segments the release takes, from the same report, and leaves b1 out
        report = read(replay.parent / "report.json")
        report["batch"]["frames"][1].pop("committed")
        save(replay.parent / "report.json", report)
        with patch("beauty_batch.qc_frame", side_effect=lambda fr, *_: (True, {"frame": f"f{fr}", "reasons": []}, {})):
            summary, _, dataset = beauty_batch.qc_and_manifest(str(replay), str(self.work / "qc"), "123456abcdef", "s", "rid",
                                                               "ds", "v", expect_tiers=1, make_sheets=False)
        frames, *_ = self.capture_quietly(replay.parent.parent)
        self.assertEqual([f["frame"] for f in summary["per_frame"]], [f"f{f['frame']:010d}" for f in frames if "previous_of" not in f])
        self.assertEqual([f["frame"] for f in summary["per_frame"]], ["f0000000041", "f0000000061"])
        self.assertFalse([m for f in dataset["frames"] for t in f["tiers"].values() for m in t.values() if "/b1/" in m["path"]])
        # one frame in two committed segments: the node QC stops instead of picking one, as the release does; with no
        # committed segment it has no frame and stops too, instead of a manifest of nothing
        shutil.copytree(replay / "b0", replay / "b3")
        for path in (replay / "b3").glob("b0_*"):
            path.rename(path.with_name(path.name.replace("b0_", "b3_")))
        save(replay.parent / "report.json", {**report, "batch": {**report["batch"], "frames": [
            *report["batch"]["frames"], {**report["batch"]["frames"][0], "label": "b3"}]}})
        with self.assertRaisesRegex(ValueError, "frames taken by more than one segment"):
            beauty_batch.qc_and_manifest(str(replay), str(self.work / "qc"), "123456abcdef", "s", "rid", "ds", "v",
                                         expect_tiers=1, make_sheets=False)
        shutil.rmtree(replay / "b3")
        qc = lambda where: beauty_batch.qc_and_manifest(str(where), str(self.work / "qc"), "123456abcdef", "s", "rid", "ds", "v",
                                                         expect_tiers=1, make_sheets=False)
        # one segment's directory given on its own (or through a link): read only if the run's report says it is
        # committed, and registered where it is in the job
        save(replay.parent / "report.json", report)
        (self.work / "latest-b1").symlink_to(replay / "b1")
        (self.work / "latest-b0").symlink_to(replay / "b0")
        with patch("beauty_batch.qc_frame", side_effect=lambda fr, *_: (True, {"frame": f"f{fr}", "reasons": []}, {})):
            for where in (replay / "b0", self.work / "latest-b0"):
                summary, _, dataset = qc(where)
                self.assertEqual([f["frame"] for f in summary["per_frame"]], ["f0000000041"])
                for member in (m for f in dataset["frames"] for t in f["tiers"].values() for m in t.values()):
                    self.assertTrue((replay.parent.parent / member["path"]).is_file(), member["path"])
            for where in (replay / "b1", self.work / "latest-b1"):
                with self.assertRaisesRegex(ValueError, "没有读回的帧"):
                    qc(where)
            # what the release refuses in a committed segment, the node QC refuses too, with the same check: its record
            # gone, its frame number not the reported one, its readback fence failed, a channel left out of it, a
            # readback not what was captured
            record = replay / "b0" / "b0_replay.json"
            kept = record.read_text()
            raw = replay / "b0" / "f0000000041_replay_t_a0_32x16.raw"
            flipped = bytes([raw.read_bytes()[0] ^ 1]) + raw.read_bytes()[1:]
            for why, change, undo in (
                    ("b0_replay.json: committed segment record missing", lambda: record.unlink(), lambda: record.write_text(kept)),
                    ("b0_replay.json: frame 410 is not the reported 41", lambda: save(record, {**read(record), "frame": 410}),
                     lambda: record.write_text(kept)),
                    ("b0_replay.json: failed readback fence", lambda: save(record, {**read(record), "fence_ok": False}),
                     lambda: record.write_text(kept)),
                    ("b0_replay.json: expected heights", lambda: save(record, {**read(record), "files": [
                        n for n in read(record)["files"] if "_t_" not in n]}), lambda: record.write_text(kept)),
                    ("f0000000041_replay_t_a0_32x16.raw: raw size or capture digest mismatch",
                     lambda: raw.write_bytes(flipped), lambda: raw.write_bytes(bytes([flipped[0] ^ 1]) + flipped[1:]))):
                change()
                with self.assertRaisesRegex(ValueError, why):
                    qc(replay)
                with self.assertRaisesRegex(ValueError, why):
                    self.capture_quietly(replay.parent.parent)
                undo()
            # the report without the capture digests of a committed segment's readbacks (files / previous_files left out):
            # nothing to say a flipped one is not what the phone had, so it is not taken either
            good = bytes([flipped[0] ^ 1]) + flipped[1:]
            for key, name, data in (("files", "f0000000041_replay_t_a0_32x16.raw", flipped),
                                    ("previous_files", "f0000000040_replay_", good)):
                raw.write_bytes(data)
                save(replay.parent / "report.json", {**report, "batch": {**report["batch"], "frames": [
                    {k: v for k, v in report["batch"]["frames"][0].items() if k != key}, *report["batch"]["frames"][1:]]}})
                with self.assertRaisesRegex(ValueError, f"{name}.*raw size or capture digest mismatch"):
                    qc(replay)
                with self.assertRaisesRegex(ValueError, f"{name}.*raw size or capture digest mismatch"):
                    self.capture_quietly(replay.parent.parent)
            raw.write_bytes(good)
            save(replay.parent / "report.json", report)
            qc(replay)
        for f in report["batch"]["frames"]:
            f.pop("committed", None)
        save(replay.parent / "report.json", report)
        with self.assertRaisesRegex(ValueError, "没有读回的帧"):
            qc(replay)

    def test_genshin_previous_frames_without_pairs_in_the_report_are_not_taken(self):
        root, _ = self.segment_pairs(pairs=False)
        with self.assertRaisesRegex(ValueError, "inconsistent with report"):
            capture(root, "com.miHoYo.Yuanshen", None, True)
        root, _ = self.segment_pairs(read="albedo,depth,light,tone")
        with self.assertRaisesRegex(ValueError, "need motion vectors"):
            capture(root, "com.miHoYo.Yuanshen", None, True)

    def test_genshin_dedupe_keeps_the_earliest_of_near_identical_views(self):
        root = self.work / "123456abcdef"
        replay = root / "gi_replay_sample" / "replay"
        replay.mkdir(parents=True)
        save(replay.parent / "report.json", {"pkg": "com.miHoYo.Yuanshen", "heights": "16", "props": {},
                                             "batch": {"scene": "s", "frames": [{"label": f"b{n - 40}", "frame": f"00000000{n}"} for n in (40, 41, 42)]}})
        left = bytes([200, 200, 200, 255] * 16 + [20, 20, 20, 255] * 16) * 16   # bright left half, dark right half
        pictures = {40: left, 41: bytes(min(b + 3, 255) for b in left), 42: left[::-1]}   # 41 is 40 a little brighter
        for number, tone in pictures.items():
            names = []
            for key in ("t_a0", "l_a0", "g_a3", "g_a1"):
                name = f"f{number:010d}_replay_{key}_32x16.raw"
                (replay / name).write_bytes(tone if key == "t_a0" else bytes(32 * 16 * 4))
                names.append(name)
            save(replay / f"b{number - 40}_replay.json", {"frame": number, "files": names, "fence_ok": True})
        template = self.work / "template.json"
        save(template, {"labels": {"game_id": "com.miHoYo.Yuanshen"}, "dataset": {"name": "d", "version": "v"}})
        out = self.work / "publish/dataset-manifest.json"
        with patch("release_manifest.beauty.qc_frame", side_effect=lambda *args: (True, {"reasons": []}, {})):
            make_manifest(SimpleNamespace(template=template, job=[str(root)], scene=None, include_rejected=False,
                                          workers=1, out=out, render_description=None, dedupe=16, exclude=None))
        self.assertEqual([f["frame"] for f in read(out)["frames"]], [40, 42])
        qc = read(out.parent / "release-qc.json")
        self.assertEqual(qc["kept"], 2)
        self.assertEqual([(d["frame"], d["keep"]) for d in qc["frames"]], [(40, True), (41, False), (42, True)])
        self.assertEqual(qc["frames"][1]["reasons"], ["near_duplicate of 123456abcdef f40: mean diff 2.52 < 16"])
        # An excluded frame leaves before dedupe, so the near-identical view after it is kept instead.
        exclude = self.work / "exclude.json"
        save(exclude, {"123456abcdef:40": "known bad"})
        with patch("release_manifest.beauty.qc_frame", side_effect=lambda *args: (True, {"reasons": []}, {})):
            make_manifest(SimpleNamespace(template=template, job=[str(root)], scene=None, include_rejected=False,
                                          workers=1, out=out, render_description=None, dedupe=16, exclude=exclude))
        self.assertEqual([f["frame"] for f in read(out)["frames"]], [41, 42])
        self.assertEqual(read(out.parent / "release-qc.json")["frames"][0]["reasons"], ["excluded: known bad"])

    def test_dedupe_compares_brightness_normalized_pictures(self):
        import numpy as np

        def stripes(a, b):   # 8x8 RGB, columns alternate a, b
            return np.tile(np.array([a, b], np.uint8).repeat(2)[None, :, None], (8, 2, 3))

        diff = lambda x, y: float(np.abs(dedupe_image(x) - dedupe_image(y)).mean())
        # The same 10-level change: in a daylit picture it stays a near duplicate, in a dark one (night, a rock face in
        # shadow) it is a different view; without normalizing both would be 10.
        self.assertLess(diff(stripes(120, 110), stripes(110, 120)), 12)
        self.assertGreater(diff(stripes(45, 35), stripes(35, 45)), 12)
        # The same view, only darker, is still the same picture; below the floor of 40 the picture is not stretched further.
        self.assertLess(diff(stripes(120, 110), stripes(60, 55)), 1)
        self.assertAlmostEqual(diff(stripes(12, 8), stripes(8, 12)), 4 * 116 / 40, places=3)

    def test_genshin_tone_check_segment_is_rejected_without_reading_its_raw(self):
        root = self.work / "123456abcdef"
        replay = root / "gi_replay_sample" / "replay"
        replay.mkdir(parents=True)
        save(replay.parent / "report.json", {"pkg": "com.miHoYo.Yuanshen", "heights": "16",
                                             "props": {"debug.knobs.framedump_beauty_read": "albedo,depth,light,tone,ui"},
                                             "batch": {"scene": "s", "frames": [{"label": "b0", "frame": "0000000040"}, {"label": "b1", "frame": "0000000041"}]}})
        for number, extra in ((40, True), (41, False)):
            names = []
            # A tone-check segment also redraws the game's own render size (24x12) next to the game's own T, and the
            # UI at the presented size (25x13) to compare with the presented image.
            for key, size in [(k, "32x16") for k in ("t_a0", "l_a0", "g_a3", "g_a1", "u_a0")] + (
                    [(k, "24x12") for k in ("t_a0", "l_a0", "g_a3", "g_a1", "T_a0")] + [("u_a0", "25x13")] if extra else []):
                w, h = map(int, size.split("x"))
                name = f"f{number:010d}_replay_{key}_{size}.raw"
                (replay / name).write_bytes(bytes(w * h * 4))
                names.append(name)
            save(replay / f"b{number - 40}_replay.json", {"frame": number, "files": names, "fence_ok": True,
                                                          "passes": {"tone_check": extra}})
            if extra:   # 诊断段的 raw 采集途中就删了
                for name in names:
                    (replay / name).unlink()
        with patch("release_manifest.beauty.qc_frame", side_effect=lambda *args: (True, {"reasons": []}, {})):
            frames, qc, *_ = capture(root, "com.miHoYo.Yuanshen", None, True)
        self.assertEqual([(f["frame"], list(f["tiers"])) for f in frames], [(41, ["32x16"])], "no entry for the diagnostic segment")
        self.assertEqual([(d["frame"], d["keep"], d["reasons"]) for d in qc],
                         [(40, False, ["tone_check diagnostic"]), (41, True, [])])

    def test_genshin_batch_ui_is_the_presented_image_per_tier(self):
        root = self.work / "123456abcdef"
        replay = root / "gi_replay_sample" / "replay"
        replay.mkdir(parents=True)
        layer_read = "debug.knobs.framedump_beauty_read"
        report = {"pkg": "com.miHoYo.Yuanshen", "heights": "16", "ui": True, "props": {layer_read: "albedo,depth,light,tone,mv,ui"},
                  "batch": {"scene": "sample", "frames": [{"label": "b0", "frame": "0000000040"}]}}
        save(replay.parent / "report.json", report)
        bottom_first = bytes(32 * 15 * 4) + bytes([8, 16, 32, 255]) * 32
        top_first = bytes([99, 44, 11, 255]) * 32 + bytes(32 * 15 * 4)
        names = []
        for key in ("t_a0", "l_a0", "g_a3", "g_a1", "u_a0", "v_a0"):
            name = f"f0000000040_replay_{key}_32x16.raw"
            (replay / name).write_bytes(top_first if key == "u_a0" else bottom_first)
            names.append(name)
        save(replay / "b0_replay.json", {"frame": 40, "files": names, "fence_ok": True})
        with patch("release_manifest.beauty.qc_frame", side_effect=lambda *args: (True, {"reasons": []}, {})):
            frames, *_ = capture(root, "com.miHoYo.Yuanshen", None, False)
            tier = frames[0]["tiers"]["32x16"]
            self.assertEqual(list(tier), ["tonemapped", "lit_hdr", "depth", "albedo", "ui", "motion_vectors"])
            self.assertEqual(tier["ui"]["format"], "R8G8B8A8_UNORM(37)")
            from release_images import pictures
            images = pictures(frames[0], {root.name: root})["32x16"]
            self.assertEqual(images["ui"].getpixel((0, 0)), (99, 44, 11))
            self.assertEqual(images["tonemapped"].getpixel((0, 0)), (8, 16, 32))
            # The account UID in the bottom-right corner is covered in the previews; the raw files stay as they are.
            from PIL import Image
            from release_images import make_previews
            doc = {"dataset": "d", "version": "v", "game_id": "com.miHoYo.Yuanshen", "tiers": {"32x16": [32, 16]},
                   "channels": {c: "" for c in tier}, "frames": frames}
            save(self.work / "previews/dataset-manifest.json", doc)
            make_previews(SimpleNamespace(manifest=self.work / "previews/dataset-manifest.json", job=[str(root)],
                                          whole_format="png", legacy_previews=False, workers=1))
            index = read(self.work / "previews/previews.json")
            self.assertEqual(index["hidden"]["ui"]["box"], [0.845, 0.955, 0.955, 1.0])
            with Image.open(self.work / "previews/frames/123456ab-40/32x16.ui.original.png") as shown:
                self.assertEqual(shown.getpixel((28, 15))[:3], (32, 32, 32))
                self.assertEqual(shown.getpixel((0, 0))[:3], (99, 44, 11))
            self.assertEqual((replay / "f0000000040_replay_u_a0_32x16.raw").read_bytes(), top_first)
            report["props"][layer_read] = "albedo,depth,light,tone,mv"   # without ui read, the presented readback is a sidecar
            save(replay.parent / "report.json", report)
            frames, *_ = capture(root, "com.miHoYo.Yuanshen", None, False)
            self.assertEqual(list(frames[0]["tiers"]["32x16"]), ["tonemapped", "lit_hdr", "depth", "albedo", "motion_vectors"])

    def test_genshin_ui_layer_qc_note_and_preview(self):
        from release_images import checker, pictures
        from release_manifest import ui_layer_note
        from test_ui_matte import frame as hud
        from ui_matte import matte

        root = self.work / "123456abcdef"
        replay = root / "gi_replay_sample" / "replay"
        replay.mkdir(parents=True)
        save(replay.parent / "report.json", {"pkg": "com.miHoYo.Yuanshen", "heights": "16", "ui": True,
                                             "props": {"debug.knobs.framedump_beauty_read": "tone,ui,uimatte"},
                                             "batch": {"scene": "sample", "frames": [{"label": "b0", "frame": "0000000040"}]}})
        scene = np.random.default_rng(3).integers(0, 256, (16, 32, 3), dtype=np.uint8)
        draws = [(0, 4, 0, 8, (0.9, 0.5, 0.1), 1.0, False), (8, 12, 4, 20, (0.2, 0.6, 0.9), 0.5, False)]
        opaque = lambda rgb: np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
        black, white = np.zeros_like(scene), np.full_like(scene, 255)
        raws = {"t_a0": opaque(scene)[::-1], "u_a0": opaque(hud(scene, draws)),
                "h_a0": matte(hud(black, draws), hud(white, draws))}
        names = []
        for key, pixels in raws.items():
            name = f"f0000000040_replay_{key}_32x16.raw"
            (replay / name).write_bytes(np.ascontiguousarray(pixels).tobytes())
            names.append(name)
        # the layer records how it measured each layer's alpha: white reached 255 on every channel, alpha from ui
        save(replay / "b0_replay.json", {"frame": 40, "files": names, "fence_ok": True, "ui_matte": {
            "f0000000040_replay_h_a0_32x16.raw": {"translucent": 64, "white_clipped": 16, "from_ui": 8, "fitted": 4}}})
        with patch("release_manifest.beauty.qc_frame", side_effect=lambda *args: (True, {"reasons": []}, {})):
            frames, *_ = capture(root, "com.miHoYo.Yuanshen", None, False)
            frames_keep, *_ = capture(root, "com.miHoYo.Yuanshen", None, False, keep_composited_ui=True)
        tier = frames[0]["tiers"]["32x16"]
        # Default when ui_layer is present: omit redundant composited ui, keep tonemapped + ui_layer (QC still ran against raw ui)
        self.assertEqual(list(tier), ["tonemapped", "ui_layer"])
        self.assertEqual(list(frames_keep[0]["tiers"]["32x16"]), ["tonemapped", "ui", "ui_layer"])
        self.assertEqual((tier["ui_layer"]["format"], tier["ui_layer"]["row_order"]), ("R8G8B8A8_UNORM(37)", "top_first"))
        self.assertIn("premultiplied", tier["ui_layer"]["encoding"])
        row = frames[0]["qc"]["ui_layer"]["32x16"]
        self.assertEqual((row["opaque"], row["opaque_exact"]), (32, 32))
        self.assertEqual((row["translucent"], row["translucent_within"]), (64, 64))
        self.assertTrue(frames[0]["qc"]["keep"])
        note = ui_layer_note(frames)
        self.assertEqual(note["measured"]["opaque_exact"], 1.0)
        self.assertIn("A = 255 的像素逐字节一样 100%", note["limitation"])
        self.assertIn("界面的不透明度", note["limitation"])
        self.assertNotIn("不可信", note["limitation"])
        self.assertEqual((row["white_clipped"], row["from_ui"], row["fitted"]), (16, 8, 4))
        self.assertIn("有记录的档（1/1）最后是半透明的像素共 64 个，其中白底三个通道均达到 255 的 16 个（25%）。A 由 ui 反推",
                      note["limitation"])
        self.assertIn("的像素 8 个，是半透明像素数的 12.500%；按 ui 拟合", note["limitation"])
        self.assertIn("的像素 4 个，是半透明像素数的 6.250%；单帧单档最高：帧 40，32x16，拟合 4 个、半透明 64 个（6.250%）。"
                      "这两项可以重叠", note["limitation"])
        self.assertIn("只反推了 A、没有拟合的像素，颜色仍是叠黑底重画的结果，贴回要三个通道各自对上 ui；拟合的像素颜色和 A 都取自 "
                      "ui，贴回本档成品等于 ui 是构造出来的，不是独立的检查", note["limitation"])
        self.assertEqual(note["measured"]["fitted_max"], {"frame": 40, "tier": "32x16", "fitted": 4, "translucent": 64})
        # fitted also counts pixels whose A was fitted down to 0 (not translucent): a ratio of counts, written as it is (2
        # fitted to 1 translucent is 200%, not ">99.999%"). A tier with no translucent pixel left has no ratio: it does not
        # push out the highest defined one (frame 41's 1/2 here), its counts are given apart
        plain = {**row, "translucent": 2, "translucent_within": 2, "white_clipped": 0, "from_ui": 1, "fitted": 1}
        for counts, said, top in (({"translucent": 1, "fitted": 2}, ["帧 40，32x16，拟合 2 个、半透明 1 个（200%）"], 40),
                                  ({"translucent": 0, "fitted": 2}, ["帧 41，32x16，拟合 1 个、半透明 2 个（50%）",
                                                                     "另有 1 档没有半透明像素，拟合了 2 个（A 都成了 0）"], 41)):
            odd = {**row, **counts, "translucent_within": counts["translucent"], "white_clipped": 0, "from_ui": 2}
            frames_ = [{"frame": 40, "qc": {"ui_layer": {"32x16": odd}}}, {"frame": 41, "qc": {"ui_layer": {"32x16": plain}}}]
            said_note = ui_layer_note(frames_)
            for line in said:
                self.assertIn(line, said_note["limitation"])
            self.assertEqual(said_note["measured"]["fitted_max"]["frame"], top)
        self.assertEqual(said_note["measured"]["fitted_without_translucent"], {"tiers": 1, "fitted": 2})
        # every recorded pixel fitted down to A = 0: no translucent pixel to divide by, the counts are still written, and
        # not as if they were among translucent pixels
        alone = ui_layer_note([{"frame": 40, "qc": {"ui_layer": {"32x16": {**row, "translucent": 0, "translucent_within": 0,
                                                                             "white_clipped": 0, "from_ui": 3, "fitted": 3}}}}])
        self.assertIn("有记录的档（1/1）最后是半透明的像素共 0 个", alone["limitation"])
        self.assertIn("中途被夹）的像素 3 个；另有 1 档没有半透明像素，拟合了 3 个（A 都成了 0）。", alone["limitation"])
        self.assertNotIn("个半透明像素里", alone["limitation"])
        self.assertNotIn("fitted_max", alone["measured"])
        self.assertEqual((note["measured"]["white_clipped"], note["measured"]["from_ui"], note["measured"]["fitted"]),
                         (0.25, 0.125, 0.0625))
        # a layer that did not record it (an older layer): nothing said about it, rather than guessed from the pixels
        self.assertNotIn("反推", ui_layer_note([{"qc": {"ui_layer": {"t": {k: v for k, v in row.items()
                                                                          if k not in ("white_clipped", "from_ui", "fitted")}}}}])["limitation"])
        # pixels off by more than 3 (12-15 wave 10: glow clipped on the white redraw, up to 79) are written out as not to
        # be trusted, not put down to rounding; opaque pixels that differ likewise
        bad = {**row, "translucent_within": row["translucent"] - 2, "translucent_max_diff": 79, "max_diff": 79}
        worse = {**bad, "opaque_exact": row["opaque"] - 1}
        # one bad pixel in two million: counted, never rounded to 0% or 100%
        big = 2097152
        rare = {**bad, "pixels": 2 * big, "ui_pixels": 2 * big, "opaque": big, "opaque_exact": big - 1, "translucent": big,
                "translucent_within": big - 1, "exact": 2 * big - 2, "within_1": 2 * big - 2, "white_clipped": 1, "from_ui": 1,
                "fitted": 1}
        for rows, says in (([row, bad], ["另有 2 个（1.562%）半透明像素差 >3（最大 79）"]),
                           ([worse], ["A = 255 的像素有 1 个（3.125%）和 ui 不一样", "另有 2 个（3.125%）半透明像素差 >3（最大 79）"]),
                           ([rare], ["A = 255 的像素逐字节一样 >99.999%", "差 ≤3 的 >99.999%",
                                     "A = 255 的像素有 1 个（<0.001%）和 ui 不一样", "另有 1 个（<0.001%）半透明像素差 >3（最大 79）",
                                     "白底三个通道均达到 255 的 1 个（<0.001%）", "反推（ui = RGB + tonemapped ×（255 − A）/ 255）的像素 1 个，是半透明像素数的 <0.001%",
                                     "中途被夹）的像素 1 个，是半透明像素数的 <0.001%；单帧单档最高：帧 None，t0，拟合 1 个、半透明 2097152 个（<0.001%）"])):
            said_note = ui_layer_note([{"qc": {"ui_layer": {f"t{i}": r for i, r in enumerate(rows)}}}])
            text = said_note["limitation"]
            for said in says:
                self.assertIn(said, text)
            self.assertIn("在这些像素上 ui_layer 贴回不可信。半透明处差在 3 以内的是舍入", text)
        # the machine-readable summary keeps the counts and does not round the one pixel away either
        counts, measured = said_note["measured"]["counts"], said_note["measured"]
        self.assertEqual((counts["recorded_translucent"], counts["white_clipped"], counts["from_ui"], counts["fitted"]),
                         (big, 1, 1, 1))
        self.assertEqual((counts["opaque"] - counts["opaque_exact"], counts["translucent"] - counts["translucent_within"]), (1, 1))
        for share in ("white_clipped", "from_ui", "fitted"):
            self.assertTrue(0 < measured[share] < 1e-5)
        for share in ("opaque_exact", "translucent_within_3"):
            self.assertTrue(1 - 1e-5 < measured[share] < 1)
        # the preview puts the layer over a checkerboard: the opaque box keeps its colour, the rest shows the board
        shown = np.asarray(pictures(frames[0], {root.name: root})["32x16"]["ui_layer"])
        self.assertEqual(shown[0, 0].tolist(), hud(black, draws)[0, 0].tolist())
        self.assertEqual(shown[15, 31].tolist(), checker(16, 32)[15, 31].tolist())
        # the platform's game id masks the account the same way as the package name, on both HUD channels
        from PIL import Image
        from release_images import make_previews
        doc = {"dataset": "d", "version": "v", "game_id": "genshin", "tiers": {"32x16": [32, 16]},
               "channels": {c: "" for c in tier}, "frames": frames}
        save(self.work / "previews/dataset-manifest.json", doc)
        make_previews(SimpleNamespace(manifest=self.work / "previews/dataset-manifest.json", job=[str(root)],
                                      whole_format="png", legacy_previews=False, workers=1))
        self.assertEqual(set(read(self.work / "previews/previews.json")["hidden"]), {"ui_layer"})
        with Image.open(self.work / "previews/frames/123456ab-40/32x16.ui_layer.original.png") as image:
            self.assertEqual(image.getpixel((28, 15))[:3], (32, 32, 32))
        # Opt-in keep_composited_ui retains both ui and ui_layer and masks UID on both
        doc_keep = {"dataset": "d", "version": "v", "game_id": "genshin", "tiers": {"32x16": [32, 16]},
                    "channels": {c: "" for c in frames_keep[0]["tiers"]["32x16"]}, "frames": frames_keep}
        save(self.work / "previews_keep/dataset-manifest.json", doc_keep)
        make_previews(SimpleNamespace(manifest=self.work / "previews_keep/dataset-manifest.json", job=[str(root)],
                                      whole_format="png", legacy_previews=False, workers=1))
        self.assertEqual(set(read(self.work / "previews_keep/previews.json")["hidden"]), {"ui", "ui_layer"})
        for channel in ("ui", "ui_layer"):
            with Image.open(self.work / f"previews_keep/frames/123456ab-40/32x16.{channel}.original.png") as image:
                self.assertEqual(image.getpixel((28, 15))[:3], (32, 32, 32))
        # a template carrying the previous version's generated note gets this version's instead, once
        from release_manifest import UI_LAYER_NOTE
        template = self.work / "template.json"
        save(template, {"labels": {"game_id": "genshin"}, "dataset": {"name": "d", "version": "v"},
                        "limitations": ["synthetic", UI_LAYER_NOTE + "the previous version's numbers"]})
        out = self.work / "publish/dataset-manifest.json"
        with patch("release_manifest.beauty.qc_frame", side_effect=lambda *args: (True, {"reasons": []}, {})):
            make_manifest(SimpleNamespace(template=template, job=[str(root)], scene=None, include_rejected=False,
                                          workers=1, out=out, render_description=None, dedupe=None, exclude=None))
        self.assertEqual(read(out)["limitations"], ["synthetic", note["limitation"]])

    def test_genshin_burst_channels_history_and_motion_preview(self):
        import hashlib
        import struct
        root = self.work / "123456abcdef"
        base = root / "gi_replay_sample"
        burst = base / "burst"
        burst.mkdir(parents=True)
        save(base / "report.json", {"pkg": "com.miHoYo.Yuanshen", "heights": "8,16",
                                    "props": {"debug.knobs.framedump_beauty_read": "tone,depth,mv"},
                                    "burst": {"read": "tone,depth,mv", "captured": 2}})
        # Motion vectors: x code 509 + 511.5 * 0.1 (+0.01 UV, i.e. moving right), y at rest.
        word = (int(509 + 51.15 + 0.5) << 20) | (509 << 10)
        frames, rows = [], [["frame", "t_ns", "dt_ns", "gap_before"]]
        for i, number in enumerate((40, 41)):
            files = {}
            for key, (w, h) in [(k, s) for k in ("t_a0", "g_a3", "v_a0") for s in ((16, 8), (32, 16))]:
                name = f"f{number:010d}_replay_{key}_{w}x{h}.raw"
                # Tone: a checkerboard of 4x2 cells, the same picture at every tier, so the real QC finds the tiers aligned.
                cells = [bytes([220, 200, 180, 255] if (x * 4 // w + y * 2 // h) % 2 else [40, 60, 80, 255])
                         for y in range(h) for x in range(w)]
                data = struct.pack("<I", word) * (w * h) if key == "v_a0" else b"".join(cells)
                (burst / name).write_bytes(data)
                files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            history = [{"light": [{"reads": [{"kind": "native", "w": 32, "h": 16}]}]}] if i == 0 else []
            save(burst / f"f{number:010d}.replay.json", {"frame": number, "fence_ok": True, "files": list(files),
                                                       "present_ns": 100 + 7 * i, "interval_ns": 13 if i == 0 else 7,
                                                       "passes": {"gbuffer": [{"w": 32, "h": 16}]}, "reads": history})
            frames.append({"frame": number, "present_ns": 100 + 7 * i, "interval_ns": 13 if i == 0 else 7, "files": files})
            rows.append([number, 100 + 7 * i, 13 if i == 0 else 7, 0])
        save(burst / "burst_manifest.json", {"frames": frames})
        with (burst / "index.csv").open("w") as f:
            csv.writer(f).writerows(rows)
        serial, qc, *_ = capture(root, "com.miHoYo.Yuanshen", "start", False)
        parallel, *_ = capture(root, "com.miHoYo.Yuanshen", "start", False, 2)
        self.assertEqual([f["frame"] for f in serial], [40, 41])   # the segment's first frame is kept and flagged
        self.assertEqual(qc[0]["native_history"], [(32, 16, "native")])
        self.assertTrue(serial[0]["qc"]["keep"])
        tier = serial[0]["tiers"]["32x16"]
        self.assertEqual(list(tier), ["tonemapped", "depth", "motion_vectors"])
        self.assertEqual(tier["motion_vectors"]["format"], "A2R10G10B10_UNORM_PACK32(58)")
        self.assertEqual((serial[1]["present_ns"], serial[1]["interval_ns"], serial[1]["elapsed_ns"]), (107, 7, 7))
        self.assertEqual([f["tiers"] for f in parallel], [f["tiers"] for f in serial])
        from release_images import pictures
        r, g, b = pictures(serial[0], {root.name: root})["32x16"]["motion_vectors"].getpixel((5, 5))
        self.assertTrue(r > 200 and g < 30 and b < 30)   # moving right: red, 0.32 px at 32 wide is dim but red

    def test_forward_tone_manifest_uses_scene_image_and_srgb_format(self):
        root = self.work / "123456abcdef"
        base = root / "megacity"
        directory = base / "flight_1"
        directory.mkdir(parents=True)
        save(base / "report.json", {
            "package": "com.unity.megacity.metro", "height_tiers": [16],
            "channels": ["tone"], "pass_signature": "main", "samples": 4,
            "source_size": [32, 16], "frames": [{"frame": 42}],
        })
        names = [f"f0000000042_replay_{role}_a1_32x16.raw" for role in ("t", "u")]
        rgba = bytes([8, 16, 32, 255]) * 32 + bytes(32 * 15 * 4)
        for name in names:
            (directory / name).write_bytes(rgba)
        save(directory / "replay.json", {"frame": 42, "files": names, "fence_ok": True})
        frames, *_ = capture(root, "com.unity.megacity.metro", "flight", False)
        tier = frames[0]["tiers"]["32x16"]
        self.assertEqual(list(tier), ["tonemapped"])
        self.assertEqual(tier["tonemapped"]["format"], "R8G8B8A8_SRGB(43)")
        self.assertTrue(tier["tonemapped"]["path"].endswith(names[0]))
        from release_images import pictures
        images = pictures(frames[0], {root.name: root})
        self.assertEqual(images["32x16"]["tonemapped"].getpixel((0, 0)), (8, 16, 32))

        report = read(base / "report.json")
        report["channels"] = ["tone", "ui"]
        save(base / "report.json", report)
        (directory / names[1]).write_bytes(bytes([99, 44, 11, 255]) * (32 * 16))
        frames, *_ = capture(root, "com.unity.megacity.metro", "flight", False)
        tier = frames[0]["tiers"]["32x16"]
        self.assertEqual(set(tier), {"tonemapped", "ui"})
        self.assertEqual(tier["ui"]["format"], "R8G8B8A8_SRGB(43)")
        images = pictures(frames[0], {root.name: root})["32x16"]
        self.assertEqual(images["ui"].getpixel((0, 0)), (99, 44, 11))
        self.assertEqual(images["tonemapped"].getpixel((0, 0)), (8, 16, 32))

    def test_megacity_selects_hud_readbacks_by_channel_and_height(self):
        from megacity_replay import replay_outputs
        native = replay_outputs(42, [909], ["tone", "ui"])
        self.assertEqual(sorted(v[2] for v in native.values()), ["tone", "ui"])
        legacy = replay_outputs(42, [909], ["tone"])
        self.assertEqual(sorted(v[2] for v in legacy.values()), ["tone", "with_ui"])
        hud = replay_outputs(42, [540, 720], ["ui"])
        self.assertEqual(list(hud.values()), [(1188, 540, "ui"), (1584, 720, "ui")])
        self.assertTrue(all("_replay_u_a1_" in name for name in hud))

    def test_part_jobs_reference_the_right_images_in_index_order(self):
        source = self.work / "publish"
        manifest = source / "dataset-manifest.json"
        save(manifest, {})
        folder = source / "frames" / "frame1"
        folder.mkdir(parents=True)
        names = []
        for suffix in (".png", ".detail.png", ".original.png"):
            p = folder / f"32x16.depth{suffix}"
            p.write_bytes(bytes(400_000))
            names.append(p.relative_to(source).as_posix())
        save(source / "previews.json", {"files": names})
        stage = self.work / "upload"
        with patch("release.publish_command", return_value="publish"):
            plan(SimpleNamespace(manifest=manifest, stage=stage, extra=[], part_mib=1))
            jobs = ["123456789abc", "abcdef012345"]
            link(SimpleNamespace(stage=stage, part_jobs=jobs))
        entries = read(stage / "index/previews.json")["files"]
        self.assertEqual(entries, [f"job:{j}:{n}" for j, n in zip([jobs[0], jobs[0], jobs[1]], names)])
        for entry in entries:
            _, job, rel = entry.split(":", 2)
            part = stage / f"part-{jobs.index(job) + 1:04d}"
            self.assertEqual((part / rel).read_bytes(), (source / rel).read_bytes())



class CompactReleaseTests(unittest.TestCase):
    """compact-manifest on frames that export_compact.py converted from synthetic downloads, and result reusing the
    old version's previews. PNG channels need no OpenEXR; the depth case is skipped without it."""

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.root, self.old = self.work / "archive", self.work / "old" / "dataset-manifest.json"
        self.out = self.work / "compact" / "dataset-manifest.json"

    def download(self, frame, channels=("tonemapped", "albedo")):
        """One frame as the platform's download gives it (frame.json: the manifest entry with its dataset and name), at
        two tiers -> its entry in the old (raw) manifest."""
        rng = np.random.default_rng(frame)
        tiers = {(w, h): {c: (rng.integers(0, 1 << 24, w * h, dtype=np.uint32).astype("<u4") if c == "depth"
                              else rng.integers(0, 256, w * h * 4, dtype=np.uint8)).tobytes() for c in channels}
                 for w, h in ((8, 4), (16, 8))}
        folder = write_frame(self.work / "download" / f"{JOB[:8]}-{frame}", tiers, f"{JOB[:8]}-{frame}")
        meta = read(folder / "frame.json")
        meta.update(frame=frame, scene="meadow", qc={"keep": True, "reasons": []})
        save(folder / "frame.json", meta)
        return {**{k: v for k, v in meta.items() if k not in ("dataset", "name")},
                "tiers": {t: {c: {k: v for k, v in item.items() if k != "file"} for c, item in members.items()}
                          for t, members in meta["tiers"].items()}}

    def convert(self, frame):
        for job in find_frames(self.work / "download" / f"{JOB[:8]}-{frame}"):
            convert_frame(job, self.root / "frames")

    def old_version(self, entries):
        save(self.old, {"schema": "hgamey/dataset-manifest@1", "dataset": "ds", "version": "v1", "game_id": "example.game",
                        "pairing": "real", "scenes": ["meadow"], "scene_frame_counts": {"meadow": len(entries)},
                        "jobs": [JOB], "tiers": {"8x4": [8, 4], "16x8": [16, 8]}, "limitations": ["synthetic"],
                        "render": {"raw_layout": "4 bytes per pixel"}, "frames": entries,
                        "size_bytes": sum(a["bytes"] for f in entries for t in f["tiers"].values() for a in t.values())})

    def compact(self, *add):
        with patch("release.publish_command", return_value="publish"):
            compact_manifest(SimpleNamespace(old=self.old, root=self.root, add_frames=list(add), out=self.out))
        return read(self.out)

    def test_appending_the_first_ui_layer_frame_updates_channels_and_the_measured_note(self):
        from release_manifest import UI_LAYER_NOTE
        from ui_matte import check_tier

        old = self.download(40, ("tonemapped", "ui"))
        self.old_version([old])
        doc = read(self.old)
        save(self.old, {**doc, "limitations": [*doc["limitations"], UI_LAYER_NOTE + "an older version's numbers"],
                        "channels": {"tonemapped": "R8G8B8A8_UNORM(37)", "ui": "R8G8B8A8_UNORM(37)"}})
        self.download(41, ("tonemapped", "ui", "ui_layer"))
        meta = read(self.work / "download" / f"{JOB[:8]}-41" / "frame.json")
        flat = np.zeros((8, 16, 4), np.uint8)
        meta["qc"]["ui_layer"] = {"16x8": check_tier(flat, flat, flat)}
        save(self.work / "download" / f"{JOB[:8]}-41" / "frame.json", meta)
        for frame in (40, 41):
            self.convert(frame)
        doc = self.compact(self.root / "frames" / f"{JOB[:8]}-41")
        self.assertEqual(doc["channels"]["ui_layer"], "R8G8B8A8_UNORM(37)")
        self.assertEqual(doc["ui_layer"]["frames"], 1)
        notes = [x for x in doc["limitations"] if x.startswith(UI_LAYER_NOTE)]
        self.assertEqual(len(notes), 1)
        self.assertIn("本版有界面层的 1 帧（1 档）", notes[0])
        self.assertEqual(doc["limitations"][0], "synthetic")

    def test_a_version_published_before_fitted_was_recorded_takes_new_frames(self):
        # a version published with #84: its frames' qc carries what the layer recorded then, without fitted (that layer
        # never fitted); frames added now carry it. The old counts stay, the new frame's fitted is added
        from release_manifest import UI_LAYER_NOTE
        from ui_matte import check_tier
        flat = np.zeros((8, 16, 4), np.uint8)
        row = {**check_tier(flat, flat, flat), "translucent": 64, "translucent_within": 64}
        old = self.download(40, ("tonemapped", "ui", "ui_layer"))
        old["qc"]["ui_layer"] = {"16x8": {**row, "white_clipped": 16, "from_ui": 8}}
        self.old_version([old])
        self.download(41, ("tonemapped", "ui", "ui_layer"))
        meta = read(self.work / "download" / f"{JOB[:8]}-41" / "frame.json")
        meta["qc"]["ui_layer"] = {"16x8": {**row, "white_clipped": 0, "from_ui": 4, "fitted": 4}}
        save(self.work / "download" / f"{JOB[:8]}-41" / "frame.json", meta)
        for frame in (40, 41):
            self.convert(frame)
        doc = self.compact(self.root / "frames" / f"{JOB[:8]}-41")
        counts = doc["ui_layer"]["measured"]["counts"]
        self.assertEqual((counts["recorded_translucent"], counts["white_clipped"], counts["from_ui"], counts["fitted"]),
                         (128, 16, 12, 4))
        (note,) = [x for x in doc["limitations"] if x.startswith(UI_LAYER_NOTE)]
        self.assertIn("有记录的档（2/2）最后是半透明的像素共 128 个，其中白底三个通道均达到 255 的 16 个（12.500%）", note)
        self.assertIn("中途被夹）的像素 4 个，是半透明像素数的 3.125%；单帧单档最高：帧 41，16x8，拟合 4 个、半透明 64 个（6.250%）",
                      note)

    def test_a_previous_frame_cannot_be_appended_without_its_frame(self):
        self.old_version([self.download(39)])
        self.download(40)
        meta = read(self.work / "download" / f"{JOB[:8]}-40" / "frame.json")
        save(self.work / "download" / f"{JOB[:8]}-40" / "frame.json", {**meta, "previous_of": 41})
        for frame in (39, 40):
            self.convert(frame)
        with self.assertRaisesRegex(ValueError, f"{JOB[:8]}-40: not a pair with the frame right before or after it"):
            self.compact(self.root / "frames" / f"{JOB[:8]}-40")
        # frames 11 apart do not make a pair even when both point at each other; 40/41 do
        import shutil
        for frame, refs in ((40, {"previous_of": 51}), (51, {"previous": 40}), (41, {"previous": 40})):
            if frame != 40:
                self.download(frame)
            meta = read(self.work / "download" / f"{JOB[:8]}-{frame}" / "frame.json")
            save(self.work / "download" / f"{JOB[:8]}-{frame}" / "frame.json", {**meta, **refs})
            shutil.rmtree(self.root / "frames" / f"{JOB[:8]}-{frame}", ignore_errors=True)
            self.convert(frame)
        with self.assertRaisesRegex(ValueError, f"{JOB[:8]}-40, {JOB[:8]}-51: not a pair"):
            self.compact(*(self.root / "frames" / f"{JOB[:8]}-{n}" for n in (40, 51)))
        meta = read(self.work / "download" / f"{JOB[:8]}-40" / "frame.json")
        save(self.work / "download" / f"{JOB[:8]}-40" / "frame.json", {**meta, "previous_of": 41})
        shutil.rmtree(self.root / "frames" / f"{JOB[:8]}-40")
        self.convert(40)
        doc = self.compact(*(self.root / "frames" / f"{JOB[:8]}-{n}" for n in (40, 41)))
        self.assertEqual(doc["previous_frames"]["pairs"], 1)

    def test_every_file_points_at_its_compact_copy_in_the_archive(self):
        entries = [self.download(40), self.download(41)]
        self.old_version(entries)
        for frame in (40, 41):
            self.convert(frame)
        doc, old = self.compact(), read(self.old)
        self.assertEqual({k: v for k, v in doc.items() if k not in ("frames", "size_bytes", "compact")},
                         {k: v for k, v in old.items() if k not in ("frames", "size_bytes")}, "top-level fields kept")
        self.assertEqual(doc["compact"]["raw_size_bytes"], old["size_bytes"])
        total = 0
        for before, after in zip(entries, doc["frames"]):
            self.assertEqual({k: v for k, v in after.items() if k != "tiers"}, {k: v for k, v in before.items() if k != "tiers"})
            for tier, members in before["tiers"].items():
                for channel, raw in members.items():
                    item = after["tiers"][tier][channel]
                    self.assertEqual(item["path"], f"archive:frames/{JOB[:8]}-{before['frame']}/{tier}/{channel}.png")
                    body = (self.root / item["path"].removeprefix("archive:")).read_bytes()
                    self.assertEqual((item["bytes"], item["sha256"]), (len(body), hashlib.sha256(body).hexdigest()))
                    self.assertEqual((item["size"], item["row_order"]), (raw["size"], "top_first"))
                    self.assertEqual((item["raw"]["sha256"], item["raw"]["bytes"], item["raw"]["path"]),
                                     (raw["sha256"], raw["bytes"], raw["path"]))
                    self.assertTrue(item["format"].startswith("PNG") and item["meaning"])
                    total += len(body)
                    sc_ch = item.get("alpha_sidecar_channel")
                    if sc_ch:
                        sc_item = after["tiers"][tier][sc_ch]
                        sc_body = (self.root / sc_item["path"].removeprefix("archive:")).read_bytes()
                        self.assertEqual((sc_item["bytes"], sc_item["sha256"]),
                                         (len(sc_body), hashlib.sha256(sc_body).hexdigest()))
                        total += len(sc_body)
        self.assertEqual(doc["size_bytes"], total)

    def test_a_frame_not_converted_or_from_other_raw_files_stops_it(self):
        entries = [self.download(40), self.download(41)]
        self.old_version(entries)
        self.convert(40)
        with self.assertRaisesRegex(ValueError, f"{JOB[:8]}-41: not converted"):
            self.compact()
        self.convert(41)
        entries[1]["tiers"]["16x8"]["albedo"]["sha256"] = "0" * 64
        self.old_version(entries)
        with self.assertRaisesRegex(ValueError, f"{JOB[:8]}-41: converted from other raw files .*\\(16x8/albedo\\)"):
            self.compact()
        self.assertFalse(self.out.exists())

    def test_added_frames_come_from_their_frame_json(self):
        self.old_version([self.download(40)])
        self.download(42)
        for frame in (40, 42):
            self.convert(frame)
        doc = self.compact(self.root / "frames" / f"{JOB[:8]}-42")
        added = doc["frames"][1]
        self.assertEqual({k: v for k, v in added.items() if k != "tiers"},
                         {"job": JOB, "frame": 42, "scene": "meadow", "qc": {"keep": True, "reasons": []}})
        self.assertEqual((doc["jobs"], doc["scene_frame_counts"]), ([JOB], {"meadow": 2}))
        self.assertEqual(doc["compact"]["raw_size_bytes"], 2 * read(self.old)["size_bytes"], "added frames' raw counted too")
        self.assertEqual(added["tiers"]["8x4"]["tonemapped"]["path"], f"archive:frames/{JOB[:8]}-42/8x4/tonemapped.png")
        with self.assertRaisesRegex(ValueError, f"two frames would be named {JOB[:8]}-40"):
            self.compact(self.root / "frames" / f"{JOB[:8]}-40")

    def test_frames_can_be_added_to_a_compact_version(self):
        self.old_version([self.download(40), self.download(41)])
        self.download(42)
        for frame in (40, 41, 42):
            self.convert(frame)
        first = self.compact()
        save(self.old, first)
        doc = self.compact(self.root / "frames" / f"{JOB[:8]}-42")
        self.assertEqual(doc["frames"][:2], first["frames"], "the compact version's frames unchanged")
        self.assertEqual([f["frame"] for f in doc["frames"]], [40, 41, 42])
        self.assertEqual(doc["compact"]["raw_size_bytes"], first["compact"]["raw_size_bytes"] * 3 // 2)

    @unittest.skipIf(export_compact.OpenEXR is None, export_compact.NO_OPENEXR)
    def test_exr_channels_keep_their_extension(self):
        self.old_version([self.download(40, ("tonemapped", "depth"))])
        self.convert(40)
        depth = self.compact()["frames"][0]["tiers"]["16x8"]["depth"]
        self.assertEqual((depth["path"], depth["format"]), (f"archive:frames/{JOB[:8]}-40/16x8/depth.exr", "OpenEXR ZIP, Y float32"))

    def test_result_reuses_the_old_index_for_previews_and_release_qc(self):
        self.old_version([self.download(40), self.download(41)])
        self.download(42)
        for frame in (40, 41, 42):
            self.convert(frame)
        save(self.old.parent / "previews.json", {"dataset": "ds", "version": "v1", "files": [],
                                                 "frames": [{"job": JOB, "frame": f, "key": f"{JOB[:8]}-{f}"} for f in (40, 41)]})
        save(self.old.parent / "release-qc.json", {"frames": [], "kept": 2})
        doc = self.compact(self.root / "frames" / f"{JOB[:8]}-42")
        template = self.work / "template.json"
        save(template, {"result_id": "ds-v1-compact", "title": "ds", "labels": {"game_id": "example.game"},
                        "dataset": {"name": "ds", "version": "v1"}, "limitations": ["synthetic"]})
        hgamey = self.work / "hgamey"
        (hgamey / "harness-ops/node").mkdir(parents=True)
        (hgamey / "harness-ops/node/node_results.py").touch()
        args = SimpleNamespace(template=template, manifest=self.out, publish_job=NEW_INDEX, previews_job=OLD_INDEX,
                               previews_dir=self.old.parent, hgamey=hgamey, out=self.work / "result.json")
        with patch.dict(sys.modules, {"node_results": SimpleNamespace(manifest=lambda value: value)}), \
                patch.object(sys, "path", list(sys.path)):
            result(args)
            registered = read(args.out)
            self.assertEqual({s["name"]: (s["job_id"], s["path"]) for s in registered["sources"]},
                             {"dataset-manifest": (NEW_INDEX, "dataset-manifest.json"),
                              "previews": (OLD_INDEX, "previews.json"), "release-qc": (OLD_INDEX, "release-qc.json")})
            self.assertEqual((registered["dataset"]["frames"], registered["dataset"]["size_bytes"]), (3, doc["size_bytes"]))
            args.previews_job = None
            with self.assertRaisesRegex(ValueError, "different datasets or frames"):
                result(args)

    def test_center_publish_resolves_hg_jobs_dir(self):
        import os
        from release import center_publish
        jobs_dir = self.work / "_jobs"
        job_out = jobs_dir / JOB / "out"
        base = job_out / "megacity"
        seg = base / "flight_1"
        seg.mkdir(parents=True)
        save(base / "report.json", {
            "package": "com.unity.megacity.metro", "height_tiers": [16],
            "channels": ["tone"], "pass_signature": "main", "samples": 4,
            "source_size": [32, 16], "frames": [{"frame": 42}],
        })
        name = "f0000000042_replay_t_a1_32x16.raw"
        (seg / name).write_bytes(bytes([40, 80, 120, 255]) * (32 * 16))
        save(seg / "replay.json", {"frame": 42, "files": [name], "fence_ok": True})
        template = self.work / "center_tpl.json"
        save(template, {
            "result_id": "center-test", "title": "center",
            "labels": {"game_id": "com.unity.megacity.metro"},
            "dataset": {"name": "center-ds", "version": "20261214"},
            "limitations": ["synthetic"],
        })
        out_dir = self.work / "center_out"
        with patch.dict(os.environ, {"HG_JOBS_DIR": str(jobs_dir)}):
            center_publish(SimpleNamespace(
                template=template, job=[JOB], scene="flight",
                render_description=None, workers=1, exclude=None, dedupe=None,
                whole_format="jpeg", legacy_previews=True, out_dir=out_dir,
            ))
        manifest = read(out_dir / "dataset-manifest.json")
        self.assertEqual(manifest["jobs"], [JOB])
        self.assertEqual(manifest["frames"][0]["job"], JOB)
        self.assertTrue(manifest["frames"][0]["tiers"]["32x16"]["tonemapped"]["path"].startswith(f"job:{JOB}:"))
        previews = read(out_dir / "previews.json")
        self.assertEqual(len(previews["frames"]), 1)
        self.assertTrue(all((out_dir / p).is_file() for p in previews["files"]))

    def test_center_publish_cli_omits_original_png_by_default(self):
        import os
        import subprocess
        jobs_dir = self.work / "_jobs_cli"
        job_out = jobs_dir / JOB / "out"
        base = job_out / "megacity"
        seg = base / "flight_1"
        seg.mkdir(parents=True)
        save(base / "report.json", {
            "package": "com.unity.megacity.metro", "height_tiers": [16],
            "channels": ["tone"], "pass_signature": "main", "samples": 4,
            "source_size": [32, 16], "frames": [{"frame": 42}],
        })
        name = "f0000000042_replay_t_a1_32x16.raw"
        (seg / name).write_bytes(bytes([40, 80, 120, 255]) * (32 * 16))
        save(seg / "replay.json", {"frame": 42, "files": [name], "fence_ok": True})
        template = self.work / "center_cli_tpl.json"
        save(template, {
            "result_id": "center-cli-test", "title": "center cli",
            "labels": {"game_id": "com.unity.megacity.metro"},
            "dataset": {"name": "center-cli-ds", "version": "20261216"},
            "limitations": ["synthetic"],
        })
        release_py = str(Path(__file__).resolve().parent / "release.py")
        env = {**os.environ, "HG_JOBS_DIR": str(jobs_dir)}

        # 1) Default center-publish omits full-resolution .original.png (only .jpg + .detail.png)
        out_default = self.work / "cli_default"
        subprocess.run(
            [sys.executable, release_py, "center-publish", "--template", str(template),
             "--job", JOB, "--scene", "flight", "--workers", "1", "--out-dir", str(out_default)],
            check=True, env=env, capture_output=True, text=True,
        )
        pv_default = read(out_default / "previews.json")
        self.assertEqual(pv_default["full"]["format"], "jpeg")
        self.assertFalse(any(p.endswith(".original.png") for p in pv_default["files"]), pv_default["files"])
        self.assertEqual(
            sorted(Path(p).name for p in pv_default["files"]),
            ["32x16.tonemapped.detail.png", "32x16.tonemapped.jpg"],
        )
        self.assertFalse((out_default / f"frames/{JOB[:8]}-42/32x16.tonemapped.original.png").exists())

        # 2) Passing --legacy-previews remains accepted for backwards compatibility
        out_legacy = self.work / "cli_legacy"
        subprocess.run(
            [sys.executable, release_py, "center-publish", "--template", str(template),
             "--job", JOB, "--scene", "flight", "--workers", "1", "--legacy-previews",
             "--out-dir", str(out_legacy)],
            check=True, env=env, capture_output=True, text=True,
        )
        pv_legacy = read(out_legacy / "previews.json")
        self.assertFalse(any(p.endswith(".original.png") for p in pv_legacy["files"]))

        # 3) Explicit --include-original opts back into .original.png
        out_orig = self.work / "cli_with_original"
        subprocess.run(
            [sys.executable, release_py, "center-publish", "--template", str(template),
             "--job", JOB, "--scene", "flight", "--workers", "1", "--include-original",
             "--out-dir", str(out_orig)],
            check=True, env=env, capture_output=True, text=True,
        )
        pv_orig = read(out_orig / "previews.json")
        self.assertTrue(any(p.endswith(".original.png") for p in pv_orig["files"]), pv_orig["files"])
        self.assertTrue((out_orig / f"frames/{JOB[:8]}-42/32x16.tonemapped.original.png").is_file())

        # 4) Passing both --legacy-previews and --include-original is rejected cleanly
        out_both = self.work / "cli_both"
        both = subprocess.run(
            [sys.executable, release_py, "center-publish", "--template", str(template),
             "--job", JOB, "--scene", "flight", "--legacy-previews", "--include-original",
             "--out-dir", str(out_both)],
            env=env, capture_output=True, text=True,
        )
        self.assertEqual(both.returncode, 2, both.stderr)
        self.assertFalse(out_both.exists())

    def test_burst_beauty_qc_rejects_non_first_native_history(self):
        from release_manifest import beauty_qc
        replay = {
            "frame": 42,
            "fence_ok": True,
            "passes": {"gbuffer": [{"w": 32, "h": 16}]},
            "reads": [{"light": [{"reads": [{"kind": "native", "w": 32, "h": 16}]}]}],
        }
        with patch("release_manifest.beauty.qc_frame", side_effect=lambda *args, **kw: (True, {"reasons": []}, {})):
            mid_burst = beauty_qc("job:x:f42.replay.json", replay, {}, [16], burst=True, segment_first=False)
            seg_first = beauty_qc("job:x:f42.replay.json", replay, {}, [16], burst=True, segment_first=True)
        self.assertFalse(mid_burst["keep"])
        self.assertIn("native_history", mid_burst["reasons"])
        self.assertTrue(seg_first["keep"])
        self.assertEqual(seg_first["reasons"], [])

    def test_compact_manifest_syncs_camera_meta_and_render_depth_convention(self):
        """P0 #3: compact_manifest must propagate camera_meta, update top-level render.depth_convention to
        reverse_z, and strip stale STANDARD_Z_LIMITATION when frames were converted from standard_z_gles."""
        from release import compact_manifest
        root = self.work / "archive_revz"
        fname = f"{JOB[:8]}-40"
        fdir = root / "frames" / fname
        tdir = fdir / "16x8"
        tdir.mkdir(parents=True)
        dbytes = b"EXR_DEPTH_REVZ"
        (tdir / "depth.exr").write_bytes(dbytes)
        dsha = hashlib.sha256(dbytes).hexdigest()
        raw_sha = "e" * 64
        frame_meta = {
            "job": JOB,
            "frame": 40,
            "scene": "chinju",
            "depth_convention": "reverse_z",
            "depth_converted_from": "standard_z_gles",
            "camera_proj": [1.0] * 16,
            "camera_vp": [2.0] * 16,
            "camera_zbuffer_params": [-1.0, 2.0, -0.01, 0.02],
            "camera_meta": {"reverse_z": True, "source": "gles"},
            "tiers": {
                "16x8": {
                    "depth": {
                        "file": "16x8/depth.exr",
                        "size": [16, 8],
                        "format": "OpenEXR ZIP, Y float32",
                        "meaning": "reverse-Z",
                        "row_order": "top_first",
                        "depth_convention": "reverse_z",
                        "depth_converted_from": "standard_z_gles",
                        "bytes": len(dbytes),
                        "sha256": dsha,
                        "raw": {"format": "D24_UNORM_S8_UINT(129)", "bytes": 512, "sha256": raw_sha, "row_order": "top_first"},
                    }
                }
            },
        }
        save(fdir / "frame.json", frame_meta)
        old_m = self.work / "old_stdz.json"
        save(
            old_m,
            {
                "dataset": "hm71",
                "version": "v1",
                "render": {"depth_convention": "standard_z_gles"},
                "limitations": [
                    "深度通道采用 OpenGL ES Standard-Z 约定（depth_convention=standard_z_gles）：0.0 为近平面。",
                    "保留这条说明",
                ],
                "frames": [
                    {
                        "job": JOB,
                        "frame": 40,
                        "scene": "chinju",
                        "camera_meta": {"reverse_z": False, "source": "gles"},
                        "tiers": {
                            "16x8": {
                                "depth": {"sha256": raw_sha, "bytes": 512, "format": "D24_UNORM_S8_UINT(129)"}
                            }
                        },
                    }
                ],
            },
        )
        out_m = self.work / "new_revz.json"
        compact_manifest(SimpleNamespace(old=old_m, root=root, add_frames=[], out=out_m))
        doc = read(out_m)
        self.assertEqual(doc["render"]["depth_convention"], "reverse_z")
        self.assertEqual(doc["render"]["depth_converted_from"], "standard_z_gles")
        self.assertEqual(doc["limitations"], ["保留这条说明"])
        self.assertTrue(doc["frames"][0]["camera_meta"]["reverse_z"])
        self.assertEqual(doc["frames"][0]["depth_convention"], "reverse_z")

    def test_cli_entrypoints_import_cleanly_in_fresh_subprocess(self):
        import subprocess
        dataset_dir = Path(__file__).resolve().parent
        repo_root = dataset_dir.parent
        for script in ("release.py", "read_frame.py"):
            for cwd, arg in ((dataset_dir, script), (repo_root, str(dataset_dir / script))):
                done = subprocess.run(
                    [sys.executable, arg, "--help"],
                    cwd=cwd, capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(
                    done.returncode, 0,
                    f"{script} --help failed (cwd={cwd}): {done.stderr}",
                )


if __name__ == "__main__":
    unittest.main()
