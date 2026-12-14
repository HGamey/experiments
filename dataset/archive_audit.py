#!/usr/bin/env python3
"""Read-only audit of a node's dataset archive and jobs directory disk usage.

Inspects ``HG_DATASET_ARCHIVE``, ``HG_DATA_ROOT``, and ``HG_JOBS_DIR`` without
modifying any files. Reports:
- filesystem capacity and hardlink / inode deduplication across archive subtrees;
- per-dataset deduplicated / exclusive archive bytes across registered results;
- archive directories and files not referenced by any registered dataset;
- disk usage breakdown of ``HG_JOBS_DIR`` by reference category.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import stat
import sys
from collections import Counter, defaultdict
from pathlib import Path

JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")
JOB_REF_RE = re.compile(r"job:([0-9a-f]{12}):")


def _gib(n: int) -> float:
    return round(n / (1024 ** 3), 3)


def _open_ro(path: Path) -> sqlite3.Connection | None:
    if not path.is_file():
        return None
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)


def _walk_files(root: Path):
    """Yield (rel_posix_path, stat_result) for regular files under root without following symlinks."""
    stack = [root]
    root_str = str(root)
    prefix_len = len(root_str.rstrip("/")) + 1
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    mode = st.st_mode
                    if stat.S_ISDIR(mode):
                        stack.append(Path(entry.path))
                    elif stat.S_ISREG(mode):
                        rel = entry.path[prefix_len:].replace(os.sep, "/")
                        yield rel, st
        except OSError:
            continue


def _load_registered_datasets(data_root: Path, jobs_dir: Path):
    db_path = data_root / "_results" / "index.sqlite3"
    conn = _open_ro(db_path)
    if conn is None:
        return {}, set(), set(), set(), []
    conn.row_factory = sqlite3.Row
    try:
        sup_map = defaultdict(list)
        for row in conn.execute("SELECT result_id, superseded_id FROM supersessions"):
            sup_map[row["superseded_id"]].append(row["result_id"])
        rows = conn.execute("SELECT result_id, job_id, manifest FROM results ORDER BY sequence DESC").fetchall()
    finally:
        conn.close()

    datasets = {}
    all_result_ids = set()
    result_job_refs = defaultdict(set)  # job_id -> set of reasons
    errors = []

    for row in rows:
        rid = row["result_id"]
        all_result_ids.add(rid)
        if row["job_id"] and JOB_ID_RE.match(row["job_id"]):
            result_job_refs[row["job_id"]].add(f"result_owner:{rid}")
        raw_manifest = row["manifest"] or "{}"
        for m in JOB_REF_RE.finditer(raw_manifest):
            result_job_refs[m.group(1)].add(f"result_manifest_ref:{rid}")
        try:
            manifest = json.loads(raw_manifest)
        except ValueError as exc:
            errors.append(f"manifest json error for {rid}: {exc}")
            continue
        for src in manifest.get("sources") or []:
            if isinstance(src, dict) and src.get("job_id") and JOB_ID_RE.match(str(src["job_id"])):
                result_job_refs[src["job_id"]].add(f"result_source:{rid}:{src.get('name', '')}")
        if not manifest.get("dataset"):
            continue

        sup_by = sorted(sup_map.get(rid, []))
        dm_src = next(
            (s for s in (manifest.get("sources") or []) if isinstance(s, dict) and s.get("name") == "dataset-manifest"),
            None,
        )
        arch_files = {}
        job_files = {}
        if dm_src and dm_src.get("kind") == "job_output" and dm_src.get("job_id") and dm_src.get("path"):
            dm_path = jobs_dir / dm_src["job_id"] / "out" / dm_src["path"]
            try:
                dm = json.loads(dm_path.read_text(encoding="utf-8"))
                for entry in dm.get("frames") or []:
                    for channels in (entry.get("tiers") or {}).values():
                        for meta in (channels or {}).values():
                            if not isinstance(meta, dict):
                                continue
                            p = meta.get("path") or ""
                            b = int(meta.get("bytes") or 0)
                            if p.startswith("archive:"):
                                arch_files[p[len("archive:"):]] = b
                            elif p.startswith("job:"):
                                m = JOB_REF_RE.match(p)
                                if m:
                                    jid = m.group(1)
                                    rel = p[len(f"job:{jid}:"):]
                                    job_files[(jid, rel)] = b
                                    result_job_refs[jid].add(f"dataset_raw:{rid}")
            except (OSError, ValueError) as exc:
                errors.append(f"dataset-manifest read error for {rid}: {exc}")

        datasets[rid] = {
            "superseded_by": sup_by,
            "archive_files": arch_files,
            "job_files": job_files,
        }

    return datasets, all_result_ids, result_job_refs, errors


def _load_extra_job_refs(data_root: Path):
    """Collect job IDs referenced by gray_layers, research, and requirements (read-only)."""
    refs = defaultdict(set)

    # Gray layers
    gl_db = _open_ro(data_root / "_gray_layers" / "index.sqlite3")
    if gl_db is not None:
        try:
            for row in gl_db.execute("SELECT layer_id, evidence_jobs_json, note FROM gray_layer_versions"):
                lid = row[0]
                for blob in (row[1] or "", row[2] or ""):
                    for jid in re.findall(r"\b[0-9a-f]{12}\b", blob):
                        refs[jid].add(f"gray_layer:{lid}")
        except sqlite3.Error:
            pass
        finally:
            gl_db.close()

    # Requirements
    req_db = _open_ro(data_root / "_requirements" / "index.sqlite3")
    if req_db is not None:
        try:
            for row in req_db.execute("SELECT req_id, evidence_json, rerun_json, fact FROM requirements"):
                rid = row[0]
                for blob in row[1:]:
                    for jid in re.findall(r"\b[0-9a-f]{12}\b", blob or ""):
                        refs[jid].add(f"requirement:{rid}")
            for row in req_db.execute("SELECT req_id, job_id FROM requirement_runs"):
                if row[1] and JOB_ID_RE.match(row[1]):
                    refs[row[1]].add(f"requirement_run:{row[0]}")
        except sqlite3.Error:
            pass
        finally:
            req_db.close()

    # Research
    res_db = _open_ro(data_root / "_research" / "state.sqlite3")
    if res_db is not None:
        try:
            for row in res_db.execute("SELECT kind, id, data, bindings, observations FROM revisions"):
                tag = f"research:{row[0]}:{row[1]}"
                for blob in row[2:]:
                    for jid in re.findall(r"\b[0-9a-f]{12}\b", blob or ""):
                        refs[jid].add(tag)
            for row in res_db.execute("SELECT id, request, receipt FROM operations"):
                tag = f"research_op:{row[0]}"
                for blob in row[1:]:
                    for jid in re.findall(r"\b[0-9a-f]{12}\b", blob or ""):
                        refs[jid].add(tag)
        except sqlite3.Error:
            pass
        finally:
            res_db.close()

    att_dir = data_root / "_research" / "attachments"
    if att_dir.is_dir():
        for rel, st in _walk_files(att_dir):
            for jid in re.findall(r"\b[0-9a-f]{12}\b", rel):
                refs[jid].add(f"research_att:{rel}")
            if st.st_size <= 2 * 1024 * 1024:
                try:
                    raw = (att_dir / rel).read_bytes()
                    if b"\x00" not in raw:
                        txt = raw.decode("utf-8", errors="ignore")
                        for jid in re.findall(r"\b[0-9a-f]{12}\b", txt):
                            refs[jid].add(f"research_att:{rel}")
                except OSError:
                    pass

    return refs


def audit_archive(archive_root: Path, datasets: dict, all_result_ids: set):
    inode_size = {}
    inode_nlink = {}
    inode_paths = defaultdict(list)  # (dev, ino) -> [rel_path, ...]
    top_apparent = defaultdict(int)
    top_files = defaultdict(int)
    top_inodes = defaultdict(set)
    nlink_hist = Counter()

    for rel, st in _walk_files(archive_root):
        key = (st.st_dev, st.st_ino)
        inode_size[key] = st.st_size
        inode_nlink[key] = st.st_nlink
        inode_paths[key].append(rel)
        top = rel.split("/", 1)[0]
        top_apparent[top] += st.st_size
        top_files[top] += 1
        top_inodes[top].add(key)

    for key, nlink in inode_nlink.items():
        bucket = "1" if nlink == 1 else ("2" if nlink == 2 else "3+")
        nlink_hist[bucket] += 1

    total_unique_bytes = sum(inode_size.values())
    total_apparent_bytes = sum(top_apparent.values())

    # Reference sets from registered manifests
    ref_all_paths = set()
    ref_active_paths = set()
    ref_all_frames = set()
    ref_active_frames = set()
    path_to_rids = defaultdict(set)
    path_to_active_rids = defaultdict(set)

    for rid, info in datasets.items():
        is_active = not info["superseded_by"]
        for rel in info["archive_files"]:
            ref_all_paths.add(rel)
            path_to_rids[rel].add(rid)
            parts = rel.split("/")
            if len(parts) >= 2 and parts[0] == "frames":
                ref_all_frames.add(parts[1])
                if is_active:
                    ref_active_frames.add(parts[1])
            if is_active:
                ref_active_paths.add(rel)
                path_to_active_rids[rel].add(rid)

    # Map archive paths to inodes
    path_to_inode = {}
    for key, paths in inode_paths.items():
        for p in paths:
            path_to_inode[p] = key

    ref_all_inodes = {path_to_inode[p] for p in ref_all_paths if p in path_to_inode}
    ref_active_inodes = {path_to_inode[p] for p in ref_active_paths if p in path_to_inode}

    # Partition frames/
    frames_inodes = top_inodes.get("frames", set())
    datasets_inodes = top_inodes.get("datasets", set())
    other_top_inodes = set()
    for top, inos in top_inodes.items():
        if top not in ("frames", "datasets"):
            other_top_inodes |= inos

    frames_ref_active_inos = set()
    frames_ref_sup_only_inos = set()
    frames_meta_in_ref_dir_inos = set()
    frames_unref_in_ref_dir_inos = set()
    frames_unref_dir_inos = set()
    unref_frame_dirs = defaultdict(lambda: [0, 0])  # frame_id -> [files, bytes]
    unref_in_ref_samples = []

    for key in frames_inodes:
        fpaths = [p for p in inode_paths[key] if p.startswith("frames/")]
        if any(p in ref_active_paths for p in fpaths):
            frames_ref_active_inos.add(key)
        elif any(p in ref_all_paths for p in fpaths):
            frames_ref_sup_only_inos.add(key)
        else:
            # Check whether this file lives inside a referenced frame dir or an unreferenced frame dir
            parts_list = [p.split("/") for p in fpaths]
            frame_ids = {ps[1] for ps in parts_list if len(ps) >= 3}
            if frame_ids & ref_all_frames:
                if all(ps[-1] in ("frame.json", "README.md") for ps in parts_list):
                    frames_meta_in_ref_dir_inos.add(key)
                else:
                    frames_unref_in_ref_dir_inos.add(key)
                    if len(unref_in_ref_samples) < 20:
                        unref_in_ref_samples.append((fpaths[0], inode_size[key]))
            else:
                frames_unref_dir_inos.add(key)
                fid = next(iter(frame_ids), fpaths[0])
                unref_frame_dirs[fid][0] += 1
                unref_frame_dirs[fid][1] += inode_size[key]

    # Analyze datasets/ subdirectories (legacy hardlink trees)
    ds_subdirs = []
    ds_subdir_inodes = defaultdict(set)
    for key in datasets_inodes:
        for p in inode_paths[key]:
            if p.startswith("datasets/"):
                parts = p.split("/")
                sub = parts[1] if len(parts) >= 2 else "(root)"
                ds_subdir_inodes[sub].add(key)

    inode_ds_subdir_count = Counter()
    for sub, inos in ds_subdir_inodes.items():
        for key in inos:
            inode_ds_subdir_count[key] += 1

    datasets_only_inodes = datasets_inodes - frames_inodes - other_top_inodes
    datasets_shared_with_frames = datasets_inodes & frames_inodes
    datasets_only_external_links = sum(
        1 for key in datasets_only_inodes if inode_nlink[key] > len(inode_paths[key])
    )

    for sub, inos in sorted(ds_subdir_inodes.items(), key=lambda kv: -sum(inode_size[k] for k in kv[1])):
        in_frames = inos & frames_inodes
        not_in_frames = inos - frames_inodes
        exclusive_here = {k for k in not_in_frames if inode_ds_subdir_count[k] == 1}
        in_ref_any = inos & ref_all_inodes
        ds_subdirs.append({
            "subdir": sub,
            "matches_result_id": (sub in all_result_ids) or (f"{sub}-compact" in all_result_ids),
            "exact_result_id": sub in all_result_ids,
            "compact_result_id": f"{sub}-compact" in all_result_ids,
            "files": len(inos),
            "apparent_bytes": sum(inode_size[k] for k in inos),
            "hardlinked_to_frames_files": len(in_frames),
            "hardlinked_to_frames_bytes": sum(inode_size[k] for k in in_frames),
            "not_in_frames_files": len(not_in_frames),
            "not_in_frames_bytes": sum(inode_size[k] for k in not_in_frames),
            "exclusive_not_in_frames_bytes": sum(inode_size[k] for k in exclusive_here),
            "referenced_by_registered_bytes": sum(inode_size[k] for k in in_ref_any),
        })

    # Other top-level entries
    top_summary = []
    for top in sorted(top_inodes):
        inos = top_inodes[top]
        top_summary.append({
            "name": top,
            "files": top_files[top],
            "unique_inodes": len(inos),
            "apparent_bytes": top_apparent[top],
            "unique_bytes": sum(inode_size[k] for k in inos),
        })

    # Also check how many of frames_unref_dir_inos are ALSO hardlinked in datasets/
    unref_dir_also_in_ds = frames_unref_dir_inos & datasets_inodes

    # Per-dataset real deduplicated numbers (using on-disk present files)
    per_dataset = []
    for rid, info in sorted(datasets.items()):
        af = info["archive_files"]
        if not af:
            continue
        present_paths = [p for p in af if p in path_to_inode]
        missing_paths = [p for p in af if p not in path_to_inode]
        pres_inodes = {path_to_inode[p] for p in present_paths}
        excl_all_paths = [p for p in present_paths if len(path_to_rids[p]) == 1]
        excl_act_paths = [
            p for p in present_paths
            if (not info["superseded_by"]) and len(path_to_active_rids[p]) == 1
        ]
        sup_only_paths = [p for p in present_paths if len(path_to_active_rids[p]) == 0]
        per_dataset.append({
            "result_id": rid,
            "superseded": bool(info["superseded_by"]),
            "expected_files": len(af),
            "present_files": len(present_paths),
            "missing_files": len(missing_paths),
            "expected_bytes": sum(af.values()),
            "present_bytes": sum(inode_size[k] for k in pres_inodes),
            "exclusive_all_present_bytes": sum(af[p] for p in excl_all_paths),
            "exclusive_active_present_bytes": sum(af[p] for p in excl_act_paths),
            "superseded_only_present_bytes": sum(af[p] for p in sup_only_paths),
        })

    return {
        "archive_realpath": os.path.realpath(archive_root),
        "total_unique_inodes": len(inode_size),
        "total_unique_bytes": total_unique_bytes,
        "total_apparent_bytes": total_apparent_bytes,
        "nlink_histogram": dict(nlink_hist),
        "top_level": top_summary,
        "frames_breakdown": {
            "total_inodes": len(frames_inodes),
            "total_bytes": sum(inode_size[k] for k in frames_inodes),
            "referenced_active_files": len(frames_ref_active_inos),
            "referenced_active_bytes": sum(inode_size[k] for k in frames_ref_active_inos),
            "referenced_superseded_only_files": len(frames_ref_sup_only_inos),
            "referenced_superseded_only_bytes": sum(inode_size[k] for k in frames_ref_sup_only_inos),
            "metadata_in_referenced_dirs_files": len(frames_meta_in_ref_dir_inos),
            "metadata_in_referenced_dirs_bytes": sum(inode_size[k] for k in frames_meta_in_ref_dir_inos),
            "unreferenced_in_referenced_dirs_files": len(frames_unref_in_ref_dir_inos),
            "unreferenced_in_referenced_dirs_bytes": sum(inode_size[k] for k in frames_unref_in_ref_dir_inos),
            "unreferenced_in_referenced_dirs_samples": unref_in_ref_samples,
            "unreferenced_frame_dirs_count": len(unref_frame_dirs),
            "unreferenced_frame_dirs_files": len(frames_unref_dir_inos),
            "unreferenced_frame_dirs_bytes": sum(inode_size[k] for k in frames_unref_dir_inos),
            "unreferenced_frame_dirs_also_in_datasets_files": len(unref_dir_also_in_ds),
            "unreferenced_frame_dirs_also_in_datasets_bytes": sum(inode_size[k] for k in unref_dir_also_in_ds),
            "unreferenced_frame_dirs_top20": [
                {"frame_id": fid, "files": cnt, "bytes": b}
                for fid, (cnt, b) in sorted(unref_frame_dirs.items(), key=lambda kv: -kv[1][1])[:20]
            ],
        },
        "datasets_dir_breakdown": {
            "total_unique_inodes": len(datasets_inodes),
            "total_unique_bytes": sum(inode_size[k] for k in datasets_inodes),
            "hardlinked_to_frames_inodes": len(datasets_shared_with_frames),
            "hardlinked_to_frames_bytes": sum(inode_size[k] for k in datasets_shared_with_frames),
            "only_in_datasets_not_in_frames_inodes": len(datasets_only_inodes),
            "only_in_datasets_not_in_frames_bytes": sum(inode_size[k] for k in datasets_only_inodes),
            "only_in_datasets_external_links_count": datasets_only_external_links,
            "subdirs": ds_subdirs,
        },
        "per_dataset": per_dataset,
    }


def audit_jobs(jobs_dir: Path, data_root: Path, result_job_refs: dict, extra_job_refs: dict):
    # Check queue state for active jobs
    active_jids = set()
    q_db = _open_ro(data_root / "queue.sqlite3")
    if q_db is not None:
        try:
            for row in q_db.execute("SELECT job_id, state FROM jobs"):
                if row[1] not in ("done", "finished", "failed", "canceled"):
                    active_jids.add(row[0])
        except sqlite3.Error:
            pass
        finally:
            q_db.close()

    cat_totals = defaultdict(lambda: {"jobs": 0, "total_bytes": 0, "out_bytes": 0, "in_bytes": 0, "other_bytes": 0})
    non_job_entries = []
    referenced_jobs_list = []
    total_jobs_bytes = 0
    seen_global = set()

    with os.scandir(jobs_dir) as it:
        entries = list(it)

    for entry in entries:
        name = entry.name
        p = Path(entry.path)
        if not JOB_ID_RE.match(name) or not entry.is_dir(follow_symlinks=False):
            sz = 0
            if entry.is_file(follow_symlinks=False):
                sz = entry.stat(follow_symlinks=False).st_size
            elif entry.is_dir(follow_symlinks=False):
                seen = set()
                for _, st in _walk_files(p):
                    k = (st.st_dev, st.st_ino)
                    if k not in seen:
                        seen.add(k)
                        sz += st.st_size
            non_job_entries.append({"name": name, "bytes": sz})
            total_jobs_bytes += sz
            continue

        out_b = in_b = other_b = 0
        seen = set()
        for rel, st in _walk_files(p):
            k = (st.st_dev, st.st_ino)
            if k in seen:
                continue
            seen.add(k)
            if k not in seen_global:
                seen_global.add(k)
                total_jobs_bytes += st.st_size
            if rel.startswith("out/"):
                out_b += st.st_size
            elif rel.startswith("in/"):
                in_b += st.st_size
            else:
                other_b += st.st_size
        tot_b = out_b + in_b + other_b

        r_refs = result_job_refs.get(name, set())
        e_refs = extra_job_refs.get(name, set())
        if name in active_jids:
            cat = "active_job"
        elif any(x.startswith("dataset_raw:") for x in r_refs):
            cat = "referenced_dataset_raw"
        elif r_refs:
            cat = "referenced_result_other"
        elif e_refs:
            cat = "referenced_research_or_meta"
        else:
            cat = "unreferenced"

        c = cat_totals[cat]
        c["jobs"] += 1
        c["total_bytes"] += tot_b
        c["out_bytes"] += out_b
        c["in_bytes"] += in_b
        c["other_bytes"] += other_b

        if cat != "unreferenced" and tot_b >= 100 * 1024 * 1024:
            label = ""
            bname = ""
            outcome = ""
            try:
                meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
                label = str(meta.get("label") or "")[:80]
                bname = str(meta.get("bin") or "")
                outcome = str(meta.get("outcome") or meta.get("state") or "")
            except (OSError, ValueError):
                pass
            referenced_jobs_list.append({
                "job_id": name,
                "category": cat,
                "total_bytes": tot_b,
                "out_bytes": out_b,
                "in_bytes": in_b,
                "other_bytes": other_b,
                "bin": bname,
                "outcome": outcome,
                "label": label,
                "refs_sample": sorted(r_refs | e_refs)[:5],
            })

    referenced_jobs_list.sort(key=lambda x: -x["total_bytes"])
    non_job_entries.sort(key=lambda x: -x["bytes"])
    return {
        "total_dedup_bytes": total_jobs_bytes,
        "categories": dict(cat_totals),
        "non_job_entries": non_job_entries[:20],
        "top_referenced_jobs": referenced_jobs_list[:35],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read-only center archive and jobs disk audit")
    ap.add_argument("--out", required=True, help="Output directory for audit.json")
    args = ap.parse_args(argv)

    data_root = Path(os.environ["HG_DATA_ROOT"])
    jobs_dir = Path(os.environ["HG_JOBS_DIR"])
    archive_env = os.environ.get("HG_DATASET_ARCHIVE")
    archive_root = Path(archive_env) if archive_env else None

    st_vfs = os.statvfs(data_root)
    fs_info = {
        "total_bytes": st_vfs.f_frsize * st_vfs.f_blocks,
        "free_bytes": st_vfs.f_frsize * st_vfs.f_bfree,
        "avail_bytes": st_vfs.f_frsize * st_vfs.f_bavail,
    }

    datasets, all_result_ids, result_job_refs, manifest_errors = _load_registered_datasets(data_root, jobs_dir)
    extra_job_refs = _load_extra_job_refs(data_root)

    report = {
        "schema": "hgamey/archive-audit@1",
        "fs": fs_info,
        "manifest_errors": manifest_errors,
        "archive": audit_archive(archive_root, datasets, all_result_ids) if archive_root and archive_root.is_dir() else None,
        "jobs": audit_jobs(jobs_dir, data_root, result_job_refs, extra_job_refs),
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Concise stdout summary
    print(f"FS: total={_gib(fs_info['total_bytes'])} GiB, avail={_gib(fs_info['avail_bytes'])} GiB")
    print(f"Manifest errors: {len(manifest_errors)}")
    arch = report["archive"]
    if arch:
        print(f"\n=== ARCHIVE ({arch['archive_realpath']}) ===")
        print(f"Unique inodes: {arch['total_unique_inodes']}, unique={_gib(arch['total_unique_bytes'])} GiB, apparent={_gib(arch['total_apparent_bytes'])} GiB, nlink={arch['nlink_histogram']}")
        for t in arch["top_level"]:
            print(f"  top/{t['name']}: files={t['files']}, unique_inodes={t['unique_inodes']}, unique={_gib(t['unique_bytes'])} GiB, apparent={_gib(t['apparent_bytes'])} GiB")
        fb = arch["frames_breakdown"]
        print(f"frames/: total={_gib(fb['total_bytes'])} GiB | active_ref={_gib(fb['referenced_active_bytes'])} GiB ({fb['referenced_active_files']}) | sup_only={_gib(fb['referenced_superseded_only_bytes'])} GiB ({fb['referenced_superseded_only_files']}) | meta={_gib(fb['metadata_in_referenced_dirs_bytes'])} GiB | unref_in_ref_dirs={_gib(fb['unreferenced_in_referenced_dirs_bytes'])} GiB ({fb['unreferenced_in_referenced_dirs_files']}) | unref_frame_dirs={fb['unreferenced_frame_dirs_count']} dirs / {_gib(fb['unreferenced_frame_dirs_bytes'])} GiB (also_in_datasets={_gib(fb['unreferenced_frame_dirs_also_in_datasets_bytes'])} GiB)")
        db = arch["datasets_dir_breakdown"]
        print(f"datasets/: unique={_gib(db['total_unique_bytes'])} GiB | hardlinked_to_frames={_gib(db['hardlinked_to_frames_bytes'])} GiB ({db['hardlinked_to_frames_inodes']}) | ONLY_in_datasets_not_in_frames={_gib(db['only_in_datasets_not_in_frames_bytes'])} GiB ({db['only_in_datasets_not_in_frames_inodes']}), ext_links={db['only_in_datasets_external_links_count']}")
        for s in db["subdirs"]:
            print(f"  datasets/{s['subdir']:46s} reg={s['exact_result_id']}/{s['compact_result_id']} app={_gib(s['apparent_bytes']):6.2f}GiB in_frames={_gib(s['hardlinked_to_frames_bytes']):6.2f}GiB ONLY_ds={_gib(s['not_in_frames_bytes']):6.2f}GiB excl_ds={_gib(s['exclusive_not_in_frames_bytes']):6.2f}GiB")
    jb = report["jobs"]
    print(f"\n=== JOBS DIR (total_dedup={_gib(jb['total_dedup_bytes'])} GiB) ===")
    for cat, c in sorted(jb["categories"].items(), key=lambda kv: -kv[1]["total_bytes"]):
        print(f"  {cat:30s} jobs={c['jobs']:4d} total={_gib(c['total_bytes']):7.2f} GiB (out={_gib(c['out_bytes']):6.2f}, in={_gib(c['in_bytes']):6.2f}, other={_gib(c['other_bytes']):6.2f})")
    if jb["non_job_entries"]:
        print("  non-job entries:", [(e["name"], _gib(e["bytes"])) for e in jb["non_job_entries"][:10]])
    print("\nTop 20 referenced jobs in _jobs:")
    for j in jb["top_referenced_jobs"][:20]:
        print(f"  {j['job_id']} [{j['category']:27s}] tot={_gib(j['total_bytes']):6.2f}GiB (out={_gib(j['out_bytes']):6.2f}, in={_gib(j['in_bytes']):5.2f}) {j['bin']:12s} {j['label'][:45]} refs={j['refs_sample'][:2]}")


if __name__ == "__main__":
    main()
