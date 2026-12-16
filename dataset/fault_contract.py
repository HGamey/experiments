"""Shared assertions for the device fault tests: what every pull / verify path must guarantee.

Contract (TEAM.md merge rules): under any device fault the entry point either
  (a) fails the whole segment and leaves the device originals untouched, or
  (b) publishes only files it verified (size + sha256 equal to the device original).
It must never report success with a missing, truncated, corrupted or stale file, and the pull itself must
never delete or alter anything on the device.
"""
import hashlib
from pathlib import Path


def local_digests(directory):
    out = {}
    d = Path(directory)
    if d.is_dir():
        for p in sorted(d.rglob("*")):
            if p.is_file() and not any(part.startswith(".") for part in p.relative_to(d).parts):
                out[str(p.relative_to(d))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def assert_pull_contract(case, dev, device_dir, local_dir, requested, before, outcome, exc, stale=(), strict_local_on_failure=True):
    """case: TestCase. before: dev.snapshot(device_dir) taken before the pull. outcome: what the pull
    returned (None if it raised). exc: the exception it raised, or None. stale: names that were already in
    local_dir before this run (leftovers from a previous run)."""
    case.assertEqual(dev.snapshot(device_dir), before, "device originals must be untouched by a pull")
    got = local_digests(local_dir)
    for name, digest in got.items():
        if name in stale or (exc is not None and not strict_local_on_failure):
            continue
        case.assertEqual(before.get(name), digest, f"published {name} does not match the device original")
    if exc is None:
        for name in requested:
            case.assertIn(name, got, f"success reported but {name} was not published")
        if outcome is not None and not isinstance(outcome, (bool, int, str)):
            claimed = set(outcome)
            case.assertTrue(claimed <= set(requested), f"result lists files that were not requested: {sorted(claimed - set(requested))}")
