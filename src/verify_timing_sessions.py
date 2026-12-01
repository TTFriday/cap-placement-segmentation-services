"""Independent re-verification of the leaf timing sessions that already exist.

The queue's own ``report`` phase re-checks everything, but only at the end of the
run.  This module repeats the same seals on whatever has landed so far, with its
own hashing and its own re-derivation of the per-session summaries, so a silently
truncated raw stream, a reused process, an overlapping window or a rewritten
manifest is caught while the queue is still running.

Read-only: it never writes into an experiment directory.

    python src/verify_timing_sessions.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

from resource_guard import DESKTOP_NAMES

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "cap_placement" / "experiment_leaf_timing_v3"
FAMILIES = {"bridge": ("ref", "early20", "late20"),
            "strategy": ("ref", "early20", "late20", "score", "early16", "dynamic")}
NAME = re.compile(r"^([a-z0-9]+)_(cpu|cuda)_(strategy|bridge)_session([1-5])\.json$")
STAGES = ("decode_ms", "resize_transfer_ms", "forward_ms", "restore_ms", "encode_serialize_ms")


def sha256(path: Path) -> str:
    """Same chunked digest the runners record, reimplemented to stay independent."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(rows: list[dict]) -> dict:
    times = [row["service_ms"] for row in rows]
    return {"requests": len(rows), "mean_ms": float(np.mean(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "mean_candidates": float(np.mean([row["candidates"] for row in rows])),
            "mean_masked": float(np.mean([row["masked"] for row in rows])),
            "mean_delivered": float(np.mean([row["delivered"] for row in rows])),
            "binding_fraction": float(np.mean([row["candidates"] > row["cap"] for row in rows])),
            "stage_mean_ms": {stage: float(np.mean([row[stage] for row in rows])) for stage in STAGES}}


def check_session(path: Path, manifest_sha: str) -> tuple[list[str], dict]:
    faults: list[str] = []
    record = json.loads(path.read_text(encoding="utf-8"))
    match = NAME.match(path.name)
    model, device, family, slot = match.group(1), match.group(2), match.group(3), int(match.group(4))
    identity = record["identity"]
    if (identity["model"], identity["device"], identity["family"], identity["slot"]) != (model, device, family, slot):
        faults.append("identity differs from file name")
    if identity["manifest_sha256"] != manifest_sha:
        faults.append("manifest sha differs from manifest.json")
    attempt = OUT / record["attempt"]
    if not attempt.is_dir():
        return faults + ["attempt directory missing"], {}
    start = json.loads((attempt / "start.json").read_text(encoding="utf-8"))
    if start["identity"] != identity or start["ids"] != record["ids"]:
        faults.append("raw start marker differs from session record")
    arms = FAMILIES[family]
    if sorted(record["order"]) != sorted(arms) or sorted(start["order"]) != sorted(arms):
        faults.append("arm set does not match the family protocol")
    for arm in arms:
        stream = attempt / f"{arm}.jsonl"
        if not stream.is_file():
            faults.append(f"{arm}: raw stream missing")
            continue
        if sha256(stream) != record["raw_sha256"][arm]:
            faults.append(f"{arm}: raw stream hash changed")
            continue
        rows = [json.loads(line) for line in stream.read_text(encoding="utf-8").splitlines() if line]
        if [row["image_id"] for row in rows] != record["ids"]:
            faults.append(f"{arm}: request stream differs from the frozen ids")
        elif summarize(rows) != record["configurations"][arm]:
            faults.append(f"{arm}: recorded summary does not rederive from raw requests")
    ratios = [float(value) for value in record["probe_ratios"].values()]
    if len(ratios) != 2 * len(arms) + 2:  # before and after every arm, plus start and end
        faults.append("probe count does not match the arm count")
    if record["frames"] != len(record["ids"]):
        faults.append("frame count differs from the id list")
    # The machine-state record is the instrument that works on this host: it lists every
    # GPU context seen before and after every arm, so a peer compute process cannot hide.
    seen = {context["name"] for snapshot in record["desktop_contexts"].values()
            for context in snapshot["contexts"]}
    peers = sorted(name for name in seen if name not in DESKTOP_NAMES)
    if peers:
        faults.append(f"non-desktop GPU context recorded mid-session: {peers}")
    facts = {"slot": slot, "pid": start["pid"], "start": float(start["start_epoch"]),
             "end": float(record["end_epoch"]), "flagged": bool(record["interference_flag"]),
             "ratio_min": min(ratios), "ratio_max": max(ratios), "contexts": len(seen),
             "saving": float(record["early_saving_vs_late_percent"]),
             "arms": {arm: float(row["mean_ms"]) for arm, row in record["configurations"].items()}}
    facts["early20"] = facts["arms"]["early20"]
    facts["late20"] = facts["arms"]["late20"]
    facts["ref"] = facts["arms"]["ref"]
    return faults, facts


def main() -> int:
    if not OUT.is_dir():
        print(f"no timing directory at {OUT}")
        return 1
    manifest_sha = sha256(OUT / "manifest.json")
    sessions = sorted((path for path in OUT.glob("*.json") if NAME.match(path.name)),
                      key=lambda path: (NAME.match(path.name).groups()[:3],
                                        int(NAME.match(path.name).group(4))))
    if not sessions:
        print("no session artefacts yet")
        return 1
    groups: dict[tuple[str, str, str], list[dict]] = {}
    bad = 0
    for path in sessions:
        faults, facts = check_session(path, manifest_sha)
        match = NAME.match(path.name)
        key = (match.group(1), match.group(2), match.group(3))
        groups.setdefault(key, []).append(facts)
        bad += bool(faults)
        print(f"{'FAIL' if faults else 'ok  '} {path.name}  pid {facts.get('pid')}  "
              f"ref {facts.get('ref'):.2f} early {facts.get('early20'):.2f} late {facts.get('late20'):.2f} ms  "
              f"saving {facts.get('saving'):.2f}%  probe {facts.get('ratio_min'):.3f}-{facts.get('ratio_max'):.3f}  "
              f"{'flagged' if facts.get('flagged') else 'clean'}")
        for fault in faults:
            print(f"      - {fault}")
    print()
    for key, rows in groups.items():
        rows = sorted(rows, key=lambda row: row["start"])
        pids = {row["pid"] for row in rows}
        overlap = any(next_row["start"] < row["end"] for row, next_row in zip(rows, rows[1:]))
        clean = [row for row in rows if not row["flagged"]]
        print(f"{' '.join(key)}: {len(rows)} session(s), {len(pids)} distinct pid(s), "
              f"{'OVERLAP' if overlap else 'sequential'}, "
              f"{len(clean)} of {len(rows)} probe-clean")
        if overlap or len(pids) != len(rows):
            bad += 1
        for arm in sorted({arm for row in rows for arm in row["arms"]}):
            values = [row["arms"][arm] for row in rows if arm in row["arms"]]
            if len(values) > 1:
                spread = 100 * float(np.std(values, ddof=1) / np.mean(values))
                print(f"      {arm:8s} mean {np.mean(values):8.2f} ms  session CV {spread:5.2f}%")
            elif values:
                print(f"      {arm:8s} mean {values[0]:8.2f} ms  (one session)")
    print(f"\n{len(sessions)} session file(s) checked, {bad} problem group(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
