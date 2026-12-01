"""Independently evaluate completed leaf prediction streams against source labels."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
from PIL import Image
from pycocotools import mask as masks

from evaluate_budgets import aggregate_leaf, compare_prefix, offline_prefix, read_jsonl
from run_leaf_budgets import check_frozen, dump, sha, CAPS, ROLES
from budget_runtime import ROOT

KEYS = ("AP", "AP50", "AP75", "count_MAE")
ARMS = ("ref", "early20", "late20", "score", "early30", "early16", "dynamic")


def stored(out, model, arm, ids):
    path = out / f"{model}_{arm}_quality.jsonl"
    done = json.loads(path.with_suffix(".done.json").read_text(encoding="utf-8"))
    if done["sha256"] != sha(path) or done["n"] != len(ids) or done["diagnostic_only"]:
        raise ValueError(f"Invalid completion evidence for {path.name}")
    if done["manifest_sha256"] != sha(out / "manifest.json") or done["model"] != model or done["arm"] != arm:
        raise ValueError(f"Foreign prediction stream: {path.name}")
    outputs = list(read_jsonl(path))
    if [r["image_id"] for r in outputs] != ids:
        raise ValueError(f"Wrong frame IDs/order: {path.name}")
    return outputs, done


def build_labels(by_id):
    @lru_cache(maxsize=None)
    def cached(key):
        row = by_id[key]
        if row["split_role"] not in ROLES:
            raise PermissionError("Cannot read an evaluation role outside the two development splits")
        path = Path(row["label_path"])
        if path.suffix.lower() == ".npy":
            arr = np.load(path, allow_pickle=False)
        else:
            with Image.open(path) as image:
                arr = np.asarray(image).copy()
        if (arr.shape != (row["height"], row["width"]) or not np.issubdtype(arr.dtype, np.integer)
                or arr.min() < 0 or arr.max() > 31):
            raise ValueError(f"Malformed single-channel label for {key}")
        return tuple(masks.encode(np.asfortranarray(arr == label, dtype=np.uint8))
                     for label in np.unique(arr) if label != 0)
    return lambda row: cached(row["image_id"])


def delta(actual, ref):
    return {key: actual[key] - ref[key] for key in KEYS}


def summarized(rows):
    return {"frames": len(rows), "mean_candidates": float(np.mean([r["candidates"] for r in rows])),
            "mean_masks": float(np.mean([r["masked"] for r in rows])),
            "mean_delivered": float(np.mean([len(r["instances"]) for r in rows])),
            "frac_fewer_masks_than_candidates": float(np.mean([r["masked"] < r["candidates"] for r in rows]))}


def verify(out, model, arms, offline):
    manifest, by_id = check_frozen(out)
    ids = manifest["quality_ids"]
    frames = [by_id[i] for i in ids]
    load_masks = build_labels(by_id)
    ref, done = stored(out, model, "ref", ids)
    reference = aggregate_leaf(ref, frames, load_masks)
    source = ROOT / "jrtip" / "baseline_pilot_v1" / ("dev_001000.json" if model == "leaf1000" else "dev_000500.json")
    history = json.loads(source.read_text(encoding="utf-8"))["scales"]["640"]["equal_domain_macro"]
    d = delta(reference["equal_domain_macro"], history)
    report = {"model": model, "reference_source_sha256": done["sha256"],
              "historical_source_sha256": sha(source), "historical_absolute_difference": d,
              "historical_reproduced_at_1e_7": all(abs(d[k]) <= 1e-7 for k in KEYS),
              "reference": reference, "direct": {}, "offline": {}}
    main = reference["equal_domain_macro"]
    for arm in arms:
        if arm == "ref":
            continue
        rows, done = stored(out, model, arm, ids)
        measured = aggregate_leaf(rows, frames, load_masks)
        record = {"source_sha256": done["sha256"], "metrics": measured,
                  "delta_vs_ref": delta(measured["equal_domain_macro"], main), "work": summarized(rows)}
        if arm.startswith("early") or arm == "late20" or arm == "dynamic":
            cap = int(arm[5:]) if arm.startswith("early") else (20 if arm == "late20" else
                  lambda r: min(100, max(15, r["count"]+10)))
            predicted = list(offline_prefix(ref, cap))
            offline_metrics = aggregate_leaf(predicted, frames, load_masks)
            record["prefix_validation"] = {"offline_minus_direct": delta(offline_metrics["equal_domain_macro"],
                                                                          measured["equal_domain_macro"]),
                                            "delivery_comparison": compare_prefix(ref, rows, cap)}
            record["prefix_validation"]["AP_error_at_most_0_05_pp"] = abs(record["prefix_validation"]["offline_minus_direct"]["AP"]) <= .05
        report["direct"][arm] = record
        print(f"verified {model}/{arm}", flush=True)
    if offline:
        for cap in CAPS:
            predicted = list(offline_prefix(ref, cap))
            metrics = aggregate_leaf(predicted, frames, load_masks)
            report["offline"][str(cap)] = {"metrics": metrics, "delta_vs_ref": delta(metrics["equal_domain_macro"], main),
                                            "work": summarized(predicted)}
    tag = "all" if len(arms) == len(ARMS) and offline else "-".join(arms) + ("_offline" if offline else "")
    dest = out / f"{model}_{tag}_verified.json"
    dump(dest, report)
    print(json.dumps({"report": str(dest), "historical_pass": report["historical_reproduced_at_1e_7"],
                      "reference": main, "historical_difference": d, "verified_arms": list(report["direct"])}), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--model", choices=("leaf1000", "leaf500"), required=True)
    p.add_argument("--arm", choices=ARMS, action="append")
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    verify(a.out, a.model, tuple(dict.fromkeys(a.arm)) if a.arm else ARMS, a.offline)


if __name__ == "__main__":
    main()
