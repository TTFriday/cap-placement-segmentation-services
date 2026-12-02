#!/usr/bin/env python3
"""COCO val2017 follow-up in the cap-placement study: one immutable run directory per model.

Use prepare_coco.py first. No downloads. GPU phases require --cuda-ready only
AFTER checking the Leaf queue's completion and actual processes. Run sessions
1 through 5 as separate invocations, serially (including across models).
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import platform
from statistics import mean
import struct
import sys
import tempfile
import time
import uuid

sys.dont_write_bytecode = True
import evaluate_budgets as ev
import prepare_coco as prep

HERE = Path(__file__).resolve().parent
LEAF_SRC = HERE
MODELS = ("coco-v1", "coco-v2")
CAPS = (10, 20, 30, 50, 100)
SCORE_GRID = (.001, .005, .01, .02, .03, .05, .075, .1, .15, .2, .3, .4, .5, .65, .8, .9, .95)
AP_GATE_PP, PREFIX_GATE_PP = 1.0, .05
SMOKE_N, WARMUP_N, SESSIONS = 8, 50, 5
LONG_EDGE, SEED, THREADS = 640, 43, 4
ARMS = ("ref", "early", "late", "score", "prefix_check")
TIMED = ARMS[:4]
GPU_PHASES = ("smoke", "cal-infer", "locked-infer", "timing")
PHASES = ("freeze", "smoke", "cal-infer", "select", "locked-infer", "locked-eval", "timing", "timing-report")
STAGES = ("decode_ms", "resize_transfer_ms", "forward_ms", "restore_ms", "encode_serialize_ms")
OFFICIAL_V2_PREFIX = "73cbd019"  # Same torchvision URL hash check as budget_runtime.


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    prep.local_stat(path)
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read(path):
    prep.local_stat(path)
    return json.loads(path.read_bytes())


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def publish(path, value):
    """Immutable JSON; caller holds the per-run lock."""
    if os.path.lexists(path):
        require(read(path) == value, f"Refusing to overwrite different artifact: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        try:
            temp.write(json_bytes(value))
            temp.flush()
            os.fsync(temp.fileno())
            temp.close()
            os.replace(temp.name, path)
        finally:
            if os.path.exists(temp.name):
                os.unlink(temp.name)


@contextmanager
def run_lock(out):
    # An OS lock is released even if a process crashes. Never unlink its inode.
    with (out / ".runner.lock").open("a+b") as lock:
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def versions():
    return {"python": sys.version, "platform": platform.platform(), **{
        name: metadata.version(name)
        for name in ("torch", "torchvision", "numpy", "Pillow", "scipy", "pycocotools")}}


def code_identity():
    files = [Path(__file__).resolve(), HERE / "budget_runtime.py", HERE / "runtime_coco.py",
             HERE / "resource_guard.py", HERE / "prepare_coco.py",
             HERE / "evaluate_budgets.py", HERE / "run_leaf_budgets.py",
             *(LEAF_SRC / name for name in ("jrtip_pilot.py", "mva_pilot.py", "mva_model.py"))]
    return {str(p): sha(p) for p in files}


def policy_protocol():
    return {"caps": list(CAPS), "ap_gate_pp": AP_GATE_PP, "prefix_gate_pp": PREFIX_GATE_PP,
            "fallback_diagnostic_cap": 20, "prefix_check_preferred_cap": 30,
            "threshold_grid": list(SCORE_GRID), "threshold_tie_break": "lowest_threshold",
            "score_comparison": "greater_or_equal_float32", "smoke_n": SMOKE_N,
            "batch_size": 1, "long_edge": LONG_EDGE, "precision": "FP32", "threads": THREADS,
            "seed": SEED, "timing_sessions": SESSIONS, "warmup_n_per_arm": WARMUP_N,
            "timing_orders": [session_order(i) for i in range(1, SESSIONS + 1)],
            "probe_band_ratio": [.85, 1.15]}


def freeze(args, out):
    prepared = args.prepared.resolve(strict=True)
    require(prepared.name == prep.OUTPUT_DIR, "Use the prepared/ directory from prepare_coco.py")
    require(not (out.is_relative_to(prepared.parent) or prepared.parent.is_relative_to(out)),
            "Run output and COCO source root must be separate, non-overlapping directories")
    import runtime_coco as rt
    weight = rt.weights_path(args.model, args.weights_v2).absolute()
    weight_sha = sha(weight)
    require(weight_sha == rt.jp.COCO_V1_SHA256 if args.model == "coco-v1"
            else weight_sha.startswith(OFFICIAL_V2_PREFIX), "Not the expected official checkpoint")
    manifest_path = prepared / prep.MANIFEST_NAME
    # Reuse the preparer's archive, canonical partition, inventory, CRC and JPEG
    # header validation. Pin SHA-256 of the actual extracted inputs as well.
    val_zip, ann_zip = prepared.parent / prep.VAL_ZIP, prepared.parent / prep.ANN_ZIP
    for path in (val_zip, ann_zip):
        prep.check_archive_size(path, prep.local_stat(path).st_size)
    with prep.staged_archive(val_zip) as (vz, vh), prep.staged_archive(ann_zip) as (az, ah):
        prep.verify_snapshot(prepared, prep.index_archive(vz, images=True),
                             prep.index_archive(az, images=False), {prep.VAL_ZIP: vh, prep.ANN_ZIP: ah})
        source = read(manifest_path)
        calibration, locked, timing = (source[k] for k in ("calibration_ids", "locked_ids", "timing_ids"))
        require((len(calibration), len(locked), len(timing)) ==
                (prep.CAL_COUNT, prep.IMAGE_COUNT - prep.CAL_COUNT, prep.TIMING_COUNT), "Unexpected COCO split sizes")
        data = {"prepared": str(prepared), "prepare_manifest_sha256": sha(manifest_path),
                "archives": source["archives"], "split_seed": source["seed"],
                "split_algorithm": source["split_algorithm"], "calibration_ids": calibration,
                "locked_ids": locked, "timing_ids": timing,
                "annotation_path": source["annotation_path"],
                "annotation_sha256": sha(prepared / source["annotation_path"]),
                "images": [{**item, "sha256": sha(prepared / item["path"])} for item in source["val_images"]]}
    publish(out / "manifest.json", {"schema": "computing-coco-budgets-v1", "model": args.model,
            "model_scope": "frozen torchvision Mask R-CNN R50-FPN; v1/v2 same-family replication",
            "weights": {"path": str(weight), "sha256": weight_sha}, "data": data,
            "protocol": policy_protocol(), "versions": versions(), "code_sha256": code_identity()})


class Frozen:
    def __init__(self, out):
        self.out = out
        path = out / "manifest.json"
        self.manifest = read(path)
        self.sha = sha(path)
        self.data = self.manifest["data"]
        self.root = Path(self.data["prepared"])
        self.by_id = {r["id"]: r for r in self.data["images"]}
        require(self.manifest["schema"] == "computing-coco-budgets-v1" and
                self.manifest["protocol"] == policy_protocol() and
                self.manifest["versions"] == versions() and
                self.manifest["code_sha256"] == code_identity(), "Protocol, software or code changed after freeze")
        require(sha(self.root / prep.MANIFEST_NAME) == self.data["prepare_manifest_sha256"],
                "Prepared manifest changed after freeze")

    def blob(self, iid):
        image = self.by_id[iid]
        path = self.root / image["path"]
        prep.local_stat(path)
        blob = path.read_bytes()
        require(digest(blob) == image["sha256"], f"Frozen input changed: {path}")
        return blob

    def annotation(self):
        path = self.root / self.data["annotation_path"]
        require(sha(path) == self.data["annotation_sha256"], "Frozen annotations changed")
        return path


def arm_spec(name, policy=None):
    if name == "ref":
        return {"mode": "ref"}
    if name == "score":
        return {"mode": "score", "threshold": policy["score_match"]["threshold"]}
    return {"mode": "early" if name == "prefix_check" else name,
            "cap": policy["prefix_check_cap"] if name == "prefix_check" else policy["comparison_cap"]}


def session_order(slot):
    if slot == 5:
        return list(reversed(TIMED))
    i = slot - 1
    return list(TIMED[i:] + TIMED[:i])


def scan_stream(path, ids, *, recover_tail=False):
    """Validate an exact ordered prefix; recover only an unterminated last line."""
    prep.local_stat(path)
    with path.open("r+b" if recover_tail else "rb") as stream:
        n = 0
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                return n
            if not line.endswith(b"\n") and recover_tail:
                stream.truncate(offset)
                return n
            row = json.loads(line)
            require(line.endswith(b"\n") and n < len(ids) and type(row["image_id"]) is int
                    and row["image_id"] == ids[n], f"Invalid ID/order or trailing record in {path}:{n+1}")
            n += 1


class Stream:
    """Resumable quality stream; only a bound, hashed, complete stream is consumable."""
    def __init__(self, out, name, ids, identity):
        self.path = out / f"{name}.jsonl"
        self.meta = out / f"{name}.run.json"
        self.done = out / f"{name}.done.json"
        self.ids = ids
        self.identity = {**identity, "ids_sha256": digest(json_bytes(ids))}

    def completed_sha(self):
        require(read(self.meta) == self.identity, f"Run identity differs: {self.meta}")
        seal = read(self.done)
        actual = sha(self.path)
        require(seal == {"identity": self.identity, "rows": len(self.ids), "sha256": actual},
                f"Completion record or data changed: {self.path}")
        return actual

    def rows(self):
        self.completed_sha()
        rows = list(ev.read_jsonl(self.path))
        require([row["image_id"] for row in rows] == self.ids, f"Completed stream IDs differ: {self.path}")
        return rows

    def append(self, request):
        if self.done.exists():
            self.completed_sha()
            return
        require(self.meta.exists() or not os.path.lexists(self.path), f"Unbound stream: {self.path}")
        publish(self.meta, self.identity)
        n = scan_stream(self.path, self.ids, recover_tail=True) if self.path.exists() else 0
        with self.path.open("ab") as target:
            for count, iid in enumerate(self.ids[n:], n + 1):
                row = request(iid)
                require(row["image_id"] == iid, "Runtime returned the wrong image ID")
                target.write(json_bytes(row))
                if count % 50 == 0:
                    target.flush()
                    os.fsync(target.fileno())
                    print(f"{self.path.name}: {count}/{len(self.ids)}", flush=True)
            target.flush()
            os.fsync(target.fileno())
        publish(self.done, {"identity": self.identity, "rows": len(self.ids), "sha256": sha(self.path)})


def f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def workload(rows, cap):
    def one(group):
        if not group:
            return {"images": 0}
        return {"images": len(group), "mean_candidates": mean(r["candidates"] for r in group),
                "mean_masked": mean(r["masked"] for r in group),
                "mean_delivered": mean(len(r["instances"]) if "instances" in r else r["delivered"] for r in group),
                "binding_fraction_at_k": mean(r["candidates"] > cap for r in group),
                "mask_reduction_fraction": mean(r["masked"] < r["candidates"] for r in group)}
    strata = {top: [] for top in CAPS}
    for row in rows:
        strata[next(k for k in CAPS if row["candidates"] <= k)].append(row)
    return {**one(rows), "binding_k": cap, "density_by_candidate_upper_bound": {
        str(k): one(group) for k, group in strata.items()}}


def validate_delivery(row, spec, *, full):
    n, masked, cap, delivered = (row[k] for k in ("candidates", "masked", "cap", "delivered"))
    want_cap = spec.get("cap", 100)
    mode = spec["mode"]
    require(all(type(x) is int for x in (n, masked, cap, delivered)) and 0 <= n <= 100 and
            cap == want_cap and 0 <= masked <= n and delivered == min(masked, cap) and
            0 <= row["count"] <= delivered, "Invalid runtime delivery or admission counts")
    if mode != "score":
        require(masked == (min(n, cap) if mode == "early" else n), "Wrong mask work for runtime arm")
    service = row["service_ms"]
    parts = [row[k] for k in STAGES]
    require(service > 0 and all(math.isfinite(v) and v >= 0 for v in [service, *parts]) and
            math.isclose(sum(parts), service, abs_tol=1e-6), "Request stage clocks do not sum to service time")
    if full:
        instances = row["instances"]
        scores = [x["score"] for x in instances]
        threshold = f32(spec.get("threshold", SCORE_GRID[0]))
        require(len(scores) == delivered and sorted(scores, reverse=True) == scores and
                all(threshold <= score <= 1 for score in scores), "Invalid score order, threshold or delivery count")
        require([x["candidate_id"] for x in instances] == list(range(delivered)), "Missing ordered candidate ranks")


def select_policy(annotation, ids, rows):
    for row in rows:
        validate_delivery(row, arm_spec("ref"), full=True)
    baseline = ev.aggregate_coco(annotation, rows, ids)
    require(baseline["AP"] is not None, "Undefined calibration mask AP")
    ladder = {}
    for k in CAPS:
        prefixed = ev.offline_prefix(rows, k)
        metrics = baseline if k == 100 else ev.aggregate_coco(annotation, prefixed, ids)
        loss = baseline["AP"] - metrics["AP"]
        ladder[str(k)] = {"metrics": metrics, "loss_pp": loss, "within_gate": loss <= AP_GATE_PP + 1e-10,
                          "evidence": "direct_reference" if k == 100 else "offline_prefix_estimate",
                          "work": workload(prefixed, k)}
    chosen = next(k for k in CAPS if ladder[str(k)]["within_gate"])
    main = 20 if chosen == 100 else chosen
    target = sum(min(r["candidates"], main) for r in rows)
    counts = {t: sum(i["score"] >= f32(t) for r in rows for i in r["instances"]) for t in SCORE_GRID}
    threshold = min(SCORE_GRID, key=lambda t: (abs(counts[t] - target), t))
    return {"selected_cap": chosen, "comparison_cap": main, "non_reference_qualifies": chosen < 100,
            "comparison_is_nonqualifying_diagnostic": chosen == 100,
            "prefix_check_cap": 20 if main == 30 else 30, "calibration_ladder": ladder,
            "score_match": {"threshold": threshold, "target_mean_masked": target / len(rows),
                            "matched_mean_masked": counts[threshold] / len(rows),
                            "delta_mean_masked": (counts[threshold] - target) / len(rows),
                            "grid": [{"threshold": t, "mean_masked": counts[t] / len(rows)} for t in SCORE_GRID]}}


def nvidia_state(rt):
    state = rt.jp.nvidia_snapshot()
    require(state["compute_query_ok"], "Cannot verify GPU compute process state")
    return state


def foreign_contexts(state, allowed):
    desktop = {"dwm.exe", "explorer.exe", "chrome.exe", "msedge.exe", "firefox.exe", "qoder.exe", "code.exe"}
    return [p for p in state["other_compute_processes"] if not (
        os.name == "nt" and p["pid"] in allowed and Path(p["name"]).name.casefold() in desktop)]


class Engine:
    def __init__(self, frozen, args):
        require(args.cuda_ready, "GPU phase requires --cuda-ready after verifying earlier tasks have exited")
        require(not os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1", "External TF32 override conflicts with FP32")
        import runtime_coco as rt
        self.rt, self.frozen = rt, frozen
        self.allowed = set(args.allow_desktop_pid)
        initial = self.assert_idle()
        m = frozen.manifest
        require(sha(Path(m["weights"]["path"])) == m["weights"]["sha256"], "Frozen checkpoint changed")
        self.device = rt.torch.device("cuda:0")
        rt.jp.seed_backend(SEED, self.device)
        props = rt.torch.cuda.get_device_properties(self.device)
        # nvidia_snapshot's stable telemetry columns begin index, UUID, name, driver.
        # Keep only those fields here, not changing clocks or memory utilization.
        inventory = [line.split(",")[:4] for line in initial["telemetry"].get("stdout", "").splitlines() if line.strip()]
        require(initial["telemetry"].get("returncode") == 0 and inventory and all(len(r) == 4 for r in inventory),
                "Cannot pin physical GPU/driver identity")
        self.backend = {"device": str(self.device), "gpu_name": props.name, "gpu_memory": props.total_memory,
                        "gpu_uuid": str(getattr(props, "uuid", "unavailable")), "gpu_inventory": inventory,
                        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
                        "threads": rt.torch.get_num_threads(), "interop_threads": rt.torch.get_num_interop_threads(),
                        "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                        "cuda_runtime": rt.torch.version.cuda, "cudnn_version": rt.torch.backends.cudnn.version()}
        self.model, _ = rt.build_model(m["model"], self.device, alternative=m["weights"]["path"],
                                        expected_sha256=m["weights"]["sha256"])
        require((rt.BASE_CAP, rt.MIN_SCORE, rt.COUNT_SCORE, rt.MASK_THRESHOLD) == (100, SCORE_GRID[0], .5, .5),
                "Unexpected runtime reference/threshold contract")

    def assert_idle(self):
        from resource_guard import check_compute_idle
        checked = check_compute_idle()
        state = nvidia_state(self.rt)
        state["reviewed_desktop_guard"] = checked
        return state

    def arm(self, spec):
        return self.rt.service_arm(self.model, self.rt.Arm(**spec))

    def request(self, hook, spec, iid, blob, *, full):
        image = self.frozen.by_id[iid]
        result, timing = self.rt.measure_request(self.model, hook, iid, blob, self.device,
                                                 (image["height"], image["width"]), leaf=False,
                                                 long_edge=LONG_EDGE)
        if full:
            # Runtime delivers all admitted masks (including empty RLEs) in order.
            # Static arms and a sorted inclusive score prefix retain these ranks;
            # this is NOT an original proposal ID or a change to the timed payload.
            for rank, instance in enumerate(result["instances"]):
                instance["candidate_id"] = rank
                require(instance["segmentation"]["size"] == [image["height"], image["width"]],
                        "Mask does not have full original resolution")
        row = result if full else timing
        validate_delivery(row, spec, full=full)
        return row


def smoke(frozen, args):
    path = frozen.out / "smoke.json"
    if path.exists():
        checked_smoke(frozen)
        return
    engine = Engine(frozen, args)
    ids = frozen.data["calibration_ids"][:SMOKE_N]
    blobs = {iid: frozen.blob(iid) for iid in ids}
    rows = {}
    diagnostic = {"comparison_cap": 20}
    for name in TIMED[:3]:
        spec = arm_spec(name, diagnostic)
        with engine.arm(spec) as hook:
            rows[name] = [engine.request(hook, spec, iid, blobs[iid], full=True) for iid in ids]
    late = ev.compare_prefix(rows["ref"], rows["late"], 20)
    early = ev.compare_prefix(rows["late"], rows["early"], 20)
    require(late["outputs_identical"] and structural_match(late) and structural_match(early),
            "Smoke failed late-prefix or early/late structural output contract")
    publish(path, {"manifest_sha256": frozen.sha, "backend": engine.backend, "ids": ids,
                   "binding_requests": sum(r["candidates"] > 20 for r in rows["ref"]),
                   "diagnostic_only": True, "late_vs_ref_prefix": late, "early_vs_late": early})


def checked_smoke(frozen):
    path = frozen.out / "smoke.json"
    check = read(path)
    require(check["manifest_sha256"] == frozen.sha and check["ids"] == frozen.data["calibration_ids"][:SMOKE_N]
            and check["late_vs_ref_prefix"]["outputs_identical"] and structural_match(check["late_vs_ref_prefix"])
            and structural_match(check["early_vs_late"]), "Missing or invalid matching smoke; run smoke first")
    return check["backend"], sha(path)


def quality_stream(frozen, name, *, policy=None, policy_sha=None):
    backend, smoke_sha = checked_smoke(frozen)
    cal = name == "calibration_ref"
    spec = arm_spec("ref" if cal else name, policy)
    return Stream(frozen.out, name if cal else f"locked_{name}",
                  frozen.data["calibration_ids" if cal else "locked_ids"],
                  {"manifest_sha256": frozen.sha, "backend": backend, "smoke_sha256": smoke_sha,
                   "policy_sha256": policy_sha, "arm": spec})


def select(frozen):
    path = frozen.out / "policy.json"
    if path.exists():
        checked_policy(frozen)
        return
    source = quality_stream(frozen, "calibration_ref")
    rows = source.rows()
    picked = select_policy(frozen.annotation(), source.ids, rows)
    publish(path, {**picked, "manifest_sha256": frozen.sha, "calibration_ref_sha256": source.completed_sha(),
                   "role": "calibration_only", "annotation_sha256": frozen.data["annotation_sha256"]})


def checked_policy(frozen):
    path = frozen.out / "policy.json"
    policy = read(path)
    chosen, k = policy["selected_cap"], policy["comparison_cap"]
    require(policy["manifest_sha256"] == frozen.sha and policy["role"] == "calibration_only" and
            policy["annotation_sha256"] == frozen.data["annotation_sha256"] and
            policy["calibration_ref_sha256"] == quality_stream(frozen, "calibration_ref").completed_sha() and
            chosen in CAPS and k == (20 if chosen == 100 else chosen) and
            policy["non_reference_qualifies"] == (chosen != 100) and
            policy["comparison_is_nonqualifying_diagnostic"] == (chosen == 100) and
            policy["prefix_check_cap"] == (20 if k == 30 else 30) and
            policy["score_match"]["threshold"] in SCORE_GRID, "Invalid or unbound calibration policy")
    return policy, sha(path)


def infer(frozen, args):
    if args.phase == "cal-infer":
        streams = [quality_stream(frozen, "calibration_ref")]
    else:
        policy, policy_sha = checked_policy(frozen)
        streams = [quality_stream(frozen, name, policy=policy, policy_sha=policy_sha)
                   for name in ([args.arm] if args.arm else ARMS)]
    engine = None
    for stream in streams:
        if stream.done.exists():
            stream.completed_sha()
            continue
        if engine is None:
            engine = Engine(frozen, args)
        require(engine.backend == stream.identity["backend"], "Inference GPU/backend differs from smoke")
        engine.assert_idle()
        spec = stream.identity["arm"]
        with engine.arm(spec) as hook:
            stream.append(lambda iid: engine.request(hook, spec, iid, frozen.blob(iid), full=True))


def structural_match(compare):
    return (compare["image_id_order_matches"] and not compare["missing_image_ids"] and not compare["extra_image_ids"]
            and not any(compare[key] for key in ("frames_with_length_mismatch", "frames_with_count_mismatch",
                "reference_count_field_mismatches", "direct_count_field_mismatches", "frames_with_cap_mismatch",
                "frames_with_candidates_mismatch", "candidate_id_mismatches", "category_mismatches",
                "score_mismatches", "box_mismatches", "mask_size_mismatches")))


def deltas(a, b):
    return {key: a[key] - b[key] if a[key] is not None and b[key] is not None else None for key in ev.AP_KEYS}


def locked_quality(frozen):
    policy, policy_sha = checked_policy(frozen)
    ids = frozen.data["locked_ids"]
    streams = {name: quality_stream(frozen, name, policy=policy, policy_sha=policy_sha) for name in ARMS}
    input_sha = {name: stream.completed_sha() for name, stream in streams.items()}
    identity = {"manifest_sha256": frozen.sha, "policy_sha256": policy_sha, "input_sha256": input_sha}
    dest = frozen.out / "locked_evaluation.json"
    if dest.exists():
        existing = read(dest)
        require(existing["identity"] == identity, "Locked evaluation identity differs")
        require(existing["timing_contract_passed"], "Locked output contract failed; see locked_evaluation.json")
        return
    annotation = frozen.annotation()
    ref = streams["ref"].rows()
    k, check_k = policy["comparison_cap"], policy["prefix_check_cap"]
    quality, comparisons = {}, {}
    early = None
    ref_ap = ev.aggregate_coco(annotation, ref, ids)
    for name in ARMS:
        rows = ref if name == "ref" else streams[name].rows()
        spec = streams[name].identity["arm"]
        for row in rows:
            validate_delivery(row, spec, full=True)
        metrics = ref_ap if name == "ref" else ev.aggregate_coco(annotation, rows, ids)
        quality[name] = {"arm": spec, "evidence": "direct_inference", "metrics": metrics,
                         "delta_vs_ref_pp": deltas(metrics, ref_ap),
                         "work": workload(rows, check_k if name == "prefix_check" else k)}
        if name in ("early", "late", "prefix_check"):
            comparisons[name + "_vs_ref_prefix"] = ev.compare_prefix(ref, rows, check_k if name == "prefix_check" else k)
        if name == "early":
            early = rows
        elif name == "late":
            comparisons["early_vs_late"] = ev.compare_prefix(rows, early, k)
            comparisons["early_vs_late"]["serialized_payload_mismatch_images"] = sum(
                a["mask_sha256"] != b["mask_sha256"] for a, b in zip(rows, early))
            early = None
        elif name == "score":
            threshold = f32(spec["threshold"])
            keys = ("candidate_id", "score", "category_id", "box_xyxy")
            mismatches = 0
            for r, s in zip(ref, rows):
                expected = [i for i in r["instances"] if i["score"] >= threshold]
                mismatches += (r["candidates"] != s["candidates"] or s["masked"] != len(expected)
                               or any(a[key] != b[key] for a, b in zip(expected, s["instances"]) for key in keys))
            comparisons["score_admission_mismatch_images"] = mismatches
    ladder = {}
    for cap in CAPS:
        prefixed = ev.offline_prefix(ref, cap)
        ap = ref_ap if cap == 100 else ev.aggregate_coco(annotation, prefixed, ids)
        entry = {"metrics": ap, "delta_vs_ref_pp": deltas(ap, ref_ap), "work": workload(prefixed, cap),
                 "evidence": "direct_reference" if cap == 100 else "offline_prefix_estimate"}
        for name, arm_cap in (("early", k), ("prefix_check", check_k)):
            if cap == arm_cap:
                diff = deltas(ap, quality[name]["metrics"])
                applied = comparisons[name + "_vs_ref_prefix"]
                entry.update(direct_check_arm=name, offline_minus_direct_pp=diff,
                             prefix_ap_gate_passed=structural_match(applied) and diff["AP"] is not None
                             and abs(diff["AP"]) <= PREFIX_GATE_PP + 1e-10)
        ladder[str(cap)] = entry
    late_cmp, pair = comparisons["late_vs_ref_prefix"], comparisons["early_vs_late"]
    gate = (late_cmp["outputs_identical"] and structural_match(late_cmp) and structural_match(pair)
            and not comparisons["score_admission_mismatch_images"])
    publish(dest, {"identity": identity, "timing_contract_passed": gate, "quality": quality,
                   "selection": {key: policy[key] for key in ("selected_cap", "comparison_cap",
                                 "comparison_is_nonqualifying_diagnostic", "non_reference_qualifies", "prefix_check_cap")},
                   "comparisons": comparisons, "offline_ladder": ladder, "offline_gate_pp": PREFIX_GATE_PP,
                   "locked_score_minus_early_mean_masked": quality["score"]["work"]["mean_masked"] -
                                                          quality["early"]["work"]["mean_masked"],
                   "early_minus_late_pp": deltas(quality["early"]["metrics"], quality["late"]["metrics"]),
                   "quality_uncertainty": "Point estimates only; paired image-bootstrap AP not computed."})
    require(gate, "Locked output contract failed; see locked_evaluation.json before attempting timing")


def percentile(values, q):
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo = int(pos)
    return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (pos - lo)


def timing_summary(rows, k):
    service = [r["service_ms"] for r in rows]
    return {"mean_ms": mean(service), "session_p95_ms": percentile(service, .95),
            "stage_mean_ms": {key: mean(r[key] for r in rows) for key in STAGES}, "work": workload(rows, k)}


def timing_inputs(frozen):
    policy, policy_sha = checked_policy(frozen)
    evaluation = frozen.out / "locked_evaluation.json"
    quality = read(evaluation)
    require(quality["identity"]["manifest_sha256"] == frozen.sha and
            quality["identity"]["policy_sha256"] == policy_sha and quality["timing_contract_passed"],
            "A matching locked evaluation with a passing delivery contract is required")
    return policy, quality, {"manifest_sha256": frozen.sha, "policy_sha256": policy_sha,
                             "locked_evaluation_sha256": sha(evaluation)}


def view_key(r):
    return r["mask_sha256"], r["serialized_bytes"], r["delivered"], r["count"], r["candidates"]


def timing(frozen, args):
    policy, quality, identity = timing_inputs(frozen)
    slot = args.session
    dest = frozen.out / f"timing_session{slot}.json"
    if dest.exists():
        require(read(dest)["identity"] == identity, "Completed timing identity differs")
        return
    engine = Engine(frozen, args)
    require(engine.backend == checked_smoke(frozen)[0], "Timing GPU/backend differs from smoke")
    from run_leaf_budgets import probe  # Same small deterministic GEMM control, outside request clock.

    ids = frozen.data["timing_ids"]
    blobs = {iid: frozen.blob(iid) for iid in ids}
    order = session_order(slot)
    attempt = frozen.out / f"timing_session{slot}_attempt_{uuid.uuid4().hex}"
    attempt.mkdir()
    start = {"identity": identity, "slot": slot, "backend": engine.backend, "pid": os.getpid(),
             "wall_start": time.time(), "arm_order": order, "ids_sha256": digest(json_bytes(ids)),
             "n_frames": len(ids), "allowed_reviewed_desktop_pids": sorted(engine.allowed)}
    publish(attempt / "start.json", start)
    rows, warm, probes, states, flags, raw_sha = {}, {}, {}, {}, [], {}

    def snapshot(when):
        states[when] = engine.assert_idle()
        if states[when]["telemetry"].get("returncode") != 0:
            flags.append(f"GPU telemetry query failed: {when}")

    def save_rows(name, entries):
        path = attempt / f"{name}.jsonl"
        with path.open("xb") as stream:
            stream.writelines(json_bytes(r) for r in entries)
            stream.flush()
            os.fsync(stream.fileno())
        return sha(path)

    try:
        engine.assert_idle()
        snapshot("start")
        probes["start"] = probe(engine.device)
        for name in order:
            snapshot(f"before_{name}")
            probes[f"before_{name}"] = probe(engine.device)
            spec = arm_spec(name, policy)
            with engine.arm(spec) as hook:
                warm[name] = [engine.request(hook, spec, iid, blobs[iid], full=False)["service_ms"]
                              for iid in (ids[i % len(ids)] for i in range(WARMUP_N))]
                # Never append a timing arm across processes or write to disk inside its measured loop.
                rows[name] = []
                for iid in ids:
                    rows[name].append(engine.request(hook, spec, iid, blobs[iid], full=False))
            probes[f"after_{name}"] = probe(engine.device)
            snapshot(f"after_{name}")
            raw_sha[name] = save_rows(name, rows[name])
        probes["end"] = probe(engine.device)
        snapshot("end")
        require(all(math.isfinite(v) and v > 0 for v in probes.values()), "Invalid timing control probe")
        ratios = {name: value / probes["start"] for name, value in probes.items()}
        flags.extend(f"control probe outside ±15% of start: {name}" for name, ratio in ratios.items()
                     if not .85 <= ratio <= 1.15)
        k = policy["comparison_cap"]
        configs = {name: timing_summary(rows[name], k) for name in TIMED}
        early, late = configs["early"]["mean_ms"], configs["late"]["mean_ms"]
        differences = sum(view_key(a) != view_key(b) for a, b in zip(rows["early"], rows["late"]))
        history = {"warmup_ms": warm, "state": states, "probe_ms": probes, "probe_ratio_to_start": ratios}
        observations = attempt / "observations.json"
        publish(observations, history)
        publish(dest, {**start, "wall_end": time.time(), "attempt": attempt.name, "raw_sha256": raw_sha,
                       "observations_sha256": sha(observations), "configurations": configs,
                       "late_minus_early_mean_ms": late - early,
                       "early_saving_vs_late_percent": 100 * (late - early) / late,
                       "early_late_payload_mismatch_images": differences,
                       "exact_same_output_observed": differences == 0 and quality["comparisons"]["early_vs_late"]["serialized_payload_mismatch_images"] == 0,
                       "comparison_contract": "same retained candidate ranks; mask differences and directly measured quality reported",
                       "locked_payload_mismatch_images": quality["comparisons"]["early_vs_late"]["serialized_payload_mismatch_images"],
                       "comparison_is_nonqualifying_diagnostic": policy["comparison_is_nonqualifying_diagnostic"],
                       "flags": flags, "interference_flag": bool(flags)})
    except (Exception, KeyboardInterrupt) as exc:
        publish(attempt / "failure.json", {"type": type(exc).__name__, "message": str(exc),
                                          "wall_end": time.time(), "finished_arm_sha256": raw_sha,
                                          "warmup_ms": warm, "state": states, "probe_ms": probes, "flags": flags})
        for name, entries in rows.items():
            if entries and name not in raw_sha:
                save_rows(f"{name}_partial", entries)
        raise


def timing_report(frozen):
    _, _, identity = timing_inputs(frozen)
    sessions = []
    ids = frozen.data["timing_ids"]
    ids_sha = digest(json_bytes(ids))
    for slot in range(1, SESSIONS + 1):
        record = read(frozen.out / f"timing_session{slot}.json")
        require(record["identity"] == identity and record["slot"] == slot and record["ids_sha256"] == ids_sha
                and record["n_frames"] == len(ids) and record["arm_order"] == session_order(slot),
                "Mismatched timing session")
        attempt = frozen.out / record["attempt"]
        require(sha(attempt / "observations.json") == record["observations_sha256"] and all(
                sha(attempt / f"{arm}.jsonl") == record["raw_sha256"][arm] and
                scan_stream(attempt / f"{arm}.jsonl", ids) == len(ids) for arm in TIMED), "Timing raw data changed")
        sessions.append(record)
    by_time = sorted(sessions, key=lambda r: r["wall_start"])
    require(len({r["pid"] for r in sessions}) == SESSIONS and
            all(a["wall_end"] <= b["wall_start"] for a, b in zip(by_time, by_time[1:])),
            "Timing sessions overlap or were not run in separate processes")

    def summarize(group):
        result = {"slots": [r["slot"] for r in group]}
        if group:
            for key in ("late_minus_early_mean_ms", "early_saving_vs_late_percent"):
                values = [r[key] for r in group]
                result[key] = {"mean_across_sessions": mean(values), "range": [min(values), max(values)]}
        return result

    completed = {r["attempt"] for r in sessions}
    failures = []
    for path in sorted(frozen.out.glob("timing_session*_attempt_*")):
        if path.name not in completed:
            failure = path / "failure.json"
            failures.append({"attempt": path.name, "status": read(failure) if failure.exists() else "interrupted or incomplete"})
    publish(frozen.out / "timing_report.json", {"identity": identity, "sessions": sessions, "other_attempts": failures,
            "all_completed_sessions": summarize(sessions),
            "unflagged_completed_sessions": summarize([r for r in sessions if not r["interference_flag"]]),
            "session_output_identity": dict(Counter("same_bytes" if not r["early_late_payload_mismatch_images"]
                                                     else "different_bytes" for r in sessions)),
            "scope": "Serial batch-one from cached compressed bytes through serialized full-resolution masks; no disk/network/queue/concurrency in request clock."})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("--out", required=True, type=Path, help="dedicated directory for one model")
    parser.add_argument("--prepared", type=Path, help="freeze only: prepare_coco.py's prepared directory")
    parser.add_argument("--model", choices=MODELS, help="freeze only")
    parser.add_argument("--weights-v2", type=Path, help="freeze only: locally staged official v2 .pth")
    parser.add_argument("--cuda-ready", action="store_true", help="GPU phase only: earlier jobs verified exited")
    parser.add_argument("--allow-desktop-pid", action="append", type=int, default=[],
                        help="GPU phase only: reviewed WDDM desktop context PID; never allowlist training/inference")
    parser.add_argument("--arm", choices=ARMS, help="locked-infer only; default runs all arms serially")
    parser.add_argument("--session", type=int, choices=range(1, SESSIONS + 1), help="timing only; one slot per invocation")
    args = parser.parse_args(argv)
    if args.phase == "freeze":
        if not args.prepared or not args.model or (args.model == "coco-v2") != bool(args.weights_v2):
            parser.error("freeze needs --prepared and --model, and --weights-v2 for coco-v2 only")
    elif args.prepared or args.model or args.weights_v2:
        parser.error("--prepared, --model and --weights-v2 are freeze-only")
    if (args.phase == "timing") != (args.session is not None) or (args.arm and args.phase != "locked-infer"):
        parser.error("timing requires --session; --arm is only for locked-infer")
    if args.phase in GPU_PHASES:
        if not args.cuda_ready or any(pid <= 0 for pid in args.allow_desktop_pid):
            parser.error("GPU phases require --cuda-ready and any reviewed desktop PIDs must be positive")
    elif args.cuda_ready or args.allow_desktop_pid:
        parser.error("GPU flags are only for smoke, cal-infer, locked-infer and timing")
    try:
        out = args.out.resolve()
        if args.phase == "freeze":
            source = args.prepared.resolve(strict=True).parent
            require(not (out.is_relative_to(source) or source.is_relative_to(out)),
                    "Run output and COCO source root must be separate")
            if out.exists():
                require((out / "manifest.json").is_file() or all(p.name == ".runner.lock" for p in out.iterdir()),
                        "Freeze requires an empty or existing runner directory")
            else:
                out.mkdir(parents=True)
        else:
            require((out / "manifest.json").is_file(), "Run freeze first")
        if (out / "manifest.json").is_file():
            require(read(out / "manifest.json").get("schema") == "computing-coco-budgets-v1", "Not a runner manifest")
        with run_lock(out):
            if args.phase == "freeze":
                freeze(args, out)
            else:
                frozen = Frozen(out)
                actions = {"smoke": lambda: smoke(frozen, args), "cal-infer": lambda: infer(frozen, args),
                           "select": lambda: select(frozen), "locked-infer": lambda: infer(frozen, args),
                           "locked-eval": lambda: locked_quality(frozen), "timing": lambda: timing(frozen, args),
                           "timing-report": lambda: timing_report(frozen)}
                actions[args.phase]()
        print(f"{args.phase}: complete ({out})", flush=True)
    except (ValueError, OSError, RuntimeError, KeyError, prep.PrepError) as exc:
        parser.exit(1, f"run_coco_budgets: {exc}\n")


if __name__ == "__main__":
    main()
