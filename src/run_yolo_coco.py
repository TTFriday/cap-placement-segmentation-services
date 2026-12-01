#!/usr/bin/env python3
"""B2 different-architecture bridge: official YOLO11n-seg on frozen COCO val2017.

Use the isolated venv_yolo interpreter and prepare_coco.py first. No downloads.
Calibration1000 locks a static primary cap (<=1pp mask-AP loss), then locked4000
are evaluated directly. Run five independent serial timing invocations, each
512 IDs with 50 warmups per arm. GPU requires --cuda-ready AND resource_guard.
The all-candidate RLE contract keeps empty native masks: not predictor parity.
Early/late structural equality is NOT full mask or serialized-output equality.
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
MODELS = ("yolo11n-seg",)
SCHEMA = "computing-yolo-coco-budgets-v1"
PACKAGES = ("ultralytics", "ultralytics-thop", "torch", "torchvision", "numpy", "Pillow", "scipy",
            "pycocotools", "opencv-python", "polars", "polars-runtime-32", "matplotlib", "PyYAML",
            "requests", "tqdm", "psutil", "packaging", "python-dateutil", "pyparsing", "cycler",
            "kiwisolver", "contourpy", "fonttools", "six", "urllib3", "certifi", "charset-normalizer",
            "idna", "filelock", "typing_extensions", "sympy", "networkx", "Jinja2", "fsspec",
            "mpmath", "MarkupSafe")
CAPS = (10, 20, 30, 50, 100)
SCORE_GRID = (.001, .005, .01, .02, .03, .05, .075, .1, .15, .2, .3, .4, .5, .65, .8, .9, .95)
AP_GATE_PP, PREFIX_GATE_PP = 1.0, .05
SMOKE_N, WARMUP_N, SESSIONS = 8, 50, 5
LONG_EDGE, SEED, THREADS = 640, 43, 4
ARMS = ("ref", "early", "late", "score", "prefix_check")
TIMED = ARMS[:4]
GPU_PHASES = ("smoke", "cal-infer", "locked-infer", "timing")
PHASES = ("freeze", "smoke", "cal-infer", "select", "locked-infer", "locked-eval", "timing", "timing-report", "cpu-unit")
STAGES = ("decode_ms", "resize_transfer_ms", "forward_ms", "restore_ms", "encode_serialize_ms")
OFFICIAL_WEIGHT_SHA256 = "55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152"
OFFICIAL_WEIGHT_BYTES = 6_182_636
PROCESS_TOKEN = uuid.uuid4().hex  # one token per interpreter, never one per timing slot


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
    expected = (HERE / "venv_yolo" / "Scripts" / "python.exe").resolve()
    require(Path(sys.executable).resolve() == expected, "Use the isolated venv_yolo/Scripts/python.exe")
    packages = {name: metadata.version(name) for name in PACKAGES}
    require(packages["ultralytics"] == "8.3.228" and packages["ultralytics-thop"] == "2.0.18" and
            packages["opencv-python"] == "4.10.0.84" and packages["polars"] == "1.35.2" and
            packages["polars-runtime-32"] == "1.35.2", "Staged YOLO software pins changed")
    return {"python": sys.version, "interpreter": str(expected), "platform": platform.platform(),
            "packages": packages}


def code_identity():
    # Complete installed Python-source inventories cover lazy-loaded model and
    # evaluation code, not merely the modules imported during freeze. Package
    # versions bind compiled backends; extension files are also hashed. No
    # dependency on the base Mask R-CNN runtime/constructor or Leaf code.
    files = {Path(__file__).resolve(), HERE / "yolo_runtime.py", HERE / "prepare_coco.py",
             HERE / "evaluate_budgets.py"}
    guard = HERE / "resource_guard.py"
    require(guard.is_file(), "Pending integration: resource_guard.py required before source freeze")
    files.add(guard)
    import yolo_runtime as rt
    rt.api()  # validates existing config, loads installed source, never a model
    files.add(rt.SETTINGS_PATH)
    files.add(Path(sys.executable).resolve())
    base_executable = Path(getattr(sys, "_base_executable", sys.executable)).resolve()
    files.add(base_executable)
    files.update(base_executable.parent.glob("*.dll"))
    files.update((base_executable.parent / "DLLs").glob("*.pyd"))
    files.update((base_executable.parent / "DLLs").glob("*.dll"))
    # Import-path startup hooks and native CUDA/OpenCV backends are executable code too.
    files.update((HERE / "venv_yolo" / "Lib" / "site-packages").glob("*.pth"))
    for name in PACKAGES:
        distribution = metadata.distribution(name)
        require(distribution.files is not None, f"Missing installed source inventory: {name}")
        for item in distribution.files:
            path = Path(distribution.locate_file(item)).resolve()
            if path.suffix.lower() in {".py", ".yaml", ".yml", ".json", ".pyd", ".so", ".dll", ".pth"} and path.is_file():
                files.add(path)
    # Stable stdlib inventory rather than a phase-dependent sys.modules snapshot.
    for directory, subdirs, names in os.walk(Path(os.__file__).resolve().parent):
        subdirs[:] = [d for d in subdirs if d not in {"site-packages", "__pycache__"}]
        for name in names:
            if name.endswith(".py"):
                files.add((Path(directory) / name).resolve())
    return {str(p): sha(p) for p in sorted(files, key=str)}


def policy_protocol():
    return {"caps": list(CAPS), "ap_gate_pp": AP_GATE_PP, "prefix_gate_pp": PREFIX_GATE_PP,
            "fallback_diagnostic_cap": 20, "prefix_check_preferred_cap": 30,
            "threshold_grid": list(SCORE_GRID), "threshold_tie_break": "lowest_threshold",
            "score_comparison": "greater_or_equal_float32", "smoke_n": SMOKE_N,
            "batch_size": 1, "long_edge": LONG_EDGE, "precision": "FP32", "threads": THREADS,
            "seed": SEED, "timing_sessions": SESSIONS, "warmup_n_per_arm": WARMUP_N,
            "timing_orders": [session_order(i) for i in range(1, SESSIONS + 1)],
            "probe_band_ratio": [.85, 1.15], "calibration_n": 1000, "locked_n": 4000, "timing_n": 512,
            "bridge": {"architecture": "YOLO11n-seg", "ultralytics": "8.3.228", "reference_max_det": 100,
                       "base_nms_score": .001, "base_nms_score_comparison": "strict_greater_float32",
                       "nms_iou": .7, "class_aware": True, "nms_backend": "torchvision.ops.nms",
                       "multi_label": False, "native_masks": True, "mask_rule": "logits>0 (probability>0.5)",
                       "empty_masks": "retain_all_admitted_candidates", "high_level_predictor_parity": False,
                       "input": "RGB_FP32_div255_LetterBox640_square_autoFalse_center_scaleupTrue_pad114",
                       "early_boundary": "after_shared_NMS_before_process_mask_native",
                       "late_boundary": "after_all_native_full_resolution_masks_before_RLE",
                       "not_saved": "backbone/prototype/coefficient_forward",
                       "candidate_ids": "ordered_shared_post_NMS_ranks_not_original_proposals",
                       "comparison": "structural_matching_and_full_mask_equality_separately",
                       "primary_cap": "smallest_calibration_cap_with_mask_AP_loss<=1pp_then_locked_no_reselection"}}


def freeze(args, out):
    prepared = args.prepared.resolve(strict=True)
    require(prepared.name == prep.OUTPUT_DIR, "Use the prepared/ directory from prepare_coco.py")
    require(not (out.is_relative_to(prepared.parent) or prepared.parent.is_relative_to(out)),
            "Run output and COCO source root must be separate, non-overlapping directories")
    import yolo_runtime as rt
    software = versions()
    rt.api()  # fail closed on missing settings before the expensive source/archive hashing
    weight = rt.weights_path(args.model, args.weights).absolute()
    weight_sha = sha(weight)
    require(weight_sha == OFFICIAL_WEIGHT_SHA256 == rt.OFFICIAL_SHA256 and
            prep.local_stat(weight).st_size == OFFICIAL_WEIGHT_BYTES == rt.OFFICIAL_BYTES,
            "Not the full-SHA256/size-pinned official YOLO11n-seg checkpoint")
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
    publish(out / "manifest.json", {"schema": SCHEMA, "model": args.model,
            "model_scope": "B2 different-architecture bridge; frozen official YOLO11n-seg native retina masks",
            "weights": {"path": str(weight), "sha256": weight_sha, "bytes": OFFICIAL_WEIGHT_BYTES,
                        "origin": "official Ultralytics GitHub release asset yolo11n-seg.pt"}, "data": data,
            "protocol": policy_protocol(), "versions": software, "code_sha256": code_identity()})


class Frozen:
    def __init__(self, out):
        self.out = out
        path = out / "manifest.json"
        self.manifest = read(path)
        self.sha = sha(path)
        self.data = self.manifest["data"]
        self.root = Path(self.data["prepared"])
        self.by_id = {r["id"]: r for r in self.data["images"]}
        require(self.manifest["schema"] == SCHEMA and
                self.manifest["protocol"] == policy_protocol() and
                self.manifest["versions"] == versions() and
                self.manifest["code_sha256"] == code_identity(), "Protocol, software or code changed after freeze")
        require(sha(self.root / prep.MANIFEST_NAME) == self.data["prepare_manifest_sha256"],
                "Prepared manifest changed after freeze")
        require(self.manifest["model"] in MODELS and self.manifest["weights"]["sha256"] == OFFICIAL_WEIGHT_SHA256
                and self.manifest["weights"]["bytes"] == OFFICIAL_WEIGHT_BYTES, "Frozen model identity differs")
        require(len(self.by_id) == len(self.data["images"]) == prep.IMAGE_COUNT, "Invalid image inventory IDs")
        canonical = prep.split_ids(self.by_id)
        require(tuple(self.data[k] for k in ("calibration_ids", "locked_ids", "timing_ids")) == canonical,
                "Frozen partition no longer matches canonical disjoint calibration1000/locked4000/timing512")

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


def scan_stream(path, ids, *, recover_tail=False, validate=None):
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
                stream.flush()
                os.fsync(stream.fileno())
                return n
            row = json.loads(line)
            require(line.endswith(b"\n") and n < len(ids) and type(row["image_id"]) is int
                    and row["image_id"] == ids[n], f"Invalid ID/order or trailing record in {path}:{n+1}")
            if validate is not None:
                validate(row)
            n += 1


class Stream:
    """Resumable quality stream; only a bound, hashed, complete stream is consumable."""
    def __init__(self, out, name, ids, identity, validate=None):
        self.validate = validate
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
        require(scan_stream(self.path, self.ids, validate=self.validate) == len(self.ids),
                f"Completed stream is not the exact validated ID sequence: {self.path}")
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
        n = scan_stream(self.path, self.ids, recover_tail=True, validate=self.validate) if self.path.exists() else 0
        with self.path.open("ab") as target:
            try:
                for count, iid in enumerate(self.ids[n:], n + 1):
                    row = request(iid)
                    require(row["image_id"] == iid, "Runtime returned the wrong image ID")
                    if self.validate is not None:
                        self.validate(row)
                    target.write(json_bytes(row))
                    if count % 50 == 0:
                        target.flush()
                        os.fsync(target.fileno())
                        print(f"{self.path.name}: {count}/{len(self.ids)}", flush=True)
            finally:
                # Preserve every completed row even when the next request fails.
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
    require(type(row["count"]) is int and all(isinstance(row[key], str) and len(row[key]) == 64 and
            all(c in "0123456789abcdef" for c in row[key]) for key in ("mask_sha256", "candidate_sha256")) and
            type(row["serialized_bytes"]) is int and row["serialized_bytes"] > 0, "Invalid payload integrity fields")
    service = row["service_ms"]
    parts = [row[k] for k in STAGES]
    observed = row["runtime"]
    require(observed["prediction_shape"] == [1, 116, 8400] and
            observed["mask_coefficient_shape"] == [1, 32, 8400] and
            observed["prototype_shape"] == [1, 32, 160, 160] and
            observed["input_shape"] == [1, 3, 640, 640] and observed["input_color"] == "RGB" and
            observed["native_masks_shape"][0] == masked and observed["native_masks_dtype"] == "uint8" and
            observed["empty_masks_retained"] is True and observed["high_level_predictor_parity"] is False,
            "Observed native YOLO/RGB runtime contract differs")
    require(service > 0 and all(math.isfinite(v) and v >= 0 for v in [service, *parts]) and
            math.isclose(sum(parts), service, abs_tol=1e-6), "Request stage clocks do not sum to service time")
    if full:
        instances = row["instances"]
        scores = [x["score"] for x in instances]
        threshold = f32(spec.get("threshold", SCORE_GRID[0]))
        require(len(scores) == delivered and sorted(scores, reverse=True) == scores and
                all(f32(.001) < score <= 1 and score >= threshold for score in scores),
                "Invalid score order, strict base score, threshold or delivery count")
        require([x["candidate_id"] for x in instances] == list(range(delivered)), "Missing ordered candidate ranks")
        ev._index_rows([row], "YOLO delivery", check_output=True)
        hw = row["original_hw"]
        require(len(hw) == 2 and all(type(v) is int and v > 0 for v in hw) and
                observed["native_masks_shape"] == [masked, *hw] and row["geometry"]["original_hw"] == hw and
                all(x["segmentation"]["size"] == hw for x in instances), "Invalid original-resolution geometry")
        require((row["ap_score_threshold"], row["count_score_threshold"], row["mask_threshold"]) == (.001, .5, .5),
                "Service payload thresholds changed")
        payload = {key: row[key] for key in ("original_hw", "geometry", "instances", "count",
                   "ap_score_threshold", "count_score_threshold", "mask_threshold")}
        payload["instances"] = [{key: value for key, value in x.items() if key != "candidate_id"} for x in instances]
        encoded = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
        candidates = [{key: x[key] for key in ("score", "box_xyxy", "category_id")} for x in instances]
        candidate_bytes = json.dumps(candidates, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
        require(digest(encoded) == row["mask_sha256"] and len(encoded) == row["serialized_bytes"] and
                digest(candidate_bytes) == row["candidate_sha256"], "Lossless service payload/candidate digest differs")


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
    state = rt.nvidia_snapshot()
    require(state["compute_query_ok"], "Cannot verify GPU compute process state")
    return state


class Engine:
    def __init__(self, frozen, args):
        require(args.cuda_ready, "GPU phase requires --cuda-ready after verifying earlier tasks have exited")
        require(not os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1", "External TF32 override conflicts with FP32")
        import yolo_runtime as rt
        self.rt, self.frozen = rt, frozen
        initial = self.assert_idle()  # must succeed before seed_backend or any CUDA access
        m = frozen.manifest
        require(sha(Path(m["weights"]["path"])) == m["weights"]["sha256"], "Frozen checkpoint changed")
        self.device = rt.torch.device("cuda:0")
        rt.seed_backend(SEED, self.device)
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
                        "cuda_runtime": rt.torch.version.cuda, "cudnn_version": rt.torch.backends.cudnn.version(),
                        "opencv_threads": rt.cv2.getNumThreads(), "opencv_opencl": rt.cv2.ocl.useOpenCL(),
                        "tf32_matmul": rt.torch.backends.cuda.matmul.allow_tf32,
                        "tf32_cudnn": rt.torch.backends.cudnn.allow_tf32,
                        "deterministic_algorithms": rt.torch.are_deterministic_algorithms_enabled(),
                        "guard_source_sha256": sha(HERE / "resource_guard.py")}
        self.model, _ = rt.build_model(m["model"], self.device, alternative=m["weights"]["path"],
                                        expected_sha256=m["weights"]["sha256"])
        require((rt.BASE_CAP, rt.MIN_SCORE, rt.COUNT_SCORE, rt.MASK_THRESHOLD) == (100, SCORE_GRID[0], .5, .5),
                "Unexpected runtime reference/threshold contract")

    def assert_idle(self):
        try:
            from resource_guard import check_compute_idle
        except ImportError as exc:
            raise RuntimeError("Pending main integration: resource_guard.check_compute_idle required before real GPU") from exc
        checked = check_compute_idle()  # no permissive fallback, no PID bypass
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
        require(result["runtime"]["native_masks_shape"] == [result["masked"], image["height"], image["width"]],
                "Observed native masks are not original-resolution NHW")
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
    late = compare_outputs(rows["ref"], rows["late"], 20)
    early = compare_outputs(rows["late"], rows["early"], 20)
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
                   "policy_sha256": policy_sha, "arm": spec},
                  validate=lambda row: validate_delivery(row, spec, full=True))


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


def compare_outputs(reference, direct, cap):
    compare = ev.compare_prefix(reference, direct, cap)
    structural = structural_match(compare)
    full = structural and compare["outputs_identical"]
    return {**compare, "structural_match": structural, "full_outputs_identical": full,
            "identity_label": "full_outputs_identical" if full else
                              "structural_only_masks_differ" if structural else "structural_mismatch",
            "same_output_claim_permitted": full}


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
            comparisons[name + "_vs_ref_prefix"] = compare_outputs(ref, rows, check_k if name == "prefix_check" else k)
        if name == "early":
            early = rows
        elif name == "late":
            comparisons["early_vs_late"] = compare_outputs(rows, early, k)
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
                               or len(s["instances"]) != len(expected)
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
    primary = quality["ref" if policy["selected_cap"] == 100 else "early"]["metrics"]
    primary_loss = ref_ap["AP"] - primary["AP"] if ref_ap["AP"] is not None and primary["AP"] is not None else None
    publish(dest, {"identity": identity, "timing_contract_passed": gate,
                   "comparison_contract": "structural_candidate_subset; full-mask and byte identity separately observed",
                   "same_output_claim_permitted": pair["full_outputs_identical"] and
                        pair["serialized_payload_mismatch_images"] == 0,
                   "all_candidate_rle_contract": True, "high_level_predictor_parity": False,
                   "locked_primary_cap": policy["selected_cap"], "locked_primary_loss_pp": primary_loss,
                   "locked_primary_within_1pp": primary_loss is not None and primary_loss <= AP_GATE_PP + 1e-10,
                   "locked_reselection_permitted": False, "quality": quality,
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
    inputs = {name: quality_stream(frozen, name, policy=policy, policy_sha=policy_sha).completed_sha() for name in ARMS}
    require(quality["identity"] == {"manifest_sha256": frozen.sha, "policy_sha256": policy_sha, "input_sha256": inputs}
            and quality["timing_contract_passed"],
            "A matching locked evaluation with unchanged validated inputs and a passing delivery contract is required")
    pair = quality["comparisons"]["early_vs_late"]
    require(structural_match(pair) and quality["comparisons"]["late_vs_ref_prefix"]["full_outputs_identical"] and
            not quality["comparisons"]["score_admission_mismatch_images"] and
            quality["same_output_claim_permitted"] == (pair["full_outputs_identical"] and
                                                       pair["serialized_payload_mismatch_images"] == 0),
            "Locked structural/mask/byte identity labels are inconsistent")
    return policy, quality, {"manifest_sha256": frozen.sha, "policy_sha256": policy_sha,
                             "locked_evaluation_sha256": sha(evaluation)}


def view_key(r):
    return r["mask_sha256"], r["serialized_bytes"], r["delivered"], r["count"], r["candidates"]


def probe(device):
    """Same declared small deterministic GEMM control, outside the request clock."""
    import yolo_runtime as rt
    rng = rt.torch.Generator(device="cpu").manual_seed(812)
    a = rt.torch.randn((768, 768), generator=rng).to(device)
    b = rt.torch.randn((768, 768), generator=rng).to(device)
    for _ in range(2):
        _ = a @ b
    rt.sync(device)
    start = time.perf_counter()
    for _ in range(8):
        _ = a @ b
    rt.sync(device)
    return (time.perf_counter() - start) * 1000 / 8


def timing(frozen, args):
    wall_start = time.time()
    policy, quality, identity = timing_inputs(frozen)
    slot = args.session
    dest = frozen.out / f"timing_session{slot}.json"
    if dest.exists():
        checked_timing_session(frozen, slot, identity, policy, quality)
        return
    engine = Engine(frozen, args)
    require(engine.backend == checked_smoke(frozen)[0], "Timing GPU/backend differs from smoke")

    ids = frozen.data["timing_ids"]
    blobs = {iid: frozen.blob(iid) for iid in ids}
    order = session_order(slot)
    attempt = frozen.out / f"timing_session{slot}_attempt_{uuid.uuid4().hex}"
    attempt.mkdir()
    import psutil
    start = {"identity": identity, "slot": slot, "backend": engine.backend, "pid": os.getpid(),
             "process_created": psutil.Process().create_time(),
             "wall_start": wall_start, "arm_order": order, "ids_sha256": digest(json_bytes(ids)),
             "n_frames": len(ids), "process_token": PROCESS_TOKEN,
             "resource_guard_sha256": sha(HERE / "resource_guard.py")}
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
        require(all((a["candidates"], a["delivered"], a["count"], a["candidate_sha256"]) ==
                    (b["candidates"], b["delivered"], b["count"], b["candidate_sha256"])
                    for a, b in zip(rows["early"], rows["late"])), "Timed early/late retained candidates differ")
        differences = sum(view_key(a) != view_key(b) for a, b in zip(rows["early"], rows["late"]))
        history = {"warmup_ms": warm, "state": states, "probe_ms": probes, "probe_ratio_to_start": ratios}
        observations = attempt / "observations.json"
        publish(observations, history)
        publish(dest, {**start, "wall_end": time.time(), "attempt": attempt.name, "raw_sha256": raw_sha,
                       "observations_sha256": sha(observations), "configurations": configs,
                       "late_minus_early_mean_ms": late - early,
                       "early_saving_vs_late_percent": 100 * (late - early) / late,
                       "early_late_payload_mismatch_images": differences,
                       "exact_same_output_observed": differences == 0 and quality["same_output_claim_permitted"],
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


def checked_timing_session(frozen, slot, identity, policy, quality):
    """Never trust a completion marker without checking its bound raw observations."""
    ids = frozen.data["timing_ids"]
    record = read(frozen.out / f"timing_session{slot}.json")
    require(record["identity"] == identity and record["slot"] == slot and
            record["ids_sha256"] == digest(json_bytes(ids)) and record["n_frames"] == len(ids) and
            record["arm_order"] == session_order(slot) and record["backend"] == checked_smoke(frozen)[0] and
            math.isfinite(record["wall_start"]) and math.isfinite(record["wall_end"]) and
            record["wall_end"] >= record["wall_start"], "Mismatched timing session")
    name = record["attempt"]
    require(Path(name).name == name and name.startswith(f"timing_session{slot}_attempt_"), "Invalid timing attempt path")
    attempt = frozen.out / name
    start = read(attempt / "start.json")
    require(all(record.get(key) == value for key, value in start.items()) and
            {"pid", "process_created", "process_token", "wall_start", "identity", "slot"} <= start.keys(),
            "Timing start record differs")
    require(sha(attempt / "observations.json") == record["observations_sha256"], "Timing observations changed")
    observations = read(attempt / "observations.json")
    require(set(observations["warmup_ms"]) == set(TIMED) and all(
            len(values) == WARMUP_N and all(math.isfinite(v) and v > 0 for v in values)
            for values in observations["warmup_ms"].values()), "Invalid timing warmups")
    probe_order = ["start", *[key for arm in session_order(slot) for key in (f"before_{arm}", f"after_{arm}")], "end"]
    probes, states = observations["probe_ms"], observations["state"]
    require(set(probes) == set(states) == set(probe_order) and all(math.isfinite(v) and v > 0 for v in probes.values())
            and all(state["compute_query_ok"] and state["reviewed_desktop_guard"]["self_pid"] == record["pid"]
                    for state in states.values()), "Invalid timing probes or resource guard observations")
    ratios = {key: probes[key] / probes["start"] for key in probe_order}
    expected_flags = [f"GPU telemetry query failed: {key}" for key in probe_order
                      if states[key]["telemetry"].get("returncode") != 0]
    expected_flags += [f"control probe outside ±15% of start: {key}" for key in probe_order
                       if not .85 <= ratios[key] <= 1.15]
    require(observations["probe_ratio_to_start"] == ratios and record["flags"] == expected_flags,
            "Timing interference flags differ from raw probes/telemetry")
    rows = {}
    for arm in TIMED:
        path = attempt / f"{arm}.jsonl"
        spec = arm_spec(arm, policy)
        require(sha(path) == record["raw_sha256"][arm] and
                scan_stream(path, ids, validate=lambda row: validate_delivery(row, spec, full=False)) == len(ids),
                "Timing raw data changed")
        rows[arm] = list(ev.read_jsonl(path))
    require(record["configurations"] == {arm: timing_summary(rows[arm], policy["comparison_cap"]) for arm in TIMED},
            "Timing summary differs from raw data")
    require(all((a["candidates"], a["delivered"], a["count"], a["candidate_sha256"]) ==
                (b["candidates"], b["delivered"], b["count"], b["candidate_sha256"])
                for a, b in zip(rows["early"], rows["late"])), "Timed early/late retained candidates differ")
    differences = sum(view_key(a) != view_key(b) for a, b in zip(rows["early"], rows["late"]))
    early, late = (record["configurations"][arm]["mean_ms"] for arm in ("early", "late"))
    require(record["late_minus_early_mean_ms"] == late - early and
            record["early_saving_vs_late_percent"] == 100 * (late - early) / late and
            record["early_late_payload_mismatch_images"] == differences and
            record["locked_payload_mismatch_images"] == quality["comparisons"]["early_vs_late"]["serialized_payload_mismatch_images"] and
            record["exact_same_output_observed"] == (differences == 0 and quality["same_output_claim_permitted"]) and
            record["interference_flag"] == bool(record["flags"]), "Timing output identity or derived summary differs")
    return record


def validate_timing_processes(sessions):
    by_time = sorted(sessions, key=lambda r: r["wall_start"])
    # Windows can reuse a PID: creation time disambiguates distinct processes.
    require(all(type(r["pid"]) is int and r["pid"] > 0 and math.isfinite(r["process_created"]) and
                isinstance(r["process_token"], str) and bool(r["process_token"]) and
                math.isfinite(r["wall_start"]) and math.isfinite(r["wall_end"]) and r["wall_end"] >= r["wall_start"]
                for r in sessions) and
            len({(r["pid"], r["process_created"]) for r in sessions}) == len(sessions) and
            len({r["process_token"] for r in sessions}) == len(sessions) and
            all(a["wall_end"] <= b["wall_start"] for a, b in zip(by_time, by_time[1:])),
            "Timing sessions overlap or were not run in separate processes")


def timing_report(frozen):
    policy, quality, identity = timing_inputs(frozen)
    sessions = [checked_timing_session(frozen, slot, identity, policy, quality) for slot in range(1, SESSIONS + 1)]
    validate_timing_processes(sessions)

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
            "same_output_claim_permitted": all(r["exact_same_output_observed"] for r in sessions),
            "all_candidate_rle_contract": True, "high_level_predictor_parity": False,
            "same_outputs_label_requires": "zero locked and session payload mismatches, not structural matching alone",
            "scope": "B2 native YOLO mask assembly/restoration bridge; serial batch-one from cached compressed bytes through serialized full-resolution masks; no disk/network/queue/concurrency in request clock."})


def preflight_cpu_units():
    """In-memory schema/policy fixtures only; mocked AP is explicitly NOT quality evidence."""
    import copy
    from unittest.mock import patch
    import yolo_runtime as rt
    versions()
    rt.torch.set_num_threads(2)
    mask = rt.np.zeros((6, 8), dtype=rt.np.uint8)
    rle = rt.coco_mask.encode(rt.np.asfortranarray(mask))
    rle["counts"] = rle["counts"].decode("ascii")
    scores = rt.torch.tensor([.99 - i * .005 for i in range(100)])
    instances = [{"candidate_id": i, "score": float(s), "category_id": 1,
                  "box_xyxy": [0., 0., 8., 6.], "segmentation": copy.deepcopy(rle)}
                 for i, s in enumerate(scores)]
    ref = {"image_id": 7, "candidates": 100, "masked": 100, "cap": 100, "delivered": 100,
           "count": sum(s >= .5 for s in scores.tolist()), "instances": instances,
           "service_ms": 5., **{key: 1. for key in STAGES},
           "runtime": {"prediction_shape": [1, 116, 8400], "mask_coefficient_shape": [1, 32, 8400],
                       "prototype_shape": [1, 32, 160, 160], "input_shape": [1, 3, 640, 640],
                       "input_color": "RGB", "native_masks_shape": [100, 6, 8], "native_masks_dtype": "uint8",
                       "empty_masks_retained": True, "high_level_predictor_parity": False},
           "original_hw": [6, 8], "geometry": {"original_hw": [6, 8]},
           "ap_score_threshold": .001, "count_score_threshold": .5, "mask_threshold": .5}

    def seal_payload(row):
        payload = {key: row[key] for key in ("original_hw", "geometry", "instances", "count",
                   "ap_score_threshold", "count_score_threshold", "mask_threshold")}
        payload["instances"] = [{key: value for key, value in x.items() if key != "candidate_id"}
                                for x in row["instances"]]
        encoded = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
        candidates = [{key: x[key] for key in ("score", "box_xyxy", "category_id")} for x in row["instances"]]
        candidate_bytes = json.dumps(candidates, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
        row.update(mask_sha256=digest(encoded), serialized_bytes=len(encoded), candidate_sha256=digest(candidate_bytes))

    seal_payload(ref)
    validate_delivery(ref, arm_spec("ref"), full=True)
    detections = rt.torch.zeros((100, 38))
    detections[:, 4] = scores
    cases = [(rt.Arm("ref"), 100, 100), (rt.Arm("early", 20), 20, 20),
             (rt.Arm("late", 20), 100, 20), (rt.Arm("score", threshold=.8), 39, 39)]
    rows = {}
    for arm, work, delivery in cases:
        hook = rt.BudgetHook(None, arm)
        hook.select(detections)
        assert (hook.candidates, hook.masked) == (100, work)
        row = copy.deepcopy(ref)
        row.update(masked=work, cap=arm.cap, delivered=delivery, instances=row["instances"][:delivery])
        row["count"] = sum(x["score"] >= .5 for x in row["instances"])
        row["runtime"]["native_masks_shape"][0] = work
        seal_payload(row)
        validate_delivery(row, {"mode": arm.mode, "cap": arm.cap, "threshold": arm.threshold}, full=True)
        rows[arm.mode] = row
    full = compare_outputs([rows["late"]], [rows["early"]], 20)
    assert full["structural_match"] and full["full_outputs_identical"]
    changed = copy.deepcopy(rows["early"])
    mask[0, 0] = 1
    different = rt.coco_mask.encode(rt.np.asfortranarray(mask))
    different["counts"] = different["counts"].decode("ascii")
    changed["instances"][0]["segmentation"] = different
    comparison = compare_outputs([rows["late"]], [changed], 20)
    assert comparison["structural_match"] and not comparison["full_outputs_identical"]
    assert not comparison["same_output_claim_permitted"] and comparison["xor_pixels_total"] == 1

    def mock_ap(annotation, records, ids):
        cap = max(len(row["instances"]) for row in records)
        loss = {10: 1.6, 20: 1.1, 30: .4, 50: .2, 100: 0}[cap]
        return {key: 30. - loss for key in ev.AP_KEYS}

    with patch.object(ev, "aggregate_coco", side_effect=mock_ap):
        policy = select_policy(None, [7], [ref])
    assert policy["selected_cap"] == policy["comparison_cap"] == 30
    assert policy["calibration_ladder"]["30"]["loss_pp"] <= AP_GATE_PP
    assert policy["score_match"]["threshold"] == .8
    with patch.object(ev, "aggregate_coco", side_effect=lambda a, r, i: {
            key: 30. if len(r[0]["instances"]) == 100 else 28. for key in ev.AP_KEYS}):
        fallback = select_policy(None, [7], [ref])
    assert fallback["selected_cap"] == 100 and fallback["comparison_cap"] == 20
    assert fallback["comparison_is_nonqualifying_diagnostic"]
    rejected = 0
    for bad in ({**ref, "delivered": 99}, {**ref, "service_ms": 6.}, {**ref, "mask_sha256": "0" * 64},
                {**ref, "candidate_sha256": "0" * 64}, {**ref, "count": ref["count"] - 1}):
        try:
            validate_delivery(bad, arm_spec("ref"), full=True)
        except ValueError:
            rejected += 1
    assert rejected == 5
    import io

    class MemoryFile(io.BytesIO):
        def __exit__(self, *args):
            return False

        def fileno(self):
            return 0

    complete = json_bytes(ref)
    memory = MemoryFile(complete + b'{"image_id":8')
    with patch.object(prep, "local_stat"), patch.object(Path, "open", return_value=memory), patch.object(os, "fsync"):
        assert scan_stream(Path("synthetic.jsonl"), [7, 8], recover_tail=True,
                           validate=lambda row: validate_delivery(row, arm_spec("ref"), full=True)) == 1
        assert memory.getvalue() == complete
        memory.seek(0)
        assert scan_stream(Path("synthetic.jsonl"), [7]) == 1
    processes = [{"pid": 123, "process_created": i, "process_token": str(i),
                  "wall_start": i * 2, "wall_end": i * 2 + 1} for i in range(5)]
    validate_timing_processes(processes)  # PID reuse alone is not same-process reuse.
    for field in ("process_created", "process_token", "wall_start"):
        invalid = copy.deepcopy(processes)
        invalid[1][field] = invalid[0][field]
        try:
            validate_timing_processes(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid timing processes accepted: {field}")
    assert len(session_order(5)) == 4 and policy_protocol()["timing_n"] == 512
    return {"diagnostic_only": True, "experiment_completed": False,
            "fixture_kind": "synthetic_schema_and_mock_AP_NOT_experimental_measurements",
            "admission_cases": len(cases), "structural_vs_full_mask_label_passed": True,
            "calibration_cap_lock_and_diagnostic_fallback_passed": True, "score_match_passed": True,
            "invalid_records_rejected": rejected, "lossless_payload_digest_passed": True,
            "unterminated_tail_recovery_passed": True, "separate_process_and_pid_reuse_checks_passed": True,
            "timing_sessions": 5, "timing_ids": 512, "warmups_per_arm": 50}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("--out", type=Path, help="dedicated immutable YOLO run directory; required except cpu-unit")
    parser.add_argument("--prepared", type=Path, help="freeze only: prepare_coco.py's prepared directory")
    parser.add_argument("--model", choices=MODELS, help="freeze only")
    parser.add_argument("--weights", type=Path, help="freeze only: official local checkpoint; relative paths use the script directory; default weights/yolo11n-seg.pt")
    parser.add_argument("--cuda-ready", action="store_true", help="GPU phase only: earlier jobs verified exited")
    parser.add_argument("--arm", choices=ARMS, help="locked-infer only; default runs all arms serially")
    parser.add_argument("--session", type=int, choices=range(1, SESSIONS + 1), help="timing only; one slot per invocation")
    args = parser.parse_args(argv)
    if args.phase == "cpu-unit":
        if any((args.out, args.prepared, args.model, args.weights, args.cuda_ready, args.arm, args.session)):
            parser.error("cpu-unit takes no run/data/GPU options")
        print(json.dumps(preflight_cpu_units(), allow_nan=False))
        return
    if args.out is None:
        parser.error("--out is required for experimental phases")
    if args.phase == "freeze":
        if not args.prepared or not args.model:
            parser.error("freeze needs --prepared and --model yolo11n-seg; --weights is optional")
    elif args.prepared or args.model or args.weights:
        parser.error("--prepared, --model and --weights are freeze-only")
    if (args.phase == "timing") != (args.session is not None) or (args.arm and args.phase != "locked-infer"):
        parser.error("timing requires --session; --arm is only for locked-infer")
    if args.phase in GPU_PHASES:
        if not args.cuda_ready:
            parser.error("GPU phases require --cuda-ready; resource_guard must also pass")
    elif args.cuda_ready:
        parser.error("--cuda-ready is only for smoke, cal-infer, locked-infer and timing")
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
            require(read(out / "manifest.json").get("schema") == SCHEMA, "Not a runner manifest")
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
        parser.exit(1, f"run_yolo_coco: {exc}\n")


if __name__ == "__main__":
    main()
