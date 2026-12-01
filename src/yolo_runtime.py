"""B2 YOLO11n-seg bridge: shared max-100 NMS, native retina masks, all-candidate RLE.

The early boundary saves native mask assembly/restoration, NOT prototype/coeff
prediction. Empty masks remain deliverable, unlike SegmentationPredictor's
empty-mask filter. Nothing loads a checkpoint or initializes CUDA on import.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import cv2
import numpy as np
import torch
import torchvision  # Pin Ultralytics NMS to its torchvision.ops.nms branch.
from pycocotools import mask as coco_mask

HERE = Path(__file__).resolve().parent
CONFIG_DIR = HERE / "yolo_config"  # YOLO_CONFIG_DIR is a parent, not the settings directory.
SETTINGS_PATH = CONFIG_DIR / "Ultralytics" / "settings.json"
BASE_CAP, MIN_SCORE, COUNT_SCORE, MASK_THRESHOLD = 100, .001, .5, .5
NMS_IOU, NC, NM, INPUT_SIZE = .7, 80, 32, 640
MODEL_IDS = ("yolo11n-seg",)
OFFICIAL_SHA256 = "55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152"
OFFICIAL_BYTES = 6_182_636
ULTRALYTICS_VERSION = "8.3.228"
_API = None


def file_sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def api():
    """Use only the already provisioned local config; never create/reset settings."""
    global _API
    if _API is None:
        if metadata.version("ultralytics") != ULTRALYTICS_VERSION:
            raise ValueError("This bridge requires ultralytics==8.3.228")
        if not SETTINGS_PATH.is_file():
            raise RuntimeError(f"Pending setup: main must provision existing valid settings at {SETTINGS_PATH} before YOLO imports")
        current = os.environ.get("YOLO_CONFIG_DIR")
        if current and Path(current).expanduser().resolve() != CONFIG_DIR.resolve():
            raise ValueError("YOLO_CONFIG_DIR must be the local existing yolo_config parent")
        loaded_utils = sys.modules.get("ultralytics.utils")
        if loaded_utils is not None and Path(loaded_utils.SETTINGS_FILE).resolve() != SETTINGS_PATH.resolve():
            raise RuntimeError("Ultralytics was already imported with a different settings directory")
        os.environ["YOLO_CONFIG_DIR"] = str(CONFIG_DIR)
        settings_path = SETTINGS_PATH
        before = settings_path.read_bytes()
        settings = json.loads(before)
        expected_types = {"settings_version": str, "datasets_dir": str, "weights_dir": str, "runs_dir": str,
                          "uuid": str, "sync": bool, "api_key": str, "openai_api_key": str,
                          **{k: bool for k in ("clearml", "comet", "dvc", "hub", "mlflow", "neptune", "raytune",
                                              "tensorboard", "wandb", "vscode_msg", "openvino_msg")}}
        if set(settings) != set(expected_types) or settings.get("settings_version") != "0.0.6" or any(
                type(settings[k]) is not kind for k, kind in expected_types.items()):
            raise ValueError("Local YOLO settings would be reset; main must provision valid 0.0.6 settings")
        from ultralytics import YOLO
        from ultralytics.data.augment import LetterBox
        from ultralytics.data.converter import coco80_to_coco91_class
        from ultralytics.utils import SETTINGS_FILE, ops
        from ultralytics.utils.nms import non_max_suppression
        if Path(SETTINGS_FILE).resolve() != settings_path.resolve():
            raise RuntimeError("Ultralytics did not use the validated local settings file")
        if settings_path.read_bytes() != before:
            raise RuntimeError("Ultralytics unexpectedly changed local settings")
        mapping = tuple(coco80_to_coco91_class())
        if len(mapping) != NC or len(set(mapping)) != NC or mapping[0] != 1 or mapping[-1] != 90:
            raise ValueError("Invalid official COCO category mapping")
        _API = (YOLO, LetterBox, ops, non_max_suppression, mapping)
    return _API


@dataclass(frozen=True)
class Arm:
    mode: str
    cap: int = BASE_CAP
    threshold: float = MIN_SCORE

    def __post_init__(self):
        if self.mode not in {"ref", "early", "late", "score", "dynamic"}:
            raise ValueError(f"Unknown arm: {self.mode}")
        if type(self.cap) is not int or not 1 <= self.cap <= BASE_CAP or not MIN_SCORE <= self.threshold <= 1:
            raise ValueError("Invalid cap/threshold")
        if self.mode in {"ref", "score", "dynamic"} and self.cap != BASE_CAP:
            raise ValueError("Only early/late arms accept non-reference static caps")
        if self.mode != "score" and self.threshold != MIN_SCORE:
            raise ValueError("Only the score control accepts an adjustable threshold")


class BudgetHook:
    """Request-local post-NMS admission record; no model methods are monkeypatched."""
    def __init__(self, model, arm):
        self.model, self.arm = model, arm
        self.candidates = self.masked = self.cap = None

    def select(self, detections):
        if detections.ndim != 2 or detections.shape[1] != 6 + NM or len(detections) > BASE_CAP:
            raise ValueError("Unexpected shared NMS candidate matrix")
        self.candidates, self.cap = len(detections), self.arm.cap
        if self.arm.mode == "dynamic":
            self.cap = min(BASE_CAP, max(15, int((detections[:, 4] >= COUNT_SCORE).sum().item()) + 10))
        if self.arm.mode == "score":
            admitted = detections[detections[:, 4] >= self.arm.threshold]
        elif self.arm.mode in {"early", "dynamic"}:
            admitted = detections[:self.cap]
        else:
            admitted = detections
        self.masked = len(admitted)
        return admitted

    @contextmanager
    def installed(self):
        yield self


@contextmanager
def service_arm(model, arm):
    with BudgetHook(model, arm).installed() as hook:
        yield hook


def weights_path(model_id, alternative=None):
    if model_id not in MODEL_IDS:
        raise ValueError(f"Unknown YOLO model: {model_id}")
    path = Path(alternative) if alternative is not None else Path("weights/yolo11n-seg.pt")
    return path if path.is_absolute() else HERE / path


def build_model(model_id, device, *, alternative=None, expected_sha256=None):
    path = weights_path(model_id, alternative).resolve(strict=True)
    actual = file_sha256(path)
    if path.stat().st_size != OFFICIAL_BYTES or actual != OFFICIAL_SHA256:
        raise ValueError("Official YOLO11n-seg checkpoint byte count/SHA256 mismatch")
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError("Checkpoint differs from frozen manifest")
    YOLO, *_ = api()
    # The trusted, full-hash-pinned official checkpoint contains a pickled model.
    wrapper = YOLO(str(path), task="segment")
    model = wrapper.model.float().to(device).eval()  # no predict(), fuse(), downloads, or AutoBackend
    head = model.model[-1]
    if len(model.names) != NC or head.nc != NC or head.nm != NM or bool(getattr(head, "end2end", False)):
        raise ValueError("Unexpected official segmentation head")
    model.requires_grad_(False)
    return model, actual


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def seed_backend(seed, device, threads=4):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.device(device).type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def nvidia_snapshot():
    """Telemetry only; resource_guard, not a desktop allowlist, authorizes compute."""
    result = {}
    columns = {"compute": "gpu_uuid,pid,process_name,used_gpu_memory",
               "telemetry": "index,uuid,name,driver_version,memory.used,utilization.gpu,temperature.gpu,clocks.sm,clocks.mem,power.draw"}
    for name, fields in columns.items():
        try:
            run = subprocess.run(["nvidia-smi", f"--query-{'compute-apps' if name == 'compute' else 'gpu'}={fields}",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
            result[name] = {"returncode": run.returncode, "stdout": run.stdout, "stderr": run.stderr}
        except (OSError, subprocess.TimeoutExpired) as exc:
            result[name] = {"error": str(exc)}
    result["compute_query_ok"] = result["compute"].get("returncode") == 0
    return result


def decode(blob, expected_hw):
    image = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("Image decoding failed")
    if tuple(image.shape[:2]) != tuple(expected_hw):
        raise ValueError("Decoded image dimensions differ from frozen inventory")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def preprocess(rgb, device, long_edge=INPUT_SIZE):
    if long_edge != INPUT_SIZE:
        raise ValueError("Frozen YOLO input must be 640 square")
    _, LetterBox, *_ = api()
    image = LetterBox(new_shape=(INPUT_SIZE, INPUT_SIZE), auto=False, scale_fill=False,
                      scaleup=True, center=True, stride=32, padding_value=114,
                      interpolation=cv2.INTER_LINEAR)(image=rgb)
    h, w = rgb.shape[:2]
    gain = min(INPUT_SIZE / h, INPUT_SIZE / w)
    rh, rw = round(h * gain), round(w * gain)
    dh, dw = (INPUT_SIZE - rh) / 2, (INPUT_SIZE - rw) / 2
    meta = {"original_hw": [h, w], "scaled_hw": [INPUT_SIZE, INPUT_SIZE],
            "resized_hw": [rh, rw], "scale_xy": [gain, gain],
            "padding_ltrb": [round(dw - .1), round(dh - .1), round(dw + .1), round(dh + .1)],
            "box_restore": "official_scale_boxes_default_ratio_pad",
            "mask_restore": "official_process_mask_native_logits_gt_zero",
            "letterbox_auto": False, "input_color": "RGB", "pixel_divisor": 255,
            "padding_value": 114}
    tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0)
    return tensor.to(device).float().div_(255), meta


def extract_outputs(output):
    # Exact raw eval model convention observed for pinned 8.3.228, not exported output.
    if (not isinstance(output, tuple) or len(output) != 2 or not torch.is_tensor(output[0]) or
            not isinstance(output[1], tuple) or len(output[1]) != 3):
        raise ValueError("Expected raw YOLO eval (prediction, three-element auxiliary tuple)")
    prediction, aux = output
    proto = aux[-1]
    if (not torch.is_tensor(aux[1]) or not torch.is_tensor(proto) or
            not isinstance(aux[0], (list, tuple)) or not all(torch.is_tensor(x) for x in aux[0]) or
            prediction.shape != (1, 4 + NC + NM, 8400) or
            aux[1].shape != (1, NM, 8400) or proto.shape != (1, NM, 160, 160)):
        raise ValueError("Pinned model forward shapes changed")
    observed = {"prediction_shape": list(prediction.shape), "mask_coefficient_shape": list(aux[1].shape),
                "prototype_shape": list(proto.shape), "feature_shapes": [list(x.shape) for x in aux[0]]}
    return prediction, proto, observed


def restore(detections, proto, meta, late_cap=None):
    _, _, ops, *_ = api()
    h, w = meta["original_hw"]
    detections = detections.clone()
    # Exactly the official retina-mask order: restore boxes first, then native masks.
    detections[:, :4] = ops.scale_boxes(meta["scaled_hw"], detections[:, :4], (h, w))
    if len(detections):
        masks = ops.process_mask_native(proto[0], detections[:, 6:], detections[:, :4], (h, w))
        if masks.dtype != torch.uint8 or tuple(masks.shape) != (len(detections), h, w):
            raise ValueError("Native masks must be BYTE [N,H,W], despite upstream HWC docstring")
    else:
        masks = torch.empty((0, h, w), dtype=torch.uint8, device=proto.device)
    native_shape = list(masks.shape)
    # Late capping happens only AFTER all admitted full-resolution masks exist.
    take = slice(0, late_cap)
    masks, detections = masks[take], detections[take]
    return (masks.cpu().numpy(), detections[:, 4].float().cpu(), detections[:, :4].float().cpu(),
            detections[:, 5].long().cpu()), native_shape


def encode(masks, scores, boxes, labels, meta, *, leaf=False):
    if leaf:
        raise ValueError("YOLO bridge is COCO-only")
    mapping = api()[-1]
    instances = []
    for mask, score, box, label in zip(masks, scores.tolist(), boxes.tolist(), labels.tolist()):
        if not 0 <= label < NC or score < MIN_SCORE:
            raise ValueError("Unexpected category/score after shared candidate filter")
        rle = coco_mask.encode(np.asfortranarray(mask, dtype=np.uint8))
        rle["counts"] = rle["counts"].decode("ascii")
        instances.append({"score": score, "box_xyxy": box, "segmentation": rle,
                          "category_id": mapping[label]})  # no empty-mask filter
    return {"original_hw": meta["original_hw"], "geometry": meta, "instances": instances,
            "count": sum(x["score"] >= COUNT_SCORE for x in instances), "ap_score_threshold": MIN_SCORE,
            "count_score_threshold": COUNT_SCORE, "mask_threshold": MASK_THRESHOLD}


@torch.inference_mode()
def measure_request(model, hook, image_id, blob, device, expected_hw, *, leaf=False, long_edge=INPUT_SIZE):
    if leaf or hook.model is not model:
        raise ValueError("Wrong runtime/model contract")
    sync(device)
    t0 = time.perf_counter()
    rgb = decode(blob, expected_hw)
    t1 = time.perf_counter()
    tensor, meta = preprocess(rgb, device, long_edge)
    sync(device)
    t2 = time.perf_counter()
    prediction, proto, observed = extract_outputs(model(tensor))
    nms = api()[3]
    detections = nms(prediction, conf_thres=MIN_SCORE, iou_thres=NMS_IOU, classes=None,
                     agnostic=False, multi_label=False, max_det=BASE_CAP, nc=NC, rotated=False, end2end=False)[0]
    admitted = hook.select(detections)
    sync(device)
    t3 = time.perf_counter()
    arrays, native_shape = restore(admitted, proto, meta, hook.cap if hook.arm.mode == "late" else None)
    sync(device)
    t4 = time.perf_counter()
    payload = encode(*arrays, meta, leaf=False)
    serialized = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    sync(device)
    t5 = time.perf_counter()
    record = {"image_id": image_id, "candidates": hook.candidates, "masked": hook.masked, "cap": hook.cap,
              "delivered": len(payload["instances"]), "count": payload["count"],
              "mask_sha256": hashlib.sha256(serialized).hexdigest(), "serialized_bytes": len(serialized),
              "candidate_sha256": hashlib.sha256(json.dumps(
                  [{k: x[k] for k in ("score", "box_xyxy", "category_id")} for x in payload["instances"]],
                  sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest(),
              "service_ms": (t5 - t0) * 1000, "decode_ms": (t1 - t0) * 1000,
              "resize_transfer_ms": (t2 - t1) * 1000, "forward_ms": (t3 - t2) * 1000,
              "restore_ms": (t4 - t3) * 1000, "encode_serialize_ms": (t5 - t4) * 1000,
              "runtime": {**observed, "input_shape": list(tensor.shape), "input_color": "RGB",
                          "native_masks_shape": native_shape, "native_masks_dtype": "uint8",
                          "empty_masks_retained": True, "high_level_predictor_parity": False}}
    # Preserve the complete lossless service payload so resumed quality rows can
    # verify the same byte digest; the driver-only candidate_id is not serialized.
    return {**record, **payload}, record


def preflight_cpu_units():
    """Toy forward only: tests the complete compressed-image/RLE path, not COCO AP."""
    api()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device = torch.device("cpu")
    # Lossless generated RGB fixture: first channel red, third blue; no real image.
    rgb = np.full((37, 59, 3), (231, 67, 19), dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    blob = encoded.tobytes()
    assert np.array_equal(decode(blob, rgb.shape[:2]), rgb)
    tensor, meta = preprocess(rgb, device)
    assert tensor.shape == (1, 3, 640, 640)
    assert torch.allclose(tensor[0, :, 320, 320], torch.tensor([231, 67, 19]) / 255)
    assert torch.allclose(tensor[0, :, 0, 0], torch.full((3,), 114 / 255))

    class Toy(torch.nn.Module):
        def forward(self, x):
            pred = torch.zeros((1, 116, 8400), device=x.device)
            for i in range(105):
                cx, cy = 20 + (i % 15) * 40, 140 + (i // 15) * 45
                pred[0, :4, i] = torch.tensor([cx, cy, 20, 20], device=x.device)
                pred[0, 4 + (i % 80), i] = .99 - i * .005
                pred[0, 84, i] = 0 if i == 0 else 1  # rank zero is a genuine empty mask
            proto = torch.zeros((1, 32, 160, 160), device=x.device)
            proto[:, 0] = 1
            return pred, ([torch.empty((1, 1, 1, 1))], pred[:, 84:], proto)

    toy, rows = Toy().eval(), {}
    cases = [(Arm("ref"), 100, 100), (Arm("early", 20), 20, 20), (Arm("late", 20), 100, 20),
             (Arm("score", threshold=.8), 39, 39), (Arm("dynamic"), 100, 100)]
    for arm, masked, delivered in cases:
        with service_arm(toy, arm) as hook:
            row, timing = measure_request(toy, hook, 7, blob, device, rgb.shape[:2])
        assert row["candidates"] == 100 and row["masked"] == masked and row["delivered"] == delivered
        assert timing["runtime"]["native_masks_shape"] == [masked, 37, 59]
        assert coco_mask.area({**row["instances"][0]["segmentation"],
                               "counts": row["instances"][0]["segmentation"]["counts"].encode()}) == 0
        assert abs(sum(timing[k] for k in ("decode_ms", "resize_transfer_ms", "forward_ms", "restore_ms",
                                          "encode_serialize_ms")) - timing["service_ms"]) < 1e-6
        rows[arm.mode] = row
    assert rows["late"]["instances"] == rows["ref"]["instances"][:20]
    keys = ("score", "box_xyxy", "category_id")
    assert all(a[k] == b[k] for a, b in zip(rows["early"]["instances"], rows["late"]["instances"]) for k in keys)
    # Validate official class-aware NMS independently, including strict base-score equality.
    pred = torch.zeros((1, 116, 7))
    pred[0, :4, :3] = torch.tensor([[100.], [100.], [20.], [20.]])
    pred[0, 4, 0], pred[0, 5, 1], pred[0, 4, 2] = .9, .8, .7
    pred[0, 6, 3] = MIN_SCORE
    kept = api()[3](pred, conf_thres=MIN_SCORE, iou_thres=NMS_IOU, agnostic=False, max_det=100, nc=80)[0]
    assert kept[:, 5].tolist() == [0, 1] and len(kept) == 2
    proto = torch.zeros((1, 32, 160, 160))
    empty_arrays, shape = restore(torch.empty((0, 38)), proto, meta)
    assert shape == [0, 37, 59] and encode(*empty_arrays, meta)["instances"] == []
    zero = torch.zeros((1, 38))
    zero[:, :4] = torch.tensor([[0., 0., 640., 640.]])
    zero[:, 4] = .9
    arrays, _ = restore(zero, proto, meta)
    assert not arrays[0].any()  # logits==0 must be false, not sigmoid>=.5
    return {"diagnostic_only": True, "experiment_completed": False, "fixture": "generated_lossless_RGB",
            "request_arm_cases": len(cases), "class_aware_nms_passed": True, "zero_and_empty_masks_passed": True,
            "observed_runtime": rows["ref"]["runtime"],
            "early_late_structural_match": True,
            "early_late_full_mask_match": rows["early"]["instances"] == rows["late"]["instances"]}


def cpu_forward_diagnostic():
    """One official-weight CPU forward on a generated RGB fixture; no dataset evaluation."""
    seed_backend(43, torch.device("cpu"), threads=2)
    model, weight_sha = build_model("yolo11n-seg", torch.device("cpu"))
    rgb = np.full((37, 59, 3), (231, 67, 19), dtype=np.uint8)
    ok, compressed = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    with service_arm(model, Arm("early", 10)) as hook:
        _, record = measure_request(model, hook, 0, compressed.tobytes(), torch.device("cpu"), (37, 59))
    return {"diagnostic_only": True, "experiment_completed": False, "fixture": "generated_lossless_RGB",
            "weights_sha256": weight_sha, "record": record}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--cpu-unit", action="store_true")
    group.add_argument("--cpu-forward", action="store_true")
    args = parser.parse_args()
    print(json.dumps(preflight_cpu_units() if args.cpu_unit else cpu_forward_diagnostic(), allow_nan=False))
