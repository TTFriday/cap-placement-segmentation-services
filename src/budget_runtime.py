"""Matched-output service runner for the Computing replication, batch size one.

Original project imports are read-only. Nothing downloads or runs on import.
The cap-100 candidate list is the shared upstream contract, not uncapped NMS.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
import time
from dataclasses import dataclass

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn, maskrcnn_resnet50_fpn_v2
from src import jrtip_pilot as jp

BASE_CAP, MIN_SCORE, COUNT_SCORE, MASK_THRESHOLD = 100, .001, .5, .5
RUN = ROOT / "jrtip" / "baseline_pilot_v1"
SHARED = ROOT / "shared"
V1 = Path.home() / ".cache/torch/hub/checkpoints/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth"
MODEL_IDS = ("leaf1000", "leaf500", "coco-v1", "coco-v2")


@dataclass(frozen=True)
class Arm:
    mode: str
    cap: int = BASE_CAP
    threshold: float = MIN_SCORE

    def __post_init__(self):
        if self.mode not in {"ref", "early", "late", "score", "dynamic"}:
            raise ValueError(f"Unknown arm: {self.mode}")
        if not 1 <= self.cap <= BASE_CAP or not MIN_SCORE <= self.threshold <= 1:
            raise ValueError("Invalid cap/threshold")
        if self.mode in {"ref", "score", "dynamic"} and self.cap != BASE_CAP:
            raise ValueError("Only static early/late modes accept a non-reference cap")
        if self.mode != "score" and self.threshold != MIN_SCORE:
            raise ValueError("Score threshold is only adjustable for the score-only control")


class BudgetHook:
    """Choose which ordered proposals actually reach the mask head."""
    def __init__(self, model, arm: Arm):
        self.roi = model.roi_heads
        self.arm = arm
        self.original = self.roi.postprocess_detections
        self.candidates = self.masked = self.cap = None

    def __call__(self, *args, **kwargs):
        boxes, scores, labels = self.original(*args, **kwargs)
        if len(scores) != 1:
            raise RuntimeError("This implementation is batch-one only")
        box, score, label = boxes[0], scores[0], labels[0]
        n = int(score.numel())
        a = self.arm
        self.candidates = n
        self.cap = a.cap
        if a.mode == "score":
            # Sorted by descending score after NMS; the boolean slice does not reorder.
            ids = score >= a.threshold
        else:
            if a.mode == "dynamic":
                self.cap = min(BASE_CAP, max(15, int((score >= COUNT_SCORE).sum().item()) + 10))
            cut = self.cap if a.mode in {"early", "dynamic"} else BASE_CAP
            ids = slice(0, cut)
        box, score, label = box[ids], score[ids], label[ids]
        self.masked = int(score.numel())
        return [box], [score], [label]

    @contextmanager
    def installed(self):
        namespace = self.roi.__dict__
        existed = "postprocess_detections" in namespace
        prior = namespace.get("postprocess_detections")
        self.roi.postprocess_detections = self
        try:
            yield self
        finally:
            if existed:
                self.roi.postprocess_detections = prior
            else:
                del self.roi.postprocess_detections


def weights_path(model_id, alternative=None):
    if model_id in {"leaf1000", "leaf500"}:
        return RUN / ("checkpoint_001000.pt" if model_id == "leaf1000" else "checkpoint_000500.pt")
    if model_id == "coco-v1":
        return V1
    if model_id == "coco-v2" and alternative:
        return Path(alternative)
    raise ValueError("coco-v2 requires a separately staged, verified path")


def build_model(model_id, device, *, alternative=None, expected_sha256=None):
    path = weights_path(model_id, alternative)
    actual = jp.file_sha256(path)
    if expected_sha256 and actual != expected_sha256:
        raise ValueError(f"Checkpoint differs from the frozen manifest: {model_id}")
    if model_id == "leaf1000":
        best = json.loads((RUN / "best.json").read_text(encoding="utf-8"))
        if best["optimizer_step"] != 1000 or actual != best["checkpoint_sha256"]:
            raise ValueError("Selected historical checkpoint changed")
    if model_id.startswith("leaf"):
        # Original trusted local checkpoints also store optimizer/RNG state.
        state = torch.load(path, map_location="cpu", weights_only=False)
        expected_step = 1000 if model_id == "leaf1000" else 500
        if state["optimizer_step"] != expected_step or not state["evaluation_complete"]:
            raise ValueError("Leaf checkpoint must be from the completed declared step")
        model = jp.build_jp_detector(seed=43)
        model.load_state_dict(state["model"], strict=True)
    else:
        if model_id == "coco-v1" and actual != jp.COCO_V1_SHA256:
            raise ValueError("Official COCO v1 checksum mismatch")
        if model_id == "coco-v2" and not actual.startswith("73cbd019"):
            raise ValueError("Official COCO v2 weight hash prefix mismatch")
        ctor = maskrcnn_resnet50_fpn if model_id == "coco-v1" else maskrcnn_resnet50_fpn_v2
        model = ctor(weights=None, weights_backbone=None, box_detections_per_img=BASE_CAP,
                     box_score_thresh=MIN_SCORE)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        if model_id == "coco-v1":
            from torchvision.ops.misc import FrozenBatchNorm2d
            for module in model.modules():
                if isinstance(module, FrozenBatchNorm2d):
                    module.eps = 0.0  # mirrors the official COCO-v1 weights constructor
    if model.roi_heads.detections_per_img != BASE_CAP or model.roi_heads.score_thresh != MIN_SCORE:
        raise RuntimeError("Upstream reference cap or base threshold not shared")
    return model.to(device).eval(), actual


def restore(output, meta, late_cap=None):
    """Restore/threshold all admitted masks, then perform any late cap before RLE."""
    h, w = meta["original_hw"]
    probs = output["masks"].float()
    if tuple(probs.shape[-2:]) != tuple(meta["scaled_hw"]):
        raise ValueError("Model output not at scaled input size")
    if len(probs):
        probs = F.interpolate(probs, (h, w), mode="bilinear", align_corners=False)[:, 0].cpu()
    else:
        probs = torch.empty((0, h, w), dtype=torch.float32)
    masks = (probs >= MASK_THRESHOLD).numpy()
    scores = output["scores"].float().cpu()
    boxes = output["boxes"].float().cpu() / torch.tensor(meta["scale_xy"] * 2)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, h)
    labels = output["labels"].cpu()
    take = slice(0, late_cap)
    return masks[take], scores[take], boxes[take], labels[take]


def encode(masks, scores, boxes, labels, meta, *, leaf):
    instances = []
    for mask, score, box, label in zip(masks, scores.tolist(), boxes.tolist(), labels.tolist()):
        if score < MIN_SCORE or (leaf and label != 1):
            raise ValueError("Unexpected category or score after the frozen candidate filter")
        row = {"score": score, "box_xyxy": box, "segmentation": jp.encode_mask(mask)}
        if not leaf:
            row["category_id"] = int(label)  # stock COCO detector uses COCO IDs incl. gaps
        instances.append(row)
    return {"original_hw": meta["original_hw"], "geometry": meta, "instances": instances,
            "count": sum(x["score"] >= COUNT_SCORE for x in instances), "ap_score_threshold": MIN_SCORE,
            "count_score_threshold": COUNT_SCORE, "mask_threshold": MASK_THRESHOLD}


@contextmanager
def service_arm(model, arm):
    with BudgetHook(model, arm).installed() as hook, jp.no_second_resize(model):
        yield hook


@torch.inference_mode()
def measure_request(model, hook, image_id, blob, device, expected_hw, *, leaf, long_edge=640):
    jp.sync(device)
    t0 = time.perf_counter()
    rgb = jp.decode(blob, expected_hw)
    t1 = time.perf_counter()
    scaled, meta = jp.resize_long(rgb, long_edge)
    scaled = scaled.to(device)
    jp.sync(device)
    t2 = time.perf_counter()
    output = model([scaled])[0]
    jp.sync(device)
    t3 = time.perf_counter()
    if len(output["scores"]) != hook.masked:
        raise ValueError("Mask count does not match the post-NMS admission record")
    arrays = restore(output, meta, hook.cap if hook.arm.mode == "late" else None)
    t4 = time.perf_counter()
    payload = encode(*arrays, meta, leaf=leaf)
    # Match the actual response contract: policy traces are NOT in the service response.
    serialized = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
    jp.sync(device)
    t5 = time.perf_counter()
    record = {"image_id": image_id, "candidates": hook.candidates, "masked": hook.masked,
              "cap": hook.cap, "delivered": len(payload["instances"]), "count": payload["count"],
              "mask_sha256": hashlib.sha256(serialized).hexdigest(), "serialized_bytes": len(serialized),
              "service_ms": (t5-t0)*1000, "decode_ms": (t1-t0)*1000,
              "resize_transfer_ms": (t2-t1)*1000, "forward_ms": (t3-t2)*1000,
              "restore_ms": (t4-t3)*1000, "encode_serialize_ms": (t5-t4)*1000}
    return {**record, "instances": payload["instances"]}, record


def preflight_cpu_units():
    # No RGB, checkpoint, or CUDA access: check selection and mask-tail semantics.
    class MockRoi:
        def postprocess_detections(self):
            scores = torch.linspace(.99, .01, 5)
            return [torch.arange(20).view(-1, 4)], [scores], [torch.ones(5, dtype=torch.int64)]
    class Mock:
        roi_heads = MockRoi()
    fake = Mock()
    cases = [(Arm("ref"), 5), (Arm("early", 2), 2), (Arm("late", 2), 5),
             (Arm("score", threshold=.5), 3), (Arm("dynamic"), 5), (Arm("early", 30), 5)]
    for arm, expected in cases:
        with BudgetHook(fake, arm).installed() as hook:
            boxes, scores, labels = fake.roi_heads.postprocess_detections()
            assert hook.candidates == 5 and hook.masked == expected
            assert len(boxes[0]) == len(scores[0]) == len(labels[0]) == expected
            assert torch.equal(boxes[0], torch.arange(4*expected).view(-1, 4))
        assert "postprocess_detections" not in vars(fake.roi_heads)
    meta = {"original_hw": [6, 8], "scaled_hw": [3, 4], "scale_xy": [.5, .5]}
    outs = {"masks": torch.arange(60).view(5, 1, 3, 4).float() / 59,
            "labels": torch.ones(5, dtype=torch.int64), "scores": torch.linspace(.9, .1, 5),
            "boxes": torch.tensor([[0., 0., 2., 3.]] * 5)}
    early = {k: v[:2] for k, v in outs.items()}
    enc_e = encode(*restore(early, meta), meta, leaf=True)
    enc_l = encode(*restore(outs, meta, late_cap=2), meta, leaf=True)
    assert enc_l == enc_e and len(enc_e["instances"]) == 2
    encoded_empty = encode(*restore({k: v[:0] for k, v in outs.items()}, meta, late_cap=2), meta, leaf=True)
    assert not encoded_empty["instances"] and encoded_empty["count"] == 0
    return {"selection_cases": len(cases), "same_output_restore_cases": 2, "diagnostic_only": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-unit", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(preflight_cpu_units()))
