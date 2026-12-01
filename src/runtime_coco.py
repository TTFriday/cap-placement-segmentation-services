"""COCO-specific official model construction; frozen leaf runtime is untouched."""
from __future__ import annotations

import torch
from torchvision.models import resnet50
from torchvision.models.detection import MaskRCNN, maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
from torchvision.ops.misc import FrozenBatchNorm2d

from budget_runtime import *  # fixed runtime response and explicit per-mask contract
import budget_runtime as original


def build_model(model_id, device, *, alternative=None, expected_sha256=None):
    if model_id not in {'coco-v1', 'coco-v2'}:
        raise ValueError('This runtime is restricted to the two official COCO models')
    path = original.weights_path(model_id, alternative)
    actual = original.jp.file_sha256(path)
    if expected_sha256 and actual != expected_sha256:
        raise ValueError('Frozen checkpoint changed')
    if model_id == 'coco-v1':
        if actual != original.jp.COCO_V1_SHA256:
            raise ValueError('Official COCO-v1 SHA256 mismatch')
        backbone = _resnet_fpn_extractor(
            resnet50(weights=None, norm_layer=FrozenBatchNorm2d), trainable_layers=3)
        model = MaskRCNN(backbone, num_classes=91, box_detections_per_img=BASE_CAP,
                         box_score_thresh=MIN_SCORE)
        for module in model.modules():
            if isinstance(module, FrozenBatchNorm2d):
                module.eps = 0.0  # official torchvision legacy COCO-v1 convention
        assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in model.backbone.modules())
    else:
        if not actual.startswith('73cbd019'):
            raise ValueError('Official COCO-v2 checksum prefix mismatch')
        model = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None,
                                       box_detections_per_img=BASE_CAP, box_score_thresh=MIN_SCORE)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    # The original leaf framework also uses native ROIAlign. Same torchvision level
    # mapping and aligned=False operator; avoid determinism-triggered compiled fallback.
    for name in ('box_roi_pool', 'mask_roi_pool'):
        pool = getattr(model.roi_heads, name)
        native = jp.NativePool(pool.featmap_names, pool.output_size, pool.sampling_ratio,
                               canonical_scale=pool.canonical_scale, canonical_level=pool.canonical_level)
        setattr(model.roi_heads, name, native)
    if model.roi_heads.score_thresh != MIN_SCORE or model.roi_heads.detections_per_img != BASE_CAP:
        raise ValueError('Reference candidate contract differs')
    return model.to(device).eval(), actual
