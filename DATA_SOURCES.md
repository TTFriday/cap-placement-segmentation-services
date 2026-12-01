# Data and model sources

No source images, masks, label maps, model checkpoints or per-frame prediction
streams are redistributed here. The archived outputs are aggregate metrics, timing
records, role manifests and verification reports.

## PhenoLeaf-TS

`shared/pilot_inventory.csv` is a portable copy of the audited inventory. Its image
and label paths are relative to a separately obtained PhenoLeaf-TS data root; pixel
hashes, roles, timestamps, instance counts and quarantine annotations are unchanged.
The original inventory SHA-256 and the published SHA-256 are recorded in
`shared/inventory_provenance.json`.

The upstream dataset licence restricts redistribution of dataset files. Obtain the
media from the original source and follow its licence and citation requirements. The
leaf study uses the two development partitions only (2,947 frames: `V_SOURCE` with
1,737 frames from 31 plants and 15 genotypes, `V_SHIFT` with 1,210 frames from 24
plants and three genotypes). Locked roles (`C_POLICY`, `T_ID`, `T_GENO`, `T_EXT`)
appear in this package as metadata only and were not opened for selection or effect
analysis.

The leaf checkpoints are the outputs of the project's own training run at 500 and
1,000 optimiser updates on the development training role. They are not redistributed;
the records the runners read (`jrtip/baseline_pilot_v1/`) are carried into this
repository from the earlier release described in the README.

`src/prepare_pilot_inventory.py` is the program that turned the upstream audit
inventory into `shared/pilot_inventory.csv` and `metadata/pilot_readiness.json`: it
withholds the two quarantined plant units, recomputes the crowding measure for every
instance, and records the resulting inventory and instance digests in the readiness
report. It is published
verbatim so `metadata/pilot_readiness.json:code_sha256` still matches it. Running it
needs the upstream audit inputs (`shared/data_inventory.csv`, `shared/audit_summary.json`
and the full `shared/instances.jsonl`), which the dataset licence keeps out of both
repositories; the derived `shared/pilot_instances.jsonl` is therefore also absent, and
its digest lives in `pilot_readiness.json`.

## COCO val2017

Both COCO deployments use the official val2017 images and instance annotations.
Expected archive digests:

| File | Bytes | SHA-256 |
|------|-------|---------|
| `val2017.zip` | 815585330 | `4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05` |
| `annotations_trainval2017.zip` | 252907541 | `113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268` |
| `annotations/instances_val2017.json` | | `e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f` |

Each run verifies the complete image and annotation identities before use. The sorted
5,000 val2017 image identifiers are then split with seed 20261126 into 1,000
calibration images and 4,000 locked images, and a fixed 512-image timing stream is
drawn from the locked role and shared by its arms. The exact identifier lists are in
`cap_placement/experiment_coco_v1_v4/manifest.json` and
`cap_placement/experiment_yolo_coco_v4/manifest.json`, so a reader can reconstruct the
same roles without the images.

COCO is a standard public validation benchmark for pretrained models. That is not a
claim that the model authors never saw these images during training.

## Initialization weights

B1 uses the COCO Mask R-CNN ResNet-50-FPN weights shipped by torchvision. Expected
filename `maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth`, SHA-256
`bf2d0c1efbc936eeee2bc95a48e80ebc86b891f61b0106485937fc29f9315fc0`; set
`PHENOLEAF_COCO_WEIGHTS` or pass `--weights`. B2 uses the official Ultralytics
release asset `yolo11n-seg.pt`, 6182636 bytes, SHA-256
`55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152`. Neither file is
included. Both arms load the public weights without fine-tuning; B1 keeps
`FrozenBatchNorm2d` with `epsilon=0`.
