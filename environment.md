# Reference environment

The archived runs used Python 3.10.9 on Windows 10 (build 19045). Package versions
for the shared stack are in `requirements.txt`. CUDA wheels have to be installed
from the PyTorch channel that matches the local CUDA setup; the `+cu124` builds are
not available from the default PyPI index. This repository installs nothing.

## Two interpreters

The leaf, COCO Mask R-CNN and CPU-bridge measurements ran in the Anaconda
interpreter with torch 2.6.0+cu124, torchvision 0.21.0+cu124, numpy 2.2.6,
scipy 1.15.3, Pillow 9.4.0 and pycocotools 2.0.11.

The YOLO11n-seg deployment ran in a separate virtual environment so that its
dependency set could not disturb the other arms: ultralytics 8.3.228 with
opencv-python 4.10.0.84 on the same torch and torchvision builds and the same
numpy version. Both environments are recorded per run in the `versions` block of
`cap_placement/experiment_*/manifest.json`, where interpreter paths are reduced to
file names.

## Hardware

Every GPU measurement was taken on a single NVIDIA GeForce RTX 3090 (24 GB) with no
concurrent tenant, batch size one and FP32. Each run aborts if an external
`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` is present, and the YOLO runtime sets both TF32
flags off and records them in its session output. The CPU side of the processor
bridge used an Intel Core i9-10980XE with four intra-op threads.

Timing sessions are separate OS processes. `cap_placement/serial_queue_v4/frozen_queue.json` fixes
the job list and arm order before the run, and `status.json` records completion, so a
session can be matched to its attempt without the console transcripts.

## What runs without a GPU

`src/check_release_digests.py` uses only the standard library and needs no data, so
it confirms on any machine that the downloaded files match `MANIFEST.json`. The unit
tests under `tests/` are synthetic and need no media either.

`src/evaluate_budgets.py` holds the aggregation and prefix-comparison functions the
runners and verifiers share; it is imported, not run. `src/verify_leaf_results.py`
and `src/verify_timing_sessions.py` recompute the published tables from the raw
per-frame JSONL streams, which are not redistributed, so a full replay needs those
streams plus the original PhenoLeaf-TS media, the COCO val2017 images and
annotations, and the two public checkpoints described in `DATA_SOURCES.md`. Reading
the published tables and session digests needs no GPU and no media.
`src/prepare_pilot_inventory.py` is published so its hash can be checked against
`metadata/pilot_readiness.json`; running it needs the upstream audit inputs, which
neither repository redistributes.
