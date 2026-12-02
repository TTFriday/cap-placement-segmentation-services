# Output-side workload control in instance segmentation services

Measurement code, archived run outputs and verification reports for a study of
where an output cap belongs in an instance-segmentation service.

A cap limits how many instances a request delivers. It can be applied before
per-instance mask work, so that discarded candidates are never turned into masks,
or after that work is finished, so the service computes the same masks and throws
most of them away. Both positions return the same payload. They do not perform the
same amount of computation, which means the two comparisons answer different
questions: an early cap measured against an untrimmed service mixes avoided work
with a smaller response, while an early cap measured against a late cap at the same
value isolates the placement itself. This repository contains the paired
measurement for that distinction.

The study is written up as "Output-Cap Placement for Efficient Instance
Segmentation Services: A Paired Performance Study".

## Contents

- `src/`: service harnesses, arm runners, budget screening, offline pricing and
  independent verification programs. `src/check_release_digests.py` checks the
  package itself and runs anywhere; `src/prepare_pilot_inventory.py` is the
  data-audit program whose SHA-256 is recorded in `metadata/pilot_readiness.json`.
- `cap_placement/`: archived outputs of the paired cap-placement study, described
  below.
- `jrtip/baseline_pilot_v1/`: the checkpoint records of the leaf deployments, which
  the leaf runners and verifiers read. Carried over from the earlier release, see
  "Relation to the earlier release".
- `shared/pilot_inventory.csv`: development-role inventory with portable paths.
  The per-instance index `shared/pilot_instances.jsonl` that the leaf runners also
  read is derived from the upstream audit inputs and is not redistributed; its
  SHA-256 is recorded in `metadata/pilot_readiness.json`, so a reader with the
  dataset can confirm they are looking at the same inputs.
- `metadata/`: dataset audit and pilot-readiness records from the earlier stage.
- `tests/`: synthetic CPU checks; these are not scientific results.
- `THIRD_PARTY_NOTICES/`: the upstream dataset licence text kept for reference.
- `MANIFEST.json`, `MANIFEST.gitblob.sha1`, `SOURCE_MANIFEST.json`: per-file
  SHA-256 and Git blob SHA-1 checks, and original-to-published hashes.

## Relation to the earlier release

The stage-attribution and budget-pricing study on the same leaf workload is
published separately as
[`TTFriday/phenoleaf-latency-budgeting`](https://github.com/TTFriday/phenoleaf-latency-budgeting)
(commit `b0251f120f4321069fa4d458277ccbdfe903249e`). This repository is
self-contained: the fifteen files its programs read from that release -
`src/jrtip_pilot.py`, `src/mva_pilot.py`, `src/mva_model.py`, the inventory and its
provenance record, the `jrtip/baseline_pilot_v1/` checkpoint records, the two
`tests/test_jrtip*.py` files, the two `metadata/` reports and the dataset licence -
are copied in byte-for-byte, and each row of `SOURCE_MANIFEST.json` for them names
the originating repository and commit. Nothing else from that repository is needed
to read or check the numbers below.

## Cap-placement study

Five frozen deployments, one per row. Comparisons are always made inside a
deployment, never by ranking absolute accuracy or latency across models.

| ID | Deployment | Workload |
|----|------------|----------|
| A0 | leaf Mask R-CNN R50-FPN, 1,000 updates | PhenoLeaf-TS `V_SOURCE` + `V_SHIFT`, 2,947 frames |
| A1 | same architecture, 500 updates from the same trajectory | same frames, separate stream |
| B1 | torchvision COCO Mask R-CNN R50-FPN, official weights | COCO val2017, 1,000 calibration / 4,000 locked / 512 timed |
| B2 | YOLO11n-seg, official weights in an isolated Ultralytics 8.3.228 environment | same COCO roles |
| C | A0 weights on an Intel i9-10980XE (four threads) and on the GPU | shared leaf stream |

Within a deployment, class-aware native suppression and a score floor of 0.001
produce one score-sorted candidate list capped at 100. For image `x` let `n(x)` be
its length and `d_k(x) = min(k, n(x))` the delivered prefix. `ref` returns all
`n(x)` masks, `early` admits only the prefix to mask work, `late` generates and
restores all `n(x)` masks before trimming, and `score` is a matched-mean-work
control that only lowers the score floor. All arms encode only `d_k(x)` masks, at
batch size one, FP32 and a fixed 640-pixel input setting. Timing covers decoding,
preprocessing, transfers, inference, mask restoration, thresholding, run-length
encoding and serialisation of the same cached image bytes, in five
independent-process sessions per arm set with rotated arm order.

Candidate budgets come from one high-cap archive, are frozen before locked
evaluation, and are re-checked by direct inference so reconstruction error stays
separate from image-role differences.

## Numbers and where they come from

Each figure below was computed by a program under `src/` from the file named in the
last column, and the manuscript reads the same computed values from a generated
number ledger; none of them is transcribed by hand. Run directories are under
`cap_placement/`.

| Quantity | Value | Where to read it |
|----------|-------|------------------|
| A0 cap 20, early vs late | 66.437 % mean (sessions 65.77-67.24) | `cap_placement/experiment_leaf_timing_v3/timing_summary.json`: `deployments.leaf1000_cuda_strategy.all_sessions.paired_saving_percent_mean` and `..._range` |
| A0 cap 20, early vs `ref` | 69.45 % | same file: `1 - early20/ref` over `...configs.{ref,early20}.mean_ms` |
| A1 cap 20, early vs `ref` | 70.84 % | same file, deployment `leaf500_cuda_strategy` |
| B1 early vs late | 54.17 % (52.95-55.88) | `cap_placement/experiment_coco_v1_v4/timing_report.json`: `all_completed_sessions.early_saving_vs_late_percent` |
| B1 early vs `ref` | 58.04 % | same file: mean over `sessions[*].configurations.{ref,early}.mean_ms` |
| B2 early vs late | 0.79 % (-1.02-4.97) | `cap_placement/experiment_yolo_coco_v4/timing_report.json`: same key |
| B2 early vs `ref` | 37.20 % | same file: mean over `sessions[*].configurations.{ref,early}.mean_ms` |
| Mask AP loss of the early arm | 0.41-0.52 pp | `cap_placement/experiment_leaf_v1/leaf*_all_verified.json`: `direct.early20.delta_vs_ref.AP`; `cap_placement/experiment_coco_v1_v4/locked_evaluation.json` and `cap_placement/experiment_yolo_coco_v4/locked_evaluation.json`: `quality.early.delta_vs_ref_pp.AP` |
| C, early vs late | 66.786 % on GPU, 24.523 % on CPU | `cap_placement/experiment_leaf_timing_v3/timing_summary.json`, deployments `leaf1000_cuda_bridge` and `leaf1000_cpu_bridge` |

The YOLO11n-seg placement interval crosses zero. Its prototype masks make the
avoided per-instance work cheap, so moving the cap earlier is not reliably worth
anything there even though the same intervention saves 37 % against an untrimmed
service. The CPU column of the bridge keeps more milliseconds and gives back a
smaller fraction of a longer request.

## Verification

Two checks run from this package alone, on any machine, from the repository root:

```bash
python src/check_release_digests.py                 # every published file by SHA-256 and Git blob SHA-1
python -m unittest discover -s tests -p "test_jrtip*.py"
```

The digest checker recomputes the length and both hashes of every row in
`MANIFEST.json` and parses every JSON file it lists. The unit tests use synthetic
inputs; they do not open real media, train a model or evaluate locked roles.

`src/verify_leaf_results.py` and `src/verify_timing_sessions.py` are the
independent re-verification programs behind the tables above: they re-seal the
per-session files and recompute the aggregates from the raw prediction streams, and
they fail rather than warn. Replaying them needs the omitted JSONL streams, the
benchmark configuration and, where applicable, the media or checkpoint, so they
cannot run from this package alone; their arguments are shown by `--help`.

## Re-running

Each runner takes a phase as its first argument. The COCO programs go
`freeze, smoke, cal-infer, select, locked-infer, locked-eval, timing,
timing-report`, one directory per model:

```bash
python src/prepare_coco.py --help
python src/run_coco_budgets.py freeze       --out <dir> --prepared <prepared-coco-dir> --model b1
python src/run_coco_budgets.py timing-report --out <dir>
python src/run_yolo_coco.py   timing-report --out <dir>
python src/run_leaf_timing_v3.py session --out cap_placement/experiment_leaf_timing_v3 \
       --model leaf1000 --device cuda --family strategy --slot 1
```

`--help` on any program lists its phases and flags. GPU arms require the original
PhenoLeaf-TS media, the COCO val2017 images and annotations, and the two public
checkpoints described in `DATA_SOURCES.md`; a run refuses to start when the frozen
inputs, the role manifest or the recorded code digests do not match. The packaged
aggregates support offline inspection without any of that.

## What is not in the package

Per-frame prediction streams (about 250 MB of JSONL for the locked COCO roles),
dataset media, model checkpoints, interrupted attempts, smoke runs, console
transcripts and machine snapshots. `cap_placement/serial_queue_v4/frozen_queue.json`
and `status.json` record which jobs ran, in what order, and with which digests.
The internal study plan is not redistributed either, so a fresh `freeze` writes
`plan_sha256: null` while the archived manifests keep the digest of the plan as it
stood when those runs were made.

## Scope

Quality and timing describe the roles named above. `V_SHIFT` is previously used
development data, not an independent external test. Protected roles
(`C_POLICY`, `T_ID`, `T_GENO`, `T_EXT`) were never opened. Reported tail figures are
the arithmetic mean of within-session p95 values, from one shared GPU with no
concurrent tenants; they are not per-frame deadline guarantees. Identical delivered
prefixes do not imply identical mask pixels, and the observed cap-20 pixel
differences on the leaf workload are kept in the archive rather than smoothed over.
The published copies remove machine snapshots, embedded source-code dumps and local
absolute paths; these normalisation steps change file hashes but not any reported
value, and original and published hashes are listed in `SOURCE_MANIFEST.json`.

No code licence is granted by this repository. Third-party data and model artefacts
retain their own licences.
