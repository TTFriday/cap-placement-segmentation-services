"""Independent CPU-only evaluation of ordered output-cap JSONL streams.

Only explicit inputs are used. No inference, inventory discovery or leaf dataset
loading is performed here. AP keys report percentages (COCO's undefined -1 is
reported as None); leaf count MAE is in leaves.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from statistics import mean

DEV_ROLES = ("V_SOURCE", "V_SHIFT")
COUNT_SCORE = 0.5
AP_KEYS = ("AP", "AP50", "AP75")
LEAF_KEYS = (*AP_KEYS, "count_MAE")


def _integer(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}: {value!r}")
    return value


def _image_id(value):
    if (type(value) is int and value >= 0) or (type(value) is str and value.strip()):
        return value
    raise ValueError(f"invalid image_id: {value!r}")


def _number(value, field):
    try:
        if type(value) in (int, float) and math.isfinite(value):
            return value
    except OverflowError:
        pass
    raise ValueError(f"{field} must be a finite number: {value!r}")


def _category(instance, image_id):
    categories = [_integer(instance[key], key, 1) for key in ("category_id", "label") if key in instance]
    if categories:
        if len(set(categories)) != 1:
            raise ValueError("category_id and label disagree")
        return categories[0]
    if type(image_id) is str:
        return 1
    raise ValueError("COCO instance needs category_id or label (official COCO ID)")


def _count(instances):
    return sum(instance["score"] >= COUNT_SCORE for instance in instances)


def _index_rows(rows, name, *, check_output=False):
    indexed = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError(f"{name}: each row must be an object")
        image_id = _image_id(row.get("image_id"))
        if image_id in indexed:
            raise ValueError(f"{name}: duplicate image_id {image_id!r}")
        try:
            if "split_role" in row and row["split_role"] not in DEV_ROLES:
                raise ValueError("tagged rows must belong to V_SOURCE or V_SHIFT")
            candidates, masked, cap, count = (_integer(row.get(key), key)
                                               for key in ("candidates", "masked", "cap", "count"))
            instances = row.get("instances")
            if not isinstance(instances, list) or not len(instances) <= masked <= candidates:
                raise ValueError("expected instances list with len(instances) <= masked <= candidates")
            for rank, instance in enumerate(instances, 1):
                if not isinstance(instance, Mapping):
                    raise ValueError(f"instance at rank {rank} must be an object")
                if not 0 <= _number(instance.get("score"), "score") <= 1:
                    raise ValueError(f"score outside [0, 1] at rank {rank}")
                _category(instance, image_id)
                if "candidate_id" in instance:
                    _image_id(instance["candidate_id"])
                box = instance.get("box_xyxy")
                if not isinstance(box, (list, tuple)) or len(box) != 4:
                    raise ValueError(f"expected four xyxy coordinates at rank {rank}")
                x0, y0, x1, y1 = [_number(v, "box coordinate") for v in box]
                if x1 < x0 or y1 < y0:
                    raise ValueError(f"inverted box at rank {rank}")
                if not isinstance(instance.get("segmentation"), Mapping):
                    raise ValueError(f"expected RLE segmentation object at rank {rank}")
            if check_output and (len(instances) > cap or count != _count(instances)):
                raise ValueError("delivered length exceeds cap or count disagrees with score >= 0.5")
        except ValueError as exc:
            raise ValueError(f"{name} image {image_id!r}: {exc}") from exc
        indexed[image_id] = row
    return indexed


def _cap(row, cap_or_callable):
    if callable(cap_or_callable):
        scores = tuple(item["score"] for item in row["instances"])
        requested = cap_or_callable({"candidates": row["candidates"], "cap": row["cap"],
                                     "count": sum(s >= COUNT_SCORE for s in scores), "scores": scores})
    else:
        requested = cap_or_callable
    cap = _integer(requested, "requested cap")
    if cap > row["cap"]:
        raise ValueError(f"image {row['image_id']!r}: requested cap {cap} exceeds reference cap {row['cap']}")
    if len(row["instances"]) > row["cap"]:
        raise ValueError(f"image {row['image_id']!r}: reference has more delivered instances than its cap")
    return cap


def offline_prefix(rows, cap_or_callable):
    """Return new schema rows, slicing in recorded order and recomputing score >= 0.5 count.

    A callable receives only a dict of reference observables (candidates, cap,
    delivered scores tuple, and recomputed count); use a GT-free policy. A
    requested cap cannot exceed the archived reference cap. `masked` is
    min(reference masked, requested cap), an early-cap workload proxy, not a
    measurement. Kept instance objects are shared with the input.
    """
    output = []
    for row in _index_rows(rows, "reference").values():
        cap = _cap(row, cap_or_callable)
        instances = row["instances"][:cap]
        output.append(dict(image_id=row["image_id"], instances=instances, cap=cap,
                           candidates=row["candidates"], masked=min(cap, row["masked"]),
                           count=_count(instances)))
    return output


def _rle(segmentation, masks, expected_hw=None):
    """Check size and full run coverage before passing RLE to native mask code."""
    if not isinstance(segmentation, Mapping):
        raise ValueError("segmentation must be an RLE object")
    size = segmentation.get("size")
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        raise ValueError("RLE size must be [height, width]")
    h, w = (_integer(n, "RLE dimension", 1) for n in size)
    if expected_hw is not None and (h, w) != expected_hw:
        raise ValueError(f"RLE size {(h, w)} does not match image size {expected_hw}")
    pixels = h * w
    if pixels >= 2**31:
        raise ValueError("RLE exceeds supported image pixel count")
    counts = segmentation.get("counts")
    if isinstance(counts, (list, tuple)):
        runs = [_integer(n, "RLE run") for n in counts]
        if sum(runs) != pixels:
            raise ValueError("uncompressed RLE runs do not cover the image")
        return masks.frPyObjects({"size": [h, w], "counts": runs}, h, w)
    if not isinstance(counts, (str, bytes)):
        raise ValueError("RLE counts must be a run list or compressed ASCII")
    if isinstance(counts, str):
        counts = counts.encode("ascii")
    # COCO uses signed 5-bit chunks, then differences from the run two back
    # starting at the fourth run. Validate without allocating an image bitmap.
    total = n = shift = value = prev = prev2 = 0
    for ch in counts:
        code = ch - 48
        if not 0 <= code <= 63 or shift > 30:
            raise ValueError("invalid COCO compressed RLE")
        value |= (code & 31) << shift
        shift += 5
        if code & 32:
            continue
        if code & 16:
            value -= 1 << shift
        run = value + (prev2 if n > 2 else 0)
        total += run
        if run < 0 or total > pixels:
            raise ValueError("invalid COCO compressed RLE run length")
        prev2, prev = prev, run
        n += 1
        shift = value = 0
    if shift or total != pixels:
        raise ValueError("compressed RLE runs do not cover the image")
    return {"size": [h, w], "counts": counts}


def compare_prefix(reference, direct, cap_or_callable):
    """Compare prefix vs direct by image ID, then delivery rank (one-based).

    Missing/extra IDs and file order are separate diagnostics. Compare common
    ranks even on unequal-length images; unmatched ranks are not in the mask
    rate denominators. Equal-size masks get exact pixel XOR; size mismatches
    count as mask mismatches but contribute no pixel XOR. Boxes/scores are exact
    numeric comparisons with maximum absolute deltas. `outputs_identical`
    concerns delivered outputs only, not file order or reference/arm metadata.
    In particular, `masked` may differ between valid early and late arms.
    """
    from pycocotools import mask as masks

    refs = _index_rows(reference, "reference")
    observed = _index_rows(direct, "direct")
    missing = [key for key in refs if key not in observed]
    extra = [key for key in observed if key not in refs]
    totals = Counter(dict.fromkeys(("images_compared", "frames_with_length_mismatch",
                                    "frames_with_count_mismatch", "reference_count_field_mismatches",
                                    "direct_count_field_mismatches", "frames_with_cap_mismatch",
                                    "frames_with_candidates_mismatch", "instances_compared",
                                    "missing_instances", "extra_instances", "candidate_id_mismatches",
                                    "category_mismatches", "score_mismatches", "box_mismatches",
                                    "mask_mismatches", "mask_size_mismatches", "xor_pixels_total",
                                    "comparable_mask_pixels", "frames_fully_identical"), 0))
    max_score = max_box = max_xor = 0
    diagnostics = []
    for image_id, ref in refs.items():
        cap = _cap(ref, cap_or_callable)
        if image_id not in observed:
            continue
        row = observed[image_id]
        expected, actual = ref["instances"][:cap], row["instances"]
        count = _count(expected)
        length_bad = len(expected) != len(actual)
        count_bad = count != row["count"]
        ref_count_bad = ref["count"] != _count(ref["instances"])
        direct_count_bad = row["count"] != _count(actual)
        cap_bad = cap != row["cap"]
        candidates_bad = ref["candidates"] != row["candidates"]
        totals.update({"images_compared": 1, "frames_with_length_mismatch": length_bad,
                       "frames_with_count_mismatch": count_bad, "reference_count_field_mismatches": ref_count_bad,
                       "direct_count_field_mismatches": direct_count_bad, "frames_with_cap_mismatch": cap_bad,
                       "frames_with_candidates_mismatch": candidates_bad,
                       "missing_instances": max(0, len(expected) - len(actual)),
                       "extra_instances": max(0, len(actual) - len(expected))})
        rank_diffs = []
        for rank, (a, b) in enumerate(zip(expected, actual), 1):
            totals["instances_compared"] += 1
            score_diff = abs(a["score"] - b["score"])
            box_diff = max(abs(x - y) for x, y in zip(a["box_xyxy"], b["box_xyxy"]))
            max_score, max_box = max(max_score, score_diff), max(max_box, box_diff)
            fields = [field for field, diff in (
                ("candidate_id", a.get("candidate_id") != b.get("candidate_id")),
                ("category", _category(a, image_id) != _category(b, image_id)),
                ("score", score_diff), ("box", box_diff)) if diff]
            try:
                left, right = (_rle(item["segmentation"], masks) for item in (a, b))
            except ValueError as exc:
                raise ValueError(f"image {image_id!r}, rank {rank}: {exc}") from exc
            if left["size"] != right["size"]:
                totals["mask_size_mismatches"] += 1
                xor = None
            else:
                h, w = left["size"]
                totals["comparable_mask_pixels"] += h * w
                xor = 0
                if left["counts"] != right["counts"]:
                    intersection = int(masks.area(masks.merge([left, right], intersect=True)))
                    xor = int(masks.area(left)) + int(masks.area(right)) - 2 * intersection
                totals["xor_pixels_total"] += xor
                max_xor = max(max_xor, xor)
            if xor != 0:
                fields.append("mask")
            for field in fields:
                totals[f"{field}_mismatches"] += 1
            if fields:
                rank_diffs.append({"rank": rank, "fields": fields, "score_abs_diff": score_diff,
                                   "box_max_abs_diff": box_diff, "xor_pixels": xor})
        identical = not (length_bad or count_bad or direct_count_bad or rank_diffs)
        totals["frames_fully_identical"] += identical
        if not identical or ref_count_bad or cap_bad or candidates_bad:
            diagnostics.append(dict(image_id=image_id, expected_length=len(expected), direct_length=len(actual),
                                    expected_count=count, direct_count=row["count"],
                                    direct_recomputed_count=_count(actual), reference_count=ref["count"],
                                    reference_recomputed_count=_count(ref["instances"]), expected_cap=cap,
                                    direct_cap=row["cap"], reference_candidates=ref["candidates"],
                                    direct_candidates=row["candidates"], rank_differences=rank_diffs))
    pairs, pixels = totals["instances_compared"], totals["comparable_mask_pixels"]
    return dict(totals, reference_images=len(refs), direct_images=len(observed),
                missing_image_ids=missing, extra_image_ids=extra, image_id_order_matches=list(refs) == list(observed),
                outputs_identical=not (missing or extra) and totals["frames_fully_identical"] == len(refs),
                reference_masked_total=sum(r["masked"] for r in refs.values()),
                direct_masked_total=sum(r["masked"] for r in observed.values()),
                mask_mismatch_rate=totals["mask_mismatches"] / pairs if pairs else None,
                xor_pixel_fraction=totals["xor_pixels_total"] / pixels if pixels else None,
                xor_pixels_max=max_xor, max_score_abs_diff=max_score, max_box_abs_diff=max_box,
                differing_images=diagnostics)


def _check_ids(indexed, ids, id_type):
    ids = [_image_id(value) for value in ids]
    if not ids or any(type(value) is not id_type for value in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"expected nonempty, unique {id_type.__name__} evaluation IDs")
    expected = set(ids)
    missing = [key for key in ids if key not in indexed]
    extra = [key for key in indexed if key not in expected]
    if missing or extra:
        raise ValueError(f"row IDs differ from evaluation IDs: missing {len(missing)} {missing[:8]!r}; "
                         f"extra {len(extra)} {extra[:8]!r}")
    return ids


def _predictions(row, eval_id, valid_categories, hw, masks, unscoreable):
    """Yield scoreable COCO records and count the detections that cannot be scored.

    A detector trained on the full COCO label space emits the official IDs, ten of which
    name categories the segmentation benchmark does not evaluate.  Those detections are
    real work -- they hold a slot in the delivered list and their masks are generated --
    but no ground truth can match them, so they are counted and left out of the records.
    An ID outside the COCO space altogether is a mapping bug and still stops the run.
    """
    for rank, instance in enumerate(row["instances"], 1):
        try:
            category = _category(instance, row["image_id"])
            if category not in valid_categories:
                if not 1 <= category <= 91:
                    raise ValueError(f"unknown category {category}")
                counts = unscoreable["by_category"]
                counts[category] = counts.get(category, 0) + 1
                unscoreable["images"].add(eval_id)
                continue
            # No bbox field: COCO.loadRes must derive areas from the delivered mask.
            yield dict(image_id=eval_id, category_id=category, score=instance["score"],
                       segmentation=_rle(instance["segmentation"], masks, hw))
        except ValueError as exc:
            raise ValueError(f"image {row['image_id']!r}, rank {rank}: {exc}") from exc


def _mask_ap(gt, predictions, ids):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with redirect_stdout(StringIO()):
        if predictions:
            dt = gt.loadRes(predictions)
        else:
            # loadRes([]) indexes the first element in common pycocotools versions.
            dt = COCO()
            dt.dataset = {"images": gt.dataset["images"], "categories": gt.dataset["categories"],
                          "annotations": []}
            dt.createIndex()
        evaluator = COCOeval(gt, dt, "segm")
        evaluator.params.imgIds = list(ids)
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {name: float(stat * 100) if stat >= 0 else None
            for name, stat in zip(AP_KEYS, evaluator.stats[:3])}


def aggregate_coco(annotation_path, rows, ids):
    """Official COCO segm AP/AP50/AP75 (%) at maxDets=100 for exactly `ids`.

    Every ID needs one delivery row, including images with no predictions.
    Category IDs are official IDs, not remapped model indices. Ground-truth
    crowd/ignore handling is delegated unchanged to pycocotools. Undefined AP
    (no evaluable positives) is None, distinct from zero with no detections.
    Detections in COCO IDs the benchmark does not evaluate are excluded from the
    records and reported under "unscoreable", so the count stays in the artefact.
    """
    from pycocotools import mask as masks
    from pycocotools.coco import COCO

    indexed = _index_rows(rows, "predictions", check_output=True)
    ids = _check_ids(indexed, ids, int)
    with redirect_stdout(StringIO()):
        gt = COCO(str(annotation_path))
    unknown = [key for key in ids if key not in gt.imgs]
    if unknown:
        raise ValueError(f"evaluation IDs absent from COCO annotations: {unknown[:8]!r}")
    categories = set(gt.cats)
    predictions = []
    unscoreable = {"by_category": {}, "images": set()}
    for key in ids:
        image = gt.imgs[key]
        predictions.extend(_predictions(indexed[key], key, categories, (image["height"], image["width"]),
                                        masks, unscoreable))
    result = _mask_ap(gt, predictions, ids)
    result["unscoreable"] = {"instances": sum(unscoreable["by_category"].values()),
                             "images": len(unscoreable["images"]),
                             "by_category": {str(k): v for k, v in sorted(unscoreable["by_category"].items())}}
    return result


def aggregate_leaf(rows, dev_frames, load_masks):
    """Adapt the de novo JRTIP verifier to a preselected dev-only manifest.

    Each manifest frame needs image_id (str), split_role, genotype,
    biological_plant_id, height and width. `load_masks(frame)` returns all its
    GT masks as COCO RLE (no background entry); called only after all manifest
    roles and delivery IDs pass validation. Pass the original selected frame
    order for tie handling. No inventory, image or label paths are opened here.

    AP is pooled per (role, genotype); count MAE averages frames within plants,
    then plants within genotypes. Genotypes are equally weighted within role;
    equal_domain_macro weights both roles equally, or is None for a single role.
    Like the old leaf verifier, a group with no GT has zero AP.
    """
    from pycocotools import mask as masks
    from pycocotools.coco import COCO

    indexed = _index_rows(rows, "predictions", check_output=True)
    groups = defaultdict(list)
    ids = []
    for frame in dev_frames:
        role = frame.get("split_role")
        if role not in DEV_ROLES:
            raise ValueError(f"leaf manifest role {role!r} is not V_SOURCE or V_SHIFT")
        if "mask_status" in frame and str(frame["mask_status"]).lower() != "valid":
            raise ValueError("leaf manifest must contain only valid frames")
        for key in ("genotype", "biological_plant_id"):
            if not isinstance(frame.get(key), str) or not frame[key].strip():
                raise ValueError(f"leaf frame needs a nonempty {key}")
        for key in ("height", "width"):
            _integer(frame.get(key), key, 1)
        ids.append(frame.get("image_id"))
        groups[role, frame["genotype"]].append(frame)
    _check_ids(indexed, ids, str)
    for (role, _), frames in groups.items():
        for frame in frames:
            row = indexed[frame["image_id"]]
            if row.get("split_role", role) != role:
                raise ValueError(f"role mismatch for leaf image {frame['image_id']!r}")

    per_genotype = {}
    for (role, genotype), frames in sorted(groups.items()):
        images, annotations, predictions = [], [], []
        unscoreable = {"by_category": {}, "images": set()}
        errors_by_plant = defaultdict(list)
        for eval_id, frame in enumerate(frames, 1):
            key = frame["image_id"]
            h, w = frame["height"], frame["width"]
            row = indexed[key]
            predictions.extend(_predictions(row, eval_id, {1}, (h, w), masks, unscoreable))
            images.append({"id": eval_id, "height": h, "width": w})
            gt_count = 0
            for segmentation in load_masks(frame):
                try:
                    rle = _rle(segmentation, masks, (h, w))
                except ValueError as exc:
                    raise ValueError(f"leaf GT image {key!r}: {exc}") from exc
                annotations.append(dict(id=len(annotations) + 1, image_id=eval_id, category_id=1,
                                        segmentation=rle, area=int(masks.area(rle)), iscrowd=0))
                gt_count += 1
            errors_by_plant[frame["biological_plant_id"]].append(abs(row["count"] - gt_count))
        if unscoreable["by_category"]:
            raise ValueError(f"leaf deployment delivered {unscoreable['by_category']}, "
                             "but it evaluates a single category")
        gt = COCO()
        gt.dataset = dict(images=images, annotations=annotations, categories=[{"id": 1, "name": "leaf"}])
        with redirect_stdout(StringIO()):
            gt.createIndex()
        ap = _mask_ap(gt, predictions, range(1, len(frames) + 1)) if annotations else dict.fromkeys(AP_KEYS, 0.0)
        per_genotype.setdefault(role, {})[genotype] = dict(
            ap, count_MAE=float(mean(mean(errors) for errors in errors_by_plant.values())),
            plants=len(errors_by_plant), frames=len(frames), gt_instances=len(annotations))
    role_macro = {role: {key: float(mean(group[key] for group in genotypes.values())) for key in LEAF_KEYS}
                  for role, genotypes in per_genotype.items()}
    equal = ({key: float(mean(role_macro[role][key] for role in DEV_ROLES)) for key in LEAF_KEYS}
             if all(role in role_macro for role in DEV_ROLES) else None)
    return dict(per_genotype=per_genotype, role_macro=role_macro, equal_domain_macro=equal)


def read_jsonl(path):
    """Read UTF-8 rows; full schema validation happens in the evaluators."""
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_no}: {exc}") from exc
