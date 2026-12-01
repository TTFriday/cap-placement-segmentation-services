"""Create a conservative pilot view without altering the original audit or split."""
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT / 'shared'
QUARANTINE = {'Cvi-0__rep_05', 'Cvi-0__rep_45'}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    source = SHARED / 'data_inventory.csv'
    summary = json.loads((SHARED / 'audit_summary.json').read_text(encoding='utf-8'))
    verification = json.loads((SHARED / 'audit_verification.json').read_text(encoding='utf-8'))
    assert verification['status'] == 'PASS'
    assert verification['inventory_sha256'] == sha256(source)
    assert not summary['identity_audit']['unstable_suffix_plants']
    assert not summary['identity_audit']['path_or_suffix_failure_image_ids']
    collisions = summary['identity_audit']['cross_plant_suffix_collisions']
    collision_groups = {p for item in collisions for p in item['biological_plant_ids']}
    assert collision_groups == QUARANTINE, 'Unexpected ambiguity; stop for investigation.'
    rows = list(csv.DictReader(source.open(encoding='utf-8', newline='')))
    for r in rows:
        r['source_mask_status'] = r['mask_status']
        r['pilot_quarantine_reason'] = ''
        if r['biological_plant_id'] in QUARANTINE:
            assert r['split_role'] == 'TRAIN', 'Unexpected locked/development role in quarantine.'
            r['mask_status'] = 'quarantined_identity'
            r['pilot_quarantine_reason'] = 'shared pot suffix across distinct acquisition periods; independence unresolved'
    ready = SHARED / 'pilot_inventory.csv'
    corrected = SHARED / 'pilot_instances.jsonl'
    report_path = SHARED / 'pilot_readiness.json'
    if any(p.exists() for p in [ready, corrected, report_path]):
        raise FileExistsError('Versioned pilot inputs already exist; do not overwrite.')
    with ready.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    eligible = {int(r['image_id']): r for r in rows if r['mask_status'] == 'valid'}
    train_areas, train_relative, train_crowding = [], [], []
    changed = 0
    with (SHARED / 'instances.jsonl').open(encoding='utf-8') as original, corrected.open('w', encoding='utf-8') as dest:
        for line in original:
            frame = json.loads(line)
            instances = frame['instances']
            n = len(instances)
            if n > 1:
                centers = np.asarray([i['center_yx'] for i in instances], dtype=float)
                areas = np.asarray([i['area'] for i in instances], dtype=float)
                distance = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
                denominator = np.sqrt(areas)[:, None] + np.sqrt(areas)[None, :]
                ratio = distance / denominator
                np.fill_diagonal(ratio, np.inf)
                crowding = ratio.min(axis=1)
            else:
                crowding = np.full(n, np.inf)
            for i, new in zip(instances, crowding):
                old = i.get('crowding')
                if old is not None and abs(float(old) - float(new)) > 1e-12:
                    changed += 1
                i['crowding'] = float(new) if np.isfinite(new) else None
            dest.write(json.dumps(frame, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
            row = eligible.get(int(frame['image_id']))
            if row is not None and row['split_role'] == 'TRAIN':
                train_areas.extend(i['area'] for i in instances)
                train_relative.extend(i['relative_area'] for i in instances)
                train_crowding.extend(float(c) for c in crowding if np.isfinite(c))
    counts = {}
    for role in sorted({r['split_role'] for r in rows}):
        included = [r for r in rows if r['split_role'] == role and r['mask_status'] == 'valid']
        counts[role] = {'frames': len(included), 'plant_units': len({r['biological_plant_id'] for r in included})}
    remaining_suffixes = defaultdict(set)
    for r in eligible.values():
        remaining_suffixes[r['cultivation_suffix']].add(r['biological_plant_id'])
    assert all(len(ids) == 1 for ids in remaining_suffixes.values()), 'Unresolved suffix collision remains.'
    report = {
        'status': 'PASS_WITH_DOCUMENTED_P1_QUARANTINE', 'approved_for_training': True,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_inventory_sha256': sha256(source), 'pilot_inventory_sha256': sha256(ready),
        'pilot_instances_sha256': sha256(corrected), 'code_sha256': sha256(__file__),
        'quarantined_plant_units': sorted(QUARANTINE),
        'quarantined_frames': sum(r['mask_status'] == 'quarantined_identity' for r in rows),
        'counts_by_role': counts,
        'train_quantiles': {'relative_area_q25': float(np.quantile(train_relative, .25)),
                            'area_pixels_q25': float(np.quantile(train_areas, .25)),
                            'crowding_q25': float(np.quantile(train_crowding, .25))},
        'crowding_correction': {'definition': 'min_j(distance(center_i,center_j)/(sqrt(area_i)+sqrt(area_j)))',
                               'instances_changed_from_nearest_distance_proxy': changed},
        'protocol_amendment_before_any_training': [
            'Original audit and all data roles remain immutable. Two ambiguous TRAIN units are withheld from P1, not merged or reassigned.',
            'Training quantiles are recomputed only on the retained TRAIN inputs.',
            'Corrected crowding minimizes the normalized pair distance, as specified in the original MVA plan.',
            'Rotated/size-varying images remain suitable for segmentation; temporal area analysis must separately assess stable ROI.',
            'No locked-role model accuracy or sampling effects were inspected.'
        ],
        'limitations': ['Cultivation identity is supported by dataset structure and filenames, not independently measured biological identity.',
                        'Temporal physical scale calibration remains unverified; area results are conditional pixel-view analyses.',
                        'External KOMATSUNA validation is not yet performed.']
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
