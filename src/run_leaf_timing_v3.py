"""Versioned, verification-gated matched-candidate timing. Frozen quality code stays untouched."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time
import uuid

sys.dont_write_bytecode = True
import numpy as np
import torch
import budget_runtime as rt
import run_leaf_budgets as leaf
from evaluate_budgets import compare_prefix
from resource_guard import check_compute_idle

HERE = Path(__file__).resolve().parent
MODELS = ('leaf1000', 'leaf500')
_BACKEND_SEEDED = False
FAMILIES = {'bridge': ('ref', 'early20', 'late20'),
            'strategy': ('ref', 'early20', 'late20', 'score', 'early16', 'dynamic')}


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def write(p, value):
    leaf.dump(p, value)


def source_identity():
    names = ('run_leaf_timing_v3.py', 'resource_guard.py', 'budget_runtime.py', 'run_leaf_budgets.py',
             'evaluate_budgets.py', 'verify_leaf_results.py')
    return {str(HERE/n): leaf.sha(HERE/n) for n in names}


def eligibility(qroot, model):
    report_path = qroot/f'{model}_all_verified.json'
    report = read(report_path)
    if not report['historical_reproduced_at_1e_7']:
        raise ValueError(f'Historical quality reference not reproduced: {model}')
    comparisons = {}
    structural = ('frames_with_length_mismatch', 'frames_with_count_mismatch', 'reference_count_field_mismatches',
                  'direct_count_field_mismatches', 'frames_with_candidates_mismatch', 'category_mismatches',
                  'score_mismatches', 'box_mismatches', 'missing_instances', 'extra_instances', 'mask_size_mismatches')
    for arm, row in report['direct'].items():
        if 'prefix_validation' in row:
            val = row['prefix_validation']; comp = val['delivery_comparison']
            if not val['AP_error_at_most_0_05_pp'] or any(comp[key] for key in structural):
                raise ValueError(f'Failed full-stream candidate/quality verification: {model}/{arm}')
            comparisons[arm] = {'exact_masks': comp['outputs_identical'], 'mask_mismatches': comp['mask_mismatches'],
                                'xor_pixels': comp['xor_pixels_total'], 'AP_error_pp': val['offline_minus_direct']['AP']}
    threshold = read(qroot/f'{model}_score_threshold.json')
    reference = qroot/f'{model}_ref_quality.jsonl'
    if threshold['reference_sha256'] != leaf.sha(reference):
        raise ValueError('Unbound threshold selection')
    raw = {}
    for arm in ('ref', *report['direct']):
        path = qroot/f'{model}_{arm}_quality.jsonl'
        done = read(path.with_suffix('.done.json'))
        if done['n'] != 2947 or done['sha256'] != leaf.sha(path):
            raise ValueError(f'Quality completion record mismatch {path}')
        raw[arm] = done['sha256']
    # Reconstruct score-only calibration from the recorded reference, no GT selection.
    _, by_id = leaf.check_frozen(qroot)
    source_scores = []
    for line in reference.open(encoding='utf-8'):
        r = json.loads(line)
        if by_id[r['image_id']]['split_role'] == 'V_SOURCE':
            source_scores.append([x['score'] for x in r['instances']])
    target = float(np.mean([min(20,len(x)) for x in source_scores]))
    grid = [(t, float(np.mean([sum(s>=t for s in scores) for scores in source_scores]))) for t in leaf.THRESHOLDS]
    selected, value = min(grid, key=lambda pair:(abs(pair[1]-target),pair[0]))
    if selected != threshold['threshold'] or abs(value-threshold['matched_mean_masked'])>1e-10:
        raise ValueError('Threshold artifact does not rederive from its calibration stream')
    # Check that the actual score-only stream corresponds to this threshold rather
    # than trusting an unbound policy file from the earlier producer.
    threshold_f32 = float(np.float32(selected))
    with (qroot/f'{model}_score_quality.jsonl').open(encoding='utf-8') as direct:
        for baseline_line, direct_line in zip(reference.open(encoding='utf-8'), direct):
            baseline, observed = json.loads(baseline_line), json.loads(direct_line)
            expected = [x for x in baseline['instances'] if x['score'] >= threshold_f32]
            if baseline['image_id'] != observed['image_id'] or len(expected) != len(observed['instances']):
                raise ValueError('Actual score-control stream uses a different policy')
            if any({k:v for k,v in a.items() if k!='segmentation'} !=
                   {k:v for k,v in b.items() if k!='segmentation'}
                   for a,b in zip(expected,observed['instances'])):
                raise ValueError('Score-control candidates differ from reference')
    return {'report_sha256':leaf.sha(report_path),'report_path':str(report_path),'streams':raw,
            'threshold_path':str(qroot/f'{model}_score_threshold.json'),
            'threshold_sha256':leaf.sha(qroot/f'{model}_score_threshold.json'),
            'threshold':selected,'full_stream_prefix_comparisons':comparisons}


def freeze(out, qroot):
    old, by_id = leaf.check_frozen(qroot)
    labels = {}
    for iid, row in by_id.items():
        if row['split_role'] not in leaf.ROLES:
            raise PermissionError('Protected role in evaluation manifest')
        actual = leaf.sha(Path(row['label_path']))
        if not row.get('label_sha256') or actual != row['label_sha256']:
            raise ValueError(f'Source label file changed: {iid}')
        labels[iid] = actual
    out.mkdir(parents=True, exist_ok=True)
    data = {'schema':'computing-leaf-timing-v3','source_sha256':source_identity(),
            'quality_root':str(qroot),'quality_manifest_sha256':leaf.sha(qroot/'manifest.json'),
            'models':{model:eligibility(qroot,model) for model in MODELS},'label_sha256':labels,
            'versions':rt.jp.versions(),'matrix':{k:list(v) for k,v in FAMILIES.items()},
            'warmup':50,'sessions':5,'threads':4,'precision':'FP32','long_edge':640,
            'comparison':'same retained candidates; exact mask agreement and quality deltas reported independently',
            'CPU_limit_seconds':7200,'CPU_capacity_projection':'mean of sampled requests times 15*(n+50)'}
    write(out/'manifest.json',data)
    print(json.dumps({'frozen':str(out/'manifest.json'),'verified_label_files':len(labels)}),flush=True)


def checked(out):
    m=read(out/'manifest.json')
    if m['source_sha256'] != source_identity() or m['versions'] != rt.jp.versions():
        raise ValueError('Timing code/backend changed after freeze')
    qroot=Path(m['quality_root'])
    if leaf.sha(qroot/'manifest.json') != m['quality_manifest_sha256']:
        raise ValueError('Quality manifest changed')
    old, by_id=leaf.check_frozen(qroot)
    for model,row in m['models'].items():
        if leaf.sha(Path(row['threshold_path'])) != row['threshold_sha256'] or leaf.sha(Path(row['report_path'])) != row['report_sha256']:
            raise ValueError('Verified policy/report changed')
    return m,old,by_id


def policy(m,model,name):
    if name=='score':return rt.Arm('score',threshold=m['models'][model]['threshold'])
    return leaf.infer_arm(name)


def setup(m,old,model,device):
    global _BACKEND_SEEDED
    device=torch.device(device)
    if device.type=='cuda':check_compute_idle()
    if not _BACKEND_SEEDED:
        rt.jp.seed_backend(43,device)
        _BACKEND_SEEDED=True
    else:
        # PyTorch inter-op threads may only be configured once per process. The
        # capacity diagnostic uses CPU then CUDA in this same process; reset RNGs
        # for its second model without reconfiguring inter-op threads.
        random.seed(43)
        np.random.seed(43)
        torch.manual_seed(43)
        if device.type=='cuda':torch.cuda.manual_seed_all(43)
    torch.set_num_threads(m['threads'])
    net,digest=rt.build_model(model,device,expected_sha256=old['weights'][model])
    return net,device,digest


def request(net,hook,iid,blob,by_id,dev):
    row=by_id[iid]
    return rt.measure_request(net,hook,iid,blob,dev,(row['height'],row['width']),leaf=True)


def capacity(out):
    m,old,by_id=checked(out)
    if (out/'capacity.json').exists():return
    ids=old['timing_ids']['256'][:4]
    blobs={iid:rt.jp.input_bytes(by_id[iid]) for iid in ids}
    outputs={};samples={}
    for name in ('cpu','cuda'):
        net,dev,digest=setup(m,old,'leaf1000',name)
        outputs[name]={};samples[name]={}
        for arm in FAMILIES['bridge']:
            with rt.service_arm(net,policy(m,'leaf1000',arm)) as hook:
                for iid in ids[:2]:request(net,hook,iid,blobs[iid],by_id,dev)
                rows=[request(net,hook,iid,blobs[iid],by_id,dev)[0] for iid in ids]
            outputs[name][arm]=rows
            samples[name][arm]=leaf.summarize_rows(rows)
        del net
        if dev.type=='cuda':torch.cuda.empty_cache()
    # Cross-backend output comparison; not an assertion of identical floats or masks.
    cross=compare_prefix(outputs['cpu']['early20'],outputs['cuda']['early20'],20)
    cpu_average=statistics.mean(samples['cpu'][x]['mean_ms'] for x in FAMILIES['bridge'])/1000
    projection=cpu_average*15*(256+m['warmup'])
    n=128 if projection>m['CPU_limit_seconds'] else 256
    write(out/'capacity.json',{'manifest_sha256':leaf.sha(out/'manifest.json'),'diagnostic_only':True,
          'ids':ids,'samples':samples,'CPU_projected_256_seconds':projection,'timing_frames':n,
          'cpu_cuda_output_comparison':cross,'cpu_cuda_outputs_identical_on_sample':cross['outputs_identical']})
    print(json.dumps({'capacity_complete':True,'timing_frames':n,'CPU_projection_s':projection}),flush=True)


def session(out,model,device_name,family,slot):
    m,old,by_id=checked(out)
    capacity_record=read(out/'capacity.json')
    if capacity_record['manifest_sha256'] != leaf.sha(out/'manifest.json'):
        raise ValueError('Wrong capacity identity')
    if device_name=='cpu' and (model!='leaf1000' or family!='bridge'):
        raise ValueError('CPU is restricted to original-checkpoint hardware bridge')
    tag=f'{model}_{device_name}_{family}_session{slot}'
    dest=out/(tag+'.json')
    identity={'manifest_sha256':leaf.sha(out/'manifest.json'),'capacity_sha256':leaf.sha(out/'capacity.json'),
              'model':model,'device':device_name,'family':family,'slot':slot,
              'policy_threshold_sha256':m['models'][model]['threshold_sha256']}
    if dest.exists():
        if read(dest)['identity']!=identity:raise ValueError('Completed timing identity differs')
        return
    n=capacity_record['timing_frames'];ids=old['timing_ids'][str(n)]
    blobs={iid:rt.jp.input_bytes(by_id[iid]) for iid in ids}
    net,dev,digest=setup(m,old,model,device_name)
    attempt=out/f'{tag}_attempt_{uuid.uuid4().hex}'
    attempt.mkdir()
    names=list(FAMILIES[family]);shift=(slot-1)%len(names);order=names[shift:]+names[:shift]
    write(attempt/'start.json',{'identity':identity,'pid':os.getpid(),'weight_sha256':digest,
          'ids':ids,'order':order,'start_epoch':time.time()})
    results={};warm={};probes={};contexts={};times={}
    try:
        if dev.type=='cuda':contexts['start']=check_compute_idle()
        probes['start']=leaf.probe(dev)
        for arm in order:
            if dev.type=='cuda':contexts['before_'+arm]=check_compute_idle()
            probes['before_'+arm]=leaf.probe(dev)
            with rt.service_arm(net,policy(m,model,arm)) as hook:
                warm[arm]=[request(net,hook,iid,blobs[iid],by_id,dev)[1]['service_ms']
                           for iid in (ids[i%len(ids)] for i in range(m['warmup']))]
                results[arm]=[request(net,hook,iid,blobs[iid],by_id,dev)[1] for iid in ids]
            probes['after_'+arm]=leaf.probe(dev)
            if dev.type=='cuda':contexts['after_'+arm]=check_compute_idle()
            with (attempt/(arm+'.jsonl')).open('x',encoding='utf-8') as f:
                for row in results[arm]:f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
            print(f'{tag}: finished {arm} ({len(ids)} requests)',flush=True)
        probes['end']=leaf.probe(dev)
        if not all(math.isfinite(p) and p>0 for p in probes.values()):raise ValueError('Invalid control probe')
        ratios={k:v/probes['start'] for k,v in probes.items()}
        configs={k:leaf.summarize_rows(v) for k,v in results.items()}
        early,late=results['early20'],results['late20']
        mismatch=sum(a['mask_sha256']!=b['mask_sha256'] for a,b in zip(early,late))
        report={'identity':identity,'attempt':attempt.name,'frames':n,'ids':ids,'order':order,
                'weight_sha256':digest,'raw_sha256':{k:leaf.sha(attempt/(k+'.jsonl')) for k in results},
                'configurations':configs,'probe_ms':probes,'probe_ratios':ratios,
                'interference_flag':any(not .85<=r<=1.15 for r in ratios.values()),'desktop_contexts':contexts,
                'early_late_payload_mismatch_frames':mismatch,'exact_same_output_observed':mismatch==0,
                'end_epoch':time.time(),'warmup_ms':warm,
                'early_saving_vs_late_percent':100*(1-configs['early20']['mean_ms']/configs['late20']['mean_ms'])}
        write(dest,report)
    except BaseException as exc:
        write(attempt/'failure.json',{'type':type(exc).__name__,'message':str(exc),'results_finished':list(results),
                                    'probes':probes,'contexts':contexts,'end_epoch':time.time()})
        raise


def report(out):
    m,old,by_id=checked(out)
    summarized={}
    for model,dev,family in (('leaf1000','cuda','strategy'),('leaf500','cuda','strategy'),
                             ('leaf1000','cuda','bridge'),('leaf1000','cpu','bridge')):
        rows=[read(out/f'{model}_{dev}_{family}_session{i}.json') for i in range(1,6)]
        if any(r['identity']['manifest_sha256']!=leaf.sha(out/'manifest.json') for r in rows):
            raise ValueError('Mixed timing versions')
        starts=[]
        for slot,r in enumerate(rows,1):
            identity=r['identity']
            if (identity['slot'],identity['model'],identity['device'],identity['family'])!=(slot,model,dev,family):
                raise ValueError('Timing session configuration identity differs')
            attempt=out/r['attempt']
            start=read(attempt/'start.json')
            if start['identity']!=identity or start['ids']!=r['ids']:
                raise ValueError('Raw timing start marker differs')
            starts.append((start['start_epoch'],r['end_epoch'],start['pid']))
            for arm in FAMILIES[family]:
                path=attempt/(arm+'.jsonl')
                if leaf.sha(path)!=r['raw_sha256'][arm]:
                    raise ValueError('Raw timing stream hash changed')
                recorded=[json.loads(line) for line in path.open(encoding='utf-8')]
                if [x['image_id'] for x in recorded]!=r['ids']:
                    raise ValueError('Raw timing requests differ from fixed stream')
                recomputed=leaf.summarize_rows(recorded)
                if recomputed!=r['configurations'][arm]:
                    raise ValueError('Session summary does not rederive from raw requests')
        ordered=sorted(starts)
        if len({pid for _,_,pid in starts})!=5 or any(a[1]>b[0] for a,b in zip(ordered,ordered[1:])):
            raise ValueError('Sessions overlap or do not use five independent processes')
        sets={'all_sessions':rows,'unflagged_sessions':[r for r in rows if not r['interference_flag']]}
        result={}
        for name,chosen in sets.items():
            if not chosen:result[name]=None;continue
            configs={}
            for arm in FAMILIES[family]:
                means=[r['configurations'][arm]['mean_ms'] for r in chosen]
                p95=[r['configurations'][arm]['p95_ms'] for r in chosen]
                configs[arm]={'mean_ms':statistics.mean(means),'mean_session_p95_ms':statistics.mean(p95),
                             'individual_mean_ms':means,'individual_p95_ms':p95,
                             'sd_session_means':statistics.stdev(means) if len(means)>1 else None}
            deltas=[r['configurations']['late20']['mean_ms']-r['configurations']['early20']['mean_ms'] for r in chosen]
            savings=[r['early_saving_vs_late_percent'] for r in chosen]
            result[name]={'n_sessions':len(chosen),'configs':configs,'late_minus_early_mean_ms':statistics.mean(deltas),
                          'individual_paired_ms':deltas,'paired_saving_percent_mean':statistics.mean(savings),
                          'paired_saving_percent_range':[min(savings),max(savings)]}
        summarized[f'{model}_{dev}_{family}']=result
    write(out/'timing_summary.json',{'manifest_sha256':leaf.sha(out/'manifest.json'),
         'estimator':'equal-weight technical-session means; mean of session-specific p95, not pooled p95',
         'deployments':summarized,'not_claimed':['per-frame deadline guarantee','concurrent throughput','independent training seeds']})
    print('Leaf timing summary complete',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('freeze','capacity','session','report'))
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--quality-root',type=Path)
    p.add_argument('--model',choices=MODELS,default='leaf1000')
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--family',choices=FAMILIES,default='strategy')
    p.add_argument('--slot',choices=range(1,6),default=1,type=int)
    a=p.parse_args()
    if a.phase=='freeze':
        if not a.quality_root:p.error('--quality-root required for freeze')
        freeze(a.out,a.quality_root)
    elif a.phase=='capacity':capacity(a.out)
    elif a.phase=='session':session(a.out,a.model,a.device,a.family,a.slot)
    else:report(a.out)


if __name__=='__main__':main()
