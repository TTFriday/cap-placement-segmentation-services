"""Persistent, serial supplementary-experiment queue; no overlapping GPU or CPU scoring.

Fourth launcher: the COCO and YOLO families run in their own v4 output directories because
evaluate_budgets.py changed after the v3 freeze (see serial_queue_v4/AMENDMENT.md), and a
freeze manifest records code hashes that the later stages re-verify. The leaf timing stages
are unchanged and carry over from v3 by marker hash.

Every stage runs in a fresh process and is followed by its expected artifact.
The queue stops on any error. It never kills external jobs or invents results.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
LEAF_Q=HERE/'experiment_leaf_v1'
LEAF_T=HERE/'experiment_leaf_timing_v3'
COCO=HERE/'experiment_coco_v1_v4'
YOLO=HERE/'experiment_yolo_coco_v4'
PREP=HERE/'coco_source/prepared'
VENV=HERE/'venv_yolo/Scripts/python.exe'


def now():return dt.datetime.now(dt.timezone.utc).isoformat()


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def atomic(p,j):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(j,indent=2,ensure_ascii=True)+'\n',encoding='utf-8')
    os.replace(tmp,p)


def stages(base_python):
    result=[]
    def add(label,script,phase_args,marker,python=None):
        result.append({'label':label,'argv':[python or base_python,'-B','-u',str(HERE/script),*map(str,phase_args)],
                       'marker':str(marker)})
    # Main finishes these independent verifications before queue launch. The leaf
    # timing freeze rechecks full completion seals and label/policy hashes.
    for model in ('leaf1000','leaf500'):
        if not (LEAF_Q/f'{model}_all_verified.json').is_file():
            raise RuntimeError('Independent quality verification incomplete: '+model)
    add('leaf_timing_freeze','run_leaf_timing_v3.py',['freeze','--out',LEAF_T,'--quality-root',LEAF_Q],LEAF_T/'manifest.json')
    add('hardware_capacity_and_output_check','run_leaf_timing_v3.py',['capacity','--out',LEAF_T],LEAF_T/'capacity.json')
    for model,device,family in (('leaf1000','cuda','strategy'),('leaf500','cuda','strategy'),
                                ('leaf1000','cuda','bridge'),('leaf1000','cpu','bridge')):
        for slot in range(1,6):
            label=f'{model}_{device}_{family}_session{slot}'
            add(label,'run_leaf_timing_v3.py',['session','--out',LEAF_T,'--model',model,'--device',device,
                                            '--family',family,'--slot',slot],LEAF_T/(label+'.json'))
    add('leaf_timing_report','run_leaf_timing_v3.py',['report','--out',LEAF_T],LEAF_T/'timing_summary.json')
    for name,script,out,interpreter in (('coco_v1','run_coco_budgets.py',COCO,base_python),
                                        ('yolo11n','run_yolo_coco.py',YOLO,str(VENV))):
        frozen=['freeze','--out',out,'--prepared',PREP,'--model',('coco-v1' if name=='coco_v1' else 'yolo11n-seg')]
        if name=='yolo11n':frozen+=['--weights',HERE/'weights/yolo11n-seg.pt']
        add(name+'_freeze',script,frozen,out/'manifest.json',interpreter)
        add(name+'_smoke',script,['smoke','--out',out,'--cuda-ready'],out/'smoke.json',interpreter)
        add(name+'_calibration_infer',script,['cal-infer','--out',out,'--cuda-ready'],out/'calibration_ref.done.json',interpreter)
        add(name+'_freeze_budget_selection',script,['select','--out',out],out/'policy.json',interpreter)
        add(name+'_locked_infer',script,['locked-infer','--out',out,'--cuda-ready'],out/'locked_prefix_check.done.json',interpreter)
        add(name+'_locked_quality_verification',script,['locked-eval','--out',out],out/'locked_evaluation.json',interpreter)
        for slot in range(1,6):
            add(f'{name}_timing_session{slot}',script,['timing','--out',out,'--session',slot,'--cuda-ready'],
                out/f'timing_session{slot}.json',interpreter)
        add(name+'_timing_report',script,['timing-report','--out',out],out/'timing_report.json',interpreter)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--state',type=Path,default=HERE/'serial_queue_v2')
    args=p.parse_args()
    root=args.state;root.mkdir(parents=True,exist_ok=True)
    lock=root/'active.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    start=time.time();finished=[];current=None
    try:
        jobs=stages(sys.executable)
        pins={'launcher_sha256':sha(Path(__file__)),'jobs':jobs,
              'scripts':{str(p):sha(p) for p in sorted(HERE.glob('*.py'))},
              'leaf_quality_manifest_sha256':sha(LEAF_Q/'manifest.json'),
              'prepared_coco_manifest_sha256':sha(PREP/'coco_manifest.json')}
        if (root/'frozen_queue.json').exists():
            if json.loads((root/'frozen_queue.json').read_text())!=pins:raise RuntimeError('Queue code/inputs changed; do not mix versions')
        else:atomic(root/'frozen_queue.json',pins)
        prior=json.loads((root/'status.json').read_text()) if (root/'status.json').exists() else {}
        prior_complete={r['label']:r for r in prior.get('completed',[])}
        with (root/'events.jsonl').open('a',encoding='utf-8') as events:
            for index,job in enumerate(jobs,1):
                current=job['label'];marker=Path(job['marker'])
                if current in prior_complete:
                    record=prior_complete[current]
                    if not marker.exists() or sha(marker)!=record['marker_sha256']:
                        raise RuntimeError('Prior completed artifact changed: '+current)
                    finished.append(record);continue
                state={'updated':now(),'state':'running','current':current,'ordinal':index,'total':len(jobs),
                       'pid':os.getpid(),'completed':finished,'elapsed_seconds':time.time()-start}
                atomic(root/'status.json',state)
                logs=list(root.glob(f'{index:02d}_{current}_attempt*.log'))
                logpath=root/f'{index:02d}_{current}_attempt{len(logs)+1}.log'
                env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
                         MKL_NUM_THREADS='1',YOLO_CONFIG_DIR=str(HERE/'yolo_config'))
                # Scoring processes run one thread; timings set exactly four internally.
                if any(s in current for s in ('quality','selection','report')):env['OMP_NUM_THREADS']='1'
                with logpath.open('x',encoding='utf-8') as log:
                    log.write(json.dumps({'start':now(),'argv':job['argv']})+'\n');log.flush()
                    with subprocess.Popen(job['argv'],cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT) as child:
                        atomic(root/'status.json',{**state,'child_pid':child.pid,'log':str(logpath)})
                        code=child.wait()
                if code!=0 or not marker.is_file():
                    raise RuntimeError(f'{current} failed: exit {code}; expected artifact {marker.name}; log {logpath}')
                record={'label':current,'completed':now(),'marker':str(marker),'marker_sha256':sha(marker),'log':str(logpath)}
                finished.append(record)
                events.write(json.dumps(record)+'\n');events.flush()
                print(json.dumps({'completed_stage':current,'done':len(finished),'total':len(jobs)}),flush=True)
            atomic(root/'status.json',{'updated':now(),'state':'complete','pid':os.getpid(),
                  'completed':finished,'total':len(jobs),'elapsed_seconds':time.time()-start,
                  'next':'independent final tables/figures/manuscript; experiments do not automatically imply a finished paper'})
    except BaseException as exc:
        atomic(root/'status.json',{'updated':now(),'state':'failed','pid':os.getpid(),'current':current,
                                 'completed':finished,'error':str(exc),'elapsed_seconds':time.time()-start})
        raise
    finally:
        if lock.exists():lock.unlink()


if __name__=='__main__':main()
