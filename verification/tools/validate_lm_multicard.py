#!/usr/bin/env python3
"""Expand the installed-wheel LM functional matrix on the fixed A100 stack."""

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback


BASE = Path('/home/whj/infiniops-validation-20261031')
R9 = BASE/'lm-graph-20261104-r1/candidate-r9'
HERE = Path(__file__).resolve().parent
ORIGINAL = HERE/'benchmark_lm.py'
if not ORIGINAL.is_file():
    ORIGINAL = R9/'performance-tools/verification/tools/benchmark_lm.py'
TOOLS = ORIGINAL.parents[1]
CONFIG = R9/'performance-configs/qwen14b-tp2-graph-ab.json'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def run(config_path, output, *, selected=None):
    output.mkdir(parents=True, exist_ok=True)
    worker = output/'benchmark_lm_functional.py'
    original = ORIGINAL.read_bytes()
    require(hashlib.sha256(original).hexdigest() == '7a485bcdba5a6be044932b530e045acce752bddba39f73b150bd547a0306221b', 'frozen worker changed')
    before = b'integer(runtime["tensor_parallel_size"], 1, 2, "tensor_parallel_size")'
    require(original.count(before) == 1, 'ambiguous TP bound')
    # The worker imports conformance via its own parent directory. A task-local
    # support package remains the same pinned source and is exposed by this launcher.
    generated = original.replace(before, before.replace(b'1, 2', b'1, 8'))
    with worker.open('xb') as stream:
        stream.write(generated)
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location('frozen_worker', worker)
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    seed = read(config_path)
    lock, inputs = b.verify_inputs(seed)
    b.verify_pid_evidence(seed['runtime'], lock['python'])
    # Both sides use the same lock and repeated reset/forward semantics, with
    # the real Qwen checkpoint. No cross-TP bitwise criterion is imposed.
    plan = [
        {'id': f'qwen14b-tp{tp}-{mode}', 'tp': tp, 'graph': mode == 'graph', 'visible': visible, 'batch': batch, 'prefix': prefix, 'decode': decode}
        for tp, visible in [(4,'0,1,2,3'), (8,'0,1,2,3,4,5,6,7')]
        for mode, batch, prefix, decode in [('eager', 3, 128, 32), ('graph', 1, 17, 128)]
    ]
    require(not selected or selected <= {case['id'] for case in plan}, 'unknown multicard case')
    if selected:
        plan = [case for case in plan if case['id'] in selected]
    write(output/'plan.json', {'cases': plan, 'original_worker_sha256':hashlib.sha256(original).hexdigest(), 'generated_worker_sha256':hashlib.sha256(generated).hexdigest(), 'mode':'function only, two isolated workers per case', 'artifact_wheels':{k:v['wheel_sha256'] for k,v in seed['artifacts'].items()}, 'config_sha256':b.sha256_file(config_path), 'verified_inputs': inputs})
    manifests = {role: b.extract_wheel(artifact, output/f'wheel-{role}') for role, artifact in seed['artifacts'].items()}
    native = [m['native_files'] for m in manifests.values()]
    for name in ['libinfinirt.so','libinfiniccl.so','libtvm_ffi.so','sampling.so']:
        require(native[0]['infinilm/_lib/'+name] == native[1]['infinilm/_lib/'+name], 'fixed native dependency differs')
    write(output/'wheel-manifests.json', manifests)
    runtime_dir = output/'external-runtime'
    runtime_dir.mkdir()
    nccl = Path(seed['runtime']['nccl_library'])
    shutil.copyfile(nccl, runtime_dir/'libnccl.so.2')
    require(b.sha256_file(runtime_dir/'libnccl.so.2') == seed['runtime']['nccl_sha256'], 'NCCL copy hash')
    result = {'status':'RUNNING','cases':[],'sdk_qualified':False}

    def save():
        temp = output/'progress.tmp'
        temp.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        temp.replace(output/'report.json')

    for case in plan:
        print('START',case['id'],flush=True)
        root = output/case['id']
        root.mkdir()
        config = deepcopy(seed)
        config['runtime'].update(tensor_parallel_size=case['tp'], visible_devices=case['visible'])
        config['protocol'].update(blocks=1, batch_size=case['batch'], prompt_token_ids=[i+2 for i in range(case['prefix'])], decode_tokens=case['decode'], graph=case['graph'], requests_per_process=3)
        entry = {'case':case,'status':'RUNNING','runs':[]}
        result['cases'].append(entry)
        save()
        gpu_identity = None
        try:
            for side in ['baseline','candidate']:
                dest = root/side
                dest.mkdir()
                for name in ['home','tmp']:
                    (dest/name).mkdir()
                item = {'side':side,'status':'RUNNING'}
                entry['runs'].append(item)
                invocation = deepcopy(config)
                artifact = seed['artifacts'][side]
                # A worker has a self-contained valid config. Pairing happens
                # here, outside the timing-only A/A and A/B collection API.
                invocation.update(comparison='aa',calibration=None,output_root=str(dest/'unneeded'),artifacts={k:artifact for k in ['baseline','candidate']})
                b.validate(invocation)
                env_lock, inputs = b.verify_inputs(invocation)
                item['inputs']=inputs
                observations=[]
                gpu_identity = b.idle_devices(case['visible'],gpu_identity,observations)
                write(dest/'admission.json',observations)
                record = {'block':0,'position':0,'label':'baseline','run_id':case['id']+'-'+side}
                job = {'config':invocation,'entry':record,'output':str(dest),'wheel_root':manifests[side]['root'],'wheel_manifest':manifests[side],'gpu_identity':gpu_identity}
                write(dest/'job.json',job)
                env = {'PATH':'/usr/bin:/bin','HOME':str(dest/'home'),'TMPDIR':str(dest/'tmp'),'LANG':'C.UTF-8','PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':case['visible'],'LD_LIBRARY_PATH':str(runtime_dir)+':'+invocation['runtime']['cuda_root']+'/lib64'}
                # -I ignores PYTHONPATH. Add only the pinned helper path and
                # run the copied worker with the same Python used previously.
                bootstrap = 'import runpy,sys;sys.path.insert(0,sys.argv.pop(1));sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name="__main__")'
                cmd = [env_lock['python'],'-I','-B','-c',bootstrap,str(TOOLS),str(worker),'worker',str(dest/'job.json')]
                with (dest/'process.log').open('x') as log:
                    with subprocess.Popen(cmd,env=env,cwd=dest,stdout=log,stderr=subprocess.STDOUT) as process:
                        item['pid']=process.pid
                        try:
                            process.wait(timeout=900)
                        except subprocess.TimeoutExpired:
                            process.kill();process.wait();raise
                item['exit_code']=process.returncode
                rr=read(dest/'worker-report.json') if (dest/'worker-report.json').is_file() else {}
                item['status']=rr.get('status','NO_WORKER_REPORT')
                require(process.returncode == 0 and rr['status']=='OBSERVATIONS_RECORDED', rr.get('error',(dest/'process.log').read_text()[-2000:]))
                require(rr['worker_pid']==process.pid and rr['gpu_identity']==gpu_identity, 'worker physical device/PID drift')
                b.check_worker_report(rr,invocation['protocol'],record,b.protocol_fingerprint(invocation),invocation['runtime'])
                item['worker_report_sha256']=b.sha256_file(dest/'worker-report.json')
                item['correctness']=rr['correctness']
                item['runtime']=rr['loaded_after']['system_runtime_identity']
                item['requests']=len(rr['samples'])
                item['graph_reports']=[s['execution_reports'][-1] for s in rr['samples']]
                save()
            a,c=entry['runs']
            require(a['inputs']==c['inputs'] and a['runtime']==c['runtime'], 'input/runtime mismatch')
            require(a['correctness']==c['correctness'], 'token or logits hash mismatch')
            require(a['graph_reports']==c['graph_reports'], 'graph execution report differs')
            entry['status']='BITWISE_LOGITS_AND_TOKEN_AGREEMENT'
        except Exception as error:
            entry.update(status='FAILED_OR_INCOMPLETE',error=repr(error))
            traceback.print_exc()
        save()
        print('END',case['id'],entry['status'],flush=True)
    result['status']='COMPLETE' if all(x['status']=='BITWISE_LOGITS_AND_TOKEN_AGREEMENT' for x in result['cases']) else 'HAS_INCOMPLETE_CASES'
    save()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--output', type=Path, default=HERE)
    parser.add_argument('--case', action='append', default=[])
    args = parser.parse_args()
    result = run(args.config.resolve(), args.output.resolve(), selected=set(args.case))
    return int(result['status'] != 'COMPLETE')


if __name__ == '__main__':
    raise SystemExit(main())
