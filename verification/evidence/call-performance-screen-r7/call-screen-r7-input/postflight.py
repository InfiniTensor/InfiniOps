import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

root = Path('/home/whj/infiniops-validation-20261031')
inputs = Path(__file__).parent
work = root / 'call-performance-postflight-r7'
work.mkdir()
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
report = {'purpose': 'same-source installed SDK checks for the observed setter/Graph and DefaultConfig differences; not release qualification', 'source_sha256': {p.name:sha(p) for p in [inputs/'setter_probe.cc', inputs/'default_config_probe.cc']}, 'artifacts': {}}
try:
    for label, package in [('legacy','legacy-sdk-r2'),('candidate','lm-native-a100-r7')]:
        sdk = root/package/'sdk'
        env = dict(os.environ)
        for key in ('LD_PRELOAD','LD_AUDIT','LD_LIBRARY_PATH'):
            env.pop(key,None)
        env.update(OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='0',LD_LIBRARY_PATH=str(sdk/'lib')+':/usr/local/cuda-12.9/lib64')
        side = {'sdk':str(sdk),'infiniops_sha256':sha(sdk/'lib/libinfiniops.so'),'fixtures':{}}
        report['artifacts'][label] = side
        for fixture in ('setter','default_config'):
            directory = work/label/fixture
            directory.mkdir(parents=True)
            binary = directory/'probe'
            source = inputs/(fixture+'_probe.cc')
            cmd = ['g++','-std=c++17','-O2','-DNDEBUG','-D_GLIBCXX_USE_CXX11_ABI=0','-I'+str(sdk/'include'),'-I/usr/local/cuda-12.9/include',str(source),'-L'+str(sdk/'lib'),'-Wl,-rpath,'+str(sdk/'lib'),'-linfiniops','-linfinirt','-L/usr/local/cuda-12.9/lib64','-lcudart','-o',str(binary)]
            c = subprocess.run(cmd,capture_output=True,text=True)
            (directory/'compile.stdout.log').write_text(c.stdout)
            (directory/'compile.stderr.log').write_text(c.stderr)
            item = {'compile_command':cmd,'compile_exit':c.returncode,'runs':{}}
            side['fixtures'][fixture] = item
            if c.returncode:
                raise RuntimeError(label+' '+fixture+' compile failed')
            item['binary_sha256'] = sha(binary)
            loaded = subprocess.run(['ldd',str(binary)],capture_output=True,text=True,env=env)
            (directory/'ldd.log').write_text(loaded.stdout+loaded.stderr)
            match = re.search(r'libinfiniops\.so\s+=>\s+(\S+)',loaded.stdout)
            if not match or Path(match[1]).resolve() != (sdk/'lib/libinfiniops.so').resolve():
                raise RuntimeError('unexpected InfiniOps library')
            for mode in (('fields','handle_only','after_handle') if fixture=='setter' else ('default',)):
                args = [str(binary)]+([mode] if fixture=='setter' else [])
                run = subprocess.run(args,capture_output=True,text=True,env=env,timeout=60)
                (directory/(mode+'.stdout.log')).write_text(run.stdout)
                (directory/(mode+'.stderr.log')).write_text(run.stderr)
                item['runs'][mode] = {'argv':args,'exit':run.returncode,'stdout':run.stdout,'stderr':run.stderr}
                if run.returncode:
                    raise RuntimeError(label+' '+fixture+' '+mode+' failed')
                if fixture=='setter':
                    data = json.loads(run.stdout)
                    assert data['launch_error']==data['capture_end_error']==0
                    assert data['nodes']==(0 if mode=='handle_only' else 1)
                    assert data['before_replay']==([5,11] if mode=='handle_only' else [-77,-77])
                    assert data['after_replay']==[5,11] and data['golden_after']
                else:
                    assert run.stdout.splitlines()==[
                        'Add/Cambricon\toperator device is not enabled\tMATCH',
                        'UpsampleBicubic2d/NVIDIA\toperator has no active implementation for this device\tMATCH']
                print(label,fixture,mode,'matched',flush=True)
    report['status'] = 'OBSERVED_DIFFERENCES_RESOLVED_IN_INSTALLED_R7'
except Exception as error:
    report['status'] = 'FAILED'
    report['error'] = str(error)
    raise
finally:
    with (work/'report.json').open('x') as stream:
        json.dump(report,stream,indent=2)
        stream.write('\n')
