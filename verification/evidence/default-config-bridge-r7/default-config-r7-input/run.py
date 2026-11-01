import hashlib
import json
import os
from pathlib import Path
import subprocess

root = Path('/home/whj/infiniops-validation-20261031')
inputs = Path(__file__).parent
work = root / 'default-config-bridge-r7'
work.mkdir()
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
report = {'purpose': 'DefaultConfig rejection equivalence; new generated bridges are a temporary executable overlay, not an installed SDK qualification', 'source_sha256': sha(inputs/'probe.cc'), 'cases': {}}
for label, package, fresh, expected in [
    ('legacy_sdk', 'legacy-sdk-r2', False, 0),
    ('frozen_r6_sdk', 'lm-native-a100-r6', False, 1),
    ('fresh_generated_bridges', 'lm-native-a100-r6', True, 0),
]:
    sdk = root/package/'sdk'
    directory = work/label
    directory.mkdir()
    binary = directory/'probe'
    env = dict(os.environ)
    for key in ('LD_PRELOAD', 'LD_AUDIT', 'LD_LIBRARY_PATH'):
        env.pop(key, None)
    env['LD_LIBRARY_PATH'] = str(sdk/'lib')+':/usr/local/cuda-12.9/lib64'
    cmd = ['g++','-std=c++17','-O1','-D_GLIBCXX_USE_CXX11_ABI=0']
    bridges = []
    if fresh:
        cmd += ['-I'+str(inputs/'generated/include')]
        bridges = sorted((inputs/'generated/src').glob('compat_*.cc'))
    cmd += ['-I'+str(sdk/'include'),'-I/usr/local/cuda-12.9/include',str(inputs/'probe.cc')]
    cmd += [str(p) for p in bridges]
    cmd += ['-L'+str(sdk/'lib'),'-Wl,-rpath,'+str(sdk/'lib'),'-linfiniops','-linfinirt','-L/usr/local/cuda-12.9/lib64','-lcudart','-o',str(binary)]
    c = subprocess.run(cmd, capture_output=True, text=True)
    (directory/'compile.log').write_text(c.stdout+c.stderr)
    item = {'command':cmd,'compile_exit':c.returncode,'expected_run_exit':expected,'infiniops_sha256':sha(sdk/'lib/libinfiniops.so'),'bridge_sha256':{p.name:sha(p) for p in bridges}}
    if c.returncode == 0:
        item['binary_sha256'] = sha(binary)
        loaded = subprocess.run(['ldd',str(binary)],capture_output=True,text=True,env=env)
        (directory/'ldd.log').write_text(loaded.stdout+loaded.stderr)
        run = subprocess.run([str(binary)],capture_output=True,text=True,env=env,timeout=60)
        (directory/'run.stdout.log').write_text(run.stdout)
        (directory/'run.stderr.log').write_text(run.stderr)
        item.update(run_exit=run.returncode,stdout=run.stdout,stderr=run.stderr)
        print(label,run.returncode,run.stdout,flush=True)
    report['cases'][label] = item
report['expected_results_matched'] = all(v['compile_exit']==0 and v.get('run_exit')==v['expected_run_exit'] for v in report['cases'].values())
with (work/'report.json').open('x') as stream:
    json.dump(report,stream,indent=2)
    stream.write('\n')
raise SystemExit(not report['expected_results_matched'])
