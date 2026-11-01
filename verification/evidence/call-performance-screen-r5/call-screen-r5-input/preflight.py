import importlib.util
import json
import os
from pathlib import Path

root = Path('/home/whj/infiniops-validation-20261031')
fixed = root / 'call-screen-input-r1'
spec = importlib.util.spec_from_file_location('fixed_screen', fixed/'screen_lm_call_performance.py')
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)
work = root / 'call-performance-preflight-r5'
work.mkdir()
env = dict(os.environ)
for name in ('LD_PRELOAD', 'LD_AUDIT', 'LD_LIBRARY_PATH'):
    env.pop(name, None)
env.update(OMP_NUM_THREADS='1', OMP_DYNAMIC='FALSE', OMP_MAX_ACTIVE_LEVELS='1', CUDA_VISIBLE_DEVICES='0')
os.sched_setaffinity(0, {0})
source = fixed/'bench_lm_call.cc'
report = {'purpose': 'independent first-pair preflight; not part of ten-pair screen', 'qualification': 'NOT_EVALUATED', 'source_sha256': screen.sha(source), 'artifacts': {}}
for label, package in [('legacy', 'legacy-sdk-r2'), ('candidate', 'lm-native-a100-r5')]:
    sdk = root/package/'sdk'
    directory = work/label
    directory.mkdir()
    binary = directory/'bench_lm_call'
    runenv = dict(env, LD_LIBRARY_PATH=str(sdk/'lib')+':/usr/local/cuda-12.9/lib64')
    args = ['g++','-std=c++17','-O3','-DNDEBUG','-D_GLIBCXX_USE_CXX11_ABI=0','-I'+str(sdk/'include'),'-I/usr/local/cuda-12.9/include',str(source),'-L'+str(sdk/'lib'),'-Wl,-rpath,'+str(sdk/'lib'),'-linfiniops','-linfinirt','-L/usr/local/cuda-12.9/lib64','-lcudart','-o',str(binary)]
    screen.command(args,directory,'compile',runenv)
    screen.command(['ldd',str(binary)],directory,'loaded-libraries',runenv)
    result = screen.command([str(binary),'--device','all'],directory,'first-pair',runenv)
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    screen.write(directory/'first-pair.raw.json',rows)
    values = screen.metrics(rows)
    assert len(values) == 12
    report['artifacts'][label] = {'binary_sha256':screen.sha(binary),'infiniops_sha256':screen.sha(sdk/'lib/libinfiniops.so'),'metrics':values,'all_outputs_verified':True}
screen.write(work/'report.json',report)
print(json.dumps(report,indent=2))
