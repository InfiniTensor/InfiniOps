import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path('/home/whj/infiniops-validation-20261031')
work = root / 'call-allocation-profile-r2-attempt2'
work.mkdir()
source = Path(__file__).with_name('probe.cc')
env = dict(os.environ)
for key in ('LD_PRELOAD', 'LD_AUDIT', 'LD_LIBRARY_PATH'):
    env.pop(key, None)
env.update(OMP_NUM_THREADS='1', OMP_DYNAMIC='FALSE', OMP_MAX_ACTIVE_LEVELS='1')
os.sched_setaffinity(0, {0})
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def run(args, label):
    p = subprocess.run(args, capture_output=True, text=True, env=env)
    (work / (label + '.stdout.log')).write_text(p.stdout)
    (work / (label + '.stderr.log')).write_text(p.stderr)
    (work / (label + '.command.json')).write_text(json.dumps({'argv': args, 'returncode': p.returncode}, indent=2))
    if p.returncode: raise RuntimeError(label + ' failed')
    return p
report = {'purpose': 'allocation diagnostic, no timing qualification', 'source_sha256': sha(source), 'artifacts': {}}
for label, name in [('legacy', 'legacy-sdk-r2'), ('candidate', 'lm-native-a100-r2')]:
    sdk = root / name / 'sdk'
    binary = work / label
    env['LD_LIBRARY_PATH'] = str(sdk / 'lib') + ':/usr/local/cuda-12.9/lib64'
    run(['g++', '-std=c++17', '-O3', '-g', '-DNDEBUG', '-rdynamic', '-D_GLIBCXX_USE_CXX11_ABI=0', '-I'+str(sdk/'include'), "-I/usr/local/cuda-12.9/include", str(source), '-L'+str(sdk/'lib'), '-Wl,-rpath,'+str(sdk/'lib'), '-linfiniops', '-linfinirt', '-o', str(binary)], label+'-compile')
    run(['ldd', str(binary)], label+'-ldd')
    result = run([str(binary)], label+'-profile')
    report['artifacts'][label] = {'binary_sha256': sha(binary), 'infiniops_sha256': sha(sdk/'lib/libinfiniops.so'), 'rows': [json.loads(line) for line in result.stdout.splitlines()]}
    p = subprocess.run(['c++filt'], input=result.stderr, capture_output=True, text=True)
    (work/(label+'-demangled.log')).write_text(p.stdout)
(work/'report.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2))
