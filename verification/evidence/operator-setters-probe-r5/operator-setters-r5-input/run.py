import hashlib
import json
import os
from pathlib import Path
import subprocess

root = Path('/home/whj/infiniops-validation-20261031')
source = Path(__file__).with_name('probe.cc')
work = root / 'operator-setters-probe-r5'
work.mkdir()
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
report = {'purpose': 'same-source public prepared object setter semantics; not performance qualification', 'source_sha256': sha(source), 'artifacts': {}}
for label, package in [('legacy', 'legacy-sdk-r2'), ('candidate', 'lm-native-a100-r5')]:
    sdk = root / package / 'sdk'
    directory = work / label
    directory.mkdir()
    binary = directory / 'probe'
    env = dict(os.environ)
    for key in ('LD_PRELOAD', 'LD_AUDIT', 'LD_LIBRARY_PATH'):
        env.pop(key, None)
    env.update(OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='0', LD_LIBRARY_PATH=str(sdk/'lib')+':/usr/local/cuda-12.9/lib64')
    cmd = ['g++', '-std=c++17', '-O2', '-DNDEBUG', '-D_GLIBCXX_USE_CXX11_ABI=0', '-I'+str(sdk/'include'), '-I/usr/local/cuda-12.9/include', str(source), '-L'+str(sdk/'lib'), '-Wl,-rpath,'+str(sdk/'lib'), '-linfiniops', '-linfinirt', '-L/usr/local/cuda-12.9/lib64', '-lcudart', '-o', str(binary)]
    compiled = subprocess.run(cmd, capture_output=True, text=True)
    (directory/'compile.stdout.log').write_text(compiled.stdout)
    (directory/'compile.stderr.log').write_text(compiled.stderr)
    artifact = {'compile_command': cmd, 'compile_exit': compiled.returncode, 'infiniops_sha256': sha(sdk/'lib/libinfiniops.so')}
    report['artifacts'][label] = artifact
    if compiled.returncode:
        continue
    artifact['binary_sha256'] = sha(binary)
    loaded = subprocess.run(['ldd', str(binary)], capture_output=True, text=True, env=env)
    (directory/'ldd.log').write_text(loaded.stdout+loaded.stderr)
    artifact['modes'] = {}
    for mode in ('fields', 'handle_only', 'after_handle'):
        result = subprocess.run([str(binary), mode], capture_output=True, text=True, env=env, timeout=60)
        (directory/(mode+'.stdout.log')).write_text(result.stdout)
        (directory/(mode+'.stderr.log')).write_text(result.stderr)
        artifact['modes'][mode] = {'exit': result.returncode, 'output': result.stdout.strip(), 'error': result.stderr.strip()}
        print(label, mode, result.returncode, result.stdout.strip(), flush=True)
with (work/'report.json').open('x') as stream:
    json.dump(report, stream, indent=2)
    stream.write('\n')
