from pathlib import Path
import hashlib, json, os, subprocess, time

BASE = Path('/home/whj/infiniops-validation-20261031')
INPUT = BASE / 'config-public-protocol-r2-input'
OUT = BASE / 'config-public-protocol-r2'
SOURCE = INPUT / 'test_lm_config_protocol.cc'
CUDA = Path('/usr/local/cuda-12.9')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
OUT.mkdir(exist_ok=False)
report = {'qualification': 'NOT_EVALUATED', 'source_sha256': {p.name: sha(p) for p in INPUT.iterdir()}, 'commands': [], 'artifacts': {}, 'status': 'STARTED'}
for p in INPUT.iterdir():
    (OUT / p.name).write_bytes(p.read_bytes())

def run(label, args, env, strict=True):
    args = [str(a) for a in args]
    start = time.monotonic()
    with (OUT / (label + '.log')).open('x') as stream:
        result = subprocess.run(args, cwd=OUT, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=240)
    report['commands'].append({'label': label, 'argv': args, 'exit_code': result.returncode, 'elapsed_seconds': time.monotonic()-start, 'log_sha256': sha(OUT / (label + '.log'))})
    print(label, result.returncode, flush=True)
    output = (OUT / (label + '.log')).read_text()
    if strict and result.returncode:
        raise RuntimeError(output[-6000:])
    return output

try:
    for label, root in [('old', BASE/'legacy-sdk-r2/sdk'), ('r7', BASE/'lm-native-a100-r7/sdk')]:
        library, rt = root/'lib/libinfiniops.so', root/'lib/libinfinirt.so'
        before = {'ops': sha(library), 'rt': sha(rt)}
        report['artifacts'][label] = {'prefix': str(root), 'before': before}
        if label == 'r7':
            assert before['ops'] == 'ed94c43e52a60e4e16698afe4ec5e3a00ee7f553b142dcabdb5f51c0aa622eab'
        env = dict(os.environ, OMP_NUM_THREADS='1', OMP_DYNAMIC='FALSE', CUDA_VISIBLE_DEVICES='0', LD_LIBRARY_PATH=str(root/'lib')+':'+str(CUDA/'lib64'))
        for key in ['LD_PRELOAD', 'LD_AUDIT', 'CPATH', 'CPLUS_INCLUDE_PATH', 'LIBRARY_PATH']:
            env.pop(key, None)
        exe = OUT/(label+'-protocol')
        run(label+'-compile', ['/usr/bin/g++','-std=c++17','-O3','-DNDEBUG','-fopenmp','-D_GLIBCXX_USE_CXX11_ABI=0','-DINFINIOPS_TEST_CUDA=1','-I'+str(root/'include'),'-I'+str(CUDA/'include'),SOURCE,'-L'+str(root/'lib'),'-Wl,-rpath,'+str(root/'lib'),'-linfiniops','-linfinirt','-L'+str(CUDA/'lib64'),'-lcudart','-o',exe], env)
        run(label+'-ldd', ['ldd',exe],env)
        for device, expected in [('cpu',8),('gpu',5)]:
            output = run(label+'-'+device,[exe,device],env,strict=(label=='old'))
            result = json.loads(output.strip().splitlines()[-1])
            assert result['passed']+result['failed']==expected
            if label=='old':
                assert result['status']=='PASS' and result['failed']==0
            report['artifacts'][label][device] = result
        report['artifacts'][label]['after'] = {'ops': sha(library), 'rt': sha(rt)}
        assert report['artifacts'][label]['after']==before
    assert {p.name: sha(p) for p in INPUT.iterdir()}==report['source_sha256']
    report['status']='OLD_ORACLE_CALIBRATED_WITH_R7_COMPARISON'
except BaseException as error:
    report['status']='FAILED_TO_COMPLETE'
    report['error']=str(error)
    raise
finally:
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
