import importlib.util
import json
import os
from pathlib import Path
import subprocess

root = Path('/home/whj/infiniops-validation-20261031')
spec = importlib.util.spec_from_file_location('fixed_screen', root/'call-screen-input-r1/screen_lm_call_performance.py')
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)
work = root/'call-prepared-ip-profile-r3'
work.mkdir()
source = Path(__file__).with_name('prepared_ip.cc')
env = dict(os.environ)
for name in ('LD_PRELOAD', 'LD_AUDIT', 'LD_LIBRARY_PATH'):
    env.pop(name, None)
env.update(OMP_NUM_THREADS='1', OMP_DYNAMIC='FALSE', OMP_MAX_ACTIVE_LEVELS='1')
os.sched_setaffinity(0, {0})
report = {'purpose':'prepared-only SIGPROF diagnostic; NOT qualification', 'source_sha256':screen.sha(source), 'source':str(source), 'artifacts':{}}
for label, package in [('legacy','legacy-sdk-r2'),('candidate','lm-native-a100-r3')]:
    sdk = root/package/'sdk'
    directory = work/label
    directory.mkdir()
    binary = directory/'prepared_ip'
    runenv = dict(env, LD_LIBRARY_PATH=str(sdk/'lib')+':/usr/local/cuda-12.9/lib64')
    args = ['g++','-std=c++17','-O3','-g','-DNDEBUG','-rdynamic','-D_GLIBCXX_USE_CXX11_ABI=0','-I'+str(sdk/'include'),'-I/usr/local/cuda-12.9/include',str(source),'-L'+str(sdk/'lib'),'-Wl,-rpath,'+str(sdk/'lib'),'-linfiniops','-linfinirt','-ldl','-o',str(binary)]
    screen.command(args,directory,'compile',runenv)
    screen.command(['ldd',str(binary)],directory,'loaded-libraries',runenv)
    result = screen.command([str(binary)],directory,'profile',runenv)
    profile = json.loads(result.stdout)
    assert profile['output_verified'] and profile['iterations'] >= 5000000 and profile['samples'] > 500
    screen.write(directory/'profile.raw.json',profile)
    symbols = profile['symbols']
    for item in symbols:
        item['demangled'] = subprocess.run(['c++filt',item['symbol']],capture_output=True,text=True).stdout.strip()
        item['share'] = item['samples']/profile['samples']
    symbols.sort(key=lambda item:item['samples'],reverse=True)
    screen.write(directory/'symbols.json',symbols)
    report['artifacts'][label] = {'binary_sha256':screen.sha(binary),'infiniops_sha256':screen.sha(sdk/'lib/libinfiniops.so'),'samples':profile['samples'],'elapsed_ns':profile['elapsed_ns'],'iterations':profile['iterations'],'top_symbols':symbols[:12]}
screen.write(work/'report.json',report)
print(json.dumps(report,indent=2))
