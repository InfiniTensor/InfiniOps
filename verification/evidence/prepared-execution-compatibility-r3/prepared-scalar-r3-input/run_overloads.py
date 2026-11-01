import importlib.util
import json
import os
from pathlib import Path

root = Path('/home/whj/infiniops-validation-20261031')
spec = importlib.util.spec_from_file_location('fixed_screen',root/'call-screen-input-r1/screen_lm_call_performance.py')
tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tools)
source = Path(__file__).with_name('overloads.cc')
work = root/'prepared-overload-compatibility-r3'
work.mkdir()
env = dict(os.environ)
for key in ('LD_PRELOAD','LD_AUDIT','LD_LIBRARY_PATH'): env.pop(key,None)
env.update(OMP_NUM_THREADS='1')
report={'purpose':'same-source public prepared scalar compatibility probe','source_sha256':tools.sha(source),'artifacts':{}}
for side,package in [('legacy','legacy-sdk-r2'),('candidate','lm-native-a100-r3')]:
    sdk=root/package/'sdk'; directory=work/side; directory.mkdir(); binary=directory/'probe'
    runenv=dict(env,LD_LIBRARY_PATH=str(sdk/'lib')+':/usr/local/cuda-12.9/lib64')
    args=['g++','-std=c++17','-O2','-D_GLIBCXX_USE_CXX11_ABI=0','-I'+str(sdk/'include'),'-I/usr/local/cuda-12.9/include',str(source),'-L'+str(sdk/'lib'),'-Wl,-rpath,'+str(sdk/'lib'),'-linfiniops','-linfinirt','-o',str(binary)]
    tools.command(args,directory,'compile',runenv)
    tools.command(['ldd',str(binary)],directory,'loaded-libraries',runenv)
    result=tools.command([str(binary)],directory,'run',runenv)
    rows=[json.loads(line) for line in result.stdout.splitlines()]
    assert len(rows)==3
    report['artifacts'][side]={'binary_sha256':tools.sha(binary),'infiniops_sha256':tools.sha(sdk/'lib/libinfiniops.so'),'rows':rows}
tools.write(work/'report.json',report)
print(json.dumps(report,indent=2))
