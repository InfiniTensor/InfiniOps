from pathlib import Path
import os,subprocess,json,hashlib
root=Path(__file__).resolve().parent
task=root.parent
cuda=Path('/usr/local/cuda-12.9')
report={'qualification':'NOT_EVALUATED','source_sha256':hashlib.sha256((root/'probe.cc').read_bytes()).hexdigest(),'commands':[]}
def run(args,label,env):
 args=list(map(str,args));p=subprocess.run(args,capture_output=True,text=True,env=env)
 (root/(label+'.stdout.log')).write_text(p.stdout);(root/(label+'.stderr.log')).write_text(p.stderr)
 report['commands'].append({'argv':args,'exit_code':p.returncode,'label':label})
 if p.returncode:raise RuntimeError(p.stderr[-1800:])
 print(label+'\n'+p.stdout,flush=True)
try:
 for name,sdk in [('old',task/'legacy-sdk-r2/sdk'),('r7',task/'lm-native-a100-r7/sdk')]:
  env=dict(os.environ,OMP_NUM_THREADS='1',LD_LIBRARY_PATH=f'{sdk}/lib:{cuda}/lib64')
  executable=root/name
  run(['g++','-std=c++17','-O2','-D_GLIBCXX_USE_CXX11_ABI=0','-I'+str(sdk/'include'),'-I'+str(cuda/'include'),root/'probe.cc','-L'+str(sdk/'lib'),'-Wl,-rpath,'+str(sdk/'lib'),'-linfiniops','-linfinirt','-L'+str(cuda/'lib64'),'-lcudart','-o',executable],name+'-compile',env)
  report[name]={'binary_sha256':hashlib.sha256(executable.read_bytes()).hexdigest(),'sdk_sha256':hashlib.sha256((sdk/'lib/libinfiniops.so').read_bytes()).hexdigest()}
  run([executable,'cpu'],name+'-cpu',env)
  run([executable,'gpu'],name+'-gpu',env)
 report['status']='PROBED'
finally:
 with (root/'report.json').open('x') as f:json.dump(report,f,indent=2)
