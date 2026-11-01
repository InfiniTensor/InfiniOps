from pathlib import Path
import hashlib,json,os,subprocess,time
BASE=Path('/home/whj/infiniops-validation-20261031');OUT=BASE/'add-public-matrix-r2';SOURCE=BASE/'test_add_public_matrix-r2.cc';CUDA=Path('/usr/local/cuda-12.9')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
OUT.mkdir(exist_ok=False)
report={'qualification':'NOT_EVALUATED','source_sha256':sha(SOURCE),'source':str(SOURCE),'commands':[],'artifacts':{},'status':'STARTED'}
(OUT/'test_add_public_matrix.cc').write_bytes(SOURCE.read_bytes())
def run(label,args,env):
 start=time.monotonic();args=[str(a) for a in args]
 with (OUT/(label+'.log')).open('x') as f:r=subprocess.run(args,cwd=OUT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=240)
 row={'label':label,'argv':args,'exit_code':r.returncode,'elapsed_seconds':time.monotonic()-start,'log_sha256':sha(OUT/(label+'.log'))};report['commands'].append(row);print(label,r.returncode,flush=True)
 if r.returncode:raise RuntimeError((OUT/(label+'.log')).read_text()[-6000:])
 return (OUT/(label+'.log')).read_text()
try:
 for label,root in [('old',BASE/'legacy-sdk-r2/sdk'),('r7',BASE/'lm-native-a100-r7/sdk')]:
  library=root/'lib/libinfiniops.so';rt=root/'lib/libinfinirt.so'
  before={'ops':sha(library),'rt':sha(rt)};report['artifacts'][label]={'prefix':str(root),'before':before}
  if label=='r7':assert before['ops']=='ed94c43e52a60e4e16698afe4ec5e3a00ee7f553b142dcabdb5f51c0aa622eab'
  env=dict(os.environ,OMP_NUM_THREADS='1',OMP_DYNAMIC='FALSE',CUDA_VISIBLE_DEVICES='0',LD_LIBRARY_PATH=str(root/'lib')+':'+str(CUDA/'lib64'))
  for k in ['LD_PRELOAD','LD_AUDIT','CPATH','CPLUS_INCLUDE_PATH','LIBRARY_PATH']:env.pop(k,None)
  exe=OUT/(label+'-matrix')
  run(label+'-compile',['/usr/bin/g++','-std=c++17','-O3','-DNDEBUG','-fopenmp','-D_GLIBCXX_USE_CXX11_ABI=0','-DINFINIOPS_TEST_CUDA=1','-I'+str(root/'include'),'-I'+str(CUDA/'include'),SOURCE,'-L'+str(root/'lib'),'-Wl,-rpath,'+str(root/'lib'),'-linfiniops','-linfinirt','-L'+str(CUDA/'lib64'),'-lcudart','-o',exe],env)
  run(label+'-ldd',['ldd',exe],env)
  for device in ['cpu','gpu']:
   output=run(label+'-'+device,[exe,device],env)
   result=json.loads(output.strip().splitlines()[-1]);assert result['status']=='PASS' and result['cases']==164 and result['dtypes']==12
   report['artifacts'][label][device]=result
  report['artifacts'][label]['after']={'ops':sha(library),'rt':sha(rt)};assert report['artifacts'][label]['after']==before
 assert sha(SOURCE)==report['source_sha256'];report['status']='PASS'
except BaseException as error:
 report['status']='FAIL';report['error']=str(error);raise
finally:
 with (OUT/'report.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
