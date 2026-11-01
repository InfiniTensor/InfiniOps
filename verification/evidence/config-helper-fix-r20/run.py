from pathlib import Path
import hashlib,json,os,subprocess,time
r=Path.cwd(); w=r/'.build/config-helper-product-r20'; w.mkdir(exist_ok=False); b=r/'.build/config-product-r1/build'
cm=str(r/'verification/.cache/tools/cmake/data/bin/cmake.exe')
env=dict(os.environ); env['PATH']=str(r/'.build/rt-prefix/bin')+os.pathsep+'C:/Software/Perl/c/bin'+os.pathsep+env['PATH']; env['OMP_NUM_THREADS']='1'
paths=['include/infini/ops/provider_sdk.h','include/infini/ops/compat/operator.h','include/infini/ops/compat/contract.h','include/infini/ops/compat/provider.h','tools/generate_compat.py','tests/test_legacy_configuration.cc','tests/test_lm_config_protocol.cc','CMakeLists.txt']
sha=lambda p:hashlib.sha256((r/p).read_bytes()).hexdigest()
before={p:sha(p) for p in paths}; rows=[]
commands=[('configure',[cm,'-S',str(r),'-B',str(b),'-G','MinGW Makefiles','-DCMAKE_MAKE_PROGRAM=C:/Software/Perl/c/bin/gmake.exe','-DCMAKE_CXX_COMPILER=C:/Software/Perl/c/bin/g++.exe','-DCMAKE_PREFIX_PATH='+str(r/'.build/rt-prefix'),'-DINFINIOPS_ENABLE_LM_COMPAT=ON','-DINFINIOPS_ENABLE_NVIDIA=OFF','-DCMAKE_BUILD_TYPE=Release','-DBUILD_TESTING=ON']),('build',[cm,'--build',str(b),'--target','infiniops_lm_config_protocol_tests','infiniops_legacy_configuration_tests','infiniops_compat_protocol_tests','infiniops_legacy_binding_tests','-j','4'])]
for target in ['infiniops_lm_config_protocol_tests','infiniops_legacy_configuration_tests','infiniops_compat_protocol_tests','infiniops_legacy_binding_tests']:
 commands.append((target,[str(b/(target+'.exe'))]+(['cpu'] if target=='infiniops_lm_config_protocol_tests' else [])))
for label,cmd in commands:
 print('BEGIN',label,flush=True); start=time.time()
 with (w/(label+'.log')).open('w') as log: result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
 rows.append({'label':label,'argv':cmd,'exit_code':result.returncode,'elapsed_seconds':time.time()-start,'log_sha256':hashlib.sha256((w/(label+'.log')).read_bytes()).hexdigest()}); print('END',label,result.returncode,flush=True)
 report={'commands':rows,'source_sha256_before':before,'source_sha256_after':{p:sha(p) for p in paths}}
 report['source_unchanged']=report['source_sha256_before']==report['source_sha256_after']; report['passed']=all(x['exit_code']==0 for x in rows) and len(rows)==len(commands)
 (w/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 if result.returncode: raise SystemExit(result.returncode)
