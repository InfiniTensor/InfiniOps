from collections import Counter
import json
from pathlib import Path
import re
import subprocess

task = Path('/home/whj/infiniops-validation-20261031')
root = task/'call-prepared-ip-profile-r3'
report = {}
for side,package in [('legacy','legacy-sdk-r2'),('candidate','lm-native-a100-r3')]:
    directory = root/side
    library = task/package/'sdk/lib/libinfiniops.so'
    lines = (directory/'infiniops-nm.stdout.log').read_text().splitlines()
    line = next(line for line in lines if 'Operator<infini::ops::Add,' in line and 'Compute<float>' in line and '._omp_fn.0]' in line)
    match = re.match(r'^([0-9a-f]+)\s+([0-9a-f]+)\s+\w\s+(.*)$',line)
    start,size = (int(match[i],16) for i in (1,2))
    command = ['objdump','-d','-C','--start-address='+str(start),'--stop-address='+str(start+size),str(library)]
    p = subprocess.run(command,capture_output=True,text=True,check=True)
    (directory/'add-float-omp.disassembly.log').write_text(p.stdout)
    (directory/'add-float-omp.disassembly.command.json').write_text(json.dumps(command,indent=2))
    instructions = Counter(re.findall(r'^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2} )+\s*(\S+)',p.stdout,re.M))
    report[side] = {'symbol':match[3],'address':start,'bytes':size,'instruction_counts':dict(instructions)}
for side,build,needle in [('legacy',task/'legacy-sdk-r2/build/InfiniOps','operator_call_instantiations_0.cc.o:'),('candidate',task/'lm-native-a100-r1/build','register_lm_native_cpu_add_0.cc.o:')]:
    lines = (build/'build.ninja').read_text().splitlines()
    index = next(i for i,line in enumerate(lines) if line.startswith('build ') and needle in line)
    report[side]['compile_record'] = lines[index:index+8]
    report[side]['compiler_cache'] = [line for line in (build/'CMakeCache.txt').read_text().splitlines() if re.match(r'CMAKE_(BUILD_TYPE|CXX_COMPILER|CUDA_HOST_COMPILER|CXX_FLAGS_RELEASE|CUDA_FLAGS_RELEASE):',line)]
(root/'native-codegen-comparison.json').open('x').write(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
