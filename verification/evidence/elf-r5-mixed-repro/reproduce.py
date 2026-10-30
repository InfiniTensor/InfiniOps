import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

base = Path('/home/whj/infiniops-validation-20261031')
sdk = base / 'linux-unified-r5/sdk-integration/sdk'
rt = base / 'linux-unified-r5/rt-prefix'
source = base / 'unified-source-r5'
work = Path(tempfile.mkdtemp(prefix='elf-r5-repro-', dir=base))
main = work / 'main.cc'
main.write_text(r'''
#include <infini/ops/testing/add_suite.h>
#include <iostream>
namespace infini::ops::sdk { void register_assembled_providers(Registry&); }
int main() {
  try {
    using namespace infini::ops;
    sdk::Registry custom;
    sdk::register_assembled_providers(custom);
    custom.freeze();
    testing::run_add_suite(custom, "external.cpu.add.reverse");
    std::cout << "custom registry passed" << std::endl;
    std::vector<float> a{2,3}, b{4,5}, out(2);
    auto av=testing::tensor(a,{2},{1}), bv=testing::tensor(b,{2},{1});
    auto ov=testing::tensor(out,{2},{1});
    functional::add(Context(Device(Device::Type::kCpu)),av,bv,ov);
    testing::equal_values(out,{6,8});
    std::cout << "global functional passed" << std::endl;
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl; return 1;
  }
}
''')
provider = source / 'examples/external_provider/add_reverse.cc'
assembly = work / 'assembly.cc'
commands = []
def run(name, command):
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = work / (name+'.log')
    log.write_text(result.stdout)
    commands.append({'name':name,'command':command,'exit_code':result.returncode,'log':str(log)})
    print(name, 'exit', result.returncode, flush=True)
    print(result.stdout, end='', flush=True)
    return result.returncode
assert run('generate', ['python3', str(sdk/'share/InfiniOps/tools/assemble_providers.py'), '--output', str(assembly), str(provider)]) == 0
assert run('compile', ['g++', '-std=c++17', str(main), str(provider), str(assembly), '-I'+str(sdk/'include'), '-I'+str(rt/'include'), '-L'+str(sdk/'lib'), '-L'+str(rt/'lib'), '-Wl,-rpath,'+str(sdk/'lib')+':'+str(rt/'lib'), '-linfiniops', '-linfinirt', '-o', str(work/'repro')]) == 0
failed = run('mixed-custom-global', [str(work/'repro')])
run('host-symbols', ['nm', '-D', '-C', str(sdk/'lib/libinfiniops.so')])
run('consumer-symbols', ['nm', '-D', '-C', str(work/'repro')])
report = {'scope':'Existing r5 SDK unchanged; newly built consumer only', 'work':str(work), 'sdk_sha256':hashlib.sha256((sdk/'lib/libinfiniops.so').read_bytes()).hexdigest(), 'reproduced':failed==1, 'commands':commands}
(work/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print('REPORT',work/'report.json')
if failed != 1: raise SystemExit('expected reproduction failure absent')
