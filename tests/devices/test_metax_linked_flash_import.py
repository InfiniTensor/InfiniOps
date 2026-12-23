import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(os.environ.get("INFINIOPS_TEST_OPS_SOURCE", ROOT / ".cache/sources/InfiniOps"))
IMPORTER = ROOT / "legacy/providers/metax/linked_attention/prepare_source.py"
LOCK = ROOT / "profiles/infini_lm/inputs/stack.lock.json"
HEADERS = [f"linked/torch/metax/ops/{name}/flash_attn.h" for name in
           ("flash_attn_varlen_func", "flash_attn_with_kvcache")]


@unittest.skipUnless(SOURCE.is_dir(), "frozen InfiniOps checkout is unavailable")
@unittest.skipUnless((ROOT / "legacy/providers/metax/linked_attention").is_dir(), "legacy/providers/metax/linked_attention omitted from source tree")
class MetaXLinkedFlashImportTests(unittest.TestCase):
    def test_only_declarations_materialized_and_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as generated:
            output = Path(generated)
            command = [sys.executable, "-B", str(IMPORTER), "--source", str(SOURCE),
                       "--lock", str(LOCK), "--output", generated]
            subprocess.run(command, check=True, capture_output=True)
            audit = json.loads((output / 'source-audit.json').read_text())
            self.assertEqual(len(audit['compiled_support']),6)
            self.assertEqual(len(audit['reference_only']),4)
            self.assertFalse(audit['old_vendor_translation_units_compiled'])
            self.assertFalse(audit['old_generic_execution_headers_compiled'])
            for name in HEADERS:
                self.assertEqual((output/name).read_bytes(),(SOURCE/'src'/name).read_bytes())
            for name in audit['reference_only']:
                self.assertFalse((output/name).exists(),name)
            subprocess.run(command, check=True, capture_output=True)

            changed = output / next(iter(HEADERS))
            changed.write_bytes(changed.read_bytes() + b"\n// unexpected edit\n")
            rejected = subprocess.run(command, capture_output=True, check=False)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn(b"Generated MetaX linked source differs", rejected.stderr)

    def test_reference_only_inputs_still_hash_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp);source=work/'fixed'
            names=['torch/c10.h','torch/device_.h','torch/tensor_.h','torch/metax/c10.h']
            for route in ('flash_attn_varlen_func','flash_attn_with_kvcache'):
                names+=['linked/torch/ops/'+route+'.h']
                names+=[f'linked/torch/metax/ops/{route}/flash_attn.{suffix}' for suffix in ('h','cc')]
            for name in names:
                target=source/'src'/name;target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(SOURCE/'src'/name,target)
            changed=source/'src/linked/torch/metax/ops/flash_attn_varlen_func/flash_attn.cc'
            with changed.open('ab') as f:f.write(b'\n// changed reference\n')
            result=subprocess.run([sys.executable,'-B',str(IMPORTER),'--source',str(source),
                '--lock',str(LOCK),'--output',str(work/'out')],capture_output=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn(b'Fixed MetaX linked source differs',result.stderr)
            self.assertFalse((work/'out').exists())


@unittest.skipUnless((ROOT / "providers/metax/maca/linked_torch").is_dir(), "providers/metax/maca/linked_torch omitted from source tree")
class MetaXOutputWritebackTests(unittest.TestCase):
    def test_validate_before_writes_and_no_retry_after_partial_failure(self):
        compiler=shutil.which('g++') or ('C:/Software/Perl/c/bin/g++.exe' if os.name=='nt' else None)
        if not compiler:self.skipTest('C++ compiler unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp);source=work/'test.cc';exe=work/('test.exe' if os.name=='nt' else 'test')
            source.write_text(r'''
#include "providers/metax/maca/linked_torch/output_writeback.h"
#include <cassert>
#include <string>
#include <vector>
using infini::ops::metax::linked_torch::write_outputs;
int main(){
  std::vector<int> writes;
  auto primary=[&](int value){writes.push_back(value);};
  auto auxiliary=[&](const auto &values){writes.push_back(values[1]);writes.push_back(values[2]);};
  for(std::size_t required:{1U,2U,3U})for(std::size_t count=0;count<required;++count){
    try{write_outputs(std::vector<int>(count),required,"frozen error",primary,auxiliary);assert(false);}
    catch(const std::runtime_error &e){assert(std::string(e.what())=="frozen error");}
    assert(writes.empty());
  }
  write_outputs(std::vector<int>{7,8,9,10},3,"error",primary,auxiliary);
  assert((writes==std::vector<int>{7,8,9}));writes.clear();
  try{write_outputs(std::vector<int>{7,8,9},3,"error",[&](int){writes.push_back(1);throw 42;},auxiliary);assert(false);}
  catch(int value){assert(value==42);}assert((writes==std::vector<int>{1}));writes.clear();
  try{write_outputs(std::vector<int>{7,8},2,"error",primary,[&](const auto &){writes.push_back(2);throw 43;});assert(false);}
  catch(int value){assert(value==43);}assert((writes==std::vector<int>{7,2}));
}
''')
            build=subprocess.run([compiler,'-std=c++17','-pedantic-errors','-O0','-I'+str(ROOT),
                str(source),'-o',str(exe)],capture_output=True,text=True)
            self.assertEqual(build.returncode,0,build.stderr)
            run=subprocess.run([str(exe)],capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stdout+run.stderr)


if __name__ == "__main__":
    unittest.main()
