"""The actual MetaX importer verifies support-only adapter dependencies."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[2]
IMPORTER=ROOT/'legacy/providers/metax/locked_native/prepare_source.py'

@unittest.skipUnless((ROOT / "legacy/providers/metax").is_dir(), "legacy/providers/metax omitted from source tree")
class AdapterSourceInputsTest(unittest.TestCase):
    def test_private_header_dependencies_reconfigure_and_are_order_independent(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();project=root/'project';source=root/'fixed'
            importer=project/'legacy/providers/metax/locked_native/prepare_source.py'
            importer.parent.mkdir(parents=True);shutil.copyfile(IMPORTER,importer)
            private=project/'providers/common/selected.h';private.parent.mkdir(parents=True)
            private.write_text('#include "host_range_profiler.h"\n')
            units=[]
            for name in ('first.cc','second.cc'):
                unit=importer.parent/'providers'/name;unit.parent.mkdir(exist_ok=True)
                relative=Path(os.path.relpath(private,unit.parent)).as_posix()
                unit.write_text('#include "'+relative+'"\n');units.append(unit)
            fixed={'host_range_profiler.h':b'// locked profiler\n','dispatcher.h':b'// locked dispatcher\n'}
            for name,data in fixed.items():
                target=source/'src'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
            lock=root/'lock.json';lock.write_text(json.dumps({'projects':{'InfiniOps':{
                'revision':'fixture','files':{'src/'+n:hashlib.sha256(v).hexdigest() for n,v in fixed.items()}}}}))
            def run(order,out):
                result=subprocess.run([sys.executable,'-B',str(importer),'--source',str(source),
                    '--lock',str(lock),'--output',str(root/out),'--print-dependencies',
                    '--providers',*map(str,order)],capture_output=True,text=True,timeout=20)
                self.assertEqual(result.returncode,0,result.stderr)
                return json.loads((root/out/'source-audit.json').read_text()),result.stdout.splitlines()
            first,deps=run(units,'out');reverse,_=run(list(reversed(units)),'reverse')
            self.assertEqual(first,reverse)
            for unit in units:self.assertIn(unit.absolute().as_posix(),deps)
            self.assertIn(private.resolve().as_posix(),deps)
            for unit in first['provider_translation_units'].values():
                self.assertEqual(unit['native_references'],['host_range_profiler.h'])
            # A watched private header adds a frozen dependency without editing a TU.
            private.write_text('#include "host_range_profiler.h"\n#include "dispatcher.h"\n')
            updated,_=run(units,'out')
            self.assertEqual(set(updated['source_files']),set(fixed))
            self.assertIn('providers/common/selected.h',updated['selected_private_headers'])

    def test_actual_shared_adapters_materialize_their_own_kernel_dependencies(self):
        source = Path(os.environ.get("INFINIOPS_TEST_OPS_SOURCE", ROOT / ".cache/sources/InfiniOps"))
        if not source.is_dir():self.skipTest('frozen source unavailable')
        for name in ('add.cc','rms_norm.cc'):
            with self.subTest(adapter=name),TemporaryDirectory() as tmp:
                out=Path(tmp).resolve()/'generated'
                result=subprocess.run([sys.executable,'-B',str(IMPORTER),'--source',str(source),
                    '--lock',str(ROOT/'profiles/infini_lm/inputs/stack.lock.json'),
                    '--output',str(out),'--providers',str(ROOT/'legacy/providers/metax'/name)],
                    capture_output=True,text=True,timeout=20)
                self.assertEqual(result.returncode,0,result.stderr)
                audit=json.loads((out/'source-audit.json').read_text())
                for kernel in ('add','rms_norm'):
                    self.assertIn('native/cuda/ops/'+kernel+'/kernel.cuh',audit['source_files'])
                    self.assertFalse((out/('native/cuda/ops/'+kernel+'/kernel.h')).exists())
                for helper in ('common/generic_utils.h','dispatcher.h',
                               'native/cuda/device_buffer.h','native/cuda/runtime_utils.h'):
                    self.assertIn(helper,audit['source_files'])

    def test_support_only_closure_and_tamper_rejection(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();src=root/'fixed';provider=root/'adapter.cc';lock=root/'lock.json'
            files={'native/cuda/metax/caster.cuh':b'#include "caster.h"\n',
                   'caster.h':b'// fixed caster declaration\n',
                   'native/cuda/metax/runtime_.h':b'// fixed runtime forwarders\n',
                   'native/cuda/metax/ops/unselected/kernel.h':b'// must not be copied\n'}
            for name,value in files.items():
                path=src/'src'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(value)
            lock.write_text(json.dumps({'projects':{'InfiniOps':{'revision':'fixture','files':{
                'src/'+name:hashlib.sha256(value).hexdigest() for name,value in files.items()}}}}))
            provider.write_text('#include "native/cuda/metax/caster.cuh"\n#include "native/cuda/metax/runtime_.h"\n')
            def run(out):
                return subprocess.run([sys.executable,'-B',str(IMPORTER),'--source',str(src),
                    '--lock',str(lock),'--output',str(root/out),'--providers',str(provider)],
                    capture_output=True,text=True,timeout=20)
            good=run('out');self.assertEqual(good.returncode,0,good.stderr)
            audit=json.loads((root/'out/source-audit.json').read_text())
            self.assertEqual(set(audit['source_files']),set(files)-{'native/cuda/metax/ops/unselected/kernel.h'})
            self.assertFalse((root/'out/native/cuda/metax/ops').exists())
            (src/'src/caster.h').write_text('// modified after lock\n')
            bad=run('bad');self.assertNotEqual(bad.returncode,0)
            self.assertIn('fixed source hash mismatch: caster.h',bad.stderr)
            self.assertFalse((root/'bad').exists())

if __name__=='__main__':unittest.main()
