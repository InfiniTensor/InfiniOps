import json
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from fixed_inputs import fixed_inputs, has_fixed_profile
sys.path.insert(0, str(ROOT / 'tools'))
import device_catalog as catalog
import generate_contracts as gen

class DeviceCatalogTest(unittest.TestCase):
    def test_names_and_aliases(self):
        self.assertEqual(len(catalog.device_names()), 10)
        for alias, name in [('cuda', 'nvidia'), ('maca', 'metax'), ('dtk', 'hygon')]:
            self.assertEqual(catalog.canonical_name(alias, True), name)
            with self.assertRaises(ValueError): catalog.canonical_name(alias)
        for name in ('any', 'unknown'):
            with self.assertRaises(ValueError): catalog.canonical_name(name, True)

    def test_invalid_catalogs(self):
        base = json.loads((ROOT / 'tools/device_catalog.json').read_text(encoding='utf-8'))
        import copy
        variants = []
        for mutate in (
            lambda d: d.update(schema=2),
            lambda d: d['devices'][1].update(enum=d['devices'][0]['enum']),
            lambda d: d['devices'][1].update(aliases=['cpu']),
            lambda d: d['devices'][0].update(name='any'),
            lambda d: d['devices'][0].update(aliases=['any']),
            lambda d: d['devices'][0].update(enum='kCount'),
        ):
            data = copy.deepcopy(base)
            mutate(data)
            variants.append(data)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'catalog.json'
            for data in variants:
                p.write_text(json.dumps(data), encoding='utf-8')
                with self.assertRaises(ValueError): catalog.load_catalog(p)
        with self.assertRaises(ValueError): catalog.canonical_name([])

    @unittest.skipUnless(has_fixed_profile(), "requires the fixed LM profile")
    def test_legacy_import_in_fresh_process(self):
        with tempfile.TemporaryDirectory() as d:
            command = [sys.executable, '-B', str(ROOT / 'legacy/tools/generate_compat.py'),
                       '--source', str(ROOT / 'legacy/frozen/infiniops-1ca4777'),
                       '--mapped-inventory', str(fixed_inputs() / "source-manifest.json"),
                       '--mapping-root', str(ROOT / 'legacy/lm/mappings'),
                       '--output', d, '--contract-catalog',
                       str(ROOT / 'contracts/activation/gelu.json')]
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_contract_device_domains(self):
        source = ROOT / 'contracts/activation/gelu.json'
        spec = json.loads(source.read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'spec.json'
            for name in catalog.device_names():
                spec['devices'] = [name]
                p.write_text(json.dumps(spec), encoding='utf-8')
                parsed = gen.read_contract(p)
                out = Path(d) / 'out'
                out.mkdir(exist_ok=True)
                gen.emit(parsed, 'spec.json', out)
                text = (out / (parsed['functional_name'] + '.h')).read_text(encoding='utf-8')
                self.assertIn('Device::Type::' + catalog.cpp_enum(name), text)
            for domain in (['cuda'], ['bogus'], ['any', 'cpu']):
                spec['devices'] = domain
                p.write_text(json.dumps(spec), encoding='utf-8')
                with self.assertRaises(ValueError): gen.read_contract(p)

if __name__ == '__main__': unittest.main()

