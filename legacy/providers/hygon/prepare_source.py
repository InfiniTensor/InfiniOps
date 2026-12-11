"""Copy hash-verified Hygon implementations and private helpers."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

parser = argparse.ArgumentParser()
parser.add_argument('--source', type=Path, required=True)
parser.add_argument('--lock', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--providers', type=Path, nargs='+', required=True)
parser.add_argument('--linked-attention', action='store_true')
parser.add_argument('--aten-alternates', action='store_true')
parser.add_argument('--aten-generated-root', type=Path)
parser.add_argument('--aten-generated-lock', type=Path)
parser.add_argument('--aten-generated-declarations', action='store_true')
args = parser.parse_args()
record = json.loads(args.lock.read_text(encoding='utf-8'))['projects']['InfiniOps']
root = args.source.resolve() / 'src'
files = {}
origins = {}
materialized = {}
sdk_headers = set()
vendor_headers = set()
forbidden = {'operator.h', 'config.h', 'handle.h', 'tuning.h', 'tuning.cc'}
public_headers = {'device.h', 'tensor.h'} if args.linked_attention or args.aten_alternates else set()
includes = re.compile(r'^\s*#\s*include\s*"([^"\n]+)"', re.MULTILINE)
cub_includes = re.compile(r'^\s*#\s*include\s*<(cub/[^>\n]+)>', re.MULTILINE)
aten_sources = {
    'torch/ops/add/add.cc': (b'Add', b'1'),
    'torch/ops/gemm/gemm.cc': (b'Gemm', b'2'),
}
generated = {}
if args.aten_generated_root or args.aten_generated_lock:
    if not args.aten_generated_root or not args.aten_generated_lock or not args.aten_alternates:
        parser.error('generated ATen sources require their frozen lock and the ATen alternates')
    generation = json.loads(args.aten_generated_lock.read_text(encoding='utf-8'))
    generated = generation['files']
    operators = ('argmax', 'cat', 'fill', 'gelu', 'mul', 'relu', 'sigmoid', 'silu', 'softmax')
    expected = {f'torch/{op}/{op}.{ext}' for op in operators for ext in ('h', 'cc')}
    if generation['revision'] != record['revision'] or not isinstance(generated, dict) or generated.keys() != expected or not all(
        isinstance(value, str) and re.fullmatch(r'[a-f0-9]{64}', value) for value in generated.values()
    ):
        raise ValueError('invalid frozen generated ATen source inventory')
    generated_root = args.aten_generated_root.resolve(strict=True)


def select_aten_instances(data, operator, slot):
    pattern = (rb"^template class Operator<" + operator
               + rb", Device::Type::(k\w+), " + slot + rb">;\r?\n")
    instances = re.findall(pattern, data, re.MULTILINE)
    if len(instances) != 9 or len(set(instances)) != 9 or b'kHygon' not in instances:
        raise ValueError('unexpected frozen ATen instance list: ' + operator.decode('ascii'))
    devices = {b'kHygon', b'kCpu'} if generated else {b'kHygon'}
    return re.sub(pattern, lambda row: row[0] if row[1] in devices else b'', data,
                  flags=re.MULTILINE)


def visit(relative):
    name = PurePosixPath(relative)
    if name.is_absolute() or '..' in name.parts:
        raise ValueError('include is outside the fixed source tree: ' + relative)
    if relative in files or relative in sdk_headers:
        return
    if relative.startswith('base/') or relative in forbidden or relative in public_headers:
        sdk_headers.add(relative)
        return
    path = (generated_root if relative in generated else root) / relative
    if not path.is_file() or path.is_symlink():
        raise ValueError('missing/linked source: ' + relative)
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    expected = generated.get(relative) if relative in generated else record['files'].get('src/' + relative)
    if expected != digest:
        raise ValueError('fixed source hash mismatch: ' + relative)
    files[relative] = digest
    origins[relative] = path
    materialized[relative] = (
        select_aten_instances(data, *aten_sources[relative])
        if args.aten_alternates and relative in aten_sources else data
    )
    source = data.decode('utf-8')
    vendor_headers.update(cub_includes.findall(source))
    for name in includes.findall(source):
        if name == 'cublas_v2.h':
            vendor_headers.add(name)
            continue
        if name in generated:
            visit(name)
            continue
        candidate = root / name
        if not (name.startswith('base/') or name in forbidden or name in public_headers
                or candidate.is_file()):
            candidate = path.parent / name
        visit(candidate.relative_to(root).as_posix())


source_roots = ()
extra_roots = ('torch/hygon/c10.h',)
if args.linked_attention:
    source_roots = ('linked/torch/hygon/ops/',)
    extra_roots += ('linked/torch/ops/flash_attn_with_kvcache.h',
                    'linked/torch/ops/flash_attn_varlen_func.h')
if args.aten_alternates:
    extra_roots += ('torch/tensor_.h',)
    extra_roots += ('torch/ops/add/add.h', 'torch/ops/gemm/gemm.h')
    extra_roots += tuple(aten_sources)
    extra_roots += tuple(name for name in generated
                         if args.aten_generated_declarations or name.endswith('.cc'))
if not (args.linked_attention or args.aten_alternates):
    source_roots = ('native/cuda/hygon/', 'native/cuda/ops/')
    extra_roots = (
        'common/generic_utils.h', 'dispatcher.h', 'host_range_profiler.h',
        'native/cuda/device_buffer.h',
    )
entries = {
    include for provider in args.providers
    for include in includes.findall(provider.read_text(encoding='utf-8'))
    if include.startswith(source_roots) or include in extra_roots
}
if not entries:
    raise ValueError('no fixed Hygon implementations referenced by the providers')
for name in sorted(entries):
    visit(name)
reference_only = []
if args.aten_generated_declarations:
    if not generated:
        raise ValueError('declaration adapters require the frozen generated source lock')
    declarations = {name for name in generated if name.endswith('.h')}
    implementations = {name for name in generated if name.endswith('.cc')}
    if (declarations | implementations != generated.keys()
            or declarations != {Path(name).with_suffix('.h').as_posix() for name in implementations}
            or not declarations <= files.keys()
            or implementations & files.keys()):
        raise ValueError('declaration adapters must reference every generated header and no implementation .cc')
    reference_only = sorted(implementations)
    for name in reference_only:
        visit(name)
if generated.keys() - files.keys():
    raise ValueError('not all frozen generated ATen inputs are referenced')
args.output.mkdir(parents=True, exist_ok=True)
expected = set(files) | {'source-audit.json', 'source-dependencies.txt'}
present = {p.relative_to(args.output).as_posix() for p in args.output.rglob('*') if p.is_file()}
if present - expected:
    raise ValueError('unexpected output files')
for relative, data in materialized.items():
    dest = args.output / relative
    if dest.exists():
        if dest.is_symlink() or dest.read_bytes() != data:
            raise ValueError('output pollution: ' + relative)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('xb') as f:
            f.write(data)
audit = {'fixed_revision': record['revision'], 'source_files': files,
         'implementation_headers': sorted(entries),
         'provided_by_compatibility_sdk': sorted(sdk_headers),
         'provided_by_dtk_cuda_toolkit': sorted(vendor_headers),
         'original_legacy_capture_safe': False,
         'second_execution_registry_or_runtime_copied': False,
         'retained_dtype_dispatch_helpers': [p for p in files if p == 'dispatcher.h']}
if args.aten_alternates:
    audit['hygon_aten_materialized_files'] = {
        name: hashlib.sha256(materialized[name]).hexdigest()
        for name in sorted(aten_sources.keys() & materialized.keys())
    }
if generated:
    audit['generated_aten_source_lock_sha256'] = hashlib.sha256(args.aten_generated_lock.read_bytes()).hexdigest()
    audit['generated_aten_reference_only_inputs'] = reference_only
reports = {
    'source-audit.json': json.dumps(audit, sort_keys=True, indent=2) + '\n',
    'source-dependencies.txt': ''.join(origins[name].as_posix() + '\n' for name in sorted(files)),
}
for name, data in reports.items():
    target = args.output / name
    if target.exists() and target.read_text(encoding='utf-8') != data:
        raise ValueError('existing report differs: ' + name)
    if not target.exists():
        target.write_text(data, encoding='utf-8')
print('Verified', len(files), 'Hygon implementation files; retained public SDK boundary')
