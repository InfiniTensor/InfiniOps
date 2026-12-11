"""Copy a hash-verified native closure; old dispatch/config/handles stay out."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument('--source', type=Path, required=True)
parser.add_argument('--lock', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--providers', type=Path, nargs='+', required=True,
                    help='Translation units selected by the product package')
parser.add_argument('--print-dependencies', action='store_true',
                    help='Write verified source paths to stdout and diagnostics to stderr')
args = parser.parse_args()
log = sys.stderr if args.print_dependencies else sys.stdout


def reject_linked_parents(path):
    absolute = path.absolute()
    for parent in (absolute, *absolute.parents):
        if parent.is_symlink() or (hasattr(parent, 'is_junction') and parent.is_junction()):
            raise ValueError('linked source/output path or parent: ' + str(parent))


reject_linked_parents(args.source)
reject_linked_parents(args.output)
reject_linked_parents(args.lock)
record = json.loads(args.lock.read_text())['projects']['InfiniOps']
root = args.source / 'src'
files = {}
sdk_headers = set()
forbidden = {'operator.h', 'config.h', 'handle.h', 'tuning.h', 'tuning.cc'}


def visit(relative):
    if relative in files or relative in sdk_headers:
        return
    if relative.startswith('base/') or relative in forbidden:
        sdk_headers.add(relative)
        return
    path = root / relative
    reject_linked_parents(path)
    if not path.is_file() or path.is_symlink():
        raise ValueError('missing/linked source: ' + relative)
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if record['files'].get('src/' + relative) != digest:
        raise ValueError('fixed source hash mismatch: ' + relative)
    files[relative] = digest
    for name in re.findall(r'^\s*#\s*include\s*"([^"\n]+)"', data.decode(), re.MULTILINE):
        candidate = root / name
        if not candidate.is_file():
            candidate = path.parent / name
        visit(candidate.relative_to(root).as_posix())


translation_units = {}
seeds = set()
provider_root = Path(__file__).resolve().parent / 'providers'
project_root = Path(__file__).resolve().parents[4]
private_headers = {}
deferred_includes = set()


def collect_references(path, visited=None):
    """Follow selected component headers, never discover unrelated packages."""
    reject_linked_parents(path)
    if visited is None:
        visited = set()
    identity = path.resolve()
    if identity in visited:
        return set()
    visited.add(identity)
    data = path.read_bytes()
    references = set()
    for name in re.findall(r'^\s*#\s*include\s*"([^"\n]+)"',
                           data.decode('utf-8'), re.MULTILINE):
        candidate = path.parent / name
        if not candidate.is_file():
            candidate = project_root / name
        if candidate.is_file():
            reject_linked_parents(candidate)
            candidate = candidate.resolve()
            try:
                relative = candidate.relative_to(project_root).as_posix()
            except ValueError:
                raise ValueError('private include escapes selected project: ' + str(candidate))
            private_headers[relative] = hashlib.sha256(candidate.read_bytes()).hexdigest()
            references.update(collect_references(candidate, visited))
        elif name.startswith('native/cuda/') or 'src/' + name in record['files']:
            # Frozen dependencies remain exclusively hash-verified by visit().
            relative = PurePosixPath(name)
            if relative.is_absolute() or '..' in relative.parts or '\\' in name:
                raise ValueError('unsafe native include')
            references.add(name)
        else:
            if name.startswith('.') or PurePosixPath(name).is_absolute():
                raise ValueError('unresolved private project include: ' + name)
            # Installed/generated or toolchain includes are resolved by CMake.
            deferred_includes.add(name)
    return references


for unit in sorted(args.providers, key=lambda p: p.as_posix()):
    reject_linked_parents(unit)
    if not unit.is_file() or unit.suffix not in {'.cc', '.cpp', '.cxx', '.cu'}:
        raise ValueError('missing or unsupported provider translation unit: ' + str(unit))
    data = unit.read_bytes()
    references = sorted(collect_references(unit))
    seeds.update(references)
    translation_units[Path(os.path.relpath(unit, provider_root)).as_posix()] = {
        'sha256': hashlib.sha256(data).hexdigest(), 'native_references': references}
if not seeds:
    raise ValueError('package has no explicit MetaX native source references')
for relative in sorted(seeds):
    visit(relative)
audit = {'fixed_revision': record['revision'], 'source_files': files,
         'provided_by_compatibility_sdk': sorted(sdk_headers),
         'provider_translation_units': translation_units,
         'selected_private_headers': private_headers,
         'deferred_generated_or_toolchain_includes': sorted(deferred_includes),
         'native_seed_headers': sorted(seeds),
         'automatic_external_library_discovery': False,
         'original_legacy_capture_safe': False, 'old_operator_factory_copied': False,
         'datatype_dispatch_helper_present': 'dispatcher.h' in files,
         'runtime_forwarders_reuse_infini_rt': True}
data = json.dumps(audit, sort_keys=True, indent=2)+'\n'
if args.output.is_symlink():
    raise ValueError('linked output directory')
args.output.mkdir(parents=True, exist_ok=True)
target = args.output / 'source-audit.json'
old_files = {}
entries = list(args.output.rglob('*'))
if any(not p.is_file() and not p.is_dir() for p in entries):
    raise ValueError('non-regular generated output')
if any(p.is_symlink() or (hasattr(p, 'is_junction') and p.is_junction())
       or (p.is_file() and p.stat().st_nlink != 1) for p in entries):
    raise ValueError('linked generated output')
present = {p.relative_to(args.output).as_posix() for p in entries if p.is_file()}
if target.exists():
    previous = json.loads(target.read_text())
    if previous.get('fixed_revision') != record['revision']:
        raise ValueError('old audit revision differs')
    old_files = previous.get('source_files')
    if not isinstance(old_files, dict) or not old_files:
        raise ValueError('old audit has no owned source files')
    for relative, digest in old_files.items():
        path = PurePosixPath(relative)
        if (path.is_absolute() or '..' in path.parts or '\\' in relative
                or path.as_posix() != relative or ':' in relative):
            raise ValueError('unsafe old ownership path')
        if record['files'].get('src/' + relative) != digest:
            raise ValueError('old owned file is not in the fixed lock: ' + relative)
        generated = args.output / relative
        if not generated.is_file() or hashlib.sha256(generated.read_bytes()).hexdigest() != digest:
            raise ValueError('old owned file missing or modified: ' + relative)
    if present != set(old_files) | {'source-audit.json'}:
        raise ValueError('unknown generated output files')
elif present:
    raise ValueError('generated files exist without ownership audit')
owned_directories = set()
for relative in old_files:
    owned_directories.update(p.as_posix() for p in PurePosixPath(relative).parents if p.as_posix() != '.')
if {p.relative_to(args.output).as_posix() for p in entries if p.is_dir()} != owned_directories:
    raise ValueError('unknown generated output directory')

# Validate every new byte before any mutation. The old audit is the sole delete
# authority; stale files are removed only after its complete ownership check.
new_bytes = {}
for relative, digest in files.items():
    value = (root / relative).read_bytes()
    if hashlib.sha256(value).hexdigest() != digest:
        raise ValueError('fixed input changed during preparation')
    if relative not in old_files:
        new_bytes[relative] = value
for relative, value in new_bytes.items():
    dest = args.output / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('xb') as f:
        f.write(value)
for relative in sorted(set(old_files) - set(files)):
    stale = args.output / relative
    stale.unlink()
    parent = stale.parent
    while parent != args.output and not any(parent.iterdir()):
        parent.rmdir()
        parent = parent.parent
if target.exists() and target.read_text() == data:
    print('Verified', len(files), 'unchanged native files; retained public SDK boundary', file=log)
else:
    # Failed writes leave an inconsistent ownership tree and force rejection on
    # the next configure. No partial ownership claim is published or recovered.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n',
                                         dir=args.output, prefix='.audit-', delete=False) as f:
            temporary = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
print('Verified', len(files), 'native files; retained public SDK boundary', file=log)
if args.print_dependencies:
    dependencies = {(root / relative).absolute().as_posix() for relative in files}
    dependencies.update((project_root / relative).as_posix() for relative in private_headers)
    dependencies.update(unit.absolute().as_posix() for unit in args.providers)
    for dependency in sorted(dependencies):
        print(dependency)
