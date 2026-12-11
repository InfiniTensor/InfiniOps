"""Copy a hash-verified native closure; old dispatch/config/handles stay out."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

parser = argparse.ArgumentParser()
parser.add_argument('--source', type=Path, required=True)
parser.add_argument('--lock', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--wrapper', type=Path, action='append', required=True)
args = parser.parse_args()
record = json.loads(args.lock.read_text())['projects']['InfiniOps']
if record['revision'] != '1ca4777610d77e9063fffdb975ab35da8466104d':
    raise ValueError('unexpected fixed InfiniOps revision')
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


for unit in sorted(args.wrapper):
    if unit.is_symlink():
        raise ValueError('linked provider translation unit: ' + str(unit))
    for header in re.findall(
            r'^\s*#\s*include\s*"(native/(?:cambricon|cpu)/ops/[^"\n]+)"',
            unit.read_text(encoding='utf-8'), re.MULTILINE):
        relative = PurePosixPath(header)
        if '..' in relative.parts or '\\' in header:
            raise ValueError('unsafe native header: ' + header)
        visit(relative.as_posix())
        kernel = relative.with_name('kernel.mlu').as_posix()
        if 'src/' + kernel in record['files']:
            visit(kernel)
if not files:
    raise ValueError('no pinned Cambricon provider inputs')

args.output.mkdir(parents=True, exist_ok=True)
target = args.output / 'source-audit.json'
entries = list(args.output.rglob('*'))
if any(p.is_symlink() for p in entries) or args.output.is_symlink():
    raise ValueError('linked generated output')
present = {p.relative_to(args.output).as_posix() for p in entries if p.is_file()}
previous = {}
if target.exists():
    old_audit = json.loads(target.read_text())
    if old_audit['fixed_revision'] != record['revision']:
        raise ValueError('old audit revision differs')
    previous = old_audit['source_files']
    if present != set(previous) | {'source-audit.json'}:
        raise ValueError('unexpected output files')
elif present:
    raise ValueError('generated inputs lack an ownership audit')
for relative, digest in previous.items():
    if record['files'].get('src/' + relative) != digest or (
            hashlib.sha256((args.output / relative).read_bytes()).hexdigest() != digest):
        raise ValueError('previous generated input differs: ' + relative)
for relative, digest in files.items():
    dest = args.output / relative
    if dest.exists():
        if dest.is_symlink() or hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            raise ValueError('output pollution: ' + relative)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('xb') as f:
            f.write((root / relative).read_bytes())
for stale in set(previous) - set(files):
    (args.output / stale).unlink()
audit = {'fixed_revision': record['revision'], 'source_files': files,
         'provided_by_compatibility_sdk': sorted(sdk_headers),
         'original_legacy_capture_safe': False, 'new_runtime_or_dispatcher_copied': False}
data = json.dumps(audit, sort_keys=True, indent=2)+'\n'
if not target.exists() or target.read_text() != data:
    temporary = target.with_suffix('.tmp')
    with temporary.open('x') as stream:
        stream.write(data)
    temporary.replace(target)
print('Verified', len(files), 'native files; retained public SDK boundary')
