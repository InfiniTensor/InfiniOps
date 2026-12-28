"""Build and run the real composition with host stand-ins for MACA and child operators."""
from pathlib import Path
import argparse
import re
import subprocess
import tempfile

ap = argparse.ArgumentParser()
ap.add_argument('--ops', required=True, type=Path)
ap.add_argument('--rt', required=True, type=Path)
ap.add_argument('--cxx', default='c++')
args = ap.parse_args()
here = Path(__file__).resolve().parent
package = here.parents[2] / 'providers/metax/maca/ordered_rms_training'
with tempfile.TemporaryDirectory() as folder:
    tmp = Path(folder)
    (tmp / 'mcr').mkdir()
    for h in ['mc_runtime.h', 'mc_runtime_api_deprecated.h']:
        (tmp / 'mcr' / h).touch()
    # The pointwise kernels are grid-stride loops. One simulated thread visits
    # the complete range. Any introduction of a parallel reduction needs a new test.
    source = (package / 'provider.cc').read_text()
    assert not any(s in source for s in ['__shared__', '__shfl', '__syncthreads', 'residual::row_sum'])
    source, count = re.subn(r'<<<[^;]*?>>>\s*\(', '(', source)
    assert count == 7
    cpp = tmp / 'offline.cc'
    cpp.write_text((here / 'host.h').read_text() + source + (here / 'regression.inc').read_text())
    cmd = [args.cxx, '-std=c++17', '-O0', '-ffp-contract=off', '-fsanitize=undefined',
           '-fno-sanitize-recover=all', '-I'+str(tmp), '-I'+str(package)]
    for prefix in (args.ops, args.rt):
        cmd += ['-I'+str(prefix/'include'), '-L'+str(prefix/'lib'), '-Wl,-rpath,'+str(prefix/'lib')]
    subprocess.run(cmd + [str(cpp), '-linfiniops', '-linfinirt', '-o', str(tmp/'offline')], check=True)
    subprocess.run([tmp/'offline'], check=True)
