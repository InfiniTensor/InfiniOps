"""Stage the pinned, dropout-free backward kernels without changing the vendor tree."""
from pathlib import Path
import sys
source, dest = map(Path, sys.argv[1:])
dest.mkdir(exist_ok=True)
for name in ('flash_bwd_kernel.h', 'flash_bwd_preprocess_kernel.h', 'flash_bwd_launch_template.h', 'alibi.h'):
    code = (source / name).read_text()
    if name == 'flash_bwd_launch_template.h':
        old = '#include <c10/cuda/CUDAException.h>  // For C10_CUDA_CHECK and C10_CUDA_KERNEL_LAUNCH_CHECK'
        assert code.count(old) == 1
        code = code.replace(old, '#include "infini_flash_cuda.h"')
        code = code.replace('C10_CUDA_KERNEL_LAUNCH_CHECK()', 'INFINI_FLASH_KERNEL_CHECK()')
        code = code.replace('C10_CUDA_CHECK(', 'INFINI_FLASH_CUDA_CHECK(')
    if name == 'flash_bwd_kernel.h':
        old = 'params.rng_state[0], params.rng_state[1]'
        assert code.count(old) == 1
        code = code.replace(old, 'Is_dropout ? params.rng_state[0] : 0, Is_dropout ? params.rng_state[1] : 0')
    assert 'C10_' not in code and 'at::' not in code
    if code != (source / name).read_text():
        code = '// Adapted for native dropout-free InfiniOps submissions from FlashAttention 2.8.3.\n'+code
    file = dest / name
    if not file.exists() or file.read_text() != code:
        file.write_text(code)
