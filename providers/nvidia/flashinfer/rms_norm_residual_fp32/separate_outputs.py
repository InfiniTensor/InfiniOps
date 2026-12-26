"""Generate a second, out-of-place entry from the locked Apache-2.0 kernel."""
from hashlib import sha256
from pathlib import Path
import sys

header = Path(sys.argv[1])
data = header.read_bytes()
if sha256(data).hexdigest() != "f32e86ca9e3a9caf0163ac619464f784f26cddaa8f19ef47a706ca7a602b0987":
    raise ValueError("unexpected FlashInfer norm.cuh")
text = data.decode()
start = text.index("template <uint32_t VEC_SIZE, typename T>\n__global__ void FusedAddRMSNormKernel(")
body = text[start:text.index("\n}", start) + 2]
# Preserve the upstream FP32 sum, shared-memory buffer, reduction and scale.
# Only route loads and stores to separate storage. The residual's source
# and destination may independently be FP32, even when the model is BF16.
for before, after in (
    ("typename T>", "typename T, typename R, typename S>"),
    ("FusedAddRMSNormKernel(T* __restrict__ input, T* __restrict__ residual,",
     "InfiniOutFusedAddRMSNormKernel(T* input, R* residual, T* __restrict__ out, S* __restrict__ saved,"),
    ("vec_t<T, VEC_SIZE> residual_vec;", "vec_t<R, VEC_SIZE> residual_vec; vec_t<S, VEC_SIZE> sum_vec;"),
    ("residual_vec[j] = (T)x;", "sum_vec[j] = (S)x;"),
    ("residual_vec.store(residual +", "sum_vec.store(saved +"),
    ("input_vec.store(input +", "input_vec.store(out +"),
):
    if body.count(before) != 1:
        raise ValueError(f"FlashInfer ABI mismatch at {before}")
    body = body.replace(before, after)
print(text[:text.index("*/") + 2])
print("// Modified by InfiniOps: separate read-only sources and independent residual storage.")
print(f'#include "{header.as_posix()}"')
print("namespace flashinfer::norm {")
print(body)
print("}")
