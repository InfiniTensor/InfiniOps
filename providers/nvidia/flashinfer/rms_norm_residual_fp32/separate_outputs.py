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
# Preserve the upstream FP32 sum, reduction and scale.
# Route loads and stores to separate storage. The residual's source
# and destination may independently be FP32, even when the model is BF16.
for before, after in (
    ("typename T>", "typename T, typename R, typename S>"),
    ("FusedAddRMSNormKernel(T* __restrict__ input, T* __restrict__ residual,",
     "InfiniOutFusedAddRMSNormKernel(T* input, R* residual, T* __restrict__ out, S* __restrict__ saved,"),
    ("vec_t<T, VEC_SIZE> residual_vec;", "vec_t<R, VEC_SIZE> residual_vec; vec_t<S, VEC_SIZE> sum_vec;"),
    ("residual_vec[j] = (T)x;", "sum_vec[j] = (S)x;"),
    ("residual_vec.store(residual +", "sum_vec.store(saved +"),
    ("input_vec.store(input +", "input_vec.store(out +"),
    # At most 8192 elements, 8 per thread, with ceil(width/256) warps.
    # A single round lets each lane carry its own FP32 sum across reduction.
    ("const uint32_t rounds = ceil_div",
     "vec_t<float, VEC_SIZE> held; const uint32_t rounds = VEC_SIZE == 8 ? 1 : ceil_div"),
    ("x_vec.store(smem_x +", "if constexpr (VEC_SIZE == 8) held = x_vec; else x_vec.store(smem_x +"),
    ("x_vec.load(smem_x +", "if constexpr (VEC_SIZE == 8) x_vec = held; else x_vec.load(smem_x +"),
    # All lanes obtain the same shuffle sum. Give each slot a single writer.
    ("smem[ty] = sum_sq;", "if (tx == 0) smem[ty] = sum_sq;"),
    ("smem[0] = sum_sq;", "if (tx == 0) smem[0] = sum_sq;"),
):
    if body.count(before) != 1:
        raise ValueError(f"FlashInfer ABI mismatch at {before}")
    body = body.replace(before, after)
print(text[:text.index("*/") + 2])
print("// Modified by InfiniOps: separate read-only sources and independent residual storage and one-round register reuse.")
print(f'#include "{header.as_posix()}"')
print("namespace flashinfer::norm {")
print(body)
print("}")
