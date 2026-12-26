# Optional FlashInfer add and RMSNorm with independent outputs

Select the package nvidia/flashinfer/rms_norm_residual_fp32 explicitly. It adds
two variants of infini.rms_norm_residual_fp32@1:OptionalPost.TwoOutput. Both
preserve every read tensor and need zero external workspace. No defaults change.

* Policy{"nvidia.flashinfer.rms_norm_residual_fp32"} stages input and residual
  into the two independent output buffers with stream-ordered D2D copies and
  launches the **original** FlashInfer FusedAddRMSNormKernel there. All five
  tensors must have the same FP16, BF16 or FP32 type.
* Policy{"nvidia.flashinfer.rms_norm_residual_fp32.out"} launches an **adapted**
  one-kernel version. At configure time separate_outputs.py extracts the locked
  kernel and splits its input and output addresses. With BF16 input and weight,
  residual and residual_out may now independently be BF16 or FP32. The original
  FP32 intermediate, reduction, weight bias of zero and scaling order stay intact.
  The aligned eight-lane specialization retains one FP32 vector per thread
  across the reduction. It reserves only the padded warp sums in shared memory.
  Each reduced shared-memory slot has a single writer.

Neither variant implements residual_rms_norm training, which saves inverse RMS
and normalizes a rounded BF16 sum. Neither implements fused_add_rms_norm, which
mutates caller storage and normalizes a rounded sum. The inference contract
allows provider-specific FP32 reduction order. Keep graphs requiring another
rounding order on their original implementation.

Both require the public contiguous rank-two layout, no post_residual, width
1 through 8192, at most INT32_MAX rows and UINT32_MAX elements. Empty batches
are no-ops. Input views may alias. All writes are disjoint. A row uses at most
32 warps and 32896 bytes of shared memory. The vector path rechecks alignment
and divisibility at each submission, using the scalar specialization otherwise.
Use an explicit stream in the preparing CUDA context. Order streams before
rebinding. Check can_prepare or run_if_supported before selecting another
qualified provider. Never retry a submission error.

## Reproducible build

The [upstream header](https://github.com/flashinfer-ai/flashinfer/blob/d768c14e7cf5dd5df45a8a1de78ae815879f108a/include/flashinfer/norm.cuh)
is from flashinfer-python 0.6.12 (Apache-2.0), wheel SHA-256
0c7a01e586b4796810d974cbf13a9c0eb2ade6a94d12e3220cf7782a1c09b8d3.
Set SITE to the parent of flashinfer/ and flashinfer_python-0.6.12.dist-info/.
The package checks 11 headers and both metadata files, including the build
revision. The generated header retains attribution and a modification notice.
Redistributions must retain the upstream license and applicable notices.
Tested with CUDA 12.9 and SM80. Revalidate dependencies and ABI before updates.

From the InfiniOps root with an NVIDIA InfiniRT prefix RT and fresh directories:

```sh
pkg=nvidia/flashinfer/rms_norm_residual_fp32
cmake -S . -B b -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$RT" -DCMAKE_INSTALL_PREFIX="$PWD/sdk" \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF \
  -DINFINIOPS_ENABLE_PORTABLE=OFF -DINFINIOPS_ENABLE_LEGACY=OFF \
  -DINFINIOPS_ENABLE_LM_COMPAT=OFF -DBUILD_TESTING=OFF \
  -DINFINIOPS_PLATFORM_PACKAGES="$pkg;nvidia/cuda/rms_norm_residual_fp32" \
  -DINFINIOPS_FLASHINFER_RMS_SITE="$SITE"
cp b/generated/providers.sha256 expected.sha256
cmake -S . -B b -DINFINIOPS_EXPECTED_PROVIDER_LOCK="$PWD/expected.sha256"
cmake --build b -j2 && cmake --install b
cmake -S "providers/$pkg/tests" -B check -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/sdk;$RT"
cmake --build check -j2
# Use a single exclusively assigned device.
check/check_residual
for id in nvidia.flashinfer.rms_norm_residual_fp32 nvidia.flashinfer.rms_norm_residual_fp32.out
do
  check/shared_residual --device nvidia --native-only --require-explicit-stream \
    --provider "$id" --case infini.rms_norm_residual_fp32@1:OptionalPost.TwoOutput/two_outputs_fp32_sum
done
```
