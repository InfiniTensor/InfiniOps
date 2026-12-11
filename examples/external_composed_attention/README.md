# Dense grouped-query Attention composition

This opt-in NVIDIA provider implements the existing `infini.attention_with_kv_cache`
contract for contiguous float32 tensors in batch, sequence, head, dimension
order. It reads all positions in a dense cache. Select the provider with
`Policy{"external.nvidia.attention_with_kv_cache.composed"}`. The installed
registry and the legacy default keep their original provider.

The support query checks both GEMMs and Softmax in the selected assembly. The
installed consumer explicitly uses the host's pinned CUDA providers. An ordinary
source package registration resolves the dependencies from its own registry.
The parent plan prepares all three with one caller stream. The two GEMMs
select full FP32. For each batch and query head, the plan scores the mapped KV
head, normalizes scores and computes the weighted value sum. It reuses the two
intermediate matrices across heads. The caller supplies 256-byte-aligned
workspace disjoint from the live tensors. Required bytes are
`round_up(2 * Q * K * sizeof(float), 256) + max(child_workspace_sizes)`.
Capture eligibility comes from all three child plans. The caller keeps the plan,
bindings and workspace alive until queued execution and graph use end.

The supported domain uses an unmasked query and full-length read-only caches.
Masked, paged, append, rotary, ALiBi and auxiliary-output configurations fail
qualification before submission. A child execution failure propagates to the
caller.

Build the consumer against an installed NVIDIA LM SDK. Set `SM80_DEVICE` to an
idle device index or GPU UUID and run these commands from the repository root.

```sh
cmake -S examples/external_composed_attention/consumer -B build-composed-attention \
  -G Ninja -DCMAKE_PREFIX_PATH=/path/to/sdk -DCUDAToolkit_ROOT=/usr/local/cuda-12.9
cmake --build build-composed-attention --parallel 2
ctest --test-dir build-composed-attention --no-tests=error --output-on-failure
CUDA_VISIBLE_DEVICES="$SM80_DEVICE" build-composed-attention/composed_attention
```

CTest exercises the metadata and rejection checks with shape-only child
providers in the consumer registry. The device run verifies the actual SDK
child providers with the device context initialized.
The device test reuses TensorCases and a double-precision GQA oracle. It compares
default and explicit scales, checks the cache inputs, verifies workspace
rejections before writes and tests cuBLAS and CUDA Softmax in one graph. For
each scale, it replays the same graph with two different contents at the bound
value-cache address and checks both outputs against the independent oracle. The
output includes workspace bytes and descriptive CUDA event timings averaged
over 32 prepared calls or graph replays. These timings characterize the
optional composition on its test shape.
