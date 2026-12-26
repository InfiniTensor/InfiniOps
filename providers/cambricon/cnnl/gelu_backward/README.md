# CNNL GELU backward

Optional next variant for `infini.gelu_backward@1:Tensor.Tensor.out`.
The three buffers are upstream gradient, saved pre-activation and writable
input gradient. Both activation modes use `cnnlActivationBackward` with
`CNNL_ACTIVATION_HIGH_PRECISION`. The descriptor takes the contract's
`tanh_approximation` flag unchanged. There is no dependency on a forward
package or an upper-layer framework.

## Scope and numerical limits

Use an MLU590-M9D, CNCC mtp_592 and CNNL 2.2.14. The package verifies
the installed header and DSO by SHA-256 and requests the assembly's ELF
link-map verification for `cnnlActivationBackward`. See
[provider-package.cmake](provider-package.cmake) for both hashes. The
runtime checks the library version and device model. Deploy the same
qualified DSO in the loader path. Version checks cannot detect an
arbitrary same-version replacement after linking.

Explicit policy `cambricon.cnnl.gelu_backward.high_precision` accepts
contiguous BF16 or FP32 with at most INT_MAX / 4 elements on the owning
current device and a non-null queue. Empty tensors submit nothing.
The public rule checks equal shapes, matching dtype and disjoint output.
Keep the non-reentrant plan, buffers and workspace alive through queue
completion. Order the old queue before rebinding to a different queue.
Graph capture is unsupported.

On this release a raw tanh backward produces NaNs for some large finite
inputs, including +/-1e20. A device pass bounds finite magnitudes at 32
before the vendor call. At that point both derivatives have saturated to
0 or 1 in FP32. Nonfinite encodings pass through. This pass also converts
the saved input to FP32 for BF16 erf. Raw BF16 erf differs from rounded
FP32 even for an upstream gradient of 1 at -0.80859375. The erf path
therefore promotes both operands and rounds only the final gradient.
For BF16 tanh the high precision direct call on guarded inputs matches
rounded FP32 across the BF16 input domain with the tested gradients.
BANG and CNNL can differ by rounding. Validate training loss before rollout.

Caller workspace is contiguous, disjoint and 256-byte aligned. With n
elements and each array rounded up to a multiple of 256 bytes, provide

- BF16 tanh, one 2n-byte array
- BF16 erf, three 4n-byte arrays
- FP32, one 4n-byte array

## Build and use

Add `cambricon/cnnl/gelu_backward` to `INFINIOPS_PLATFORM_PACKAGES`.
Keep `INFINIOPS_ENABLE_LEGACY=OFF` and select the existing
`activation/gelu_backward` contract. For a standalone build use the
explicit ID. The variant registers no primary.

For optional automatic routing retain `cambricon/bang/activation_ops`
and the normal strided domain, then set
`INFINIOPS_CAMBRICON_CNNL_GELU_BACKWARD_AUTO=ON`. The option defaults
to OFF. Only eligible BF16 invocations with at least 1,048,576 elements
are selected. All other unpinned invocations keep existing selection.
Explicit policies and fixed plans bypass the selector. Submission
errors propagate without retry. Disable AUTO to restore earlier routing.

Build the installed-SDK consumer from this directory with the same
Neuware environment and the matching InfiniRT installation.

```sh
cmake -S test -B build-test -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$OPS_ROOT;$RT_ROOT"
cmake --build build-test -j2
```

Run `build-test/check_backward` on one isolated device with
`INFINIOPS_TEST_CAMBRICON_PCI` and `INFINIOPS_TEST_CAMBRICON_UUID`
(32 lowercase hex digits) set to its physical identity. Use
`--standalone` for the standalone SDK, `--auto` for the combined
AUTO build and no argument for the combined explicit-only build.
A separate diagnostic build with `-DTRACE_CNNL_GELU_BACKWARD=ON` and
`--trace` reports the actual vendor activation descriptor, queue and
DSO. Keep tracing disabled for measurements.
