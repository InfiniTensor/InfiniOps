# Optional CNNL SafeSoftmax

Append `cambricon/cnnl/safe_softmax` to `INFINIOPS_PLATFORM_PACKAGES` in a
modern SDK build. This package registers one implementation of
`infini.safe_softmax@1:Tensor.out` and does not override a default. A sole
provider becomes the inferred default. Omit the package to keep the previous
dispatch. The ordinary Softmax package remains independent.

The build uses the existing Neuware and InfiniRT toolchain checks plus SHA-256
pins for the CNNL 2.2.14 header and shared object in provider-package.cmake.
Deploy the same shared object. No vendor sources or binaries are bundled.
The implementation reuses the typed Softmax submission with CNNL accurate
mode. On the qualified MLU590-M9D, CNNL propagates NaN and +infinity to all
probabilities and returns NaNs for an all-negative-infinity row. A second
kernel on the same queue inspects one output per row. Only rows with a NaN
probe require a bitwise count of negative infinities in the input. Zeroing
requires an exact match across the entire row, including the final element.

The supported domain is contiguous disjoint FP32 matrices, last dimension
at most 8192, axis 1 or -1, at most INT_MAX bytes and a non-null queue on
the active device. Independent leading dimensions can be flattened by the
caller. Empty matrices submit nothing. No external workspace or capture
support. Calls using the same plan must be serialized, including before
switching queues. Unsupported calls should use the caller's existing
fallback before submission. Submission failures propagate.

Configure the standalone test directory against the installed SDK and
InfiniRT. Set TRACE_CNNL_SAFE=ON to trace the real library and queue in
the test executable. Use a single visible card and supply its PCI address
and 32 hexadecimal UUID digits in INFINIOPS_TEST_CAMBRICON_PCI and
INFINIOPS_TEST_CAMBRICON_UUID. The test requires the optional package as
the only SafeSoftmax provider and may coexist with ordinary Softmax.
