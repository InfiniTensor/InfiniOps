# OFFSET RMSNorm training on Cambricon

Use an isolated next SDK build with the provider package
`cambricon/bang/offset_rms_training` and public contracts
`normalization/rms_norm_with_stats;normalization/rms_norm_backward;normalization/residual_rms_norm;normalization/residual_rms_norm_backward`.
The package is opt-in. Run this consumer with just that package to test
domain rejection without other implementations making the same contracts available.

Configure this directory against the installed InfiniOps and InfiniRT prefixes
with NEUWARE_HOME pointing to the matching toolkit. Run the executable with
one visible MLU590-M9D (ISA 592) and INFINIOPS_TEST_CAMBRICON_PCI set to the
approved physical PCI address. The test uses two queues in the same context.

The dense cases use eps=3 and x=±1 so the inverse is exactly 0.5.
With a residual, a signed 1/256 addition must round back to ±1 before the
sum of squares. Sparse gradients at eps=1e-6 make the FP32 projection and
weight reduction independent of reduction order. A weight of 3/256 then
distinguishes OFFSET from rounding the normalized activation to BF16
before the weight product. Outputs, saved values, gradients, guard words
and read-only inputs are compared over their full buffers.
