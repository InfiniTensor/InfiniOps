# FP32 Conv2d device regression

Build against an installed SDK containing `cambricon/cnnl/conv2d`.
Use a single isolated Cambricon device and set
`INFINIOPS_TEST_CAMBRICON_PCI` to its physical PCI address.

```sh
cmake -S tests/devices/cambricon_conv2d -B build/test-cnnl-conv2d \
  -DCMAKE_PREFIX_PATH="$INFINI_RT_ROOT;$INFINI_OPS_SDK"
cmake --build build/test-cnnl-conv2d
build/test-cnnl-conv2d/cambricon_conv2d
```

The test requires bitwise equality with the same unbiased CNNL DIRECT
convolution followed by a host FP32 addition. It covers channel bias
broadcast, rebinding bias and output on a second queue, guards, the
strided-bias rejection and output aliasing.

When the independent `cambricon/cnnl/convolution_backward` package is also
installed, configure with `-DINFINIOPS_TEST_CONVOLUTION_BACKWARD=ON` and
run `build/test-cnnl-conv2d/cambricon_conv2d_backward`. This second test
explicitly selects the backward provider and checks all seven nonempty
gradient-output masks without constructing a forward plan.
