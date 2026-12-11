# Optional MetaX per-channel INT8 providers

`PerChannelQuantI8` launches the verified per-row reduction and rounding code with MACA.
`I8Gemm` uses native mcBLAS signed INT8 multiplication with INT32 accumulation. The epilogue
uses the verified scale, bias and output-cast ordering. The package imports only the pinned
device bodies and registers both typed and compatibility routes. The MACA runtime and BLAS
libraries are private dependencies of the selected recipe.

Add this directory to `INFINIOPS_PACKAGE_PATHS` in the MACA LM compatibility recipe. Set
`METAX_LINKED_SDK_ROOT` to the matching vendor SDK and `METAX_I8_NATIVE_ROOT` if the pinned
source tree is outside the checkout. `I8Gemm` requires aligned caller workspace and limits
its operand layout to the qualified row-major and column-major views. Graph qualification
is tracked separately from eager conformance.

The C500 checks reuse [quantization inputs](../../suites/quantization/per_channel_quant_i8.json)
and [scaled GEMM inputs](../../suites/quantization/i8_gemm.json). The
[device results](../../verification/evidence/contract-progress-20261117/metax-i8-source-package-20261122.json)
record the tested precision and layout coverage. Use the [shared MACA consumer](../../verification/metax_routed_ops)
to reproduce these cases.
