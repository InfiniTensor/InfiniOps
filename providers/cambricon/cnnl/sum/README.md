# Cambricon Sum on strided matrices

The package keeps its existing default provider. Build with
`-DINFINIOPS_CAMBRICON_STRIDED_REDUCE=ON` to register the explicit policy
`cambricon.cnnl.sum.strided`. The package verifies the qualified CNNL 2.2.14
header and DSO hashes at configure time and the version and ISA at run time.
Use the same libraries at execution. Only the BANG cases require cncc and
MLU590-M9D. No new operator or plugin-side dispatch is needed.

Use the existing Sum contract, one axis, matching dtypes, a contiguous output
and an explicit queue on the current device. For a matrix [N,M] or [1,N,M]
the last two strides must be [1,P]. The following cases accept either sign of
the axis index and both values of keepdim.

| Input | Axis within matrix | N | M | P | Execution |
| --- | --- | --- | --- | --- | --- |
| FP32 | last | 256 | 1024 or 1152 | 256 | CNNL Reduce |
| BF16 | first | 256, 330 or 577 | 1024 | N | CNNL Reduce |
| BF16 | first | 4096 | 4304 | 4096 | CNNL Reduce |
| BF16 | first | 4096 | 1024 or 1152 | 4096, 4097 or 4160 | tiled BANG |

The two-dimensional packed 4096 by 1152 case stays with the existing default
BANG kernel. Ask `can_prepare` before requesting the explicit policy and use
the normal default on a miss. Never retry after submission. Synchronize
before moving a retained plan and its caller-owned scratch to another queue.

CNNL may materialize a full packed matrix inside Reduce. Size scratch with
the prepared plan. The tiled kernel uses zero workspace. Its DMA reads only
logical elements, advancing by P between physical rows. The FP32 grouping
matches the qualified dense axis-0 reduction. Widths 2048 and 4304 produced
bit differences with this grouping and must keep their CNNL reduction.

## Focused verification

Build `tests/consumer.cc` in C++17 against the installed Ops, RT and CNRT,
including `tests/devices/cambricon_common` from the source root. For an
additional trace build, add `tests/trace.cc`, `-DSUM_TRACE -Wl,-E -ldl -lcnnl`.
The trace executable forwards real calls and validates queue and buffer
identities. Keep tracing out of measurements. Set
`INFINIOPS_TEST_CAMBRICON_PCI` to the approved PCI address and
`INFINIOPS_TEST_CAMBRICON_UUID` to the 32 lowercase hexadecimal UUID digits.
The consumer requires one visible device. It tests the explicit and default
policies on the same buffers with guarded rebindings, two ordered queues,
changed metadata, workspace rejection, special values and cancellation.
