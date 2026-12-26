# Staged BF16 gated activation on DTK

The package publishes both existing gated activation contracts. Keep the
ordinary configuration to construct the dense factor table in the caller's
workspace. On gfx936 an explicit build input can instead embed immutable
factors. This removes the table-building launch and the workspace lease in
each direction. Strided, small and misaligned inputs retain direct arithmetic.
No provider selection or model-specific policy changes.

To generate the optional input on a qualified single-device DTK host (tested
with dcc 25.10.0-0), run the following from this directory with an existing
scratch directory and the DTK CUDA compatibility runtime on the library path.

```sh
"$HYGON_DTK_CUDA_ROOT/bin/nvcc" -std=c++17 -O3 -DNDEBUG -arch=gfx936 -x cu \
    export_factors.cu -o "$scratch/export_factors"
"$scratch/export_factors" > "$scratch/gate_table.inc"
```

Pass `-DINFINIOPS_HYGON_GATE_TABLE="$scratch/gate_table.inc"` to the SDK
configuration that explicitly selects `hygon/dtk/gated_activation`. The
configure step stages the file and checks the published SHA-256 before
inclusion. It needs no device. A byte mismatch is a configuration error.
Use the ordinary configuration for other toolchains or when requalification
is required. Never update the digest without comparing the staged forward
and both gradients against the native providers, including non-finite and
subnormal BF16 inputs. Rebuild the framework bridge against the chosen SDK.

The generator evaluates exactly the same FP32 factors as the dynamic
builder, preserving the two different SiLU reciprocals. The hot kernel
computes the BF16 activation and intermediate gradient rounding at run time.
No tensor address or stream state is cached in the table.
