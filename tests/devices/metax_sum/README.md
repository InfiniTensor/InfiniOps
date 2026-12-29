# MetaX Sum device test

Use an installed MACA InfiniOps SDK and an idle C500. The consumer exercises
the public Sum contract on a non-default stream. It checks BF16 and FP32,
positive and negative axis spellings, both keepdim values, a pitched input,
adjacent reduction widths and inner sizes, and a guard element after the
output. A cancellation fixture distinguishes FP32 accumulation from a BF16
round after the first pair. Dense width-three inputs with 128 trailing
elements must require no workspace. The same requirement applies to
dense [4, 2, inner] pairs when inner is a nonzero multiple of 256. The
consumer verifies [1, 4, 2, T, 256] with both axis signs, a unit T, and
six T values recorded in a grouped-query attention backward pass. Both libraries are checked for the
FP16 fallback and the 256/257 strided line support boundary.

The candidate also runs a [3, 16, 8] reduction, checking BF16 rounding and
NaN propagation on a tail smaller than one block. It rebinds both addresses
and the stream. Producer and consumer copies depend on explicit events.
A host callback holds the producer until submission returns, with a
three-second timeout to catch accidental synchronization. The prepared
plan rejects another context on the same device and a foreign stream.

```sh
cmake -S tests/devices/metax_sum -B build/metax_sum \
  -DCMAKE_CXX_COMPILER=/opt/maca/mxgpu_llvm/bin/mxcc \
  -DInfiniRT_METAX_ROOT=/opt/maca \
  -DCMAKE_PREFIX_PATH="$INFINI_OPS_SDK;$INFINI_RT_ROOT"
cmake --build build/metax_sum
ctest --test-dir build/metax_sum --output-on-failure -V
```

The test runs on device zero. Pass a different ordinal directly to
`build/metax_sum/metax_sum` to select a different device. For comparisons
with a previously installed library, pass `--baseline` after the ordinal
to allow nonzero workspace and skip the asynchronous candidate checks.
The reported time is the median of five
stream-synchronized batches of five prepared calls, in milliseconds per
call. It excludes plan creation, allocation and host transfers.

The FP32 last-axis cases target a MetaX C500 with MACA runtime 3050 and
mcDNN 1101. They check offset pointers, both output guards, negative axes,
signed zero, competing NaN payloads and cancellation across the 512-column
fold and the subsequent halving tree. Widths 256, 1152, 2560 and 4096
with 256 through 32768 dense rows require zero workspace on this stack.
Use the same pinned stack for the mcDNN comparison with `--baseline`.

## Ordered column regression

The BF16 column tests target C500 with runtime 3050 and mcDNN 1101.
They reduce [4096, 1152] and [4096, 4304] on axis zero, checking
cancellation order, NaN encoding, signed zero, offset bindings, output
guards and zero workspace. Widths 1151 and 4305 exercise the fallback.

For [1, 331, 4096] the consumer reuses a single FP32 plan across two
streams and five bindings. It switches between aligned and offset storage,
checks exact and partial overlap rejection, compares all input bytes and
output guards, and checks cancellation against a scalar 512-column fold.
Pairs of distinct NaNs exercise second-operand priority at each tree level.

## Packed transposed FP32 rows

On the same pinned C500 stack, axis 2 of [1, 256, W] with strides
[*, 1, 256] is accepted for W equal to 1152 or 4096. The singleton
stride does not affect addressing. The test checks the dense 512-column
tree bit for bit across stream and pointer changes, both axis signs and
keepdim settings. It checks overlapping storage, sentinels, input bytes,
NaN priority, cancellation and zero workspace. Neighboring long widths,
row counts, padded pitch, FP16 and BF16 must remain unsupported.

For BF16 [4096, K] the same C500 stack supports axis 0 of the packed
transpose with strides [1, 4096] for K equal to 1152 or 4304, matching
the two dense column tests. Both orientations use the 512-partial FP32
tree and one BF16 store. The packed tests repeat the cancellation and
NaN fixtures with a new input on a second stream. Padded strides, other
dtypes, neighboring row counts and neighboring column counts are rejected.

## Dense four-way Sum

On the same pinned C500 stack the consumer explicitly selects
`metax.maca.sum.four` for contiguous BF16 and FP32 reductions over a
four-element interior axis with at least 128 trailing elements. It checks
the FP32 fold at distances two and one, a single BF16 rounding, partial
tiles, both axis signs, both keepdim values, storage and stream rebinding,
overlap rejection, foreign contexts, asynchronous execution and guards.
FP16, strided views, adjacent widths and shorter rows keep the default.

The provider is a challenger for immediate calls. A prepared plan keeps
its binding. With `INFINIOPS_ENABLE_TUNING=ON`, the same ID is eligible
for measured deployment decisions, keyed separately for each lifetime.
The default remains available when no decision matches.

## Packed BF16 columns

The explicit `metax.maca.sum.packed_columns` provider accepts transposed
BF16 matrices with 577 or 1025 rows, 1024 or 4096 columns and strides [1, rows].
It stages a bit-preserving row-major copy before the ordinary mcDNN Sum
on axis 0. The C500 stack must match runtime 3050 and mcDNN 1101, with an
explicit owned stream. Scratch holds the copy and the dense plan's workspace.
Use disjoint, float-aligned workspace.

The default build extends otherwise rejected bindings on the qualified
stack. A pinned original provider still rejects these views. To test
explicit selection alone, configure **both** the SDK and this consumer
with `-DINFINIOPS_METAX_SUM_PACKED_COLUMNS=OFF`. Existing CMake caches
retain their value. Set it to ON explicitly when upgrading a cached build.
Run both configurations with online selection and deployment profiles off.
The test checks the output bits against a dense reduction, a final partial
tile, workspace guards and overlap, stream and storage rebinding, invalid
geometries and both axis spellings. The dense four-way challenger and its
selection rules are independent of the extension.

## Dense BF16 column tree qualification

The experimental build option `INFINIOPS_METAX_DENSE_COLUMN_TREE` defaults
to OFF. It permits the existing dense Sum dispatcher to select ColumnPlan
on the pinned library and device for contiguous BF16 matrices with 576
through 1025 rows, 1024 or 4096 columns and reduction axis zero. No
explicit variant ID is required. Other bindings keep their previous path.
The kernel consumes four columns per wave and rounds once after the
512-slot FP32 reduction. It has no workspace and launches on the caller
stream. This option is independent of packed-column registration.

Build the same consumer against the reference and experimental SDKs. Run
`--dense-tail-reference` on the frozen SDK, then `--packed-columns`
and `--dense-tail` on the experimental SDK. Both dense runs compare all
900 admitted shapes to a finite host tree using exact BF16 bits, offsets,
guards, signed zero, a cancellation probe and a tie. They alternate axis
spellings, output rank and stream. The experimental run also checks zero
workspace and uses an independent producer gate for three heights per
width. The packed regression covers exceptional values against the original
staged reduction. Reject on any difference, gate timeout or runtime error.
The independent device and bridge tests must precede any training trial.

Run `metax_sum 0 --dense-edges` with the experimental SDK on its qualified
stack. The additional 18 cases use a rank-three mcDNN control with the
same collapsed descriptors. Each rebinds the prepared plan on another
stream with shifted input and output. Both row boundaries, neighboring
widths, competing NaN payloads, infinities and output guards are checked
by storage bits. Out-of-range cases must retain the control workspace.

## Explicit FP32 width 128

Run `metax_sum 0 --last128` inside the single-device test controller.
Only `Policy{"metax.maca.sum.last128"}` selects this candidate. The
default, fixed and cached controls keep the same mcDNN provider.
Use C500 wave64, runtime 3050 and mcDNN 1101. The candidate requires
a non-null stream in the preparing context, a contiguous FP32 input
with 256 through 32768 rows, and a single final axis of length 128.
It reuses the dense FP32 wave reduction with zero workspace, starting
each partial at positive zero, combining columns 64 apart, then merging
at distances 32, 16, 8, 4, 2 and 1.

The consumer compares all output words against mcDNN, including signed
zeros, subnormals, NaNs and cancellation. It rebinds two offsets and
streams and checks guards, endpoint sizes, invalid streams, overlap
and a head-major view with a unit last stride. That view is intentionally
left to the ordinary sequential strided implementation.
