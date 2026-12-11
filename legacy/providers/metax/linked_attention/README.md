# MetaX linked FlashAttention

The package preserves legacy implementation index 16 and selects the typed
MetaX FlashAttention providers from `providers/metax/maca`. Existing recipes can
keep `examples/platform_metax_linked_attention` in their package paths.
It also maps the published Argmax contract to the fixed ATen operation and
legacy slot 8. Both public surfaces use the same Registry. The legacy package imports the
two fixed vendor launchers and their private ATen helpers from hash-verified
InfiniOps source. The SDK supplies the public types, stream and object protocol.

Use the ABI 1 InfiniRT prefix with an InfiniOps Linux build configured with
`INFINIOPS_ENABLE_LM_COMPAT=ON`. Pass this directory in
`INFINIOPS_PACKAGE_PATHS`; it can be combined with the MetaX native package.
Set the following cache variables in the MetaX build recipe.

| Variable | Input |
| --- | --- |
| `META_LINKED_FIXED_SOURCE` | Extracted source for the fixed InfiniOps commit |
| `META_LINKED_STACK_LOCK` | The fixed stack lock |
| `METAX_LINKED_TORCH_ROOT` | Vendor Torch 2.6.0+metax3.5.3.9 package directory |
| `METAX_LINKED_BRIDGE_ROOT` | Qualified cu-bridge prefix with headers and libraries |
| `METAX_LINKED_SDK_ROOT` | MACA SDK, usually `/opt/maca` |
| `METAX_LINKED_FLASH_ATTENTION_LIBRARY` | Qualified 3.3.0.2 extension ELF |

For a typed SDK, select `metax/maca/linked_kv_attention`,
`metax/maca/linked_varlen_attention`, or both with
`INFINIOPS_PLATFORM_PACKAGES` and disable `INFINIOPS_ENABLE_LEGACY`.
These packages use the same MACA/bridge/Torch/extension inputs and need no
legacy source or stack lock. The private supports checks enforce the fixed
MetaX 256-token page alignment. The Plans consume live pointers on the
caller's MACA stream through the vendor Torch guard.
[Package layout checks](../../../../verification/evidence/contract-progress-20261117/metax-linked-legacy-layout-20261126.json)
· [Installed SDK compatibility queries](../../../../verification/evidence/contract-progress-20261117/metax-linked-legacy-layout-installed-sdk-20261126.json)
· [Fresh InfiniLM wheel and C500 comparison](../../../../verification/evidence/contract-progress-20261117/metax-linked-legacy-layout-lm-rebuild-20261126.json)

The Torch-facing translation units use the GNU host compiler when the main
recipe selects mxcc. The vendor headers, ABI, GNU host flags and dynamic
libraries stay local to the package. Provision the vendor Torch, FlashAttention
and cu-bridge runtime paths in the consumer environment. The qualified extension
is referenced by its basename in the output SDK.

With the pinned extension and `libmcFlashAttn.so`, a standalone load can
resolve both libraries' default-visibility tuning table references to the
same object. Both libraries then register a destructor for that object.
The tested vendor Torch-first import binds the two definitions independently
and exits cleanly. Use the native-only recipe for standalone programs that
use native operators. The linked recipe's validated host is the pinned
vendor Torch process.
[Loader evidence](../../../../verification/evidence/contract-progress-20261117/metax-linked-flash-tuning-table-symbol-preemption-20261122.json)

The linked implementation reports zero external workspace and
`capture_safe=false`. The typed varlen provider accepts the inference route
without LSE. The fixed linked implementation couples LSE to its legacy
training-mask output. The legacy entry points retain their original metadata
queries.

Build the shared consumer in
[`verification/metax_linked_attention`](../../../../verification/metax_linked_attention)
against each installed SDK in a separate CMake build. Enable `TEST_TYPED_API`
and pass `--typed` to `compare.py` for the new SDK. The same C500 inputs cover
both layouts, both precisions, legacy Call/Make/default dispatch and typed eager
and prepared execution. For a typed-only SDK, use `TEST_TYPED_ONLY` and
`--typed-only`.

The C500 manual capture fixture runs native Add, linked Varlen Attention,
and native Add on one MACA stream. The legacy slot and typed Plan produced
the same device graph and two replay results. The published capture policy
remains `capture_safe=false` for automatic InfiniLM graph selection.
[Mixed Graph evidence](../../../../verification/evidence/contract-progress-20261117/metax-maca-linked-strict-lm-20261126.json)

Use `METAX_LEGACY_CPU_ARGMAX=ON` for the fixed CPU/MetaX SDK recipe with
CPU ATen Argmax slot 8. The generated adapter preserves automatic selection
for the old interface. The modern CPU Plan calls the same ATen operation.
Run the shared Argmax consumer with `--cpu` for automatic Call, Make and
explicit slot 8. Add `--legacy-only` when using the original installed SDK.

Set `METAX_LEGACY_ATEN_ALTERNATES=ON` to include the
[MetaX ATen compatibility package](../aten_alternates). It preserves Add
slot 1, GEMM slot 2, and RotaryEmbedding slot 1 on CPU and MetaX. The linked
Attention recipe continues to accept the original option. The same ATen
package can also be selected independently.

The legacy routes retain their original execution behavior. Typed MetaX
plans bind the caller's stream. The consumer covers FP16, BF16, and FP32
for all three operations and FP64 for GEMM.
Build the shared consumer with `TEST_ATEN_ALTERNATES=ON` and run
`compare_aten_alternates.py`. Pass `--typed` for the new SDK and `--gpu` for the
C500; without `--gpu` the probe runs on CPU.
