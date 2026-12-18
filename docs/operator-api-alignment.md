# Operator API Alignment

Encoder additions use the following targets: `OnnxGather` follows
[ONNX Gather-13](https://onnx.ai/onnx/operators/onnx__Gather.html#gather-13),
with an explicit axis and trailing caller-provided output as C++ adaptations.
It preserves the complete indices shape, including scalar and negative indices;
the existing PyTorch-aligned `Gather` is unchanged. ATen `Cast` fills in integer
and boolean conversions through the existing Cast interface, with same-shaped
inputs and outputs. Generated `NativeLayerNorm` is ATen-schema aligned and
preserves all three results (output, mean, reciprocal standard deviation).
The new hand-written ATen providers occupy slot 8 on CPU and NVIDIA. Existing
Cast defaults remain unchanged; select slot 8 explicitly for encoder integer
and boolean conversions. Overlapping external storage and output layouts are
rejected conservatively, including interleaved views with overlapping spans.

This guide defines how InfiniOps operator APIs should be compared with and
aligned to established open-source frameworks. It applies when adding a new
operator and when auditing an existing operator under `src/base/`.

## Select the Alignment Target

Choose one named upstream interface before designing or reviewing the
InfiniOps API. Do not combine convenient pieces from unrelated layers into a
new signature.

Use the following order:

1. Use the PyTorch public Python API when the same operation exists there.
2. For serving-specific operations not exposed by PyTorch, use a public vLLM
   Python wrapper, then a public SGLang Python wrapper.
3. For general graph operations with no suitable framework API, use the ONNX
   operator schema. `Gemm` is an example of a valid ONNX-aligned operator.
4. For library-specific operations, use the library's public wrapper, such as
   FlashAttention, before using its private C++ or CUDA entry point.
5. Use a CUDA or vendor API only when no higher-level stable interface exists.
6. If no stable public target exists, classify the operator as custom instead
   of claiming alignment.

The selected layer matters. A C++ registration schema can confirm types and
dispatch behavior, but it does not replace an existing public Python API. This
rule applies to PyTorch, vLLM, and SGLang alike.

For PyTorch:

- compare against `torch.*`, `torch.nn.functional.*`, or the documented
  Tensor method first
- use the ATen schema to confirm types or implement an ATen backend
- do not use an ATen-only argument order to override the public Python order

Generated or explicitly internal PyTorch-derived operators may target an ATen
schema directly. Label them as ATen-schema aligned, not Python-API aligned.

For example, the public
[`torch.nn.functional.embedding`](https://github.com/pytorch/pytorch/blob/a57db29aa6d98118fdd27a7d509ab3525a750669/torch/nn/functional.py#L2509)
interface starts with `input, weight`. An ATen schema that names or orders
those tensors differently is not sufficient evidence for reversing these two
leading public parameters.

When upstream frameworks expose different contracts, choose the framework that
owns the operation or is already used by its consumers. State that choice in
the pull request instead of describing the operator as aligned with every
framework.

## What Counts as Aligned

An operator is interface-aligned when at least one canonical InfiniOps overload
has all of the following properties:

- Its name identifies the same operation as the selected target.
- Every material upstream input and attribute is representable.
- Parameters preserve upstream order within the InfiniOps input, attribute,
  and output groups.
- C++ types preserve distinctions between tensors, scalars, optional values,
  sequences, and framework objects.
- Every value in the upstream maximal return contract is representable.
- Every difference is an accepted C++ adaptation below and is documented.

Use these review classifications:

| Classification | Meaning |
| --- | --- |
| Aligned | The canonical overload matches the selected target, with no differences. |
| Aligned with C++ adaptation | Only accepted InfiniOps adaptations are present. |
| Convenience gap | The canonical contract is complete, but a default, omission, scalar, or reduced-return path is absent. |
| Needs remediation | The name differs, a material parameter is absent or incorrectly ordered, its type changes the contract, or a maximal result is missing. |
| Custom | No stable public upstream target was found. |

A finding may additionally be marked as deferred to record scheduling. Deferred
is not an alignment classification: retain the underlying `Convenience gap` or
`Needs remediation` status and record why work was postponed.

A parameter rename alone is normally not a material C++ interface difference,
but new code should still use the selected upstream name. A rename becomes
material when it obscures a different role or semantic meaning.

## Accepted InfiniOps C++ Adaptations

InfiniOps is a C++ operator library with caller-provided output tensors. Exact
Python syntax is therefore not always the correct C++ shape.

### Parameter grouping

Follow `CONTRIBUTING.md`:

1. tensor and framework-object inputs
2. attributes
3. output tensors

Preserve upstream relative order within each group. Optional tensor inputs are
still inputs and must not be moved behind scalar attributes. Mutable outputs
must be at the end even when a lower-level registration places them first.

For example, a vLLM operation with output buffers before its logical input can
be represented with the same inputs and attributes followed by the outputs.
Identify this as the repository ordering rule, not an exact positional match.

### Explicit output tensors

An upstream returned tensor may be represented as a trailing writable `Tensor`.
A returned tuple may be represented as multiple trailing output tensors in the
same order.

This does not permit dropping a return value or changing an always-present
result to an unrelated optional input.

### Explicit attributes

C++ callers may be required to pass an attribute that has a Python default. The
canonical interface remains aligned when the parameter exists with the same
role and type. Missing omission paths are convenience gaps and can later be
added with a delegating overload or `std::optional`.

Keyword-only markers and Python `None` defaults do not need literal C++ syntax.
Use `std::optional` where optionality is part of the canonical contract.

### C++ type mapping

Use the narrowest existing InfiniOps or standard C++ type that preserves the
upstream distinction:

| Upstream role | Preferred C++ representation |
| --- | --- |
| Tensor | `Tensor` |
| Optional tensor | `std::optional<Tensor>` |
| Boolean, integer, or floating attribute | `bool`, `int64_t`, or `double` as appropriate |
| Shape or integer sequence | `std::vector<int64_t>` or an existing shape type |
| Optional scalar or sequence | `std::optional<T>` |
| Data type | `DataType` or `std::optional<DataType>` |
| Writable result | trailing `Tensor` or `std::optional<Tensor>` |

Do not erase a Tensor/scalar distinction merely to reduce overload count. Do
not introduce a new framework-object class, such as a generator or storage
wrapper, until its ownership and cross-backend contract are understood.

Writable optional outputs use `std::optional<Tensor>`, not
`std::optional<const Tensor>`.

## Names and Custom Operators

Operator names are part of the public interface and matter more than C++
parameter spelling. Use the selected upstream operation name, converted only
to repository file and class naming conventions.

Material naming questions include `fused_add_rms_norm` versus
`add_rms_norm`, and a standard `relu` versus an InfiniLM-specific ReLU
contract. Do not rename an operation solely because a private kernel or ATen
symbol uses a different name.

An operation that exists only for InfiniLM compatibility and has no stable
target should retain an `Infinilm` suffix until a canonical replacement
exists. Do not move such operations into `internal` merely to remove the
suffix. `internal` naming and namespaces are reserved for PyTorch-derived
internal operators.

Migrate these compatibility operators gradually: add a canonical operator
aligned with an open-source target, move callers to it, explicitly deprecate
the `Infinilm` API, and remove it only in a later breaking change.

## Overload Design

Prefer one canonical overload. Add another only when it represents:

- a distinct public upstream contract, such as Tensor and scalar forms
- a necessary optional framework object that the canonical overload cannot
  express
- a compatibility path for an existing InfiniOps interface
- a small delegating convenience path with demonstrated value

Do not add every permutation of defaults, Tensor/scalar combinations, or
argument order. Upstream internal ATen overloads do not all need InfiniOps
counterparts.

When a new canonical overload replaces an existing interface:

1. keep the previous overload temporarily
2. mark it with `[[deprecated("...")]]` when supported
3. state the replacement and intended removal in the diagnostic
4. retain coverage for both canonical and deprecated paths
5. remove the old path later in a separately reviewed breaking change

A source comment alone is not a sufficient deprecation signal.

If a derived implementation overrides only one overload, use
`using Foo::operator();` where needed so inherited overloads remain visible.

Adding an operator to `scripts/torch_ops.yaml` is not an alignment requirement.
Do so only when the generated ATen backend is needed and the selected schema
maps correctly. See [Adding ATen-backed operators](aten-operators.md).

## Return Contracts

Review results independently from input parameters.

### Fixed multiple results

If the target always returns multiple values, the canonical InfiniOps interface
must expose every value as a trailing output. A `*_with_indices` pooling
operation with a fixed `(output, indices)` result must accept both outputs.

### Conditional auxiliary results

If an attribute enables auxiliary results, the overload containing that
attribute must provide corresponding optional output buffers. Keep a simpler
out-only overload when it represents the normal path; do not add optional
auxiliary outputs to every basic overload.

Optional outputs should be present exactly when the controlling return flag
requests them. This applies to interfaces such as FlashAttention's LSE or
attention-probability results.

### Reduced-return convenience paths

When an InfiniOps interface already exposes the maximal result set, the absence
of a convenience path returning fewer values is a convenience gap, not a
missing maximal return contract. Track it separately and do not expand the API
unless callers need it.

When applying these rules, record the selected upstream interface and any
intentional C++ adaptations in the pull request. Follow `CONTRIBUTING.md` for
compatibility, testing, and validation requirements.

## Clover diffusion state operators

The `Clover*` operators use the released Clover model equations, with packed
request/state-pool arguments for inference; the causal GDN recurrence is the
packed form of `RecurrentGatedDeltaRule`. Each contract is documented in the
operator's base header, and the source provenance of the preview kernels in
`THIRD_PARTY.txt`.

## DeepSeek V4 model providers

The checkpoint-specific fusions listed in _MODEL_PROVIDERS are private
implementation details. They are not new public framework APIs. The default
C++ umbrella header and legacy C binding omit them. The model and operator
tests can access internal dispatch through INFINI_INTERNAL_V4 and the
private Python test namespace _deepseek_v4 respectively. Do not use those
interfaces in third-party callers.

For example, the two packed expert permutation kernels differ in index
mapping, scaling and output count. Neither is a substitute for a framework
MoE permutation function. Promotion to the public API requires a versioned
upstream wrapper, matching names, all parameters including defaults, and
all result and alias paths, with differential tests. Existing provider
ports continue to use the original public operator contract.

### FlashAttention backend coverage

The Mars backend reuses two existing contracts from FlashAttention v2.8.3.
The public declarations in src/base/flash_attn_varlen_func.h and
src/base/flash_attn_with_kvcache.h stay unchanged. InfiniOps places tensor
arguments first, passes attributes explicitly and writes caller-owned outputs.

* [flash_attn_varlen_func](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/flash_attn/flash_attn_interface.py#L1320-L1337)
  accepts Q/K/V, cumulative and maximum sequence lengths, dropout, scaling,
  causal and window options, softcap, ALiBi, determinism, attention probability
  output and a block table. The Mars path requires paged, equal-shaped K/V,
  without ALiBi or auxiliary probability, LSE or mask output.
* [flash_attn_with_kvcache](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/flash_attn/flash_attn_interface.py#L1410-L1430)
  supports optional KV updates, rotary embeddings, lengths, batch remapping,
  left padding, block tables, scale, causal and window options, softcap,
  rotary ordering, ALiBi, split count and optional LSE output. The Mars path
  reads a paged cache using tensor lengths. It excludes cache updates, rotary
  embedding, remapping, left padding, ALiBi, nonzero softcap, multiple splits
  and LSE output.

Sparse attention with explicit indices and attention sinks is a separate
operation. Do not route it through either dense contract by dropping arguments.

### Canonical V4 calls

* [SGLang v0.5.18 mhc_post](https://github.com/sgl-project/sglang/blob/v0.5.18/python/sglang/kernels/ops/layernorm/mhc.py#L962-L967)
  maps to MhcPost. The four required tensors x, residual, post_layer_mix
  and comb_res_mix keep their order. Supply one separate writable output
  with the shape and dtype of residual. For each token and output stream j,
  scale x by the post coefficient j and add the sum of residual streams i
  weighted by comb_res_mix[i,j]. The current providers require four streams.
* [FlashMLA 98cea922 flash_mla_sparse_fwd](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/flash_mla/flash_mla_interface.py#L170-L199)
  maps to FlashMlaSparseFwd. Supply q, kv, indices, attn_sink and topk_length
  before sm_scale and d_v. The two optional inputs default to absence
  (pass std::nullopt or None explicitly), so there is no attention sink or
  truncation of the sparse index list. Supply the upstream default 512 for
  d_v explicitly. Pass three disjoint result buffers in order: output of
  shape [queries, heads, d_v] in the query dtype, then max_logits and
  natural log-sum-exp of shape [queries, heads] in FP32. The sink affects
  only output. The Cambricon provider requires one KV head, query dimension
  512 or 576, reciprocal square-root scaling, head count divisible by eight
  and index width divisible by 32. It accepts BF16 and FP16.

## Hyper-connection post mix

The public `mhc_post` target is
[vLLM 0.30.0 MHCPostOp](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/model_executor/layers/mhc.py).
Its four inputs are `x, residual, post_layer_mix, comb_res_mix` in that order.
InfiniOps exposes `infini.ops.mhc_post` and `infini::ops::MhcPost` with one
additional trailing, disjoint output tensor of the residual shape and dtype.
No inputs are mutated. For four streams the result for stream j is the sum
of x scaled by post[j] and the residuals weighted by comb[i,j] over i.
The Hygon and Iluvatar implementations require contiguous BF16 activations
[T,D] and residuals [T,4,D], FP32 combination weights [T,4,4], and FP32 post
weights [T,4,1] or the equivalent compact [T,4]. The Hygon kernel retains
round-toward-zero output conversion. See tests/test_mhc_post_moore.py.

The runner-only providers in `_MODEL_PROVIDERS` use an opt-in C++ surface
and a private test module. A suffix such as `_infinilm` does not establish
a framework contract. In particular, fused C4 cache update and selection,
compressed-cache transactions, packed expert preparation and scheduling
have additional state or layout requirements. The Ascend quantized indexer
uses two quantization modes and a paged BSND key layout. Its ACLNN entry
points keep their vendor names. The vLLM-Ascend 0.30.0.post2 packaged
indexer exposes four results and different optional inputs, so these
providers must not be registered as that public operation.
