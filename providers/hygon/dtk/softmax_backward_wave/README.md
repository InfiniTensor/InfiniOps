# Hygon ordered Softmax backward for 4096 columns

Opt in by including both packages in a DTK build with the existing
`reduction/softmax_backward` contract.

```sh
-DINFINIOPS_PLATFORM_PACKAGES="hygon/dtk/softmax_backward;hygon/dtk/softmax_backward_wave"
```

Use the same DTK CUDA root, HIP runtime and architecture as the base package.
The linked Hygon packages check runtime identity through Runtime.cmake.
The wave package uses no external DNN or Torch dependency. Keep the original
package as default. Resolve a preference for `hygon.dtk.softmax_backward_wave:`
plus the contract hash. A fixed request rejects unsupported calls. Retained
and cached preferences keep the default because a new address may not meet
the wave alignment requirement. Allow the variant only for a single immediate
invocation with the same bindings used to prepare it.

Keep preference records scoped to measured shapes. On gfx936 a practical
starting point for the lookup in a device-specific tuning table is 4096 or
more rows. Very short inputs (4 to 512 rows) can regress with a forced plan.
For a valid non-scalar binding `a` and the resolved preference `pref`:

```cpp
auto select = [&](const auto &) {
  const auto &p = a.output;
  return p.dtype() == DataType::kFloat32 && p.size(-1) == 4096 &&
                 p.numel() / 4096 >= 4096
             ? &pref
             : nullptr;
};
auto now = registry.try_prepare_preferred<Op>(ctx, a, {-1}, select, true);
if (now)
  now->run(ctx, a);
else
  registry.prepare_fixed<Op>(ctx, a, {-1}).run(ctx, a);
```

This example leaves default registration unchanged. The support predicate
checks correctness, including small inputs for explicit tests. It does not
choose a performance policy.

The specialization requires a current wave64 device supporting 1024 threads
per block and an owned explicit stream. All three bindings must be dense,
16-byte aligned FP32 with last axis width 4096, nonempty and at most UINT32_MAX
elements. The two inputs may alias each other. Output must be disjoint.
No external scratch, hidden allocation or graph capture. The 16 waves pass
256 FP32 partials via 1 KiB shared storage in the same order as the DTK
cached row. Zero probability does not suppress a nonfinite gradient.

Build tests/check.cc as C++17 with the repository root, DTK, installed
InfiniRT and InfiniOps includes. Link the two SDKs and DTK cudart. Run on an
isolated device mapped to logical 0. The check verifies opt-in selection,
default coexistence, pre-submit fallback, two nonblocking streams, cancellation,
nonfinite values, guards and live bindings against an independent FP32 reference.

## Optional online sampling

With the baseline and wave packages together on gfx936, configure
`-DINFINIOPS_HYGON_ONLINE_SOFTMAX_BACKWARD=ON` to allow the next CANDIDATE
sampler to compare eligible immediate calls. This option defaults to OFF.
The group uses the same `add_challenger` and `online::dispatch` entry as a
candidate leaf to retain the explicit policy ID. It does not select a forward
implementation. Pinned IDs and retained plans keep their original behavior.

Run the installed-SDK test in separate processes with `INFINIOPS_ONLINE=0`
and `--expect-offline`, then with `INFINIOPS_ONLINE=1` and `--expect-online`.
The second check requires RT event timing and capture queries. The test
separates the nine warmup and timing requests from the five later requests.
Only the latter can show winner reuse. Both retained and cached plans keep
their original bindings. The SDK compares only with the verified DTK
cached-row default, never an unknown default. The manual preference example
above is independent of online selection. Online eligibility has no model
or row-count filter.
