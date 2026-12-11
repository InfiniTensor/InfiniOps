# RMS expanded placement screen, protocol 1

Status: **specified, not executed**. This document fixes the expanded matrix
before the next candidate is measured. It does not change the original
benchmark, set a new acceptable regression margin, or grant release approval.
An implementation of this protocol must receive a separate source hash and
immutable run directory. Product r13 and all earlier evidence remain frozen.

## Purpose and interpretation

The r13 original natural-allocation screen reported approximately 5% slower
large CPU RMS execution. The subsequent old/new address crossover showed that
the approximately 1 microsecond difference follows the buffer placement in
both libraries. See `../../evidence/rms-large-causal-r1/README.md`.

Both observations remain in the report. Matching controlled placements isolate
the operator cost; natural allocation includes allocator-state and placement
effects that can also occur in applications. Controlled parity must not be
rewritten as a PASS for a slower natural-allocation observation.

Two classes of results must remain separate:

1. Protected legacy API: old versus candidate `Call`, prepared instance, fresh
   `Make`, initialization and destruction. These are compatibility/performance
   regression comparisons.
2. New strict API: candidate `functional`, prepared `Plan::run`, fresh prepare,
   initialization and destruction. Report their own costs and the diagnostic
   differences from candidate legacy. Strict execution performs additional
   public mathematical and live-binding validation; its ratio to old legacy is
   not itself evidence of an old production API regression. Its overhead must
   still be visible and assessed against the new API's intended use.

## Immutable reference lane

Run the existing screen unchanged, with exactly its original 10 alternating
pairs, inputs, phases, counts, warmups and statistical summarizer:

| Source | SHA256 |
|---|---|
| `tests/bench_lm_call.cc` | `6e78b3d7cac4a1c082d5f8ed70e820cc7a8151925a4663e70606edfb0b6a4371` |
| `tests/bench_rms_norm.cc` | `dcd58da347e2290ce6eb3576a8f4c563454500cf05b93dc21ff42c6ae4fe61b5` |
| `verification/tools/screen_rms_add_performance.py` | `f5bc55019b92ef67962057c1df6b27e18a7e7354a3bf502a7f19dd7202d94d00` |

This lane retains Add64 and both RMS shapes on CPU and on physical GPU 1 and
physical GPU 2 separately. Do not combine the GPUs into one statistic. Preserve
GPU batch host submission, batch completion and per-call synchronized
completion as distinct metrics. Original counts remain CPU 50,000 for 1x64 and
512 for 4x4096, warmup 200; GPU batch 4,000 and synchronized 1,000, warmup 200;
fresh preparation 256, warmup 16. Destruction remains outside preparation time.

## Expanded CPU lanes

Use the same two F32 fixtures, epsilon 0.25 and the original input and weight
values. Logical shapes and strides remain unchanged: the manipulated variable
is storage address placement, not tensor layout semantics or the RMS formula.

Keep all of the following; no unfavorable layout may be omitted:

| Lane | Definition |
|---|---|
| Natural address observation | Original natural allocations, with only address/offset records added outside timed regions. Run separately from the unchanged reference lane. |
| Eight standard placements | Independently 4096-aligned owners with byte offsets `[0,0,0]`, `[16,16,16]`, `[32,32,32]`, `[48,48,48]`, `[0,16,32]`, `[16,32,48]`, `[32,48,0]`, `[48,0,16]`. |
| Old actual page offsets | Both libraries use the observed old offsets below. |
| New actual page offsets | Both libraries use the observed r13 offsets below. |
| Old actual relative placement | One allocation preserves all old offsets and distances below; both libraries use it. |
| New actual relative placement | One allocation preserves all r13 offsets and distances below; both libraries use it. |

The order of entries within each triple is input, weight, output. Offsets and
distances are bytes, never element counts.

| Shape | Historical placement | Page offsets | Distances from input |
|---|---|---|---|
| 1x64 | old | `[352,1520,1792]` | `[0,2143376,2143648]` |
| 1x64 | r13 | `[3872,2512,2784]` | `[0,1809072,1809344]` |
| 4x4096 | old | `[1920,1936,3168]` | `[0,65552,111840]` |
| 4x4096 | r13 | `[2352,2368,2384]` | `[0,65552,81952]` |

These historical placements remain fixed even if a future artifact's natural
addresses change. Additional observed placements may be appended as a new
protocol version; they must not replace the historical cases or be chosen after
looking for favorable candidate timings.

For each controlled case run old legacy, candidate legacy and candidate strict
API. Measure `Call`/`functional`, prepared execution and fresh preparation with
retained instances; record preparation teardown separately. A fresh preparation
measurement is a new plan/instance each iteration, not a cache lookup.

Run both count modes and report them separately:

- Base: warmup 200; 1x64 50,000 iterations; 4x4096 512 iterations.
- Steady: warmup 1,000; 1x64 50,000 iterations; 4x4096 4,096 iterations.

Fresh preparation remains 256 retained plans after 16 warmups in both modes;
it is not renamed as an execution iteration count. Each retained plan must be
executed and checked after its timed preparation batch. Creation, execution
and destruction must not be silently merged into one metric.

The prior diagnostic's fixed layout order is preserved in its historical data.
The new runner must write its entire schedule before any candidate run. For the
expanded lanes use 10 pairs and 5 schedule/reverse-schedule blocks; seed the
layout permutation with the fixed integer `20261102`, pair `2k+1` reverses pair
`2k`, and both libraries see the same layout/path schedule within a pair. Freeze
the generated schedule itself, not only the random seed. Rotate the three API
binaries with the first 10 entries of `[L,C,M], [M,C,L], [C,M,L], [L,M,C],
[M,L,C], [C,L,M]` repeated, where L is old legacy, C candidate legacy and M
candidate modern. No result-dependent stopping or additional favorable samples.

## Correctness and measurement boundaries

- Use the same independent long-double oracle and original `1e-4 + 1e-4*abs`
  tolerance. Do not derive expected output from either library.
- Poison output before every independent measured path, outside the timer.
  Validate output and a consumed checksum afterward; a no-op must fail.
- Record actual data addresses, page and cache-line offsets and relative
  distances. Assert the controlled placement was achieved and allocations are
  nonoverlapping, large enough, and alive through execution.
- Preparation and warmup are separate from execution timers. Configuration,
  Tensor views and the prepared instance are built before a prepared hot loop.
  Modern functional preparation remains visible as part of that API's call.
- Keep API calls in installed DSOs. Do not replace public calls with an inlined
  standalone math loop or link private implementation headers into consumers.
- A fixture rejection, wrong result, missing measurement, wrong iteration
  count, ABI mismatch or wrong loaded library aborts the stage as FAILED.
  Preserve completed raw data and logs. Never label skipped/zero cases PASS.

## Resource and identity controls

- Reserve the host and relevant GPU exclusively; no compilation, model run,
  other profiler or benchmark in the timing window. CPU affinity 0 and OMP1;
  record affinity, CPU model, topology and kernel. Do not change device clocks
  to obtain a result.
- Record CPU ID and TSC auxiliary ID before/after each sample, thread CPU time,
  wall time, invariant TSC ticks, frequency observations, minor faults and
  involuntary switches. TSC ticks must not be called core cycles.
- Query all three buffers' NUMA placement after warmup and first write, not
  before output pages exist. Store unavailable/negative-error results honestly.
- Record GPU physical index and UUID, stream/device flags, processes, driver,
  CUDA version, temperature and clock observations. Map both binaries to the
  same physical GPU within each pair.
- Lock installed Ops/RT/CCL hashes, full SDK manifest, contract hash, source
  archive, benchmark/runner/schedule sources, compiler commands and binaries.
  Verify loaded libraries and recheck identities after measurement. Build-tree
  and installed DSO hashes are separate because installation can change RPATH.
- Each run uses fresh output paths and an exclusive report. Keep FAILED
  attempts, all stderr/stdout, raw JSON, all spikes and all environment records.

## Reporting and decision boundary

For every shape, placement, API path, count mode and physical device report
old/candidate absolute medians, all 10 paired ratios, paired-ratio median,
geometric-mean-ratio bootstrap interval and slower-pair count. Keep the current
deterministic 10,000-resample summarizer for comparability; explicitly label
that its interval describes the geometric mean, not the median. Do not trim
samples, combine placements into a passing average, or let a faster path
compensate for a slower protected path.

The runner emits `qualification: NOT_EVALUATED`. The old heuristic triage flag
is not an acceptance threshold. A confidence interval crossing 1 is uncertainty,
not proof of no regression. No new percentage regression allowance is introduced
by this document. A formal release claim additionally needs its predeclared
acceptance margin, sample-size/power and multiple-comparison policy; selecting
those after these measurements is not allowed.

Report natural and matched-placement outcomes side by side. A natural-only
slowdown that crosses over with placement is classified as placement-dependent,
with its deployment implications retained. It is neither discarded nor counted
as proof of a candidate-only arithmetic regression. Fresh-Make regressions and
new strict-API overhead remain separate findings requiring their own assessment.
