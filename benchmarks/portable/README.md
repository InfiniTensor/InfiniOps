# Single-device checks against an installed SDK

Use the same source revision, InfiniRT, release flags and backend libraries as
the SDK being measured. For each platform, set `target` to its canonical name.
Choose an idle card immediately before each run. The commands do not reserve it.
Each process owns the current device and uses one nondefault stream.

```bash
cmake -S ops-src/benchmarks/portable -B check -DDEVICE="$target" \
  -DCMAKE_PREFIX_PATH="$PWD/rt;$PWD/sdk-ops" -DCMAKE_BUILD_TYPE=Release
cmake --build check --parallel 3
sha256sum rt/lib/libinfinirt.so sdk-ops/lib/libinfiniops.so check/{measure,validate}
check/validate --device "$target" --list-providers > inventory.jsonl
check/validate --device "$target" --native-only --check-contracts
check/validate --device "$target" --native-only --device-index "$device_index" --dtype-coverage --keep-going \
  > cases.log 2> errors.log
check/measure "$device_index" --native-only > samples.tsv
```

The runner reports actual explicit providers and labels default invocations.
A case outside an explicit implementation's support is recorded separately.
An unexpected failure on the fixed default, including a domain rejection,
fails the run. `--keep-going` records the error and continues after successful
synchronization. The exit code remains nonzero. Count invocations separately
from distinct cases and contracts. The post-build fingerprint names the expected
SDK. Also check actual runtime search paths and library hashes.

The benchmark prepares a plan and workspace outside the timed window. FP32
inputs are deterministic binary fractions. For each provider and shape it checks
every output element against a CPU reference before and after timing. The
absolute error bound is 2e-6 + 2e-5 times the reference magnitude. A rejected
shape has no latency. Keep the full TSV rows including unsupported entries.

A passing row contains operator, shape, provider ID, status, maximum absolute
error, median, nearest-rank P95 and 21 raw samples in microseconds per call.
After 10 warmups, each sample measures 50 plan executions and a stream sync
using a monotonic host clock. P95 describes batch means. These timings exclude
plan preparation, allocation, copies and reference computation. Compare builds
in ABBA order and retain the per-process medians to expose run-to-run noise.

Use `python3 compare.py before.log after.log` with the two unfiltered
`--dtype-coverage --keep-going` logs. This regression check requires the same
device/index, every previously passing invocation (including the original case
hash), no new default-domain rejections, and no other errors. The historical
coverage gaps are counted in the output. Retain the independent exit status
from each validation process, even when the comparison succeeds.

## Native coverage and timing

Build the SDK with `INFINIOPS_ENABLE_PORTABLE=OFF`. The runner rejects
registered host diagnostic providers under `--native-only`. The independent
`--check-contracts` mode uses isolated metadata bindings across the entire
catalog without invoking kernels. Its counts are separate from device coverage.

Use `--profile-native` on the device validation command to get seven
`synchronized_call_us` samples for each passing named invocation. The first
checked invocation warms up the operation. Every sample gets a fresh fixture,
a new plan and a separate result and guard check. Only the prepared call and
stream completion are timed. Work performed inside the call, including scratch
allocation and internal transfers, contributes to the measurement. Synchronization
overhead dominates many small cases. Retain `measure` for steady-state throughput.
Use a fixed card for both versions of each paired experiment.

## Stream-bound workspace validation

With InfiniRT managed API level 2, configure the standalone benchmark with
`-DINFINIOPS_BENCH_MANAGED=ON`. Run the same native validation command
twice, first with `INFINIOPS_BENCH_MANAGED=0` (the default), then with
`INFINIOPS_BENCH_MANAGED=1`. The second pass binds an on-demand RT
workspace allocator to the existing explicit stream. The input fixtures
and result checks stay the same. This exercises provider workspace use.
Run `tests/rt` separately for managed tensor lifetime and cross-stream tests.
