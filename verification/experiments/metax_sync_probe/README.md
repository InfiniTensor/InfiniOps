# MetaX synchronization diagnostic

This probe measures wall time and calling-thread CPU time inside the fixed
MACA `mcStreamSynchronize` and `mcDeviceSynchronize` calls. It leaves the
installed wheel unchanged. The recorder calls the original function exactly
once, adds no device API calls, and writes its ledger after the request screen.
Nested calls are covered by their outer synchronization span.

The fixed old wheel resolves both functions through the dynamic linkage in
`libinfinirt.so`. InfiniLM copies sampled IDs to the CPU and synchronizes its
rank stream before returning an output. The device synchronization entries
identify the benchmark's existing phase barriers. The two busy noncaller
threads in the observed slow phase motivate measuring CPU time at these
boundaries. [Old-wheel CPU evidence](../../evidence/contract-progress-20261117/metax-old-wheel-light-cpu-20261122.json)

## Host verification

```sh
python3 check_host.py --include /opt/maca/include --output /path/to/new/host-run
```

The host test compiles against the pinned MACA headers and forwards to a
host-only shared library. The control, empty and recording processes each
perform eight stream and four device calls with identical arguments, returns
and errno. The empty ledger has zero entries. The recording has six entries
from two threads. The Python adapter also forwards a call and preserves the
wrapped screen's result and arguments. Runtime resolution rejects selection
of the probe itself. The final host receipt is `host-result-r2.json` with SHA-256
`c14d0e0b991a07fa2739d1386f26d77284169d291ea034bc868c67195e3b2fe3`, stored
in the isolated C500 task directory
`/home/whj/infiniops-metax-linked-attention-20261120-r1/qwen3-fixed-old-sync-probe-20261122-r1`.

## Old-wheel diagnostic

Use the fixed old wheel, workload, environment and worker CPUs from the
existing CPU-clock diagnostic plan. Admit the same physical card only once
its owner has released it and the idle checks pass. Run from an isolated task
directory using the same plan and fixed artifacts for each arm. Keep the
existing Torch-first environment and remove any inherited preload.

An empty-record control loads the probe with no `--sync-ledger` argument.
The control without the probe omits both environment variables below. The
recording arm uses the same command with a new ledger path. Start each arm in
a fresh process. The loader opens the already loaded runtime with
`RTLD_NOLOAD | RTLD_LOCAL` and verifies symbol ownership by the exact library path.

```sh
env LD_PRELOAD="$probe" INFINIOPS_SYNC_PROBE_RUNTIME=/opt/maca/lib/libmcruntime.so \
  taskset -c 36-39 "$python" run_old_timeline.py \
  --timeline "$fixed_timeline" --plan "$fixed_plan" --site "$old_wheel_site" \
  --cpu-split --sync-ledger "$ledger" > "$worker_log"
"$python" summarize.py "$worker_log" "$ledger" > "$attribution_report"
```

Before interpreting a recording, verify the wheel and running library
hashes, token and route equality, a complete ledger, and that ordinary
request timing and the pattern of slow requests survive the probe. Compare a
natural slow interval with adjacent normal requests in the same worker.
Report synchronization wall and thread CPU time by API and TID, and preserve
the excluded boundary-spanning counts. These diagnostics are independent of
the formal A/A calibration.

`run_device.py` freezes and runs the C500 card 7 comparison. It waits for the
recorded predecessor PID to exit, takes both task locks, and checks device
identity and idle state twice before each worker. The two three-worker
groups use opposite orders. Each worker has five warmups and 90 samples.
Admission requires at least 60 normal requests per worker and an absolute
median change of at most 2% for reset, prefill, decode, and request time
against the corresponding uninstrumented control. Decode above 100 ms is
classified as slow before the run. A capture requires five consecutive
slow requests and at least five adjacent normal requests. Only successful
admission enables up to four attempts to capture such a transition.

If native synchronization time remains stable during a reproduced slow
interval, added time inside these measured synchronization calls cannot
explain it. If their thread CPU time rises, the affected thread stayed active
inside that entry point. Driver progress work and active polling are both
consistent with that observation. If only wall time rises, investigate
off-CPU waits and delayed completion. This ledger does not measure kernel
execution time or identify the initiating device or driver delay.
