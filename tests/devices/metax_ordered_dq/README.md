# Ordered packed dQ device probe

Build this consumer against an isolated installed, typed-only MACA SDK with
INFINIOPS_METAX_MCFLASH_ORDERED_DQ=ON. The switch defaults to OFF. The
controller must expose a single approved card to the child process. Never
use a live installation. In a fresh SDK shell with local path variables set,
the standalone consumer build is

```sh
cmake -S InfiniOps/tests/devices/metax_ordered_dq -B bdq \
  -DCMAKE_CXX_COMPILER=/opt/maca/mxgpu_llvm/bin/mxcc -DInfiniRT_METAX_ROOT=/opt/maca \
  -DCMAKE_PREFIX_PATH="$PWD/sdk-ops;$PWD/rt" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$MACA_COMPAT_DIR"
cmake --build bdq --parallel 2
```

The executable bdq/ordered_dq takes no arguments. Run only inside the
controller's device ticket. It pins the original ID and checks the new
implicit ID. D72 is outside this probe. Each case reuses one forward,
saved O/LSE and upstream gradient. One warm pair and twelve measured pairs
alternate order. The device event interval includes the backward provider
and excludes test copies, guards and scratch poisoning. The original
backward still runs inside the candidate. Time the full training job
before drawing any throughput conclusions.

All ordered outputs must repeat bit for bit. dK,dV are compared bitwise
across both paths. The analytic controls use zero Q, signed K,V on the
last channel, uniform probability and unit gradient. The active-channel
dQ tolerance 0.015 and exact inactive zeros follow the existing
metax_mcflash_d72 analytic consumer. For random cases report absolute
and RMS errors against sampled independent FP64 softmax/VJP rows for both
paths, including first, last, interior and tile boundaries where present.
The success line is limited to stated invariants. Review errors separately.
No model threshold or training data participates in this test.

The exact plan byte count is independently recomputed. A byte-shifted
scratch pointer exercises alignment padding. The test rejects missing,
short and input-aliasing scratch, checks both ends of all device buffers,
poisons gradient outputs with NaNs and checks read-only inputs each pass.
Sentinels detect writes, not all out-of-bounds reads. Use the platform's
approved device memory checker when available.
