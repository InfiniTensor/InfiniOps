# InfiniTensor Ascend ATen protocol

Use the matching installed ABI 1 Ops and RT, original Tensor backend, Torch
and torch_npu Python packages, CANN operator package and library environment
from the fixed Ascend/Tensor profile. Select one idle physical device using
the runtime mask. The only visible device then has ordinal zero.

```sh
cmake -S tests/devices/ascend_f43 -B /tmp/ops-f43 \
  "-DCMAKE_PREFIX_PATH=$OPS_SDK;$RT_SDK" -DInfiniRT_ASCEND_ROOT="$CANN" \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build /tmp/ops-f43 -j 2
ASCEND_RT_VISIBLE_DEVICES="$IDLE_DEVICE" ctest --test-dir /tmp/ops-f43 -V
```

The runner reproduces framework initialization, checks the actual Ops and RT
library mappings, prints their hashes and calls the unchanged C++ fixture.
On 910B2C all nine cases passed. The 2026-12-12 run loaded Ops
`fbfc5f3366a3a1b24e539cf4c62069f6099b1530fc6225964b023af52061f2a6`
and RT `90a5c843c59cc6161fa69da9150cdd9b37902530c3ee3e0e58b50edd6753d221`.

A separate A/B with the same SDK found that initializing torch_npu alone
before loading the module also worked. Loading the shared objects without
initializing that host runtime left the first output at its initial value in
both Add cases, Mul, Cat and Matmul. Four RMSNorm cases passed either way.
Changing Make template spelling or the task queue setting did not account
for the difference. This test covers the installed Tensor profile only.
It adds no Torch initialization or fallback to the general SDK.
