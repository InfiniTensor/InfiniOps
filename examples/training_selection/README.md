# Select training forward and backward independently

The CPU example registers a default and a variant for each of two existing BF16 contracts.
It uses the installed modern SDK, the ordinary global registry and its deployment selector.
The baseline uses a separate pass for the sum or the weighted gradient. The alternatives
combine that pass with the row reduction. Both implement STD mode with staged rounding,
dense inputs and no optional gradient operands. This is an opt-in example for finite
training inputs. It does not change any product package or default.

| Contract | Default | Alternative |
|---|---|---|
| residual_rms_norm | example.train.sum | example.train.fused_sum |
| residual_rms_norm_backward | example.train.grad | example.train.row_grad |

## Reproduce

Start in the InfiniOps source root. Set RT to an installed CPU InfiniRT prefix. Use the
same C++ ABI and compiler flags for the SDK and consumer. The commands below assume
GCC or Clang, a single-config generator, Python 3 and OpenSSL Crypto. For deployment,
also supply the runtime source commit and actual library digest via the existing
INFINIOPS_PINNED_RT_REVISION and INFINIOPS_PINNED_RT_SHA256 cache variables.

```bash
set -euo pipefail
sample="$PWD/examples/training_selection"
work=$(mktemp -d)
sdk="$work/sdk"
cmake -S . -B "$work/ops" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$RT" -DCMAKE_INSTALL_PREFIX="$sdk" -DBUILD_TESTING=OFF \
  -DCMAKE_CXX_FLAGS="-fno-fast-math -ffp-contract=off" \
  -DINFINIOPS_ENABLE_LEGACY=OFF -DINFINIOPS_ENABLE_TUNING=ON \
  -DINFINIOPS_PACKAGE_PATHS="$sample"
cmake --build "$work/ops" -j4
cmake --install "$work/ops"
cmake -S "$sample" -B "$work/client" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-fno-fast-math -ffp-contract=off" -DCMAKE_PREFIX_PATH="$sdk;$RT"
cmake --build "$work/client" -j2
probe="$work/client/check_selection"
python3 -B "$sample/check.py" "$sdk" "$probe"
```

The check creates temporary routing fixtures from observed keys. It tests single
directions, mixed lifetimes, an incorrect digest and a different deployment identity.
It verifies explicit priority, unchanged decisions after a process-local environment
change, new input addresses, neighboring shapes, altered epsilon, rejection of a
wrong-shape rebind and both gradients against an independent CPU reference. Its
fixtures are discarded. They must never be used for benchmarking or deployment.

## Measure and deploy

Use a dedicated directory per SDK, target, runner and precision policy. Run one writer
at a time. Each command below replays an isolated request, checks completed results
and reports the median of seven samples of fifteen calls. The backward replay derives
its saved inputs independently. It never times the forward operation. A retained
request includes preparation. The cached sample times repeated execution on one
held plan and excludes the application cache lookup.

```bash
driver="$sdk/share/InfiniOps/tools/tuning/deploy.py"
bench="$work/client/measure"
table="$work/decisions"
for lifetime in retained cached; do
  for direction in forward backward; do
    python3 -B "$driver" tune --dir "$table" -- "$bench" "$direction" "$lifetime" 113 2048
    python3 -B "$driver" run --dir "$table" -- "$bench" "$direction" "$lifetime" 113 2048
  done
done
if test -f "$table/eager.iot"; then
  python3 -B "$sample/check.py" "$sdk" "$probe" --measured "$table/eager.iot"
fi
```

The SDK driver verifies hits and uses ABBA comparisons with a 2% default improvement
threshold. A direction or lifetime may keep its default. The check accepts any measured
subset of these four requests. To cover additional shapes, replay them separately using
the same driver and a new directory. Always start a new worker with the resulting
profile and trusted digest. A running process and its stored plans keep their original
selection. Clearing a cache does not reload the deployment table.

For another provider package, qualify each implementation independently before adding
its ID to INFINIOPS_TUNING_IDS. Matching a forward key gives no authority to replace
the backward. See [selection boundaries](../../docs/UNIFIED-SELECTION.md) for
support-domain, rebinding, aliasing and graph requirements. Keep a fixed default
for each automatic route. An immediate online sample does not select a retained plan.
