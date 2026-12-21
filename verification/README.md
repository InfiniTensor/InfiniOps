# InfiniOps conformance

Independent qualification tools for the fixed InfiniLM / InfiniCore stack.
This directory is part of the single InfiniOps repository. Run commands from
this directory with Python 3.12. For the CPU test suite, install NumPy
with `python3 -m pip install numpy==1.26.4` in the test environment.
The BF16 readback test uses NumPy. The tools cover source integrity/inventory, host discovery,
fixed SDK and LM builds, isolated wheel execution, selected model comparisons,
performance evidence analysis and qualification summaries. Full model/state/
service matrices and long-running qualification remain pending. No A100
replacement has been qualified.

```console
python -m conformance fetch
python -m conformance check --archives .cache/archives
python -m conformance inventory --output reports/inventory.json
python -m unittest discover -s tests -v
```

To run public cases against an installed SDK, configure the independent
consumer with the SDK and InfiniRT prefixes. Choose functional names from
the installed catalog.

```console
cmake -S installed_shared_suites -B build-installed-suites \
  -DCMAKE_PREFIX_PATH="infiniops-prefix;infinirt-prefix" \
  -DINFINIOPS_INSTALLED_SUITES="gemm;rms_norm"
cmake --build build-installed-suites
ctest --test-dir build-installed-suites --output-on-failure
```

For NVIDIA cases, select the supported operator names and set
`INFINIOPS_INSTALLED_SUITE_NVIDIA=ON`. The selected execution mode must run
at least one shared case. Graph and prepared-object protocol tests can consume
the same installed SDK through their separate verification targets.

To calibrate a freshly rebuilt and installed LM wheel against completed A/A
collections from the same frozen baseline, bind the new wheel and the build
receipt before collecting its A/B samples.

```console
python tools/qualify_lm_model_performance.py --plan prior-plan.json \
  --manifest aa-collections.json --candidate-wheel rebuilt.whl \
  --candidate-build-report rebuild/report.json --candidate-install installed-wheel \
  --rebound-plan rebound-plan.json --output rebound-calibration.json
```

The tool verifies the installed wheel bytes and rechecks all A/A sessions
under the original profiles, sample counts and baseline fingerprints. Use
the new plan and the new calibration hash for A/B. A nonzero exit requires
resolution of the calibration findings before candidate measurements.

`fetch` uses the checked-in immutable source lock; it never captures a new
baseline. `check` rejects added, missing or changed source files. The five
project archives include no Git submodule contents: this is a source baseline,
not a complete distributable SDK source bundle. The inventory is lexical
evidence and requires review; it does not infer numerical semantics, all runtime
support or complete C++ overload resolution.

On the Linux A100 host, with CUDA and user-local tools in PATH:

```console
python -m conformance preflight --output reports/host-preflight.json
```

Preflight reports GPU identities, topology, processes and build tools. It never
reserves GPUs, kills processes, changes clocks, or marks an SDK qualified.
Busy GPUs must not be used for formal performance runs.

### Moving the frozen A100 release pair to another host

`tools/verify_a100_archive_recovery.py` restores the old SDK and candidate into
separate prefixes and installs each fixed InfiniLM wheel offline. The original
build reports and locks travel with the artifacts. If the absolute paths differ,
pass `--build-locks-root` with `old/` and `new/` subdirectories containing each
arm's `source.lock.json` and `dependencies.lock.json`. Point
`--python-dependencies-site` at the relocated dependency tree and choose a Python
matching the wheel tag with `--venv-python`. The frozen CUDA runtime/BLAS files
can be selected with `--cuda-runtime-dir`. `--cuda-driver-file` identifies the
installed host driver when its pathname differs. Its hash still has to match
the driver recorded in the runtime lock.

The verifier checks the original file hashes and the actual loaded paths after
import. This step validates packaging and loader compatibility. On the new
host, run device preflight and collect a fresh performance calibration before
using it for device and timing results.

Performance input and statistical assumptions are defined in
[docs/performance.md](docs/performance.md). Evaluation requires the protocol
fingerprint saved outside candidate evidence:

```console
python -m conformance performance --input aa.json --output reports/aa.json
python -m conformance performance --input ab.json --expected-protocol-fingerprint FROZEN_FINGERPRINT --output reports/ab.json
```

Reports use exclusive creation. Failed or inconclusive performance checks
return a nonzero exit status. `summarize` matches cases and artifact identities
against an independently frozen manifest fingerprint. Use the reports
directory to verify the underlying bytes as well.

For traced HTTP cancellation runs, compare peer outputs after independently
verifying the installed wheel and device receipts. The cancellation comparator
consumes the raw per-process result, scheduler trace and server receipts for
a mixed wave with three distinct prompt lengths. It matches ordered scheduler
frames, token counts and physical KV pages for both surviving peers. A matched
output difference or a peer without a matching trace returns a nonzero exit
code.

```console
python tools/compare_http_cancel_dispatch.py --baseline old-a old-b --candidate rebuilt-a rebuilt-b --output reports/cancel-dispatch.json
```

For MetaX HTTP, `tools/run_metax_lm_http_campaign.py` consumes the shared HTTP
assessor's plan, two named job templates, and the expected plan SHA-256.
Freeze `platform: metax`, the workload, artifacts, service settings, CPU
affinity, runtime and model locks, and the reservation bounds and evidence.
The plan also holds `job_templates_sha256` keyed by baseline and candidate,
`benchmark_sha256` for the worker's benchmark helpers, and `tools_sha256`
for the exact relative paths in the controller's `REQUIRED_TOOLS`.

`--verify-only` checks those inputs without starting device processes. For
collection, pass a new `--output` directory and the shared task `--lock`
path during the reserved window. The controller launches fresh processes
in ABBA order. A/A uses the old artifact in every slot and seals its result
before any candidate process can start. The terminal assessor replays the
raw PCI address, utilization and PID table for both idle checks, both
owner observations, and the final release. The formal per-arm request count
and seven-metric rules are the same as for the existing HTTP assessor.

```console
python -m conformance summarize --manifest manifest.json --evidence evidence.json --expected-manifest-fingerprint FROZEN_FINGERPRINT --reports-root reports --output summary.json
```

With `--reports-root`, every submitted case that ran provides a relative
`report_path` and `report_sha256`. The case report is a JSON object with the
manifest fingerprint, source stack fingerprint, baseline and candidate
artifact hashes, gate, case, status, and a nonempty `input_reports` list.
Each input entry contains a relative `path` and `sha256`. The summarizer reads
and verifies the files and their case bindings. `NOT_RUN` stays incomplete.
Complete records produce `RECORDS_COMPLETE` with `sdk_qualified=false`.
The release audit separately verifies execution provenance and gate semantics.

The C500 dense collector runs identical old wheels for A/A. To measure a
candidate, use an independent output directory with a byte-identical plan and
the same collector and statistics files. Supply the completed A/A archive,
the trusted launch receipt, and their independently saved digests.

```console
python controller.py plan.json --aa-archive /absolute/aa --aa-launch-receipt /absolute/aa-launch.json --aa-launch-sha256 LAUNCH_SHA256 --aa-result-sha256 RESULT_SHA256
```

The collector recomputes the A/A verdict from raw process logs before installing
the candidate. A/B retains the frozen candidate identity, worker topology,
request shape, metric set, sample counts and correctness reference.

The strict offline legacy SDK recipe is described in
[docs/baseline-build.md](docs/baseline-build.md). It validates all dependency trees
and uses fresh disposable source copies because upstream CMake generates files
inside its source tree. A successful build alone does not qualify LM inference.

The implementation sequence, compatibility boundary and remaining gates are
recorded in the parent repository's architecture and status documents.

The actual InfiniLM compile audit consumes the installed SDK and locked original
LM/JSON/spdlog sources. It does not add placeholder operator declarations:

```console
python tools/lm_integration.py --ops-prefix /absolute/ops-sdk --rt-prefix /absolute/rt-sdk --compiler /usr/bin/g++ --output-root /absolute/new-audit
```

It records a compiler negative control, the original LM Add submission template,
53 operator/4 configuration type references and an unchanged LM source file.
`NOT_COMPATIBLE` is a real failed integration check. Even all probes compiling
would not establish link, wheel, GPU or model compatibility.

Full native compilation and wheel packaging use the original fixed LM entry
points through `tools/build_lm.py --config /absolute/lm-build.json`. The config
locks all source/dependency/environment inputs and selects a fresh output and
installed SDK. Set `cuda_root` for A100, `neuware_root` for Cambricon, or
`ascend_root` for Ascend. Build and isolated import resolve vendor libraries
from the selected toolkit. The Ascend recipe also resolves the system driver
from its standard installation path. An optional `runtime_library_dir` provides
extra runtime libraries such as OpenMPI. Its file hashes are checked before and
after the build. The verified Python development lock selects the include
directory. `--prepare-only` creates the verified disposable source tree;
it does not establish a successful build. Successful execution includes strict
linking, native import from the extracted wheel and provenance checks. The r7
result records 139 actual production TU compilations and zero compiler-cache
hits; see `baseline/lm-candidate-r7-functional-result.json`.

`tools/run_lm_model.py run /absolute/model.json` executes the selected Qwen
scenarios with locked weights, runtime environment, wheel hash and output root.
`tools/compare_lm_model.py` compares complete logits for identical token prefixes.
The run must load the candidate Ops and fixed shared RT/CCL/runtime dependencies.
These selected TP1/TP2 eager/Graph runs are not the full model or parallel matrix.

### Recover the frozen A100 validation jobs

`tools/a100_campaign.py` inspects the controllers under an existing A100 task
root. It checks each controller's hash, reads its reported state, and
looks for matching live Python processes owned by the current Linux user.
The optional CUDA probe uses the eight physical UUIDs without creating a GPU
context. Artifact verification independently rehashes the two wheels, two
Ops libraries, and two SDK archives. Run that check outside timing sessions.

Run from the repository root with the current 18-controller [lock](evidence/contract-progress-20261117/a100-clean-campaign-complete-20261123.lock.json)
and [archive](evidence/contract-progress-20261117/a100-clean-campaign-complete-20261123.zip).

```sh
campaign=verification/evidence/contract-progress-20261117/a100-clean-campaign-complete-20261123
python verification/tools/a100_campaign.py --lock "$campaign.lock.json" status \
  --root /absolute/task --controller-scope /absolute/task/current-campaign \
  --check-cuda --verify-artifacts --output /absolute/new-status.json
python verification/tools/a100_campaign.py --lock "$campaign.lock.json" restore --archive "$campaign.zip" --destination /absolute/fresh-campaign
```

The archive contains controllers and small immutable inputs. SDK archives,
wheels, built tests, installed Python dependencies, and model checkpoints
are supplied separately by the frozen build or recovery steps. For a different
task root, regenerate the per-host job inputs that contain absolute paths.
The current archive was restored on Linux and Windows. The default lock and
the [earlier archive](evidence/contract-progress-20261117/a100-campaign.zip)
remain available for their original campaign. The status report records
controller and artifact observations. SDK qualification uses separate results.

`tools/small_lm_fixtures.py` creates deterministic nonzero safetensors checkpoints
using the fixed LM's actual weight mapping. `tools/run_small_lm.py` loads them
through the unmodified public LM API; `tools/compare_small_lm.py` checks outputs
and artifact identities. To reuse an earlier candidate's original report as the
reference, pass `--baseline-label candidate`. Use `--require-same-execution` to
check the per-step execution reports in families that expose them.
On a fixed MetaX Torch host, use `--device metax --gpu`
with the admitted physical C500 ordinal. The reports record the native load
paths and the stage reached, including model rejections. MoE and Mamba include
complete logits for two sessions;
GatedDelta currently has token-only evidence because the selected fixed public
raw-logits entry lacks the required state-index input. It is recorded as an
unverified logits capability rather than silently bypassed.

`tools/validate_lm_async_service.py --check-control-plane CASE --runner RUNNER`
uses the same installed-artifact and NCCL inputs as `--check-api`. Run it
separately in each release environment with GPU devices hidden. It exercises
the installed request cancellation and paged scheduler with deterministic
synthetic model completions. The service rollback run verifies device
inference, stream behavior and process recovery.

`tools/assemble_candidate_sdk.py` installs the candidate Ops into a fresh prefix
and combines it with the exact fixed legacy runtime inputs. Existing SDK prefixes
and old reports are never overwritten. `tools/screen_lm_call_performance.py`
uses the fixed public Add benchmark for paired investigation; its ten-pair
screen is not formal performance qualification and cannot authorize a release.
Raw failed candidates remain in `evidence/`; large wheels/SDKs live in ignored
artifact directories with versioned hashes and result records under `baseline/`.

`tools/verify_adversarial.py` compiles nondefault wrong-result, NaN and input-write
providers against an installed SDK and requires the shared suite to reject each
one for the intended reason. A normal control must first run both providers.
