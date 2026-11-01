# InfiniOps conformance

Independent qualification tools for the fixed InfiniLM / InfiniCore stack.
This directory is part of the single InfiniOps repository. Run commands from
this directory with Python 3.12. The tools use only the Python
standard library. The tools cover source integrity/inventory, host discovery,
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

Performance input and statistical assumptions are defined in
[docs/performance.md](docs/performance.md). Evaluation requires the protocol
fingerprint saved outside candidate evidence:

```console
python -m conformance performance --input aa.json --output reports/aa.json
python -m conformance performance --input ab.json --expected-protocol-fingerprint FROZEN_FINGERPRINT --output reports/ab.json
```

Reports use exclusive creation. Failed or inconclusive performance checks are
nonzero and cannot be offset by another metric. `summarize` checks that every
case in a frozen manifest has a record for the same artifacts. A summary is not
proof that records were honestly collected; audit the actual reports, hashes
and execution provenance before release. Even complete submitted records are
reported as `RECORDS_COMPLETE` with `sdk_qualified=false`; they are not a release
qualification. The manifest also requires an independently frozen fingerprint.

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
installed SDK. `--prepare-only` creates the verified disposable source tree;
it does not establish a successful build. Successful execution includes strict
linking, native import from the extracted wheel and provenance checks. The r7
result records 139 actual production TU compilations and zero compiler-cache
hits; see `baseline/lm-candidate-r7-functional-result.json`.

`tools/run_lm_model.py run /absolute/model.json` executes the selected Qwen
scenarios with locked weights, runtime environment, wheel hash and output root.
`tools/compare_lm_model.py` compares complete logits for identical token prefixes.
The run must load the candidate Ops and fixed shared RT/CCL/runtime dependencies.
These selected TP1/TP2 eager/Graph runs are not the full model or parallel matrix.

`tools/small_lm_fixtures.py` creates deterministic nonzero safetensors checkpoints
using the fixed LM's actual weight mapping. `tools/run_small_lm.py` loads them
through the unmodified public LM API; `tools/compare_small_lm.py` checks outputs
and artifact identities. MoE and Mamba include complete logits for two sessions;
GatedDelta currently has token-only evidence because the selected fixed public
raw-logits entry lacks the required state-index input. It is recorded as an
unverified logits capability rather than silently bypassed.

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
