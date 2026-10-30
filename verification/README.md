# InfiniOps conformance

Independent qualification tools for the fixed InfiniLM / InfiniCore stack.
This directory is part of the single InfiniOps repository. Run commands from
this directory with Python 3.12. The tools use only the Python
standard library. The current repository contains source integrity/inventory,
host discovery, performance evidence analysis and qualification summaries.
The complete model, state, packaging and long-running qualification runner is
pending. No A100 replacement has been qualified.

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

`tools/verify_adversarial.py` compiles nondefault wrong-result, NaN and input-write
providers against an installed SDK and requires the shared suite to reject each
one for the intended reason. A normal control must first run both providers.
