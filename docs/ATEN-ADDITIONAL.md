# Supplementary ATen contracts

This optional generator uses the same public contract checker, device probe, tensor cases, stream guard and qualification protocol as [the functional ATen package](ATEN-FUNCTIONAL-PACK.md). Its scope is a set of previously unmapped signatures from the fixed C++ API. It has no runtime dependency on the old library or on a Python callback.

## Generating and qualifying

Run the probe on the target and use the resulting registration table during offline generation. Select `standard` for stateful arithmetic and dense overloads, `pairs` for complex-pair contracts, or `all` for both. The `remaining` section adds the multi-output, indexed and CPU-only probes. Use `complete` to request all three sections in one build. Build and qualify a combined section separately. Do not mix separate evidence records to promote it. Generate a single supplemental package per SDK. Never enable multiple sections in one build.

```sh
python3 tools/aten_pack/probe.py nvidia target.json
python3 tools/aten_additional/generate.py trial --section all --dispatch target.json --trial
```

Select `common/aten/operators` and append the absolute package directory to `INFINIOPS_PACKAGE_PATHS`. Build the shared library and test runner with every generated contract and suite. Use the native provider and functional default entries, explicit accelerator stream, native-only mode, repetitions and complete JSONL logs described in the functional package guide. Build settings must match the requested device and installed Torch version.

```sh
python3 tools/aten_pack/qualify.py trial run.jsonl evidence.json \
  --device nvidia --torch "$TARGET_VERSION" --sha256 "$LOADED_LIBRARY_SHA256"
python3 tools/aten_additional/generate.py selected --section all --dispatch target.json --evidence evidence.json
```

Any changed package file, target, missing test or failed contract blocks promotion. The input is a trusted local qualification record. The library identity and device stream must be verified independently when capturing the log. No backend is selected as a fallback for a missing registration.

## Semantics

* `pointwise.json` contains reviewed operator signatures. Alias names are migration hints and have no separate registered implementation. A writable alias annotation alone is insufficient because resizing and storage rebinding also carry it.
* A writable `self` appears once as `readwrite`. All readers must be contiguous, have the same dtype, occupy disjoint storage from the destination, and broadcast into its existing shape. The operation updates the caller's actual storage. Benchmark repetitions start from the original data.
* Additional functional calls follow the ordinary dense pack. Random calls use the default device generator. Boundary fixtures deliberately have deterministic numerical answers. They establish binding correctness only. The host oracle runs in an isolated RNG scope. Distribution quality, random stream replay and graph capture remain outside these tests.
* Complex inputs and outputs use contiguous real tensors with a trailing dimension of two. Each pair holds the real and imaginary components in that order. The schema identifies the relevant fields. A contract with a real input does not accept the full domain of a complex-input transform. An explicit layout adaptation is necessary when migrating native complex tensors.
* A successful registered-device test establishes only the tested shape, layout and precision domain. A generated package or a matching dispatcher name alone is insufficient evidence.


## Empty output and index validation

Use `--empty-output log_sigmoid_forward.out1` with `remaining` or `complete` only when a probe on the target returned a zero-length log-sigmoid cache. This option changes the testing oracle. It never discards the actual output or modifies the kernel. All results, including zero-sized ones, must match the caller's declared metadata. Functional batch normalization returns the new running statistics in separate output buffers. Consumers that need mutation must explicitly adopt the new values.

An indexed conversion requires one-dimensional nonempty int64 vectors and int32-representable indices. The provider tests sortedness and range on the execution device and validates compressed segments against their actual value count. Scalar checks synchronize the selected stream before dispatch. A data error raises during execution and precedes any index-based write. The segment helper cannot check a matrix column count that is absent from the upstream interface. The caller remains responsible for using the returned coordinates within a compatible matrix. Run `python3 tests/test_master_pack_indices.py` in a Torch SDK environment with a C++ compiler to verify the guards directly.

## Restricting an SDK after dtype probes

Run both the named provider and the selected public path on the full mutation trial. Use the fingerprint of the loaded library. A probe must include every expected mutation case, both entries, an explicit stream, matching identity and the exact case hashes. Unexpected errors, missing rows, or conflicting outcomes block profile generation.

```sh
python3 tools/aten_additional/capabilities.py trial run.jsonl "$LOADED_LIBRARY_SHA256" profile.json
python3 tools/aten_additional/generate.py restricted --dispatch target.json --section all --profile profile.json --trial
```

If both paths fail a dense or broadcast numerical comparison or explicitly reject the tested dtype, it is disabled for that entire mutation schema on the probed target. The restricted package keeps the affected examples as negative cases with the original input as the expected state. Rebuild it and test the complete package again. Never infer support on another device or Torch version from a restriction file. The profile only removes capabilities. It cannot certify a binary.

The SDK-specific contract lists admitted storage types in `dtypes`. Its tensor suite
lists fully excluded types in `rejected_dtypes`. The lists must be disjoint.
Every excluded type requires a mandatory `expect_reject: contract` fixture, and
no positive fixture can use an excluded type. Compare the two lists together
when reviewing reference coverage across SDKs. Rebuild the contract guard
and repeat both entry paths whenever the SDK profile changes.

If an isolated trial aborts, retain the crash log. Keep the original dispatch inventory intact.
The optional `quarantine` object in the target profile maps exact ATen schemas to nonempty
reasons. Use it to remove unverified paths before rebuilding, then rerun the full selected suite.
A related path withheld as a precaution is unverified, not a reproduced failure. Unknown
signatures invalidate the profile. Quarantine never enables a provider or changes dispatch priority.

## Combining packages

Use the primary manifest for a target when generating a supplementary package.
The combined section includes the dense, stateful, complex and reviewed
composition variants plus indexed gather. A conflicting signature for an
existing name or a second name for the same schema aborts generation.
An identical primary entry stays visible in the supplementary exclusion list.
Qualify the primary and supplementary providers together against one loaded
library. A primary manifest from another device or Torch version is invalid.

```sh
python3 tools/aten_additional/generate.py trial --section combined --dispatch target.json \
  --primary primary/manifest.json --trial
```

For qualification, follow the [common build and runtime protocol](ATEN-FUNCTIONAL-PACK.md).
Call `verify_loaded` inside the Linux host after loading both images, collect
both timing paths and retain the entire transcript including the identity line.
