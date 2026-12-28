# Grouped mutable ATen lists

This optional development package lowers reviewed mutable tensor-list schemas with no returned tensors. The public contract takes one tensor from each corresponding list. `states.json` declares read and read/write roles, exact schema, argument bindings, scalar bounds, dtype relations and fixture shapes. The generator contains no optimizer equations. Adding an upstream schema requires review of the semantics of empty lists, optional fields, snapshot isolation, and device scalar types.

Generate with the SDK dispatch inventory and a matching reference PyTorch installation.

```sh
python3 tools/aten_state_pack/generate.py /tmp/state --trial --dispatch /path/to/dispatch.json
python3 tests/test_aten_state_pack.py
```

Use the generated directory in `INFINIOPS_PACKAGE_PATHS` alongside `common/aten/operators` on the matching device and Torch release. A schema without a direct dispatch registration appears in the manifest as unavailable. Trial generation does not certify an SDK. Require numerical qualification on the target, including explicit streams and expected rejections, before promotion. The generator and tests use PyTorch on the host. The generated code uses the linked ATen provider, with no Python execution or CPU retry on a device request.

The first declaration exposes `adam_update`. It uses the non-decoupled upstream update, with no weight decay, maximum tracking, gradient scaling or step increment. The caller supplies the one-based step. Accepted steps are 1 through 16,777,216 inclusive because the ATen device counter is a float32 tensor. Shapes must match, be nonempty and have nonnegative strides. Parameter and gradient dtypes match. The two moments may both be FP32 when the parameter uses a reduced floating type. The gradient may alias an output. Writable spans must not overlap.

All tensor arguments are snapshotted on the active device before the call. Staging protects read-only arguments that ATen marks mutable, supports strided writeback and provides FP32 computation for reduced precision. Scratch storage costs four dense tensors in the compute type plus a scalar for the current declaration. This package prioritizes migration correctness. It does not promise zero scratch, graph capture or a speedup.

## Restricting state dtypes after a partial trial

A trial with a failed numerical case can be narrowed to its verified tensor
dtype combinations. The tuple order is the declaration's input list followed
by its state list. A tuple requires success for every positive fixture on
both the specified provider and functional default entry. One failed sample
disables that whole tuple. A missing entry, a failed negative test, an
inconsistent fingerprint, a different SDK or a CPU fallback warning aborts
selection. The original package must match the reviewed generator exactly.

```sh
python3 tools/aten_state_pack/select_profiles.py trial trial.log restricted \
  --sha256 "$TRIAL_LIBRARY_SHA256"
```

Use a complete log from the verified host with both timing paths and the
final summary or keep-going failure counts. State screening uses the common
ATen identity, stream and warning checks. The optional CANONICAL banner can
supply the SDK and library hash. The restricted package is another trial.
Its provider checks the dtype tuple at selection time and again before
execution. Its generated contract lists the union of storage types in the
admitted profiles. Each fully excluded storage type has a mandatory
contract rejection using exactly representable input sentinels. The suite
lists these types under `rejected_dtypes`. Mixed profiles still need the
provider's per-argument check. The metadata rule and all retained fixture
hashes are unchanged. The manifest records failed profiles and probe
identities.

Rebuild and relink the library and runner against the restricted package.
Run the full retained suite, including negative tests, with explicit streams
on accelerators. Only the new log may qualify the new package.

```sh
python3 tools/aten_pack/qualify.py restricted restricted.log evidence.json \
  --device "$TARGET" --torch "$TARGET_VERSION" --sha256 "$REBUILT_LIBRARY_SHA256"
python3 tools/aten_state_pack/select_profiles.py trial trial.log selected \
  --sha256 "$TRIAL_LIBRARY_SHA256" --evidence evidence.json
```

## Checking floating state storage

Some backends expose a dtype while reducing its precision during a transfer.
On an idle target, use a separate process with the same PyTorch build, plugin,
device visibility and runtime settings as the trial. Run the probe outside
the source package. For example, a CUDA target can use the following commands.

```sh
python3 tools/aten_state_pack/probe_storage.py --device cuda:0 storage.json
python3 tools/aten_state_pack/select_profiles.py trial trial.log restricted \
  --storage storage.json --sha256 "$TRIAL_LIBRARY_SHA256"
```

Use `--extension torch_mlu` or the matching vendor extension if the backend
requires an explicit import. The probe compares finite host values before
and after an exact transfer through a separate target stream. Include the
CANONICAL banner in the trial log to bind the report to the same SDK and
visible device. Each transfer mismatch removes all profiles containing that
dtype. A successful transfer alone cannot qualify a computation. The
restricted trial still requires independent numerical and mutation checks.
Keep the report together with the recorded runtime settings.

For qualification, follow the [common build and runtime protocol](../../docs/ATEN-FUNCTIONAL-PACK.md).
Call `verify_loaded` in the Linux host after loading both images. Keep the
identity line and all invocation records in each transcript.
