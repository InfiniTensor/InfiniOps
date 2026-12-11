# Triton AOT source package

The package implements the installed `infini.rms_norm` contract for SM80 and
float32. It accepts rank 2/3 with a contiguous last dimension of 1–4096,
padded rows and exact input/output alias. The existing public contract and
reference data are reused. The package also implements the installed
`infini.recurrent_gated_delta_rule` contract. Both providers are opt-in.

Use the installed NVIDIA LM SDK, CUDA 12.9 and Linux x86-64 CPython 3.12.
Run these commands from the repository root. Set `SM80_DEVICE` to an idle
SM80 device's index or GPU UUID before the device tests.

```sh
python3.12 -m venv /tmp/infiniops-triton-aot
/tmp/infiniops-triton-aot/bin/pip install --require-hashes \
  -r examples/external_triton_rms/requirements-linux-py312.txt
cmake -S examples/external_cuda/consumer -B build-triton-rms -G Ninja \
  -DCMAKE_PREFIX_PATH=/path/to/sdk -DCUDAToolkit_ROOT=/usr/local/cuda-12.9 \
  -DEXTERNAL_PACKAGE_ROOT="$PWD/examples/external_triton_rms" \
  -DEXTERNAL_PACKAGE_TARGET=infiniops_package_external_triton_rms \
  -DEXTERNAL_RMS_PROVIDER_ID=external.nvidia.rms_norm.triton_aot \
  -DTRITON_AOT_PYTHON=/tmp/infiniops-triton-aot/bin/python
cmake --build build-triton-rms --parallel 2
CUDA_VISIBLE_DEVICES='' build-triton-rms/external_cuda_consumer --metadata-only
CUDA_VISIBLE_DEVICES="$SM80_DEVICE" build-triton-rms/external_cuda_consumer
```

The build checks the generated SM80 kernel entry, parameter types and scratch
requirement. The C++ launcher embeds the Cubin and uses the CUDA Driver API.
Python and Triton are build dependencies. The normal test uses the installed
suite in eager mode and captures the external launch and the installed SDK's
native RMSNorm launch in one CUDA Graph. It checks both outputs after replay,
plus padding, address rebinding, exact alias and empty rows.

Preparation requires the correct current CUDA primary context. It loads and
materializes the device function before capture. The module and primary context
reference live for the process lifetime so plan destruction cannot invalidate
queued launches or live graphs. Resetting the device while they are live is
outside this example's supported lifecycle. The application still owns its
stream and the tensors bound to any executable graph.

## Stateful recurrent delta

The second provider implements T=1 with equal key/value widths of 64 or 128
and contiguous views. The data and gates select float16, bfloat16, or float32
independently. The state can write to an indexed pool slot or a separate final
tensor. An invalid slot preserves the output row and state. The caller owns
the per-request slot uniqueness and overlap constraints in the public contract.

The installed consumer reads the SDK's contract JSON and semantic fixtures.
The shared TensorCases runner checks the entire output, pool, optional final
state, indices, and read-only inputs. The device run uses fresh storage for
eager and Graph paths and destroys the prepared plan before Graph replay.

```sh
cmake -S examples/external_triton_rms/state_consumer -B build-triton-state -G Ninja \
  -DCMAKE_PREFIX_PATH=/path/to/sdk -DCUDAToolkit_ROOT=/usr/local/cuda-12.9 \
  -DTRITON_AOT_PYTHON=/tmp/infiniops-triton-aot/bin/python
cmake --build build-triton-state --parallel 2
CUDA_VISIBLE_DEVICES='' build-triton-state/external_triton_state_consumer --metadata-only
CUDA_VISIBLE_DEVICES="$SM80_DEVICE" build-triton-state/external_triton_state_consumer
```

The package manifest discovers each `*_aot.py` generator and the Provider SDK
discovers the corresponding C++ implementation in `providers/`. The compiler
records the 18 state-kernel variants in `recurrent_delta-build.json`. The
launchers share the same context and module lifetime utility.
