# Hygon eager Embedding pair

This standalone fixture exercises slot 0 through the legacy three-, six- and eight-argument Embedding interfaces. The full interface reuses one prepared object with two sets of device pointers and two nonblocking streams. The run records the physical FP32 output and weight storage, including stride padding. The verifier checks selected rows against the L1 and L2 renorm formulas, untouched rows and padding exactly, and all six files byte-for-byte across the two SDKs. The fixture checks zero external workspace and the legacy capture policy before eager dispatch.

On the DTK build host, configure once per installed SDK with a separate build directory and its matching Hygon InfiniRT prefix. Use the established DTK compiler environment.

```sh
cmake -S verification/hygon_embedding -B "$ARM_BUILD" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$ARM_SDK;$ARM_RT" \
  -DHYGON_DTK_CUDA_ROOT="$DTK_CUDA" -DCUDAToolkit_ROOT="$DTK_CUDA"
cmake --build "$ARM_BUILD" --target hygon_embedding_probe -j 1
```

Prepare `arms.json` from the two build receipts. Each of its `old` and `new` entries contains `consumer`, `consumer_sha256`, `ops` and `ops_sha256`. Use the absolute paths and frozen SHA-256 values for the executable and installed `libinfiniops.so` of that arm. The runner expects the full Hygon SDKs and the fixed DTK stack used for the LM pair.

On an admitted device window, run both arms through the same shared PCI lock directory and occupancy threshold used by the existing Hygon checks.

```sh
python3 -B verification/hygon_embedding/run_pair.py \
  --artifacts arms.json --stack-lock "$STACK_LOCK" --runtime-lock "$VENDOR_LOCK" \
  --dtk-cuda-root "$DTK_CUDA" --dtk-openmp-sha256 "$OPENMP_SHA256" \
  --runtime-library-dir "$DTK_RUNTIME_LIB" --lock-dir "$SHARED_LOCK_DIR" \
  --gpu "$GPU" --pci-bdf "$PCI_BDF" --idle-vram-mib "$IDLE_VRAM_MIB" --output "$NEW_RUN"
```

The runner saves SMI snapshots, loader traces and raw tensors. It writes `embedding-pair.json` after checking both device runs. The receipt covers standalone eager arithmetic and rebinding. Stream-timeline attribution, graph execution, LM execution and performance each require separate evidence.

The verifier tests run on a host with Python's standard library.

```sh
python -B -m unittest discover -s verification/tests -p 'test_hygon_embedding_pair.py' -v
```
