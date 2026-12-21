# Mars Q/K RMSNorm, RoPE and KV cache

Use a Release Ninja build with Mars flash attention enabled. Set
`HPCC_PATH` and `INFINI_ROOT` to the HPCC and SDK prefixes, and use
the build environment to compile the probe. Run with one free Mars
device and the corresponding PyTorch package.

```sh
python3 build_probe.py "$BUILD/ops"
python3 check_cache.py "$BUILD/ops/qk_probe.so"
```

The test replays separate and fused graphs from identical buffers.
It compares Q, K, V and every cache entry, including untouched pages
and skipped slots. Timings are median microseconds per layer for
separate and fused kernels, respectively.
