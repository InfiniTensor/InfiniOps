# Mars dense operator graph checks

Use the Release Ninja build configured for Mars and the HPCC and InfiniRT
paths from the build environment. Run with one free device and Mars PyTorch.

```sh
python3 build_probe.py "$BUILD/ops"
python3 check_dense.py "$BUILD/ops/dense_probe.so"
```

The probe captures bias, NeoX rotation and paged cache update, dynamic INT8
activation quantization and an INT8 projection with broadcast BF16 bias.
It replays the graph twice with different inputs and checks skipped slots,
zero rows, rounding, scales and projection error.
