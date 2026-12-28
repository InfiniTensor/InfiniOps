# HCU shifted mHC provider

Optional eager extension for DeepSeek V4.1 Flash. Tested on gfx936 with DTK
26.04, HCU PyTorch 2.11, LightOp 0.6.0 (f485cd) and DeepGEMM 2.1.0
(6cff89) from the DAS SGLang 0.5.18 f0de51 image. No dependency in the
base build. These C++ interfaces are wheel-specific, not stable APIs.

From the InfiniOps root, with the PyTorch and DTK libraries on the library
path:

```bash
# Optional: absolute directory containing compatible lightop/, lightop.libs/
# and deepgemm/ packages. Defaults to the Python environment's platlib.
# export INFINI_HCU_MHC_WHEELS=/absolute/path/to/wheels
bash providers/hygon_mhc/build.sh
export INFINI_HCU_MHC_LIBRARY="$PWD/libinfiniops_hcu_mhc.so"
python3 -m pytest -q -s tests/test_hygon_mhc_provider.py
```

The binary links the wheel extensions by path. Keep the packages at the build
location, and rebuild/retest if they change. Load PyTorch in the embedding
process. No Python calls or host tensor copies are required in the two ops.

- Pass contiguous device buffers as specified in `include/infini/ops/hygon_mhc.h`.
  Create a plan once per rank stream and layer, after weights are loaded.
  Keep weights immutable, finish all stream work before destruction, and
  recreate the plan after any weight or stream change. Do not use the
  provider during graph capture.
- Projection uses compensated TF32 components of the attention matrix,
  RMS scaling and Sinkhorn. Its FP32 scratch is planar, not a per-row
  interleaved mix. The boundary consumes this scratch and the reduced
  attention branch. It updates residuals, collapses using the preceding
  gates, normalizes the FFN input and produces the next interleaved mix
  using the prepacked FFN matrix. The FFN post-update is separate.
- The projection order differs from the native FP32 reduction. Compare
  tensors with tolerances; do not assume bitwise or batch invariance.
