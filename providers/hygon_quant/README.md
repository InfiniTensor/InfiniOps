# HCU channel quantization provider

Optional eager provider for Hygon DTK 26.04. It uses HCU PyTorch, DeepGEMM
and LightOp C++ symbols, not needed for the default InfiniOps build.
Rebuild against the wheels in the serving image after changing DTK or
PyTorch. The vendor symbols are not a stable ABI.

From the InfiniOps root in the target container:

```bash
GPU_ARCH=gfx936 bash providers/hygon_quant/build.sh
export INFINI_HCU_QUANT_LIBRARY="$PWD/libinfiniops_hcu_quant.so"
python3 -m pytest -q tests/test_hygon_quant_provider.py
```

Compile the consumer with matching InfiniOps headers. Load the library
with the same HCU PyTorch installation. All work runs on the supplied
stream. PyTorch owns temporary buffers.

- Dense: BF16 input/output, dynamic symmetric INT8 per row, signed INT8
  per output channel, INT32 accumulation in rocBLAS and FP32 rescaling.
- MoE: global, distinct top-k IDs per token. Pack signed INT4 with the
  even column in the high nibble via `deepgemm.pack_w4a8_moe_hipc_weight`.
  HIPC shifts values left by four. Pass FP32 channel scales divided by
  16 with 2 MiB of tail padding per scale array for vector reads.
  Concatenate gate and up rows. LightOp fuses clipped SwiGLU and dynamic
  requantization. The optional shared expert uses signed INT8. The caller
  reduces the FP32 output across ranks. The masked layout reserves one
  row per token per local expert, rounded to 256 rows; use bounded
  prefill chunks to limit scratch memory.

Tested on gfx936 for H=5120, I=2304 and top-k 6. Other aligned shapes still
require a matching vendor kernel. Graph replay has not been qualified.
