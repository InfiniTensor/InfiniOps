#pragma once

#include "native/ascend/qwen4_aclnn_utils_.h"

namespace infini::ops::ascend::qwen4 {

// Device fallback for SDKs where the old chunk op cannot run on 910C.
// Packed Q/K are already normalized when requested. Keep the state in FP32
// across the whole sequence, rounding only at the output boundary.
inline void RunGdnScan(void* q, void* k, void* v, void* g, void* beta,
                       void* initial, void* final, void* output,
                       const std::vector<int32_t>& lengths,
                       int64_t heads, int64_t value_heads, int64_t dk,
                       int64_t dv, float scale, aclrtStream stream,
                       bool fp32_state = false) {
  const int64_t ratio = value_heads / heads;
  const int64_t state_count = value_heads * dv * dk;
  const int64_t vec_count = value_heads * dv;
  const size_t matrix = Align256(state_count * sizeof(float));
  const size_t vec = Align256(vec_count * sizeof(float));
  const size_t head = Align256(value_heads * sizeof(float));
  auto* buf = static_cast<uint8_t*>(GetWorkspacePool().Ensure(
      stream, 3 * matrix + 5 * vec + 2 * head, "gdn_scan").buf);
  const std::vector<int64_t> shape{heads, ratio, dv, dk};
  const std::vector<int64_t> keys{heads, 1, 1, dk};
  const std::vector<int64_t> values{heads, ratio, dv, 1};
  const std::vector<int64_t> gates{heads, ratio, 1, 1};
  auto state = MakeContigTensor(shape, ACL_FLOAT, buf);
  auto decay_state = MakeContigTensor(shape, ACL_FLOAT, buf + matrix);
  auto tmp = MakeContigTensor(shape, ACL_FLOAT, buf + 2 * matrix);
  auto* vectors = buf + 3 * matrix;
  auto query = MakeContigTensor(keys, ACL_FLOAT, vectors);
  auto key = MakeContigTensor(keys, ACL_FLOAT, vectors + vec);
  auto value = MakeContigTensor(values, ACL_FLOAT, vectors + 2 * vec);
  auto delta = MakeContigTensor(values, ACL_FLOAT, vectors + 3 * vec);
  auto dot = MakeContigTensor(values, ACL_FLOAT, vectors + 4 * vec);
  auto mult = MakeContigTensor(gates, ACL_FLOAT, vectors + 5 * vec);
  auto decay = MakeContigTensor(gates, ACL_FLOAT, vectors + 5 * vec + head);
  auto bf = [](const std::vector<int64_t>& dims, void* data, int64_t offset) {
    return MakeContigTensor(dims, ACL_BF16, static_cast<uint16_t*>(data) + offset);
  };
  int64_t token = 0;
  for (size_t r = 0; r < lengths.size(); ++r) {
    if (fp32_state) {
      RunCopy(state, MakeContigTensor(shape, ACL_FLOAT,
              static_cast<float*>(initial) + r * state_count), stream);
    } else {
      RunCast(bf(shape, initial, r * state_count), ACL_FLOAT, state, stream);
    }
    for (int32_t i = 0; i < lengths[r]; ++i, ++token) {
      RunCast(bf(keys, q, token * heads * dk), ACL_FLOAT, query, stream);
      RunCast(bf(keys, k, token * heads * dk), ACL_FLOAT, key, stream);
      RunCast(bf(values, v, token * vec_count), ACL_FLOAT, value, stream);
      RunCast(bf(gates, beta, token * value_heads), ACL_FLOAT, mult, stream);
      auto gate = MakeContigTensor(gates, ACL_FLOAT,
                                   static_cast<float*>(g) + token * value_heads);
      RunExp(gate, decay, stream);
      RunMul(state, decay, decay_state, stream);
      RunMul(decay_state, key, tmp, stream);
      RunReduceSum(tmp, {3}, true, ACL_FLOAT, dot, stream);
      RunSub(value, dot, 1.0f, delta, stream);
      RunMul(delta, mult, dot, stream);
      RunMul(dot, key, tmp, stream);
      RunAdd(decay_state, tmp, 1.0f, state, stream);
      RunMul(state, query, tmp, stream);
      RunReduceSum(tmp, {3}, true, ACL_FLOAT, dot, stream);
      RunMuls(dot, scale, delta, stream);
      RunCast(delta, ACL_BF16, bf(values, output, token * vec_count), stream);
    }
    if (fp32_state) {
      RunCopy(MakeContigTensor(shape, ACL_FLOAT,
              static_cast<float*>(final) + r * state_count), state, stream);
    } else {
      RunCast(state, ACL_BF16, bf(shape, final, r * state_count), stream);
    }
  }
}

}  // namespace infini::ops::ascend::qwen4
