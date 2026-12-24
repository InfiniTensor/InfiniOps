#ifndef INFINI_OPS_ASCEND_QWEN4_HOST_UTILS_H_
#define INFINI_OPS_ASCEND_QWEN4_HOST_UTILS_H_

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "data_type.h"
#include "tensor.h"

namespace infini::ops::ascend::qwen4 {

inline float Bf16ToFloat(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t FloatToBf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7fffffffU) > 0x7f800000U) {
    return static_cast<uint16_t>((u >> 16) | 0x0040U);
  }
  uint32_t rounding = 0x7fffU + ((u >> 16) & 1U);
  return static_cast<uint16_t>((u + rounding) >> 16);
}

inline float Fp16ToFloat(uint16_t h) {
  uint32_t sign = (static_cast<uint32_t>(h) & 0x8000U) << 16;
  uint32_t exp = (h >> 10) & 0x1fU;
  uint32_t mant = h & 0x03ffU;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400U) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03ffU;
      out = sign | ((exp + 112) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7f800000U | (mant << 13);
  } else {
    out = sign | ((exp + 112) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

inline uint16_t FloatToFp16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  uint32_t sign = (u >> 16) & 0x8000U;
  int32_t exp = static_cast<int32_t>((u >> 23) & 0xffU) - 127 + 15;
  uint32_t mant = u & 0x007fffffU;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x00800000U) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x00001000U) >> 13));
  } else if (exp >= 31) {
    if (((u >> 23) & 0xffU) == 0xffU && mant != 0) {
      return static_cast<uint16_t>(sign | 0x7e00U);
    }
    return static_cast<uint16_t>(sign | 0x7c00U);
  }
  uint32_t round_bit = 0x00001000U;
  uint32_t rounded = mant + round_bit;
  if (rounded & 0x00800000U) {
    rounded = 0;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00U);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) |
                               (rounded >> 13));
}

inline float LoadScalar(const uint8_t* ptr, size_t idx, DataType dt) {
  if (dt == DataType::kBFloat16) {
    return Bf16ToFloat(reinterpret_cast<const uint16_t*>(ptr)[idx]);
  }
  if (dt == DataType::kFloat16) {
    return Fp16ToFloat(reinterpret_cast<const uint16_t*>(ptr)[idx]);
  }
  if (dt == DataType::kFloat32) {
    return reinterpret_cast<const float*>(ptr)[idx];
  }
  throw std::runtime_error("Unsupported dtype in qwen4_host_utils");
}

inline float RoundToDtype(float v, DataType dt) {
  if (dt == DataType::kBFloat16) return Bf16ToFloat(FloatToBf16(v));
  if (dt == DataType::kFloat16) return Fp16ToFloat(FloatToFp16(v));
  return v;
}

inline void StoreScalar(uint8_t* ptr, size_t idx, DataType dt, float v) {
  if (dt == DataType::kBFloat16) {
    reinterpret_cast<uint16_t*>(ptr)[idx] = FloatToBf16(v);
  } else if (dt == DataType::kFloat16) {
    reinterpret_cast<uint16_t*>(ptr)[idx] = FloatToFp16(v);
  } else if (dt == DataType::kFloat32) {
    reinterpret_cast<float*>(ptr)[idx] = v;
  } else {
    throw std::runtime_error("Unsupported dtype in qwen4_host_utils");
  }
}

inline size_t ElemBytes(DataType dt) {
  if (dt == DataType::kBFloat16 || dt == DataType::kFloat16) return 2;
  if (dt == DataType::kFloat32 || dt == DataType::kInt32) return 4;
  if (dt == DataType::kInt64 || dt == DataType::kFloat64) return 8;
  throw std::runtime_error("Unsupported dtype size in qwen4_host_utils");
}

inline std::vector<uint8_t> CopyD2HBytes(const void* dev_ptr, size_t nbytes,
                                         aclrtStream stream) {
  std::vector<uint8_t> host(nbytes);
  if (nbytes > 0) {
    aclrtSynchronizeStream(stream);
    aclrtMemcpy(host.data(), nbytes, dev_ptr, nbytes,
                ACL_MEMCPY_DEVICE_TO_HOST);
  }
  return host;
}

inline void CopyH2DBytes(void* dev_ptr, const void* host_ptr, size_t nbytes,
                         aclrtStream stream) {
  if (nbytes > 0) {
    aclrtMemcpy(dev_ptr, nbytes, host_ptr, nbytes, ACL_MEMCPY_HOST_TO_DEVICE);
  }
  (void)stream;
}

inline std::vector<int64_t> ReadIndices(const Tensor& idx, aclrtStream stream) {
  const size_t n = idx.numel();
  std::vector<int64_t> out(n);
  if (n == 0) return out;
  aclrtSynchronizeStream(stream);
  if (idx.dtype() == DataType::kInt64) {
    aclrtMemcpy(out.data(), n * sizeof(int64_t), idx.data(),
                n * sizeof(int64_t), ACL_MEMCPY_DEVICE_TO_HOST);
  } else {
    std::vector<int32_t> tmp(n);
    aclrtMemcpy(tmp.data(), n * sizeof(int32_t), idx.data(),
                n * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(tmp[i]);
  }
  return out;
}

}  // namespace infini::ops::ascend::qwen4

#endif
