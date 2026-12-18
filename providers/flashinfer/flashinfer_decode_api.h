#pragma once
#include <stdint.h>

// Optional native SM80 decode provider. All pointers and work belong to one
// worker/device/stream. No C++ objects or exceptions cross the plugin ABI.
struct FiDecodeTensor {
  void* data;
  int64_t shape[4], stride[4];
};
struct FiDecodeApi {
  const char* (*open)(void** module, const char* artifact, int device);
  void (*close)(void* module);
  const char* (*create)(void** slot, void* module, void* stream, int rows,
                        int q_heads, int kv_heads, int page, int capacity);
  void (*destroy)(void* slot);
  // CPU arrays: rows+1 offsets, offsets[rows] physical IDs, rows lengths.
  // fixed=true also requires launch geometry identical to the first plan.
  const char* (*prepare)(void* slot, const int32_t* offsets, const int32_t* ids,
                         const int32_t* last, bool fixed);
  const char* (*run)(void* slot, FiDecodeTensor q, FiDecodeTensor k,
                     FiDecodeTensor v, FiDecodeTensor out, double scale);
};
extern "C" const FiDecodeApi* infini_flashinfer_decode_v1();
