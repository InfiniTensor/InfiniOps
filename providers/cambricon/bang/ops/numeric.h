#pragma once
#include "device.h"

// Strides are in elements, with data already pointing at the view origin.
enum BangStorage { kBangF32, kBangF64, kBangF16, kBangBF16, kBangI32, kBangI64, kBangU32, kBangU64, kBangI8, kBangU8, kBangI16, kBangU16, kBangBYTE, kBangINVALID };
struct BangArray {
  void *data;
  BangStorage type;
  int rank, shape[5], stride[5];
};

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_func__ int physical(const BangArray &v, int i) {
  int offset = 0;
  for (int d = v.rank - 1; d >= 0; --d) {
    offset += (i % v.shape[d]) * v.stride[d];
    i /= v.shape[d];
  }
  return offset;
}
__mlu_func__ float round_storage(float value, BangStorage type) {
  if (type == kBangF16) return float(half(value));
  if (type == kBangBF16) return unpack_bf16(pack_bf16(value));
  return value;
}
__mlu_func__ float load(const BangArray &v, int i) {
  const int j = physical(v, i);
  if (v.type == kBangF16) return float(static_cast<const half *>(v.data)[j]);
  if (v.type == kBangBF16) return unpack_bf16(static_cast<const unsigned short *>(v.data)[j]);
  return static_cast<const float *>(v.data)[j];
}
__mlu_func__ void store(const BangArray &v, int i, float x) {
  const int j = physical(v, i);
  if (v.type == kBangF16) static_cast<half *>(v.data)[j] = half(x);
  else if (v.type == kBangBF16) static_cast<unsigned short *>(v.data)[j] = pack_bf16(x);
  else static_cast<float *>(v.data)[j] = x;
}
// Inspect both words before narrowing. An invalid ID cannot index storage.
__mlu_func__ int read_index(const BangArray &v, int i, int n, bool wrap = false) {
  const auto *p = static_cast<const unsigned *>(v.data);
  const int j = physical(v, i);
  if (v.type == kBangI8 || v.type == kBangU8 || v.type == kBangI16 || v.type == kBangU16) {
    int id = v.type == kBangI8 ? int(static_cast<const signed char *>(v.data)[j]) :
             v.type == kBangU8 ? int(static_cast<const unsigned char *>(v.data)[j]) :
             v.type == kBangI16 ? int(static_cast<const short *>(v.data)[j]) :
                                  int(static_cast<const unsigned short *>(v.data)[j]);
    if (wrap && id < 0) id += n;
    return 0 <= id && id < n ? id : -1;
  }
  const bool wide = v.type == kBangI64 || v.type == kBangU64;
  const int lo = int(p[wide ? 2 * j : j]);
  if (lo >= 0 && lo < n && (!wide || !p[2*j+1])) return lo;
  if (wrap && lo < 0 && lo >= -n && (v.type == kBangI32 || (v.type == kBangI64 && p[2*j+1] == ~0u)))
    return n + lo;
  return -1;
}
} // namespace
#else
namespace {
inline BangStorage storage_type(const Tensor &t) {
  switch (t.dtype()) {
    case DataType::kFloat32: return kBangF32;
    case DataType::kFloat64: return kBangF64;
    case DataType::kFloat16: return kBangF16;
    case DataType::kBFloat16: return kBangBF16;
    case DataType::kInt8: return kBangI8;
    case DataType::kUInt8: return kBangU8;
    case DataType::kInt16: return kBangI16;
    case DataType::kUInt16: return kBangU16;
    case DataType::kInt32: return kBangI32;
    case DataType::kInt64: return kBangI64;
    case DataType::kUInt32: return kBangU32;
    case DataType::kUInt64: return kBangU64;
    default: return t.element_size() == 1 ? kBangBYTE : kBangINVALID;
  }
}
inline bool floating(const Tensor &t) {
  return storage_type(t) == kBangF32 || storage_type(t) == kBangF16 || storage_type(t) == kBangBF16;
}
inline BangArray array_of(const Tensor &t, const Tensor *broadcast = nullptr) {
  BangArray a{};
  a.data = output_of(t);
  a.type = storage_type(t);
  const auto &shape = broadcast ? *broadcast : t;
  a.rank = shape.ndim();
  const int pad = a.rank - int(t.ndim());
  for (int d = 0; d < a.rank; ++d) {
    a.shape[d] = shape.size(d);
    a.stride[d] = d < pad || t.size(d - pad) == 1 ? 0 : t.stride(d - pad);
  }
  return a;
}
inline BangArray array_of(const std::optional<Tensor> &t) {
  return t ? array_of(*t) : BangArray{};
}

template<class C> struct Numeric : sdk::Implementation<C> {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static Support domain(const Context &ctx, const Args &a, bool floats_only = true) {
    bool ok = active_queue(ctx);
    C::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
      ok = ok && t.device() == ctx.device && (floats_only ? floating(t) : storage_type(t) != kBangINVALID)
           && t.ndim() <= 5 && t.numel() <= (1u << 22);
      if (!ok) return;
      std::int64_t last = 0;
      for (std::size_t d = 0; d < t.ndim(); ++d) {
        const auto s = t.stride(d);
        if (t.size(d) > INT32_MAX || s < 0 || s > INT32_MAX) { ok = false; return; }
        if (t.size(d)) last += (std::int64_t(t.size(d)) - 1) * s;
        if (last > INT32_MAX / 2) { ok = false; return; }
      }
    });
    return ok ? Support::Yes() : Support::No("BANG requires supported device storage with bounded strides");
  }
};
} // namespace
#endif
