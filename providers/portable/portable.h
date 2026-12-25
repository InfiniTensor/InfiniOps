#pragma once

#include <infini/ops/source_provider.h>
#include <infini/rt/extensions.h>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace infini::ops::portable {
namespace rt = infini::rt::runtime;
using Index = std::int64_t;
using Real = long double;
constexpr std::size_t max_elements = 1 << 18;
constexpr std::size_t max_work = 1 << 24;

inline bool detached(const Context &ctx) {
  int current = -1;
  if (infini::rt::runtime_device_type() != ctx.device.type() ||
      rt::GetDevice(&current) != rt::kSuccess || current != ctx.device.index())
    return false;
  if (!rt::GetExtensionCapabilities().capture_query)
    return true;
  rt::CaptureState state{};
  return rt::StreamGetCaptureState(static_cast<rt::Stream>(ctx.stream), &state) == rt::kSuccess &&
         state == rt::CaptureState::Detached;
}

inline bool constant(const Tensor &t) {
  return std::all_of(t.strides().begin(), t.strides().end(), [](auto s) { return !s; });
}

inline bool floating(DataType t) {
  return t == DataType::kFloat16 || t == DataType::kBFloat16 || t == DataType::kFloat32 ||
         t == DataType::kFloat64;
}

inline std::size_t axis(Index d, const Tensor &x) { return d < 0 ? d + x.ndim() : d; }

inline std::size_t product(const Tensor &x, std::size_t from) {
  std::size_t n = 1;
  for (auto d = from; d < x.ndim(); ++d)
    n *= x.size(d);
  return n;
}

// Gather only logical elements. A strided output may share its padding with
// unrelated data, so copying a whole bounding box back is not safe.
class Buffer {
  const Tensor &tensor_;
  std::vector<unsigned char> bytes_;
  std::size_t width_;

  void transfer(bool upload) {
    if (bytes_.empty())
      return;
    auto *ptr = static_cast<unsigned char *>(const_cast<void *>(tensor_.data()));
    const bool host = tensor_.device().type() == Device::Type::kCpu;
    const auto count = bytes_.size() / width_;
    const auto chunk = tensor_.IsContiguous() ? count : std::size_t{1};
    for (std::size_t i = 0; i < count; i += chunk) {
      void *to = bytes_.data() + i * width_;
      void *from = ptr + detail::strided_offset(tensor_, i) * width_;
      if (upload)
        std::swap(to, from);
      if (host)
        std::memcpy(to, from, chunk * width_);
      else if (rt::Memcpy(to, from, chunk * width_,
                          upload ? rt::kMemcpyHostToDevice : rt::kMemcpyDeviceToHost) != rt::kSuccess)
        throw std::runtime_error("portable tensor transfer failed");
    }
  }
  template <class T> T load(std::size_t i) const {
    T x;
    std::memcpy(&x, bytes_.data() + i * width_, sizeof(x));
    return x;
  }
  template <class T> void store(std::size_t i, T value) {
    std::memcpy(bytes_.data() + i * width_, &value, sizeof(value));
  }
  template <class T> void integer(std::size_t i, Real x) {
    const Real v = std::trunc(x);
    const auto end = std::ldexp(1.L, std::numeric_limits<T>::digits);
    if (!(v >= (std::is_signed_v<T> ? -end : 0) && v < end))
      throw std::range_error("integer result out of range");
    store<T>(i, static_cast<T>(v));
  }

public:
  bool writable, dirty = false;
  Buffer(const Tensor &t, std::string_view access)
      : tensor_(t), width_(t.element_size()), writable(access != "read") {
    const auto size = !writable && t.numel() && constant(t) ? 1 : t.numel();
    bytes_.resize(size * width_);
    if (access != "write")
      transfer(false);
  }
  void commit() {
    if (dirty)
      transfer(true);
  }
  std::size_t size() const { return tensor_.numel(); }
  Real operator[](std::size_t i) const {
    if (i >= size())
      throw std::out_of_range("portable read outside tensor");
    if (bytes_.size() == width_)
      i = 0;
    switch (tensor_.dtype()) {
    case DataType::kFloat16:
      return load<infini::rt::Float16>(i).ToFloat();
    case DataType::kBFloat16:
      return load<infini::rt::BFloat16>(i).ToFloat();
    case DataType::kFloat32:
      return load<float>(i);
    case DataType::kFloat64:
      return load<double>(i);
    case DataType::kBool:
      return load<bool>(i);
    case DataType::kInt8:
      return load<int8_t>(i);
    case DataType::kInt16:
      return load<int16_t>(i);
    case DataType::kInt32:
      return load<int32_t>(i);
    case DataType::kInt64:
      return load<int64_t>(i);
    case DataType::kUInt8:
      return load<uint8_t>(i);
    case DataType::kUInt16:
      return load<uint16_t>(i);
    case DataType::kUInt32:
      return load<uint32_t>(i);
    case DataType::kUInt64:
      return load<uint64_t>(i);
    default:
      throw std::invalid_argument("unsupported portable input");
    }
  }
  void set(std::size_t i, Real x) {
    if (!writable || i >= size())
      throw std::out_of_range("invalid portable write");
    dirty = true;
    switch (tensor_.dtype()) {
    case DataType::kFloat16:
      return store(i, infini::rt::Float16::FromFloat(float(x)));
    case DataType::kBFloat16:
      return store(i, infini::rt::BFloat16::FromFloat(float(x)));
    case DataType::kFloat32:
      return store<float>(i, x);
    case DataType::kFloat64:
      return store<double>(i, x);
    case DataType::kBool:
      return store<bool>(i, x != 0);
    case DataType::kInt8:
      return integer<int8_t>(i, x);
    case DataType::kInt16:
      return integer<int16_t>(i, x);
    case DataType::kInt32:
      return integer<int32_t>(i, x);
    case DataType::kInt64:
      return integer<int64_t>(i, x);
    case DataType::kUInt8:
      return integer<uint8_t>(i, x);
    case DataType::kUInt16:
      return integer<uint16_t>(i, x);
    case DataType::kUInt32:
      return integer<uint32_t>(i, x);
    case DataType::kUInt64:
      return integer<uint64_t>(i, x);
    default:
      throw std::invalid_argument("unsupported portable output");
    }
  }
};

class Frame {
  std::map<const Tensor *, Buffer> slots_;

public:
  void add(const Tensor &x, std::string_view access) { slots_.try_emplace(&x, x, access); }
  Buffer &operator[](const Tensor &x) { return slots_.at(&x); }
  Real optional(const std::optional<Tensor> &x, std::size_t i, Real otherwise) {
    return x ? (*this)[*x][i] : otherwise;
  }
  void commit() {
    for (auto &item : slots_)
      item.second.commit();
  }
};

template <class C> struct Operation {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static constexpr bool large_broadcast = false;
  static bool accepts(const Args &, const Attrs &) { return true; }
};
template <class C, class Logic> struct Kernel final : sdk::Implementation<C> {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!detached(ctx))
      return Support::No("portable execution requires a detached owning stream");
    bool valid = true;
    std::size_t remaining = max_elements;
    C::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view access) {
      const auto n = Logic::large_broadcast && access == "read" && constant(t) ? 1 : t.numel();
      if (n > remaining || (!t.IsContiguous() && n > 4096) ||
          std::any_of(t.strides().begin(), t.strides().end(), [](auto s) { return s < 0; }))
        valid = false;
      else
        remaining -= n;
    });
    if (!valid || !Logic::accepts(a, v))
      return Support::No("outside portable implementation domain");
    return Support::Yes();
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (rt::StreamSynchronize(static_cast<rt::Stream>(ctx.stream)) != rt::kSuccess)
      throw std::runtime_error("portable execution could not synchronize stream");
    Frame frame;
    C::visit_tensors(
        a, [&](const char *, const Tensor &t, std::string_view access) { frame.add(t, access); });
    Logic::compute(frame, a, v);
    frame.commit();
  }
};
template <class C, class Logic> void install(sdk::Registry &registry, const char *name) {
  constexpr auto device = INFINIOPS_PORTABLE_DEVICE;
  if (!registry.has_implementation<C>(device))
    return;
  auto p = sdk::source::make_provider<Kernel<C, Logic>>(std::string("portable.host.") + name);
  p.device = device;
  // Diagnostic kernels are explicit-only. A rejected device call must remain visible.
  registry.add_variant(std::move(p));
}
} // namespace infini::ops::portable
