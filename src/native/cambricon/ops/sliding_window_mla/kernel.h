#ifndef INFINI_OPS_CAMBRICON_SLIDING_WINDOW_MLA_KERNEL_H_
#define INFINI_OPS_CAMBRICON_SLIDING_WINDOW_MLA_KERNEL_H_

#include <cmath>

#include "base/sliding_window_mla.h"
#include "native/cambricon/common.h"

namespace infini::ops {

void CambriconSlidingWindowMlaLaunch(
    cnrtQueue_t queue, int cores, int clusters, const Tensor& q,
    const Tensor& kv, const Tensor& sink, const Tensor& query_positions,
    const std::optional<Tensor>& key_positions, int64_t window,
    double softmax_scale, const std::vector<double>& inverse_frequencies,
    Tensor& out);

template <>
class Operator<SlidingWindowMla, Device::Type::kCambricon>
    : public SlidingWindowMla {
 public:
  bool capture_safe() const override { return true; }

  static bool supports(const Tensor q, const Tensor kv, const Tensor sink,
                       const Tensor query_positions,
                       const std::optional<Tensor> key_positions,
                       int64_t window, double softmax_scale,
                       const std::vector<double> inverse_frequencies,
                       const Tensor out) {
    const auto is_position = [&](const Tensor& tensor, size_t length) {
      return tensor.device() == q.device() && tensor.ndim() == 1 &&
             tensor.size(0) == length && tensor.IsContiguous() &&
             (tensor.dtype() == DataType::kInt32 ||
              tensor.dtype() == DataType::kInt64);
    };
    const auto is_activation = [](DataType type) {
      return type == DataType::kBFloat16 || type == DataType::kFloat16 ||
             type == DataType::kFloat32;
    };
    if (q.device().type() != Device::Type::kCambricon ||
        q.device().index() < 0 || q.ndim() != 4 || kv.ndim() != 4 ||
        q.numel() == 0 || kv.numel() == 0 || out.shape() != q.shape() ||
        !is_activation(q.dtype()) || kv.dtype() != q.dtype() ||
        out.dtype() != q.dtype() || !is_activation(sink.dtype()) ||
        kv.device() != q.device() || out.device() != q.device() ||
        sink.device() != q.device() || !q.IsContiguous() ||
        !kv.IsContiguous() || !out.IsContiguous() || !sink.IsContiguous() ||
        sink.ndim() != 1 || window <= 0 || !std::isfinite(softmax_scale) ||
        softmax_scale <= 0.0 ||
        !std::isfinite(static_cast<float>(softmax_scale)))
      return false;

    const bool per_request_decode =
        !key_positions && q.size(1) == 1 &&
        query_positions.device() == q.device() &&
        query_positions.shape() == Tensor::Shape{q.size(0), 1} &&
        query_positions.IsContiguous() &&
        (query_positions.dtype() == DataType::kInt32 ||
         query_positions.dtype() == DataType::kInt64);
    const size_t head_dim = q.size(3);
    if (head_dim < 128 || head_dim > 512 || head_dim % 128 != 0 ||
        kv.size(0) != q.size(0) || kv.size(3) != head_dim ||
        q.size(2) % kv.size(2) != 0 || sink.size(0) != q.size(2) ||
        inverse_frequencies.size() > 64 ||
        inverse_frequencies.size() > head_dim / 2 ||
        (!per_request_decode && !is_position(query_positions, q.size(1))) ||
        (key_positions &&
         (!is_position(*key_positions, kv.size(1)) || kv.size(1) > 8192)))
      return false;

    return std::all_of(inverse_frequencies.begin(), inverse_frequencies.end(),
                       [](double freq) {
                         return std::isfinite(static_cast<float>(freq)) &&
                                freq >= 0.0;
                       });
  }

  Operator(const Tensor q, const Tensor kv, const Tensor sink,
           const Tensor query_positions,
           const std::optional<Tensor> key_positions, int64_t window,
           double softmax_scale, const std::vector<double> inverse_frequencies,
           Tensor out)
      : SlidingWindowMla(q, kv, sink, query_positions, key_positions, window,
                         softmax_scale, inverse_frequencies, out),
        device_(q.device()) {
    CNRT_CHECK(cnrtDeviceGetAttribute(&cores_, cnrtAttrMcorePerCluster,
                                      device_.index()));
    CNRT_CHECK(cnrtDeviceGetAttribute(&clusters_, cnrtAttrClusterCount,
                                      device_.index()));
  }

  void operator()(const Tensor q, const Tensor kv, const Tensor sink,
                  const Tensor query_positions,
                  const std::optional<Tensor> key_positions, int64_t window,
                  double softmax_scale,
                  const std::vector<double> inverse_frequencies,
                  Tensor out) const override {
    if (q.device() != device_ ||
        !supports(q, kv, sink, query_positions, key_positions, window,
                  softmax_scale, inverse_frequencies, out) ||
        !q.data() || !kv.data() || !sink.data() || !query_positions.data() ||
        (key_positions && !key_positions->data()) || !out.data())
      throw std::invalid_argument(
          "Invalid Cambricon DeepSeek V4 sliding-window attention arguments");
    CambriconSlidingWindowMlaLaunch(static_cast<cnrtQueue_t>(stream_), cores_,
                                    clusters_, q, kv, sink, query_positions,
                                    key_positions, window, softmax_scale,
                                    inverse_frequencies, out);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};

}  // namespace infini::ops
#endif
