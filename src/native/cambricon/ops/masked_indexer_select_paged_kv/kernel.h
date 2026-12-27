#pragma once

#include <dlfcn.h>

#include <climits>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "base/masked_indexer_select_paged_kv.h"
#include "native/cambricon/cnnl_utils.h"
#include "native/cambricon/cnrt_utils.h"
#include "native/cambricon/common.h"

namespace infini::ops {

void CambriconIndexerScoresLaunch(cnrtQueue_t queue, int cores, int clusters,
                                  Tensor query, Tensor k_cache, Tensor weights,
                                  Tensor blocks, std::optional<Tensor> offsets,
                                  Tensor positions, int64_t topk, float scale,
                                  int64_t ratio, Tensor scores, Tensor lengths);

void CambriconIndexerMetadata(cnrtQueue_t queue, int cores, int clusters,
                              const Tensor& positions, size_t width,
                              int32_t* logical_table, int32_t* context_lens);

template <>
class Operator<MaskedIndexerSelectPagedKv, Device::Type::kCambricon>
    : public MaskedIndexerSelectPagedKv {
 public:
  static bool supports(Tensor query, Tensor cache, Tensor weights,
                       Tensor blocks, std::optional<Tensor> offsets,
                       Tensor positions, int64_t topk, double scale,
                       Tensor indices, Tensor lengths, int64_t ratio,
                       const std::optional<Tensor> logical_table,
                       const std::optional<Tensor> contexts) {
    const auto device = query.device();
    if (device.type() != Device::Type::kCambricon || device.index() < 0 ||
        query.ndim() != 3 || query.size(1) != 64 || query.size(2) != 128 ||
        cache.ndim() != 3 || cache.size(2) != 128 || cache.size(1) == 0 ||
        cache.size(1) % 64 || blocks.ndim() != 2 ||
        blocks.size(1) > INT_MAX / cache.size(1) ||
        !std::isfinite(static_cast<float>(scale)) || scale <= 0 || topk <= 0 ||
        topk > 512 || ratio != 4) {
      return false;
    }
    const auto usable = [device](const Tensor& t) {
      return t.device() == device && t.IsContiguous() && t.data() && t.numel();
    };
    for (const auto& t :
         {query, cache, weights, blocks, positions, indices, lengths})
      if (!usable(t)) return false;
    const auto rows = query.size(0), requests = blocks.size(0);
    if (logical_table.has_value() != contexts.has_value()) return false;
    if (logical_table &&
        (offsets || cache.size(1) != 64 || blocks.size(1) > INT_MAX / 256 ||
         !usable(*logical_table) || !usable(*contexts) ||
         logical_table->shape() != blocks.shape() ||
         contexts->shape() != positions.shape() ||
         logical_table->dtype() != DataType::kInt32 ||
         contexts->dtype() != DataType::kInt32))
      return false;
    return rows <= INT_MAX && query.dtype() == DataType::kBFloat16 &&
           cache.dtype() == query.dtype() && weights.dtype() == query.dtype() &&
           weights.shape() == Tensor::Shape{rows, 64} &&
           blocks.dtype() == DataType::kInt32 &&
           positions.shape() == Tensor::Shape{rows} &&
           (positions.dtype() == DataType::kInt32 ||
            positions.dtype() == DataType::kInt64) &&
           indices.dtype() == DataType::kInt32 &&
           lengths.dtype() == DataType::kInt32 &&
           indices.shape() == Tensor::Shape{rows, static_cast<size_t>(topk)} &&
           lengths.shape() == Tensor::Shape{rows} &&
           (offsets
                ? usable(*offsets) && offsets->dtype() == DataType::kInt32 &&
                      offsets->shape() == Tensor::Shape{requests + 1}
                : requests == rows);
  }

  Operator(Tensor query, Tensor cache, Tensor weights, Tensor blocks,
           std::optional<Tensor> offsets, Tensor positions, int64_t topk,
           double scale, Tensor indices, Tensor lengths, int64_t ratio,
           const std::optional<Tensor> logical_table,
           const std::optional<Tensor> contexts)
      : MaskedIndexerSelectPagedKv(query, cache, weights, blocks, offsets,
                                   positions, topk, scale, indices, lengths,
                                   ratio, logical_table, contexts),
        device_(query.device()) {
    if (!supports(query, cache, weights, blocks, offsets, positions, topk,
                  scale, indices, lengths, ratio, logical_table, contexts))
      throw std::invalid_argument("Unsupported Cambricon paged indexer");
    rows_ = query.size(0);
    topk_ = topk;
    columns_ =
        std::max(static_cast<size_t>(topk), blocks.size(1) * cache.size(1));
    cnrt_utils::GetLaunchConfig(device_, &cores_, &clusters_);
    if (!offsets && cache.size(1) == 64 && topk == 512) {
      vendor_indexer_ = GetVendorIndexer();
      if (vendor_indexer_) {
        shared_metadata_ = logical_table.has_value();
        vendor_width_ = blocks.size(1);
        return;
      }
    }
    handle_ = cnnl_utils::CreateHandle();
    score_desc_ = MakeDescriptor(columns_, DataType::kFloat32);
    value_desc_ = MakeDescriptor(topk_, DataType::kFloat32);
    index_desc_ = MakeDescriptor(topk_, DataType::kInt32);
    Check(cnnlGetTopKTensorWorkspaceSize(handle_.get(), score_desc_.get(),
                                         topk_, 1, true, value_desc_.get(),
                                         index_desc_.get(), &topk_workspace_));
  }

  bool capture_safe() const override { return true; }
  size_t workspace_size_in_bytes() const override {
    if (vendor_indexer_)
      return shared_metadata_ ? 0 : BufferBytes(vendor_width_) + BufferBytes(1);
    return BufferBytes(columns_) + BufferBytes(topk_) + topk_workspace_;
  }

  void operator()(Tensor query, Tensor cache, Tensor weights, Tensor blocks,
                  std::optional<Tensor> offsets, Tensor positions, int64_t topk,
                  double scale, Tensor indices, Tensor lengths, int64_t ratio,
                  const std::optional<Tensor> logical_table,
                  const std::optional<Tensor> contexts) const override {
    if (!supports(query, cache, weights, blocks, offsets, positions, topk,
                  scale, indices, lengths, ratio, logical_table, contexts) ||
        query.device() != device_ || query.size(0) != rows_ || topk != topk_ ||
        std::max(static_cast<size_t>(topk), blocks.size(1) * cache.size(1)) !=
            columns_ ||
        (workspace_ && workspace_size_in_bytes_ < workspace_size_in_bytes()))
      throw std::invalid_argument(
          "Cambricon paged indexer prepared operands changed");
    if (!workspace_ && !local_workspace_ && workspace_size_in_bytes() != 0)
      local_workspace_ =
          cnrt_utils::AllocateDeviceBuffer(workspace_size_in_bytes());
    auto* work = static_cast<std::byte*>(workspace_ ? workspace_
                                                    : local_workspace_.get());
    auto queue = static_cast<cnrtQueue_t>(stream_);
    if (vendor_indexer_) {
      if (logical_table.has_value() != shared_metadata_ || offsets ||
          blocks.size(1) != vendor_width_ || cache.size(1) != 64)
        throw std::invalid_argument(
            "Cambricon vendor indexer operands changed");
      const auto* logical =
          shared_metadata_ ? static_cast<const int32_t*>(logical_table->data())
                           : reinterpret_cast<const int32_t*>(work);
      const auto* context = shared_metadata_
                                ? static_cast<const int32_t*>(contexts->data())
                                : reinterpret_cast<const int32_t*>(
                                      work + BufferBytes(vendor_width_));
      if (!shared_metadata_) {
        CambriconIndexerMetadata(
            queue, cores_, clusters_, positions, vendor_width_,
            reinterpret_cast<int32_t*>(work),
            reinterpret_cast<int32_t*>(work + BufferBytes(vendor_width_)));
      }
      const void* operands[]{query.data(),   cache.data(),  weights.data(),
                             blocks.data(),  logical,       context,
                             indices.data(), lengths.data()};
      const int64_t geometry[]{static_cast<int64_t>(rows_),
                               static_cast<int64_t>(cache.size(0)),
                               static_cast<int64_t>(cache.size(1)),
                               static_cast<int64_t>(vendor_width_),
                               topk,
                               1};
      const auto rc = vendor_indexer_(queue, operands, geometry,
                                      device_.index(), scale, ratio);
      if (rc != 0) throw std::runtime_error("Cambricon vendor indexer failed");
      return;
    }
    auto* values = work + BufferBytes(columns_);
    auto* scratch = values + BufferBytes(topk_);
    const Tensor scores(work, {rows_, columns_}, DataType::kFloat32, device_);
    CambriconIndexerScoresLaunch(queue, cores_, clusters_, query, cache,
                                 weights, blocks, offsets, positions, topk,
                                 scale, ratio, scores, lengths);
    Check(cnnlSetQueue(handle_.get(), queue));
    Check(cnnlTopKTensor_v3(handle_.get(), score_desc_.get(), work, topk_, 1,
                            true, true, true, scratch, topk_workspace_,
                            value_desc_.get(), values, index_desc_.get(),
                            indices.data()));
  }

 private:
  using VendorIndexer = int (*)(void*, const void**, const int64_t*, int,
                                double, int64_t);

  static VendorIndexer GetVendorIndexer() {
    static const auto fn = [] {
      const auto* path = std::getenv("INFINIOPS_CAMBRICON_TMO_LIBRARY");
      const auto* enabled = std::getenv("INFINILM_DSV4_TMO_INDEXER");
      if (!path || !*path || !enabled || std::string(enabled) != "1")
        return VendorIndexer{};
      // Graph executions may outlive operator construction and dispatch.
      auto* handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
      if (!handle) return VendorIndexer{};
      return reinterpret_cast<VendorIndexer>(
          dlsym(handle, "infiniops_cambricon_masked_indexer_select_paged_kv"));
    }();
    return fn;
  }

  static void Check(cnnlStatus_t status) {
    if (status != CNNL_STATUS_SUCCESS)
      throw std::runtime_error(std::string("Cambricon paged indexer: ") +
                               cnnlGetErrorString(status));
  }

  size_t BufferBytes(size_t cols) const {
    return (rows_ * cols * sizeof(float) + 127) & ~size_t{127};
  }

  cnnl_utils::TensorDescriptor MakeDescriptor(size_t columns,
                                              DataType dtype) const {
    return cnnl_utils::MakeTensorDescriptor(
        dtype, {rows_, columns}, {static_cast<ptrdiff_t>(columns), 1});
  }

  Device device_;
  size_t rows_{}, columns_{};
  int topk_{}, cores_{}, clusters_{};
  size_t topk_workspace_{};
  bool shared_metadata_{};
  size_t vendor_width_{};
  VendorIndexer vendor_indexer_{};
  cnnl_utils::Handle handle_;
  cnnl_utils::TensorDescriptor score_desc_, value_desc_, index_desc_;
  mutable cnrt_utils::DeviceBuffer local_workspace_;
};

}  // namespace infini::ops
