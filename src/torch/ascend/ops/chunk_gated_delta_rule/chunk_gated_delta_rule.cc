#include "torch/ascend/ops/chunk_gated_delta_rule/chunk_gated_delta_rule.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "torch/storage_overlap.h"
#include "torch/stream_guard.h"
#include "torch/tensor_.h"

namespace infini::ops {

namespace {

constexpr auto kDevice = Device::Type::kAscend;

void CheckIndices(const Tensor& indices, size_t length, Device device,
                  const char* name) {
  TORCH_CHECK(indices.shape() == Tensor::Shape{length} &&
                  indices.IsContiguous() && indices.device() == device &&
                  (indices.dtype() == DataType::kInt32 ||
                   indices.dtype() == DataType::kInt64),
              name, " must be a contiguous int32 or int64 vector of length ",
              length, " on the input device");
}

const Tensor& CheckStateArguments(
    const Tensor& q, const std::optional<Tensor>& cu_seqlens,
    const std::optional<Tensor>& initial_state_indices,
    const std::optional<Tensor>& final_state_indices, bool has_final_state) {
  TORCH_CHECK(final_state_indices.has_value() != has_final_state,
              "Expected exactly one of `final_state` and `final_state_indices`");
  TORCH_CHECK(q.ndim() == 4, "`q` must have four dimensions");
  auto batch = q.shape()[0];
  if (cu_seqlens) {
    const auto length = cu_seqlens->numel();
    TORCH_CHECK(batch == 1 && length >= 2,
                "`cu_seqlens` requires packed input and at least two offsets");
    CheckIndices(*cu_seqlens, length, q.device(), "`cu_seqlens`");
    batch = length - 1;
  }
  if (initial_state_indices) {
    CheckIndices(*initial_state_indices, batch, q.device(),
                 "`initial_state_indices`");
  }
  if (final_state_indices) {
    CheckIndices(*final_state_indices, batch, q.device(),
                 "`final_state_indices`");
  }
  return q;
}

at::Tensor Wrap(const Tensor& tensor, const Tensor& layout, int device_index) {
  return ToAtenTensor<kDevice>(const_cast<void*>(tensor.data()), layout.shape(),
                               layout.strides(), layout.dtype(), device_index);
}

at::Tensor HostIndices(const std::optional<Tensor>& tensor,
                       const std::optional<Tensor>& layout, int device_index) {
  return tensor ? Wrap(*tensor, *layout, device_index).to(at::kCPU, at::kLong)
                : at::Tensor{};
}

at::Tensor PrepareQK(const at::Tensor& tensor, bool normalize, int64_t group) {
  auto values = tensor.to(at::kFloat);
  if (normalize) {
    values = values * (values.square().sum(-1, true) + 1e-6).rsqrt();
  }
  return values.repeat_interleave(group, 2).transpose(1, 2);
}

// Solve the dependencies inside one block, then carry only its final state.
at::Tensor ApplyChunk(const at::Tensor& q, const at::Tensor& k,
                      const at::Tensor& v, const at::Tensor& g,
                      const at::Tensor& beta, const at::Tensor& state,
                      at::Tensor out) {
  const auto prefix = g.cumsum(-1).exp();
  // Sum only gates in (column, row] to preserve small gates after a reset.
  const auto relative =
      g.unsqueeze(-1).expand({g.size(0), g.size(1), g.size(1)}).tril(-1)
          .cumsum(-2).exp();
  const auto kt = k.transpose(-1, -2);
  const auto lower = (at::bmm(k, kt) * relative * beta).tril(-1);
  const auto rhs = beta * (v - prefix.unsqueeze(-1) * at::bmm(k, state));
  const auto update = at::linalg_solve_triangular(
      lower, rhs, /*upper=*/false, /*left=*/true, /*unitriangular=*/true);
  out.copy_(prefix.unsqueeze(-1) * at::bmm(q, state) +
            at::bmm((at::bmm(q, kt) * relative).tril(), update));
  return prefix.select(1, -1).view({-1, 1, 1}) * state +
         at::bmm(kt, relative.select(1, -1).unsqueeze(-1) * update);
}

}  // namespace

Operator<ChunkGatedDeltaRule, Device::Type::kAscend, 1>::Operator(
    const Tensor q, const Tensor k, const Tensor v, const Tensor g,
    const Tensor beta, Tensor initial_state,
    const std::optional<Tensor> cu_seqlens,
    const std::optional<Tensor> initial_state_indices,
    const std::optional<Tensor> final_state_indices, Tensor out,
    std::optional<Tensor> final_state, bool use_qk_l2norm, size_t chunk_size)
    : ChunkGatedDeltaRule(
          CheckStateArguments(q, cu_seqlens, initial_state_indices,
                              final_state_indices, final_state.has_value()),
          k, v, g, beta, initial_state, cu_seqlens, initial_state_indices,
          final_state_indices, out, final_state, use_qk_l2norm, chunk_size) {}

void Operator<ChunkGatedDeltaRule, Device::Type::kAscend, 1>::operator()(
    const Tensor q, const Tensor k, const Tensor v, const Tensor g,
    const Tensor beta, Tensor initial_state,
    const std::optional<Tensor> cu_seqlens,
    const std::optional<Tensor> initial_state_indices,
    const std::optional<Tensor> final_state_indices, Tensor out,
    std::optional<Tensor> final_state, bool use_qk_l2norm,
    size_t chunk_size) const {
  const Views views{q,
                    k,
                    v,
                    g,
                    beta,
                    initial_state,
                    cu_seqlens,
                    initial_state_indices,
                    final_state_indices,
                    out,
                    final_state};
  CheckInvocation(views, use_qk_l2norm, chunk_size);
  TORCH_CHECK(chunk_size > 0, "The chunk size must be positive.");
  const int device_index = device_.index();
  const TorchStreamGuard<kDevice> guard{stream_, device_index};
  const at::NoGradGuard no_grad;

  const auto output = Wrap(out, *metadata_[9], device_index).transpose(1, 2);
  std::array<at::Tensor, 6> inputs;
  for (size_t i = 0; i < inputs.size(); ++i) {
    inputs[i] = Wrap(*views[i], *metadata_[i], device_index);
    TORCH_CHECK(!StorageSpansOverlap(output, inputs[i]),
                "`out` must not overlap an input tensor");
  }
  const auto& pool = inputs[5];
  const auto destination =
      final_state ? Wrap(*final_state, *metadata_[10], device_index) : pool;
  TORCH_CHECK(!final_state || !StorageSpansOverlap(output, destination),
              "`out` must not overlap `final_state`");

  const auto offsets_host = HostIndices(cu_seqlens, metadata_[6], device_index);
  const auto read_slots_host =
      HostIndices(initial_state_indices, metadata_[7], device_index);
  const auto write_slots_host =
      HostIndices(final_state_indices, metadata_[8], device_index);
  const auto* offsets =
      offsets_host.defined() ? offsets_host.const_data_ptr<int64_t>() : nullptr;
  const auto* read_slots = read_slots_host.defined()
                               ? read_slots_host.const_data_ptr<int64_t>()
                               : nullptr;
  const auto* write_slots = write_slots_host.defined()
                                ? write_slots_host.const_data_ptr<int64_t>()
                                : nullptr;
  const auto tokens = static_cast<int64_t>(T_);
  const auto pool_size = static_cast<int64_t>(pool_);
  const auto width = static_cast<int64_t>(std::min(chunk_size, T_));
  for (size_t sequence = 0; sequence < B_; ++sequence) {
    TORCH_CHECK(!offsets || (offsets[sequence] >= 0 &&
                             offsets[sequence] <= offsets[sequence + 1] &&
                             offsets[sequence + 1] <= tokens),
                "Invalid packed sequence boundaries.");
    const auto read =
        read_slots ? read_slots[sequence] : static_cast<int64_t>(sequence);
    TORCH_CHECK(read >= 0 && read < pool_size, "Invalid initial state slot.");
    TORCH_CHECK(!write_slots || (write_slots[sequence] >= 0 &&
                                 write_slots[sequence] < pool_size),
                "Invalid final state slot.");
  }

  const auto group = static_cast<int64_t>(Hv_ / Hk_);
  const auto query =
      PrepareQK(inputs[0], use_qk_l2norm, group) /
      std::sqrt(static_cast<double>(D_));
  const auto key =
      PrepareQK(inputs[1], use_qk_l2norm, group);
  const auto value = inputs[2].to(at::kFloat).transpose(1, 2);
  const auto gate = inputs[3].to(at::kFloat).transpose(1, 2);
  const auto weight = inputs[4].to(at::kFloat).transpose(1, 2);

  std::vector<at::Tensor> states;
  states.reserve(B_);
  for (size_t sequence = 0; sequence < B_; ++sequence) {
    const auto batch = offsets ? int64_t{0} : static_cast<int64_t>(sequence);
    const auto begin = offsets ? offsets[sequence] : int64_t{0};
    const auto end = offsets ? offsets[sequence + 1] : tokens;
    const auto read =
        read_slots ? read_slots[sequence] : static_cast<int64_t>(sequence);
    auto state = pool.select(0, read).transpose(-2, -1).to(at::kFloat);
    for (auto start = begin; start < end;) {
      const auto length = std::min(width, end - start);
      const auto slice = [&](const at::Tensor& tensor) {
        return tensor.select(0, batch).narrow(1, start, length);
      };
      state = ApplyChunk(slice(query), slice(key), slice(value), slice(gate),
                         slice(weight).unsqueeze(-1), state, slice(output));
      start += length;
    }
    auto final = state.transpose(-2, -1);
    states.push_back(begin == end ? final.clone() : final);
  }

  // Gather every initial state before any write, including swapped pool slots.
  for (size_t sequence = 0; sequence < B_; ++sequence) {
    const auto slot =
        write_slots ? write_slots[sequence] : static_cast<int64_t>(sequence);
    destination.select(0, slot).copy_(states[sequence]);
  }
}

}  // namespace infini::ops
