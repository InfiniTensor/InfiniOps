#include <mutex>
#include <stdexcept>
#include <unordered_map>

#include "base/musa_fused_allreduce_residual_rms_norm_no_raw.h"

namespace infini::ops::peer_rms {
namespace {
std::mutex guard;
std::unordered_map<int64_t, Group> groups;
int64_t next_id = 0;
void Release(const int64_t* key) {
  std::lock_guard<std::mutex> lock(guard);
  groups.erase(*key);
  delete key;
}
std::shared_ptr<const int64_t> RegisterImpl(int64_t group, int rank,
                                            Tensor signals,
                                            bool defer_release) {
  if (group <= 0 || rank < 0 || rank >= 8 ||
      signals.device().type() != Device::Type::kMoore || !signals.data() ||
      !signals.IsContiguous() || signals.dtype() != DataType::kInt32 ||
      signals.shape() != Tensor::Shape{kSignalWords} ||
      reinterpret_cast<uintptr_t>(signals.data()) % alignof(int32_t))
    throw std::invalid_argument("Invalid peer RMS registration");
  auto id = std::shared_ptr<int64_t>(new int64_t(0), Release);
  std::lock_guard<std::mutex> lock(guard);
  *id = ++next_id;
  groups.emplace(*id, Group{group, rank, signals, defer_release});
  return id;
}

}  // namespace

std::shared_ptr<const int64_t> Register(int64_t group, int rank,
                                        Tensor signals) {
  return RegisterImpl(group, rank, signals, false);
}

std::shared_ptr<const int64_t> RegisterDeferred(int64_t group, int rank,
                                                Tensor signals) {
  return RegisterImpl(group, rank, signals, true);
}

Group Lookup(int64_t comm_id, Device device) {
  std::lock_guard<std::mutex> lock(guard);
  auto it = groups.find(comm_id);
  if (it == groups.end() || it->second.signals.device() != device)
    throw std::invalid_argument(
        "Unregistered peer RMS communicator on this device");
  return it->second;
}
}  // namespace infini::ops::peer_rms
