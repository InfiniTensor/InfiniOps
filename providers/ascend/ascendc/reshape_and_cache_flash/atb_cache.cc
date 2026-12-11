#include <infini/ops/contracts/reshape_and_cache_flash.h>

#include "aclrtlaunch_infini_normalize_slots.h"
#include <aclnnop/aclnn_copy.h>
#include <atb/atb_infer.h>
#include <atb/context.h>
#include <atb/operation.h>

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace infini::ops::ascend::cache {
namespace {
using Args = contracts::ReshapeAndCacheFlash::Args;
constexpr int64_t tokens = 2560, heads = 8, width = 128;
constexpr int64_t row = heads * width, packed_pitch = 56 * width;
constexpr int64_t logical_page = 256, physical_page = 64;
constexpr uint64_t value_bytes = tokens * row * sizeof(uint16_t);

void check(int status, const char *what) {
  if (status != 0)
    throw std::runtime_error(std::string("Ascend ATB KV: ") + what + " (" +
                             std::to_string(status) + ")");
}

bool eligible(const Args &args) {
  const auto blocks = args.key_cache.size(0);
  return args.key.dtype() == DataType::kBFloat16 &&
         args.key.size(0) == tokens && args.value.size(0) == tokens &&
         args.slot_mapping.size(0) == tokens &&
         args.key.size(1) == heads && args.key.size(2) == width &&
         args.key.IsContiguous() && args.key_cache.IsContiguous() &&
         args.value_cache.IsContiguous() && args.key_cache.size(1) == logical_page &&
         blocks > 0 && blocks <= std::numeric_limits<int32_t>::max() / logical_page &&
         (args.value.stride(0) == row || args.value.stride(0) == packed_pitch) &&
         args.value.stride(1) == width && args.value.stride(2) == 1;
}

struct Buffer {
  ~Buffer() { if (address) (void)aclrtFree(address); }
  Buffer() = default;
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  void reserve(uint64_t size) {
    if (size <= bytes)
      return;
    if (address)
      check(aclrtFree(address), "free completed workspace");
    address = nullptr;
    bytes = 0;
    check(aclrtMalloc(&address, size, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate workspace");
    bytes = size;
  }
  void *address = nullptr;
  uint64_t bytes = 0;
};

atb::Tensor descriptor(aclDataType dtype, std::initializer_list<int64_t> shape,
                       const void *data, uint64_t size) {
  atb::Tensor tensor{};
  tensor.desc.dtype = dtype;
  tensor.desc.format = ACL_FORMAT_ND;
  tensor.desc.shape.dimNum = shape.size();
  std::copy(shape.begin(), shape.end(), tensor.desc.shape.dims);
  tensor.deviceData = const_cast<void *>(data);
  tensor.dataSize = size;
  return tensor;
}

// One writer and its scratch stay unavailable while the completion event is pending.
class Lane {
public:
  ~Lane() {
    if (copy_) (void)aclDestroyAclOpExecutor(copy_);
    if (copy_src_) (void)aclDestroyTensor(copy_src_);
    if (copy_dst_) (void)aclDestroyTensor(copy_dst_);
    if (writer_) (void)atb::DestroyOperation(writer_);
    if (atb_context_) (void)atb::DestroyContext(atb_context_);
    if (done_) (void)aclrtDestroyEvent(done_);
  }

  bool ready() {
    if (failed_)
      return false;
    if (pending_) {
      aclrtEventRecordedStatus status{};
      check(aclrtQueryEventStatus(done_, &status), "query completion event");
      pending_ = status != ACL_EVENT_RECORDED_STATUS_COMPLETE;
    }
    return !pending_;
  }

  bool drain() const noexcept {
    return !unfenced_ && (!pending_ || aclrtSynchronizeEvent(done_) == ACL_SUCCESS);
  }

  void quarantine() noexcept { failed_ = true; }

  void submit(aclrtStream stream, const Args &args) {
    if (!done_)
      check(aclrtCreateEventWithFlag(&done_, ACL_EVENT_SYNC), "create completion event");
    if (!atb_context_)
      check(atb::CreateContext(&atb_context_), "create context");
    if (!writer_)
      check(atb::CreateOperation(atb::infer::ReshapeAndCacheParam{}, &writer_), "create writer");
    check(atb_context_->SetExecuteStream(stream), "bind execution stream");
    slots_.reserve(tokens * sizeof(int32_t));

    const bool pitched = args.value.stride(0) == packed_pitch;
    if (pitched)
      prepare_copy(args.value.data());
    const auto pages = static_cast<int64_t>(args.key_cache.size(0)) * (logical_page / physical_page);
    const auto cache_bytes = static_cast<uint64_t>(pages) * physical_page * row * sizeof(uint16_t);
    const auto key_cache = descriptor(ACL_BF16, {pages, physical_page, heads, width},
                                      args.key_cache.data(), cache_bytes);
    const auto value_cache = descriptor(ACL_BF16, {pages, physical_page, heads, width},
                                        args.value_cache.data(), cache_bytes);
    pack_.inTensors = {
        descriptor(ACL_BF16, {tokens, heads, width}, args.key.data(), value_bytes),
        descriptor(ACL_BF16, {tokens, heads, width},
                   pitched ? value_.address : args.value.data(), value_bytes),
        key_cache, value_cache,
        descriptor(ACL_INT32, {tokens}, slots_.address, slots_.bytes)};
    pack_.outTensors = {key_cache, value_cache};
    uint64_t atb_bytes = 0;
    check(writer_->Setup(pack_, atb_bytes, atb_context_), "prepare writer with live tensor addresses");
    atb_workspace_.reserve(atb_bytes);

    try {
      if (pitched)
        check(aclnnInplaceCopy(copy_workspace_.address, copy_bytes_, copy_, stream), "pack strided value rows");
      check(aclrtlaunch_infini_normalize_slots(1, stream, const_cast<void *>(args.slot_mapping.data()),
                                             slots_.address, tokens), "normalize slots");
      check(writer_->Execute(pack_, static_cast<uint8_t *>(atb_workspace_.address),
                             atb_bytes, atb_context_), "submit writer");
      check(aclrtRecordEvent(done_, stream), "record completion event");
      pending_ = true;
    } catch (...) {
      // A failed submission may have enqueued work. Preserve its resources and never retry.
      failed_ = true;
      pending_ = aclrtRecordEvent(done_, stream) == ACL_SUCCESS;
      unfenced_ = !pending_;
      throw;
    }
  }

private:
  void prepare_copy(const void *value_address) {
    auto *live_address = const_cast<void *>(value_address);
    if (copy_) {
      check(aclSetRawTensorAddr(copy_src_, live_address), "update pitched value descriptor");
      check(aclSetInputTensorAddr(copy_, 1, copy_src_, live_address), "bind live pitched value");
      return;
    }
    value_.reserve(value_bytes);
    const int64_t shape[] = {tokens, row};
    const int64_t pitched_strides[] = {packed_pitch, 1};
    const int64_t dense_strides[] = {row, 1};
    const int64_t pitched_span = (tokens - 1) * packed_pitch + row;
    const int64_t dense_span = tokens * row;
    // UINT16 describes the BF16 bit pattern without any numeric conversion.
    copy_src_ = aclCreateTensor(shape, 2, ACL_UINT16, pitched_strides, 0,
                                ACL_FORMAT_ND, &pitched_span, 1, live_address);
    copy_dst_ = aclCreateTensor(shape, 2, ACL_UINT16, dense_strides, 0,
                                ACL_FORMAT_ND, &dense_span, 1, value_.address);
    if (!copy_src_ || !copy_dst_)
      throw std::runtime_error("Ascend ATB KV could not create copy descriptors");
    check(aclnnInplaceCopyGetWorkspaceSize(copy_dst_, copy_src_, &copy_bytes_, &copy_), "prepare value copy");
    check(aclSetAclOpExecutorRepeatable(copy_), "enable value copy rebinding");
    copy_workspace_.reserve(copy_bytes_);
  }

  Buffer slots_, value_, copy_workspace_, atb_workspace_;
  aclrtEvent done_ = nullptr;
  aclTensor *copy_src_ = nullptr, *copy_dst_ = nullptr;
  aclOpExecutor *copy_ = nullptr;
  uint64_t copy_bytes_ = 0;
  atb::Context *atb_context_ = nullptr;
  atb::Operation *writer_ = nullptr;
  atb::VariantPack pack_;
  bool pending_ = false, failed_ = false, unfenced_ = false;
};

class Pool {
public:
  ~Pool() {
    aclrtContext previous = nullptr;
    (void)aclrtGetCurrentContext(&previous);
    for (auto &[owner, lanes] : contexts_) {
      const bool available = aclrtSetCurrentContext(owner) == ACL_SUCCESS;
      for (auto &lane : lanes) {
        if (!lane)
          continue;
        if (available && lane->drain())
          lane.reset();
        else
          (void)lane.release(); // Completion or the owning runtime can no longer be proven.
      }
    }
    if (previous)
      (void)aclrtSetCurrentContext(previous);
  }

  bool submit(aclrtContext owner, aclrtStream stream, const Args &args) {
    // Serializes host rebinding only. Work is submitted to the caller's stream.
    const std::lock_guard<std::mutex> lock(mutex_);
    auto &lanes = contexts_[owner];
    for (auto &lane : lanes) {
      if (!lane)
        lane = std::make_unique<Lane>();
      if (lane->ready()) {
        try {
          lane->submit(stream, args);
        } catch (...) {
          // Preparation can also leave partially initialized execution state.
          lane->quarantine();
          throw;
        }
        return true;
      }
    }
    return false; // The regular device kernel can be selected before any submission.
  }

private:
  std::mutex mutex_;
  std::map<aclrtContext, std::array<std::unique_ptr<Lane>, 2>> contexts_;
};
} // namespace

INFINIOPS_INTERNAL bool try_atb(const Context &context, const Args &args) {
  if (!eligible(args))
    return false;
  aclrtContext owner = nullptr;
  check(aclrtGetCurrentContext(&owner), "read current ACL context");
  if (!owner)
    return false;
  static Pool pool;
  return pool.submit(owner, static_cast<aclrtStream>(context.stream), args);
}
} // namespace infini::ops::ascend::cache
