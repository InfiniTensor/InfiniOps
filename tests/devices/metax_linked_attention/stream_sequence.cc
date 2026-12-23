#include <infini/ops.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace infini::ops;
using namespace std::chrono_literals;
constexpr auto metax = Device::Type::kMetax;
constexpr auto storage = DataType::kBFloat16;
constexpr std::size_t q_elements = 5 * 4 * 64;
constexpr std::size_t kv_elements = 7 * 2 * 64;
using Output = std::array<std::uint16_t, q_elements>;

void require(bool passed, const char *detail) {
  if (!passed) throw std::runtime_error(detail);
}

void check(mcError_t status) {
  if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
}

struct Stream {
  mcStream_t value{};
  Stream() { check(mcStreamCreateWithFlags(&value, mcStreamNonBlocking)); }
  ~Stream() { mcStreamDestroy(value); }
  Stream(const Stream &) = delete;
};

struct Event {
  mcEvent_t value{};
  Event() { check(mcEventCreateWithFlags(&value, mcEventDisableTiming)); }
  ~Event() { mcEventDestroy(value); }
  Event(const Event &) = delete;
};

struct Buffer {
  void *data{};
  explicit Buffer(std::size_t bytes) { check(mcMalloc(&data, bytes)); }
  ~Buffer() { mcFree(data); }
  Buffer(const Buffer &) = delete;

  template <class T>
  void put(const T &input) {
    check(mcMemcpy(data, input.data(), input.size() * sizeof(*input.data()), mcMemcpyHostToDevice));
  }

  void fill_bits(std::size_t cells, std::uint16_t bits) {
    put(std::vector<std::uint16_t>(cells, bits));
  }
};

struct Observation {
  Output *out{};
  Output *consumed{};
  Observation() {
    void *first{}, *second{};
    check(mcMallocHost(&first, sizeof(Output)));
    out = ::new (first) Output{};
    if (const auto status = mcMallocHost(&second, sizeof(Output)); status != mcSuccess) {
      mcFreeHost(out);
      check(status);
    }
    consumed = ::new (second) Output{};
  }
  ~Observation() {
    mcFreeHost(consumed);
    mcFreeHost(out);
  }
  Observation(const Observation &) = delete;

  void read(const Buffer &attention, const Buffer &consumer, mcStream_t stream) {
    check(mcMemcpyAsync(out, attention.data, sizeof(Output), mcMemcpyDeviceToHost, stream));
    check(mcMemcpyAsync(consumed, consumer.data, sizeof(Output), mcMemcpyDeviceToHost, stream));
    check(mcStreamSynchronize(stream));
  }

  void expect(std::uint16_t attention, std::uint16_t downstream, const char *detail) const {
    auto equals = [](const Output &result, std::uint16_t bits) {
      return std::all_of(result.begin(), result.end(), [bits](auto actual) { return actual == bits; });
    };
    if (!equals(*out, attention) || !equals(*consumed, downstream)) {
      std::fprintf(stderr, "observed BF16 head bits 0x%04x/0x%04x, expected 0x%04x/0x%04x\n",
                   unsigned((*out)[0]), unsigned((*consumed)[0]), unsigned(attention), unsigned(downstream));
      throw std::runtime_error(detail);
    }
  }
};

class Gate {
 public:
  Gate(mcStream_t work, mcStream_t observer) : work_(work), observer_(observer) {
    auto callback_state = std::make_unique<std::shared_ptr<State>>(state_);
    check(mcLaunchHostFunc(work_, callback, callback_state.get()));
    callback_state.release();
  }
  ~Gate() {
    open();
    mcStreamSynchronize(work_);
    mcStreamSynchronize(observer_);
  }
  Gate(const Gate &) = delete;

  void wait_until_blocking() {
    std::unique_lock lock(state_->mutex);
    require(state_->changed.wait_for(lock, 4s, [&] { return state_->entered; }), "native stream gate did not enter");
  }

  void require_blocked() {
    std::lock_guard lock(state_->mutex);
    require(state_->entered && !state_->opened && !state_->timed_out,
            "work passed or timed out before causal observation");
  }

  void open() {
    std::lock_guard lock(state_->mutex);
    state_->opened = true;
    state_->changed.notify_all();
  }

  void require_completed_normally() {
    std::lock_guard lock(state_->mutex);
    require(!state_->timed_out, "stream gate reached its safety deadline");
  }

 private:
  struct State {
    std::mutex mutex;
    std::condition_variable changed;
    bool entered = false;
    bool opened = false;
    bool timed_out = false;
  };

  static void callback(void *opaque) {
    std::unique_ptr<std::shared_ptr<State>> owner(static_cast<std::shared_ptr<State> *>(opaque));
    auto &state = **owner;
    std::unique_lock lock(state.mutex);
    state.entered = true;
    state.changed.notify_all();
    state.timed_out = !state.changed.wait_for(lock, 8s, [&] { return state.opened; });
  }

  mcStream_t work_;
  mcStream_t observer_;
  std::shared_ptr<State> state_ = std::make_shared<State>();
};

void run(int ordinal) {
  check(mcSetDevice(ordinal));
  char pci[32]{};
  check(mcDeviceGetPCIBusId(pci, sizeof(pci), ordinal));
  require(ordinal == 7 && std::string(pci) == "0000:3c:00.0", "unexpected admitted PCI address");
  const Device device(metax, ordinal);
  Stream work, alternate;
  require(work.value != alternate.value, "the nonblocking streams must differ");
  mcCtx_t active{}, work_owner{}, alternate_owner{};
  check(mcCtxGetCurrent(&active));
  check(mcStreamGetCtx(work.value, &work_owner));
  check(mcStreamGetCtx(alternate.value, &alternate_owner));
  require(active && work_owner == active && alternate_owner == active, "stream owners differ from active context");

  Buffer q(q_elements * 2), k(kv_elements * 2), v(kv_elements * 2);
  Buffer out(q_elements * 2), bias(q_elements * 2), consumed(q_elements * 2);
  Buffer q_offset(3 * sizeof(std::int32_t)), k_offset(3 * sizeof(std::int32_t));
  q.fill_bits(q_elements, 0);
  k.fill_bits(kv_elements, 0);
  bias.fill_bits(q_elements, 0x3f80);  // 1.0
  q_offset.put(std::array<std::int32_t, 3>{0, 2, 5});
  k_offset.put(std::array<std::int32_t, 3>{0, 4, 7});
  const Tensor query(q.data, {5, 4, 64}, storage, device);
  const Tensor key(k.data, {7, 2, 64}, storage, device), value(v.data, key.shape(), storage, device);
  const Tensor attention(out.data, query.shape(), storage, device);
  const Tensor one(bias.data, query.shape(), storage, device), final(consumed.data, query.shape(), storage, device);
  const Tensor cq(q_offset.data, {3}, DataType::kInt32, device);
  const Tensor ck(k_offset.data, {3}, DataType::kInt32, device);
  const std::optional<Tensor> none;
  const std::optional<double> scale = 0.125;
  const auto args = std::make_tuple(query, key, value, cq, ck, none, none, std::int64_t{3}, std::int64_t{4},
                                     0.0, scale, true, std::vector<std::int64_t>{-1, -1}, 0.0,
                                     false, false, attention, none, none);

  auto fill_config = Fill::DefaultConfig(metax);
  auto add_config = Add::DefaultConfig(metax);
  auto flash_config = FlashAttnVarlenFunc::DefaultConfig(metax);
  std::printf("DEFAULT_SLOTS fill=%zu add=%zu varlen=%zu\n", fill_config.implementation_index(),
              add_config.implementation_index(), flash_config.implementation_index());
  fill_config.set_implementation_index(0);
  add_config.set_implementation_index(0);
  flash_config.set_implementation_index(16);
  require(Fill::CanMake(fill_config, value, 7.0, value) &&
          Add::CanMake(add_config, attention, one, final), "fixed native Fill/Add did not admit BF16 buffers");
  auto fill = Fill::Make(fill_config, value, 7.0, value);
  auto add = Add::Make(add_config, attention, one, final);
  auto flash = std::apply([&](const auto &...values) {
    require(FlashAttnVarlenFunc::CanMake(flash_config, values...), "fixed BF16 varlen is unsupported");
    return FlashAttnVarlenFunc::Make(flash_config, values...);
  }, args);
  require(!flash->capture_safe() && flash->workspace_size_in_bytes() == 0, "linked capture or workspace differs");
  fill->set_stream(work.value);
  add->set_stream(work.value);

  const auto torch_stream = c10::cuda::getStreamFromExternal(reinterpret_cast<cudaStream_t>(alternate.value),
                                                             static_cast<c10::DeviceIndex>(ordinal));
  const auto original_torch = c10::cuda::getCurrentCUDAStream(ordinal);
  {
    const c10::cuda::CUDAStreamGuard ambient(torch_stream);
    auto attention_on = [&](mcStream_t stream) {
      require(c10::cuda::getCurrentCUDAStream(ordinal).stream() == torch_stream.stream(),
              "test caller's ambient Torch stream changed");
      flash->set_stream(stream);
      std::apply([&](const auto &...values) { (*flash)(values...); }, args);
      require(c10::cuda::getCurrentCUDAStream(ordinal).stream() == torch_stream.stream(),
              "linked Attention did not restore the caller's Torch stream");
    };
    // Warm both real streams and native kernels before introducing the bounded host gate.
    (*fill)(value, 7.0, value);
    attention_on(work.value);
    (*add)(attention, one, final);
    check(mcStreamSynchronize(work.value));
    attention_on(alternate.value);
    check(mcStreamSynchronize(alternate.value));

    Observation observe;
    for (const auto wrong_stream : {true, false}) {
      v.fill_bits(kv_elements, 0x4000);      // stale value: 2.0
      out.fill_bits(q_elements, 0xc100);   // Attention sentinel: -8.0
      consumed.fill_bits(q_elements, 0xc110);  // native consumer sentinel: -9.0
      Event finished;
      Gate gate(work.value, alternate.value);
      gate.wait_until_blocking();
      (*fill)(value, 7.0, value);
      attention_on(wrong_stream ? alternate.value : work.value);
      (*add)(attention, one, final);
      check(mcEventRecord(finished.value, work.value));
      require(mcEventQuery(finished.value) == mcErrorNotReady, "native consumer was not behind producer gate");
      observe.read(out, consumed, alternate.value);
      gate.require_blocked();
      observe.expect(wrong_stream ? 0x4000 : 0xc100, 0xc110, "pre-release tensors violate causal order");
      gate.open();
      check(mcEventSynchronize(finished.value));
      gate.require_completed_normally();
      observe.read(out, consumed, alternate.value);
      observe.expect(wrong_stream ? 0x4000 : 0x40e0, wrong_stream ? 0x4040 : 0x4100,
                     "native consumer did not read expected Attention generation");
      std::printf("PASS %s pre_release_attn=%d pre_release_consumer_sentinel=true final_attn=%d final_add=%d torch_stream_restored=true\n",
                  wrong_stream ? "alternate_stream_control" : "causal_work_stream",
                  wrong_stream ? 2 : -8, wrong_stream ? 2 : 7, wrong_stream ? 3 : 8);
      std::fflush(stdout);
    }
  }
  require(c10::cuda::getCurrentCUDAStream(ordinal) == original_torch, "fixture leaked Torch current stream");
  require(!flash->capture_safe(), "fixture changed frozen linked capture flag");
}
} // namespace

extern "C" int run_metax_linked_attention_stream(int ordinal) {
  try {
    run(ordinal);
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "MetaX linked varlen sequence failed: %s\n", error.what());
    return 1;
  }
}
