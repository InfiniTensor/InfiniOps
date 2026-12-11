#include <cnnl.h>
#include <dlfcn.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>

namespace {
constexpr auto fused_symbol =
    "_ZN6infini3ops20FusedAddRmsNormUnionIfEEviiP10CNqueue_stPvS4_PKvmmllf";
constexpr std::size_t capacity = 4096;

struct Layout {
  cnnlDataType_t dtype{};
  int rank = 0;
  std::array<int, 32> shape{}, strides{};
};

struct Event {
  int phase, type;
  std::uint64_t cpu_ns;
  Layout input, output;
  std::size_t tokens = 0, width = 0;
  std::ptrdiff_t input_row = 0, residual_row = 0;
  bool weighted = false;
};

std::array<Event, capacity> records;
std::atomic<std::size_t> count{0};
std::atomic<int> phase{0};

template <class Fn>
Fn loaded_symbol(const char *library, const char *symbol) {
  const auto handle = dlopen(library, RTLD_NOLOAD | RTLD_LAZY);
  const auto target = handle ? dlsym(handle, symbol) : nullptr;
  if (!target) {
    std::fprintf(stderr, "copy/norm trace cannot resolve %s in %s\n", symbol,
                 library);
    std::abort();
  }
  return reinterpret_cast<Fn>(target);
}

std::uint64_t thread_ns() {
  timespec time{};
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time))
    std::abort();
  return static_cast<std::uint64_t>(time.tv_sec) * 1000000000 + time.tv_nsec;
}

Layout layout_of(cnnlTensorDescriptor_t descriptor) {
  Layout layout;
  cnnlTensorLayout_t format{};
  if (cnnlGetTensorDescriptorEx(descriptor, &format, &layout.dtype, &layout.rank,
                                layout.shape.data(), layout.strides.data()) !=
          CNNL_STATUS_SUCCESS ||
      layout.rank < 0 || static_cast<std::size_t>(layout.rank) > layout.shape.size())
    std::abort();
  return layout;
}

void record(const Event &event) {
  const auto slot = count.fetch_add(1, std::memory_order_relaxed);
  if (slot < records.size())
    records[slot] = event;
}

void emit_layout(const Layout &layout) {
  std::printf("{\"dtype\":%d,\"shape\":[", int(layout.dtype));
  const auto emit = [&](const auto &axes) {
    for (int i = 0; i < layout.rank; ++i)
      std::printf("%s%d", i ? "," : "", axes[i]);
  };
  emit(layout.shape);
  std::printf("],\"strides\":[");
  emit(layout.strides);
  std::printf("]}");
}
} // namespace

extern "C" void infini_copy_norm_phase(int value) {
  phase.store(value, std::memory_order_relaxed);
}

// The consumer synchronizes its forward work before requesting this dump.
extern "C" void infini_copy_norm_dump() {
  const auto size = count.load(std::memory_order_relaxed);
  if (phase.load(std::memory_order_relaxed) || !size || size > records.size())
    std::abort();
  for (std::size_t i = 0; i < size; ++i) {
    const auto &event = records[i];
    std::printf("{\"diag\":\"%s\",\"phase\":%d,\"submit_cpu_ns\":%llu",
                event.type == 0 ? "copy" : "fused_rms", event.phase,
                static_cast<unsigned long long>(event.cpu_ns));
    if (event.type == 0) {
      std::printf(",\"input\":");
      emit_layout(event.input);
      std::printf(",\"output\":");
      emit_layout(event.output);
    } else {
      std::printf(",\"tokens\":%zu,\"width\":%zu,\"input_row\":%td,"
                  "\"residual_row\":%td,\"weighted\":%s",
                  event.tokens, event.width, event.input_row,
                  event.residual_row, event.weighted ? "true" : "false");
    }
    std::printf("}\n");
  }
  std::fflush(stdout);
}

extern "C" cnnlStatus_t cnnlCopy_v2(cnnlHandle_t handle,
                                     const cnnlTensorDescriptor_t input_desc,
                                     const void *input,
                                     const cnnlTensorDescriptor_t output_desc,
                                     void *output, void *workspace,
                                     std::size_t workspace_size) {
  static const auto next = loaded_symbol<decltype(&cnnlCopy_v2)>(
      "libcnnl.so.2", "cnnlCopy_v2");
  const auto active = phase.load(std::memory_order_relaxed);
  if (!active)
    return next(handle, input_desc, input, output_desc, output, workspace,
                workspace_size);
  const auto start = thread_ns();
  const auto result = next(handle, input_desc, input, output_desc, output,
                           workspace, workspace_size);
  const auto elapsed = thread_ns() - start;
  record({active, 0, elapsed, layout_of(input_desc), layout_of(output_desc)});
  return result;
}

extern "C" void fused_rms(int cores, int clusters, cnrtQueue_t queue, void *input,
                          void *residual, const void *weight, std::size_t tokens,
                          std::size_t width, std::ptrdiff_t input_row,
                          std::ptrdiff_t residual_row, float epsilon)
    asm("_ZN6infini3ops20FusedAddRmsNormUnionIfEEviiP10CNqueue_stPvS4_PKvmmllf");

extern "C" void fused_rms(int cores, int clusters, cnrtQueue_t queue, void *input,
                          void *residual, const void *weight, std::size_t tokens,
                          std::size_t width, std::ptrdiff_t input_row,
                          std::ptrdiff_t residual_row, float epsilon) {
  static const auto next = loaded_symbol<decltype(&fused_rms)>(
      "/installed/infinilm/_lib/libinfiniops.so", fused_symbol);
  const auto active = phase.load(std::memory_order_relaxed);
  if (!active) {
    next(cores, clusters, queue, input, residual, weight, tokens, width,
         input_row, residual_row, epsilon);
    return;
  }
  const auto start = thread_ns();
  next(cores, clusters, queue, input, residual, weight, tokens, width, input_row,
       residual_row, epsilon);
  record({active, 1, thread_ns() - start, {}, {}, tokens, width, input_row,
          residual_row, weight != nullptr});
}
