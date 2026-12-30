#include <ATen/ATen.h>
#if __has_include(<ATen/hip/MemPool.h>)
#include <ATen/hip/MemPool.h>
#endif
#include <c10/hip/HIPCachingAllocator.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
#include <infini/ops/hygon_sparse.h>
#include <torch/csrc/utils/pybind.h>

#include <algorithm>
#include <memory>

#include "kernels.h"

namespace lightop::fp4_mqa {
at::Tensor fp8_fp4_mqa_logits(
    const std::tuple<at::Tensor, std::optional<at::Tensor>>&,
    const std::tuple<at::Tensor, at::Tensor>&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, bool, long,
    const std::optional<std::vector<at::Tensor>>&,
    const std::optional<std::vector<long>>&);
}

namespace {
namespace py = pybind11;
using T = at::Tensor;
#if __has_include(<ATen/hip/MemPool.h>)
using Guard = c10::cuda::CUDAStreamGuard;
using c10::cuda::getStreamFromExternal;
using MemPool = at::cuda::MemPool;
namespace caching = c10::cuda::CUDACachingAllocator;
#else
using Guard = c10::hip::HIPStreamGuard;
using c10::hip::getStreamFromExternal;
using MemPool = c10::hip::MemPool;
namespace caching = c10::hip::HIPCachingAllocator;
#endif

struct Context {
  hipStream_t stream;
  Guard guard;
  at::TensorOptions options;
  Context(int d, void* s)
      : stream(static_cast<hipStream_t>(s)),
        guard(getStreamFromExternal(stream, d)),
        options(at::TensorOptions().device(at::kCUDA, d)) {}
  T wrap(const void* ptr, at::IntArrayRef shape, at::ScalarType type) const {
    return at::from_blob(const_cast<void*>(ptr), shape, options.dtype(type));
  }
};

// LightOp returns a new FP32 matrix; it cannot write into caller storage.
// Keep its temporaries off the shared allocator free list. The pool is local
// to the eager worker, and only the current stream may allocate from it.
struct IndexWorkspace {
  MemPool pool;
  hipStream_t stream;
  int64_t reserved = 0;

  explicit IndexWorkspace(hipStream_t s) : stream(s) {}

  static IndexWorkspace& current(const Context& c) {
    thread_local std::unique_ptr<IndexWorkspace> workspace;
    if (!workspace || workspace->stream != c.stream ||
        workspace->pool.device() != c.options.device().index()) {
      workspace = std::make_unique<IndexWorkspace>(c.stream);
    }
    return *workspace;
  }

  // Seed a reusable segment before the gather and score calls. Round storage,
  // not the logical lengths or the vendor kernel's computation dimensions.
  void reserve(const Context& c, int rows, int width, int groups) {
    auto bucket = [](int64_t count) {
      int64_t n = 1;
      while (n < count) n *= 2;
      return n;
    };
    const auto bytes = 4 * bucket(int64_t(rows) * width) +
                       68 * bucket(int64_t(groups) * width);
    if (bytes <= reserved || bytes < (2 << 20)) return;
    const auto capacity = std::max(bytes, 2 * reserved);
    // The tensor must die before the real allocations so its block can split.
    (void)at::empty({capacity}, c.options.dtype(at::kByte));
    reserved = capacity;
  }
};

struct IndexPoolScope {
  c10::DeviceIndex device;
  c10::MempoolId_t id;
  IndexPoolScope(const IndexPoolScope&) = delete;
  IndexPoolScope& operator=(const IndexPoolScope&) = delete;

  explicit IndexPoolScope(IndexWorkspace& w)
      : device(w.pool.device()), id(w.pool.id()) {
    caching::beginAllocateToPool(
        device, id, [s = w.stream](hipStream_t stream) { return stream == s; });
  }
  ~IndexPoolScope() {
    caching::endAllocateToPool(device, id);
    caching::releasePool(device, id);
  }
};

template <class F>
const char* invoke(F fn) {
  try {
    fn();
    auto status = hipGetLastError();
    if (status != hipSuccess)
      throw std::runtime_error(hipGetErrorString(status));
    return nullptr;
  } catch (const std::exception& e) {
    thread_local std::string error;
    error = e.what();
    return error.c_str();
  }
}

// DTK's wheel exposes sparse_prefill_fwd via PyBind, not the dispatcher.
// Do not retain Python objects across interpreter teardown. All tensors stay
// on the rank stream. Only this eager entry point needs the GIL.
T flash(const T& q, const T& kv, const T& ids, const T& sink) {
  if (!Py_IsInitialized()) throw std::runtime_error("FlashMLA requires Python");
  py::gil_scoped_acquire gil;
  try {
    auto op = py::module_::import("flash_mla.cuda").attr("sparse_prefill_fwd");
    auto result = op(q, kv, ids, 1.0 / std::sqrt(512.), 512, sink, py::none());
    return result[py::int_(0)].cast<T>();
  } catch (py::error_already_set& e) {
    throw std::runtime_error(e.what());
  }
}
}  // namespace

static const char* index_logits(int device, void* stream, int rows, int heads,
                                int width, int groups, int cols, int page_size,
                                int pool, const void* q, const void* weights,
                                const uint8_t* keys, const int* pages,
                                const int* requests, const int* lengths,
                                const int* ids, int blocks, int block_size,
                                float* logits) {
  return invoke([&] {
    TORCH_CHECK(rows > 0 && rows <= 65535 && heads > 0 && groups > 0 &&
                    groups <= 65535 && width > 0 && width % 4 == 0 &&
                    int64_t(groups) * width <= INT_MAX && page_size > 0 &&
                    cols > 0 && pool > 0,
                "invalid HCU index dimensions");
    Context c(device, stream);
    auto& workspace = IndexWorkspace::current(c);
    IndexPoolScope scope(workspace);
    workspace.reserve(c, rows, width, groups);
    auto ints = c.options.dtype(at::kInt);
    auto starts = at::empty({rows}, ints), ends = at::empty({rows}, ints);
    auto maxima = at::zeros({groups}, ints);
    auto data = at::empty({groups * width, 64}, c.options.dtype(at::kChar));
    auto scales = at::empty({groups * width}, ints);
    gather_index(c.stream, rows, width, groups, cols, page_size, pool, keys,
                 pages, requests, lengths, starts.data_ptr<int>(),
                 ends.data_ptr<int>(), maxima.data_ptr<int>(), data.data_ptr(),
                 scales.data_ptr<int>());
    auto query = c.wrap(q, {rows, heads, 128}, at::kBFloat16);
    auto w = c.wrap(weights, {rows, heads}, at::kBFloat16).to(at::kFloat);
    std::optional<std::vector<T>> candidates;
    std::optional<std::vector<long>> query_lens;
    if (ids) {
      TORCH_CHECK(
          blocks > 0 && block_size > 0 && int64_t(blocks) * block_size <= width,
          "invalid compact score dimensions");
      // LightOp's sparse ABI needs host-side lengths for contiguous request
      // segments. For interleaved groups score the same bounded dense slab
      // and gather on device instead of synchronizing to split the tile.
      if (groups == 1 && block_size == 8 && blocks == 2048 && heads == 32) {
        candidates.emplace(1, c.wrap(ids, {rows, blocks}, at::kInt));
        query_lens.emplace(1, rows);
      }
    }
    auto y = lightop::fp4_mqa::fp8_fp4_mqa_logits(
        {query, std::nullopt}, {data, scales}, w, starts, ends, false, width,
        candidates, query_lens);
    if (ids) {
      TORCH_CHECK(y.dim() == 2 && y.stride(1) == 1 && y.size(0) >= rows &&
                      y.size(1) >= width,
                  "unexpected LightOp score layout");
      compact_scores(c.stream, rows, width, cols, page_size, pool, pages,
                     requests, ends.data_ptr<int>(), starts.data_ptr<int>(),
                     ids, blocks, block_size, y.data_ptr<float>(), y.stride(0),
                     logits);
      return;
    }
    c.wrap(logits, {rows, width}, at::kFloat).copy_(y);
    mask_holes(c.stream, rows, width, cols, page_size, pool, pages, requests,
               ends.data_ptr<int>(), starts.data_ptr<int>(), logits);
  });
}

extern "C" const char* infiniops_hcu_index_logits(
    int device, void* stream, int rows, int heads, int width, int groups,
    int cols, int page_size, int pool, const void* q, const void* weights,
    const uint8_t* keys, const int* pages, const int* requests,
    const int* lengths, float* logits) {
  return index_logits(device, stream, rows, heads, width, groups, cols,
                      page_size, pool, q, weights, keys, pages, requests,
                      lengths, nullptr, 0, 0, logits);
}

extern "C" const char* infiniops_hcu_candidate_logits(
    int device, void* stream, int rows, int heads, int width, int groups,
    int cols, int page_size, int pool, const void* q, const void* weights,
    const uint8_t* keys, const int* pages, const int* requests,
    const int* lengths, const int* ids, int blocks, int block_size,
    float* logits) {
  if (!ids) return "missing index candidates";
  return index_logits(device, stream, rows, heads, width, groups, cols,
                      page_size, pool, q, weights, keys, pages, requests,
                      lengths, ids, blocks, block_size, logits);
}

extern "C" const char* infiniops_hcu_sparse_prefill(
    int device, void* stream, int rows, int heads, int count, int local, int k,
    int pool, const void* q, void* bank, int* joint, const int* physical,
    const uint8_t* packed, const float* sink, void* out) {
  return invoke([&] {
    TORCH_CHECK(rows > 0 && heads > 0 && count > 0 && local > 0 && k >= 0 &&
                    k <= count && int64_t(rows) * count + local <= INT_MAX &&
                    (!k || (pool > 0 && physical && packed)),
                "invalid sparse dimensions");
    Context c(device, stream);
    if (k) {
      auto owners = at::full({pool}, -1, c.options.dtype(at::kInt));
      gather_unique(c.stream, rows, count, local, k, pool, physical, packed,
                    owners.data_ptr<int>(), joint, bank);
    }
    auto query = c.wrap(q, {rows, heads, 512}, at::kBFloat16);
    auto kv = c.wrap(bank, {local + rows * k, 1, 512}, at::kBFloat16);
    auto ids = c.wrap(joint, {rows, 1, count}, at::kInt);
    auto y = flash(query, kv, ids, c.wrap(sink, {heads}, at::kFloat));
    c.wrap(out, query.sizes(), at::kBFloat16).copy_(y);
  });
}
