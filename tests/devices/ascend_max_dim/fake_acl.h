#pragma once

#include <acl/acl.h>
#include <infini/ops/runtime.h>

#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <vector>

// Defer CPU work until stream completion. Keep descriptors and the caller
// lease live through the last queued operation, including partial failures.
namespace replay {
using namespace infini::ops;
inline int context, streams[2], current_device;
inline void *stream;
inline std::vector<std::function<void()>> pending;
inline std::vector<size_t> allocations;
inline std::map<void *, size_t> live;
inline int fail_at, queries, syncs, releases, descriptors;
inline void *workspace, *indices;
inline size_t elements;
inline void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
} // namespace replay

inline void *dlopen(const char *, int) { return nullptr; }
inline void *dlsym(void *, const char *) { return nullptr; }
inline int dlclose(void *) { return 0; }
inline int aclrtGetDevice(int *out) {
  *out = replay::current_device;
  return 0;
}
inline int aclrtGetCurrentContext(void **out) {
  *out = &replay::context;
  return 0;
}
inline int aclrtMalloc(void **out, size_t bytes, int) {
  using namespace replay;
  allocations.push_back(bytes);
  if (fail_at == queries)
    return 207001;
  *out = new char[bytes];
  live.emplace(*out, bytes);
  return 0;
}
inline int aclrtFree(void *p) {
  replay::require(replay::live.erase(p) == 1, "invalid arena free");
  delete[] static_cast<char *>(p);
  return 0;
}
inline int aclrtSynchronizeDevice() { return 0; }
inline int aclrtSynchronizeStream(void *s) {
  using namespace replay;
  require(s == stream && workspace, "sync on wrong stream or after lease release");
  ++syncs;
  for (auto &run : pending)
    run();
  pending.clear();
  return 0;
}

constexpr int ACL_BOOL = 0, ACL_FLOAT = 1;
struct aclScalar { float value; };
inline aclScalar *aclCreateScalar(float *p, int) { return new aclScalar{*p}; }
inline void aclDestroyScalar(aclScalar *s) { delete s; }
struct aclTensor {
  void *data;
  size_t count, width;
  aclTensor(void *p, size_t n, size_t w) : data(p), count(n), width(w) { ++replay::descriptors; }
  ~aclTensor() {
    replay::require(replay::pending.empty(), "descriptor retired before completion");
    --replay::descriptors;
  }
  float *fp() const { return static_cast<float *>(data); }
  int64_t *idx() const { return static_cast<int64_t *>(data); }
  bool *mask() const { return static_cast<bool *>(data); }
};
inline void aclDestroyTensor(aclTensor *t) { delete t; }

namespace infini::ops::ascend {
inline aclTensor *BuildAclTensor(const Tensor &t) {
  return new aclTensor(const_cast<void *>(t.data()), t.numel(), t.ndim() ? t.size(t.ndim() - 1) : 1);
}
struct AclTensorCache {
  aclTensor tensor;
  AclTensorCache(std::vector<int64_t> dims, int, void *) : tensor(nullptr, 1, dims.back()) {
    for (auto d : dims)
      tensor.count *= d;
  }
  aclTensor *get(void *p) {
    tensor.data = p;
    return &tensor;
  }
};
} // namespace infini::ops::ascend

struct aclOpExecutor { std::function<void()> run; };
namespace replay {
inline aclOpExecutor executor;
inline int query(int stage, uint64_t *bytes, aclOpExecutor **out, std::function<void()> fn) {
  // Synthetic requests exercise growth, a zero-size op, and reuse.
  constexpr size_t requests[] = {64, 80, 0, 128, 64};
  require(queries % 5 == stage, "ACLNN query order");
  ++queries;
  *bytes = requests[stage];
  executor.run = std::move(fn);
  *out = &executor;
  return 0;
}
inline int submit(void *buf, uint64_t bytes, aclOpExecutor *op, void *s) {
  require(s == stream && (bytes ? live.at(buf) >= bytes : !buf), "invalid ACLNN workspace");
  pending.push_back(op->run);
  return 0;
}
} // namespace replay
inline auto aclnnInplaceCopy = replay::submit;
inline auto aclnnEqScalar = replay::submit;
inline auto aclnnInplaceMaskedFillScalar = replay::submit;
inline auto aclnnMaxDim = replay::submit;
inline auto aclnnGather = replay::submit;

inline int aclnnInplaceCopyGetWorkspaceSize(aclTensor *dst, aclTensor *x, uint64_t *n, aclOpExecutor **e) {
  return replay::query(0, n, e, [=] {
    replay::require(dst->data == replay::workspace && dst->count == x->count &&
                    x->count == replay::elements, "normalization span");
    std::memcpy(dst->data, x->data, x->count * sizeof(float));
  });
}
inline int aclnnEqScalarGetWorkspaceSize(aclTensor *x, aclScalar *z, aclTensor *m, uint64_t *n, aclOpExecutor **e) {
  return replay::query(1, n, e, [=] {
    replay::require(m->data == static_cast<char *>(replay::workspace) + x->count * sizeof(float)
                    && m->count == x->count && z->value == 0, "mask span");
    for (size_t j = 0; j < x->count; ++j)
      m->mask()[j] = x->fp()[j] == z->value;
  });
}
inline int aclnnInplaceMaskedFillScalarGetWorkspaceSize(aclTensor *x, aclTensor *m, aclScalar *z,
                                                        uint64_t *n, aclOpExecutor **e) {
  return replay::query(2, n, e, [=] {
    for (size_t j = 0; j < x->count; ++j)
      if (m->mask()[j])
        x->fp()[j] = z->value;
  });
}
inline int aclnnMaxDimGetWorkspaceSize(aclTensor *x, int64_t dim, bool keep, aclTensor *v,
                                       aclTensor *i, uint64_t *n, aclOpExecutor **e) {
  return replay::query(3, n, e, [=] {
    replay::require(dim == -1 && i->data == replay::indices && v->count == i->count &&
                    i->count * x->width == x->count && (!keep || v->width == 1), "index output");
    for (size_t r = 0; r < v->count; ++r) {
      auto row = x->fp() + r * x->width;
      size_t best = 0;
      for (size_t j = 1; j < x->width; ++j)
        if (!std::isnan(row[best]) && (std::isnan(row[j]) || row[j] > row[best]))
          best = j;
      i->idx()[r] = best;
      v->fp()[r] = row[best];
    }
  });
}
inline int aclnnGatherGetWorkspaceSize(aclTensor *x, int64_t dim, aclTensor *i, aclTensor *v,
                                       uint64_t *n, aclOpExecutor **e) {
  return replay::query(4, n, e, [=] {
    replay::require(dim == -1 && i->data == replay::indices && i->width == 1 &&
                    v->width == 1 && i->count == v->count, "gather index view");
    for (size_t r = 0; r < v->count; ++r)
      v->fp()[r] = x->fp()[r * x->width + i->idx()[r]];
  });
}
