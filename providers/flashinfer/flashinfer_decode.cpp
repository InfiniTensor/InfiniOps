#include "flashinfer_decode_api.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime_api.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/module.h>
#include <vector>

namespace {
using namespace tvm::ffi;
using I = int32_t;
constexpr DLDataType bf{kDLBfloat, 16, 1}, bytes{kDLUInt, 8, 1}, ints{kDLInt, 32, 1};
void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(e));
    }
}
template <class F>
const char *safe(F f) noexcept {
    try {
        f();
        return nullptr;
    } catch (const std::exception &e) {
        static thread_local std::string msg;
        msg = e.what();
        return msg.c_str();
    } catch (...) { return "unknown FlashInfer exception"; }
}
struct StreamScope {
    int dev;
    TVMFFIStreamHandle prev{};
    StreamScope(int d, void *s) : dev(d) {
        if (TVMFFIEnvSetStream(kDLCUDA, d, s, &prev)) {
            throw std::runtime_error("cannot set FlashInfer stream");
        }
    }
    ~StreamScope() { TVMFFIEnvSetStream(kDLCUDA, dev, prev, nullptr); }
};
struct View {
    int64_t n, one = 1;
    DLTensor t{};
    View(void *p, int64_t size, DLDataType dt, int dev, bool host = false) : n(size) {
        t = {p, {host ? kDLCPU : kDLCUDA, host ? 0 : dev}, 1, dt, &n, &one, 0};
    }
    View(FiDecodeTensor &a, int rank, int dev) { t = {a.data, {kDLCUDA, dev}, rank, bf, a.shape, a.stride, 0}; }
    TensorView get() const { return TensorView(&t); }
};
struct Buf {
    void *p = nullptr;
    size_t size = 0;
    bool host = false;
    Buf() = default;
    Buf(const Buf &) = delete;
    void init(size_t n, bool h = false) {
        size = std::max<size_t>(n, 1);
        host = h;
        if (h) {
            ck(cudaMallocHost(&p, size));
        } else {
            ck(cudaMalloc(&p, size));
        }
    }
    ~Buf() {
        if (p) {
            if (host) {
                cudaFreeHost(p);
            } else {
                cudaFree(p);
            }
        }
    }
};
struct Mod {
    int dev;
    Module mod;
    Function plan, run, sizes;
    Mod(const char *file, int d) : dev(d), mod(Module::LoadFromFile(file)), plan(mod->GetFunction("plan").value()), run(mod->GetFunction("run").value()), sizes(mod->GetFunction("workspace_size").value()) {
        const std::string path = file;
        if (path.substr(path.find_last_of('/') + 1) != "batch_decode_with_kv_cache_dtype_q_bf16_dtype_kv_bf16_dtype_o_bf16_dtype_idx_i32_head_dim_qk_128_head_dim_vo_128_posenc_0_use_swa_False_use_logits_cap_False.so") {
            throw std::runtime_error("expected FlashInfer 0.7.1 BF16 D128 global-attention module");
        }
        int current;
        ck(cudaGetDevice(&current));
        cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop, d));
        if (current != d || prop.major != 8 || prop.minor != 0) {
            throw std::runtime_error("FlashInfer decode requires current SM80 device");
        }
    }
};
struct Upload {
    Buf host;
    cudaEvent_t done{};
    bool pending = false;
    void init(size_t n) {
        host.init(n, true);
        ck(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    }
    void wait() {
        if (pending) {
            ck(cudaEventSynchronize(done));
        }
        pending = false;
    }
    ~Upload() {
        if (done) {
            cudaEventDestroy(done);
        }
    }
};
struct Slot {
    Mod &m;
    cudaStream_t stream;
    int b, h, hk, page, cap;
    Buf meta, fw, iw, hw;
    Upload uploads[2];
    size_t turn = 0;
    std::vector<I> oldptr, oldids;
    Array<int64_t> plan_info;
    std::vector<int64_t> launch;
    uint64_t updates{}, plans{}, table_updates{}, transferred{};
    Slot(Mod &mod, void *s, int rows, int heads, int kv, int p, int capacity) : m(mod), stream(static_cast<cudaStream_t>(s)), b(rows), h(heads), hk(kv), page(p), cap(capacity) {
        if (b <= 0 || h <= 0 || hk <= 0 || h % hk || page <= 0 || cap < b) {
            throw std::runtime_error("invalid FlashInfer profile");
        }
        auto n = (size_t(2) * b + 1 + cap) * sizeof(I);
        meta.init(n);
        for (auto &u : uploads) {
            u.init(n);
        }
    }
    ~Slot() {
        cudaStreamSynchronize(stream);
        if (plan_done) {
            cudaEventDestroy(plan_done);
        }
        if (std::getenv("INFINIOPS_FLASHINFER_STATS")) {
            std::fprintf(stderr, "FlashInfer slot rows=%d cap=%d updates=%llu plans=%llu page_id_uploads=%llu metadata_bytes=%llu device_bytes=%zu\n", b, cap, (unsigned long long)updates, (unsigned long long)plans, (unsigned long long)table_updates, (unsigned long long)transferred, meta.size + fw.size + iw.size);
        }
    }
    I *data() { return static_cast<I *>(meta.p); }
    void prepare(const I *ptr, const I *ids, const I *last, bool fixed) {
        if (ptr[0] != 0 || ptr[b] > cap) {
            throw std::runtime_error("FlashInfer index capacity exceeded");
        }
        bool replan = oldptr.empty() || !std::equal(oldptr.begin(), oldptr.end(), ptr);
        bool newids = oldids.size() != size_t(ptr[b]) || !std::equal(oldids.begin(), oldids.end(), ids);
        auto &u = uploads[turn++ % 2];
        u.wait();
        auto *host = static_cast<I *>(u.host.p);
        // Last lengths first, then offsets and physical IDs: steady-state upload is B ints.
        std::copy_n(last, b, host);
        if (replan || newids) {
            std::copy_n(ptr, b + 1, host + b);
        }
        if (newids) {
            std::copy_n(ids, ptr[b], host + 2 * b + 1);
        }
        size_t nbytes = (size_t(b) + (replan || newids ? size_t(b) + 1 : 0) + (newids ? ptr[b] : 0)) * sizeof(I);
        ck(cudaMemcpyAsync(data(), host, nbytes, cudaMemcpyHostToDevice, stream));
        ++updates;
        transferred += nbytes;
        plans += replan;
        table_updates += newids;
        if (replan) {
            StreamScope scope(m.dev, stream);
            View ip(host + b, b + 1, ints, m.dev, true), probe(meta.p, 1, bf, m.dev);
            auto args = [&](Function &fn, auto... prefix) { return fn(prefix..., ip.get(), b, h, hk, page, true, -1, 0., 128, 128, probe.get(), probe.get()).template cast<Array<int64_t>>(); };
            if (!fw.p) {
                auto sz = args(m.sizes, probe.get());
                fw.init(sz[0]);
                iw.init(sz[1]);
                hw.init(sz[1], true);
            } else { // Planner rewrites its pinned scratch; fence only its previous upload.
                ck(cudaEventSynchronize(plan_done));
            }
            View f(fw.p, fw.size, bytes, m.dev), i(iw.p, iw.size, bytes, m.dev), hp(hw.p, hw.size, bytes, m.dev, true);
            auto info = args(m.plan, f.get(), i.get(), hp.get());
            std::vector<int64_t> layout(info.begin(), info.end());
            if (fixed && !launch.empty() && launch != layout) {
                throw std::runtime_error("FlashInfer graph launch layout changed");
            }
            if (!plan_done) {
                ck(cudaEventCreateWithFlags(&plan_done, cudaEventDisableTiming));
            }
            ck(cudaEventRecord(plan_done, stream));
            launch = std::move(layout);
            plan_info = std::move(info);
            oldptr.assign(ptr, ptr + b + 1);
        }
        if (newids) {
            oldids.assign(ids, ids + ptr[b]);
        }
        ck(cudaEventRecord(u.done, stream));
        u.pending = true;
    }
    cudaEvent_t plan_done{};
    void run(FiDecodeTensor &q, FiDecodeTensor &k, FiDecodeTensor &v, FiDecodeTensor &o, double scale) {
        StreamScope scope(m.dev, stream);
        View f(fw.p, fw.size, bytes, m.dev), i(iw.p, iw.size, bytes, m.dev), ptr(data() + b, b + 1, ints, m.dev), ids(data() + 2 * b + 1, cap, ints, m.dev), last(data(), b, ints, m.dev);
        m.run(f.get(), i.get(), plan_info, View(q, 3, m.dev).get(), View(k, 4, m.dev).get(), View(v, 4, m.dev).get(), ptr.get(), ids.get(), last.get(), View(o, 3, m.dev).get(), nullptr, 0, -1, false, nullptr, 0., scale, 1., 0.0001);
    }
};
const FiDecodeApi api{
    [](void **m, const char *f, int d) { return safe([&] { *m = new Mod(f, d); }); }, [](void *m) { delete static_cast<Mod *>(m); },
    [](void **s, void *m, void *st, int b, int h, int k, int p, int cap) { return safe([&] { *s = new Slot(*static_cast<Mod *>(m), st, b, h, k, p, cap); }); },
    [](void *p) { delete static_cast<Slot *>(p); },
    [](void *p, const I *a, const I *b, const I *c, bool f) { return safe([&] { static_cast<Slot *>(p)->prepare(a, b, c, f); }); },
    [](void *p, FiDecodeTensor q, FiDecodeTensor k, FiDecodeTensor v, FiDecodeTensor o, double s) { return safe([&] { static_cast<Slot *>(p)->run(q, k, v, o, s); }); }};
} // namespace
extern "C" const FiDecodeApi *infini_flashinfer_decode_v1() { return &api; }
