// Compile against the standalone provider; no framework or Python process.
#include "flashinfer_decode_api.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#include <stdexcept>
#include <vector>

namespace {
void check(const char *err) {
    if (err) {
        throw std::runtime_error(err);
    }
}
void cu(cudaError_t e) {
    if (e != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(e));
    }
}
struct Tensor {
    FiDecodeTensor t{};
    size_t n = 1;
    Tensor(std::initializer_list<int64_t> dims) {
        int i = dims.size();
        for (auto it = std::rbegin(dims); it != std::rend(dims); ++it) {
            --i;
            t.shape[i] = *it;
            t.stride[i] = n;
            n *= *it;
        }
        cu(cudaMalloc(&t.data, n * 2));
    }
    ~Tensor() { cudaFree(t.data); }
};
} // namespace
int main(int argc, char **argv) try {
    if (argc != 2) {
        return 2;
    }
    constexpr int B = 32, H = 8, D = 128, P = 256, N = 18;
    const auto *api = infini_flashinfer_decode_v1();
    void *mod = nullptr, *slot = nullptr;
    cudaStream_t s{};
    cu(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    check(api->open(&mod, argv[1], 0));
    check(api->create(&slot, mod, s, B, H, H, P, B * 16));
    Tensor q{B, H, D}, k{N, P, H, D}, v{N, P, H, D}, out{B, H, D};
    cu(cudaMemsetAsync(q.t.data, 0, q.n * 2, s));
    cu(cudaMemsetAsync(k.t.data, 0, k.n * 2, s));
    std::vector<__nv_bfloat16> hv(v.n), y(out.n);
    for (size_t i = 0; i < v.n; ++i) {
        hv[i] = __float2bfloat16(float(i / (P * H * D)));
    }
    cu(cudaMemcpyAsync(v.t.data, hv.data(), v.n * 2, cudaMemcpyHostToDevice, s));
    std::array<int32_t, B + 1> ip{};
    std::array<int32_t, B> last{};
    std::vector<int32_t> ids;
    auto update = [&](int length, int rot, bool uneven = false) {ids.clear();for(int r=0;r<B;++r){
        int live=length-(uneven?r%3:0),pages=(live+P-1)/P;last[r]=(live-1)%P+1;
        for(int i=0;i<pages;++i){ids.push_back((r+i+rot)%N);
}ip[r+1]=ids.size();
    }check(api->prepare(slot,ip.data(),ids.data(),last.data(),true)); };
    auto launch = [&] { check(api->run(slot, q.t, k.t, v.t, out.t, 1. / std::sqrt(D))); };
    update(2048, 0);
    launch();
    cu(cudaStreamSynchronize(s));
    cudaGraph_t g{};
    cudaGraphExec_t exec{};
    cu(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    launch();
    cu(cudaStreamEndCapture(s, &g));
    cu(cudaGraphInstantiate(&exec, g, 0));
    auto verify = [&] {
        cu(cudaGraphLaunch(exec, s));
        cu(cudaMemcpyAsync(y.data(), out.t.data, out.n * 2, cudaMemcpyDeviceToHost, s));
        cu(cudaStreamSynchronize(s));
        for (int r = 0; r < B; ++r) {
            int total = 0, sum = 0;
            for (int i = ip[r]; i < ip[r + 1]; ++i) {
                int n = i + 1 == ip[r + 1] ? last[r] : P;
                total += n;
                sum += n * ids[i];
            }
            for (int i = 0; i < H * D; ++i) {
                if (std::abs(__bfloat162float(y[r * H * D + i]) - float(sum) / total) > 0.065f) {
                    throw std::runtime_error("stale KV layout or data");
                }
            }
        }
    };
    verify();
    update(2048, 5);
    verify();
    update(2049, 5, true);
    verify();
    update(3073, 11, true);
    verify();
    std::vector<double> prep;
    using clock = std::chrono::steady_clock;
    for (int i = 0; i < 40; ++i) {
        auto t = clock::now();
        check(api->prepare(slot, ip.data(), ids.data(), last.data(), true));
        prep.push_back(std::chrono::duration<double, std::micro>(clock::now() - t).count());
        cu(cudaGraphLaunch(exec, s));
        cu(cudaStreamSynchronize(s));
    }
    std::sort(prep.begin(), prep.end());
    std::printf("PASS: same-size request replacement, ragged page boundaries and graph replay; warm prepare host median %.2f us\n", prep[prep.size() / 2]);
    cu(cudaGraphExecDestroy(exec));
    cu(cudaGraphDestroy(g));
    api->destroy(slot);
    api->close(mod);
    cu(cudaStreamDestroy(s));
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
