#include <infini/ops/contracts/copy.h>
#include <infini/ops/local_providers.h>
#include "../../metax_device_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Copy = contracts::Copy;
using Word = std::uint16_t;

unsigned launches, blocks;
mcStream_t submitted;
} // namespace

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                           size_t bytes, mcStream_t stream) {
  ++launches;
  blocks = grid.x;
  submitted = stream;
  return __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
}

namespace {
struct Storage {
  std::vector<Word> host;
  Word *ptr = nullptr;
  explicit Storage(size_t count) : host(count + 32, 0xd5a5) {
    check(mcMalloc(reinterpret_cast<void **>(&ptr), host.size() * sizeof(Word)));
  }
  Storage(const Storage &) = delete;
  ~Storage() { mcFree(ptr); }
  void upload() {
    check(mcMemcpy(ptr, host.data(), host.size() * sizeof(Word), mcMemcpyHostToDevice));
  }
  void verify() const {
    std::vector<Word> actual(host.size());
    check(mcMemcpy(actual.data(), ptr, host.size() * sizeof(Word), mcMemcpyDeviceToHost));
    require(host == actual, "payload, padding or guard mismatch");
  }
};

enum class Source { HeadMajor, Transposed, Broadcast, TokenMajor };

void exercise(const sdk::Registry &reg, const Context &ctx, long tokens, Source src,
              long width, long pitch, bool fast, DataType dt = DataType::kBFloat16) {
  const long plane = tokens * width;
  Tensor::Shape shape{1, static_cast<size_t>(tokens), 8, static_cast<size_t>(width)};
  Tensor::Strides xs{8 * plane, width, plane, 1};
  if (src == Source::Transposed) xs = {8 * plane, 1, plane, tokens};
  if (src == Source::Broadcast) xs[2] = 0;
  if (src == Source::TokenMajor) xs = {8 * plane, 8 * width, width, 1};
  Tensor::Strides ys{pitch * tokens, pitch, width, 1};
  Storage x(8 * plane), y(pitch * tokens);
  // Exercise all 16-bit patterns, including signed zeros, infinities and NaN payloads.
  for (size_t i = 0; i < x.host.size(); ++i) x.host[i] = Word(i * 40503 + (i >> 16));
  x.upload();
  auto bind = [&](long a, long b) {
    return Copy::Args{Tensor(x.ptr + a, shape, dt, ctx.device, xs),
                      Tensor(y.ptr + b, shape, dt, ctx.device, ys)};
  };
  auto plan = reg.prepare<Copy>(ctx, bind(0, 0), {true});
  require(plan.provider_id() == std::string("pilot.metax.copy.0:") + Copy::hash, "wrong provider");
  require(plan.workspace_size_in_bytes() == 0, "unexpected workspace");
  for (int run = 0; run < (fast ? 4 : 1); ++run) {
    const long a = 8 + (run == 1);
    const long b = 8 + (run == 2) + (run == 3 ? 8 * width : 0);
    std::fill(y.host.begin(), y.host.end(), 0xd5a5);
    y.upload();
    launches = 0;
    plan.run(ctx, bind(a, b));
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(launches == 1 && submitted == ctx.stream, "unexpected submission");
    const bool packed = fast && (run == 0 || run == 3);
    const unsigned expected = !packed ? (8 * plane + 255) / 256
                              : src == Source::Transposed ? (tokens + 63) / 64 * 8
                                                         : (tokens * 72 + 255) / 256;
    require(blocks == expected, "unexpected copy path");
    for (long t = 0; t < tokens; ++t)
      for (long h = 0; h < 8; ++h)
        for (long d = 0; d < width; ++d)
          y.host[b + t * pitch + h * width + d] = x.host[a + t * xs[1] + h * xs[2] + d * xs[3]];
    x.verify();
    y.verify();
    std::cout << "PASS tokens=" << tokens << " layout=" << int(src) << " width=" << width
              << " pitch=" << pitch << " offsets=" << a << "," << b << " blocks=" << blocks << "\n";
  }
}
} // namespace

int main() try {
  int count = 0;
  check(mcGetDeviceCount(&count));
  require(count == 1, "isolate one device");
  check(mcSetDevice(0));
  Context ctx(Device(Device::Type::kMetax, 0));
  infini::rt::set_runtime_device_type(ctx.device.type());
  Stream stream;
  ctx.stream = stream.value;
  sdk::Registry reg;
  sdk::register_local_providers(reg);
  reg.freeze();
  for (auto src : {Source::HeadMajor, Source::Transposed}) {
    for (long n : {1024, 1032, 4096}) exercise(reg, ctx, n, src, 72, 1152, true);
    exercise(reg, ctx, 1025, src, 72, 1152, src == Source::HeadMajor);
    exercise(reg, ctx, 1016, src, 72, 1152, false);
    exercise(reg, ctx, 1024, src, 71, 1152, false);
    exercise(reg, ctx, 1024, src, 72, 1153, false);
    exercise(reg, ctx, 1024, src, 72, 1152, false, DataType::kFloat16);
  }
  exercise(reg, ctx, 1024, Source::Broadcast, 72, 1152, false);
  exercise(reg, ctx, 1024, Source::TokenMajor, 72, 1152, false);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
