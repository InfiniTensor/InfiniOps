// Standalone device regression for the installed Hygon DTK matmul provider.
// Run with one visible device. The caller supplies its expected PCI bus ID.
#include "../cuda_eager_fixture.h"
#include <infini/ops/contracts/matmul.h>

#include <iostream>
#include <strings.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using BF = infini::rt::BFloat16;
using Op = contracts::Matmul;
constexpr auto dtype = DataType::kBFloat16;

struct Storage {
  explicit Storage(std::size_t n) : host(n + 2, BF{0xffff}) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    device.reset(p);
  }

  std::size_t bytes() const { return host.size() * sizeof(BF); }
  BF *data() { return static_cast<BF *>(device.get()) + 1; }
  void upload() {
    checked(cudaMemcpy(device.get(), host.data(), bytes(), cudaMemcpyHostToDevice));
  }
  void verify() {
    std::vector<BF> actual(host.size());
    checked(cudaMemcpy(actual.data(), device.get(), bytes(), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < host.size(); ++i)
      require(actual[i].bits == host[i].bits, "storage mismatch");
  }

  std::vector<BF> host;
  std::unique_ptr<void, decltype(&cudaFree)> device{nullptr, cudaFree};
};

// Broadcast different axes of each operand. Include padding and a transposed
// view with an explicit zero batch stride. All three tile axes have tails.
constexpr int m = 65, n = 63, k = 33, pitch = k + 3;
struct Example {
  Storage a{2 * 3 * m * pitch}, b{4 * n * pitch}, y{2 * 4 * 3 * m * n};

  explicit Example(int seed) {
    for (int l = 0; l < 6 * m; ++l)
      for (int t = 0; t < k; ++t)
        a.host[1 + l * pitch + t] = BF::FromFloat(((l * 7 + t + seed) % 17 - 8) / 8.f);
    for (int l = 0; l < 4 * n; ++l)
      for (int t = 0; t < k; ++t)
        b.host[1 + l * pitch + t] = BF::FromFloat(((l + t * 3 + seed) % 19 - 9) / 8.f);
    a.upload();
    b.upload();
    y.upload();
    for (int h = 0; h < 24; ++h)
      for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
          const int row = ((h / 12 * 3 + h % 3) * m + i) * pitch;
          const int col = (h / 3 % 4 * n + j) * pitch;
          double dot = 0;
          for (int t = 0; t < k; ++t)
            dot += double(a.host[1 + row + t].ToFloat()) * b.host[1 + col + t].ToFloat();
          y.host[1 + (h * m + i) * n + j] = BF::FromFloat(dot);
        }
  }

  Op::Args args(Device d) {
    return {Tensor(a.data(), {2, 1, 3, m, k}, dtype, d,
                   {3 * m * pitch, 3 * m * pitch, m * pitch, pitch, 1}),
            Tensor(b.data(), {4, 3, k, n}, dtype, d, {n * pitch, 0, 1, pitch}),
            Tensor(y.data(), {2, 4, 3, m, n}, dtype, d)};
  }

  void verify() {
    a.verify();
    b.verify();
    y.verify();
  }
};

void exercise() {
  const Device device(Device::Type::kHygon, 0);
  Context ctx(device);
  Stream stream;
  ctx.stream = stream.handle;
  Example first(9), second(23);
  // Both examples upload on the default stream before the nonblocking run.
  checked(cudaStreamSynchronize(nullptr));
  const auto args = first.args(device);
  const auto &registry = sdk::global_registry();
  require(!registry.can_prepare<Op>(ctx, args, {true}), "accepted BF16 FullFp32");
  const Tensor alias(first.a.data(), args.out.shape(), dtype, device);
  require(!registry.can_prepare<Op>(ctx, {args.input, args.other, alias}, {}), "accepted alias");
  const Tensor wrong(first.b.data(), {5, 3, k, n}, dtype, device);
  require(!registry.can_prepare<Op>(ctx, {args.input, wrong, args.out}, {}), "accepted wrong batch");
  auto plan = functional::prepare_matmul(ctx, args.input, args.other, args.out);
  require(plan.provider_id() == "hygon_dtk.hygon.linear_algebra.matmul.strided", "wrong provider");
  require(plan.workspace_size_in_bytes() == 0, "unexpected workspace");
  plan.run(ctx, args);
  plan.run(ctx, second.args(device));
  checked(cudaStreamSynchronize(stream.handle));
  first.verify();
  second.verify();
}
} // namespace

int main(int argc, char **argv) {
  try {
    using namespace infini::ops::verification::cuda_fixture;
    require(argc == 2, "pass the expected PCI bus ID");
    int count = -1;
    checked(cudaGetDeviceCount(&count));
    require(count == 1, "expected a single visible device");
    char bus[64]{};
    checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
    require(strcasecmp(bus, argv[1]) == 0, "wrong PCI bus ID");
    checked(cudaSetDevice(0));
    exercise();
    std::cout << "PASS Hygon BF16 Matmul broadcast and rebinding on " << bus << '\n';
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
