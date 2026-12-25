// CPU checks for transfer planning over real RT-owned storage. Only the
// submission callback is replaced. Device suites exercise actual async DMA.
#include "../providers/common/copy/contiguous_cat.h"
#include "../providers/common/copy/direct_copy.h"
#include <infini/ops/rt.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace rt = infini::rt;
namespace ops = infini::ops;
namespace movement = ops::movement;
using Cat = ops::contracts::Cat;

static void check(bool ok) {
  if (!ok) throw std::runtime_error("RT memory operator invariant failed");
}

int main() {
  const rt::Device cpu{rt::Device::Type::kCpu, 0};
  rt::MemoryManager manager(cpu);
  auto client = manager.bind("transfer", nullptr);
  const auto type = rt::DataType::kInt32;
  const auto ctx = ops::make_context(client);
  {
    auto scratch = ctx.acquire_workspace(128);
    check(client.stats().live_allocations == 1);
  }
  check(client.stats().live_allocations == 0);
  {
    auto x = client.empty({{4}, type, {}});
    auto y = client.empty({{3, 6}, type, {}});
    auto padded = y.narrow(1, 1, 4);
    auto ro = x.read_only();
    check(ops::read(ctx, ro).data() == x.data());
    check(ops::write(ctx, padded).data() == padded.data());
    bool rejected = false;
    try { (void)ops::write(ctx, ro); } catch (const std::exception &) { rejected = true; }
    check(rejected);
    auto *src = static_cast<int *>(x.mutable_data());
    auto *dst = static_cast<int *>(y.mutable_data());
    for (int i = 0; i < 4; ++i) src[i] = i + 1;
    std::fill_n(dst, 18, -1);
    auto runs = movement::transfer::Runs::describe(padded.view(), x.view(), padded.view());
    check(runs.count == 3 && runs.bytes == 4 * sizeof(int));
    runs.each(padded.view(), x.view(), padded.view(), 0,
              [](char *out, const char *in, std::size_t n) { std::memcpy(out, in, n); });
    for (int i = 0; i < 18; ++i)
      check(dst[i] == (i % 6 == 0 || i % 6 == 5 ? -1 : i % 6));
    check(!movement::DirectCopy::prepare(ctx, {x.view(), x.view()}));
    check(!movement::transfer::supports(ctx));
  }
  check(!client.stats().live_allocations);

  // Prepare without addresses and rebind twice, including a nonzero origin,
  // broadcast source rows, empty list member, negative axis and padding.
  const ops::Tensor a(nullptr, {2, 2}, type, cpu, {0, 1});
  const ops::Tensor b(nullptr, {2, 1}, type, cpu, {1, 1});
  const ops::Tensor empty(nullptr, {2, 0}, type, cpu, {1, 1});
  const ops::Tensor out(nullptr, {2, 3}, type, cpu, {5, 1});
  const movement::contiguous_cat::Layout layout({{a, empty, b}, out}, {-1});
  for (int start : {7, 19}) {
    auto lhs = client.empty({{1, 2}, type, {}});
    auto rhs = client.empty({{2, 1}, type, {}});
    auto full = client.empty({{2, 5}, type, {}});
    auto read = lhs.broadcast_to({2, 2});
    auto write = full.narrow(1, 1, 3);
    auto *x = static_cast<int *>(lhs.mutable_data());
    auto *y = static_cast<int *>(rhs.mutable_data());
    auto *z = static_cast<int *>(full.mutable_data());
    x[0] = start; x[1] = start + 1;
    y[0] = 27; y[1] = 42;
    std::fill_n(z, 10, -1);
    Cat::Args live{{read.view(), empty, rhs.view()}, write.view()};
    check(bool(Cat::validate(ctx, live, {-1}, true)));
    int copies = 0;
    layout.execute(nullptr, live, [&](rt::runtime::Stream, char *dst, const char *src,
                                      std::size_t rows, std::size_t n, std::size_t pitch) {
      for (std::size_t i = 0; i < rows; ++i) {
        std::memcpy(dst + i * pitch, src + i * n, n);
        ++copies;
      }
    });
    check(copies == 4);
    int expected[] = {-1, start, start+1, 27, -1, -1, start, start+1, 42, -1};
    check(std::equal(z, z + 10, expected));
  }
  check(!client.stats().live_allocations);
}
