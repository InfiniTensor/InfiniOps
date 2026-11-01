// Diagnostic only: allocation interception changes timing. Not qualification.
#include <infini/ops.h>
#include <execinfo.h>
#include <array>
#include <cstdlib>
#include <iostream>
#include <new>
#include <vector>
using namespace infini::ops;
namespace {
struct Allocation { std::size_t bytes; int count; void *frames[24]; };
std::array<Allocation, 128> samples;
thread_local bool counting = false, tracing = false, inside = false;
std::size_t allocations = 0, bytes = 0, sample_count = 0;
void record(std::size_t size) {
  if (inside || !counting) return;
  inside = true;
  ++allocations;
  bytes += size;
  if (tracing && sample_count < samples.size()) {
    auto &sample = samples[sample_count++];
    sample.bytes = size;
    sample.count = backtrace(sample.frames, 24);
  }
  inside = false;
}
}
void *operator new(std::size_t size) {
  record(size);
  if (auto *p = std::malloc(size ? size : 1)) return p;
  throw std::bad_alloc();
}
void *operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void *p) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }
template<class Invoke> void profile(const char *name, Invoke invoke) {
  for (int i = 0; i < 2000; ++i) invoke();
  allocations = bytes = sample_count = 0;
  counting = true;
  for (int i = 0; i < 100; ++i) invoke();
  counting = false;
  std::cout << "{\"mode\":\"" << name << "\",\"invocations\":100,\"allocations\":"
            << allocations << ",\"bytes\":" << bytes << "}\n";
  tracing = counting = true;
  invoke();
  counting = tracing = false;
  std::cerr << "MODE " << name << " SAMPLES " << sample_count << '\n';
  for (std::size_t i = 0; i < sample_count; ++i) {
    std::cerr << "ALLOCATION " << i << " BYTES " << samples[i].bytes << '\n';
    backtrace_symbols_fd(samples[i].frames, samples[i].count, 2);
  }
}
int main() {
  void *stack[24]; backtrace(stack, 24);
  std::vector<float> a(64), b(64), out(64), expected(64);
  for (std::size_t i = 0; i < 64; ++i) {
    a[i] = (int(i % 17) - 8) * .125f;
    b[i] = (int((i * 3) % 13) - 6) * .0625f;
    expected[i] = a[i] + .5f * b[i];
  }
  const Device device(Device::Type::kCpu, 0);
  const Tensor av(a.data(), {64}, DataType::kFloat32, device);
  const Tensor bv(b.data(), {64}, DataType::kFloat32, device);
  const Tensor ov(out.data(), {64}, DataType::kFloat32, device);
  const double alpha = .5;
  Config config; config.set_implementation_index(0);
  Handle handle;
  if (!Add::CanMake(config, av, bv, alpha, ov)) return 2;
  auto plan = Add::Make(config, av, bv, alpha, ov);
  profile("call", [&] { Add::Call(handle, config, av, bv, alpha, ov); });
  if (out != expected) return 3;
  profile("prepared", [&] { (*plan)(handle, av, bv, alpha, ov); });
  if (out != expected) return 4;
  std::cout << "{\"output_verified\":true}\n";
}
