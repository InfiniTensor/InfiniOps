// Linux x86_64 diagnostic only. The signal handler records RIP without
// allocating or unwinding; symbolization runs after the timer is disabled.
#include <infini/ops.h>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <dlfcn.h>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <sys/time.h>
#include <ucontext.h>
#include <vector>
using namespace infini::ops;
namespace {
constexpr std::size_t capacity = 50000;
std::uintptr_t pcs[capacity];
volatile std::sig_atomic_t count = 0;
void sample(int, siginfo_t *, void *raw) {
  const auto index = count;
  if (index < static_cast<std::sig_atomic_t>(capacity)) {
    pcs[index] = static_cast<ucontext_t *>(raw)->uc_mcontext.gregs[REG_RIP];
    count = index + 1;
  }
}
std::string quote(const std::string &value) {
  std::string result = "\"";
  for (char c : value) {
    if (c == '\\' || c == '"') result += '\\';
    result += c;
  }
  return result + "\"";
}
}
int main() {
  constexpr std::size_t iterations = 10000000;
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
  for (int i = 0; i < 2000; ++i) (*plan)(handle, av, bv, alpha, ov);
  struct sigaction action{};
  action.sa_sigaction = sample;
  action.sa_flags = SA_SIGINFO | SA_RESTART;
  sigemptyset(&action.sa_mask);
  if (sigaction(SIGPROF, &action, nullptr)) return 3;
  const itimerval timer{{0, 1000}, {0, 1000}};
  if (setitimer(ITIMER_PROF, &timer, nullptr)) return 4;
  const auto start = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < iterations; ++i)
    (*plan)(handle, av, bv, alpha, ov);
  const auto finish = std::chrono::steady_clock::now();
  const itimerval disabled{};
  if (setitimer(ITIMER_PROF, &disabled, nullptr)) return 5;
  if (out != expected) return 6;
  const double elapsed = std::chrono::duration<double, std::nano>(finish-start).count();
  std::map<std::pair<std::string, std::string>, std::size_t> symbols;
  std::map<std::pair<std::string, std::uintptr_t>, std::size_t> offsets;
  for (std::sig_atomic_t i = 0; i < count; ++i) {
    Dl_info info{};
    dladdr(reinterpret_cast<void *>(pcs[i]), &info);
    const std::string module = info.dli_fname ? info.dli_fname : "unknown";
    const std::string symbol = info.dli_sname ? info.dli_sname : "unknown";
    ++symbols[{module, symbol}];
    ++offsets[{module, pcs[i]-reinterpret_cast<std::uintptr_t>(info.dli_fbase)}];
  }
  std::cout << std::setprecision(17)
            << "{\"purpose\":\"SIGPROF RIP diagnostic; no timing qualification\","
            << "\"iterations\":" << iterations << ",\"requested_interval_us\":1000,"
            << "\"samples\":" << count << ",\"elapsed_ns\":" << elapsed
            << ",\"output_verified\":true,\"symbols\":[";
  bool first = true;
  for (const auto &entry : symbols) {
    if (!first) std::cout << ',';
    first = false;
    std::cout << "{\"module\":" << quote(entry.first.first)
              << ",\"symbol\":" << quote(entry.first.second)
              << ",\"samples\":" << entry.second << '}';
  }
  std::cout << "],\"offsets\":[";
  first = true;
  for (const auto &entry : offsets) {
    if (!first) std::cout << ',';
    first = false;
    std::cout << "{\"module\":" << quote(entry.first.first)
              << ",\"offset\":" << entry.first.second
              << ",\"samples\":" << entry.second << '}';
  }
  std::cout << "]}\n";
}
