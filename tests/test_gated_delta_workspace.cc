#include "common/gated_delta_workspace.h"

#include <limits>
#include <stdexcept>

using namespace infini::ops;

int main() {
  alignas(128) float storage[128]{};
  Context ctx(Device(Device::Type::kCpu, 0));
  const auto tensor = [&](float *p) { return Tensor(p, {2}, DataType::kFloat32, ctx.device); };
  using Args = contracts::GatedDeltaRuleBackward::Args;
  auto check = [&](const Args &a, bool valid, std::size_t bytes = 128) {
    try {
      provider_detail::check_gated_delta_workspace(ctx, a, bytes, 128);
    } catch (const std::invalid_argument &) {
      if (!valid) return;
      throw;
    }
    if (!valid) throw std::runtime_error("accepted invalid GDR workspace");
  };
  const Tensor x = tensor(storage + 30), y = tensor(storage + 64);
  const Args args{x, x, x, x, x, x, y, y, y, y, y};
  ctx.workspace_size_in_bytes = 128;
  check(args, false);
  ctx.workspace = storage + 32;
  check(args, true);
  check(args, false, 0);
  ctx.workspace_size_in_bytes = 127;
  check(args, false);
  ctx.workspace_size_in_bytes = 128;
  ctx.workspace = storage + 33;
  check(args, false);
  ctx.workspace = reinterpret_cast<void *>(std::numeric_limits<std::uintptr_t>::max() - 127);
  check(args, false);
  ctx.workspace = storage + 32;
  for (int pos = 0; pos < 11; ++pos) {
    for (float *address : {storage + 31, storage + 32, storage + 63, storage + 64}) {
      const auto arg = [&](int i) { return i == pos ? tensor(address) : x; };
      const Args rebound{arg(0), arg(1), arg(2), arg(3), arg(4), arg(5),
                         arg(6), arg(7), arg(8), arg(9), arg(10)};
      check(rebound, address == storage + 64);
    }
  }
}
