#include "../../../../providers/hygon/dtk/rms_norm/qualification.h"

#include <infini/ops/contracts/rms_norm.h>

#include <array>
#include <iostream>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::RmsNorm;

void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
} // namespace

int main() {
  try {
    const Device device(Device::Type::kHygon, 0);
    const Context context(device);
    constexpr auto fp32 = DataType::kFloat32;
    std::array<float, 32> input{}, output{};
    std::array<float, 4> weight{};
    const Tensor x(input.data(), {2, 2, 4}, fp32, device, {16, 5, 1});
    const Tensor w(weight.data(), {4}, fp32, device);
    const Tensor y(output.data(), {2, 2, 4}, fp32, device, {16, 5, 1});
    require(bool(Contract::validate(context, {x, w, y}, {}, false)),
            "public padded rank-three case");
    require(bool(hygon::qualify_rms_norm(context, x, w, y)),
            "Hygon padded rank-three case");
    require(bool(Contract::validate(context, {x, w, x}, {}, false)),
            "public contract permits exact input alias");
    const auto alias = hygon::qualify_rms_norm(context, x, w, x);
    require(bool(alias), "Hygon accepts exact input alias");
    const Tensor partial(input.data() + 1, {2, 2, 4}, fp32, device, {16, 5, 1});
    require(!Contract::validate(context, {x, w, partial}, {}, false),
            "public contract rejects partial overlap");

    constexpr auto rows = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const Tensor scalar_weight(nullptr, {1}, fp32, device);
    const Tensor largest(nullptr, {rows, 1}, fp32, device);
    require(bool(hygon::qualify_rms_norm(context, largest, scalar_weight, largest)),
            "Hygon accepts the metadata-only grid boundary");
    const Tensor overflow(nullptr, {rows / 2 + 1, 2, 1}, fp32, device);
    const auto excessive = hygon::qualify_rms_norm(context, overflow, scalar_weight, overflow);
    require(!excessive && excessive.reason == "Hygon RMSNorm exceeds the native row grid limit",
            "Hygon rejects overflow before narrowing the native grid");

    const Tensor empty(nullptr, {0, 1}, fp32, device);
    require(!hygon::qualify_rms_norm(context, empty, scalar_weight, empty),
            "Hygon rejects a zero-block launch");
    const Tensor fp16_weight(nullptr, {4}, DataType::kFloat16, device);
    require(bool(hygon::qualify_rms_norm(context, x, fp16_weight, y)),
            "Hygon accepts FP16 weight");
    const Tensor fp64_weight(nullptr, {4}, DataType::kFloat64, device);
    require(!hygon::qualify_rms_norm(context, x, fp64_weight, y),
            "Hygon rejects FP64 weight");
    require(!hygon::qualify_rms_norm(Context(Device(Device::Type::kNvidia, 0)), x, w, y),
            "provider stays inside the Hygon device domain");
    std::cout << "HYGON_RMS_METADATA_QUALIFICATION_PASSED\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
