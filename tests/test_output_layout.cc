#include <infini/ops/contracts/add.h>
#include <infini/ops/detail/output_layout.h>
#include <infini/ops/rules/row_views_v1.h>
// Exercise the real factory in a local Registry without publishing a second
// registration anchor that could preempt the installed product's symbol.
#undef INFINIOPS_REGISTER_PROVIDER
#define INFINIOPS_REGISTER_PROVIDER(name, factory)
#include "../providers/cpu/add.cc"

#include <iostream>
#include <random>
#include <set>
#include <stdexcept>

using namespace infini::ops;
using Contract = contracts::Add;
void require(bool value) {
  if (!value) throw std::runtime_error("output layout regression");
}
Tensor view(void *p, const Tensor::Shape &shape, const Tensor::Strides &strides) {
  return Tensor(p, shape, DataType::kFloat32, Device(Device::Type::kCpu), strides);
}
int main() {
  using detail::OutputLayout;
  // Independent small-layout oracle; include zero strides and singleton axes.
  std::mt19937 random(712039), placement(1221);
  for (int trial = 0; trial < 1200; ++trial) {
    const std::size_t rank = 1 + random() % 4;
    Tensor::Shape shape(rank); Tensor::Strides strides(rank);
    std::vector<std::size_t> offsets{0};
    for (std::size_t i = 0; i < rank; ++i) {
      shape[i] = 1 + random() % 4; strides[i] = random() % 13;
      std::vector<std::size_t> expanded;
      for (auto offset : offsets)
        for (std::size_t j = 0; j < shape[i]; ++j)
          expanded.push_back(offset + j * strides[i]);
      offsets = std::move(expanded);
    }
    const bool distinct = std::set<std::size_t>(offsets.begin(), offsets.end()).size() == offsets.size();
    require(detail::classify_output_layout(view(nullptr, shape, strides)) ==
            (distinct ? OutputLayout::Disjoint : OutputLayout::Overlapping));
    // The multi-view proof may be more conservative than the exact classifier.
    // Compare with the original individual view and pair checks on live ranges.
    float data[512]{};
    const auto read = view(data, shape, strides);
    const auto write = view(data + placement() % 160, shape, strides);
    const bool expected = rules::stateful_detail::view(read, false, true) &&
                          rules::stateful_detail::view(write, true, true) &&
                          rules::stateful_detail::relationship(read, write, true);
    require(rules::multi_view_detail::validate({&read}, {&write}, true).supported == expected);
    require(!expected || distinct);
  }
  require(detail::classify_output_layout(view(nullptr, {2,3}, {3,2}), 0) == OutputLayout::Disjoint);
  require(detail::classify_output_layout(view(nullptr, {2,3}, {4,2}), 0) == OutputLayout::Overlapping);
  require(detail::classify_output_layout(view(nullptr, {1000000000,2}, {3,1000000001}), 0) == OutputLayout::Disjoint);
  require(detail::classify_output_layout(view(nullptr, {2,2,2}, {2,3,4}), 0) == OutputLayout::Unproven);
  require(detail::classify_output_layout(view(nullptr, {2,2,2}, {2,3,4}), 8) == OutputLayout::Disjoint);
  require(detail::classify_output_layout(view(nullptr, {2,2,2}, {2,3,5}), 8) == OutputLayout::Overlapping);
  require(detail::classify_output_layout(view(nullptr, {0,3}, {0,0}), 0) == OutputLayout::Disjoint);
  require(detail::classify_output_layout(view(nullptr, {1,3}, {0,1}), 0) == OutputLayout::Disjoint);

  // Shared multi-view rules allow absent inputs and overlapping readers,
  // but must validate every writable layout and every live alias on rebind.
  {
    using rules::row_views::validate;
    float buffer[20]{};
    auto src = view(buffer, {2, 3}, {0, 1});
    auto dst = view(buffer + 3, {2, 3}, {1, 2});
    auto next = view(buffer + 9, {2, 3}, {4, 1});
    auto overlap = view(buffer + 8, {2, 3}, {4, 1});
    auto repeated = view(buffer + 9, {2, 3}, {0, 1});
    auto missing = view(nullptr, {2, 3}, {3, 1});
    require(validate({&src, nullptr, &src}, {&dst, &next}, true).supported);
    require(!validate({&src}, {&dst, &overlap}, true));
    require(!validate({}, {&dst, &dst}, true));
    require(!validate({&dst}, {&dst}, true));
    require(validate({&dst}, {&dst}, true, {{&dst, &dst}}).supported);
    require(!validate({nullptr, &overlap}, {&dst}, true));
    require(!validate({}, {&dst, &repeated}, true));
    require(!validate({&missing}, {&dst}, true));
    require(validate({&missing}, {&dst}, false).supported);
  }

  // Run the real provider through the real generated public contract and Plan.
  Context context(Device(Device::Type::kCpu));
  sdk::Registry registry; registry.add(cpu_add()); registry.freeze();
  float a[6] = {1,2,3,4,5,6}, b[3] = {10,20,30};
  std::vector<float> storage(10, -99), rebound(10, -77);
  auto input = view(a, {2,3}, {3,1});
  auto other = view(b, {3}, {1});
  auto output = view(storage.data()+1, {2,3}, {3,2});
  Contract::Args args{input, other, output};
  auto plan = registry.prepare<Contract>(context, args, {});
  plan.run(context, args);
  const std::size_t offsets[] = {0,2,4,3,5,7};
  const float expected[] = {11,22,33,14,25,36};
  for (std::size_t i=0; i<6; ++i) require(storage[1+offsets[i]] == expected[i]);
  for (auto i : {0,2,7,9}) require(storage[i] == -99);
  auto rebind = view(rebound.data()+1, {2,3}, {3,2});
  plan.run(context, Contract::Args{input, other, rebind});
  for (std::size_t i=0; i<6; ++i) require(rebound[1+offsets[i]] == expected[i]);
  auto collision = view(storage.data()+1, {2,3}, {4,2});
  require(!Contract::validate(context, {input, other, collision}, {}, true));
  auto negative = view(storage.data()+1, {2,3}, {3,-1});
  require(!Contract::validate(context, {input, other, negative}, {}, true));
  require(!Contract::validate(context, {input, other, input}, {}, true));
  std::cout << "OUTPUT_LAYOUT_AND_REAL_ADD_PASSED trials=1200\n";
}
