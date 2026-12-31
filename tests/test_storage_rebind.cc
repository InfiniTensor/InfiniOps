#include <infini/ops/storage/rebind.h>

#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace rt = infini::rt;
namespace storage = infini::ops::storage;
using D = rt::DataType;
using V = std::vector<std::int64_t>;

static void check(bool ok) {
  if (!ok)
    throw std::runtime_error("storage rebind invariant violated");
}

template <class Exception, class F> static void reject(F f) {
  try {
    f();
  } catch (const Exception &) {
    return;
  }
  throw std::runtime_error("unexpected rebind success");
}

// Use host imports, so the contract test requires no device allocation.
static rt::Storage host() {
  auto owner = std::make_shared<std::array<std::uint64_t, 64>>();
  return rt::Storage::import(rt::Device{rt::Device::Type::kCpu}, owner->data(),
                             sizeof(*owner), owner, rt::MemoryKind::Host);
}

static void lifetime() {
  auto dst = rt::Tensor::bind(host(), 0, {{2}, D::kFloat32, {}});
  auto old = dst;
  std::weak_ptr<void> retained;
  {
    auto root = host();
    auto src = rt::Tensor::bind(root.region(16, 48), 8,
                                {{2, 3}, D::kFloat32, {1, 3}});
    retained = root.retain();
    check(&storage::rebind(dst, src) == &dst);
    check(dst.data() == src.data() && dst.strides()[1] == 3);
    check(dst.storage().id() == root.id() && dst.byte_offset(root) == 24);
    check(old.storage().id() != dst.storage().id());
    static_cast<unsigned char *>(dst.mutable_data())[0] = 7;
    check(static_cast<const unsigned char *>(src.data())[0] == 7);
    check(static_cast<const unsigned char *>(old.data())[0] == 0);
    check(&storage::rebind(dst, dst) == &dst);
    reject<std::invalid_argument>(
        [&] { storage::rebind(dst, src, -1, {2, 2}, {4, 1}); });
    auto flat = storage::view(src, 0, {4});
    storage::rebind(dst, flat);
    check(&storage::rebind(dst, dst, -1, {2, 2}, {4, 1}) == &dst);
    check(dst.byte_offset(root) == 20 && dst.strides()[0] == 4);
    check(src.byte_offset(root) == 24 && src.strides()[0] == 1);
    // The enclosing allocation has room, the visible region does not.
    reject<std::out_of_range>([&] { storage::rebind(dst, flat, -3, {1}); });
    reject<std::out_of_range>([&] { storage::rebind(dst, flat, 9, {2}); });
  }
  check(!retained.expired() && static_cast<const unsigned char *>(dst.data())[4] == 7);
  storage::rebind(dst, old);
  check(retained.expired());
}

static void validation() {
  auto src = rt::Tensor::bind(host(), 8, {{4}, D::kInt32, {}});
  auto dst = rt::Tensor::bind(host(), 0, {{1}, D::kInt32, {}});
  auto old = dst;
  auto unchanged = [&] {
    check(dst.storage().id() == old.storage().id() && dst.data() == old.data());
    check(dst.ndim() == 1 && dst.shape()[0] == 1 && dst.strides()[0] == 1);
  };
  const auto large = std::numeric_limits<std::int64_t>::max();
  const auto small = std::numeric_limits<std::int64_t>::min();
  for (const auto delta : {small, large, std::int64_t{-3}, std::int64_t{126}}) {
    reject<std::out_of_range>([&] { storage::rebind(dst, src, delta, {1}); });
    unchanged();
  }
  reject<std::invalid_argument>([&] { storage::rebind(dst, src, 0, {-1}); });
  reject<std::invalid_argument>([&] { storage::rebind(dst, src, 0, {1}, {-1}); });
  reject<std::invalid_argument>(
      [&] { storage::rebind(dst, src, 0, {2, 1}, {1}); });
  reject<std::out_of_range>(
      [&] { storage::rebind(dst, src, 0, {2}, {126}); });
  reject<std::length_error>(
      [&] { storage::rebind(dst, src, 0, {0, 2, large}); });
  reject<std::length_error>(
      [&] { storage::rebind(dst, src, 0, {3}, {large}); });
  auto other = rt::Tensor::bind(host(), 0, {{3}, D::kFloat32, {}});
  reject<std::invalid_argument>([&] { storage::rebind(dst, other); });
  reject<std::invalid_argument>(
      [&] { storage::rebind(dst, other, 0, {1}); });
  // A zero-byte foreign descriptor checks device identity without a driver.
  auto foreign = rt::Storage::import(rt::Device{rt::Device::Type::kNvidia},
                                     nullptr, 0, std::make_shared<int>(0),
                                     rt::MemoryKind::Device);
  auto remote = rt::Tensor::bind(foreign, 0, {{0}, D::kInt32, {}});
  reject<std::invalid_argument>([&] { storage::rebind(dst, remote); });
  reject<std::invalid_argument>([&] { storage::rebind(dst, remote, 0, {0}); });
  auto moved = std::move(other);
  reject<std::invalid_argument>([&] { storage::rebind(dst, other); });
  reject<std::invalid_argument>([&] { storage::view(other, 0, {1}); });
  reject<std::invalid_argument>([&] { storage::rebind(other, moved); });
  unchanged();

  auto empty = storage::view(src, 126, {2, 0, 3});
  check(empty.numel() == 0 && empty.byte_offset() == src.storage().capacity());
  check(empty.strides()[0] == 3 && empty.strides()[1] == 3);
  auto scalar = storage::view(src, -2, {});
  check(scalar.ndim() == 0 && scalar.numel() == 1 && scalar.byte_offset() == 0);
  for (const auto &strides : {V{0, 1}, V{1, 1}}) {
    storage::rebind(dst, src, 0, {2, 3}, strides);
    check(dst.access() == rt::Access::ReadOnly && dst.data() == src.data());
    reject<std::invalid_argument>([&] { dst.mutable_data(); });
  }
  storage::rebind(dst, src.read_only());
  reject<std::invalid_argument>([&] { dst.mutable_data(); });
  storage::rebind(dst, src.read_only(), 0, {1});
  reject<std::invalid_argument>([&] { dst.mutable_data(); });
  check(src.access() == rt::Access::ReadWrite);
}

static V read_list() {
  std::size_t n;
  if (!(std::cin >> n) || n > 32)
    throw std::invalid_argument("invalid test rank");
  V result(n);
  for (auto &x : result)
    if (!(std::cin >> x))
      throw std::invalid_argument("missing test dimension");
  return result;
}

// The Python differential driver compares actual aliased bytes, offset and
// strides. Each element in the imported storage carries a unique byte tag.
static void reference() {
  const std::array<D, 6> types{D::kFloat16, D::kBFloat16, D::kFloat32,
                              D::kFloat64, D::kInt32, D::kInt64};
  std::size_t type;
  int direct;
  std::int64_t delta;
  while (std::cin >> type >> direct >> delta) {
    auto sizes = read_list();
    auto strides = read_list();
    const auto dtype = types.at(type);
    auto dst = rt::Tensor::bind(host(), 0, {{1}, dtype, {}});
    const auto width = dst.element_size();
    auto root = host().region(0, 64 * width);
    using Strides = std::vector<std::ptrdiff_t>;
    auto src = rt::Tensor::bind(
        root, 3 * width,
        {{3, 4}, dtype, direct ? Strides{1, 5} : Strides{4, 1}});
    for (int i = 0; i < 64; ++i)
      std::memset(static_cast<char *>(root.mutable_data()) + i * width, i, width);
    try {
      if (direct == 1)
        storage::rebind(dst, src);
      else
        storage::rebind(dst, src, delta, sizes, strides);
    } catch (const std::invalid_argument &) {
      std::cout << "reject\n";
      continue;
    } catch (const std::out_of_range &) {
      std::cout << "reject\n";
      continue;
    }
    check(dst.storage().id() == root.id() && dst.dtype() == dtype);
    check(dst.numel() <= 4096);
    std::cout << dst.byte_offset() / width << " " << dst.ndim();
    for (auto n : dst.shape())
      std::cout << " " << n;
    for (auto s : dst.strides())
      std::cout << " " << s;
    for (std::size_t i = 0; i < dst.numel(); ++i) {
      std::size_t index = 0, rest = i;
      for (auto j = dst.ndim(); j-- > 0;) {
        index += rest % dst.shape()[j] * dst.strides()[j];
        rest /= dst.shape()[j];
      }
      auto byte = static_cast<const unsigned char *>(dst.data())[index * width];
      std::cout << " " << int(byte);
    }
    std::cout << "\n";
  }
}

int main(int argc, char **argv) {
  if (argc == 2 && std::string(argv[1]) == "--reference") {
    reference();
    return 0;
  }
  lifetime();
  validation();
  std::cout << "storage lifetime, access, bounds, failure atomicity passed\n";
}
