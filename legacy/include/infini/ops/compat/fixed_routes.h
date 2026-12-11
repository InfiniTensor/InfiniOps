#pragma once

#include <algorithm>
#include <array>
#include <string_view>
#include <tuple>
#include <vector>

#include <infini/ops/runtime.h>

namespace infini::ops::compat {
class LegacyRegistry;

namespace fixed_routes {
struct Route {
  std::string_view contract;
  std::string_view op;
  std::string_view provider;
  Device::Type device;
  std::size_t slot;

  constexpr auto key() const { return std::tuple(contract, device, slot); }
};

struct OperatorSlot {
  std::string_view op;
  Device::Type device;
  std::size_t slot;

  constexpr auto key() const { return std::tuple(op, device, slot); }
};

template <class Row> struct Range {
  const Row *begin = nullptr;
  const Row *end = nullptr;
};

class View {
public:
  constexpr View() = default;
  constexpr View(const Route *routes, const OperatorSlot *slots,
                 std::size_t size)
      : routes_(routes), slots_(slots), size_(size) {}

  Range<Route> all() const {
    if (!size_)
      return {};
    return {routes_, routes_ + size_};
  }
  Range<OperatorSlot> all_slots() const {
    if (!size_)
      return {};
    return {slots_, slots_ + size_};
  }
  std::size_t size() const { return size_; }

  Range<Route> for_contract(std::string_view contract) const {
    return find(routes_, contract, &Route::contract);
  }

  Range<OperatorSlot> for_operator(std::string_view op) const {
    return find(slots_, op, &OperatorSlot::op);
  }

private:
  template <class Row>
  Range<Row> find(const Row *rows, std::string_view key,
                  std::string_view Row::*field) const {
    if (!size_)
      return {};
    const auto last = rows + size_;
    const auto first = std::lower_bound(
        rows, last, key, [field](const Row &row, std::string_view value) {
          return row.*field < value;
        });
    const auto end = std::upper_bound(
        first, last, key, [field](std::string_view value, const Row &row) {
          return value < row.*field;
        });
    return {first, end};
  }

  const Route *routes_ = nullptr;
  const OperatorSlot *slots_ = nullptr;
  std::size_t size_ = 0;
};

// Generated, linked pinned routes have static lifetime. Ordinary source
// provider registration keeps using the existing ordered dynamic routes.
template <std::size_t Size> class Catalog {
public:
  constexpr explicit Catalog(std::array<Route, Size> routes)
      : routes_(sorted(routes)), slots_(sorted(make_slots(routes))) {}

  constexpr View view() const { return {routes_.data(), slots_.data(), Size}; }

private:
  static constexpr std::array<OperatorSlot, Size>
  make_slots(const std::array<Route, Size> &routes) {
    std::array<OperatorSlot, Size> result{};
    for (std::size_t i = 0; i < Size; ++i)
      result[i] = {routes[i].op, routes[i].device, routes[i].slot};
    return result;
  }

  template <class Row>
  static constexpr std::array<Row, Size> sorted(std::array<Row, Size> records) {
    for (std::size_t i = 1; i < Size; ++i) {
      const auto row = records[i];
      auto position = i;
      while (position && row.key() < records[position - 1].key()) {
        records[position] = records[position - 1];
        --position;
      }
      records[position] = row;
    }
    return records;
  }

  std::array<Route, Size> routes_;
  std::array<OperatorSlot, Size> slots_;
};

// Multiple linked catalogs share an index built once when the Registry
// freezes, without constructing route owners for each row.
class MergedCatalog {
public:
  explicit MergedCatalog(const std::vector<View> &views) {
    std::size_t size = 0;
    for (auto view : views)
      size += view.size();
    routes_.reserve(size);
    slots_.reserve(size);
    for (auto view : views) {
      const auto routes = view.all();
      const auto slots = view.all_slots();
      routes_.insert(routes_.end(), routes.begin, routes.end);
      slots_.insert(slots_.end(), slots.begin, slots.end);
    }
    const auto ordered = [](const auto &a, const auto &b) {
      return a.key() < b.key();
    };
    std::sort(routes_.begin(), routes_.end(), ordered);
    std::sort(slots_.begin(), slots_.end(), ordered);
  }

  View view() const { return {routes_.data(), slots_.data(), routes_.size()}; }

private:
  std::vector<Route> routes_;
  std::vector<OperatorSlot> slots_;
};
} // namespace fixed_routes
} // namespace infini::ops::compat
