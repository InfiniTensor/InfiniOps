#pragma once

#include <stdexcept>
#include <tuple>
#include <type_traits>

namespace infini::ops::compat {

// Detection uses the original by-value formal signature, never borrowed Args.
// A merely callable overload could accept conversions and hide the Key's
// actual overload. Missing/hidden exact signatures must use the Key entry.
template <class Concrete, class Values, class = void>
struct HasExactNativeExecute : std::false_type {};

template <class Concrete, class... Formal>
struct HasExactNativeExecute<
    Concrete, std::tuple<Formal...>,
    std::void_t<decltype(static_cast<void (Concrete::*)(Formal...) const>(
        &Concrete::operator()))>> : std::true_type {};

// Qualified=true is an explicit eligibility grant for the reviewed,
// manifest-pinned migration implementations. It is not a general provider
// optimization: a member function template or an intermediate class can hide
// an inherited formal overload even when the exact member-pointer test passes.
// Generic/unreviewed providers retain formal Key dispatch by default.
// Qualification changes neither provider selection nor Contract validation.
template <class Key, class Concrete, class Contract, bool Qualified = false>
void execute_native(const Concrete &kernel,
                    const typename Contract::Args &args) {
  if constexpr (Qualified && HasExactNativeExecute<Concrete, typename Contract::Values>::value) {
    std::apply([&](const auto &...values) { kernel.Concrete::operator()(values...); }, args);
  } else if constexpr (std::is_base_of_v<Key, Concrete>) {
    std::apply([&](const auto &...values) {
      if constexpr (std::is_invocable_v<const Key &, decltype(values)...>)
        static_cast<const Key &>(kernel)(values...);
      else
        throw std::invalid_argument("unsupported invocation for this prepared overload");
    }, args);
  } else {
    throw std::invalid_argument("unsupported invocation for this prepared overload");
  }
}

} // namespace infini::ops::compat
