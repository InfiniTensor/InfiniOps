#include <infini/ops/compat/native_execute.h>

#include <iostream>
#include <stdexcept>

using namespace infini::ops::compat;

template <class... T> struct Contract {
  using Values = std::tuple<T...>;
  using Args = std::tuple<const T &...>;
};

struct AddKey {
  mutable int result = 0;
  virtual ~AddKey() = default;
  virtual void operator()(int input, int alpha) const = 0;
  void operator()(int input) const { (*this)(input, 3); }
};

struct FullOnly : AddKey {
  void operator()(int input, int alpha) const override {
    result = input * alpha;
  }
};

struct InheritShort : AddKey {
  using AddKey::operator();
  void operator()(int input, int alpha) const override {
    result = input * alpha;
  }
};

// NVIDIA adapters commonly inherit the implementation from a shared CUDA
// class without declaring another operator() in the final specialization.
struct WrappedFull : FullOnly {};

struct ConversionKey {
  mutable int result = 0;
  virtual ~ConversionKey() = default;
  void operator()(int) const { result = 10; }
  virtual void operator()(double) const = 0;
};

struct ConversionTrap : ConversionKey {
  void operator()(double) const override { result = 20; }
};

struct TemplateTrap : ConversionKey {
  void operator()(double) const override { result = 20; }
  template <class T> void operator()(T) const { result = 30; }
};

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

int main() {
  try {
    using Full = Contract<int, int>;
    using Short = Contract<int>;
    const int input = 7, alpha = 2;
    const Full::Args full_args{input, alpha};
    const Short::Args short_args{input};
    static_assert(HasExactNativeExecute<FullOnly, Full::Values>::value);
    static_assert(!HasExactNativeExecute<FullOnly, Full::Args>::value);
    static_assert(!HasExactNativeExecute<FullOnly, Short::Values>::value);

    FullOnly full;
    execute_native<AddKey, FullOnly, Full, true>(full, full_args);
    require(full.result == 14, "qualified full override changed result");
    execute_native<AddKey, FullOnly, Short, true>(full, short_args);
    require(full.result == 21,
            "hidden short overload did not use Key fallback");

    static_assert(HasExactNativeExecute<InheritShort, Short::Values>::value);
    InheritShort inherited;
    execute_native<AddKey, InheritShort, Short, true>(inherited, short_args);
    require(inherited.result == 21, "using-inherited short overload changed");

    static_assert(HasExactNativeExecute<WrappedFull, Full::Values>::value);
    WrappedFull wrapped;
    execute_native<AddKey, WrappedFull, Full, true>(wrapped, full_args);
    require(wrapped.result == 14, "inherited concrete implementation changed");

    // Invocability alone accepts the wrong overload via int -> double.
    static_assert(std::is_invocable_v<const ConversionTrap &, const int &>);
    static_assert(!HasExactNativeExecute<ConversionTrap, Short::Values>::value);
    ConversionTrap conversion;
    conversion.ConversionTrap::operator()(input);
    require(conversion.result == 20, "conversion negative control failed");
    execute_native<ConversionKey, ConversionTrap, Short, true>(conversion,
                                                               short_args);
    require(conversion.result == 10,
            "conversion bypassed exact signature guard");

    // Exact signatures do not alone prove arbitrary provider equivalence.
    // A function template can hide Key::operator(int). Default qualification
    // must remain false, preserving the Key's formal overload for this case.
    static_assert(HasExactNativeExecute<TemplateTrap, Short::Values>::value);
    TemplateTrap templated;
    templated.TemplateTrap::operator()(input);
    require(templated.result == 30, "template negative control failed");
    execute_native<ConversionKey, TemplateTrap, Short>(templated, short_args);
    require(templated.result == 10,
            "unqualified provider used hidden template");
    execute_native<ConversionKey, TemplateTrap, Short, false>(templated,
                                                              short_args);
    require(templated.result == 10, "explicit generic path changed overload");

    std::cout << "PASS exact native signature + hidden/using overloads + "
                 "conversion rejection + generic template fallback\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
