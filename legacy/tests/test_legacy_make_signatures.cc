#include <infini/ops/compat/operator.h>
#include <iostream>
#include <stdexcept>
#include <typeinfo>
#include <vector>

using namespace infini::ops;
struct Key {};
struct DerivedConfig : Config {};
struct TensorLike {
  const Tensor &tensor;
  int marker = 17;
  auto data() const { return tensor.data(); }
  auto shape() const { return tensor.shape(); }
  auto strides() const { return tensor.strides(); }
  auto dtype() const { return tensor.dtype(); }
  auto device() const { return tensor.device(); }
};
static_assert(detail::IsTensorLike<TensorLike>::value, "must exercise TensorLike fallback");
struct Trace {
  int calls = 0;
  bool configured = false, derived = false, fail = false;
  std::vector<int> args;
} trace;
int protocol_calls = 0;
bool eligible = true;
const std::vector<Tensor> *observed_list = nullptr;
int tag(const Tensor &) { return 10; }
int tag(const std::vector<Tensor> &v) { return 100 + int(v.size()); }
int tag(const TensorLike &v) { return v.marker; }
int tag(int v) { return v; }
namespace infini::ops::compat {
template <> struct Binding<Key> {
  template <class... A>
  static bool can(const Config &c, const A &...a) {
    ++protocol_calls; trace.args = {tag(a)...};
    trace.derived = dynamic_cast<const DerivedConfig *>(&c) != nullptr;
    if (trace.fail) throw std::runtime_error("binding failure");
    return eligible;
  }
  template <class... A> static void call_default(const A &...a) {
    ++protocol_calls; trace.args = {tag(a)...};
    if (trace.fail) throw std::runtime_error("binding failure");
  }
  template <class... A>
  static void call_default(const std::vector<Tensor> &v, const A &...a) {
    observed_list = &v;
    ++protocol_calls; trace.args = {tag(v), tag(a)...};
  }
  template <class... A>
  static std::unique_ptr<Operator<Key>> make(const Config &c, A &&...a) {
    ++trace.calls; trace.configured = true;
    trace.derived = dynamic_cast<const DerivedConfig *>(&c) != nullptr;
    trace.args = {tag(a)...};
    if (trace.fail) throw std::runtime_error("binding failure");
    return nullptr;
  }
  template <class... A>
  static std::unique_ptr<Operator<Key>> make_default(A &&...a) {
    ++trace.calls; trace.configured = false; trace.derived = false;
    trace.args = {tag(a)...};
    if (trace.fail) throw std::runtime_error("binding failure");
    return nullptr;
  }
};
}
void require(bool b) { if (!b) throw std::runtime_error("Make signature mismatch"); }
template <class F> void check(F f, bool configured, bool derived, std::vector<int> args) {
  const int before = trace.calls;
  require(!f());
  require(trace.calls == before + 1 && trace.configured == configured &&
          trace.derived == derived && trace.args == args);
}
int main() {
  using Op = Operator<Key>;
  Config c; const Config cc;
  DerivedConfig d; const DerivedConfig cd;
  Tensor t(nullptr, Tensor::Shape{1}); const Tensor ct(nullptr, Tensor::Shape{1});
  std::vector<Tensor> v{t, ct}; const std::vector<Tensor> cv{ct};
  int n = 3; const int cn = 4;
  TensorLike like{t}; const TensorLike clike{ct};
  using Result = std::unique_ptr<Op>;
  using ConfigTensor = Result (*)(const Config &, Tensor, int &&);
  using ConfigVector = Result (*)(const Config &, std::vector<Tensor>, int &&);
  using DefaultTensor = Result (*)(Tensor, int &&);
  using DefaultVector = Result (*)(std::vector<Tensor>, int &&);
  const auto fct = static_cast<ConfigTensor>(&Op::template Make<int>);
  const auto fcv = static_cast<ConfigVector>(&Op::template Make<int>);
  const auto fdt = static_cast<DefaultTensor>(&Op::template Make<int>);
  const auto fdv = static_cast<DefaultVector>(&Op::template Make<int>);
  check([&] { return fct(cc, ct, 31); }, true, false, {10,31});
  check([&] { return fcv(cc, cv, 32); }, true, false, {101,32});
  check([&] { return fdt(ct, 33); }, false, false, {10,33});
  check([&] { return fdv(cv, 34); }, false, false, {101,34});
  check([&] { return Op::Make(c, t); }, true, false, {10});
  check([&] { return Op::Make(cc, ct, n); }, true, false, {10,3});
  check([&] { return Op::Make(d, t, cn); }, true, true, {10,4});
  check([&] { return Op::Make(cd, ct, 5); }, true, true, {10,5});
  check([&] { return Op::Make(DerivedConfig{}, Tensor(nullptr, Tensor::Shape{1}), 6); }, true, true, {10,6});
  check([&] { return Op::Make<int>(cc, ct, 7); }, true, false, {10,7});
  check([&] { return Op::Make<int &, const int &>(cc, ct, n, cn); }, true, false, {10,3,4});
  check([&] { return Op::Make<int, int>(d, t, 8, 9); }, true, true, {10,8,9});
  check([&] { return Op::Make<Tensor, int>(cc, ct, 11); }, true, false, {10,11});
  check([&] { return Op::Make<>(cc, ct); }, true, false, {10});
  check([&] { return Op::Make<int>(c, cv, 12); }, true, false, {101,12});
  check([&] { return Op::Make(c, v, 13); }, true, false, {102,13});
  check([&] { return Op::Make<std::vector<Tensor>, int>(cc, cv, 25); }, true, false, {101,25});
  check([&] { return Op::Make(c, std::vector<Tensor>{t}, 14); }, true, false, {101,14});
  check([&] { return Op::Make<int>(ct, 15); }, false, false, {10,15});
  check([&] { return Op::Make<int &, const int &>(ct, n, cn); }, false, false, {10,3,4});
  check([&] { return Op::Make<>(t); }, false, false, {10});
  check([&] { return Op::Make<Tensor, int>(ct, 16); }, false, false, {10,16});
  check([&] { return Op::Make<int>(cv, 18); }, false, false, {101,18});
  check([&] { return Op::Make(std::vector<Tensor>{t}, 19); }, false, false, {101,19});
  check([&] { return Op::Make(TensorLike{ct}, 20); }, false, false, {17,20});
  check([&] { return Op::Make(cc, TensorLike{ct}, 27); }, true, false, {17,27});
  check([&] { return Op::Make(like); }, false, false, {17});
  check([&] { return Op::Make(clike); }, false, false, {17});
  check([&] { return Op::Make(TensorLike{ct}); }, false, false, {17});
  check([&] { return Op::Make(cc, like); }, true, false, {17});
  check([&] { return Op::Make(cc, clike); }, true, false, {17});
  check([&] { return Op::Make(cc, TensorLike{ct}); }, true, false, {17});
  check([&] { return Op::Make(like, n); }, false, false, {17,3});
  check([&] { return Op::Make(like, cn); }, false, false, {17,4});
  check([&] { return Op::Make(like, 35); }, false, false, {17,35});
  check([&] { return Op::Make(clike, n); }, false, false, {17,3});
  check([&] { return Op::Make(clike, cn); }, false, false, {17,4});
  check([&] { return Op::Make(clike, 36); }, false, false, {17,36});
  check([&] { return Op::Make(TensorLike{ct}, n); }, false, false, {17,3});
  check([&] { return Op::Make(TensorLike{ct}, cn); }, false, false, {17,4});
  check([&] { return Op::Make(cc, like, n); }, true, false, {17,3});
  check([&] { return Op::Make(cc, like, cn); }, true, false, {17,4});
  check([&] { return Op::Make(cc, like, 37); }, true, false, {17,37});
  check([&] { return Op::Make(cc, clike, n); }, true, false, {17,3});
  check([&] { return Op::Make(cc, clike, cn); }, true, false, {17,4});
  check([&] { return Op::Make(cc, clike, 38); }, true, false, {17,38});
  check([&] { return Op::Make(cc, TensorLike{ct}, n); }, true, false, {17,3});
  check([&] { return Op::Make(cc, TensorLike{ct}, cn); }, true, false, {17,4});
  check([&] { return Op::Make(like, cn, n, 39); }, false, false, {17,4,3,39});
  check([&] { return Op::Make(clike, cn, cn, 40); }, false, false, {17,4,4,40});
  check([&] { return Op::Make(TensorLike{ct}, cn, cn); }, false, false, {17,4,4});
  check([&] { return Op::Make(cc, like, cn, n, 41); }, true, false, {17,4,3,41});
  check([&] { return Op::Make(cc, clike, cn, cn, 42); }, true, false, {17,4,4,42});
  check([&] { return Op::Make(cc, TensorLike{ct}, cn, cn); }, true, false, {17,4,4});
  check([&] { return Op::Make(cc, 28, 29); }, true, false, {28,29});
  check([&] { return Op::Make(Tensor(nullptr, Tensor::Shape{1}), 30); }, false, false, {10,30});
  check([&] { return Op::Make(std::vector<Tensor>{}); }, false, false, {100});
  check([&] { return Op::Make(21, 22, 23); }, false, false, {21,22,23});
  // Clang rejects the former overlapping const-ref pack and by-value first
  // Tensor overloads for these all-const argument lists.
  check([&] { return Op::Make(c, ct, ct, cn, ct); }, true, false, {10,10,4,10});
  check([&] { return Op::Make(cc, ct, ct, cn, ct); }, true, false, {10,10,4,10});
  check([&] { return Op::Make(ct, ct, cn, ct); }, false, false, {10,10,4,10});
  check([&] { return Op::Make(c, cv, ct, cn); }, true, false, {101,10,4});
  check([&] { return Op::Make(cv, ct, cn); }, false, false, {101,10,4});
  check([&] { return Op::Make<const Tensor &>(cc, ct, ct, cn, ct); }, true, false, {10,10,4,10});
  check([&] { return Op::Make<const Tensor &>(ct, ct, cn, ct); }, false, false, {10,10,4,10});
  check([&] { return Op::Make<Tensor, Tensor, int, Tensor>(cc, ct, ct, cn, ct); }, true, false, {10,10,4,10});
  check([&] { return Op::Make<const Tensor &, const Tensor &, const int &, const Tensor &>(ct, ct, cn, ct); }, false, false, {10,10,4,10});
  using ConstTail = Result (*)(const Config &, Tensor, const Tensor &, const int &, const Tensor &);
  const auto const_tail = static_cast<ConstTail>(
      &Op::template Make<const Tensor &, const int &, const Tensor &>);
  check([&] { return const_tail(cc, ct, ct, cn, ct); }, true, false, {10,10,4,10});
  trace.fail = true; const int before = trace.calls; bool caught = false;
  try { (void)Op::Make<int>(cc, ct, 24); }
  catch (const std::runtime_error &e) { caught = std::string(e.what()) == "binding failure"; }
  require(caught && trace.calls == before + 1);
  caught = false;
  try { (void)Op::Make<int>(ct, 26); }
  catch (const std::runtime_error &e) { caught = std::string(e.what()) == "binding failure"; }
  require(caught && trace.calls == before + 2 && !trace.configured);
  require(trace.calls == 70);
  trace.fail = false;
  const int make_calls = trace.calls;
  using CanTensor = bool (*)(const Config &, Tensor, const int &);
  using CanList = bool (*)(const Config &, std::vector<Tensor>, const int &);
  using CallTensor = void (*)(Tensor, const int &);
  const auto can_tensor = static_cast<CanTensor>(&Op::template CanMake<int>);
  const auto can_list = static_cast<CanList>(&Op::template CanMake<int>);
  const auto call_tensor = static_cast<CallTensor>(&Op::template Call<int>);
  using CanExplicitFirst = bool (*)(const Config &, const Tensor &, const int &);
  using CallExplicitFirst = void (*)(const Tensor &, const int &);
  const auto can_first = static_cast<CanExplicitFirst>(&Op::template CanMake<Tensor>);
  const auto call_first = static_cast<CallExplicitFirst>(&Op::template Call<Tensor>);
  require(can_first(cc, ct, cn));
  call_first(ct, cn);
  require(can_tensor(cd, ct, cn) && trace.derived && trace.args == std::vector<int>({10,4}));
  require(can_list(cc, cv, cn) && trace.args == std::vector<int>({101,4}));
  require(Op::CanMake(cc, ct, ct, cn, ct));
  require((Op::CanMake<Tensor, int, Tensor>(cc, ct, ct, cn, ct)));
  require((Op::CanMake<Tensor, Tensor, int, Tensor>(cc, ct, ct, cn, ct)));
  require((Op::CanMake<Tensor, int>(cc, cv, ct, cn)));
  require((Op::CanMake<std::vector<Tensor>, Tensor, int>(cc, cv, ct, cn)));
  require((Op::CanMake<Tensor>(cc, ct, cn)));
  require((Op::CanMake<Tensor>(cc, ct, ct)));
  require((Op::CanMake<Tensor, Tensor>(cc, ct, ct, cn)));
  require((Op::CanMake<std::vector<Tensor>>(cc, cv, cn)));
  require((Op::CanMake<std::vector<Tensor>, Tensor>(cc, cv, ct, cn)));
  require(Op::CanMake(cc, clike, cn));
  require((Op::CanMake<const Tensor &, const int &>(cc, ct, cn)));
  require((Op::CanMake<const Tensor &>(cc, ct, ct)));
  require((Op::CanMake<const Tensor &, const Tensor &, const int &>(cc, ct, ct, cn)));
  require((Op::CanMake<const std::vector<Tensor> &, const int &>(cc, cv, cn)));
  require((Op::CanMake<const TensorLike &, const int &>(cc, clike, cn)));
  eligible = false;
  require(!Op::CanMake(cc, ct, cn));
  eligible = true;
  call_tensor(ct, cn);
  require(trace.args == std::vector<int>({10,4}));
  Op::Call(ct, ct, cn, ct);
  Op::Call<Tensor, int, Tensor>(ct, ct, cn, ct);
  Op::Call<Tensor, Tensor, int, Tensor>(ct, ct, cn, ct);
  require(trace.args == std::vector<int>({10,10,4,10}));
  Op::Call<Tensor>(ct, cn);
  require(trace.args == std::vector<int>({10,4}));
  Op::Call<Tensor>(ct, ct);
  require(trace.args == std::vector<int>({10,10}));
  Op::Call<Tensor, Tensor>(ct, ct, cn);
  require(trace.args == std::vector<int>({10,10,4}));
  Op::Call<const Tensor &, const int &>(ct, cn);
  require(trace.args == std::vector<int>({10,4}));
  Op::Call<const Tensor &>(ct, ct);
  require(trace.args == std::vector<int>({10,10}));
  Op::Call<const Tensor &, const Tensor &, const int &>(ct, ct, cn);
  require(trace.args == std::vector<int>({10,10,4}));
  Op::Call(cv, cn);
  require(observed_list == &cv);
  Op::Call<std::vector<Tensor>, int>(cv, cn);
  Op::Call(clike, cn);
  require(trace.args == std::vector<int>({17,4}));
  trace.fail = true; caught = false;
  try { Op::Call<int>(ct, cn); } catch (const std::runtime_error &) { caught = true; }
  require(caught); caught = false;
  try { (void)Op::CanMake<int>(cc, ct, cn); } catch (const std::runtime_error &) { caught = true; }
  require(caught && trace.calls == make_calls && protocol_calls == 36);
  struct ExtendedConfig : Cloneable<Config, ExtendedConfig> { int value = 37; };
  struct ExtendedHandle : Cloneable<Handle, ExtendedHandle> { int value = 41; };
  ExtendedConfig ec; ExtendedHandle eh;
  auto cloned_c = ec.Clone(); auto cloned_h = eh.Clone();
  require(dynamic_cast<ExtendedConfig *>(cloned_c.get())->value == 37);
  require(dynamic_cast<ExtendedHandle *>(cloned_h.get())->value == 41);
  std::cout << "LEGACY_MAKE_SIGNATURE_MATRIX_PASSED calls=" << trace.calls << "\n";
}
