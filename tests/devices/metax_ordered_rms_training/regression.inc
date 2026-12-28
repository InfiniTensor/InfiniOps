namespace {
using namespace infini::ops;
constexpr auto bf = DataType::kBFloat16;
unsigned calls;
float last_total;
bool reject_column;

// The selected row policy changes at 256 rows. Below the boundary use
// deliberately serial addition to catch any assumption of a fixed tree.
// Column tests use a different order from the retired eight-group shortcut.
float reduce_reference(const float *p, unsigned n, unsigned step, bool tree) {
  float slots[512]{};
  const unsigned lanes = tree ? std::min(n, 512u) : 1;
  for (unsigned i = 0; i < n; ++i) {
    const float x = p[i * step];
    auto &v = slots[i % lanes];
    v = std::isnan(x) ? __uint_as_float(__float_as_uint(x) | 0x00400000u) : v + x;
  }
  for (unsigned s = lanes / 2; s; s /= 2)
    for (unsigned i = 0; i < s; ++i) slots[i] += slots[i+s];
  return slots[0];
}

template<class C> struct Host final : sdk::Implementation<C> {
  bool column = false;
  explicit Host(const typename C::Attrs &v) {
    if constexpr (std::is_same_v<C, Sum>) column = v.dim->at(0) == 0;
  }
  std::size_t workspace_size_in_bytes() const override { return column ? 769 : 257; }
  Support binding_support(const Context &) const override {
    return column && reject_column ? Support::No("column binding") : Support::Yes();
  }
  void execute(const Context &c, const typename C::Args &a, const typename C::Attrs &v) override {
    ++calls;
    assert(c.workspace && !(reinterpret_cast<std::uintptr_t>(c.workspace) % 256));
    assert(c.workspace_size_in_bytes >= workspace_size_in_bytes());
    std::memset(c.workspace, 0x42, workspace_size_in_bytes());
    const auto *x = static_cast<const float *>(a.input.data());
    auto *y = static_cast<float *>(const_cast<void *>(a.out.data()));
    if constexpr (std::is_same_v<C, Sum>) {
      assert(a.input.ndim() == 2 && a.input.IsContiguous() && a.input.dtype() == fp);
      const unsigned n = a.input.size(0), d = a.input.size(1);
      if (column) {
        assert(!v.keepdim && a.out.numel() == d);
        for (unsigned j = 0; j < d; ++j) y[j] = reduce_reference(x+j,n,d,false);
      } else {
        assert(v.dim->at(0) == 1 && a.out.numel() == n);
        for (unsigned i = 0; i < n; ++i) y[i] = reduce_reference(x+i*d,d,1,n>=256);
        last_total = y[0];
      }
    } else if constexpr (std::is_same_v<C, Root>) {
      for (unsigned i = 0; i < a.out.numel(); ++i) y[i] = std::sqrt(x[i]);
    } else {
      const auto *z = static_cast<const float *>(a.other.data());
      for (unsigned i = 0; i < a.out.numel(); ++i) y[i] = x[i] / z[i];
    }
  }
};
template<class C> void install(sdk::Registry &r) {
  const auto id = std::string("local.") + C::key;
  r.add<C>({id, C::hash, Host<C>::supports,
    [](const Context &, const typename C::Args &, const typename C::Attrs &v) {
      return std::make_unique<Host<C>>(v);
    }, device});
  r.set_default<C>(device, id);
}

template<class Fn> void denied(Fn fn) {
  const auto before = calls;
  try { fn(); } catch (const std::invalid_argument &) { assert(before == calls); return; }
  assert(false && "invalid binding accepted");
}

void domains(const sdk::Registry &reg, Context ctx) {
  sdk::Registry missing;
  OrderedTraining::publish(missing);
  missing.freeze();
  for (std::size_t n : {1,255,256,1024,1025,8192,8193})
    for (std::size_t d : {255,256,257,2559,2560,2561}) {
      Tensor x(nullptr,{n,d},bf,ctx.device), w(nullptr,{d},bf,ctx.device), r(nullptr,{n},fp,ctx.device);
      Forward::Args f{x,{},w,{},x,r};
      Backward::Args b{x,{},x,w,r,x,{},w};
      const bool ok = (d == 256 && n <= 8192) || (d == 2560 && n <= 1024);
      assert(!missing.can_prepare<Forward>(ctx,f,{}));
      assert(!missing.can_prepare<Backward>(ctx,b,{}));
      assert(bool(reg.can_prepare<Forward>(ctx,f,{})) == ok);
      assert(bool(reg.can_prepare<Backward>(ctx,b,{})) == ok);
      if (!ok) continue;
      auto moved = ctx;
      moved.stream = reinterpret_cast<void *>(2);
      assert(!reg.can_prepare<Forward>(moved,f,{}));
      assert(!reg.can_prepare<Backward>(moved,b,{}));
      assert(!reg.can_prepare<Forward>(ctx,f,{-1.f}));
      Tensor stride(nullptr,{n,d},bf,ctx.device,{long(2*d),2});
      assert(!reg.can_prepare<Forward>(ctx,{stride,{},w,{},x,r},{}));
      assert(!reg.can_prepare<Backward>(ctx,{stride,{},x,w,r,x,{},{}},{}));
      f.skip.emplace(x); f.sum.emplace(x); b.dskip.emplace(x);
      assert(!reg.can_prepare<Forward>(ctx,f,{}));
      assert(!reg.can_prepare<Backward>(ctx,b,{}));
    }
  std::cout << "PASS 42 shapes, missing children, invalid stream, residual and stride guards\n";
}

Bits round_word(float f) {
  const auto bits = __float_as_uint(f);
  if (std::isnan(f)) return 0x7fc0;
  return Bits((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

void exercise(const sdk::Registry &reg, Context ctx, std::size_t n, std::size_t d) {
  std::vector<Bits> x(n*d), dy(n*d), w(d), y(n*d), dx(n*d), dw(d);
  std::vector<float> stats(n);
  const auto matrix = [&](auto &a) { return Tensor(a.data(), {n,d}, bf, ctx.device); };
  Tensor r(stats.data(), {n}, fp, ctx.device), weight(w.data(), {d}, bf, ctx.device);
  Forward::Args f{matrix(x), {}, weight, {}, matrix(y), r};
  Backward::Args b{matrix(dy), {}, matrix(x), weight, r, matrix(dx), {}, Tensor(dw.data(),{d},bf,ctx.device)};
  auto frozen = b;
  frozen.dw.reset();
  auto forward = reg.prepare<Forward>(ctx,f,{});
  auto backward = reg.prepare<Backward>(ctx,b,{});
  auto no_dw = reg.prepare<Backward>(ctx,frozen,{});
  const auto bytes = std::max(forward.workspace_size_in_bytes(),backward.workspace_size_in_bytes());
  assert(!forward.capture_safe() && !backward.capture_safe());
  assert(no_dw.workspace_size_in_bytes() < backward.workspace_size_in_bytes());
  std::vector<unsigned char> work(bytes+512,0xa5);
  auto *aligned = reinterpret_cast<unsigned char *>((reinterpret_cast<std::uintptr_t>(work.data())+255)&~std::uintptr_t(255));
  ctx.workspace = aligned;
  ctx.workspace_size_in_bytes = forward.workspace_size_in_bytes()-1;
  denied([&] { forward.run(ctx,f); });
  ctx.workspace_size_in_bytes = bytes;
  ctx.workspace = aligned+1;
  denied([&] { forward.run(ctx,f); });
  ctx.workspace = x.data();
  denied([&] { backward.run(ctx,b); });
  ctx.workspace = aligned;
  reject_column = true;
  denied([&] { backward.run(ctx,b); });
  reject_column = false;

  // Counterexample 1: independent XOR-32 totals lose all three small squares.
  x[0] = round_word(1.f);
  x[32] = x[64] = x[96] = round_word(0x1p-12f);
  forward.run(ctx,f);
  assert(last_total == (n >= 256 ? 1.f + 0x1p-23f : 1.f));
  // Counterexample 2: reducing 32-wide groups first yields dr=2^-24,
  // whereas the selected 512-distance tree gives 2^-23.
  std::fill(x.begin(),x.end(),round_word(1.f));
  dy[0] = round_word(1.f);
  dy[32] = dy[96] = round_word(0x1p-24f);
  dy[64] = round_word(-1.f);
  forward.run(ctx,f);
  const float inv = 1.f/std::sqrt(1.f+1.e-6f);
  assert(stats[0] == inv);
  no_dw.run(ctx,frozen);
  const float dr = n >= 256 ? 0x1p-23f : 0x1p-24f;
  assert(last_total == dr);
  assert(dx[1] == round_word(2.f*((dr*-0.5f)*((inv*inv)*inv)/float(d))));
  std::cout << "PASS T=" << n << " C=" << d << " dr=" << last_total << " dx[1]=" << widen(dx[1]) << '\n';

  // Counterexample 3: logical rows 0,1,8 are mixed by the old eight-way dw.
  std::fill(dy.begin(),dy.end(),0);
  dy[0] = round_word(1.f);
  dy[d] = round_word(0x1p-24f);
  dy[8*d] = round_word(-1.f);
  std::fill(stats.begin(),stats.end(),1.f);
  backward.run(ctx,b);
  assert(dw[0] == 0);

  // Pack [1,4,64,C] in logical head-major order from [1,64,4,C].
  // The same three terms cancel differently if the bridge passes physical rows.
  if (n == 256) {
    std::vector<Bits> physical(n*d);
    physical[0] = round_word(1.f);
    physical[4*d] = round_word(0x1p-24f);
    physical[d] = round_word(-1.f);
    for (std::size_t h=0;h<4;++h)
      for (std::size_t t=0;t<64;++t)
        std::copy_n(physical.data()+(4*t+h)*d,d,dy.data()+(64*h+t)*d);
    backward.run(ctx,b);
    assert(dw[0] == 0);
    std::copy(physical.begin(),physical.end(),dy.begin());
    backward.run(ctx,b);
    assert(dw[0] == round_word(0x1p-24f));
  }

  // General BF16 data. The same plans must accept a second workspace.
  std::vector<unsigned char> second(bytes+512,0x5a);
  auto *other = reinterpret_cast<unsigned char *>((reinterpret_cast<std::uintptr_t>(second.data())+255)&~std::uintptr_t(255));
  ctx.workspace = other;
  for (std::size_t j=0;j<d;++j) w[j] = round_word(float(int(j%11)-5)/16);
  for (std::size_t i=0;i<n*d;++i) {
    x[i] = round_word(float(int(i%43)-21)/13);
    dy[i] = round_word(float(int(i%17)-8)/7);
  }
  calls = 0;
  forward.run(ctx,f);
  backward.run(ctx,b);
  assert(calls == 5);
  std::vector<float> terms(d), cols(d);
  for (std::size_t row=0;row<n;++row) {
    const auto start = row*d;
    for (std::size_t j=0;j<d;++j) terms[j] = widen(x[start+j])*widen(x[start+j]);
    const float sum = reduce_reference(terms.data(),d,1,n>=256);
    const float v = 1.f/std::sqrt(sum*(1.f/float(d))+1.e-6f);
    assert(stats[row] == v);
    for (std::size_t j=0;j<d;++j) {
      const auto i=start+j;
      const float u=widen(x[i])*v;
      assert(y[i] == round_word(u*(1.f+widen(w[j]))));
      cols[j] += widen(dy[i])*u;
      terms[j] = (widen(dy[i])*(1.f+widen(w[j])))*widen(x[i]);
    }
    const float total=reduce_reference(terms.data(),d,1,n>=256);
    const float q=((total*-0.5f)*((v*v)*v))/float(d);
    for (std::size_t j=0;j<d;++j) {
      const auto i=start+j;
      const float p=widen(dy[i])*(1.f+widen(w[j]));
      assert(dx[i] == round_word(p*v+q*(widen(x[i])*2.f)));
    }
  }
  for (std::size_t j=0;j<d;++j) assert(dw[j] == round_word(cols[j]));
  const auto full_dx = dx;
  std::fill(dw.begin(),dw.end(),0x4321);
  calls = 0;
  no_dw.run(ctx,frozen);
  assert(calls == 1 && dx == full_dx);
  for (auto v : dw) assert(v == 0x4321);
  x[0] = 0x7fc1;
  forward.run(ctx,f);
  assert(std::isnan(stats[0]) && std::isfinite(stats[1]) && std::isnan(widen(y[d-1])));
  assert(aligned[bytes] == 0xa5 && other[bytes] == 0x5a);
}
} // namespace

int main() {
  sdk::Registry reg;
  install<Sum>(reg);
  install<Root>(reg);
  install<Div>(reg);
  OrderedTraining::publish(reg);
  reg.freeze();
  Context ctx{Device(device,0)};
  ctx.stream = reinterpret_cast<void *>(1);
  domains(reg,ctx);
  for (auto n : {255,256}) for (auto d : {256,2560}) exercise(reg,ctx,n,d);
  std::cout << "PASS selected row and column sums, r/y/dx/dw, logical vs physical rows, frozen weights, NaN isolation, workspace and preflight\n";
}
