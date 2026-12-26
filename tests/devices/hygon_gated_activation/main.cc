#include <infini/ops/contracts/gated_activation.h>
#include <infini/ops/contracts/gated_activation_backward.h>
#include <infini/ops/contracts/gelu.h>
#include <infini/ops/contracts/gelu_backward.h>
#include <infini/ops/contracts/mul.h>
#include <infini/ops/contracts/silu.h>
#include <infini/ops/contracts/silu_backward.h>
#include "../cuda_eager_fixture.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <strings.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using F = contracts::GatedActivation;
using B = contracts::GatedActivationBackward;
using M = contracts::Mul;
using Bits = std::uint16_t;
constexpr auto dtype = DataType::kBFloat16;

struct Storage {
  std::vector<Bits> host;
  std::unique_ptr<void, decltype(&cudaFree)> device{nullptr, cudaFree};
  explicit Storage(std::size_t n) : host(n + 24, 0xc2c6) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    device.reset(p);
  }
  std::size_t bytes() const { return host.size() * sizeof(Bits); }
  Bits *at(std::size_t off = 8) { return static_cast<Bits *>(device.get()) + off; }
  void upload() { checked(cudaMemcpy(at(0), host.data(), bytes(), cudaMemcpyHostToDevice)); }
  std::vector<Bits> read() {
    std::vector<Bits> data(host.size());
    checked(cudaMemcpy(data.data(), at(0), bytes(), cudaMemcpyDeviceToHost));
    return data;
  }
};

Bits encode(float x) {
  auto b = infini::rt::BFloat16::FromFloat(x);
  Bits value;
  std::memcpy(&value, &b, sizeof(value));
  return value;
}

// Use the installed standalone plans as an independent, staged bit oracle.
// Slice tests populate the same logical matrices in dense reference storage.
template<int act>
void exercise(const Context &first, const Context &second, std::size_t rows, std::size_t width,
              int layout, bool special, bool bench) {
  using A = std::conditional_t<act == 1, contracts::Gelu, contracts::Silu>;
  using D = std::conditional_t<act == 1, contracts::GeluBackward, contracts::SiluBackward>;
  const auto n = rows * width;
  const bool split = layout == 1, strided = layout == 2;
  Storage g(n), u(n), d(n), a(n), da(n), ref(n), rg(n), ru(n);
  Storage y(strided ? 2*n : n), dg(split ? 2*n : n), du(n);
  Storage gu(split ? 2*n : 0), odd(strided ? 2*n : 0);
  for (std::size_t i = 0; i < n; ++i) {
    g.host[8+i] = special ? Bits(i) : encode((int(i*919%8191)-4095)/997.f);
    u.host[8+i] = encode((int(i*713%9001)-4500)/1301.f);
    d.host[8+i] = encode((int(i*97%7207)-3600)/969.f);
    if (special && i >= 65536) {
      u.host[8+i] = Bits(i * 1471);
      d.host[8+i] = Bits(i * 313);
    }
    // At this boundary contracting x*(1-s)+1 changes dgate by one BF16 bit.
    if (!act && !special && i == 0) {
      g.host[8] = 0xc011;
      u.host[8] = 0x3f80;
      d.host[8] = 0x0060;
    }
    if (split) {
      gu.host[8+i+i/width*width] = g.host[8+i];
      gu.host[8+i+i/width*width+width] = u.host[8+i];
    }
    if (strided) odd.host[8+2*i] = g.host[8+i];
  }
  for (auto *s : {&g,&u,&d,&gu,&odd}) s->upload();
  auto dense = [&](Storage &s, int off = 8) { return Tensor(s.at(off), {rows,width}, dtype, first.device); };
  auto &registry = sdk::global_registry();
  typename A::Attrs aa{};
  typename D::Attrs ba{};
  if constexpr (act) aa.tanh_approximation = ba.tanh_approximation = true;
  typename A::Args av{dense(g), dense(a)};
  typename D::Args bv{dense(da), dense(g), dense(rg)};
  M::Args mv{dense(a), dense(u), dense(ref)}, ma{dense(d), dense(u), dense(da)},
          mu{dense(d), dense(a), dense(ru)};
  auto activation = registry.prepare<A>(first, av, aa);
  auto derivative = registry.prepare<D>(first, bv, ba);
  auto mul = registry.prepare<M>(first, mv, {});
  auto gate = split ? Tensor(gu.at(), {rows,width}, dtype, first.device, {std::ptrdiff_t(2*width),1}) :
              strided ? Tensor(odd.at(), {rows,width}, dtype, first.device, {std::ptrdiff_t(2*width),2}) : dense(g);
  auto up = split ? Tensor(gu.at(8+width), {rows,width}, dtype, first.device, {std::ptrdiff_t(2*width),1}) : dense(u);
  auto forward = [&](int off) -> F::Args {
    return {gate, up, strided ? Tensor(y.at(off), {rows,width}, dtype, first.device,
                                      {2,std::ptrdiff_t(2*rows)}) : dense(y,off)};
  };
  auto backward = [&](int off) -> B::Args {
    if (!split) return {dense(d),gate,up,dense(dg,off),dense(du,off)};
    return {dense(d),gate,up,
            Tensor(dg.at(off), {rows,width}, dtype, first.device, {std::ptrdiff_t(2*width),1}),
            Tensor(dg.at(off+width), {rows,width}, dtype, first.device, {std::ptrdiff_t(2*width),1})};
  };
  const auto f = forward(8);
  const auto b = backward(8);
  Tensor empty(nullptr, {rows,width}, dtype, first.device);
  require(bool(registry.can_prepare<B>(first, {empty,gate,up,empty,empty}, {act})), "metadata probe");
  auto fw = registry.prepare<F>(first, f, {act});
  auto bw = registry.prepare<B>(first, b, {act});
  require(fw.provider_id() == "hygon.dtk.gated_activation" &&
          bw.provider_id() == "hygon.dtk.gated_activation_backward", "wrong provider");
  const auto space = std::max(fw.workspace_size_in_bytes(), bw.workspace_size_in_bytes());
  Storage workspace(space/2);
  std::cout << "WORKSPACE " << fw.workspace_size_in_bytes() << ' ' << bw.workspace_size_in_bytes() << std::endl;
  Context valid = first;
  valid.workspace = workspace.at();
  valid.workspace_size_in_bytes = space;
  if (space) {
    require(!fw.run_if_supported(first, f, {act}) && !bw.run_if_supported(first, b, {act}),
            "missing workspace accepted");
    auto reject = [&](auto &plan, const auto &args, void *address) {
      auto bad = valid;
      bad.workspace = address;
      try { plan.run(bad, args); }
      catch (const std::invalid_argument &) { return; }
      throw std::runtime_error("unsafe workspace accepted");
    };
    y.upload();
    dg.upload();
    du.upload();
    Storage rebound(n);
    rebound.upload();
    checked(cudaDeviceSynchronize());
    for (int off : {8, 12}) {
      for (auto *operand : {&g, &u, &y}) reject(fw, f, operand->at(off));
      for (auto *operand : {&d, &g, &u, &dg, &du}) reject(bw, b, operand->at(off));
      reject(fw, F::Args{dense(rebound), up, f.y}, rebound.at(off));
      reject(bw, B::Args{dense(rebound), gate, up, b.dgate, b.dup}, rebound.at(off));
    }
    reject(fw, f, workspace.at(9));
    reject(bw, b, workspace.at(9));
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(first.stream)));
    for (auto *s : {&y, &dg, &du, &rebound}) require(s->read() == s->host, "write before rejection");
    std::cout << "PASS workspace aliases, alignment and rebound inputs" << std::endl;
  }
  require(!registry.can_prepare<F>(first, f, {2}) && !registry.can_prepare<B>(first, b, {-1}), "act");
  require(!fw.run_if_supported(valid,f,{1-act}) && !bw.run_if_supported(valid,b,{1-act}), "act rebind");
  require(!fw.run_if_supported(valid,{empty,up,f.y},{act}) &&
          !bw.run_if_supported(valid,{b.dy,gate,up,b.dgate,empty},{act}), "null storage");
  require(!registry.can_prepare<F>(first, {gate,up,gate}, {act}) &&
          !registry.can_prepare<B>(first, {b.dy,gate,up,b.dgate,b.dgate}, {act}), "alias");
  if (!layout && n > 1) {
    require(!fw.run_if_supported(valid,{gate,up,dense(g,9)},{act}) &&
            !bw.run_if_supported(valid,{b.dy,gate,up,b.dgate,dense(dg,9)},{act}), "partial overlap");
  }
  Tensor zero(nullptr, {0,width}, dtype, first.device);
  require(!registry.can_prepare<F>(first, {zero,zero,zero}, {act}) &&
          !registry.can_prepare<B>(first, {zero,zero,zero,zero,zero}, {act}), "zero shape");
  Context wrong(Device(Device::Type::kHygon,1));
  wrong.stream = first.stream;
  require(!fw.run_if_supported(wrong,f,{act}) && !bw.run_if_supported(wrong,b,{act}), "wrong device");
  std::cout << "PLAN " << rows << ' ' << width << ' ' << act << ' ' << layout << ' ' << special
            << ' ' << activation.provider_id() << ' ' << mul.provider_id() << ' ' << derivative.provider_id()
            << ' ' << fw.provider_id() << ' ' << bw.provider_id() << std::endl;
  checked(cudaDeviceSynchronize());
  auto baseline_f = [&] { activation.run(first,av); mul.run(first,mv); };
  auto baseline_b = [&] { mul.run(first,ma); derivative.run(first,bv); mul.run(first,mu); };
  baseline_f();
  baseline_b();
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(first.stream)));
  const auto yr = ref.read(), gr = rg.read(), ur = ru.read();
  // Rebind dense inputs even for a zero-workspace plan.
  const bool rebind = layout == 0;
  Storage odd_copy(rebind ? n : 0);
  for (int off : {8,9}) {
    Context ctx = off == 8 ? first : second;
    ctx.workspace = workspace.at();
    ctx.workspace_size_in_bytes = space;
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    const auto next_f = forward(off);
    const auto next_b = backward(off);
    const auto input = rebind && off == 9 ? dense(odd_copy, 9) : gate;
    F::Args live_f{input, up, next_f.y};
    B::Args live_b{next_b.dy, input, up, next_b.dgate, next_b.dup};
    if (rebind && off == 9) {
      // Rebind a misaligned (but BF16-aligned) input as well as the outputs.
      checked(cudaMemcpyAsync(odd_copy.at(9), g.at(), n * sizeof(Bits), cudaMemcpyDeviceToDevice, stream));
    }
    y.upload(); dg.upload(); du.upload();
    checked(cudaDeviceSynchronize());
    fw.run(ctx,live_f);
    bw.run(ctx,live_b);
    checked(cudaStreamSynchronize(stream));
    auto check = [&](Storage &dst, const char *name, const auto &expected) {
      const auto got = dst.read();
      for (std::size_t i = 0; i < got.size(); ++i) {
        if (expected[i] != got[i]) {
          std::cerr << name << " mismatch " << i << " want " << expected[i] << " got " << got[i] << '\n';
          throw std::runtime_error("BF16 bit mismatch");
        }
      }
    };
    auto ey = y.host, eg = dg.host, eu = du.host;
    for (std::size_t i = 0; i < n; ++i) {
      ey[off+(strided ? 2*(i%width*rows+i/width) : i)] = yr[8+i];
      const auto j = off + i + (split ? i/width*width : 0);
      eg[j] = gr[8+i];
      if (split) eg[j+width] = ur[8+i];
      else eu[j] = ur[8+i];
    }
    check(y,"y",ey); check(dg,"dgate",eg); check(du,"dup",eu);
    if (bench && off == 8) {
      require(layout == 0, "benchmark requires identical dense inputs");
      for (int phase : {0,1,2}) {
        auto timed = [&](bool fused) {
          const auto start = std::chrono::steady_clock::now();
          if (phase != 1) {
            if (fused) fw.run(ctx,live_f);
            else baseline_f();
          }
          if (phase != 0) {
            if (fused) bw.run(ctx,live_b);
            else baseline_b();
          }
          checked(cudaStreamSynchronize(stream));
          return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        };
        for (int i = -10; i < 20; ++i) {
          const bool reverse = i%2 != 0;
          const double t0 = timed(reverse), t1 = timed(!reverse);
          std::cout << "PAIR " << rows << ' ' << width << ' ' << act << ' ' << phase << ' ' << i
                    << ' ' << (reverse ? t1 : t0) << ' ' << (reverse ? t0 : t1) << '\n';
        }
      }
    }
  }
  for (auto *s : {&g,&u,&d,&gu,&odd}) require(s->read() == s->host, "input changed");
  std::cout << "OK " << n << std::endl;
}

template<int act> void suite(const Context &a, const Context &b, bool bench) {
  for (int layout : {0,1,2}) {
    exercise<act>(a,b,3,37,layout,false,false);
    exercise<act>(a,b,32,4096,layout,true,false);
  }
  exercise<act>(a,b,1,1,0,false,false);
  const int t = act ? 316 : 432, w = act ? 10240 : 12288;
  exercise<act>(a,b,t,w,0,false,bench);
  exercise<act>(a,b,t,w,1,false,false);
  // The dense threshold and the first aligned and unaligned widths around it.
  exercise<act>(a,b,32,4095,0,true,false);
  exercise<act>(a,b,32,4097,0,true,false);
  if constexpr (!act) {
    exercise<act>(a,b,812,11008,0,false,bench);
    if (bench) {
      exercise<act>(a,b,811,11008,0,false,true);
      exercise<act>(a,b,813,11008,0,false,true);
      exercise<act>(a,b,812,11007,0,false,true);
      exercise<act>(a,b,812,11009,0,false,true);
    }
  }
  if (bench) {
    exercise<act>(a,b,t-1,w,0,false,true);
    exercise<act>(a,b,t+1,w,0,false,true);
    exercise<act>(a,b,t,w-1,0,false,true);
    exercise<act>(a,b,t,w+1,0,false,true);
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2 || (argc == 3 && std::string(argv[2]) == "--bench"),
            "usage: hygon_gated_activation PCI_BDF [--bench]");
    int count = 0;
    char bus[64]{};
    checked(cudaGetDeviceCount(&count));
    require(count == 1, "isolate one device");
    checked(cudaDeviceGetPCIBusId(bus,sizeof(bus),0));
    require(strcasecmp(bus,argv[1]) == 0, "unexpected PCI device");
    checked(cudaSetDevice(0));
    Stream a,b;
    Context first(Device(Device::Type::kHygon,0)), second(first.device);
    first.stream = a.handle;
    second.stream = b.handle;
    suite<1>(first,second,argc == 3);
    suite<0>(first,second,argc == 3);
    std::cout << "PASS " << bus << std::endl;
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
