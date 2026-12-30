#include <infini/ops/build_config.h>
#include <infini/ops/contracts/flash_attn_varlen_backward.h>
#include <infini/ops/contracts/flash_attn_varlen_func.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <iomanip>
#include <random>
#include <string>

#if INFINIOPS_ENABLE_LEGACY
#error "This test requires the typed-only SDK"
#endif

namespace {
using namespace infini::ops;
using namespace verification::metax_fixture;
using Forward = contracts::FlashAttnVarlenFunc;
using Backward = contracts::FlashAttnVarlenBackward;
using Word = std::uint16_t;

float value(Word bits) {
  std::uint32_t word = std::uint32_t(bits) << 16;
  float f;
  std::memcpy(&f, &word, sizeof(f));
  return f;
}

template<class T> struct Array {
  static constexpr std::size_t pad = 4096;
  std::vector<T> host;
  std::unique_ptr<void, decltype(&mcFree)> storage{nullptr, mcFree};
  explicit Array(std::size_t n) : host(n + 2 * pad, T(123)) {
    void *p = nullptr;
    check(mcMalloc(&p, host.size() * sizeof(T)));
    storage.reset(p);
  }
  T *data() const { return static_cast<T *>(storage.get()) + pad; }
  T &operator[](std::size_t i) { return host[pad + i]; }
  void upload() {
    check(mcMemcpy(storage.get(), host.data(), host.size() * sizeof(T), mcMemcpyHostToDevice));
  }
  void download(bool unchanged = false) {
    auto old = host;
    check(mcMemcpy(host.data(), storage.get(), host.size() * sizeof(T), mcMemcpyDeviceToHost));
    require(std::equal(host.begin(), host.begin() + pad, old.begin()) &&
            std::equal(host.end() - pad, host.end(), old.end() - pad), "guard modified");
    if (unchanged) require(host == old, "read tensor modified");
  }
};

struct ShapeCase {
  int n, m, h, hk, d;
  bool causal;
  int layout; // token-major, Q/K head-major, all head-major
  bool analytic = false;
  std::optional<double> scale = {};
  bool mixed = false;
};

Word bf(float x) {
  std::uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  return Word((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
}

template<class F> void reject(F f) {
  try { f(); } catch (const std::invalid_argument &) { return; }
  throw std::runtime_error("invalid workspace not rejected");
}

struct Event {
  mcEvent_t e{};
  Event() { check(mcEventCreateWithFlags(&e, 0)); }
  ~Event() { mcEventDestroy(e); }
};

enum class Probe { Vendor, Paired, Folded, FoldedVsPair };
void run(ShapeCase c, int pairs, Probe probe) {
  const bool exact = probe != Probe::Vendor;
  const bool folded = probe == Probe::Folded || probe == Probe::FoldedVsPair;
  const bool compare_pair = probe == Probe::FoldedVsPair;
  const int n=c.n, m=c.m, h=c.h, hk=c.hk, d=c.d, nq=n*h*d, nk=m*hk*d;
  std::cout << "CASE " << n << ' ' << m << ' ' << h << ' ' << hk << ' ' << d
            << " causal=" << c.causal << " layout=" << c.layout << " analytic=" << c.analytic << std::endl;
  Stream stream;
  Device dev(Device::Type::kMetax,0);
  Context ctx(dev);
  ctx.stream=stream.value;
  Array<Word> q(nq), k(nk), v(nk), out(nq), g(nq), dq(nq), dk(nk), dv(nk);
  Array<float> lse(n*h);
  Array<std::int32_t> cq(2), ck(2);
  cq[0]=ck[0]=0; cq[1]=n; ck[1]=m;
  cq.upload(); ck.upload();
  std::mt19937 rng(4717);
  auto rnd=[&] {
    if (!c.mixed) return bf((int(rng()%129)-64)/64.f);
    const int mantissa=int(rng()%511)-255;
    return bf(std::ldexp(float(mantissa), -7-int(rng()%19)));
  };
  for(int t=0;t<nq;++t) {
    q[t]=c.analytic ? 0 : rnd();
    g[t]=c.analytic ? bf(t%d==d-1) : rnd();
    out[t]=0x7fc0;
  }
  for(int t=0;t<nk;++t) {
    if(c.analytic) k[t]=v[t]=bf(t%d==d-1 ? (t/(hk*d)%2 ? -1.f : 1.f) : 0.f);
    else { k[t]=rnd(); v[t]=rnd(); }
  }
  for(int t=0;t<n*h;++t) lse[t]=std::numeric_limits<float>::quiet_NaN();
  for(auto *a:{&q,&k,&v,&out,&g,&dq,&dk,&dv}) a->upload();
  lse.upload();
  const auto tensor=[&](Array<Word> &a, std::size_t t, std::size_t heads, bool perm=false) {
    const auto w=std::size_t(d);
    if(perm) return Tensor(a.data(),{t,heads,w},DataType::kBFloat16,dev,
                           {std::ptrdiff_t(w),std::ptrdiff_t(t*w),1});
    return Tensor(a.data(),{t,heads,w},DataType::kBFloat16,dev);
  };
  Forward::Args a{tensor(q,n,h,c.layout>0),tensor(k,m,hk,c.layout>0),tensor(v,m,hk,c.layout==2),
      Tensor(cq.data(),{2},DataType::kInt32,dev),Tensor(ck.data(),{2},DataType::kInt32,dev),
      tensor(out,n,h),{}, {},Tensor(lse.data(),{std::size_t(h),std::size_t(n)},DataType::kFloat32,dev)};
  Backward::Args b{a.q,a.k,a.v,a.cu_seqlens_q,a.cu_seqlens_k,a.out,*a.softmax_lse,
                   tensor(g,n,h),tensor(dq,n,h),tensor(dk,m,hk),tensor(dv,m,hk)};
  auto &r=sdk::global_registry();
  auto f=r.prepare<Forward>(ctx,a,{n,m,c.scale,c.causal});
  const Backward::Attrs attr{n,m,c.scale,c.causal};
  const auto ordered=std::string("metax.mcflash.varlen_backward.ordered_dq_64_128:")+Backward::hash;
  const auto vendor=std::string("metax.mcflash.varlen_backward:")+Backward::hash;
  const auto pair=std::string("metax.mcflash.varlen_backward.paired_keys_64_128:")+Backward::hash;
  const char *preference=std::getenv("INFINIOPS_PREFER_ORDERED_DQ");
  const bool enabled=preference && std::string(preference)=="1";
  const auto fold=std::string("metax.mcflash.varlen_backward.folded_dq_64_128:")+Backward::hash;
  const bool available=bool(r.can_prepare<Backward>(ctx,b,attr,Policy{fold}));
  require(!folded || available,"folded comparison requires a folded build");
  const bool use_fold=available && !c.causal && d==64 && n>=1024 && n==m && h==hk &&
                      a.q.IsContiguous() && a.k.IsContiguous() && a.v.IsContiguous();
  const auto preferred=use_fold ? fold : r.can_prepare<Backward>(ctx,b,attr,Policy{pair}) ? pair : ordered;
  const auto implicit=enabled ? preferred : vendor;
  const auto id=compare_pair ? pair : exact ? ordered : vendor;
  const auto target=folded ? fold : exact ? pair : ordered;
  auto orig=r.prepare<Backward>(ctx,b,attr,id==implicit ? Policy{} : Policy{id});
  auto fix=r.prepare<Backward>(ctx,b,attr,target==implicit ? Policy{} : Policy{target});
  require(orig.provider_id()==id && fix.provider_id()==target,"wrong backward provider");
  require(r.prepare_fixed<Backward>(ctx,b,attr).provider_id()==vendor,"fixed baseline changed");
  require(r.prepare<Backward>(ctx,b,attr,Policy{vendor}).provider_id()==vendor,"vendor pin ignored");
  require(r.prepare<Backward>(ctx,b,attr,Policy{target}).provider_id()==target,"ordered pin ignored");
  require(!r.try_automatic<Backward>(ctx,b,attr,sdk::Use::Retained,true),"capture intercepted");
  auto cached=r.prepare_for<Backward>(ctx,b,attr,sdk::Use::Cached);
  require(cached.provider_id()==implicit,"cached preference mismatch");
  const Tensor flat(q.data(),{std::size_t(n),std::size_t(h*d)},DataType::kBFloat16,dev);
  const Backward::Args invalid{flat,b.k,b.v,b.cu_seqlens_q,b.cu_seqlens_k,b.out,b.softmax_lse,
                               b.grad_out,b.dq,b.dk,b.dv};
  require(!r.can_prepare<Backward>(ctx,invalid,attr) &&
          !r.try_automatic<Backward>(ctx,invalid,attr,sdk::Use::Retained),"invalid rank accepted");
  std::cout << "implicit " << cached.provider_id() << '\n';
  std::cout << "providers " << f.provider_id() << " " << orig.provider_id() << " " << fix.provider_id() << '\n';
  auto align=[](std::size_t s){return (s+255)/256*256;};
  auto rows=(n+127)/128*128;
  std::size_t bytes=2*(align(4*rows*h)+256)+align(4*(rows+128)*h*d)+
                    (h==hk?0:2*align(2*m*h*d))+255;
  require(bytes==orig.workspace_size_in_bytes() && bytes==fix.workspace_size_in_bytes(),"wrong workspace");
  Array<unsigned char> ws(bytes+1), fw(f.workspace_size_in_bytes()+1);
  ws.upload(); fw.upload();
  check(mcDeviceSynchronize());
  ctx.workspace=fw.data()+1; ctx.workspace_size_in_bytes=f.workspace_size_in_bytes();
  f.run(ctx,a);
  check(mcStreamSynchronize(stream.value));
  fw.download(); require(fw[0]==123,"forward workspace underflow");
  lse.download(); out.download();
  for(int i=0;i<n*h;++i) require(std::isfinite(lse[i]),"invalid saved LSE");
  for(int i=0;i<nq;++i) require(std::isfinite(value(out[i])),"invalid forward");
  ctx.workspace=ws.data()+1; ctx.workspace_size_in_bytes=bytes-1;
  reject([&]{ fix.run(ctx,b); });
  ctx.workspace_size_in_bytes=bytes;
  ctx.workspace=q.data(); reject([&]{ fix.run(ctx,b); });
  ctx.workspace=nullptr; reject([&]{ fix.run(ctx,b); });
  ctx.workspace=ws.data()+1;
  std::vector<Word> ref[2], rk, rv;
  int changed[2]={};
  std::vector<float> times[2];
  Event start,end;
  // Same saved O,LSE and g. Compare every repeat, including warm-up, to the first.
  for(int p=0;p<=pairs;++p) for(int w=0;w<2;++w) {
    const int mode=(p+w)%2;
    auto &plan=mode?fix:orig;
    check(mcMemsetAsync(ctx.workspace,(p%2)?0xaa:0x55,bytes,stream.value));
    for(auto *x:{&dq,&dk,&dv})
      check(mcMemsetAsync(x->data(),0xff,(x==&dq?nq:nk)*sizeof(Word),stream.value));
    check(mcEventRecord(start.e,stream.value));
    plan.run(ctx,b);
    check(mcEventRecord(end.e,stream.value));
    check(mcEventSynchronize(end.e));
    float ms;
    check(mcEventElapsedTime(&ms,start.e,end.e));
    if(p) times[mode].push_back(ms);
    ws.download(); require(ws[0]==123,"workspace underflow");
    for(auto *x:{&dq,&dk,&dv}) {
      x->download();
      for(int i=0;i<(x==&dq?nq:nk);++i) require(std::isfinite(value((*x)[i])),"invalid gradient");
    }
    if(rk.empty()) { rk=dk.host; rv=dv.host; }
    require(rk==dk.host && rv==dv.host,"dK or dV changed");
    if(p==0) ref[mode]=dq.host;
    else if(ref[mode]!=dq.host) ++changed[mode];
    require(changed[1]==0,"ordered dQ varied");
    if(exact && (p || w)) {
      require(changed[0]==0,"ordered control varied");
      require(dq.host==ref[0],"dQ differs from ordered control");
    }
    for(auto *x:{&q,&k,&v,&out,&g}) x->download(true);
    cq.download(true); ck.download(true); lse.download(true);
  }
  // Independent double softmax and VJP. No saved O/LSE used for this oracle.
  const double scale=c.scale.value_or(1./std::sqrt(double(d)));
  const auto idx=[&](int t,int head,int row,int heads,bool perm){
    return d*(perm ? head*row+t : t*heads+head);
  };
  double maxerr[2]={}, ss[2]={}, peak=0, cross=0;
  int cnt=0, diff=0;
  for(int i=0;i<nq;++i) {
    const int at=i+Array<Word>::pad;
    diff+=ref[0][at]!=ref[1][at];
    cross=std::max(cross,std::abs(double(value(ref[0][at]))-value(ref[1][at])));
  }
  for(int i=0;i<n;++i) for(int a0=0;a0<h;++a0) {
    if(!c.analytic && !(i==0 || i==31 || i==32 || i==n/2 || i==n-1)) continue;
    if(!c.analytic && !(a0==0 || a0==h/2 || a0==h-1)) continue;
    const int visible=c.causal?i+1:m, kv=a0/(h/hk), base=(i*h+a0)*d;
    std::vector<double> p(visible),dp(visible);
    for(int j=0;j<visible;++j) for(int u=0;u<d;++u) {
      p[j]+=double(value(q[idx(i,a0,n,h,c.layout>0)+u]))*value(k[idx(j,kv,m,hk,c.layout>0)+u])*scale;
      dp[j]+=double(value(g[base+u]))*value(v[idx(j,kv,m,hk,c.layout==2)+u]);
    }
    const auto hi=*std::max_element(p.begin(),p.end());
    double z=0,avg=0;
    for(auto &x:p) { x=std::exp(x-hi); z+=x; }
    for(int j=0;j<visible;++j) avg+=dp[j]*p[j]/z;
    for(int u=0;u<d;++u) {
      double grad=0;
      for(int j=0;j<visible;++j)
        grad+=scale*p[j]/z*(dp[j]-avg)*value(k[idx(j,kv,m,hk,c.layout>0)+u]);
      peak=std::max(peak,std::abs(grad)); ++cnt;
      for(int mode:{0,1}) {
        const double got=value(ref[mode][base+u+Array<Word>::pad]);
        const auto err=std::abs(got-grad);
        ss[mode]+=err*err;
        maxerr[mode]=std::max(err,maxerr[mode]);
        if(c.analytic) require(u==d-1 ? err<=0.015 : got==0,"analytic dQ mismatch");
      }
    }
  }
  std::cout << "bytes=" << bytes << " diff_elements=" << diff << " cross_max=" << cross
            << " oracle_count=" << cnt << " oracle_peak=" << peak << '\n';
  for(int mode:{0,1}) {
    auto &t=times[mode];
    const char *control = !exact ? "original" : (compare_pair ? "paired" : "dq64");
    const char *candidate = !exact ? "ordered" : (folded ? "folded" : "paired");
    std::cout << (mode ? candidate : control) << " changed=" << changed[mode] << "/" << pairs
              << " maxabs=" << maxerr[mode] << " rms=" << std::sqrt(ss[mode]/cnt) << " samples_ms=";
    for(float v0:t) std::cout << v0 << ",";
    std::sort(t.begin(),t.end());
    std::cout << " median_ms=" << (t[(pairs-1)/2]+t[pairs/2])/2 << std::endl;
  }
}
} // namespace

int main(int argc, char **argv) try {
  Probe probe=Probe::Vendor;
  if(argc!=1) {
    const std::string arg=argc==2 ? argv[1] : "";
    if(arg=="--paired") probe=Probe::Paired;
    else if(arg=="--folded") probe=Probe::Folded;
    else if(arg=="--folded-vs-pair") probe=Probe::FoldedVsPair;
    else throw std::invalid_argument("usage: ordered_dq [--paired|--folded|--folded-vs-pair]");
  }
  int devices=0;
  check(mcGetDeviceCount(&devices)); require(devices==1,"expose exactly one approved device");
  check(mcSetDevice(0));
  std::cout << std::setprecision(10);
  const ShapeCase cases[]={
    {2,2,1,1,64,false,0,true}, {33,33,4,2,128,true,0,true,0.125},
    {577,577,16,16,64,false,0}, {667,667,32,32,128,true,1},
    {836,836,32,32,128,true,2}, {1025,1025,16,16,64,false,0},
    {307,307,32,8,128,true,1}, {452,452,32,8,128,true,0},
    {31,17,4,2,64,false,2,false,0.0625},
    {1536,1536,32,8,128,false,0},
  };
  for(auto c:cases) run(c,12,probe);
  if(probe!=Probe::Vendor) {
    // Long causal interiors, power-of-two boundaries and both sides of a key tail.
    const ShapeCase more[]={
      {1023,1023,32,8,128,true,1}, {1024,1024,32,32,128,true,0},
      {1535,1535,32,8,128,true,2}, {1536,1536,32,32,128,true,1},
      {129,257,8,1,128,false,2,false,0.0625},
      // Head-major Q/K with token-major V, GQA and causal tails.
      {288,288,32,8,128,true,1}, {340,340,32,8,128,true,1},
      {400,400,32,8,128,true,1}, {452,452,32,8,128,true,1},
      {495,495,32,8,128,true,1}
    };
    for(auto c:more) run(c,12,probe);
    if(probe!=Probe::Paired) {
      // Nonuniform exponents exercise roundoff in the per-lane dot
      // products and the butterfly, even before the dQ updates.
      run({97,81,4,2,64,false,2,false,0.15625,true},12,probe);
      run({161,161,8,2,128,true,1,false,0.09375,true},12,probe);
      // Both sides of the length preference and independently excluded layouts.
      for(int t:{1023,1024,1536}) run({t,t,8,8,64,false,0},12,probe);
      run({1024,1024,8,8,64,true,0},12,probe);
      run({1024,1024,8,4,64,false,0},12,probe);
      run({1024,1024,8,8,64,false,1},12,probe);
      run({1024,1024,8,8,64,false,2},12,probe);
      run({1024,1023,8,8,64,false,0},12,probe);
    }
  }
  check(mcDeviceSynchronize());
  std::cout << "PASS repeatability, guards, unchanged dK/dV and analytic checks. Review sampled errors and timings.\n";
  return 0;
} catch(const std::exception &e) {
  std::cerr << "FAIL " << e.what() << std::endl;
  return 1;
}
