// Small bridge for testing the installed public C++ API with Torch-owned
// buffers.
#include <infini/ops.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <map>

namespace py = pybind11;
namespace {
using namespace infini::ops;
using Opt = std::optional<Tensor>;

Tensor view(py::handle t) {
  static const std::map<std::string, DataType> types{
      {"torch.bfloat16", DataType::kBFloat16},
      {"torch.float32", DataType::kFloat32},
      {"torch.int64", DataType::kInt64},
      {"torch.int32", DataType::kInt32},
      {"torch.int8", DataType::kInt8},
      {"torch.bool", DataType::kBool}};
  if (py::str(t.attr("device").attr("type")).cast<std::string>() != "npu")
    throw std::invalid_argument("expected NPU tensors");
  return Tensor(
      reinterpret_cast<void*>(t.attr("data_ptr")().cast<uintptr_t>()),
      t.attr("shape").cast<std::vector<size_t>>(),
      types.at(py::str(t.attr("dtype"))),
      Device(Device::Type::kAscend, t.attr("device").attr("index").cast<int>()),
      t.attr("stride")().cast<std::vector<int64_t>>());
}

template <class Op, class... Args>
void run(Handle& h, bool explicit_slot, const Args&... args) {
  auto config = Op::DefaultConfig(Device::Type::kAscend);
  if (explicit_slot) config.set_implementation_index(0);
  Op::Call(h, config, args...);
}

void invoke(std::string name, bool slot, uintptr_t stream, py::args args) {
  Handle h;
  h.set_stream(reinterpret_cast<void*>(stream));
  std::vector<Tensor> ts;
  for (auto t : args) ts.push_back(view(t));
  auto t = [&](size_t i) { return ts.at(i); };
  using I = int64_t;
  using O = std::optional<I>;
  using List = std::vector<Tensor>;
  using V = std::optional<std::vector<I>>;
#if defined(INFINI_OPS_API_MOE_GROUPED_MATMUL) && defined(INFINI_OPS_API_DYNAMIC_QUANT_I8)
#ifdef INFINI_OPS_API_TRANS_MATMUL_WEIGHT_NZ
  if (name == "pack8")
    return run<TransMatmulWeightNz>(h, slot, t(0), t(1));
#endif
  if (name == "dynamic")
    return run<DynamicQuantI8>(h, slot, t(0), t(1), t(2));
  if (name == "gmm8")
    return run<MoeGroupedMatmul>(h, slot, t(0), t(1), Opt{t(2)}, Opt{t(3)},
                                 t(4), I{1}, t(5));
  if (name == "gemm8")
    return run<I8Gemm>(h, slot, t(0), t(1), t(2), t(3), t(4), Opt{});
#endif
#ifdef INFINI_OPS_API_TRANS_MATMUL_WEIGHT_NZ
  if (name == "pack_bf16")
    return run<TransMatmulWeightNz>(h, slot, t(0), t(1));
  if (name == "gmm_bf16")
    return run<NpuGroupedMatmul>(h, slot, t(0), t(1), t(2), t(3));
#endif
  if (name == "split")
    run<SplitQkvRmsnormRopeImpl>(h, slot, t(0), t(1), t(2), t(3), t(4), I{1024},
                                 I{128}, I{128}, 1e-6, Opt{}, Opt{}, t(5), t(6),
                                 t(7));
  else if (name == "gate")
    run<NpuMoeGatingTopK>(h, slot, t(0), I{8}, Opt{}, Opt{}, Opt{}, I{1}, I{1},
                          I{1}, I{1}, I{0}, false, 1., 1e-20, t(1), t(2), t(3));
  else if (name == "permute")
    run<NpuMoeTokenPermute>(h, slot, t(0), t(1), O{}, false, t(2), t(3));
  else if (name == "unpermute")
    run<NpuMoeTokenUnpermute>(h, slot, t(0), t(1), Opt{t(2)}, false, V{}, t(3));
  else if (name == "init")
    run<NpuMoeInitRoutingV2>(h, slot, t(0), t(1), Opt{}, Opt{}, I(t(1).numel()),
                             I{0}, I{128}, I{0}, I{1}, true, I{-1},
                             std::vector<I>{0, 64}, I{0}, O{}, t(2), t(3), t(4),
                             t(5));
  else if (name == "finalize")
    run<NpuMoeFinalizeRouting>(h, slot, t(0), Opt{}, Opt{}, Opt{}, Opt{t(1)},
                               t(2), Opt{}, O{3}, O{8}, t(3));
  else if (name == "gmm")
    run<NpuGroupedMatmul>(h, slot, List{t(0)}, List{t(1)}, List{}, List{},
                          List{}, List{}, List{}, List{}, Opt{t(2)}, List{},
                          List{}, List{}, O{2}, O{0}, O{1}, O{0}, V{}, O{}, O{},
                          O{}, O{}, O{}, t(3));
  else if (name == "attention")
    run<NpuIncreFlashAttention>(
        h, slot, t(0), t(1), t(2), Opt{}, Opt{t(3)}, Opt{}, V{}, Opt{}, Opt{},
        Opt{t(4)}, Opt{}, Opt{}, Opt{}, Opt{}, Opt{}, Opt{}, I{8},
        0.08838834764831845, std::string("BNSD"), I{1}, I{128}, I{0}, t(5));
  else
    throw std::invalid_argument("unknown test");
}

void distributed(bool slot, uintptr_t stream, std::string group, int64_t world,
                 int64_t rank, py::args args) {
  Handle h;
  h.set_stream(reinterpret_cast<void*>(stream));
  auto t = [&](size_t i) { return view(args[i]); };
  run<NpuMoeDistributeDispatchV2>(h, slot, t(0), t(1), t(2), group, world, rank,
                                  int64_t{128}, t(3), t(4), t(5), t(6), t(7),
                                  t(8), t(9));
  run<NpuMoeDistributeCombineV2>(h, slot, t(3), t(1), t(5), t(7), t(10), t(8),
                                 t(2), t(9), group, world, rank, int64_t{128},
                                 t(11));
}
}  // namespace
PYBIND11_MODULE(moe_probe, m) {
  m.def("invoke", &invoke);
  m.def("distributed", &distributed);
}
