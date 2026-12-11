#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <infini/ops.h>
#include <iostream>
#include <mcr/mc_runtime.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
void require(bool good, const std::string &why) {
  if (!good)
    throw std::runtime_error(why);
}
void checked(mcError_t code) {
  if (code != mcSuccess)
    throw std::runtime_error(mcGetErrorString(code));
}
struct Stream {
  mcStream_t value{};
  Stream() { checked(mcStreamCreateWithFlags(&value, mcStreamNonBlocking)); }
  ~Stream() { mcStreamDestroy(value); }
};
struct Buffer {
  float *data{};
  std::size_t count;
  explicit Buffer(const std::vector<float> &v) : count(v.size()) {
    checked(mcMalloc(reinterpret_cast<void **>(&data), count * sizeof(float)));
    put(v);
  }
  ~Buffer() { mcFree(data); }
  Buffer(const Buffer &) = delete;
  void put(const std::vector<float> &v) {
    require(v.size() == count, "upload count");
    checked(
        mcMemcpy(data, v.data(), count * sizeof(float), mcMemcpyHostToDevice));
  }
  std::vector<float> get() const {
    std::vector<float> v(count);
    checked(
        mcMemcpy(v.data(), data, count * sizeof(float), mcMemcpyDeviceToHost));
    return v;
  }
};
Tensor tensor(Buffer &b, Tensor::Shape shape) {
  return Tensor(b.data, std::move(shape), DataType::kFloat32,
                Device(Device::Type::kMetax, 7));
}
void check_values(const std::vector<float> &got,
                  const std::vector<float> &expected,
                  const std::string &label) {
  require(got.size() == expected.size(), label + " count");
  for (std::size_t i = 0; i < got.size(); ++i)
    require(std::isfinite(got[i]) && std::abs(got[i] - expected[i]) < 2e-4f,
            label + " numeric difference");
}
void dump(const std::string &root, const std::string &name,
          const std::vector<float> &v) {
  std::ofstream f(root + "/" + name + ".bin", std::ios::binary);
  f.write(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(float));
  require(bool(f), "dump failure");
}
struct Graph {
  mcGraph_t value{};
  mcGraphExec_t executable{};
  ~Graph() {
    if (executable)
      mcGraphExecDestroy(executable);
    if (value)
      mcGraphDestroy(value);
  }
};
} // namespace
int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: mixed_graph existing-output-directory");
    checked(mcSetDevice(7));
    char bus[32]{};
    checked(mcDeviceGetPCIBusId(bus, sizeof(bus), 7));
    std::string pci(bus);
    std::transform(pci.begin(), pci.end(), pci.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    require(pci == "0000:3c:00.0",
            "physical MetaX card7 PCI identity mismatch");
    std::cout << "DEVICE logical=7 pci=" << bus << '\n';
    Stream stream;
    const std::vector<float> initial(4, -99.f), bv{5, 6, 7, 8}, weights{1, .5f},
        bias{.25f, -.5f, .25f, -.5f};
    Buffer a({1, 2, 3, 4}), b(bv), c(initial), w(weights), y(initial), d(bias),
        z(initial);
    auto av = tensor(a, {2, 2}), bt = tensor(b, {2, 2}), ct = tensor(c, {2, 2}),
         wt = tensor(w, {2}), yt = tensor(y, {2, 2}), dt = tensor(d, {2, 2}),
         zt = tensor(z, {2, 2});
    Config config;
    config.set_implementation_index(0);
    auto gemm = Gemm::Make(config, av, bt, ct);
    auto rms = RmsNorm::Make(config, ct, wt, .25f, yt);
    auto add = Add::Make(config, yt, dt, 1., zt);
    require(!gemm->capture_safe() && !rms->capture_safe() &&
                !add->capture_safe(),
            "legacy declarations changed");
    gemm->set_stream(stream.value);
    rms->set_stream(stream.value);
    add->set_stream(stream.value);
    auto execute = [&] {
      (*gemm)(av, bt, ct);
      (*rms)(ct, wt, yt);
      (*add)(yt, dt, 1., zt);
    };
    auto verify = [&](const std::vector<float> &input, int index) {
      std::vector<float> expected_c(4), expected_y(4), expected_z(4);
      for (int row = 0; row < 2; ++row) {
        for (int col = 0; col < 2; ++col)
          expected_c[row * 2 + col] =
              input[row * 2] * bv[col] + input[row * 2 + 1] * bv[2 + col];
        const double norm = std::sqrt(
            (double(expected_c[row * 2]) * expected_c[row * 2] +
             double(expected_c[row * 2 + 1]) * expected_c[row * 2 + 1]) /
                2. +
            .25);
        for (int col = 0; col < 2; ++col) {
          expected_y[row * 2 + col] =
              float(expected_c[row * 2 + col] / norm * weights[col]);
          expected_z[row * 2 + col] =
              expected_y[row * 2 + col] + bias[row * 2 + col];
        }
      }
      check_values(c.get(), expected_c, "Gemm");
      check_values(y.get(), expected_y, "RMS");
      check_values(z.get(), expected_z, "Add");
      if (index >= 0) {
        dump(argv[1], "gemm-" + std::to_string(index), c.get());
        dump(argv[1], "rms-" + std::to_string(index), y.get());
        dump(argv[1], "add-" + std::to_string(index), z.get());
      }
    };
    for (int warm = 0; warm < 2; ++warm) {
      execute();
      checked(mcStreamSynchronize(stream.value));
      verify({1, 2, 3, 4}, -1);
    }
    c.put(initial);
    y.put(initial);
    z.put(initial);
    Graph graph;
    checked(mcStreamBeginCapture(stream.value, mcStreamCaptureModeRelaxed));
    try {
      execute();
    } catch (...) {
      mcStreamEndCapture(stream.value, &graph.value);
      throw;
    }
    checked(mcStreamEndCapture(stream.value, &graph.value));
    require(c.get() == initial && y.get() == initial && z.get() == initial,
            "capture executed before replay");
    std::size_t node_count = 0, edge_count = 0;
    checked(mcGraphGetNodes(graph.value, nullptr, &node_count));
    checked(mcGraphGetEdges(graph.value, nullptr, nullptr, &edge_count));
    std::vector<mcGraphNode_t> nodes(node_count), from(edge_count),
        to(edge_count);
    checked(mcGraphGetNodes(graph.value, nodes.data(), &node_count));
    checked(mcGraphGetEdges(graph.value, from.data(), to.data(), &edge_count));
    std::vector<std::vector<bool>> reachable(node_count,
                                             std::vector<bool>(node_count));
    auto index = [&](mcGraphNode_t node) {
      auto i = std::find(nodes.begin(), nodes.end(), node);
      require(i != nodes.end(), "unknown graph edge");
      return std::size_t(i - nodes.begin());
    };
    for (std::size_t i = 0; i < edge_count; ++i)
      reachable[index(from[i])][index(to[i])] = true;
    for (std::size_t k = 0; k < node_count; ++k)
      for (std::size_t i = 0; i < node_count; ++i)
        for (std::size_t j = 0; j < node_count; ++j)
          reachable[i][j] =
              reachable[i][j] || (reachable[i][k] && reachable[k][j]);
    std::vector<std::size_t> compute;
    for (std::size_t i = 0; i < node_count; ++i) {
      mcGraphNodeType type;
      checked(mcGraphNodeGetType(nodes[i], &type));
      if (type == mcGraphNodeTypeKernel)
        compute.push_back(i);
    }
    require(compute.size() >= 3 && edge_count >= compute.size() - 1,
            "missing mixed-library compute/dependencies");
    for (std::size_t i = 0; i < compute.size(); ++i)
      for (std::size_t j = i + 1; j < compute.size(); ++j)
        require(reachable[compute[i]][compute[j]] ||
                    reachable[compute[j]][compute[i]],
                "compute nodes are not dependency ordered");
    checked(mcGraphInstantiate(&graph.executable, graph.value, nullptr, nullptr,
                               0));
    const std::vector<std::vector<float>> inputs{{1, 2, 3, 4},
                                                 {-2, 1, .5f, -3}};
    for (int replay = 0; replay < 2; ++replay) {
      a.put(inputs[replay]);
      c.put(initial);
      y.put(initial);
      z.put(initial);
      checked(mcGraphLaunch(graph.executable, stream.value));
      checked(mcStreamSynchronize(stream.value));
      verify(inputs[replay], replay);
    }
    require(!gemm->capture_safe() && !rms->capture_safe() &&
                !add->capture_safe(),
            "post-experiment declaration changed");
    std::cout << "PASS mixed_mcblas_gemm_native_rms_add nodes=" << node_count
              << " kernels=" << compute.size() << " edges=" << edge_count
              << " ordered_compute=true no_early_write=true replays=2 "
                 "changed_input=true capture_safe=false\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
  }
}
