#pragma once

#include "cuda_eager_fixture.h"

#include <cstring>

namespace infini::ops::verification::cuda_fixture {

struct Graph {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  ~Graph() {
    if (executable)
      cudaGraphExecDestroy(executable);
    if (graph)
      cudaGraphDestroy(graph);
  }
};

template <class Invoke>
void capture_graph(Graph &graph, cudaStream_t stream, Invoke &&invoke) {
  checked(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  try {
    invoke();
  } catch (...) {
    cudaStreamEndCapture(stream, &graph.graph);
    throw;
  }
  checked(cudaStreamEndCapture(stream, &graph.graph));
}

template <class Invoke>
void capture_kernel_graph(Graph &graph, cudaStream_t stream, std::size_t kernel_count, Invoke invoke,
                          cudaGraphNodeType expected_type = cudaGraphNodeTypeKernel) {
  capture_graph(graph, stream, invoke);
  std::size_t count = 0;
  checked(cudaGraphGetNodes(graph.graph, nullptr, &count));
  require(count == kernel_count, "unexpected number of captured device nodes");
  std::vector<cudaGraphNode_t> nodes(count);
  checked(cudaGraphGetNodes(graph.graph, nodes.data(), &count));
  for (const auto node : nodes) {
    cudaGraphNodeType type{};
    checked(cudaGraphNodeGetType(node, &type));
    require(type == expected_type, "unexpected graph node type");
  }
  checked(cudaGraphInstantiate(&graph.executable, graph.graph, 0));
}

template <class Invoke>
void verify_single_kernel_graph(cudaStream_t stream, Buffer &output,
                                const std::vector<float> &initial,
                                const std::vector<float> &expected, Invoke invoke,
                                cudaGraphNodeType expected_type = cudaGraphNodeTypeKernel) {
  Graph graph;
  capture_kernel_graph(graph, stream, 1, invoke, expected_type);
  for (int replay = 0; replay < 2; ++replay) {
    output.reset(initial);
    checked(cudaGraphLaunch(graph.executable, stream));
    checked(cudaStreamSynchronize(stream));
    const auto captured = output.read();
    require(expected.size() == captured.size() &&
                std::memcmp(expected.data(), captured.data(), output.bytes()) == 0,
            "replay differs from eager execution");
  }
}

} // namespace infini::ops::verification::cuda_fixture
