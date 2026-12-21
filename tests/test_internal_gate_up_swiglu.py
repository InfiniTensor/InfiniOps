import textwrap

import pytest

from tests.test_cpp_api import _compile_cpp, _run


def test_moore_packed_gate_up(tmp_path, pytestconfig):
    devices = pytestconfig.getoption("--devices")
    if devices and "musa" not in devices:
        pytest.skip("Moore was not selected")
    musa = pytest.importorskip("torch_musa")
    if not musa.is_available():
        pytest.skip("Moore device required")
    binary = _compile_cpp(tmp_path, "packed_gate_up", _SOURCE)
    if "unsupported" in _run([str(binary)]).stdout:
        pytest.skip("Moore packed gate/up provider is disabled")


_SOURCE = textwrap.dedent(
    r"""
    #define INFINI_INTERNAL_V4 1
    #include <infini/ops.h>
    #include <infini/rt/device_guard.h>

    #include <algorithm>
    #include <cassert>
    #include <cstdint>
    #include <cstdio>
    #include <vector>

    namespace rt = infini::rt::runtime;
    void Check(rt::Error status) { assert(status == rt::kSuccess); }

    int main() {
    #ifndef INFINI_OPS_PACKED_GATE_UP
      puts("unsupported");
    #else
      using namespace infini::ops;
      using Op = internal::GateUpSwiglu;
      using Layout = internal::PackedGateUp;
      const Device device{Device::Type::kMoore, 0};
      auto slots = Op::active_implementation_indices(device.type());
      if (std::find(slots.begin(), slots.end(), 1) == slots.end()) {
        puts("unsupported");
        return 0;
      }
      infini::rt::DeviceGuard guard{device.type(), device.index(), true};
      rt::Stream stream{};
      Check(rt::StreamCreate(&stream));
      constexpr size_t k = Layout::kReduction, n = 64;
      constexpr auto bf = DataType::kBFloat16;
      void *x, *w, *encoded, *y, *scratch;
      Check(rt::Malloc(&x, 16 * k * 2));
      Check(rt::Malloc(&w, n * k * 2));
      Check(rt::Malloc(&encoded, n * Layout::kStride));
      Check(rt::Malloc(&y, 16 * n));
      Tensor raw(w, {n, k}, bf, device);
      Tensor layout(encoded, {n, Layout::kStride}, DataType::kUInt8, device);
      Config config;
      config.set_implementation_index(1);
      for (size_t m : {1, 4, 7, 16}) {
        Tensor a(x, {m, k}, bf, device);
        Tensor out(y, {m, n / 2}, bf, device);
        assert(!Op::CanMake(config, a, raw, out));
        assert(!Op::CanMake(config, Tensor(x, {17, k}, bf, device), layout, out));
        auto op = Op::Make(config, a, layout, out);
        assert(op->capture_safe());
        Check(rt::Malloc(&scratch, op->workspace_size_in_bytes()));
        op->set_stream(stream);
        op->set_workspace(scratch);
        op->set_workspace_size_in_bytes(op->workspace_size_in_bytes());
        rt::Graph graph{};
        rt::GraphExec exec{};
        Check(rt::StreamBeginCapture(
            stream, rt::StreamCaptureMode::kStreamCaptureModeRelaxed));
        (*op)(a, layout, out);
        Check(rt::StreamEndCapture(stream, &graph));
        Check(rt::GraphInstantiate(&exec, graph));
        for (bool exceptional : {true, false}) {
          // Each row sums to 32 except the raw groups with an outlier.
          // BF16 rounds sigmoid(32) to 1. The outputs are exact powers of 2.
          std::vector<uint16_t> weights(n * k, 0x3b80);
          if (exceptional) {
            for (size_t i = 0; i < n / 2; i += 2) {
              std::fill_n(&weights[i * k], 64, 0);
              weights[i * k] = 0x4201;  // 32.25
            }
          }
          Check(rt::Memcpy(w, weights.data(), n * k * 2, rt::kMemcpyHostToDevice));
          Layout::Prepare(raw, layout, stream);
          for (bool twice : {false, true}) {
            std::vector<uint16_t> input(m * k, twice ? 0x4000 : 0x3f80);
            Check(rt::Memcpy(x, input.data(), m * k * 2, rt::kMemcpyHostToDevice));
            Check(rt::GraphLaunch(exec, stream));
            Check(rt::StreamSynchronize(stream));
            std::vector<uint16_t> result(m * n / 2);
            Check(rt::Memcpy(result.data(), y, m * n, rt::kMemcpyDeviceToHost));
            for (size_t i = 0; i < result.size(); ++i) {
              auto expected = 0x4480 + (twice ? 256 : 0) +
                              (exceptional && i % 2 == 0 ? 128 : 0);
              assert(result[i] == expected);
            }
          }
        }
        Check(rt::GraphExecDestroy(exec));
        Check(rt::GraphDestroy(graph));
        Check(rt::Free(scratch));
      }
      Check(rt::StreamDestroy(stream));
      Check(rt::Free(x));
      Check(rt::Free(w));
      Check(rt::Free(encoded));
      Check(rt::Free(y));
    #endif
    }
    """
)
