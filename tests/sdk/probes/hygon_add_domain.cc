#ifndef INFINIOPS_TEST_ADD_MODERN_ONLY
#include <infini/ops.h>
#endif
#ifdef INFINIOPS_TEST_ADD_DOMAIN
#include <infini/ops/functional.h>
#endif
#include "add_domain.h"
#include <cuda_runtime.h>

#include <fstream>
#include <iostream>
#include <limits>
#include <utility>

using namespace infini::ops;
using namespace infini::ops::testing;
using Bytes = std::vector<std::byte>;
void check(cudaError_t code) {
  if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
struct Buffer {
  void *data = nullptr;
  explicit Buffer(std::size_t bytes) { check(cudaMalloc(&data, bytes)); }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer &) = delete;
  void upload(const Bytes &bytes) { check(cudaMemcpy(data, bytes.data(), bytes.size(), cudaMemcpyHostToDevice)); }
  Bytes download(std::size_t bytes) const {
    Bytes result(bytes); check(cudaMemcpy(result.data(), data, bytes, cudaMemcpyDeviceToHost)); return result;
  }
  Tensor view(DataType dtype, const AddDomainLayout &layout, int offset) const {
    auto *pointer = add_domain_count(layout) ? static_cast<std::byte *>(data) + offset * add_domain_bytes(dtype) : nullptr;
    return Tensor(pointer, layout.shape, dtype, Device(Device::Type::kHygon, 0), layout.strides);
  }
};

int main(int argc, char **argv) {
  if (argc != 2) throw std::invalid_argument("expected output file");
  int devices = 0; check(cudaGetDeviceCount(&devices));
  if (devices != 1) throw std::runtime_error("expected one visible device");
  check(cudaSetDevice(0));
  cudaStream_t stream; check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
#ifdef INFINIOPS_TEST_ADD_MODERN_ONLY
  cudaStream_t alternate; check(cudaStreamCreateWithFlags(&alternate, cudaStreamNonBlocking));
#endif
#ifndef INFINIOPS_TEST_ADD_MODERN_ONLY
  Handle handle; handle.set_stream(stream);
  Config config; config.set_implementation_index(0);
#endif
#ifdef INFINIOPS_TEST_ADD_DOMAIN
  Context context(Device(Device::Type::kHygon, 0)); context.stream = stream;
#endif
  std::ofstream record(argv[1], std::ios::binary);
  std::size_t cases = 0;
  for (auto dtype : add_domain_dtypes)
    for (std::size_t width : {1, 7, 8, 257}) {
      const auto element_bytes = add_domain_bytes(dtype), storage_elements = 8 * width + 64;
      Bytes x(storage_elements * element_bytes), y(x.size()), initial(x.size());
      for (std::size_t i = 0; i < storage_elements; ++i) {
        add_domain_encode(x.data() + i * element_bytes, add_domain_value(i, dtype, false), dtype);
        add_domain_encode(y.data() + i * element_bytes, add_domain_value(i, dtype, true), dtype);
        add_domain_encode(initial.data() + i * element_bytes, 61, dtype);
      }
      Buffer input(x.size()), other(x.size()), output(x.size());
      const std::vector<double> alphas = add_domain_floating(dtype)
          ? std::vector<double>{0, 1, 0.1003, -0.5, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}
          : std::vector<double>{0, 1, 3};
      auto fixtures = add_domain_fixtures(width);
      if (width == 8 && add_domain_floating(dtype)) {
        // All views are contiguous and 16-byte aligned at binding zero.
        // Only matching shapes may use the linear kernel.
        const AddDomainLayout matrix{{2, 8}, {8, 1}}, row{{8}, {1}};
        fixtures.push_back({"right_row", matrix, row, matrix});
        fixtures.push_back({"left_row", row, matrix, matrix});
      }
      for (const auto &fixture : fixtures)
        for (double alpha : alphas) {
          const auto a0 = input.view(dtype, fixture.input, 2);
          const auto b0 = other.view(dtype, fixture.other, 2);
          const auto out0 = output.view(dtype, fixture.output, 2);
#ifndef INFINIOPS_TEST_ADD_MODERN_ONLY
          if (!Add::CanMake(config, a0, b0, alpha, out0) || !Add::CanMake(config, a0, b0, out0))
            throw std::runtime_error("old Add query rejected fixture");
          auto prepared = Add::Make(config, a0, b0, 1.0, out0);
          prepared->set_handle(handle); prepared->set_stream(stream);
          if (prepared->capture_safe() || prepared->workspace_size_in_bytes())
            throw std::runtime_error("old Add object policy changed");
#endif
#ifdef INFINIOPS_TEST_ADD_DOMAIN
          auto plan = functional::prepare_add(context, a0, b0, out0, {alpha});
          if (plan.provider_id() != std::string("pilot.hygon.add.0:") + contracts::Add::hash || plan.capture_safe())
            throw std::runtime_error("unexpected Add provider or capture policy");
#endif
          std::vector<int> modes{0};
          const bool alias_a = add_domain_same_layout(fixture.input, fixture.output);
          const bool alias_b = add_domain_same_layout(fixture.other, fixture.output);
          if (alias_a) modes.push_back(1);
          if (alias_b) modes.push_back(2);
          if (alias_a && alias_b) modes.push_back(3);
          modes.push_back(0);
          // Width 8 gives full 16-byte packs for all three dense floating
          // types. Rebind the same plan to aligned and offset storage.
          struct Offsets { int input, other, output; };
          std::vector<Offsets> bindings{{0, 0, 0}, {2, 2, 2}, {5, 5, 5}};
          if (width == 8 && fixture.name == "dense" && add_domain_floating(dtype)) {
            // Change each address independently, then restore the aligned path.
            bindings.insert(bindings.end(), {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}});
          }
          for (const auto binding : bindings)
            for (int mode : modes) {
              const int lhs = binding.input, rhs_offset = mode == 3 ? lhs : binding.other;
              const int dst = mode == 1 || mode == 3 ? lhs : mode == 2 ? rhs_offset : binding.output;
              const auto a = input.view(dtype, fixture.input, lhs);
              const auto b = (mode == 3 ? input : other).view(dtype, fixture.other, rhs_offset);
              auto &destination = mode == 1 || mode == 3 ? input : mode == 2 ? other : output;
              const auto out = destination.view(dtype, fixture.output, dst);
              const auto &before = mode == 1 || mode == 3 ? x : mode == 2 ? y : initial;
              const auto &right = mode == 3 ? x : y;
#ifdef INFINIOPS_TEST_ADD_MODERN_ONLY
              // Each previous execution has completed before this rebind.
              std::swap(stream, alternate);
              context.stream = stream;
#endif
              Bytes direct;
              for (int path = 0; path <
#ifdef INFINIOPS_TEST_ADD_MODERN_ONLY
                   2
#elif defined(INFINIOPS_TEST_ADD_DOMAIN)
                   4
#else
                   2
#endif
                   ; ++path) {
                input.upload(x); other.upload(y); output.upload(initial);
                // The nonblocking execution stream need not wait for default-stream uploads.
                check(cudaStreamSynchronize(nullptr));
#ifdef INFINIOPS_TEST_ADD_MODERN_ONLY
                if (path == 0) plan.run(context, {a, b, out});
                else functional::add(context, a, b, out, {alpha});
#else
                if (path == 0) {
                  if (alpha == 1) Add::Call(handle, config, a, b, out);
                  else Add::Call(handle, config, a, b, alpha, out);
                } else if (path == 1) {
                  if (alpha == 1) (*prepared)(a, b, out);
                  else (*prepared)(a, b, alpha, out);
                }
#ifdef INFINIOPS_TEST_ADD_DOMAIN
                else if (path == 2) plan.run(context, {a, b, out});
                else functional::add(context, a, b, out, {alpha});
#endif
#endif
                check(cudaStreamSynchronize(stream)); check(cudaGetLastError());
                const auto actual = destination.download(x.size());
                std::vector<bool> written(storage_elements);
                for (std::size_t i = 0; i < add_domain_count(fixture.output); ++i) {
                  const auto ai = lhs + add_domain_offset(i, fixture.input, fixture.output);
                  const auto bi = rhs_offset + add_domain_offset(i, fixture.other, fixture.output);
                  const auto oi = dst + add_domain_offset(i, fixture.output, fixture.output);
                  const auto observed = add_domain_decode(actual.data() + oi * element_bytes, dtype);
                  const auto left = add_domain_decode(x.data() + ai * element_bytes, dtype);
                  const auto rhs = add_domain_decode(right.data() + bi * element_bytes, dtype);
                  if (!add_domain_matches(observed, left, rhs, alpha, dtype))
                    throw std::runtime_error("Add independent reference differs: " + fixture.name + " dtype=" + std::to_string(static_cast<int>(dtype)));
                  written.at(oi) = true;
                }
                for (std::size_t i = 0; i < storage_elements; ++i)
                  if (!written[i] && std::memcmp(actual.data() + i * element_bytes, before.data() + i * element_bytes, element_bytes))
                    throw std::runtime_error("Add modified output padding");
                if ((&destination != &input && input.download(x.size()) != x) ||
                    (&destination != &other && other.download(y.size()) != y) ||
                    (&destination != &output && output.download(initial.size()) != initial))
                  throw std::runtime_error("Add modified a non-output buffer");
                if (path == 0) { direct = actual; record.write(reinterpret_cast<const char *>(actual.data()), actual.size()); }
                else if (actual != direct) throw std::runtime_error("Add entry outputs differ bitwise");
                ++cases;
              }
            }
        }
    }
#ifdef INFINIOPS_TEST_ADD_DOMAIN
  Buffer a(1024), b(1024), out(1024);
  const Bytes marker(1024, std::byte{0x5a}); a.upload(marker); b.upload(marker); out.upload(marker);
  check(cudaStreamSynchronize(nullptr));
  const AddDomainLayout shape{{2, 4}, {6, 1}}, row{{4}, {1}};
  const auto x = a.view(DataType::kFloat32, shape, 0), y = b.view(DataType::kFloat32, row, 0), z = out.view(DataType::kFloat32, shape, 0);
  const auto reject = [&](const contracts::Add::Args &args, double alpha) {
    if (sdk::global_registry().can_prepare<contracts::Add>(context, args, {alpha}))
      throw std::runtime_error("invalid Add query accepted");
    bool failed = false;
    try { sdk::global_registry().prepare<contracts::Add>(context, args, {alpha}); }
    catch (const std::invalid_argument &) { failed = true; }
    if (!failed) throw std::runtime_error("invalid Add prepare accepted");
    if (a.download(1024) != marker || b.download(1024) != marker || out.download(1024) != marker)
      throw std::runtime_error("rejected Add modified storage");
  };
  reject({x, y, a.view(DataType::kFloat32, shape, 1)}, 1);
  reject({x, a.view(DataType::kFloat32, row, 0), x}, 1);
  reject({a.view(DataType::kFloat32, {{2, 4}, {-6, 1}}, 8), y, z}, 1);
  reject({x, y, out.view(DataType::kFloat32, {{2, 4}, {1, 1}}, 0)}, 1);
  const auto ia = a.view(DataType::kInt8, shape, 0), ib = b.view(DataType::kInt8, row, 0), iz = out.view(DataType::kInt8, shape, 0);
  reject({ia, ib, iz}, 0.5); reject({ia, ib, iz}, 128);
  reject({ia, ib, iz}, std::numeric_limits<double>::quiet_NaN());
  const auto ua = a.view(DataType::kUInt64, shape, 0), ub = b.view(DataType::kUInt64, row, 0), uz = out.view(DataType::kUInt64, shape, 0);
  reject({ua, ub, uz}, -1);
  const std::uint64_t limit = std::uint64_t{1} << 32;
  const auto metadata = [&](std::uint64_t count) {
    Tensor view(nullptr, {static_cast<Tensor::Size>(count)}, DataType::kFloat32, context.device, {1});
    return contracts::Add::Args{view, view, view};
  };
  if (!sdk::global_registry().can_prepare<contracts::Add>(context, metadata(limit), {1}) ||
      sdk::global_registry().can_prepare<contracts::Add>(context, metadata(limit + 1), {1}))
    throw std::runtime_error("Add native index boundary changed");
#endif
  record.close(); if (!record) throw std::runtime_error("Add output write failed");
#ifdef INFINIOPS_TEST_ADD_MODERN_ONLY
  check(cudaStreamDestroy(alternate));
#endif
  check(cudaStreamDestroy(stream));
  std::cout << "PASS add_domain_cases=" << cases << '\n';
}
