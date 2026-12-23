#ifdef METAX_ATTENTION_NATIVE_REFERENCE
#include "native/cuda/metax/ops/embedding/kernel.h"
#include "native/cuda/metax/ops/fill/kernel.h"
#include "native/cuda/metax/ops/reshape_and_cache_flash/kernel.h"
#include "native/cuda/metax/ops/rotary_embedding/kernel.h"
#include "native/cuda/metax/ops/softmax/kernel.h"
#else
#include <infini/ops.h>
#include <infini/ops/contracts/embedding.h>
#include <infini/ops/contracts/fill.h>
#include <infini/ops/contracts/reshape_and_cache_flash.h>
#include <infini/ops/contracts/rotary_embedding.h>
#include <infini/ops/contracts/softmax.h>
#endif
#include <infini/rt/device_guard.h>

#include <cstdint>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace {
using namespace infini::ops;
namespace rt = infini::rt::runtime;
constexpr auto platform = Device::Type::kMetax;

void require(bool result, const std::string &message) {
  if (!result)
    throw std::runtime_error(message);
}

void check(rt::Error result) {
  if (result != rt::kSuccess)
    throw std::runtime_error("InfiniRT fixture operation failed with status " + std::to_string(int(result)));
}

struct Stream {
  rt::Stream value{};
  Stream() { check(rt::StreamCreate(&value)); }
  ~Stream() { rt::StreamDestroy(value); }
  void wait() const { check(rt::StreamSynchronize(value)); }
};

using Bytes = std::vector<std::uint8_t>;
struct TensorFixture {
  DataType dtype;
  Tensor::Shape shape;
  Tensor::Strides strides;
  Bytes initial, expected;
  double tolerance = 0.0;
};
using Tensors = std::vector<std::optional<TensorFixture>>;
enum class Kind { Cache, Rotary, Fill, Embedding, Softmax };
struct RotaryOptions {
  std::int64_t head_size = 0;
  bool is_neox = true;
  std::int64_t rope_dim_offset = 0;
  bool inverse = false;
};
struct FillOptions {
  double value;
};
struct EmbeddingOptions {
  std::optional<int64_t> padding_idx;
  std::optional<double> max_norm;
  double norm_type;
  bool scale_grad_by_freq;
  bool sparse;
};
struct SoftmaxOptions {
  int64_t axis;
};
struct Fixture {
  Kind kind;
  std::string name;
  Tensors tensors;
  std::variant<std::monostate, RotaryOptions, FillOptions, EmbeddingOptions, SoftmaxOptions> options;
  Tensors next;
};

class Allocation {
public:
  Allocation(const Stream &stream, std::size_t size) : stream_(stream), size_(size) {
    check(rt::Malloc(&data_, size_ ? size_ : 1));
  }
  Allocation(const Allocation &) = delete;
  Allocation &operator=(const Allocation &) = delete;
  ~Allocation() { rt::StreamSynchronize(stream_.value); rt::Free(data_); }
  void put(const Bytes &bytes) {
    require(bytes.size() == size_, "fixture buffer size changed");
    if (size_)
      check(rt::MemcpyAsync(data_, bytes.data(), size_, rt::kMemcpyHostToDevice, stream_.value));
  }
  Bytes get() const {
    Bytes result(size_);
    if (size_)
      check(rt::MemcpyAsync(result.data(), data_, size_, rt::kMemcpyDeviceToHost, stream_.value));
    stream_.wait();
    return result;
  }
  void *data() const { return data_; }

private:
  const Stream &stream_;
  std::size_t size_;
  void *data_{};
};

class Buffers {
public:
  Buffers(Device device, const Stream &stream, const Tensors &fixture) : stream_(stream) {
    for (const auto &t : fixture) {
      if (!t) {
        memory_.push_back(nullptr);
        views.emplace_back(std::nullopt);
        continue;
      }
      memory_.push_back(std::make_unique<Allocation>(stream, t->initial.size()));
      void *const data = memory_.back()->data();
      views.emplace_back(t->strides.empty() ? Tensor(data, t->shape, t->dtype, device)
                                           : Tensor(data, t->shape, t->dtype, device, t->strides));
    }
    reset(fixture);
  }
  void reset(const Tensors &fixture) {
    require(fixture.size() == views.size(), "live fixture arity changed");
    for (std::size_t i = 0; i < fixture.size(); ++i) {
      require(bool(fixture[i]) == bool(views[i]), "live fixture optional tensor changed");
      if (!fixture[i])
        continue;
      require(fixture[i]->shape == views[i]->shape() && fixture[i]->dtype == views[i]->dtype(),
              "live fixture metadata changed");
      memory_[i]->put(fixture[i]->initial);
    }
    stream_.wait();
  }
  void expect(const Tensors &fixture, const std::string &label, bool prepared = false) const {
    for (std::size_t i = 0; i < fixture.size(); ++i) {
      if (fixture[i]) {
        const auto &expected = prepared ? fixture[i]->initial : fixture[i]->expected;
        const auto actual = memory_[i]->get();
        const auto tolerance = prepared ? 0.0 : fixture[i]->tolerance;
        require(actual == expected || (tolerance && within_tolerance(actual, expected, tolerance)),
                label + " differs at tensor " + std::to_string(i));
      }
    }
  }
  void dump(const std::string &path) const {
    std::ofstream output(path, std::ios::binary);
    for (const auto &memory : memory_) {
      if (memory) {
        const auto bytes = memory->get();
        output.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
      }
    }
    require(bool(output), "cannot write fixture dump");
  }
  std::vector<std::optional<Tensor>> views;

private:
  static bool within_tolerance(const Bytes &actual, const Bytes &expected, double tolerance) {
    if (actual.size() != expected.size() || expected.size() % sizeof(float))
      return false;
    for (std::size_t offset = 0; offset < expected.size(); offset += sizeof(float)) {
      float value, target;
      std::memcpy(&value, actual.data() + offset, sizeof(float));
      std::memcpy(&target, expected.data() + offset, sizeof(float));
      // Negative values in the softmax golden are untouched padding bytes.
      if (target < 0 ? value != target : !(std::abs(value - target) <= tolerance))
        return false;
    }
    return true;
  }

  const Stream &stream_;
  std::vector<std::unique_ptr<Allocation>> memory_;
};

template <class Key, class... Args>
void legacy(const Stream &stream, bool prepared, const Args &...args) {
#ifdef METAX_ATTENTION_NATIVE_REFERENCE
  (void)prepared;
  Operator<Key, platform> op(args...);
  require(!op.capture_safe(), "frozen native capture flag differs");
  op.set_stream(stream.value);
  op(args...);
#else
  const auto config = Key::DefaultConfig(platform);
  require(config.implementation_index() == 0 && Key::CanMake(config, args...), "legacy slot 0 must support fixture");
  if (prepared) {
    auto op = Key::Make(config, args...);
    require(!op->capture_safe(), "legacy capture flag changed");
    op->set_stream(stream.value);
    (*op)(args...);
  } else {
    Handle handle;
    handle.set_stream(stream.value);
    Key::Call(handle, config, args...);
  }
#endif
  stream.wait();
}

void legacy_fixture(const Fixture &fixture, Device device, const Stream &stream,
                    const Buffers &buffers, bool prepared) {
  const auto &t = buffers.views;
  switch (fixture.kind) {
  case Kind::Cache: {
    const Tensor unused_scale(nullptr, {1}, DataType::kFloat32, device);
    legacy<ReshapeAndCacheFlash>(stream, prepared, *t[0], *t[1], *t[2], unused_scale, unused_scale,
                                 std::string("auto"), *t[3], *t[4]);
    break;
  }
  case Kind::Rotary: {
    const auto &options = std::get<RotaryOptions>(fixture.options);
    legacy<RotaryEmbedding>(stream, prepared, *t[0], *t[1], t[2], *t[3], options.head_size,
                            options.is_neox, options.rope_dim_offset, options.inverse);
    break;
  }
  case Kind::Fill:
    legacy<Fill>(stream, prepared, *t[0], std::get<FillOptions>(fixture.options).value, *t[0]);
    break;
  case Kind::Embedding: {
    const auto &options = std::get<EmbeddingOptions>(fixture.options);
    legacy<Embedding>(stream, prepared, *t[0], *t[1], options.padding_idx, options.max_norm,
                      options.norm_type, options.scale_grad_by_freq, options.sparse, *t[2]);
    break;
  }
  case Kind::Softmax:
    legacy<Softmax>(stream, prepared, *t[0], std::get<SoftmaxOptions>(fixture.options).axis,
                    std::optional<DataType>{}, *t[1]);
    break;
  }
}

#ifndef METAX_ATTENTION_NATIVE_REFERENCE
template <class Contract, class Args, class Attrs, class Functional>
void modern_fixture(const Fixture &fixture, const Context &context, const Stream &stream,
                    Buffers &current, Args bind, Attrs attrs, Functional functional) {
  current.reset(fixture.tensors);
  functional(context, bind(current.views), attrs, {});
  current.expect(fixture.tensors, "typed function " + fixture.name);
  current.reset(fixture.tensors);
  auto plan = sdk::global_registry().prepare<Contract>(context, bind(current.views), attrs);
  require(!plan.capture_safe(), "unexpected typed capture flag");
  current.expect(fixture.tensors, "preparation " + fixture.name, true);
  Buffers rebound(context.device, stream, fixture.tensors);
  plan.call(context, bind(rebound.views));
  rebound.expect(fixture.tensors, "rebound typed plan " + fixture.name);
  if (!fixture.next.empty()) {
    rebound.reset(fixture.next);
    plan.call(context, bind(rebound.views));
    rebound.expect(fixture.next, "updated live inputs " + fixture.name);
  }
}
#endif

void run(const Fixture &fixture, Device device, const Stream &stream, const std::string &dump) {
  Buffers current(device, stream, fixture.tensors);
  legacy_fixture(fixture, device, stream, current, false);
  current.expect(fixture.tensors, "legacy call " + fixture.name);
  current.dump(dump + "/" + fixture.name + ".bin");
  if (fixture.kind == Kind::Softmax && current.views[0]->IsContiguous() &&
      fixture.tensors[0]->initial.size() == fixture.tensors[1]->expected.size()) {
    auto alias = fixture.tensors;
    alias[0]->expected = alias[1]->expected;
    alias[0]->tolerance = alias[1]->tolerance;
    alias[1]->expected = alias[1]->initial;
    alias[1]->tolerance = 0.0;
    Buffers in_place(device, stream, alias);
    const auto &input = *in_place.views[0];
    legacy<Softmax>(stream, true, input, std::get<SoftmaxOptions>(fixture.options).axis,
                    std::optional<DataType>{}, input);
    in_place.expect(alias, "legacy in-place Softmax " + fixture.name);
  }
#ifndef METAX_ATTENTION_NATIVE_REFERENCE
  current.reset(fixture.tensors);
  legacy_fixture(fixture, device, stream, current, true);
  current.expect(fixture.tensors, "legacy instance " + fixture.name);
  Context context(device);
  context.stream = stream.value;
  switch (fixture.kind) {
  case Kind::Cache: {
    using Contract = contracts::ReshapeAndCacheFlash;
    const auto bind = [](const auto &t) { return Contract::Args{*t[0], *t[1], *t[2], *t[3], *t[4]}; };
    modern_fixture<Contract>(fixture, context, stream, current, bind, Contract::Attrs{},
                              functional::reshape_and_cache_flash_args);
    break;
  }
  case Kind::Rotary: {
    using Contract = contracts::RotaryEmbedding;
    const auto bind = [](const auto &t) { return Contract::Args{*t[0], *t[1], t[2], *t[3]}; };
    const auto &a = std::get<RotaryOptions>(fixture.options);
    modern_fixture<Contract>(fixture, context, stream, current, bind,
                              Contract::Attrs{a.head_size, a.is_neox, a.rope_dim_offset, a.inverse},
                              functional::rotary_embedding_args);
    break;
  }
  case Kind::Fill: {
    using Contract = contracts::Fill;
    const auto bind = [](const auto &t) { return Contract::Args{*t[0]}; };
    modern_fixture<Contract>(fixture, context, stream, current, bind,
                             Contract::Attrs{std::get<FillOptions>(fixture.options).value},
                             functional::fill_args);
    break;
  }
  case Kind::Embedding: {
    using Contract = contracts::Embedding;
    const auto bind = [](const auto &t) { return Contract::Args{*t[0], *t[1], *t[2]}; };
    const auto &a = std::get<EmbeddingOptions>(fixture.options);
    modern_fixture<Contract>(fixture, context, stream, current, bind,
                             Contract::Attrs{a.padding_idx, a.max_norm, a.norm_type, a.scale_grad_by_freq, a.sparse},
                             functional::embedding_args);
    break;
  }
  case Kind::Softmax: {
    using Contract = contracts::Softmax;
    const auto bind = [](const auto &t) { return Contract::Args{*t[0], *t[1]}; };
    modern_fixture<Contract>(fixture, context, stream, current, bind,
                             Contract::Attrs{std::get<SoftmaxOptions>(fixture.options).axis},
                             functional::softmax_args);
    break;
  }
  }
#endif
}
int run_fixtures(int index, const char *dump_directory) {
  try {
    const Device device(platform, index);
    infini::rt::DeviceGuard guard(platform, index, true);
    Stream stream;
#include "attention_cases.inc"
    for (const auto &fixture : shared_cases)
      run(fixture, device, stream, dump_directory);
    std::cout << "PASS MetaX native fixtures=" << shared_cases.size() << std::endl;
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
} // namespace

#ifdef METAX_ATTENTION_PYTHON_PROCESS
extern "C" int run_metax_native_fixtures(int index, const char *dump_directory) {
  return run_fixtures(index, dump_directory);
}
#else
int main(int argc, char **argv) {
  try {
    require(argc == 3, "supply an approved physical device and existing dump directory");
    return run_fixtures(std::stoi(argv[1]), argv[2]);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
#endif
