#include "device.h"
#include <infini/ops/contracts/cast.h>

#include <cstring>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Cast = contracts::Cast;
using FP = std::uint32_t;
using BF = std::uint16_t;
constexpr auto fp = DataType::kFloat32, bf = DataType::kBFloat16;
const Device card(Device::Type::kCambricon, 0);
const Policy stripes{"cambricon_bang.cambricon.conversion.cast.dense_stripes"};
const Policy cnnl{std::string("cambricon.cnnl.cast:") + Cast::hash};

void identify() {
  use_isolated_card();
  cnrtDeviceProp_t prop{};
  check(cnrtGetDeviceProperties(&prop, 0));
  char uuid[33]{};
  for (int i = 0; i < 16; ++i)
    std::snprintf(uuid + 2 * i, 3, "%02x", static_cast<unsigned char>(prop.uuid.uuid[i]));
  const auto expected = std::getenv("INFINIOPS_TEST_CAMBRICON_UUID");
  require(expected && !std::strcmp(uuid, expected), "device UUID mismatch");
  std::cout << "visible=1 device=" << prop.name << " uuid=" << uuid << std::endl;
}

FP sample(std::size_t i) {
  constexpr FP edges[] = {0, 0x80000000, 1, 0x80000001, 0x7fffff, 0x800000,
                          0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000, 0x7f800001, 0xffc01234};
  if (i < std::size(edges)) return edges[i];
  i -= std::size(edges);
  if (i < 3 * 65536) return (FP(i) << 16) | FP(0x7fff + i / 65536);
  return FP(i) * 2654435761u;
}

// Preserve the dense CNNL encoding, including the distinction from pitched Cast.
BF convert(FP x) {
  if ((x & 0x7fffffff) > 0x7f800000) return 0x7f81;
  const auto low = x & 0xffff, high = x >> 16;
  return BF(high + (low > 0x8000 || (low == 0x8000 && (high & 1))));
}
FP convert(BF x) {
  return (x & 0x7fff) > 0x7f80 ? 0x7f800001 : FP(x) << 16;
}

template <class In, class Out> void verify(std::size_t n) {
  constexpr bool wide = sizeof(In) == 2;
  constexpr auto from = wide ? bf : fp, to = wide ? fp : bf;
  Queue first, other;
  Context ctx(card);
  ctx.stream = first.value;
  Buffer x((n + 16) * sizeof(In)), y((n + 16) * sizeof(Out)), z(x.bytes);
  Buffer x2(x.bytes), y2(y.bytes);
  auto bind = [&](Buffer &in, Buffer &out, int offset) -> Cast::Args {
    return {Tensor(static_cast<In *>(in.data) + offset, {1, n}, from, card),
            Tensor(static_cast<Out *>(out.data) + 3 * offset, {n}, to, card)};
  };
  auto args = bind(x, y, 0);
  auto &r = sdk::global_registry();
  require(r.can_replace<Cast>(ctx, args, {}, stripes), "ineligible replacement");
  auto trial = r.prepare_for<Cast>(ctx, args, {}, sdk::Use::Retained, stripes);
  require(trial.provider_id() == stripes.provider_id && !trial.workspace_size_in_bytes(),
          "unexpected candidate");
  for (auto use : {sdk::Use::Immediate, sdk::Use::Retained, sdk::Use::Cached})
    require(r.prepare_for<Cast>(ctx, args, {}, use).provider_id() == cnnl.provider_id,
            "fixed preparation changed");

  auto run = [&](Buffer &in, Buffer &out, Queue &q, int offset) {
    ctx.stream = q.value;
    auto a = bind(in, out, offset);
    std::vector<In> input(n + 16, In(0xa55a)), back(n + 16, In(0xfeed));
    std::vector<Out> expected(n + 16, Out(0x5aa5));
    for (std::size_t j = 0; j < n; ++j) {
      In v = wide ? In(j + offset * 97) : In(sample(j + offset));
      input[j + offset] = v;
      expected[j + 3 * offset] = convert(v);
      back[j + 1] = convert(convert(v));
    }
    in.put(input);
    auto poison = expected;
    for (std::size_t j = 0; j < n; ++j) poison[j + 3 * offset] = ~expected[j + 3 * offset];
    out.put(poison);
    functional::cast_args(ctx, a, {}, cnnl);
    check(cnrtQueueSync(q.value));
    require(out.get<Out>() == expected && in.get<In>() == input, "CNNL reference mismatch");
    out.put(poison);
    auto initial = back;
    for (std::size_t j = 1; j <= n; ++j) initial[j] = ~back[j];
    z.put(initial);
    trial.run(ctx, a);
    // Consume the saved tensor on the same stream, without an intervening sync.
    Tensor restored(static_cast<In *>(z.data) + 1, {n}, from, card);
    functional::cast(ctx, a.out, restored, {}, cnnl);
    check(cnrtQueueSync(q.value));
    require(in.get<In>() == input && out.get<Out>() == expected && z.get<In>() == back,
            "input, intermediate, consumer or guard mismatch");
  };
  run(x, y, first, 0);
  run(x2, y2, other, 1);

  Buffer shared((n + 16) * 4);
  auto reject = [&](const Cast::Args &bad) {
    try {
      trial.run(ctx, bad);
    } catch (const std::invalid_argument &) {
      return;
    }
    throw std::runtime_error("accepted invalid binding");
  };
  for (int off : {0, 1}) {
    Cast::Args bad{Tensor(shared.data, {1, n}, from, card),
                   Tensor(static_cast<Out *>(shared.data) + off, {n}, to, card)};
    require(!r.can_prepare<Cast>(ctx, bad, {}, stripes), "accepted mixed overlap");
    reject(bad);
  }
  reject({args.input, Tensor(y.data, {1, n}, to, card)});
  reject({args.out, args.input});
  reject({args.input, Tensor(static_cast<char *>(y.data) + 1, {n}, to, card)});
  run(x, y, first, 2);
  std::cout << "PASS n=" << n << " wide=" << wide << " " << trial.provider_id() << std::endl;
}

void exclusions() {
  Queue q;
  Context ctx(card);
  ctx.stream = q.value;
  auto &r = sdk::global_registry();
  Buffer in(4 * ((1 << 22) + 64)), out(in.bytes);
  for (std::size_t n : {0, 64, 1984, 2047, (1 << 22) + 1, (1 << 22) + 64}) {
    Cast::Args a{Tensor(in.data, {n}, bf, card), Tensor(out.data, {n}, fp, card)};
    require(!r.can_prepare<Cast>(ctx, a, {}, stripes) && !r.can_replace<Cast>(ctx, a, {}, stripes),
            "ineligible length");
    require(r.prepare<Cast>(ctx, a, {}).provider_id() == cnnl.provider_id, "lost CNNL fallback");
  }
  Tensor x(in.data, {2048}, bf, card), y(out.data, {2048}, fp, card);
  require(bool(Cast::validate(ctx, {x, x}, {}, true)), "same-dtype exact alias");
  require(!r.can_prepare<Cast>(ctx, {x, x}, {}, stripes), "accepted same type");
  require(!r.can_prepare<Cast>(ctx, {Tensor(in.data, {2048}, DataType::kFloat16, card), y},
                               {}, stripes), "accepted half");
  Tensor pitched(out.data, {32, 64}, fp, card, {65, 1});
  require(!r.can_prepare<Cast>(ctx, {x, pitched}, {}, stripes), "accepted pitched");
  require(!r.can_prepare<Cast>(ctx, {pitched, x}, {}, stripes), "accepted pitched input");
  require(!r.can_prepare<Cast>(Context(card), {x, y}, {}, stripes), "accepted null stream");
  require(!r.can_prepare<Cast>(ctx, {x, Tensor(out.data, {2047}, fp, card)}, {}, stripes),
          "accepted unequal count");
}
} // namespace

int main() try {
  identify();
  infini::rt::set_runtime_device_type(card.type());
  exclusions();
  for (int n : {2048, 2049, 2111, 2112, 4096, 65536, 322560, 1048512, 1048576, 1048577,
                1048640, 1290240, 1290241, 1650688, 2097152, 2097153, 2097216,
                3145792, 3175200, 4194240, 4194303, 4194304}) {
    verify<BF, FP>(n);
    verify<FP, BF>(n);
  }
  std::cout << "PASS Cast stripes" << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
