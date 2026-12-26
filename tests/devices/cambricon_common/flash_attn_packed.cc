// Standalone next consumer. Build the CNNL flash_attn_packed package with
// the existing CNNL forward and BANG strided backward primaries.
#include "device.h"
#include <infini/ops/contracts/flash_attn_varlen_backward.h>
#include <infini/ops/contracts/flash_attn_varlen_func.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Forward = contracts::FlashAttnVarlenFunc;
using Backward = contracts::FlashAttnVarlenBackward;
using Word = std::uint16_t;
constexpr std::size_t heads = 16, width = 72;
constexpr Word poison = 0x7fc5;

Word bf16(float f) {
  std::uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  return Word((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

void exercise(Device device, std::size_t n) {
  const auto count = n * heads * width;
  const auto bytes = (count + 2) * sizeof(Word);
  Buffer q(bytes), k(bytes), v(bytes), dy(bytes), out(bytes), dq(bytes), dk(bytes), dv(bytes);
  Buffer lse((n * heads + 2) * sizeof(float)), prefix(3 * sizeof(int));
  Buffer snapshot(bytes), saved_lse(lse.bytes);
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  auto activation = [&](Buffer &b, int offset) {
    return Tensor(static_cast<Word *>(b.data) + offset, {n, heads, width}, DataType::kBFloat16, device);
  };
  auto forward = [&](int offset, bool save) {
    Tensor cu(static_cast<int *>(prefix.data) + offset, {2}, DataType::kInt32, device);
    Forward::Args a{activation(q, offset), activation(k, offset), activation(v, offset), cu, cu,
                    activation(out, offset)};
    if (save)
      a.softmax_lse.emplace(static_cast<float *>(lse.data) + offset,
                            Tensor::Shape{heads, n}, DataType::kFloat32, device);
    return a;
  };
  auto backward = [&](const Forward::Args &a, int offset) -> Backward::Args {
    return {a.q, a.k, a.v, a.cu_seqlens_q, a.cu_seqlens_k, a.out, *a.softmax_lse,
            activation(dy, offset), activation(dq, offset), activation(dk, offset), activation(dv, offset)};
  };

  const auto &registry = sdk::global_registry();
  const std::int64_t length = n;
  Forward::Attrs fa{length, length};
  Backward::Attrs ba{length, length};
  const auto init = forward(0, true);
  auto infer = registry.prepare<Forward>(ctx, forward(0, false), fa);
  auto train = registry.prepare<Forward>(ctx, init, fa);
  auto grad = registry.prepare<Backward>(ctx, backward(init, 0), ba);
  require(train.provider_id() == std::string("cambricon.cnnl.flash_attn_packed:") + Forward::hash &&
          infer.provider_id() == train.provider_id() &&
          grad.provider_id() == std::string("cambricon.cnnl.flash_attn_packed_backward:") + Backward::hash,
          "packed CNNL route missing");
  require(!infer.capture_safe() && !train.capture_safe() && !grad.capture_safe(), "unexpected capture");
  const auto scratch = std::max({infer.workspace_size_in_bytes(), train.workspace_size_in_bytes(),
                                 grad.workspace_size_in_bytes()});
  require(scratch < n * heads * width * 16, "unexpected quadratic scratch");
  Buffer workspace(scratch);
  ctx.workspace = workspace.data;
  ctx.workspace_size_in_bytes = scratch;

  const Tensor metadata(nullptr, {n, heads, width}, DataType::kBFloat16, device);
  Backward::Args probe{init.q, init.k, init.v, init.cu_seqlens_q, init.cu_seqlens_k, init.out,
                       *init.softmax_lse, metadata, metadata, metadata, metadata};
  require(bool(registry.can_prepare<Backward>(ctx, probe, ba)), "gradient metadata rejected");
  require(!grad.run_if_supported(ctx, probe, ba), "accepted missing gradient storage");
  for (auto scale : {0., -1., 1.01, std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()}) {
    auto bad = fa;
    bad.softmax_scale = scale;
    require(!registry.can_prepare<Forward>(ctx, init, bad), "invalid scale");
  }
  auto window = fa;
  window.window_size[0] = 0;
  require(!registry.can_prepare<Forward>(ctx, init, window), "local window accepted");
  auto missing = ctx;
  missing.stream = nullptr;
  require(!train.run_if_supported(missing, init, fa) &&
          !grad.run_if_supported(missing, backward(init, 0), ba), "null stream accepted");
  missing = ctx;
  missing.workspace_size_in_bytes = infer.workspace_size_in_bytes() - 1;
  require(!infer.run_if_supported(missing, forward(0, false), fa), "short workspace accepted");

  for (int offset : {0, 1}) {
    ctx.stream = offset ? second.value : first.value;
    auto a = forward(offset, true);
    auto b = backward(a, offset);
    Forward::Args overlap{a.q, a.k, a.v, a.cu_seqlens_q, a.cu_seqlens_k, activation(q, 1 - offset)};
    Backward::Args alias{a.q, a.k, a.v, a.cu_seqlens_q, a.cu_seqlens_k, a.out, *a.softmax_lse,
                         b.grad_out, b.dq, b.dk, b.dq};
    require(!infer.run_if_supported(ctx, overlap, fa) && !grad.run_if_supported(ctx, alias, ba),
            "overlapping writes accepted");
    require(!train.run_if_supported(ctx, forward(offset, false), fa), "dropped LSE on rebind");
    std::vector<int> cu(3, -1);
    cu[offset] = 0;
    cu[offset + 1] = int(n);
    prefix.put(cu);
    std::vector<Word> zeros(count + 2, 0), x(zeros), keys(zeros), values(zeros), g(zeros);
    std::vector<Word> y(zeros), gx(zeros), gk(zeros), gv(zeros);
    std::vector<float> saved(n * heads + 2, -1.f);
    std::vector<Word> blank(count + 2, poison);
    for (auto *expected : {&y, &gx, &gk, &gv}) {
      (*expected)[0] = offset ? poison : 0;
      (*expected)[count + offset] = poison;
      expected->back() = poison;
    }
    // Uniform probabilities. With K=0 and Q=1, dK is proportional
    // to the centered V. With Q=0 and K=V, dQ is their covariance.
    // The odd-length tails use constant V and exact zero score gradients.
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t h = 0; h < heads; ++h) {
        const auto pos = offset + (i * heads + h) * width;
        const float sign = h % 2 ? -1.f : 1.f, value = i % 2 ? -1.f : 1.f;
        values[pos + 1] = y[pos + 1] = bf16(sign);
        g[pos + width - 1] = gv[pos + width - 1] = bf16(sign);
        if (n == 4096) {
          values[pos + width - 1] = bf16(value);
          if (!offset) {
            x[pos] = bf16(1.f);
            gk[pos] = bf16(sign * value / std::sqrt(float(width)));
          } else {
            keys[pos] = bf16(value);
            gx[pos] = bf16(sign / std::sqrt(float(width)));
          }
          // Two adjacent halfway values round to even in opposite directions.
          values[pos + 2] = 0x3f80 + (i % 2);
          values[pos + 3] = 0x3f81 + (i % 2);
          y[pos + 2] = 0x3f80;
          y[pos + 3] = 0x3f82;
        }
      }
    }
    q.put(x);
    k.put(keys);
    v.put(values);
    dy.put(g);
    out.put(blank);
    dq.put(blank);
    dk.put(blank);
    dv.put(blank);
    lse.put(saved);
    auto sync = [&] { check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream))); };
    // Snapshot on the rebound stream before any blocking host transfer
    // could hide a launch on the old queue. Poison the destination first.
    auto copy = [&](Buffer &dst, Buffer &src) {
      check(cnrtMemcpyAsync(dst.data, src.data, src.bytes,
                            static_cast<cnrtQueue_t>(ctx.stream), cnrtMemcpyDevToDev));
    };
    snapshot.put(blank);
    saved_lse.put(saved);
    check(cnrtQueueSync(first.value));
    check(cnrtQueueSync(second.value));
    infer.run(ctx, forward(offset, false));
    copy(snapshot, out);
    sync();
    require(snapshot.get<Word>() == y, "inference queue mismatch");
    require(out.get<Word>() == y && lse.get<float>() == saved, "inference or rounding mismatch");
    out.put(blank);
    snapshot.put(blank);
    sync();
    train.run(ctx, a);
    copy(saved_lse, lse);
    grad.run(ctx, b);
    copy(snapshot, dv);
    sync(); // Finish all work before reusing either plans or buffers on the other queue.
    require(out.get<Word>() == y, "training output mismatch");
    auto actual = lse.get<float>();
    for (std::size_t j = offset; j < offset + n * heads; ++j) {
      require(std::abs(actual[j] - std::log(float(n))) < 2e-6f, "LSE mismatch");
      saved[j] = actual[j];
    }
    require(actual == saved, "LSE guard");
    require(saved_lse.get<float>() == saved, "training queue mismatch");
    require(snapshot.get<Word>() == gv, "gradient queue mismatch");
    require(dq.get<Word>() == gx, "dQ mismatch");
    require(dk.get<Word>() == gk, "dK mismatch");
    require(dv.get<Word>() == gv, "dV mismatch");
    require(q.get<Word>() == x && k.get<Word>() == keys && v.get<Word>() == values &&
            dy.get<Word>() == g && prefix.get<int>() == cu, "input modified");
    if (n == 4096) {
      // NaN and signed infinities in V contaminate exactly their own head
      // and feature. Neither the scores nor the other output lanes change.
      values[offset + 4] = 0x7fc1;
      values[offset + 5] = 0x7f80;
      values[offset + 6] = 0xff80;
      v.put(values);
      infer.run(ctx, forward(offset, false));
      sync();
      auto special = out.get<Word>();
      for (std::size_t i = 0; i < n; ++i) {
        auto start = offset + i * heads * width;
        require((special[start + 4] & 0x7fff) > 0x7f80, "V NaN lost");
        y[start + 4] = special[start + 4];
        y[start + 5] = 0x7f80;
        y[start + 6] = 0xff80;
      }
      require(special == y, "nonfinite V escaped its lane");
    }
    if (offset) {
      // Hit three different kinds of inf-inf normalization in the last
      // head and last tile. A genuinely NaN score must stay NaN.
      const auto row = offset + ((n - 1) * heads + heads - 1) * width;
      std::fill(x.begin(), x.end(), 0x3f80);
      std::fill(keys.begin(), keys.end(), 0x3f80);
      x[row] = 0x7f80;
      x[row - heads * width] = 0xff80;
      x[row - 2 * heads * width] = 0x7fc5;
      keys[row - width] = 0x7f80;
      q.put(x);
      k.put(keys);
      train.run(ctx, a);
      sync();
      auto public_lse = lse.get<float>();
      const auto last = offset + heads * n - 1;
      const auto inf = std::numeric_limits<float>::infinity();
      require(public_lse[last] == inf && public_lse[last - 1] == -inf &&
              std::isnan(public_lse[last - 2]) && std::isfinite(public_lse[last - 3]) &&
              public_lse[last - n] == inf, "exceptional LSE");
      grad.run(ctx, b);
      sync();
      auto after = lse.get<float>();
      require(std::memcmp(after.data(), public_lse.data(), lse.bytes) == 0, "LSE modified");
      // One infinite key makes every probability in its head NaN.
      auto dvalues = dv.get<Word>();
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t d = 0; d < width; ++d)
          require((dvalues[offset + (i * heads + heads - 2) * width + d] & 0x7fff) > 0x7f80,
                  "exceptional softmax gradient");
    }
    std::cout << "PASS S=" << n << " offset=" << offset << " scratch=" << scratch << std::endl;
  }
}

// Exact uniform probabilities with distinct values and upstream gradients
// per sample. A full cross-batch softmax would cancel both signs.
void batched(Device device, std::size_t batches, std::size_t length) {
  const auto n = batches * length, count = n * heads * width;
  const auto bytes = count * sizeof(Word);
  Buffer q(bytes), k(bytes), v(bytes), dy(bytes), out(bytes), dq(bytes), dk(bytes), dv(bytes);
  Buffer lse(n * heads * sizeof(float)), prefix((batches + 1) * sizeof(int));
  auto tensor = [&](Buffer &buf) { return Tensor(buf.data, {n, heads, width}, DataType::kBFloat16, device); };
  Tensor cu(prefix.data, {batches + 1}, DataType::kInt32, device);
  Tensor saved(lse.data, {heads, n}, DataType::kFloat32, device);
  Forward::Args a{tensor(q), tensor(k), tensor(v), cu, cu, tensor(out)};
  const std::int64_t s = length;
  Forward::Attrs fa{s, s};
  Backward::Attrs ba{s, s};
  Queue queue;
  Context ctx(device);
  ctx.stream = queue.value;
  const auto &registry = sdk::global_registry();
  require(!registry.can_prepare<Forward>(ctx, a, fa), "expanded inference domain");
  a.softmax_lse.emplace(saved);
  Backward::Args b{a.q, a.k, a.v, cu, cu, a.out, saved, tensor(dy), tensor(dq), tensor(dk), tensor(dv)};
  require(!registry.can_prepare<Forward>(ctx, a, {s + 1, s + 1}) &&
          !registry.can_prepare<Backward>(ctx, b, {s + 1, s + 1}), "unequal lengths accepted");
  Tensor strided(dy.data, {n, heads, width}, DataType::kBFloat16, device,
                 {std::int64_t(width), std::int64_t(n * width), 1});
  Backward::Args invalid{a.q, a.k, a.v, cu, cu, a.out, saved, strided, b.dq, b.dk, b.dv};
  require(!registry.can_prepare<Backward>(ctx, invalid, ba), "unsupported gradient layout");
  const Policy choice{"cambricon.cnnl.flash_attn_packed_backward.batched"};
  require(!registry.can_prepare<Forward>(ctx, a, fa) &&
          !registry.can_prepare<Backward>(ctx, b, ba), "expanded default domain");
  require(!registry.can_prepare<Backward>(ctx, b, {s + 1, s + 1}, choice) &&
          !registry.can_prepare<Backward>(ctx, invalid, ba, choice), "invalid batch accepted");
  auto g = registry.prepare<Backward>(ctx, b, ba, choice);
  require(g.provider_id() == choice.provider_id && !g.capture_safe(), "batched route missing");
  Buffer scratch(g.workspace_size_in_bytes());
  ctx.workspace = scratch.data;
  ctx.workspace_size_in_bytes = scratch.bytes;
  std::vector<int> offsets(batches + 1);
  for (std::size_t i = 0; i <= batches; ++i) offsets[i] = int(i * length);
  prefix.put(offsets);
  std::vector<Word> x(count), keys(count), values(count), grad(count), y(count), gx(count), gk(count);
  for (std::size_t i = 0; i < n; ++i) {
    const auto sign = (i / length) % 2 ? -1.f : 1.f;
    const auto alt = i % 2 ? -1.f : 1.f;
    for (std::size_t h = 0; h < heads; ++h) {
      const auto p = (i * heads + h) * width;
      values[p] = y[p] = bf16(sign);
      grad[p + 1] = bf16(sign);
      if (length % 2) continue;
      values[p + 1] = bf16(alt);
      if (h % 2) {
        x[p] = bf16(1.f);
        gk[p] = bf16(sign * alt / std::sqrt(float(width)));
      } else {
        keys[p] = bf16(alt);
        gx[p] = bf16(sign / std::sqrt(float(width)));
      }
    }
  }
  q.put(x);
  k.put(keys);
  v.put(values);
  dy.put(grad);
  check(cnrtQueueSync(queue.value));
  // Supply an independent forward result. Uniform scores give exact
  // means and a common FP32 log(length) in every saved row.
  std::vector<float> before(n * heads, std::log(float(length)));
  out.put(y);
  lse.put(before);
  auto missing = ctx;
  missing.workspace_size_in_bytes--;
  require(!g.run_if_supported(missing, b, ba), "short workspace accepted");
  missing = ctx;
  missing.stream = nullptr;
  require(!g.run_if_supported(missing, b, ba), "null stream accepted");
  g.run(ctx, b);
  check(cnrtQueueSync(queue.value));
  require(out.get<Word>() == y && dv.get<Word>() == grad, "changed output or dV mismatch");
  require(dq.get<Word>() == gx && dk.get<Word>() == gk, "batched score gradient mismatch");
  require(lse.get<float>() == before, "mutated saved LSE");
  std::cout << "PASS B=" << batches << " S=" << length << " " << g.provider_id()
            << " scratch=" << scratch.bytes << std::endl;
}
} // namespace

int main(int argc, char **argv) {
  use_isolated_card();
  Device device(Device::Type::kCambricon, 0);
  for (auto n : {3641, 4095, 4096, 4097}) exercise(device, n);
  if (argc == 1) return 0;
  require(argc == 2 && std::string(argv[1]) == "--batched-backward", "expected --batched-backward");
  batched(device, 2, 4096);
  batched(device, 2, 2049);
  batched(device, 4, 1024);
}
