#pragma once

// Compare with the existing dense mcBLAS plan on exactly the same values.
void check_vision_pv(const sdk::Registry &registry, Context ctx, bool dv = false) {
  mcDeviceProp_t props{};
  int version = 0;
  check(mcRuntimeGetVersion(&version));
  check(mcGetDeviceProperties(&props, ctx.device.index()));
  if (version != 3050 || std::string(props.name) != "MetaX C500") return;
  constexpr std::size_t h = 16, t = 4096, w = 72, n = h * t * w;
  constexpr auto f32 = DataType::kFloat32;
  const auto d = ctx.device;
  const auto allocate = [](std::size_t count) {
    void *p{};
    check(mcMalloc(&p, count * sizeof(float)));
    return std::unique_ptr<float, decltype(&mcFree)>(static_cast<float *>(p), mcFree);
  };
  auto p = allocate(h * t * t + 2), v = allocate(n + 2), dense = allocate(n + 2);
  auto y = allocate(n + 2), ref = allocate(n + 2), scratch = allocate(n + h * w + 2);
  Gemm::Attrs attrs;
  attrs.full_fp32 = true;
  const auto args = [&](int offset, bool packed) {
    return Gemm::Args{
        dv ? Tensor(p.get() + offset, {h, t, t}, f32, d, {t * t, 1, t})
           : Tensor(p.get() + offset, {h, t, t}, f32, d),
        packed ? Tensor(dense.get() + offset, {h, t, w}, f32, d)
               : Tensor(v.get() + offset, {h, t, w}, f32, d, {w, h * w, 1}),
        Tensor((packed ? ref : y).get() + offset, {h, t, w}, f32, d)};
  };
  const auto first = args(0, false);
  auto plan = registry.prepare<Gemm>(ctx, first, attrs);
  auto baseline = registry.prepare<Gemm>(ctx, args(0, true), attrs);
  require(plan.provider_id() == blas.provider_id &&
          plan.workspace_size_in_bytes() == n * sizeof(float) + (dv ? h * w * sizeof(int) : 0) &&
          !baseline.workspace_size_in_bytes(), "vision PV plan");
  auto other = attrs;
  other.full_fp32 = false;
  require(!registry.can_prepare<Gemm>(ctx, first, other, blas), "TF32 PV accepted");
  other = attrs;
  other.alpha = -1.f;
  require(!registry.can_prepare<Gemm>(ctx, first, other, blas), "scaled PV accepted");
  const Tensor overlap(v.get(), {h, t, w}, f32, d, {w - 1, h * w, 1});
  require(!registry.can_prepare<Gemm>(ctx, {first.a, overlap, first.y}, attrs, blas),
          "overlapping PV heads");
  ctx.workspace = scratch.get();
  ctx.workspace_size_in_bytes = plan.workspace_size_in_bytes() - 1;
  require(!plan.run_if_supported(ctx, first, attrs), "short PV workspace");
  ++ctx.workspace_size_in_bytes;
  for (auto *ptr : {v.get(), p.get() + 1}) {
    const Tensor alias(ptr, {h, t, w}, f32, d);
    require(!plan.run_if_supported(ctx, {first.a, first.b, alias}, attrs), "PV output overlap");
  }
  for (auto *ptr : {p.get(), v.get(), y.get()}) {
    auto bad = ctx;
    bad.workspace = ptr;
    bool rejected = false;
    try { plan.run(bad, first); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "PV scratch overlap");
  }

  Stream second;
  const auto original = ctx.stream;
  std::vector<float> plane(t * t), got(plane.size()), values(n + 2), packed(n + 2);
  const auto bytes = plane.size() * sizeof(float);
  unsigned seed = 143;
  const auto next = [&] {
    seed = seed * 1664525u + 1013904223u;
    return float(int(seed >> 8) - (1 << 23)) * 0x1p-23f;
  };
  for (int trial : {0, 1, 2}) {
    const int offset = trial == 1;
    ctx.stream = trial == 0 ? original : trial == 1 ? second.value : nullptr;
    for (auto &x : plane) x = next();
    for (auto &x : values) x = next();
    if (trial == 2) {
      plane[0] = 0x1p100f;
      plane[1] = -plane[0];
      plane[2] = 1.f;
      values[0] = values[h * w] = values[2 * h * w] = 1.f;
      values[1] = std::numeric_limits<float>::infinity();
      values[2] = -values[1];
      values[3] = std::numeric_limits<float>::quiet_NaN();
      values[4] = -0.f;
      values[5] = std::numeric_limits<float>::denorm_min();
      plane[t] = std::numeric_limits<float>::max();
      plane[t + 1] = plane[t];
      values[6] = values[h * w + 6] = 1.f;
      const std::uint32_t payload = 0x7fc01234;
      std::memcpy(&plane[2 * t], &payload, sizeof(payload));
      const std::uint32_t signaling = 0xff812345;
      std::memcpy(&plane[4 * t], &signaling, sizeof(signaling));
      for (int k : {1, 31, 32, 503, 4095}) {
        const std::uint32_t a = 0x7fc04321u + k, b = 0xffc00123u + k;
        std::memcpy(&plane[dv ? k * t + 3 : 3 * t + k], &a, sizeof(a));
        std::memcpy(&values[k * h * w + 8], &b, sizeof(b));
      }
    }
    for (std::size_t head = 0; head < h; ++head) {
      plane[7] = float(head);
      check(mcMemcpy(p.get() + offset + head * t * t, plane.data(), bytes, mcMemcpyHostToDevice));
      for (std::size_t i = 0; i < t; ++i)
        for (std::size_t j = 0; j < w; ++j)
          packed[offset + (head * t + i) * w + j] = values[offset + (i * h + head) * w + j];
    }
    const auto span = values.size() * sizeof(float);
    check(mcMemcpy(v.get(), values.data(), span, mcMemcpyHostToDevice));
    check(mcMemcpy(dense.get(), packed.data(), span, mcMemcpyHostToDevice));
    check(mcMemset(y.get(), 0x55, span));
    check(mcMemset(ref.get(), 0x55, span));
    check(mcDeviceSynchronize());
    baseline.call(ctx, args(offset, true));
    plan.call(ctx, args(offset, false));
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    for (std::size_t head = 0; head < h; ++head) {
      plane[7] = float(head);
      check(mcMemcpy(got.data(), p.get() + offset + head * t * t, bytes, mcMemcpyDeviceToHost));
      require(!std::memcmp(got.data(), plane.data(), bytes), "PV changed probabilities");
    }
    check(mcMemcpy(got.data(), v.get(), span, mcMemcpyDeviceToHost));
    require(!std::memcmp(got.data(), values.data(), span), "PV changed values");
    check(mcMemcpy(got.data(), y.get(), span, mcMemcpyDeviceToHost));
    check(mcMemcpy(packed.data(), ref.get(), span, mcMemcpyDeviceToHost));
    unsigned errors = 0;
    for (std::size_t i = 0; i < n + 2; ++i) {
      if (!std::memcmp(&got[i], &packed[i], sizeof(float))) continue;
      std::uint32_t actual, expected;
      std::memcpy(&actual, &got[i], sizeof(float));
      std::memcpy(&expected, &packed[i], sizeof(float));
      if (++errors <= 8)
        std::cout << "PV mismatch i=" << i << std::hex << " got=" << actual
                  << " expected=" << expected << std::dec << std::endl;
    }
    require(!errors, "PV output bits or guards");
    std::cout << (dv ? "PASS vision dV trial=" : "PASS vision PV trial=") << trial << " offset=" << offset << std::endl;
  }
}
