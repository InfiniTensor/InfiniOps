#pragma once

// Gemma vision fc2. Select three independent K positions per row, including
// the last element of the partial tile. Use odd weights and coefficients
// (2, -2, 1) for exactly representable, nonzero integer results. Exact
// cancellation can leave a small nonzero residual on C500 matrix hardware.
void check_vision_down(const sdk::Registry &registry, Context ctx, std::size_t m,
                       bool transpose_weight) {
  constexpr std::size_t n = 1152, k = 4304;
  const auto d = ctx.device;
  Matrix x(m, k, false, 8), w(k, n, true, 8), y(m, n, false, 8);
  const auto bind = [&] {
    return Gemm::Args{x.view(d), w.view(d, transpose_weight), y.view(d)};
  };
  Gemm::Attrs attrs;
  if (transpose_weight) attrs.trans_b = 1;
  auto plan = registry.prepare<Gemm>(ctx, bind(), attrs);
  require(plan.provider_id() == blas.provider_id && !plan.workspace_size_in_bytes(),
          "expected workspace-free vision down projection");
  Stream other;
  const auto original = ctx.stream;
  for (int pass = 0; pass < 3; ++pass) {
    ctx.stream = pass == 0 ? original : pass == 1 ? other.value : nullptr;
    x.offset = w.offset = y.offset = pass == 1 ? 9 : 8;
    const auto args = bind();
    const auto alias = [&](Matrix &input, std::size_t delta) {
      auto *p = static_cast<Bits *>(input.data.device.get()) + input.offset + delta;
      return Gemm::Args{args.a, args.b, Tensor(p, {m, n}, bf16, d)};
    };
    require(!registry.can_prepare<Gemm>(ctx, alias(x, 0), attrs) &&
            !plan.run_if_supported(ctx, alias(w, 1), attrs), "vision down output alias");
    auto changed = attrs;
    changed.alpha = -1.f;
    require(!plan.run_if_supported(ctx, args, changed), "vision down alpha changed");

    for (auto *matrix : {&x, &w, &y})
      std::fill(matrix->data.host.begin(), matrix->data.host.end(), Bits{0x4321});
    std::fill_n(x.data.host.begin() + x.offset, m * k, Bits{0});
    const auto weight = [pass](std::size_t j, std::size_t p) {
      return 1 + 2 * int((j * 17 + p * 13 + pass * 5 + (j ^ p) % 29) % 31);
    };
    for (std::size_t j = 0; j < n; ++j)
      for (std::size_t p = 0; p < k; ++p)
        w.at(p, j) = encode(float(weight(j, p)));
    y.data.upload();
    for (std::size_t i = 0; i < m; ++i) {
      const auto p = (i * 157 + pass) % (k - 2);
      x.at(i, p) = i == 0 ? 0x7f80 : i == 1 ? 0xff80 : i == 2 ? 0x7fc2 : encode(2.f);
      x.at(i, k - 2) = encode(-2.f);
      x.at(i, k - 1) = encode(1.f);
      for (std::size_t j = 0; j < n; ++j)
        y.at(i, j) = i < 3 ? x.at(i, p) :
            encode(float(2 * (weight(j, p) - weight(j, k - 2)) + weight(j, k - 1)));
    }
    x.data.upload();
    w.data.upload();
    plan.call(ctx, args);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    x.data.verify();
    w.data.verify();
    y.data.verify(true);
    std::cout << "PASS vision down m=" << m << " trans_b=" << transpose_weight
              << " offset=" << x.offset << " pass=" << pass << std::endl;
  }

  if (m != 4096) return;
  // The exact integers above cannot detect a change of reduction order.
  // Compare a dense, mixed-sign projection to the original single TN call.
  unsigned seed = 143;
  for (auto *matrix : {&x, &w}) {
    for (std::size_t i = 0; i < matrix->rows * matrix->cols; ++i) {
      seed = 1664525u * seed + 1013904223u;
      matrix->data.host[matrix->offset + i] = Bits(0x3c00 | ((seed >> 16) & 0x83ff));
    }
    matrix->data.upload();
  }
  std::fill(y.data.host.begin(), y.data.host.end(), Bits{0x4321});
  y.data.upload();
  Matrix reference(m, n, false, y.offset);
  reference.data.upload();
  mcblasHandle_t handle{};
  require(mcblasCreate(&handle) == MCBLAS_STATUS_SUCCESS, "create vision reference handle");
  std::unique_ptr<std::remove_pointer_t<mcblasHandle_t>, decltype(&mcblasDestroy)>
      owner(handle, mcblasDestroy);
  ctx.stream = original;
  const auto stream = static_cast<mcStream_t>(ctx.stream);
  require(mcblasSetStream(handle, stream) == MCBLAS_STATUS_SUCCESS, "vision reference stream");
  const auto args = bind();
  const float one = 1.f, zero = 0.f;
  auto *expected = static_cast<Bits *>(reference.data.device.get()) + reference.offset;
  require(mcblasGemmStridedBatchedEx(
              handle, MCBLAS_OP_T, MCBLAS_OP_N, n, m, k, &one,
              args.b.data(), MACA_R_16BF, k, 0, args.a.data(), MACA_R_16BF, k, 0,
              &zero, expected, MACA_R_16BF, n, 0, 1, MCBLAS_COMPUTE_32F,
              MCBLAS_GEMM_DEFAULT) == MCBLAS_STATUS_SUCCESS, "vision reference GEMM");
  plan.call(ctx, args);
  check(mcStreamSynchronize(stream));
  check(mcMemcpy(y.data.host.data() + y.offset, expected, m * n * sizeof(Bits),
                 mcMemcpyDeviceToHost));
  std::vector<Bits> got(y.data.host.size());
  check(mcMemcpy(got.data(), y.data.device.get(), got.size() * sizeof(Bits),
                 mcMemcpyDeviceToHost));
  require(got == y.data.host, "vision down changed dense BF16 results or guards");
  x.data.verify();
  w.data.verify();
  std::cout << "PASS vision down dense BF16 bit comparison" << std::endl;
}
