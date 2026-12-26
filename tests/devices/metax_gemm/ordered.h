#pragma once

// Exercise the domain provider selected when reduced precision is allowed.
// An ordered FP32 sum loses the unit between cancelling terms. A tree
// that adds the opposite large terms first can incorrectly retain it.
void check_ordered(const sdk::Registry &registry, const Context &ctx) {
  const Policy strided{"metax_maca.metax.linear_algebra.gemm.strided"};
  for (const auto use : {sdk::Use::Immediate, sdk::Use::Retained, sdk::Use::Cached}) {
    for (const bool column : {false, true}) {
      for (const std::size_t k : {127, 128, 136, 2559, 2560, 2568}) {
        const std::size_t m = k == 2560 ? (column ? 433 : 316) : (column ? 17 : 9);
        Matrix a(m, k, false, 8), b(k, 8, column, 8), y(m, 8, false, 3);
        a.fill(17);
        b.fill(53);
        for (std::size_t p = 0; p < k; ++p) {
          a.at(0, p) = encode(p == 0 ? 0x1p25f : p == 1 ? 1.f : p == 8 ? -0x1p25f : 0.f);
          a.at(1, p) = encode(p == 0 ? 1.f : p == k - 1 ? 0x1p-8f : 0.f);
          b.at(p, 0) = encode(1.f);
        }
        for (auto *v : {&a, &b, &y}) v->data.upload();
        Gemm::Attrs attrs;
        attrs.trans_a = column;
        attrs.trans_b = column;
        attrs.alpha = -1.25f;
        attrs.allow_reduced_precision_reduction = true;
        const Gemm::Args args{a.view(ctx.device, column), b.view(ctx.device, column), y.view(ctx.device)};
        require(!registry.can_prepare<Gemm>(ctx, args, attrs, blas), "unexpected BLAS eligibility");
        require(bool(registry.can_prepare<Gemm>(ctx, args, attrs, parallel)) == (k == 2560),
                "parallel GEMM widened its support");
        auto plan = registry.prepare_for<Gemm>(ctx, args, attrs, use);
        require(plan.provider_id() == strided.provider_id && !plan.workspace_size_in_bytes(),
                "ordered projection provider");
        const Tensor alias(static_cast<Bits *>(a.data.device.get()) + 9, {m, 8}, bf16, ctx.device);
        require(!plan.run_if_supported(ctx, {args.a, args.b, alias}, attrs), "partial alias accepted");
        plan.call(ctx, args);
        check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
        for (std::size_t i = 0; i < m; ++i)
          for (int j = 0; j < 8; ++j) {
            float sum = 0;
            for (std::size_t p = 0; p < k; ++p)
              sum += decode(a.at(i, p)) * decode(b.at(p, j));
            y.at(i, j) = encode(sum * *attrs.alpha);
          }
        a.data.verify();
        b.data.verify();
        y.data.verify();
      }
    }
  }
}
