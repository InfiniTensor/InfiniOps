#include "workload.h"

#include <cstdlib>
#include <iostream>
#include <string>

using namespace training;

// Test arguments specify the expected additions to the default route.
int main(int argc, char **argv) {
  require(argc == 2, "expected four deployment bits");
  const int mask = std::stoi(argv[1]);
  const auto &registry = sdk::global_registry();
  for (auto life : {sdk::Use::Retained, sdk::Use::Cached}) {
    const int base = life == sdk::Use::Retained ? 1 : 4;
    Batch batch(113, 2048, 4), other(113, 2048, 19), neighbor(114, 2048, 5);
    auto verify = [&](Batch &data, auto &f, auto &b) {
      Batch ref = data;
      ref.reference();
      f.call(ctx, data.forward());
      b.call(ctx, data.backward());
      data.check(ref, true);
    };
    auto f = registry.prepare_for<F>(ctx, batch.forward(), {}, life);
    auto b = registry.prepare_for<B>(ctx, batch.backward(), {}, life);
    const auto *forward = mask & base ? "example.train.fused_sum" : "example.train.sum";
    const auto *backward = mask & (base * 2) ? "example.train.row_grad" : "example.train.grad";
    require(f.provider_id() == forward && b.provider_id() == backward, "unexpected pair");
    verify(batch, f, b);

    // Rebinding a new allocation with the same metadata must use the original plan.
#if defined(_WIN32)
    _putenv_s("INFINIOPS_TUNING_PROFILE", "off");
#else
    setenv("INFINIOPS_TUNING_PROFILE", "off", 1);
#endif
    verify(other, f, b);
    require(registry.prepare_for<F>(ctx, other.forward(), {}, life).provider_id() == forward &&
            registry.prepare_for<B>(ctx, other.backward(), {}, life).provider_id() == backward,
            "selector hot-swapped");
    for (bool grad : {false, true}) {
      bool rejected = false;
      try {
        if (grad) b.call(ctx, neighbor.backward());
        else f.call(ctx, neighbor.forward());
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      require(rejected, "old plan accepted a changed shape");
    }
    auto nf = registry.prepare_for<F>(ctx, neighbor.forward(), {}, life);
    auto nb = registry.prepare_for<B>(ctx, neighbor.backward(), {}, life);
    require(nf.provider_id() == "example.train.sum" && nb.provider_id() == "example.train.grad",
            "neighbor matched");
    verify(neighbor, nf, nb);
    require(registry.prepare_for<F>(ctx, batch.forward(), {1e-4f, 0}, life).provider_id() ==
                "example.train.sum" &&
            registry.prepare_for<B>(ctx, batch.backward(), {1e-4f, 0}, life).provider_id() ==
                "example.train.grad", "changed attribute matched");

    // Force the opposite provider under exactly the same request.
    const Policy fp{mask & base ? "example.train.sum" : "example.train.fused_sum"};
    const Policy bp{mask & (base * 2) ? "example.train.grad" : "example.train.row_grad"};
    auto pf = registry.prepare_for<F>(ctx, batch.forward(), {}, life, fp);
    auto pb = registry.prepare_for<B>(ctx, batch.backward(), {}, life, bp);
    require(pf.provider_id() == fp.provider_id && pb.provider_id() == bp.provider_id,
            "automatic choice overrode an explicit ID");
    Batch pinned(113, 2048, 11);
    verify(pinned, pf, pb);
    std::cout << (base == 1 ? "Retained " : "Cached ") << forward << " " << backward
              << " explicit=" << pf.provider_id() << "," << pb.provider_id() << " PASS\n";
  }
}
