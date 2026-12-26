// Explicit CNNL coverage of all optional vector combinations, with a
// second run over special rows. The registered automatic domain is narrower.
#include "fixture.h"

namespace {
using namespace ln_test;

void affine(std::size_t w, int mask) {
  constexpr std::size_t rows = 7;
  Data d(rows, w);
  auto a = d.forward(0);
  if (!(mask & 1)) a.weight.reset();
  if (!(mask & 2)) a.bias.reset();
  Queue q;
  auto c = context(q);
  auto f = sdk::global_registry().prepare<F>(c, a, {0.75}, cnnl);
  Buffer work(f.workspace_size_in_bytes());
  workspace(c, work);
  std::vector<Word> x(d.n + 2, 0), scale(w + 2, rounded(2)), bias(w + 2, rounded(1));
  std::vector<Word> y(d.n + 2, 0x5555);
  std::vector<float> m(rows + 2, -72), inv(m);
  d.y.put(y);
  d.mean.put(m);
  d.inv.put(inv);
  for (std::size_t i = 0; i < rows; ++i) {
    m[i] = int(i) - 2;
    inv[i] = 1.f;
    for (std::size_t j = 0; j < w; ++j) {
      const auto delta = j % 2 ? 0.5f : -0.5f;
      x[i * w + j] = rounded(m[i] + delta);
      y[i * w + j] = rounded(delta * (a.weight ? 2 : 1) + (a.bias ? 1 : 0));
    }
  }
  d.weight.put(scale);
  d.bias.put(bias);
  auto submit = [&] {
    d.x.put(x);
    f.run(c, a);
    check(cnrtQueueSync(q.value));
    require(d.x.get<Word>() == x && d.weight.get<Word>() == scale && d.bias.get<Word>() == bias,
            "modified read-only binding");
  };
  submit();
  require(d.mean.get<float>() == m && d.inv.get<float>() == inv, "optional stats");
  require(d.y.get<Word>() == y, "optional affine");
  std::cout << "AFFINE width=" << w << " mask=" << mask << " PASS" << std::endl;

  x[0] = 0x7fc1;
  x[w] = 0x7f80;
  x[2 * w] = 0xff80;
  x[3 * w] = 0x8000;
  x[4 * w] = 1;
  submit();
  const auto actual = d.y.get<Word>();
  const auto mean = d.mean.get<float>(), rstd = d.inv.get<float>();
  require(std::isnan(mean[0]) && std::isinf(mean[1]) && mean[1] > 0 &&
          std::isinf(mean[2]) && mean[2] < 0, "mean classification");
  for (std::size_t i = 0; i < rows; ++i) {
    require(i < 3 ? std::isnan(rstd[i]) : std::isfinite(rstd[i]), "rstd classification");
    for (std::size_t j = 0; j < w; ++j) {
      const auto v = decode(actual[i * w + j]);
      require(i < 3 ? std::isnan(v) : std::isfinite(v), "output classification");
      if (i > 4) require(actual[i * w + j] == y[i * w + j], "unrelated row changed");
    }
  }
  std::cout << "SPECIAL width=" << w << " mask=" << mask << " PASS" << std::endl;
}
} // namespace

int main() {
  ln_test::identify();
  for (auto width : {1024, 1152, 4096, 4})
    for (int mask : {3, 0, 1, 2}) affine(width, mask);
}
