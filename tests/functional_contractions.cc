#include <infini/ops/rules/functional_contractions.h>

#include <limits>
#include <stdexcept>

using namespace infini::ops;
using namespace infini::ops::rules::functional_metadata;

static void check(bool value, const char *message) {
  if (!value) throw std::runtime_error(message);
}

// No tensor owns storage. Metadata validation must never read device contents.
static Tensor tensor(Sizes sizes, DataType dt = DataType::kFloat32) {
  return Tensor(nullptr, sizes, dt, Device(Device::Type::kCpu));
}

int main() {
  const auto scalar = tensor({}), x = tensor({2, 3}), y = tensor({3, 5}), output = tensor({2, 5});
  const auto lhs = tensor({7, 2, 3}), rhs = tensor({7, 3, 5});
  check(matrix_product(lhs, rhs, output, true, 3, 3), "batch reduction");
  check(matrix_product(lhs, rhs, tensor({7, 2, 5}), false, 3, 3), "batch preservation");
  check(!matrix_product(lhs, tensor({1, 3, 5}), output, true, 3, 3), "unequal batch");
  check(!matrix_product(x, y, output, false, 3, 3), "unexpected rank");
  check(!matrix_product(x, x, output, false, 2, 2), "incompatible contraction");
  check(matrix_product(x, tensor({3}), tensor({2}), false, 2, 1), "matrix vector");
  check(matrix_product(tensor({2}), tensor({3}), x, false, 1, 1), "outer");
  check(bilinear(x, output, tensor({4, 3, 5}), tensor({4}), tensor({2, 4})), "bilinear");
  check(!bilinear(x, output, tensor({4, 3, 5}), tensor({1}), tensor({2, 4})), "bias size");
  check(!bilinear(x, tensor({1, 5}), tensor({4, 3, 5}), {}, tensor({2, 4})), "bias batch");
  check(linear_combination(lhs, tensor({5, 7}), tensor({5, 2, 3})), "coefficient count");
  check(!linear_combination(lhs, tensor({7, 5}), lhs), "coefficient inner extent");
  check(distances(x, tensor({4, 5, 3}), tensor({4, 2, 5})), "distance batch broadcast");
  check(distances(x, tensor({4, 5, 3}), tensor({4, 2, 3}), true), "unreduced gradient");
  check(!distances(lhs, tensor({4, 5, 3}), tensor({4, 2, 5})), "incompatible batch");
  check(!distances(x, y, output), "incompatible features");
  check(pdist(tensor({6, 2}), tensor({15})), "triangular count");
  check(pdist(tensor({1, 3}), tensor({0})), "empty triangle");
  check(!pdist(tensor({7, 3}), tensor({20})), "wrong count");
  check(vector_reduction(x, tensor({1, 3}), tensor({2}), -1, false), "broadcast vector");
  check(vector_reduction(x, tensor({2, 1}), tensor({1, 3}), 0, true), "kept axis");
  check(!vector_reduction(x, y, tensor({2}), -1, false), "no broadcast");
  check(!vector_reduction(x, x, tensor({2}), -3, false), "axis out of range");
  check(kron(x, tensor({5}), tensor({2, 15})), "padded tensor product");
  check(!kron(x, tensor({5}), tensor({10, 3})), "wrong padded side");
  const auto large = static_cast<std::size_t>(1) << (sizeof(std::size_t) * 4 + 1);
  check(!kron(tensor({large}), tensor({large}), tensor({0})), "overflowing product");
  check(!pdist(tensor({large, 1}), tensor({0})), "overflowing triangle");
  check(inner(x, tensor({5, 3}), output), "inner free labels");
  check(inner(scalar, x, x), "scalar product");
  check(!inner(x, output, output), "inner axis mismatch");
  check(contract_axes(lhs, y, tensor({7, 2, 5}), {-1}, {0}), "negative contraction axis");
  check(contract_axes(x, tensor({1, 5}), output, {1}, {0}), "singleton contracted axis");
  check(contract_axes(lhs, lhs, scalar, {2, 0, 1}, {-1, 0, -2}), "permuted full contraction");
  check(!contract_axes(x, x, scalar, {1, -1}, {1, 0}), "duplicate axes");
  check(!contract_axes(x, y, output, {1}, {}), "different axis counts");
  check(!contract_axes(x, y, output, {std::numeric_limits<std::int64_t>::min()}, {0}), "axis underflow");
  check(trilinear(x, tensor({4, 3, 5}), output, tensor({2, 4}),
                  {1, 3}, {0}, {1, 2}, {2, 3}, 1), "trilinear expansion");
  check(!trilinear(x, tensor({4, 3, 5}), output, tensor({2, 4}),
                   {1, 1}, {0}, {1, 2}, {2, 3}, 1), "repeated expansion");

  const auto implicit = std::nullopt;
  check(einsum({x, y}, " i j, j k -> i k ", Axes{0, 1}, output), "explicit equation");
  check(einsum({tensor({3, 3})}, "ii", implicit, scalar), "trace");
  check(einsum({tensor({3, 3})}, "ii->i", Axes{0}, tensor({3})), "diagonal");
  check(einsum({scalar, x}, ",ij->ij", implicit, x), "empty scalar term");
  check(einsum({lhs, tensor({1, 3, 4})}, "...ij,...jk", implicit, tensor({7, 2, 4})),
        "implicit ellipsis");
  check(einsum({lhs, y}, "...ij,...jk->ki...", implicit, tensor({5, 2, 7})),
        "right-aligned ellipsis");
  check(einsum({lhs, y}, "...ij,...jk->ik", implicit, output), "reduce ellipsis");
  check(einsum({x, tensor({1, 5})}, "ij,jk->ik", implicit, output), "broadcast labels");
  check(einsum({x}, "zB", implicit, tensor({3, 2})), "alphabetic ordering");
  for (const auto *bad : {"ii", "...i...", "ij->ii", "ij->k", "ij->i->j", "ij,", "i.", "i1", "i"})
    check(!einsum({x}, bad, implicit, scalar), "invalid equation");
  check(!einsum({x, y}, "ij,jk->ik", Axes{0, 0}, output), "reused path operand");
  check(!einsum({x, y}, "ij,jk->ik", Axes{0, 2}, output), "path outside operand list");
  check(!einsum({x, y}, "ij,jk->ik", Axes{}, output), "missing path step");
  check(!einsum({x, y}, "ij,jk->ik", implicit, tensor({5, 2})), "transposed destination");
  check(!einsum({x, y}, "ij,ij->ij", implicit, x), "unequal named sizes");
}
