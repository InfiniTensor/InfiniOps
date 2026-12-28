"""Emit C++ metadata checks against independent Torch CPU shape observations."""

from collections import Counter
from pathlib import Path
import random
import sys

import torch


def generate(path):
    torch.set_num_threads(1)
    torch.manual_seed(7362)
    rnd = random.Random(26)
    tests = []
    stat = Counter()

    def shape(t):
        return "t({" + ",".join(map(str, t.shape if isinstance(t, torch.Tensor) else t)) + "})"

    def check(op, *args):
        def value(arg):
            if isinstance(arg, torch.Tensor):
                return shape(arg)
            if isinstance(arg, (list, tuple)):
                return "{" + ",".join(map(value, arg)) + "}"
            if isinstance(arg, bool):
                return str(arg).lower()
            if arg is None:
                return "std::nullopt"
            return str(arg)

        cond = f"{op}(" + ",".join(map(value, args)) + ")"
        tests.append(f"if (!{cond})bad(__LINE__);")
        stat[op] = stat.get(op, 0) + 1

    for _ in range(20):
        m, n, k = rnd.choices(range(1, 11), k=3)
        x = torch.randn(m, n)
        y = torch.randn(n, k)
        for mode in ("reduced", "r", "complete"):
            check("decomposition", x, *torch.linalg.qr(x, mode=mode), f'"{mode}"')
        for full in [True, False]:
            check("decomposition", x, *torch.linalg.svd(x, full_matrices=full), full)
        z = torch.randn(m)
        for driver in ("gels", "gelsy", "gelss", "gelsd"):
            check("least_squares", x, z, *torch.linalg.lstsq(x, z, driver=driver), f'std::string("{driver}")')
        a = torch.randn(k, m, m)
        b = torch.randn(k, m)
        check("solve", a, b, torch.linalg.solve(a, b), True, True)
        check("solve", a, x, torch.linalg.solve_triangular(a, x, upper=True), True, False)
        check("matrix_tolerance", x, torch.linalg.pinv(x, atol=z), z, None, True)
        check("matrix_tolerance", x, torch.linalg.matrix_rank(x, atol=z[0]), z[0], None, False)
        for dim in (0, 1, -1):
            check("parts", x, x.chunk(k, dim), dim, "Partition::Chunk", k)
            check("parts", x, x.split(k, dim), dim, "Partition::Split", k)
            check("parts", x, x.tensor_split(k, dim), dim, "Partition::Sections", k)
            borders = [0, k, -1, n + 1]
            check("parts", x, x.tensor_split(borders, dim), dim, "Partition::Indices", borders)
            for keep in (True, False):
                q = torch.tensor([0.1, 0.6, 0.8])
                check("quantiles", x, torch.quantile(x, q, dim=dim, keepdim=keep), dim, keep, "&quantile")
            for count in (1, 2, k):
                check("difference", x, x.diff(n=count, dim=dim), dim, count, None, None)
            check("unfold", x, x.unfold(dim, 1, k), dim, 1, k)
            check("move_dims", x, x.movedim(dim, -1), [dim], [-1])
            check(
                "spectrum",
                x,
                torch.view_as_real(torch.fft.rfft(x, dim=dim)),
                f"Axes{{{dim}}}",
                None,
                False,
                True,
                True,
                False,
                None,
            )
            check(
                "spectrum",
                x,
                torch.view_as_real(torch.fft.fft(x, dim=dim, n=k)),
                f"Axes{{{dim}}}",
                f"Axes{{{k}}}",
                False,
                True,
                False,
                False,
                None,
            )
        for off in [0, -k, k]:
            check("diagonal", x, x.diagonal(off, 0, 1), off, 0, 1, False, False, False)
            check("diagonal", x, torch.diag_embed(x, off, 0, -1), off, 0, -1, False, True, False)
            check("diagonal", x, torch.diagflat(x, off), off, 0, 1, True, False, False)
            for upper in (True, False):
                f = torch.triu_indices if upper else torch.tril_indices
                check("triangle", f(m, n, off), m, n, off, upper)
        for replace in (True, False):
            check("combinations", z, torch.combinations(z, r=2, with_replacement=replace), 2, replace)
        check("joined", [x, y], torch.block_diag(x, y), "Join::block_diag")
        check("joined", [z, z], torch.column_stack([z, z]), "Join::column_stack")
        check("joined", [x, x], torch.dstack([x, x]), "Join::dstack")
        check("joined", [x, x], torch.hstack([x, x]), "Join::hstack")
        check("joined", [x, x], torch.vstack([x, x]), "Join::vstack")
        check("joined", [z, z], torch.cartesian_prod(z, z), "Join::cartesian_prod")
        check("tile", x, torch.tile(x, (k,)), [k], False, True)
        check("tile", x, x.repeat(k, 1), [k, 1], False, False)
        for xy in ("ij", "xy"):
            check("meshgrid", [z, z[:1]], torch.meshgrid(z, z[:1], indexing=xy), f'"{xy}"')
        inp = torch.randn(1, k, m, n)
        key = torch.randn(1, k, k, n)
        value = torch.randn(1, k, k, m)
        check(
            "attention",
            inp,
            key,
            value,
            torch.nn.functional.scaled_dot_product_attention(inp, key, value),
            False,
            "nullptr",
        )
        check(
            "spectrum", x, torch.view_as_real(torch.fft.rfftn(x)), None, None, False, True, True, False, None
        )
    prefix = """
#include <infini/ops/rules/functional_indexing.h>
#include <infini/ops/rules/functional_layout.h>
#include <infini/ops/rules/functional_matrix.h>
#include <infini/ops/rules/functional_sequences.h>
#include <infini/ops/rules/functional_spectral.h>
#include <infini/ops/rules/functional_statistics.h>
#include <iostream>
using namespace infini::ops;
using namespace infini::ops::rules::functional_metadata;
Tensor t(Sizes s) { return Tensor(nullptr,s,DataType::kFloat32,Device(Device::Type::kCpu)); }
int main() {
 auto quantile=t({3});
 int failures = 0;
 auto bad=[&](int line){ ++failures; std::cerr << "shape mismatch at line " << line << std::endl; };
"""
    path.write_text(prefix + "\n".join(tests) + "\nreturn failures != 0;\n}\n")
    print(torch.__version__, len(tests), dict(stat))


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
