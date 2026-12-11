"""Expand the public multiplication sample into an independent scale fixture."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures/new_operator"
GROUP_SIZE = 40
PROVIDER_BODY = """
#include <infini/ops/provider_sdk.h>

namespace {
using namespace infini::ops;
template<class Spec>
class Multiply final : public sdk::Kernel<Spec> {
public:
  void execute(const Context &, const typename Spec::Args &args,
               const typename Spec::Attrs &) override {
    const auto *left = static_cast<const float *>(args.input.data());
    const auto *right = static_cast<const float *>(args.other.data());
    auto output = args.out;
    auto *values = static_cast<float *>(output.data());
    for (std::size_t i = 0; i < output.numel(); ++i)
      values[detail::strided_offset(output, i)] =
          left[detail::broadcast_offset(args.input, output, i)] *
          right[detail::broadcast_offset(args.other, output, i)];
  }
};
template<class Spec>
void register_multiply(sdk::Registry &registry, const char *id) {
  registry.add(sdk::Provider<Spec>{
      id, Spec::hash,
      [](const Context &, const typename Spec::Args &, const typename Spec::Attrs &) {
        return Support::Yes();
      },
      [](const Context &, const typename Spec::Args &, const typename Spec::Attrs &) {
        return std::make_unique<Multiply<Spec>>();
      }});
}
} // namespace

namespace {
void register_group(sdk::Registry &registry) {
"""


def generate(output: Path, count: int) -> None:
    output.mkdir(parents=True, exist_ok=False)
    for directory in ("contracts", "providers", "suites"):
        (output / directory).mkdir()
    template = json.loads((FIXTURES / "mul.json").read_text(encoding="utf-8"))
    suite = json.loads((FIXTURES / "mul_suite.json").read_text(encoding="utf-8"))
    for start in range(0, count, GROUP_SIZE):
        headers, entries = [], []
        for index in range(start, min(start + GROUP_SIZE, count)):
            name = f"op_{index:04d}"
            cpp_name = f"ScaleOp{index:04d}"
            contract = dict(template, id=f"scale.{name}", cpp_name=cpp_name, functional_name=name)
            cases = dict(suite, contract=f"{contract['id']}@{contract['version']}:{contract['overload']}")
            for directory, data in (("contracts", contract), ("suites", cases)):
                (output / directory / f"{name}.json").write_text(
                    json.dumps(data) + "\n", encoding="utf-8")
            headers.append(f"#include <infini/ops/contracts/{name}.h>\n")
            entries.append(f'  register_multiply<contracts::{cpp_name}>(registry, "scale.cpu.{name}");\n')
        (output / "providers" / f"group_{start:04d}.cc").write_text(
            "".join(headers) + PROVIDER_BODY + "".join(entries) + "}\n}\n"
            + f"INFINIOPS_REGISTER_PROVIDER_SET(scale_group_{start:04d}, register_group)\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=2000)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    generate(args.output, args.count)
