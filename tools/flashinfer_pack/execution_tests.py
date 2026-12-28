"""Emit a standalone SDK test of rejection after preparation on live host data."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate_contracts import read_contract
from generate_suites import emit_tensor_cases

CHECK = r"""
#include <iostream>
#include <session.h>
using namespace infini::ops;

template <class Contract, class F>
void check_live_indices(const sdk::Registry &registry, testing::Session &session,
                        const testing::RunnerOptions &options, const typename Contract::Args &args,
                        const typename Contract::Attrs &attrs, F public_call, bool) {
  const auto ctx = session.context();
  if (!ctx.stream || !Contract::validate(ctx, args, attrs, false))
    throw std::logic_error("expected a metadata-valid case on an explicit stream");
  const auto support = Contract::validate(ctx, args, attrs, true);
  if (support)
    throw std::logic_error("invalid live indices accepted by the rule");
  auto plan = registry.prepare<Contract>(ctx, args, attrs, Policy{options.provider});
  if (plan.provider_id() != options.provider)
    throw std::logic_error("unexpected provider");
  try {
    if (options.functional_default)
      public_call(ctx);
    else
      plan.call(ctx, args);
  } catch (const std::invalid_argument &e) {
    if (std::string(e.what()).find(support.reason) != std::string::npos)
      return;
    throw;
  }
  throw std::logic_error("invalid indices executed");
}

int main() {
  baseline::RuntimeSession session(0);
  const auto &registry = sdk::global_registry();
  testing::RunnerOptions options;
  for (bool use_default : {false, true}) {
    options.functional_default = use_default;
"""


def generate(package):
    includes, body = [], []
    for path in sorted((package / "execution_tests").glob("*.json")):
        name = path.stem
        spec = read_contract(next((package / "contracts").glob("*/" + name + ".json")))
        includes.append(f'#include <infini/ops/contracts/{name}.h>')
        body.append(f'options.provider = "nvidia.flashinfer.{name}";')
        for case in json.loads(path.read_text()):
            if case.get("expect_reject") != "execution":
                raise ValueError("expected execution-stage rejection")
            for tensor in spec["tensors"]:
                entry = case[tensor["name"]]
                if tensor["access"] != "read" and entry["values"] != entry["expected"]:
                    raise ValueError("rejected output must be unchanged")
            source = emit_tensor_cases(spec, case, {}, runner_mode=True)
            # Keep the canonical fixture, bindings and default call. The usual
            # run_contract_case handles only prepare-time rejection.
            if source.count("testing::run_contract_case<") != 1:
                raise ValueError("unknown tensor runner interface")
            body.append(source.replace("testing::run_contract_case<", "check_live_indices<"))
            body.append('std::cout << ' + json.dumps(name + "/" + case["name"]) +
                        ' << (use_default ? " default" : " provider") << " rejected intact\\n";')
    if not includes:
        raise ValueError("package has no execution-stage tests")
    return "\n".join([*includes, CHECK, *body, "  }", "  session.finish();", "}", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    args.source.write_text(generate(args.package))
