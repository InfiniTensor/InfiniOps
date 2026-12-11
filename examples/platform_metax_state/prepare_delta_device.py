"""Project pinned Gated Delta kernels into the private MACA build tree."""

import argparse
import hashlib
from pathlib import Path


def pinned(root, name, digest):
    data = (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected fixed Gated Delta source: {name}")
    return data.decode()


def replace(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one fixed Gated Delta fragment: {before!r}")
    return source.replace(before, after)


def section(source, name):
    start = source.index(f"namespace {name} {{")
    close = f"}}  // namespace {name}"
    return source[start:source.index(close, start) + len(close)]


def maca_types(source, bfloat):
    source = replace(source, "loadAsFloat<half>(const half*", "loadAsFloat<__half>(const __half*")
    return replace(source, f"loadAsFloat<{bfloat}>(const {bfloat}*",
                   "loadAsFloat<__maca_bfloat16>(const __maca_bfloat16*")


def emit(root, output):
    chunk = Path("chunk_gated_delta_rule")
    recurrent = Path("recurrent_gated_delta_rule")
    chunk_helpers = maca_types(pinned(root, chunk / "chunk_gated_delta_rule_legacy_kernel.cuh",
        "72d7d7fd6de9647e675c06b14e4a6a15b95964b464dbc289317a396d67d54c11"), "cuda_bfloat16")
    chunk_entry = section(pinned(root, chunk / "kernel.h",
        "b3c29e277fbb9d78a5281b8153d3c7a7b46efe51e04f8f97900afaa1dd394f20"), "chunk_native_detail")

    common = maca_types(pinned(root, recurrent / "recurrent_delta_rule_common.cuh",
        "753029d4a5957736ebbd76fc66e910d4184f15d47594f5c10ae7caab03d2eeb5"), "__nv_bfloat16")
    # MACA's mask covers the physical wave. The width argument still partitions
    # it into the original logical 32 lanes used by the reductions.
    common = replace(common, "FULL_MASK 0xffffffffU", "FULL_MASK 0xffffffffffffffffULL")
    common = replace(common, "size_t WARPS_PER_BLOCK, typename GatePolicy>",
                     "size_t WARPS_PER_BLOCK, bool PreserveInvalid, typename GatePolicy>")
    # The new contract preserves invalid-slot output. The frozen legacy
    # signature instead zeroes that output. State is preserved in both cases.
    common = replace(common, "if (valid_value_dim && lane_idx == 0) {\n        const ptrdiff_t out_base",
                     "if (!PreserveInvalid && valid_value_dim && lane_idx == 0) {\n        const ptrdiff_t out_base")
    recurrent_helpers = pinned(root, recurrent / "recurrent_gated_delta_rule_legacy_kernel.cuh",
        "36df96c900b2975f4c8ca2ac9646bf8fc47cc0a87119f2d2c36c8b261ae71d01")
    recurrent_helpers = replace(recurrent_helpers, '#include "recurrent_delta_rule_common.cuh"',
                                '#include "metax_recurrent_common.cuh"')
    recurrent_helpers = replace(recurrent_helpers, "size_t Dv, size_t WARPS_PER_BLOCK>",
                                "size_t Dv, size_t WARPS_PER_BLOCK, bool PreserveInvalid>")
    recurrent_helpers = replace(recurrent_helpers, "Dk, Dv, WARPS_PER_BLOCK>(",
                                "Dk, Dv, WARPS_PER_BLOCK, PreserveInvalid>(")
    recurrent_entry = section(pinned(root, recurrent / "kernel.h",
        "e7794f4de1883b57a49c47f19261f2eeb19feba1d2bb956943ff324544bdff83"), "recurrent_native_detail")
    recurrent_entry = replace(recurrent_entry, "typename Gate, size_t D>",
                              "typename Gate, size_t D, bool PreserveInvalid>")
    recurrent_entry = replace(recurrent_entry, "float, D, D, 8>(",
                              "float, D, D, 8, PreserveInvalid>(")

    output.mkdir(parents=True, exist_ok=True)
    entries = {
        "metax_chunk_helpers.cuh": chunk_helpers,
        "metax_recurrent_common.cuh": common,
        "metax_recurrent_helpers.cuh": recurrent_helpers,
        "chunk_delta_device.inl": f"namespace infini::ops {{\n{chunk_entry}\n}}\n",
        "recurrent_delta_device.inl": f"namespace infini::ops {{\n{recurrent_entry}\n}}\n",
    }
    for name, contents in entries.items():
        dest = output / name
        encoded = contents.encode("utf-8")
        if not dest.exists() or dest.read_bytes() != encoded:
            dest.write_bytes(encoded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    emit(args.source, args.output)
