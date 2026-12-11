#!/usr/bin/env python3
"""Run the shared packed-state experiment on an admitted C500 with a fixed LM wheel."""

import argparse
import ctypes
import json
import os
from pathlib import Path

from metax_device import verify_worker_placement
from run_lm_model import mapped_libraries
from run_small_lm import validate_native_keys, verify_fixture, verify_wheel
from small_lm_fixtures import import_lm
from validate_lm_packed_states import BLOCK_SIZE, NUM_BLOCKS, run_case


def verify_device(index, expected_bdf):
    if any(name in os.environ for name in ("MACA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")):
        raise ValueError("Packed state probe requires physical device numbering")
    runtime = ctypes.CDLL("libmcruntime.so")
    get_pci = runtime.mcDeviceGetPCIBusId
    get_pci.argtypes = (ctypes.c_char_p, ctypes.c_int, ctypes.c_int)
    actual = ctypes.create_string_buffer(64)
    if get_pci(actual, len(actual), index) != 0 or actual.value.decode().lower() != expected_bdf.lower():
        raise ValueError("Packed state probe selected a different physical device")


def run(args):
    import torch

    if (torch.__version__ != "2.6.0+metax3.5.3.9" or not torch._C._GLIBCXX_USE_CXX11_ABI
            or torch.cuda.is_initialized()):
        raise ValueError("Unexpected MetaX Torch host")
    torch.set_num_threads(1)
    verify_device(args.gpu, args.pci_bdf)
    checkpoint = verify_fixture(args.fixture)
    if checkpoint["lock_sha256"] != args.fixture_sha256:
        raise ValueError("Expected the frozen packed-state fixture")
    schema = json.loads((args.fixture / "fixture-schema.json").read_text())
    if schema["family"] != "gated_delta":
        raise ValueError("Expected a fixed Gated Delta checkpoint")
    frozen, before = verify_wheel(args.wheel, args.wheel_report)
    native_files = frozen["wheel"]["native_files"]
    if native_files["infinilm/_lib/libinfiniops.so"] != args.ops_sha256:
        raise ValueError("Expected the selected complete SDK in the wheel")

    core, _, DistConfig, Engine = import_lm(args.wheel)
    from infinilm.cache.cache import PagedKVCacheConfig
    from infinilm.infer_engine import read_hf_config
    from infinilm.lib import _infinilm
    from infinilm.modeling_utils import load_model_state_dict_by_file

    loaded = mapped_libraries(args.wheel, native_files, ())
    config = read_hf_config(str(args.fixture))
    device = core.device("metax", args.gpu)
    core.set_device(device)
    cache = PagedKVCacheConfig(num_blocks=NUM_BLOCKS, block_size=BLOCK_SIZE, max_batch_size=3)
    engine = Engine(str(args.fixture), device=device, distributed_config=DistConfig(tp_device_ids=[args.gpu]),
                    cache_config=cache, enable_graph_compiling=args.graph,
                    attention_backend="paged-attn", weight_load_mode="sync")
    load_model_state_dict_by_file(engine, str(args.fixture), dtype=engine.dtype)
    placement = verify_worker_placement(args.gpu)
    validate_native_keys(engine.state_dict()[0], schema)
    results = run_case(core, _infinilm.InferEngine, engine, cache, config, engine.position_id_axes,
                       "recurrent", args.graph)
    if (verify_fixture(args.fixture) != checkpoint or verify_wheel(args.wheel, args.wheel_report)[1] != before
            or mapped_libraries(args.wheel, native_files, ())["project"] != loaded["project"]):
        raise ValueError("Fixture or selected wheel changed during the probe")
    if verify_worker_placement(args.gpu) != placement:
        raise ValueError("MetaX worker placement changed during the probe")
    return {
        "status": "PACKED_MODEL_OUTPUTS_RECORDED",
        "fixture": checkpoint,
        "wheel_sha256": frozen["wheel"]["wheel_sha256"],
        "ops_sha256": args.ops_sha256,
        "native_libraries": loaded,
        "bdf": args.pci_bdf,
        "worker_device": placement,
        "graph_requested": args.graph,
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--fixture-sha256", required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--wheel-report", type=Path, required=True)
    parser.add_argument("--ops-sha256", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--pci-bdf", required=True)
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args), allow_nan=False), flush=True)
