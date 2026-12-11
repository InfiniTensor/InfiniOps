#!/usr/bin/env python3
"""Verify the fixed InfiniLM Eagle scheduler using actual target and draft checkpoints."""

import argparse
import inspect
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_lm_async_service import load_benchmark, read, require, sampling_arguments, verify_nccl_mapping, write


PAGE_SIZE = 256
MIN_LLM_BATCH_TOKENS = 1024
GENERATE_TOKENS = 12
TARGET_NEXT = {5: 6, 6: 7, 7: 8, 8: 8, 9: 8, 10: 5}
DRAFT_NEXT = {5: 6, 6: 9, 7: 8, 8: 8, 9: 9, 10: 9}
PROMPTS = ((255, 5), (254, 10), (17, 7))


def expected_tokens(last):
    result = []
    for _ in range(GENERATE_TOKENS):
        last = TARGET_NEXT[last]
        result.append(last)
    return result


def install_tokenizer(root, count):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    names = ["[UNK]", "[BOS]", "[EOS]", "[PAD]"] + [f"token{i}" for i in range(4, count)]
    tokenizer = Tokenizer(WordLevel({token: i for i, token in enumerate(names)}, unk_token=names[0]))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(root / "tokenizer.json"))
    write(root / "tokenizer_config.json", {
        "tokenizer_class": "PreTrainedTokenizerFast", "model_max_length": 512,
        "unk_token": names[0], "bos_token": names[1], "eos_token": names[2], "pad_token": names[3],
    })


def write_fixture_config(root, config):
    # The fixed paged scheduler accepts at least 1024 batched tokens. This
    # fixture only exercises the original short prompts and uses RoPE.
    config = {**config, "max_position_embeddings": max(
        MIN_LLM_BATCH_TOKENS, config.get("max_position_embeddings", 0),
    )}
    if config["model_type"] == "minicpm4":
        # The fixed LLM loads AutoConfig before choosing its processor.
        # This synthetic checkpoint needs only the model type and original
        # config fields, so supply a local config class with no model code.
        config = {**config, "auto_map": {
            **config.get("auto_map", {}),
            "AutoConfig": "eagle_fixture_config.MiniCPM4FixtureConfig",
        }}
        (root / "eagle_fixture_config.py").write_text(
            "from transformers import PretrainedConfig\n\n\n"
            "class MiniCPM4FixtureConfig(PretrainedConfig):\n"
            '    model_type = "minicpm4"\n',
            encoding="utf-8", newline="\n",
        )
    write(root / "config.json", config)


def prepare(frozen, output, benchmark, originals):
    """Set robust token transitions while keeping nonzero attention and MLP residuals."""
    import numpy as np
    from safetensors.numpy import load_file, save_file

    output.mkdir()
    records = {}
    for role, source, transitions in (("target", frozen / "target-model", TARGET_NEXT),
                                       ("draft", frozen, DRAFT_NEXT)):
        original = read(source / "fixture.lock.json")
        files = benchmark.tree_manifest(source)
        files.pop("fixture.lock.json")
        require(original["files"] == files
                and benchmark.manifest_digest(files) == originals[role],
                f"Frozen {role} fixture changed")
        config = read(source / "config.json")
        require(config["model_type"] == {"target": "minicpm4", "draft": "minicpm_eagle"}[role],
                "Unexpected model type")
        model = output / role
        model.mkdir()
        write_fixture_config(model, config)
        weights = load_file(str(source / "model.safetensors"))
        hidden, vocab = config["hidden_size"], config["vocab_size"]
        embeddings, head = weights["model.embed_tokens.weight"], weights["lm_head.weight"]
        require(embeddings.shape == head.shape == (vocab, hidden) and hidden > max(transitions),
                "Unexpected embedding geometry")
        embeddings.fill(0)
        embeddings[:, 0] = 1
        head.fill(0)
        head[8, 0] = 1
        for token, prediction in transitions.items():
            embeddings[token, 0] = 0
            embeddings[token, token] = 1
            head[prediction, token] = 1
        for name, value in weights.items():
            if name.endswith((".o_proj.weight", ".down_proj.weight")):
                value *= np.float16(1 / 64)
        if role == "draft":
            fusion = weights["model.fc.weight"]
            require(fusion.shape == (hidden, 2 * hidden), "Unexpected Eagle hidden fusion geometry")
            fusion.fill(0)
            eye = np.eye(hidden, dtype=fusion.dtype)
            fusion[:, :hidden] = eye
            fusion[:, hidden:] = eye * np.float16(1 / 64)
            weights["model.input_norm1.weight"].fill(1)
            weights["model.input_norm2.weight"].fill(1)
        else:
            weights["model.norm.weight"].fill(1)
        save_file(weights, str(model / "model.safetensors"))
        install_tokenizer(model, vocab)
        lock = output / f"{role}.lock.json"
        tree = benchmark.tree_manifest(model)
        write(lock, {"files": tree, "manifest_sha256": benchmark.manifest_digest(tree)})
        records[role] = {"path": str(model), "lock": str(lock), "lock_sha256": benchmark.sha256_file(lock),
                         "original_manifest_sha256": originals[role]}
    write(output / "fixtures.json", records)


def verify_models(records, benchmark):
    for name, item in records.items():
        require(benchmark.sha256_file(item["lock"]) == item["lock_sha256"], "Fixture lock changed")
        lock = read(Path(item["lock"]))
        directory = Path(item["path"])
        actual = benchmark.tree_manifest(directory)
        require(actual == lock["files"] and benchmark.manifest_digest(actual) == lock["manifest_sha256"],
                f"{name} fixture files changed")


def observer(events, forward_code, commit_code):
    def trace(frame, event, result):
        if event != "return":
            return
        if frame.f_code is forward_code and result is not None:
            state = frame.f_locals
            verified = {item["req_idx"] for item in state.get("verify_candidates", ())}
            for job, proposal in zip(state["draft_jobs"], state["draft_results"]):
                events.append({
                    "type": "draft", "first_prompt_tail": job["req"].prompt_token_ids[-1],
                    "source": job["source_token"], "target": job["target_token"], "proposal": proposal,
                    "verified": job["req_idx"] in verified, "output": result[job["req_idx"]],
                })
        elif frame.f_code is commit_code:
            state = frame.f_locals
            if "tables" not in state or state["self"].ops._pending is not None:
                return
            manager = state["self"].ops._cache_manager
            for (request, base, before, reserved, count), keep in zip(state["self"].rows, state["lengths"]):
                published = list(request.block_table)
                released = [page for page in reserved[len(published):]
                            if page not in manager.used_block_ids and manager.blocks[page].ref_count == 0]
                events.append({
                    "type": "commit", "first_prompt_tail": request.prompt_token_ids[-1],
                    "base": base, "drafts": count, "keep": keep, "before": list(before),
                    "reserved": list(reserved), "published": published, "released": released,
                })
    return trace


def verify_trace(events):
    drafts = [x for x in events if x["type"] == "draft"]
    commits = [x for x in events if x["type"] == "commit"]
    require(drafts and commits, "Original speculative branch and scheduler commit must execute")
    require(any(x["source"] == 10 and x["proposal"] and x["proposal"][0] != x["target"]
                and not x["verified"] and x["output"] == [x["target"]] for x in drafts), "No early rejection")
    require(any(x["source"] == 5 and x["verified"] and x["proposal"][:2] == [6, 9]
                and x["output"] == [6, 7] for x in drafts), "No partial acceptance and correction")
    require(any(x["source"] == 7 and x["verified"] and len(x["proposal"]) == 4
                and x["output"] == [8] * 5 for x in drafts), "No full acceptance")
    for row in commits:
        require(row["base"] <= row["keep"] <= row["base"] + row["drafts"],
                "Scheduler retained tokens outside its reservation")
        for key, length in (("before", row["base"]), ("reserved", row["base"] + row["drafts"]),
                            ("published", row["keep"])):
            require(len(row[key]) == (length + PAGE_SIZE - 1) // PAGE_SIZE,
                    f"Wrong KV page count after {key}")
        require(row["reserved"][:len(row["before"])] == row["before"]
                and row["reserved"][:len(row["published"])] == row["published"],
                "Committed KV pages differ from the reservation prefix")
        require(row["released"] == row["reserved"][len(row["published"]):],
                "Discarded provisional pages remain owned")
    require(any(row["first_prompt_tail"] == 5 and row["base"] == PAGE_SIZE - 1
                and row["keep"] == PAGE_SIZE and len(row["reserved"]) > len(row["published"])
                for row in commits), "No rejected cross-page reservation was released")
    return {"draft_observations": len(drafts), "kv_commits": len(commits)}


def probe_cpu(fixtures):
    from infinilm import _core as core
    from infinilm.cache.cache import StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file

    device = core.device("cpu")
    core.set_device(device)
    engines = {}
    for role, item in fixtures.items():
        engine = InferEngine(item["path"], device=device, distributed_config=DistConfig(1),
                             cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=32),
                             attention_backend="default", enable_graph_compiling=False,
                             weight_load_mode="sync")
        load_model_state_dict_by_file(engine, item["path"], dtype=engine.dtype)
        engines[role] = engine

    def tensor(values, dtype):
        return core.from_list(values, dtype=dtype)

    transitions = []
    for token, expected in TARGET_NEXT.items():
        inputs = {
            "input_ids": tensor([[token]], core.int64), "position_ids": tensor([[0]], core.int64),
            "past_kv_lengths": tensor([0], core.int32), "total_kv_lengths": tensor([1], core.int32),
            "input_offsets": tensor([0, 1], core.int32), "cu_seqlens": tensor([0, 1], core.int32),
            "temperature": 1.0, "top_k": 1, "top_p": 1.0,
        }
        target = engines["target"].forward_raw(**inputs)
        draft = engines["draft"].forward_raw(**inputs, target_hidden_states=target["hidden_states"])
        predicted = [int(x["output_ids"].to_numpy().reshape(-1)[0]) for x in (target, draft)]
        require(predicted == [expected, DRAFT_NEXT[token]], f"Native CPU prediction differs for token {token}")
        transitions.append({"input": token, "target": predicted[0], "draft": predicted[1]})
    return transitions


def execute(job, benchmark):
    verify_models(job["fixtures"], benchmark)
    manifest = job["manifest"]
    site = Path(manifest["root"])
    benchmark.verify_wheel_tree(site, manifest)
    sys.path.insert(0, str(site))
    from infinilm.llm.llm import LLM
    from infinilm.llm.model_runner.speculative_runner import SpeculativeRunner
    from infinilm.llm.request import FinishReason
    from infinilm.llm.sampling_params import SamplingParams
    from infinilm.llm.scheduler import _SpeculativeCacheReservation
    from transformers import AutoTokenizer

    fixtures = job["fixtures"]
    options = {
        "model_path": fixtures["target"]["path"],
        "draft_model_path": fixtures["draft"]["path"] if job["speculate"] else None,
        "num_draft_tokens": 4, "device": "cuda", "dtype": "float16",
        "cache_type": "paged", "attn_backend": "paged-attn", "max_batch_size": 3, "num_blocks": 12,
        "block_size": PAGE_SIZE, "max_cache_len": 512, "enable_graph": job["graph"],
        "enable_prefix_caching": True, "weight_load_mode": "sync",
    }
    inspect.signature(LLM).bind(**options)
    tokenizer = AutoTokenizer.from_pretrained(options["model_path"], local_files_only=True, trust_remote_code=False)
    prompts = [" ".join(["token4"] * (size - 1) + [f"token{tail}"]) for size, tail in PROMPTS]
    require([tokenizer.encode(text) for text in prompts] == [[4] * (size - 1) + [tail] for size, tail in PROMPTS],
            "Generated fixture inputs differ from the plan")
    runtime = job["runtime"]
    if job.get("preflight"):
        from infinilm.processors import AutoInfinilmProcessor

        AutoInfinilmProcessor.from_pretrained(options["model_path"])
        loaded = benchmark.loaded_identity(site, manifest["native_files"])
        verify_nccl_mapping(loaded, runtime["nccl_library"], runtime["nccl_sha256"])
        return {"status": "EAGLE_CHECKPOINTS_TOKENIZER_AND_API_VERIFIED", "ops": loaded["project"]["infinilm/_lib/libinfiniops.so"]}
    if job.get("cpu_probe"):
        transitions = probe_cpu(fixtures)
        loaded = benchmark.loaded_identity(site, manifest["native_files"])
        return {"status": "EAGLE_CPU_STATIC_TRANSITIONS_VERIFIED", "transitions": transitions,
                "runtime": loaded}

    policy = benchmark.verify_pid_evidence(runtime, job["python"])
    identity = benchmark.parse_process_identity(Path("/proc/self/status").read_text(),
                                               os.readlink("/proc/self/ns/pid"), os.getpid())
    benchmark.verify_worker_namespace(identity, policy)
    events, observations, outputs = [], [], []
    engine = LLM(**options)
    try:
        loaded = benchmark.loaded_identity(site, manifest["native_files"])
        verify_nccl_mapping(loaded, runtime["nccl_library"], runtime["nccl_sha256"])
        monitor = observer(events, SpeculativeRunner.forward.__code__, _SpeculativeCacheReservation.commit.__code__)
        for iteration in range(2):
            benchmark.observe_devices(runtime["visible_devices"], job["gpu_identity"], os.getpid(),
                                      f"eagle_{iteration}", observations)
            sys.setprofile(monitor)
            try:
                result = engine.generate(prompts=prompts, sampling_params=SamplingParams(
                    **sampling_arguments(GENERATE_TOKENS)), use_tqdm=False)
            finally:
                sys.setprofile(None)
            require(len(result) == len(PROMPTS), "Missing completed request")
            output = []
            for item, (size, tail) in zip(result, PROMPTS):
                require(item.finished and item.finish_reason == FinishReason.LENGTH
                        and item.prompt_token_ids == [4] * (size - 1) + [tail]
                        and len(item.outputs) == 1, "Unexpected output or stop reason")
                tokens = item.outputs[0].token_ids
                require(tokens == expected_tokens(tail), "Generation differs from the fixture oracle")
                output.append(tokens)
            outputs.append(output)
        benchmark.observe_devices(runtime["visible_devices"], job["gpu_identity"], os.getpid(),
                                  "eagle_drained", observations)
        if job["speculate"]:
            coverage = verify_trace(events)
        else:
            require(not events, "Target-only run entered speculative scheduling")
            coverage = {}
        return {"status": "EAGLE_CASE_PASSED", "outputs": outputs, "coverage": coverage, "trace": events,
                "runtime": loaded, "device_observations": observations}
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    job = read(args.job)
    benchmark = load_benchmark(Path(job["runner"]))
    if job.get("prepare"):
        prepare(Path(job["source"]), Path(job["output"]), benchmark, job["source_manifests"])
    else:
        write(Path(job["report"]), execute(job, benchmark))


if __name__ == "__main__":
    main()
