#!/usr/bin/env python3
"""Exercise the installed LM scheduler and pipeline using fixed wheel inputs."""

import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
R9 = BASE / 'lm-graph-20261104-r1/candidate-r9'
BENCHMARK_SOURCE = ROOT / 'benchmark_lm.py'
if not BENCHMARK_SOURCE.is_file():
    BENCHMARK_SOURCE = R9 / 'performance-tools/verification/tools/benchmark_lm.py'
if hashlib.sha256(BENCHMARK_SOURCE.read_bytes()).hexdigest() != (
    '7a485bcdba5a6be044932b530e045acce752bddba39f73b150bd547a0306221b'
):
    raise ValueError('Frozen scheduler benchmark source changed')
TOOLS = BENCHMARK_SOURCE.parents[1]
sys.path.insert(0, str(TOOLS))
worker_spec = importlib.util.spec_from_file_location(
    'fixed_benchmark_lm', BENCHMARK_SOURCE
)
benchmark = importlib.util.module_from_spec(worker_spec)
worker_spec.loader.exec_module(benchmark)


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def worker(path, stage):
    job = read(path)
    manifest = job['manifest']
    wheel = Path(manifest['root'])
    benchmark.verify_wheel_tree(wheel, manifest)
    sys.path.insert(0, str(wheel))
    from infinilm.config.engine_config import EngineConfig
    from infinilm.llm.llm import LLM
    from infinilm.llm.request import FinishReason, InferenceRequest
    from infinilm.llm.sampling_params import SamplingParams

    parameters = job['parameters']
    evidence = path.parent / f'stage-{stage}.json'
    if stage:
        from infinilm.distributed.pipeline_transport import PipelineWorkerClient
        from infinilm.llm.model_runner.model_runner import ModelRunner

        config = EngineConfig(**parameters, pipeline_parallel_stage=stage)
        runner = ModelRunner(config, initialize_processor=False)
        try:
            client = PipelineWorkerClient(
                runner, master_addr=config.master_addr, master_port=config.master_port,
                pp_stage=stage,
            )
            write(evidence, benchmark.loaded_identity(wheel, manifest['native_files']))
            client.serve_forever()
        finally:
            runner.close()
        return

    llm = LLM(**parameters)
    try:
        engine = llm.engine
        tokenizer_probe = engine.tokenize('Tensor parallel validation.')
        if not tokenizer_probe:
            raise RuntimeError('model tokenizer returned no input tokens')
        cases = []
        waves = [
            ('cold', [255, 256, 257], 1, 101),
            ('warm', [257, 511, 513], 1, 101),
            ('seeded', [17, 257, 513], 40, 207),
            ('seeded-repeat', [17, 257, 513], 40, 207),
        ]
        for label, lengths, top_k, seed in waves:
            requests = []
            hits = {}
            for index, length in enumerate(lengths):
                rid = f'{label}-{index}'
                tokens = [100 + i % 79 for i in range(length)]
                request = InferenceRequest(
                    request_id=rid, prompt_token_ids=tokens,
                    sampling_params=SamplingParams(
                        max_tokens=12, top_k=top_k, top_p=0.9, temperature=0.8,
                        seed=seed + index, ignore_eos=True,
                    ),
                    eos_token_ids=engine.eos_token_ids,
                )
                engine.add_request(request)
                requests.append(request)
            for step in range(100):
                if all(req.is_finished() for req in requests):
                    break
                engine.step()
                for req in requests:
                    if req.request_id not in hits and req.get_total_length() > req.get_prompt_length():
                        hits[req.request_id] = req.num_local_cached_tokens
            outputs = []
            for req in requests:
                out = req.to_request_output()
                tokens = out.outputs[0].token_ids
                if not out.finished or len(tokens) != 12 or req.request_id not in hits:
                    raise RuntimeError(f'request did not complete: {req.request_id}')
                outputs.append({
                    'prompt_length': req.get_prompt_length(), 'tokens': tokens,
                    'finish_reason': str(out.finish_reason),
                    'initial_cached_tokens': hits[req.request_id],
                })
            cases.append({'wave': label, 'outputs': outputs})
        if not any(out['initial_cached_tokens'] >= parameters['block_size']
                   for case in cases[1:] for out in case['outputs']):
            raise RuntimeError('no prefix cache reuse was observed')
        report = {
            'runtime': benchmark.loaded_identity(wheel, manifest['native_files']),
            'tokenizer_probe': tokenizer_probe, 'waves': cases,
        }
        if job.get('cancel_and_reuse'):
            def submit(request_id, length):
                request = InferenceRequest(
                    request_id=request_id, prompt_token_ids=[100 + i % 79 for i in range(length)],
                    sampling_params=SamplingParams(max_tokens=12, top_k=1, top_p=1.,
                                                   temperature=1., seed=211, ignore_eos=True),
                    eos_token_ids=engine.eos_token_ids,
                )
                engine.add_request(request)
                return request

            canceled, survivor = submit('cancel-running', 257), submit('cancel-peer', 17)
            for _ in range(100):
                engine.step()
                if canceled.generated_token_ids:
                    break
            prefix = list(canceled.generated_token_ids)
            if not prefix or canceled.is_finished():
                raise RuntimeError('cancellation did not target a live decoding request')
            canceled.abort()
            for _ in range(100):
                if canceled.is_finished() and survivor.is_finished():
                    break
                engine.step()
            if (canceled.finish_reason != FinishReason.CANCELED or
                    list(canceled.generated_token_ids) != prefix or survivor.finish_reason != FinishReason.LENGTH
                    or len(survivor.generated_token_ids) != 12):
                raise RuntimeError('running cancellation or concurrent request completion differs')
            recovered = submit('cancel-reuse', 257)
            for _ in range(100):
                if recovered.is_finished():
                    break
                engine.step()
            if (recovered.finish_reason != FinishReason.LENGTH or len(recovered.generated_token_ids) != 12
                    or list(recovered.generated_token_ids[:len(prefix)]) != prefix):
                raise RuntimeError('scheduler did not resume after cancellation')
            report['cancel_and_reuse'] = {
                label: {'tokens': list(req.generated_token_ids), 'finish_reason': str(req.finish_reason)}
                for label, req in [('canceled', canceled), ('survivor', survivor), ('reused', recovered)]
            }
        write(evidence, report)
    finally:
        llm.close()


def run_stages(dest, python, manifest, runtime, model, tp, pp, graph, runtime_dir,
               cancel_and_reuse=False):
    dest.mkdir(parents=True)
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    parameters = {
        'model_path': model, 'device': 'cuda', 'dtype': 'float16',
        'tensor_parallel_size': tp, 'pipeline_parallel_size': pp,
        'master_addr': '127.0.0.1', 'master_port': port,
        'cache_type': 'paged', 'max_batch_size': 3, 'max_tokens': 12,
        'num_blocks': 32, 'block_size': 256, 'enable_graph': graph,
        'attn_backend': 'paged-attn', 'weight_load_mode': 'sync',
        'enable_prefix_caching': True,
    }
    job = dest / 'job.json'
    write(job, {'manifest': manifest, 'parameters': parameters, 'cancel_and_reuse': cancel_and_reuse})
    env = {
        'PATH': '/usr/bin:/bin', 'HOME': str(dest), 'TMPDIR': str(dest),
        'LANG': 'C.UTF-8', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '1',
        'LD_LIBRARY_PATH': str(runtime_dir) + ':' + runtime['cuda_root'] + '/lib64',
    }
    processes = []
    with ExitStack() as stack:
        try:
            for stage in range(pp):
                log = stack.enter_context((dest / f'stage-{stage}.log').open('x'))
                visible = ','.join(str(i) for i in range(stage * tp, (stage + 1) * tp))
                process = subprocess.Popen(
                    [python, '-I', '-B', str(Path(__file__).resolve()), 'worker', str(job), str(stage)],
                    cwd=dest, env=dict(env, CUDA_VISIBLE_DEVICES=visible),
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
                processes.append(process)
            deadline = time.monotonic() + 600
            while not all(p.poll() is not None for p in processes):
                failed = [(stage, p.returncode) for stage, p in enumerate(processes)
                          if p.poll() not in (None, 0)]
                if failed or time.monotonic() > deadline:
                    raise RuntimeError(f'pipeline failed or timed out: {failed}')
                time.sleep(0.5)
            if any(p.returncode for p in processes):
                raise RuntimeError(f'pipeline exit codes: {[p.returncode for p in processes]}')
        finally:
            for process in processes:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    return [read(dest / f'stage-{stage}.json') for stage in range(pp)]


def run(config, manifests_path, output, runtime_dir, *, selected=None, cancel_and_reuse=False):
    seed = read(config)
    lock, inputs = benchmark.verify_inputs(seed)
    benchmark.verify_pid_evidence(seed['runtime'], lock['python'])
    manifests = read(manifests_path)
    for side, artifact in seed['artifacts'].items():
        if artifact['installed_root'] is None or benchmark.extract_wheel(artifact, output) != manifests[side]:
            raise RuntimeError(f'{side} scheduler wheel manifest differs from installed artifact')
    if benchmark.sha256_file(runtime_dir/'libnccl.so.2') != seed['runtime']['nccl_sha256']:
        raise RuntimeError('scheduler NCCL differs from the frozen runtime')
    output.mkdir(parents=True, exist_ok=True)
    report = {'status': 'RUNNING', 'cases': [], 'verified_inputs': inputs,
              'config_sha256': benchmark.sha256_file(config),
              'wheel_manifests_sha256': benchmark.sha256_file(manifests_path),
              'artifact_wheels': {key: value['wheel_sha256'] for key, value in seed['artifacts'].items()}}
    cases = [(1, 1, True), (1, 2, False), (1, 4, False), (2, 2, False), (2, 4, False), (4, 2, False)]
    if selected and not selected <= {f'tp{tp}-pp{pp}' for tp, pp, _ in cases}:
        raise ValueError('unknown scheduler case')
    for tp, pp, graph in cases:
        case = f'tp{tp}-pp{pp}'
        if selected and case not in selected:
            continue
        print('START', case, flush=True)
        entry = {'id': case, 'graph_requested': graph, 'status': 'RUNNING'}
        report['cases'].append(entry)
        write(output / 'report.json', report)
        try:
            gpu_identity = None
            for side in ('baseline', 'candidate'):
                observations = []
                visible = ','.join(str(i) for i in range(tp * pp))
                gpu_identity = benchmark.idle_devices(visible, gpu_identity, observations)
                write(output / f'{case}-{side}-admission.json', observations)
                entry[side] = run_stages(
                    output / case / side, lock['python'], manifests[side],
                    seed['runtime'], seed['model']['root'], tp, pp, graph, runtime_dir,
                    cancel_and_reuse=cancel_and_reuse and tp * pp == 1,
                )
                write(output / 'report.json', report)
            old, new = entry['baseline'], entry['candidate']
            if any(old[0].get(key) != new[0].get(key) for key in ('tokenizer_probe', 'waves', 'cancel_and_reuse')):
                raise RuntimeError('token, finish reason or cache reuse mismatch')
            for stage, (a, b) in enumerate(zip(old, new)):
                if stage == 0:
                    a, b = a['runtime'], b['runtime']
                if a['system_runtime_identity'] != b['system_runtime_identity']:
                    raise RuntimeError(f'runtime mismatch in stage {stage}')
            entry['status'] = 'SCHEDULER_TOKEN_AND_CACHE_AGREEMENT'
        except Exception as exc:
            entry.update(status='FAILED_OR_INCOMPLETE', error=repr(exc))
        write(output / 'report.json', report)
        print('END', case, entry['status'], entry.get('error', ''), flush=True)
    report['status'] = 'COMPLETE' if report['cases'] and all(
        c['status'] == 'SCHEDULER_TOKEN_AND_CACHE_AGREEMENT' for c in report['cases']
    ) else 'HAS_INCOMPLETE_CASES'
    write(output / 'report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=R9/'performance-configs/qwen14b-tp2-graph-ab.json')
    parser.add_argument('--wheel-manifests', type=Path, default=BASE/'lm-expanded-20261105-r1/wheel-manifests.json')
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--external-runtime', type=Path, default=BASE/'lm-expanded-20261105-r1/external-runtime')
    parser.add_argument('--cancel-and-reuse', action='store_true')
    parser.add_argument('cases', nargs='*')
    args = parser.parse_args()
    result = run(args.config.resolve(), args.wheel_manifests.resolve(), args.output.resolve(),
                 args.external_runtime.resolve(), selected=set(args.cases), cancel_and_reuse=args.cancel_and_reuse)
    return int(result['status'] != 'COMPLETE')


if __name__ == '__main__':
    if sys.argv[1:2] == ['worker']:
        worker(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        raise SystemExit(main())
