"""Single-device FlashInfer Python SDK numerical probes and direct timings.

Run in an isolated process with one idle A100 visible. No C++ or other
provider is used to substitute for a missing SDK entry point.
"""
import argparse
import inspect
import json
import statistics
import time

from .sdk import FlashInfer, Unsupported


def fixtures(torch, device, dtype, version):
    def rand(*shape):
        return torch.randn(shape, device=device, dtype=dtype)

    def ints(values):
        return torch.tensor(values, device=device, dtype=torch.int32)

    def cast(value):
        return value.to(dtype)

    x, residual, w, bias = rand(16, 256), rand(16, 256), rand(256), rand(256)
    gate, up = x.float().chunk(2, dim=-1)
    fn = torch.nn.functional
    yield "silu_and_mul", (x,), cast(fn.silu(gate) * up), ()
    yield "gelu_and_mul", (x,), cast(fn.gelu(gate) * up), ()
    yield "gelu_tanh_and_mul", (x,), cast(fn.gelu(gate, approximate="tanh") * up), ()
    if dtype == torch.bfloat16:
        layer = fn.layer_norm(x.float(), (256,), w.float(), bias.float(), eps=1e-6)
        yield "layernorm", (x, w.float(), bias.float()), cast(layer), ()
    for prefix, offset in [("", 0), ("gemma_", 1)]:
        weight = w.float() + offset
        y = fn.rms_norm(x.float(), (256,), weight, eps=1e-6)
        yield prefix + "rmsnorm", (x, w), cast(y), ()
        z = x.float() + residual.float()
        y = fn.rms_norm(z, (256,), weight, eps=1e-6)
        yield prefix + "fused_add_rmsnorm", (x, residual, w), (cast(y), cast(z)), (0, 1)
    a, b = rand(8, 2, 64), rand(8, 2, 64)
    sa, sb = rand(8, 2).float(), rand(8, 2).float()
    wa, wb = sa.exp2(), sb.exp2()
    value = (a.float() * wa.unsqueeze(-1) + b.float() * wb.unsqueeze(-1)) / (wa + wb).unsqueeze(-1)
    expected = cast(value), (wa + wb).log2()
    yield "merge_state", (a, sa, b, sb), expected, ()
    yield "merge_state_in_place", (a, sa, b, sb), expected, (0, 1)
    yield "merge_states", (torch.stack((a, b), 1), torch.stack((sa, sb), 1)), expected, ()
    pos = torch.arange(8, device=device, dtype=torch.int32)
    freq = torch.arange(0, 64, 2, device=device).float() / 64
    for prefix in ("apply_rope", "apply_llama31_rope"):
        inv = (10000.0 if prefix == "apply_rope" else 500000.0) ** (-freq)
        if prefix == "apply_llama31_rope":
            blend = ((8192 * inv / (2 * torch.pi) - 1) / 3).clamp(0, 1)
            inv = inv * (blend + (1 - blend) / 8)
        theta = pos[:, None] * inv[None, :]
        cos, sin = theta.cos(), theta.sin()

        def rotate(t):
            l, r = t.float().chunk(2, -1)
            c, s = cos[:, None, :], sin[:, None, :]
            return cast(torch.cat((l * c - r * s, r * c + l * s), -1))

        rot = rotate(a), rotate(b)
        for suffix, mutation in [("", ()), ("_inplace", (0, 1))]:
            yield prefix + suffix, (a, b, ints([0, 8]), ints([0])), rot, mutation
            yield prefix + "_pos_ids" + suffix, (a, b, pos), rot, mutation
            if prefix == "apply_rope":
                packed = (pos.long(), a.flatten(1), b.flatten(1), 64, torch.cat((cos, sin), 1))
                yield prefix + "_with_cos_sin_cache" + suffix, packed, tuple(
                    t.flatten(1) for t in rot), (1, 2) if mutation else ()
    batch, positions = ints([0, 0, 0]), ints([0, 1, 2])
    cache = torch.zeros((1, 2, 4, 2, 64), dtype=dtype, device=device)
    filled = cache.clone()
    filled[0, 0, :3], filled[0, 1, :3] = a[:3], b[:3]
    page = (ints([0]), ints([0, 1]), ints([3]))
    yield "append_paged_kv_cache", (a[:3], b[:3], batch, positions, cache, *page), (filled,), (4,)
    ckv, kpe = rand(3, 512), rand(3, 64)
    cv, pe = rand(1, 4, 512), rand(1, 4, 64)
    cv_full, pe_full = cv.clone(), pe.clone()
    cv_full[0, :3], pe_full[0, :3] = ckv, kpe
    yield "append_paged_mla_kv_cache", (ckv, kpe, batch, positions, cv, pe, *page), (
        cv_full, pe_full), (4, 5)
    q, k, v = rand(4, 2, 64), rand(16, 2, 64), rand(16, 2, 64)
    scores = q.transpose(0, 1).float() @ k.permute(1, 2, 0).float() / 8
    attention = cast((scores.softmax(-1) @ v.transpose(0, 1).float()).transpose(0, 1))
    yield "single_decode_with_kv_cache", (q[0], k, v), attention[0], ()
    yield "single_prefill_with_kv_cache", (q, k, v), attention, ()
    # FlashInfer 0.5.2 FA2 prefill.cuh computes this tile's row sum
    # after vec_cast<DTypeQ, float> of the shifted exponentials. Use a
    # precision-specific oracle, retaining the FP32 error in the report.
    lse = scores.logsumexp(-1).transpose(0, 1) / torch.log(torch.tensor(2.0))
    if version in ("0.5.2", "0.7.8"):
        maximum = scores.amax(-1, keepdim=True)
        denom = (scores - maximum).exp().to(dtype).float().sum(-1)
        mixed = (denom.log2() + maximum.squeeze(-1) / torch.log(torch.tensor(2.0))).transpose(0, 1)
        print(json.dumps(dict(oracle="fa2_lse", dtype=str(dtype),
                              max_abs_vs_fp32=(mixed - lse).abs().max().item())), flush=True)
        lse = mixed
    yield "single_prefill_with_kv_cache_return_lse", (q, k, v), (attention, lse), ()
    if dtype != torch.float16:
        return
    yield "get_seq_lens", (ints([0, 1, 3]), ints([2, 3]), 4), ints([2, 7]), ()
    yield "get_batch_indices_positions", (ints([0, 2, 3]), ints([2, 7]), 3), (
        ints([0, 0, 1]), ints([0, 1, 6])), ()
    bits = ints([1, 0, 1, 1, 0, 0, 0, 1, 1]).bool()
    yield "packbits", (bits,), ints([177, 128]).byte(), ()
    yield "segment_packbits", (bits, ints([0, 3, 9])), (
        ints([160, 140]).byte(), ints([0, 1, 2])), ()
    logits = torch.arange(128, device=device).float().repeat(8, 1)
    probs = logits.softmax(-1)
    yield "softmax", (logits,), probs, ()
    if version == "0.7.8":
        order = logits.topk(4, dim=-1)
        ids = ints([120, 100, 23, 3, 24, 1, 67, 65])
        logp = logits.log_softmax(-1)
        yield "log_softmax", (logits,), logp, ()
        yield "log_probs", (logits, ids), logp.gather(1, ids.long()[:, None]).flatten(), ()
        yield "top_k", (logits, 4, True), (order.values, order.indices), ()
        lengths, base = ints([128] * 8), ints([3, 6, 1, 0, 18, 12, 123, 2048])
        yield "top_k_ragged_transform", (logits, base, lengths, 1), (base + 127)[:, None], ()
        table = logits.int() + base[:, None]
        yield "top_k_page_table_transform", (logits, table, lengths, 1), table[:, -1:], ()
    yield "top_k_renorm_probs", (probs, 3), logits.masked_fill(logits < 125, -torch.inf).softmax(-1), ()
    yield "top_p_renorm_probs", (probs, 0.8), logits.masked_fill(logits < 126, -torch.inf).softmax(-1), ()
    yield "top_k_mask_logits", (logits, 3), logits.masked_fill(logits < 125, -torch.inf), ()
    token = ints([3, 8, 1, 2, 0, 6, 4, 7])
    onehot = fn.one_hot(token.long(), 128).float()
    for name, extra in [("sampling", ()), ("top_p_sampling", (0.85,)), ("min_p_sampling", (0.5,)),
                        ("top_k_sampling", (1,)), ("top_k_top_p_sampling", (1, 0.95))]:
        yield name + "_from_probs", (onehot, *extra), token, ()
        if name in {"sampling", "top_k_top_p_sampling"}:
            yield name + "_from_logits", (onehot * 1000, *extra), token, ()
    tokens = token[:, None].repeat(1, 3)
    n = ints([2] * len(token))
    yield "chain_speculative_sampling", (onehot[:, None].repeat(1, 2, 1), tokens[:, :2].contiguous(),
                                         onehot[:, None].repeat(1, 3, 1)), (tokens, n, n), ()


def measure(torch, stream, fn, args, expected, mutation, count):
    # Clone mutated arguments outside timing. Direct calls include the
    # selected SDK's allocation and synchronization costs, excluding JIT.
    def fresh():
        return tuple(x.clone() if i in mutation else x for i, x in enumerate(args))

    def check(value, reference):
        if isinstance(reference, tuple):
            if not isinstance(value, (tuple, list)) or len(value) != len(reference):
                raise AssertionError("output arity")
            for item, target in zip(value, reference):
                check(item, target)
        else:
            tol = {torch.float16: 0.003, torch.bfloat16: 0.025}.get(reference.dtype, 1e-5)
            torch.testing.assert_close(value, reference, rtol=tol, atol=tol)

    def timed(op):
        elapsed = []
        for i in range(count + 3):
            actual = fresh()
            stream.synchronize()
            start = time.perf_counter_ns()
            result = op(*actual)
            stream.synchronize()
            elapsed.append((time.perf_counter_ns() - start) / 1000)
            if i in (0, count + 2):
                check(tuple(actual[j] for j in mutation) if mutation else result, expected)
        return statistics.median(elapsed[3:])

    with torch.cuda.stream(stream):
        # The caller selects the stream on the raw path. The binding has
        # to preserve it, and also supports a per-call override.
        actual = fresh()
        result = fn.invoke(actual, {}, stream=stream)
        stream.synchronize()
        check(tuple(actual[j] for j in mutation) if mutation else result, expected)
        first, second = timed(fn.fn), timed(fn)
        third, fourth = timed(fn), timed(fn.fn)
        return dict(direct_us=statistics.median([first, fourth]),
                    binding_us=statistics.median([second, third]))


def wrappers(sdk, stream, count):
    torch = sdk.torch
    device = sdk.device
    def ints(*values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    q, k, v = [torch.randn((n, 2, 64), device=device, dtype=torch.float16) for n in (4, 16, 16)]
    scores = q.transpose(0, 1).float() @ k.permute(1, 2, 0).float() / 8
    result = (scores.softmax(-1) @ v.transpose(0, 1).float()).transpose(0, 1).half()
    workspace = torch.empty(128 << 20, device=device, dtype=torch.uint8)
    paged = (k.unsqueeze(0), v.unsqueeze(0))
    offsets = (ints(0, 1), ints(0), ints(16), 2, 2, 64, 16)
    for cls, plan, inputs in [
        ("BatchDecodeWithPagedKVCacheWrapper", offsets, (q[:1], paged)),
        ("BatchPrefillWithPagedKVCacheWrapper", (ints(0, 4), *offsets), (q, paged)),
        ("BatchPrefillWithRaggedKVCacheWrapper", (ints(0, 4), ints(0, 16), 2, 2, 64), (q, k, v)),
    ]:
        row = dict(name=cls + ".run", input_dtypes=["torch.float16"], workspace_bytes=workspace.numel())
        try:
            owner = sdk.bind(cls)(workspace)
            sdk.bind(cls + ".plan", owner=owner)(*plan)
            run = sdk.bind(cls + ".run", owner=owner)
            row.update(status="pass", **measure(torch, stream, run, inputs, result[:len(inputs[0])],
                                                (), count))
        except Exception as exc:
            row.update(status="error", reason=str(exc)[-800:])
        print(json.dumps(row), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--version", required=True)
    cli.add_argument("--repeat", type=int, default=21)
    cli.add_argument("--only", nargs="+")
    cli.add_argument("--wrappers", action="store_true")
    cli.add_argument("--bindings-only", action="store_true")
    args = cli.parse_args()
    sdk = FlashInfer(version=args.version)
    torch = sdk.torch
    if torch.cuda.device_count() != 1:
        cli.error("expose just one idle device")
    torch.manual_seed(913)
    stream = torch.cuda.Stream(device=sdk.device)
    print(json.dumps(dict(version=sdk.version, torch=torch.__version__,
                          device=torch.cuda.get_device_name(0), repeat=args.repeat)), flush=True)
    owners = {}
    entries = sdk.catalog["candidates"]
    for name in sorted(entries, key=lambda value: (value.count("."), value)):
        entry = entries[name]
        row = dict(name=name)
        if entry["kind"] == "method":
            cls, method = name.rsplit(".", 1)
            try:
                owner = sdk.bind(cls).fn
                fn = inspect.getattr_static(owner, method)
                if isinstance(fn, property):
                    raise Unsupported(f"{name} is a property")
                if isinstance(fn, (staticmethod, classmethod)):
                    fn = fn.__func__
                row.update(status="requires_instance", signature=str(inspect.signature(fn)))
            except Exception as exc:
                row.update(status="unavailable", reason=str(exc)[:512])
            print(json.dumps(row), flush=True)
            continue
        try:
            binding = sdk.bind(name)
            fn = binding.fn
            # Bound callables remain alive in sdk._cache throughout this
            # scan. A shared name or signature alone cannot prove aliasing.
            first = owners.setdefault(id(fn), name)
            row.update(status="bound", alias_of=first if first != name else "",
                       signature=str(binding.__signature__),
                       module=getattr(fn, "__module__", ""), symbol=getattr(fn, "__qualname__", ""),
                       is_class=isinstance(fn, type))
        except Exception as exc:
            row.update(status="unavailable", reason=str(exc)[:512])
        print(json.dumps(row), flush=True)
    if args.bindings_only:
        return
    with torch.cuda.stream(stream):
        if args.wrappers:
            wrappers(sdk, stream, args.repeat)
        for dtype in (torch.float16, torch.bfloat16):
            for name, tensors, expected, mutation in fixtures(torch, sdk.device, dtype, sdk.version):
                if args.only and name not in args.only:
                    continue
                row = dict(name=name, input_dtypes=sorted({str(t.dtype) for t in tensors
                                                          if isinstance(t, torch.Tensor)}))
                try:
                    timing = measure(torch, stream, sdk.bind(name), tensors, expected,
                                     mutation, args.repeat)
                    row.update(status="pass", **timing)
                except Unsupported as exc:
                    row.update(status="unsupported", reason=str(exc))
                except Exception as exc:
                    row.update(status="error", reason=str(exc)[-800:])
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
