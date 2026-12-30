import ctypes
import math
from contextlib import contextmanager

import infini.ops
import pytest
import torch

from tests.utils import cuda_family_platform, get_stream

if not hasattr(infini.ops, "FlashAttnVarlenFunc"):
    pytest.skip(
        "`FlashAttnVarlenFunc` is not available on this platform",
        allow_module_level=True,
    )


@pytest.mark.parametrize(
    (
        "q_lens, k_lens, num_heads, num_kv_heads, causal, window_size, "
        "scale, paged, use_alibi"
    ),
    (
        ((3, 5), (4, 5), 4, 4, False, (-1, -1), None, False, False),
        ((3, 5), (3, 5), 4, 2, True, (-1, -1), 0.125, False, False),
        ((5, 2), (3, 6), 4, 2, True, (-1, -1), 0.125, False, False),
        ((4, 3), (6, 2), 4, 2, False, (2, 1), None, False, False),
        ((4, 3), (6, 2), 4, 2, True, (2, 1), None, False, False),
        # Tiny Llama prefill must work without a caller-provided LSE tensor.
        ((2,), (2,), 1, 1, True, (-1, -1), None, True, False),
        ((13,), (13,), 32, 2, True, (-1, -1), None, True, False),
        # MiniCPM4 batched prefill; catches the Iluvatar HD128 pipeline regression.
        ((1024,) * 16, (1024,) * 16, 32, 2, True, (-1, -1), None, True, False),
        ((2, 3), (130, 300), 4, 2, True, (-1, -1), None, True, False),
        # GQA variable-length batch: dense ATTN_LVSL must not hit the vendor
        # paged-path GQA limitation (covers 32 query / 2 KV heads too).
        ((2, 3), (130, 300), 32, 2, True, (-1, -1), None, True, False),
        ((2, 3), (130, 300), 4, 2, True, (-1, -1), None, True, True),
    ),
)
@pytest.mark.parametrize("head_dim", (64, 128))
@pytest.mark.parametrize(
    "dtype, rtol, atol",
    (
        (torch.float16, 2e-3, 2e-3),
        (torch.bfloat16, 2e-2, 2e-2),
    ),
)
def test_flash_attn_varlen_func(
    q_lens,
    k_lens,
    num_heads,
    num_kv_heads,
    causal,
    window_size,
    scale,
    paged,
    use_alibi,
    head_dim,
    dtype,
    device,
    implementation_index,
    rtol,
    atol,
):
    if device not in ("cuda", "musa", "mlu", "npu"):
        pytest.skip(
            "FlashAttention requires the NVIDIA, Moore, Cambricon, or Ascend backend"
        )
    if (
        device == "cuda"
        and implementation_index == 0
        and use_alibi
        and cuda_family_platform(infini.ops.FlashAttnVarlenFunc) == "mars"
    ):
        pytest.skip("Mars native paged prefill does not support ALiBi")
    if device == "musa" and implementation_index == 8 and window_size != (-1, -1):
        pytest.skip("TorchMusa FlashAttention does not support local windows")
    if (
        device == "musa"
        and implementation_index == 8
        and not paged
        and causal
        and q_lens != k_lens
    ):
        pytest.skip("TorchMusa causal FlashAttention requires matching Q/K lengths")
    if device == "musa" and implementation_index == 16 and use_alibi:
        pytest.skip("Mate does not support ALiBi")

    if (
        device == "cuda"
        and implementation_index == 0
        and not (paged and causal and window_size == (-1, -1))
    ):
        pytest.skip("Native CUDA-family test covers causal paged inference")

    if device == "npu" and use_alibi:
        pytest.skip("the Ascend provider does not support ALiBi")

    if device == "cuda" and (paged or use_alibi) and implementation_index == 8:
        pytest.skip("paged KV cache and ALiBi require the linked provider")

    # Kunlun's linked provider serves HND paged attention without ALiBi or
    # local windows; construct HND caches below and exercise that path.
    kunlun = (
        device == "cuda"
        and cuda_family_platform(infini.ops.FlashAttnVarlenFunc) == "kunlun"
    )
    if kunlun and (not paged or window_size != (-1, -1) or use_alibi):
        pytest.skip("kunlun serves HND paged attention without ALiBi/windows")

    q = torch.randn((sum(q_lens), num_heads, head_dim), dtype=dtype, device=device)
    block_table = None
    if paged:
        page_size = 256
        max_blocks = max((length + page_size - 1) // page_size for length in k_lens)
        block_rows = []
        num_blocks = 0

        for length in k_lens:
            blocks = (length + page_size - 1) // page_size
            row = list(range(num_blocks, num_blocks + blocks))
            row.extend([0] * (max_blocks - blocks))
            block_rows.append(row)
            num_blocks += blocks

        if kunlun:
            k = torch.randn(
                (num_blocks, num_kv_heads, page_size, head_dim),
                dtype=dtype,
                device=device,
            ).permute(0, 2, 1, 3)
            v = torch.randn(
                (num_blocks, num_kv_heads, page_size, head_dim),
                dtype=dtype,
                device=device,
            ).permute(0, 2, 1, 3)
        else:
            k = torch.randn(
                (num_blocks, page_size, num_kv_heads, head_dim),
                dtype=dtype,
                device=device,
            )
            v = torch.randn_like(k)
        block_table = torch.tensor(
            block_rows,
            dtype=torch.int32,
            device=device,
        )
    else:
        k = torch.randn(
            (sum(k_lens), num_kv_heads, head_dim),
            dtype=dtype,
            device=device,
        )
        v = torch.randn_like(k)
    cu_seqlens_q = _cumulative_lengths(q_lens, device)
    cu_seqlens_k = _cumulative_lengths(k_lens, device)
    alibi_slopes = (
        torch.linspace(0.01, 0.04, num_heads, dtype=torch.float32, device=device)
        if use_alibi
        else None
    )
    out = torch.empty_like(q)
    return_attn_probs = (
        device != "npu"
        and not paged
        and not (device == "musa" and implementation_index == 16)
    )
    softmax_lse = (
        torch.empty(
            (q.size(1), q.size(0)),
            dtype=torch.float32,
            device=q.device,
        )
        if return_attn_probs
        else None
    )
    s_dmask = (
        torch.empty((0,), dtype=q.dtype, device=q.device) if return_attn_probs else None
    )

    infini.ops.flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        alibi_slopes,
        block_table,
        max(q_lens),
        max(k_lens),
        0.0,
        scale,
        causal,
        window_size,
        0.0,
        False,
        return_attn_probs,
        out,
        softmax_lse,
        s_dmask,
        stream=get_stream(q.device),
        implementation_index=implementation_index,
    )

    expected = _reference_varlen_attention(
        q,
        k,
        v,
        q_lens,
        k_lens,
        scale,
        causal,
        window_size,
        block_table,
        alibi_slopes,
    )
    torch.testing.assert_close(out, expected, rtol=rtol, atol=atol)

    if return_attn_probs:
        if device == "mlu":
            expected_softmax_lse = _reference_varlen_softmax_lse(
                q,
                k,
                q_lens,
                k_lens,
                scale,
                causal,
                window_size,
                alibi_slopes,
            )
        else:
            reference_window_size_right = None
            if device == "cuda" and causal:
                reference_window_size_right = 0
            elif device == "cuda" and window_size[1] >= 0:
                reference_window_size_right = window_size[1]

            expected_auxiliary = torch.ops.aten._flash_attention_forward.default(
                q,
                k,
                v,
                cu_seqlens_q,
                cu_seqlens_k,
                max(q_lens),
                max(k_lens),
                0.0,
                causal,
                False,
                scale=scale,
                window_size_left=None if window_size[0] < 0 else window_size[0],
                window_size_right=reference_window_size_right,
            )
            expected_softmax_lse = _pack_varlen_softmax_lse(
                expected_auxiliary[1],
                q_lens,
            )
        torch.testing.assert_close(softmax_lse, expected_softmax_lse)
        if device == "cuda":
            torch.testing.assert_close(s_dmask, expected_auxiliary[4])


@pytest.mark.parametrize("causal", (False, True))
@pytest.mark.parametrize(
    "dtype, rtol, atol",
    (
        (torch.float16, 2e-3, 2e-3),
        (torch.bfloat16, 2e-2, 2e-2),
    ),
)
def test_ascend_paged_prefill_follows_nontrivial_block_table(
    device,
    implementation_index,
    causal,
    dtype,
    rtol,
    atol,
):
    if device != "npu" or implementation_index != 0:
        pytest.skip("coverage requires the native Ascend provider")

    q_lens = (256, 512)
    k_lens = q_lens
    num_heads = 8
    num_kv_heads = 2
    head_dim = 64
    # Preserve cross-page coverage within the public page size contract.
    page_size = 256
    block_rows = ((2, 0), (1, 3))
    num_blocks = 4

    q = torch.randn((sum(q_lens), num_heads, head_dim), dtype=dtype, device=device)
    k = torch.randn(
        (num_blocks, page_size, num_kv_heads, head_dim),
        dtype=dtype,
        device=device,
    )
    v = torch.randn_like(k)
    block_table = torch.tensor(block_rows, dtype=torch.int32, device=device)
    cu_seqlens_q = _cumulative_lengths(q_lens, device)
    cu_seqlens_k = _cumulative_lengths(k_lens, device)
    out = torch.empty_like(q)

    infini.ops.flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        None,
        block_table,
        max(q_lens),
        max(k_lens),
        0.0,
        None,
        causal,
        (-1, -1),
        0.0,
        False,
        False,
        out,
        None,
        None,
        stream=get_stream(q.device),
        implementation_index=implementation_index,
    )

    expected = _reference_varlen_attention(
        q,
        k,
        v,
        q_lens,
        k_lens,
        None,
        causal,
        (-1, -1),
        block_table,
    )
    torch.testing.assert_close(out, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("total_tokens", (65535, 65536, 131071))
def test_iluvatar_prefill_grid_limit(device, implementation_index, total_tokens):
    if device != "cuda" or implementation_index != 0:
        pytest.skip("this launch geometry regression targets Iluvatar native")
    if 0 not in infini.ops.FlashAttnVarlenFunc.active_implementation_indices(
        "iluvatar"
    ):
        pytest.skip("requires the Iluvatar native provider")

    # Each one-token sequence attends to the same physical cache slot. This
    # exercises grid.y/z boundaries without quadratic reference allocations.
    q = torch.zeros((total_tokens, 1, 128), dtype=torch.float16, device=device)
    k = torch.zeros((1, 256, 1, 128), dtype=q.dtype, device=device)
    v = torch.randn_like(k)
    cumulative = torch.arange(total_tokens + 1, dtype=torch.int32, device=device)
    block_table = torch.zeros((total_tokens, 1), dtype=torch.int32, device=device)
    out = torch.full_like(q, math.nan)
    infini.ops.flash_attn_varlen_func(
        q,
        k,
        v,
        cumulative,
        cumulative,
        None,
        block_table,
        1,
        1,
        0.0,
        None,
        True,
        (-1, -1),
        0.0,
        False,
        False,
        out,
        None,
        None,
        stream=get_stream(q.device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(out, v[0, 0].expand_as(out), rtol=2e-3, atol=2e-3)


def test_flash_attn_varlen_func_non_default_stream(device, implementation_index):
    if device == "cuda":
        accelerator = torch.cuda
        stream_attribute = "cuda_stream"
    elif device == "mlu":
        accelerator = torch.mlu
        stream_attribute = "mlu_stream"
    elif device == "npu":
        accelerator = torch.npu
        stream_attribute = "npu_stream"
    elif device == "musa" and implementation_index == 16:
        accelerator = torch.musa
        stream_attribute = "musa_stream"
    else:
        pytest.skip("stream coverage requires an accelerator backend")
    if device == "cuda" and (
        implementation_index == 0
        or cuda_family_platform(infini.ops.FlashAttnVarlenFunc) == "kunlun"
    ):
        pytest.skip("Native CUDA-family provider requires a paged KV cache")

    dtype = torch.float16
    q_lens = (3, 5)
    k_lens = (4, 5)
    q = torch.randn((sum(q_lens), 4, 64), dtype=dtype, device=device)
    k = torch.randn((sum(k_lens), 2, 64), dtype=dtype, device=device)
    v = torch.randn_like(k)
    cu_seqlens_q = _cumulative_lengths(q_lens, device)
    cu_seqlens_k = _cumulative_lengths(k_lens, device)
    out = torch.empty_like(q)
    stream = accelerator.Stream()
    stream.wait_stream(accelerator.current_stream())

    infini.ops.flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        None,
        None,
        max(q_lens),
        max(k_lens),
        0.0,
        None,
        True,
        (-1, -1),
        0.0,
        False,
        False,
        out,
        None,
        None,
        stream=getattr(stream, stream_attribute),
        implementation_index=implementation_index,
    )

    stream.synchronize()
    expected = _reference_varlen_attention(
        q,
        k,
        v,
        q_lens,
        k_lens,
        None,
        True,
        (-1, -1),
    )
    torch.testing.assert_close(out, expected, rtol=2e-3, atol=2e-3)


def test_flash_attn_varlen_func_default_stream(device, implementation_index):
    if device != "cuda":
        pytest.skip("CUDA stream coverage requires the NVIDIA backend")
    if (
        implementation_index == 0
        or cuda_family_platform(infini.ops.FlashAttnVarlenFunc) == "kunlun"
    ):
        pytest.skip("Native CUDA-family provider requires a paged KV cache")

    q = torch.randn((5, 4, 64), dtype=torch.float16, device=device)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    cu_seqlens = _cumulative_lengths((2, 3), device)
    out = torch.full_like(q, math.nan)
    current_stream = torch.cuda.Stream()
    torch.cuda.synchronize()

    with torch.cuda.stream(current_stream):
        torch.cuda._sleep(100_000_000)
        infini.ops.flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens,
            cu_seqlens,
            3,
            3,
            out,
            implementation_index=implementation_index,
        )

    torch.cuda.default_stream().synchronize()
    snapshot = out.clone()
    current_stream.synchronize()
    expected = _reference_varlen_attention(
        q,
        k,
        v,
        (2, 3),
        (2, 3),
        None,
        False,
        (-1, -1),
    )
    torch.testing.assert_close(snapshot, expected, rtol=2e-3, atol=2e-3)


def test_flash_attn_varlen_func_defaults(device, implementation_index):
    if device not in ("cuda", "musa", "mlu", "npu"):
        pytest.skip(
            "FlashAttention requires the NVIDIA, Moore, Cambricon, or Ascend backend"
        )
    if device == "cuda" and (
        implementation_index == 0
        or cuda_family_platform(infini.ops.FlashAttnVarlenFunc) == "kunlun"
    ):
        pytest.skip("Native CUDA-family provider requires a paged KV cache")

    q = torch.randn((5, 4, 64), dtype=torch.float16, device=device)
    k = torch.randn((5, 4, 64), dtype=torch.float16, device=device)
    v = torch.randn_like(k)
    cu_seqlens = _cumulative_lengths((2, 3), device)
    out = torch.empty_like(q)

    infini.ops.flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens,
        cu_seqlens,
        3,
        3,
        out,
        stream=get_stream(q.device),
        implementation_index=implementation_index,
    )

    expected = _reference_varlen_attention(
        q,
        k,
        v,
        (2, 3),
        (2, 3),
        None,
        False,
        (-1, -1),
    )
    torch.testing.assert_close(out, expected, rtol=2e-3, atol=2e-3)


def _test_flash_attn_varlen_func_device_guard(accelerator, device_type):
    original_device = accelerator.current_device()
    device = torch.device(
        f"{device_type}:1" if original_device == 0 else f"{device_type}:0"
    )
    q = torch.randn((5, 4, 64), dtype=torch.float16, device=device)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    cu_seqlens = _cumulative_lengths((2, 3), device)
    out = torch.empty_like(q)

    infini.ops.flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens,
        cu_seqlens,
        3,
        3,
        out,
        stream=get_stream(device),
    )

    accelerator.synchronize(device)
    assert accelerator.current_device() == original_device
    expected = _reference_varlen_attention(
        q,
        k,
        v,
        (2, 3),
        (2, 3),
        None,
        False,
        (-1, -1),
    )
    torch.testing.assert_close(out, expected, rtol=2e-3, atol=2e-3)


def test_flash_attn_varlen_func_device_guard():
    op = infini.ops.FlashAttnVarlenFunc
    if 0 in op.active_implementation_indices("mars"):
        pytest.skip("Mars native prefill requires a paged KV cache")
    if 0 in op.active_implementation_indices("iluvatar"):
        pytest.skip("Native CUDA-family provider requires a paged KV cache")
    if torch.cuda.device_count() < 2:
        pytest.skip("device-guard coverage requires at least two CUDA devices")
    implementations = op.active_implementation_indices("cuda")
    if not implementations:
        pytest.skip("device-guard coverage requires an active CUDA provider")
    platform = cuda_family_platform(op)
    if platform == "kunlun":
        pytest.skip("Kunlun does not support this dense varlen device-guard case")
    if platform == "metax" and 16 not in implementations:
        pytest.skip("MetaX dense varlen requires the linked FlashAttention provider")

    _test_flash_attn_varlen_func_device_guard(torch.cuda, "cuda")


def test_flash_attn_varlen_func_ascend_device_guard():
    if not hasattr(torch, "npu") or torch.npu.device_count() < 2:
        pytest.skip("Ascend device-guard coverage requires at least two NPUs")

    _test_flash_attn_varlen_func_device_guard(torch.npu, "npu")


@pytest.mark.parametrize("head_dim", (64, 128))
@pytest.mark.parametrize("implementation_index", (8,))
def test_moore_paged_flash_attn_uses_stream_and_current_lengths(
    device, implementation_index, head_dim
):
    if device != "musa":
        pytest.skip("paged Moore stream coverage requires the Moore backend")

    q_lens = (2, 3)
    initial_k_lens = (130, 300)
    updated_k_lens = (65, 129)
    num_heads = 4
    num_kv_heads = 2
    page_size = 256

    # Sliced padded storage keeps the head dimension contiguous while making
    # every outer stride non-default. K and V deliberately use different
    # padding so their stride metadata cannot be interchanged.
    q = torch.randn(
        (sum(q_lens), num_heads, head_dim + 5),
        dtype=torch.float16,
        device=device,
    )[..., :head_dim]
    k = torch.randn(
        (4, page_size, num_kv_heads, head_dim + 7),
        dtype=torch.float16,
        device=device,
    )[..., :head_dim]
    v = torch.randn(
        (4, page_size, num_kv_heads, head_dim + 11),
        dtype=torch.float16,
        device=device,
    )[..., :head_dim]
    # Physical block 3 is intentionally unused and the first row's tail is
    # invalid. This catches providers that ignore the block table or scan
    # unused entries.
    block_table = torch.tensor(((2, -1), (1, 0)), dtype=torch.int32, device=device)
    cu_seqlens_q = _cumulative_lengths(q_lens, device)
    cu_seqlens_k = _cumulative_lengths(initial_k_lens, device)
    updated_cu_seqlens_k = _cumulative_lengths(updated_k_lens, device)
    out = torch.full(
        (sum(q_lens), num_heads, head_dim + 13),
        math.nan,
        dtype=torch.float16,
        device=device,
    )[..., :head_dim]

    expected = _reference_varlen_attention(
        q,
        k,
        v,
        q_lens,
        initial_k_lens,
        None,
        True,
        (-1, -1),
        block_table,
    ).cpu()
    torch.musa.synchronize()

    stream = torch.musa.Stream()
    stream.wait_stream(torch.musa.current_stream())

    # Keep the current stream busy. A provider that ignores the explicit raw
    # stream will leave `out` untouched when the target stream is synchronized.
    torch.musa._sleep(50_000_000)
    try:
        infini.ops.flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            None,
            block_table,
            max(q_lens),
            max(initial_k_lens),
            0.0,
            None,
            True,
            (-1, -1),
            0.0,
            False,
            False,
            out,
            None,
            None,
            stream=stream.musa_stream,
            implementation_index=implementation_index,
        )

        stream.synchronize()
        with torch.musa.stream(stream):
            actual = out.cpu()
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

        torch.musa.synchronize()
        expected = _reference_varlen_attention(
            q,
            k,
            v,
            q_lens,
            updated_k_lens,
            None,
            True,
            (-1, -1),
            block_table,
        ).cpu()

        with torch.musa.stream(stream):
            cu_seqlens_k.copy_(updated_cu_seqlens_k)
            out.fill_(math.nan)

        # Omit implementation_index on the replay: the Moore default must be
        # the same paged-capable mixed provider used above.
        infini.ops.flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            None,
            block_table,
            max(q_lens),
            max(initial_k_lens),
            0.0,
            None,
            True,
            (-1, -1),
            0.0,
            False,
            False,
            out,
            None,
            None,
            stream=stream.musa_stream,
        )

        stream.synchronize()
        with torch.musa.stream(stream):
            actual = out.cpu()
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
    finally:
        torch.musa.synchronize()


@pytest.mark.parametrize("head_dim", (64,))
@pytest.mark.parametrize("implementation_index", (8,))
def test_moore_paged_flash_attn_empty_q(device, implementation_index, head_dim):
    if device != "musa":
        pytest.skip("empty paged Moore coverage requires the Moore backend")

    q = torch.empty((0, 4, head_dim), dtype=torch.float16, device=device)
    k = torch.empty((1, 256, 2, head_dim), dtype=torch.float16, device=device)
    v = torch.empty_like(k)
    cu_seqlens_q = torch.tensor((0, 0), dtype=torch.int32, device=device)
    cu_seqlens_k = torch.tensor((0, 0), dtype=torch.int32, device=device)
    block_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    out = torch.empty_like(q)

    infini.ops.flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        None,
        block_table,
        1,
        1,
        0.0,
        None,
        True,
        (-1, -1),
        0.0,
        False,
        False,
        out,
        None,
        None,
        stream=torch.musa.current_stream().musa_stream,
        implementation_index=implementation_index,
    )

    assert out.numel() == 0


def _cumulative_lengths(lengths, device):
    values = [0]

    for length in lengths:
        values.append(values[-1] + length)

    return torch.tensor(values, dtype=torch.int32, device=device)


@pytest.mark.parametrize("sequence_length", (36, 128, 256, 333, 512))
@pytest.mark.parametrize("seed", (0, 1))
def test_ascend_310p_dense_prefill_padding(
    device, implementation_index, sequence_length, seed
):
    if device != "npu" or implementation_index != 0:
        pytest.skip("310P native prefill regression")
    if not torch.npu.get_device_name(0).startswith("Ascend310P"):
        pytest.skip("310P-specific prompt kernel")

    generator = torch.Generator().manual_seed(seed)
    q_cpu = torch.randn((sequence_length, 16, 128), generator=generator).half()
    k_cpu = torch.randn((sequence_length, 8, 128), generator=generator).half()
    v_cpu = torch.randn((sequence_length, 8, 128), generator=generator).half()
    q, k, v = (tensor.to(device) for tensor in (q_cpu, k_cpu, v_cpu))
    lengths = torch.tensor([0, sequence_length], dtype=torch.int32, device=device)
    out = torch.empty_like(q)
    expected = _reference_varlen_attention(
        q_cpu,
        k_cpu,
        v_cpu,
        (sequence_length,),
        (sequence_length,),
        128**-0.5,
        True,
        (-1, -1),
    )
    for _ in range(2):
        infini.ops.flash_attn_varlen_func(
            q,
            k,
            v,
            lengths,
            lengths,
            None,
            None,
            sequence_length,
            sequence_length,
            0.0,
            128**-0.5,
            True,
            (-1, -1),
            0.0,
            False,
            False,
            out,
            None,
            None,
            stream=get_stream(q.device),
            implementation_index=0,
        )
        actual = out.cpu()
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("paged", (False, True))
@pytest.mark.parametrize(
    "causal, window_size",
    ((False, (-1, -1)), (True, (-1, -1)), (True, (2, 1))),
)
@pytest.mark.parametrize("head_dim", (64, 128))
def test_ascend_variable_prompt_reuses_updated_lengths(
    device, implementation_index, paged, causal, window_size, head_dim
):
    if device != "npu" or implementation_index != 0:
        pytest.skip("coverage requires the native Ascend provider")

    generator = torch.Generator().manual_seed(42)
    q_lens = (5, 2)
    initial_k_lens = (3, 6)
    updated_k_lens = (7, 2)
    q_cpu = torch.randn((7, 4, head_dim), generator=generator).half()
    kv_shape = (3, 256, 2, head_dim) if paged else (9, 2, head_dim)
    k_cpu = torch.randn(kv_shape, generator=generator).half()
    v_cpu = torch.randn(kv_shape, generator=generator).half()
    blocks_cpu = torch.tensor(((2, -1), (1, -1)), dtype=torch.int32) if paged else None
    q, k, v = (tensor.to(device) for tensor in (q_cpu, k_cpu, v_cpu))
    block_table = blocks_cpu.to(device) if paged else None
    cu_q = _cumulative_lengths(q_lens, device)
    cu_k = _cumulative_lengths(initial_k_lens, device)
    out = torch.empty_like(q)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())

    for iteration, k_lens in enumerate(
        (initial_k_lens, updated_k_lens, initial_k_lens)
    ):
        if paged and iteration == 1:
            blocks_cpu[0, 0] = 0

        expected = _reference_varlen_attention(
            q_cpu,
            k_cpu,
            v_cpu,
            q_lens,
            k_lens,
            None,
            causal,
            window_size,
            blocks_cpu,
        )

        with torch.npu.stream(stream):
            cu_k.copy_(_cumulative_lengths(k_lens, device))
            if paged:
                block_table.copy_(blocks_cpu)

            out.fill_(math.nan)
            infini.ops.flash_attn_varlen_func(
                q,
                k,
                v,
                cu_q,
                cu_k,
                None,
                block_table,
                max(q_lens),
                7,
                0.0,
                None,
                causal,
                window_size,
                0.0,
                False,
                False,
                out,
                None,
                None,
                stream=get_stream(q.device),
                implementation_index=0,
            )
            actual = out.cpu()

        stream.synchronize()
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


def _pack_varlen_softmax_lse(softmax_lse, q_lens):
    if softmax_lse.ndim == 2:
        return softmax_lse

    return torch.cat(
        tuple(
            sequence_lse[:, :q_len] for sequence_lse, q_len in zip(softmax_lse, q_lens)
        ),
        dim=1,
    )


def _reference_varlen_attention(
    q,
    k,
    v,
    q_lens,
    k_lens,
    scale,
    causal,
    window_size,
    block_table=None,
    alibi_slopes=None,
):
    output_device = q.device
    if q.device.type == "npu" and torch.npu.get_device_name(q.device.index).startswith(
        "Ascend310P"
    ):
        # The 310P runtime does not provide `NanToNum` for the reference path.
        q, k, v = (tensor.cpu() for tensor in (q, k, v))
        block_table = block_table.cpu() if block_table is not None else None
        alibi_slopes = alibi_slopes.cpu() if alibi_slopes is not None else None

    outputs = []
    q_offset = 0
    k_offset = 0

    for batch_index, (q_len, k_len) in enumerate(zip(q_lens, k_lens)):
        q_seq = q[q_offset : q_offset + q_len].transpose(0, 1)
        if block_table is None:
            k_seq = k[k_offset : k_offset + k_len]
            v_seq = v[k_offset : k_offset + k_len]
        else:
            blocks = (k_len + k.size(1) - 1) // k.size(1)
            block_indices = block_table[batch_index, :blocks].tolist()
            k_seq = torch.cat(tuple(k[index] for index in block_indices))[:k_len]
            v_seq = torch.cat(tuple(v[index] for index in block_indices))[:k_len]

        k_seq = k_seq.transpose(0, 1)
        v_seq = v_seq.transpose(0, 1)
        groups = q_seq.size(0) // k_seq.size(0)
        k_seq = k_seq.repeat_interleave(groups, dim=0)
        v_seq = v_seq.repeat_interleave(groups, dim=0)
        mask = _attention_mask(
            q_len,
            k_len,
            causal,
            window_size,
            q.device,
        )
        scale_factor = scale if scale is not None else 1.0 / math.sqrt(q.size(-1))
        scores = (
            torch.matmul(q_seq.float(), k_seq.float().transpose(-2, -1)) * scale_factor
        )
        if alibi_slopes is not None:
            slopes = (
                alibi_slopes if alibi_slopes.ndim == 1 else alibi_slopes[batch_index]
            )
            query_positions = torch.arange(q_len, device=q.device).unsqueeze(1)
            key_positions = torch.arange(k_len, device=q.device).unsqueeze(0)
            distance = (query_positions + k_len - q_len - key_positions).abs()
            scores += -slopes[:, None, None] * distance

        if mask is not None:
            scores.masked_fill_(~mask.unsqueeze(0), -math.inf)
        probabilities = torch.softmax(scores, dim=-1)
        probabilities = torch.nan_to_num(probabilities, nan=0.0)
        output = torch.matmul(probabilities, v_seq.float()).to(q.dtype)
        outputs.append(output.transpose(0, 1))
        q_offset += q_len
        k_offset += k_len

    return torch.cat(outputs).to(output_device)


def _reference_varlen_softmax_lse(
    q,
    k,
    q_lens,
    k_lens,
    scale,
    causal,
    window_size,
    alibi_slopes=None,
):
    outputs = []
    q_offset = 0
    k_offset = 0

    for batch_index, (q_len, k_len) in enumerate(zip(q_lens, k_lens)):
        q_seq = q[q_offset : q_offset + q_len].transpose(0, 1)
        k_seq = k[k_offset : k_offset + k_len].transpose(0, 1)
        groups = q_seq.size(0) // k_seq.size(0)
        k_seq = k_seq.repeat_interleave(groups, dim=0)
        scale_factor = scale if scale is not None else 1.0 / math.sqrt(q.size(-1))
        scores = (
            torch.matmul(q_seq.float(), k_seq.float().transpose(-2, -1)) * scale_factor
        )
        if alibi_slopes is not None:
            slopes = (
                alibi_slopes if alibi_slopes.ndim == 1 else alibi_slopes[batch_index]
            )
            query_positions = torch.arange(q_len, device=q.device).unsqueeze(1)
            key_positions = torch.arange(k_len, device=q.device).unsqueeze(0)
            distance = (query_positions + k_len - q_len - key_positions).abs()
            scores += -slopes[:, None, None] * distance

        mask = _attention_mask(q_len, k_len, causal, window_size, q.device)
        if mask is not None:
            scores.masked_fill_(~mask.unsqueeze(0), -math.inf)
        softmax_lse = torch.logsumexp(scores, dim=-1)
        outputs.append(torch.where(torch.isneginf(softmax_lse), math.inf, softmax_lse))
        q_offset += q_len
        k_offset += k_len

    return torch.cat(outputs, dim=1)


def _attention_mask(q_len, k_len, causal, window_size, device):
    left, right = window_size

    if not causal and left < 0 and right < 0:
        return None

    query_positions = torch.arange(q_len, device=device).unsqueeze(1)
    key_positions = torch.arange(k_len, device=device).unsqueeze(0)
    aligned_query_positions = query_positions + k_len - q_len
    mask = torch.ones((q_len, k_len), dtype=torch.bool, device=device)

    if left >= 0:
        mask &= key_positions >= aligned_query_positions - left

    if causal:
        right = 0

    if right >= 0:
        mask &= key_positions <= aligned_query_positions + right

    return mask


@pytest.mark.parametrize(
    ("q_lens_k_lens", "dtype", "rtol", "atol"),
    (
        (((2, 3), (130, 300)), torch.float16, 2e-2, 2e-2),
        (((2, 3), (130, 300)), torch.bfloat16, 2e-2, 2e-2),
        (((1,), (1,)), torch.float16, 2e-2, 2e-2),
    ),
)
def test_flash_attn_varlen_func_mla_latent_prefill(
    q_lens_k_lens,
    dtype,
    rtol,
    atol,
    device,
    implementation_index,
):
    q_lens, k_lens = q_lens_k_lens
    """MLA latent prefill through the index-1 provider: packed q/k head
    dim 576 (kv_lora_rank 512 + rope 64) over a paged latent cache whose
    value rows are 512 wide, with K and V as narrow views of one fused
    cache and a non-trivial block table (rows cross physical blocks)."""
    if device != "cuda" or implementation_index != 1:
        pytest.skip("MLA latent prefill is served by the NVIDIA index-1 provider")

    torch.manual_seed(11)
    num_heads, page_size = 16, 256
    k_dim, v_dim = 576, 512
    max_blocks = max((length + page_size - 1) // page_size for length in k_lens)
    block_rows = []
    num_blocks = 0
    for length in k_lens:
        blocks = (length + page_size - 1) // page_size
        row = list(range(num_blocks, num_blocks + blocks))
        row.extend([0] * (max_blocks - blocks))
        block_rows.append(row)
        num_blocks += blocks

    fused = torch.randn(
        (num_blocks, page_size, 1, k_dim + v_dim), dtype=dtype, device=device
    )
    k = fused[:, :, :, :k_dim]
    v = fused[:, :, :, k_dim:]
    block_table = torch.tensor(block_rows, dtype=torch.int32, device=device)
    q = torch.randn((sum(q_lens), num_heads, k_dim), dtype=dtype, device=device)
    cu_seqlens_q = _cumulative_lengths(q_lens, device)
    cu_seqlens_k = _cumulative_lengths(k_lens, device)
    out = torch.empty((sum(q_lens), num_heads, v_dim), dtype=dtype, device=device)

    infini.ops.flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        None,
        block_table,
        max(q_lens),
        max(k_lens),
        0.0,
        None,
        True,
        (-1, -1),
        0.0,
        False,
        False,
        out,
        None,
        None,
        stream=get_stream(q.device),
        implementation_index=implementation_index,
    )

    expected = _reference_varlen_attention(
        q,
        k,
        v,
        q_lens,
        k_lens,
        None,
        True,
        (-1, -1),
        block_table,
    )
    torch.testing.assert_close(out, expected, rtol=rtol, atol=atol)


@contextmanager
def _mars_stream():
    # One HPCC queue suffices. Creating the entire PyTorch stream pool can
    # exhaust queue resources on shared Mars devices.
    torch.cuda.init()
    runtime = ctypes.CDLL("libhcruntime.so")
    handle = ctypes.c_void_p()
    status = runtime.hcStreamCreate(ctypes.byref(handle))
    assert status == 0
    try:
        stream = torch.cuda.ExternalStream(handle.value)
        with torch.cuda.stream(stream):
            yield
        stream.synchronize()
    finally:
        status = runtime.hcStreamDestroy(handle)
        assert status == 0


@pytest.mark.smoke
@pytest.mark.parametrize("other_device", [False, True])
def test_mars_paged_prefill_stream(device, implementation_index, other_device):
    if (
        device != "cuda"
        or implementation_index != 0
        or cuda_family_platform(infini.ops.FlashAttnVarlenFunc) != "mars"
    ):
        pytest.skip("requires the native Mars provider")

    if other_device and torch.cuda.device_count() < 2:
        pytest.skip("requires two Mars devices")

    # Zero logits make the two causal outputs v0 and (v0 + v1) / 2.
    # Use the second physical page to check that HPCC receives the block table.
    with _mars_stream():
        q = torch.zeros((2, 1, 64), dtype=torch.bfloat16, device=device)
        k = torch.zeros((2, 256, 1, 64), dtype=q.dtype, device=device)
        v = torch.zeros_like(k)
        v[1, 0].fill_(2)
        v[1, 1].fill_(6)
        lengths = torch.tensor([0, 2], dtype=torch.int32, device=device)
        pages = torch.tensor([[1]], dtype=torch.int32, device=device)
        out = torch.full_like(q, math.nan)
        stream = get_stream(q.device)
        caller = (q.device.index + int(other_device)) % torch.cuda.device_count()
        with torch.cuda.device(caller):
            infini.ops.flash_attn_varlen_func(
                q,
                k,
                v,
                lengths,
                lengths,
                None,
                pages,
                2,
                2,
                0.0,
                None,
                True,
                (-1, -1),
                0.0,
                False,
                False,
                out,
                None,
                None,
                stream=stream,
                implementation_index=implementation_index,
            )
            assert torch.cuda.current_device() == caller
        expected = torch.tensor([2, 4], dtype=q.dtype, device=device)
        torch.testing.assert_close(out, expected.view(2, 1, 1).expand_as(out))


@pytest.mark.parametrize("max_q,max_k", [(3, 2), (2, 257)])
def test_mars_paged_prefill_limits(device, implementation_index, max_q, max_k):
    if (
        device != "cuda"
        or implementation_index != 0
        or cuda_family_platform(infini.ops.FlashAttnVarlenFunc) != "mars"
    ):
        pytest.skip("requires the native Mars provider")

    q = torch.zeros((2, 1, 64), dtype=torch.float16, device=device)
    k = torch.zeros((2, 256, 1, 64), dtype=q.dtype, device=device)
    lengths = torch.tensor([0, 2], dtype=torch.int32, device=device)
    pages = torch.tensor([[1]], dtype=torch.int32, device=device)
    # Two physical pages, but the sequence can address only one of them.
    with pytest.raises(ValueError, match="does not support"):
        infini.ops.flash_attn_varlen_func(
            q,
            k,
            k,
            lengths,
            lengths,
            None,
            pages,
            max_q,
            max_k,
            0.0,
            None,
            True,
            (-1, -1),
            0.0,
            False,
            False,
            torch.empty_like(q),
            None,
            None,
            stream=get_stream(q.device),
            implementation_index=implementation_index,
        )
