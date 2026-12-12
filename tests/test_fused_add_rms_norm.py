import infini.ops
import pytest
import torch

from tests.utils import clone_strided, cuda_family_platform, get_stream, randn_strided

_TEST_CASES = (
    ((1, 4), None, None),
    ((2, 4), None, None),
    ((2, 2, 4), None, None),
    ((2, 2, 4), (16, 8, 1), None),
    ((2, 2, 2, 8), None, None),
    ((16, 2048), None, None),
    ((3, 512), None, None),
    ((3, 1032), (1040, 1), (1048, 1)),
    ((3, 4104), None, None),
    ((3, 6656), None, None),
    ((3, 16400), None, None),
    ((3, 32768), None, None),
    ((3, 32776), None, None),
    ((32, 4096), None, None),
    ((3, 4096), (4104, 1), (4112, 1)),
    ((3, 4096), (4097, 1), (4099, 1)),
    ((8, 4096), None, None),
    ((32, 8192), None, None),
    ((2, 3, 8192), (24600, 8200, 1), (24624, 8208, 1)),
    ((2, 8192), (8193, 1), (8197, 1)),
    ((15, 3584), None, None),
    ((3, 1536), None, None),
    ((3, 2560), None, None),
    ((3, 3072), None, None),
    ((3, 5120), None, None),
    ((3, 6656), None, None),
    ((3, 7168), None, None),
    ((3, 12288), None, None),
    ((3, 16384), None, None),
    ((3, 32768), None, None),
    ((3, 16400), None, None),  # Partially filled final register tile.
    ((3, 1032), None, None),  # Aligned packs but not a whole number of warps.
    ((3, 1028), None, None),  # FP32 packs, half/BF16 scalar fallback.
    ((2, 32769), None, None),
    ((2, 3, 4, 128), (3072, 1024, 256, 1), (3840, 1280, 320, 1)),
    ((1, 4096), None, None),
    ((128, 4096), None, None),
    ((129, 4096), None, None),
    ((4, 4096), (4104, 1), (4112, 1)),
    ((4, 4096), (4097, 1), (4099, 1)),
)


@pytest.mark.parametrize(
    "shape, input_strides, residual_strides",
    _TEST_CASES,
)
@pytest.mark.parametrize("has_weight", (False, True))
@pytest.mark.parametrize("epsilon", (1e-6, 1e-5))
@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    (
        (torch.float32, 1e-4, 1e-4),
        (torch.float16, 1e-2, 1e-2),
        (torch.bfloat16, 2e-2, 1e-2),
    ),
)
def test_fused_add_rms_norm(
    shape,
    input_strides,
    residual_strides,
    has_weight,
    epsilon,
    implementation_index,
    dtype,
    device,
    rtol,
    atol,
):
    if implementation_index == 9 and shape[-1] > 1024:
        pytest.skip("NineToothed FusedAddRmsNorm is a row fast path")

    if (
        device == "cuda"
        and cuda_family_platform(infini.ops.FusedAddRmsNorm) == "kunlun"
    ):
        pytest.skip(
            "kunlun FusedAddRmsNorm output is not stable when torch_xmlir "
            "kernels precede it in the same process (cross-runtime stream "
            "ordering); the InfiniLM runtime path orders correctly. "
            "Investigation tracked with the performance PR follow-up."
        )

    input = randn_strided(shape, input_strides, dtype=dtype, device=device)
    residual = randn_strided(shape, residual_strides, dtype=dtype, device=device)
    weight = torch.randn(shape[-1], dtype=dtype, device=device) if has_weight else None
    expected_input = clone_strided(input)
    expected_residual = clone_strided(residual)

    _torch_fused_add_rms_norm(
        expected_input,
        expected_residual,
        weight,
        epsilon,
    )
    result = infini.ops.fused_add_rms_norm(
        input,
        residual,
        weight,
        epsilon,
        implementation_index=implementation_index,
        stream=get_stream(input.device),
    )

    assert result is None
    torch.testing.assert_close(input, expected_input, rtol=rtol, atol=atol)
    torch.testing.assert_close(residual, expected_residual, rtol=rtol, atol=atol)


@pytest.mark.parametrize("width", (4, 8, 16, 128))
@pytest.mark.parametrize("has_weight", (False, True))
def test_fused_add_rms_norm_repeated_shape(
    device,
    implementation_index,
    width,
    has_weight,
):
    if device != "npu" or implementation_index != 0:
        pytest.skip("Ascend native repeated-call regression")

    for value in (0.25, 0.75):
        input = torch.full((2, 2, width), value, dtype=torch.float16, device=device)
        residual = torch.full_like(input, 0.5)
        weight = (
            torch.full((width,), 0.75, dtype=torch.float16, device=device)
            if has_weight
            else None
        )
        expected_input = input.clone()
        expected_residual = residual.clone()
        _torch_fused_add_rms_norm(expected_input, expected_residual, weight, 1e-6)
        infini.ops.fused_add_rms_norm(
            input,
            residual,
            weight,
            1e-6,
            implementation_index=implementation_index,
            stream=get_stream(input.device),
        )
        torch.testing.assert_close(
            input.cpu(), expected_input.cpu(), rtol=1e-2, atol=1e-2
        )
        torch.testing.assert_close(
            residual.cpu(), expected_residual.cpu(), rtol=0, atol=0
        )


@pytest.mark.parametrize("offsets", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_storage_offsets(device, implementation_index, offsets, dtype):
    if implementation_index == 9:
        pytest.skip("NineToothed FusedAddRmsNorm does not support width 8192")

    # Identical shape/strides can hit the same descriptor cache entry even
    # when a particular call has an unaligned data pointer.
    def view(rows, offset):
        return torch.randn(rows * 8192 + 1, dtype=dtype, device=device)[
            offset : offset + rows * 8192
        ].view(rows, 8192)

    x, residual = view(2, offsets[0]), view(2, offsets[1])
    weight = view(1, offsets[2]).flatten()
    expected_x, expected_residual = x.clone(), residual.clone()
    _torch_fused_add_rms_norm(expected_x, expected_residual, weight, 1e-6)
    infini.ops.fused_add_rms_norm(
        x,
        residual,
        weight,
        1e-6,
        implementation_index=implementation_index,
        stream=get_stream(x.device),
    )
    torch.testing.assert_close(residual, expected_residual, atol=0, rtol=0)
    torch.testing.assert_close(x, expected_x, atol=1e-2, rtol=2e-2)


@pytest.mark.parametrize("rows,offset", [(2048, 0), (2, 1)])
def test_fused_add_rms_norm_bf16_prefill_and_offset(
    rows, offset, device, implementation_index
):
    if implementation_index != 0:
        pytest.skip("native provider regression")
    shape = (rows, 4096)
    dtype = torch.bfloat16
    # A sliced base pointer can be unaligned even when the row pitch is aligned.
    x = torch.randn(rows * 4096 + offset, device=device, dtype=dtype)[offset:].view(
        shape
    )
    r = torch.randn_like(x)
    w = torch.randn(4096 + offset, device=device, dtype=dtype)[offset:]
    expected_x, expected_r = x.clone(), r.clone()
    _torch_fused_add_rms_norm(expected_x, expected_r, w, 1e-6)
    infini.ops.fused_add_rms_norm(
        x,
        r,
        w,
        1e-6,
        implementation_index=implementation_index,
        stream=get_stream(x.device),
    )
    torch.testing.assert_close(r, expected_r, atol=0, rtol=0)
    torch.testing.assert_close(x, expected_x, atol=1e-2, rtol=2e-2)


def _torch_fused_add_rms_norm(input, residual, weight, epsilon):
    summed = (input.to(torch.float32) + residual.to(torch.float32)).to(input.dtype)
    variance = summed.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
    normalized = summed.to(torch.float32) * torch.rsqrt(variance + epsilon)

    if weight is not None:
        normalized *= weight.to(torch.float32)

    residual.copy_(summed)
    input.copy_(normalized.to(input.dtype))


def test_benchmark_fused_add_rms_norm(request, device, implementation_index):
    if not request.config.getoption("--benchmark"):
        pytest.skip("pass --benchmark to time in-place fused RMSNorm")

    from torch.utils.benchmark import Timer

    rows = 32
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for width in (
            64,
            128,
            256,
            384,
            512,
            768,
            1024,
            2048,
            3584,
            4096,
            7168,
            8192,
            16384,
        ):
            if implementation_index == 9 and width > 1024:
                continue
            x = torch.randn(rows, width, device=device, dtype=dtype)
            r, w = torch.randn_like(x), torch.randn_like(x[0])
            stream = get_stream(x.device)
            expected_x, expected_r = x.clone(), r.clone()
            _torch_fused_add_rms_norm(expected_x, expected_r, w, 1e-6)
            op = infini.ops.fused_add_rms_norm
            args = (x, r, w, 1e-6)
            kwargs = dict(implementation_index=implementation_index, stream=stream)
            op(*args, **kwargs)
            torch.testing.assert_close(x, expected_x)
            torch.testing.assert_close(r, expected_r)
            measurement = Timer(
                stmt="op(*args, **kwargs)",
                globals={"op": op, "args": args, "kwargs": kwargs},
            ).blocked_autorange(min_run_time=0.2)
            print(
                f"FUSED_RMS rows={rows} width={width} dtype={dtype} "
                f"median_us={measurement.median * 1e6:.4f} "
                f"iqr_us={measurement.iqr * 1e6:.4f}",
                flush=True,
            )
