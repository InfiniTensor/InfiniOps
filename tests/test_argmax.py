from types import SimpleNamespace

import infini.ops
import pytest
import torch

from tests.utils import get_stream


def _require_cpu_native_argmax(device, implementation_index):
    if device != "cpu" or implementation_index != 0:
        pytest.skip("test targets the native CPU argmax implementation")


class _FakeTensorView:
    """Minimal duck-typed tensor view for testing metadata and pointer guards."""

    def __init__(self, base, *, data_ptr=None, shape=None, strides=None, device=None):
        self._base = base
        self._data_ptr = base.data_ptr() if data_ptr is None else data_ptr
        self.shape = tuple(base.shape) if shape is None else shape
        self._strides = tuple(base.stride()) if strides is None else strides
        self.dtype = base.dtype
        self.device = base.device if device is None else device

    def data_ptr(self):
        return self._data_ptr

    def stride(self):
        return self._strides


@pytest.mark.parametrize(
    "dtype",
    (torch.float32, torch.float16, torch.bfloat16),
)
def test_argmax_flattened(dtype, device, implementation_index):
    if device not in ("cpu", "cuda"):
        pytest.skip("argmax requires a CPU or CUDA-family backend")

    input = torch.randn(32_003, dtype=dtype, device=device)
    input[17_391] = 100
    out = torch.full((), -1, dtype=torch.int64, device=device)

    result = infini.ops.argmax(
        input,
        None,
        False,
        out,
        stream=get_stream(input.device),
        implementation_index=implementation_index,
    )

    assert result is None
    assert out.item() == torch.argmax(input).item()


def test_argmax_non_default_stream(device, implementation_index):
    if device != "cuda":
        pytest.skip("non-default streams require a CUDA-family backend")

    input = torch.randn(32_003, dtype=torch.float16, device=device)
    input[17_391] = 100
    out = torch.full((), -1, dtype=torch.int64, device=device)
    expected = torch.argmax(input).item()
    torch.cuda.synchronize()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    # If the provider ignores the explicit stream, this delay keeps its work
    # from completing before the requested stream is synchronized.
    torch.cuda._sleep(50_000_000)
    try:
        infini.ops.argmax(
            input,
            None,
            False,
            out,
            stream=stream.cuda_stream,
            implementation_index=implementation_index,
        )
        stream.synchronize()
        with torch.cuda.stream(stream):
            actual = out.cpu().item()
        assert actual == expected
    finally:
        torch.cuda.synchronize()


@pytest.mark.parametrize(
    "shape",
    (
        (),
        (1,),
        (1, 1),
        (7,),
        (3, 5),
        (2, 3, 4),
        (2, 1, 3, 5),
    ),
)
@pytest.mark.parametrize(
    "dtype",
    (torch.float32, torch.float16, torch.bfloat16),
)
def test_argmax_cpu_shapes_and_dtypes(shape, dtype, device, implementation_index):
    if device != "cpu":
        pytest.skip("test targets CPU argmax")

    input = torch.randn(shape, dtype=dtype, device="cpu")
    out = torch.full((), -1, dtype=torch.int64, device="cpu")

    result = infini.ops.argmax(
        input,
        None,
        False,
        out,
        implementation_index=implementation_index,
    )

    assert result is None
    assert out.dtype == torch.int64
    assert out.shape == ()
    assert out.item() == torch.argmax(input).item()


@pytest.mark.parametrize(
    "values",
    (
        pytest.param([42.0], id="single_element"),
        pytest.param([-100.0, -5.5, -5.5, -20.0], id="all_negative_with_tie"),
        pytest.param([1.0, 7.0, 7.0, 7.0, 2.0], id="duplicate_max_first_index"),
        pytest.param([-0.0, 0.0], id="neg_zero_before_pos_zero"),
        pytest.param([0.0, -0.0], id="pos_zero_before_neg_zero"),
        pytest.param([float("-inf"), float("-inf")], id="all_neg_inf"),
        pytest.param([float("-inf"), -1e4, -1e3], id="neg_inf_and_finite"),
        pytest.param([1.0, float("inf"), float("inf"), 2.0], id="pos_inf_tie"),
        pytest.param([float("nan"), 1.0, float("inf")], id="nan_first"),
        pytest.param(
            [1.0, float("inf"), float("nan"), 100.0, float("nan")], id="nan_middle"
        ),
        pytest.param([1.0, float("inf"), float("nan")], id="nan_last"),
        pytest.param([1.0, -float("nan"), float("nan")], id="negative_nan_first"),
    ),
)
@pytest.mark.parametrize(
    "dtype",
    (torch.float32, torch.float16, torch.bfloat16),
)
def test_argmax_cpu_edge_values(values, dtype, device, implementation_index):
    if device != "cpu":
        pytest.skip("test targets CPU argmax")

    input = torch.tensor(values, dtype=dtype, device="cpu")
    out = torch.full((), -1, dtype=torch.int64, device="cpu")

    infini.ops.argmax(
        input,
        None,
        False,
        out,
        implementation_index=implementation_index,
    )

    assert out.item() == torch.argmax(input).item()


@pytest.mark.parametrize(
    "dtype",
    (torch.float16, torch.bfloat16),
)
def test_argmax_cpu_reduced_float_subnormals_and_nans(
    dtype, device, implementation_index
):
    if device != "cpu":
        pytest.skip("test targets CPU argmax")

    all_bits = torch.arange(-32768, 32768, dtype=torch.int16).view(dtype)
    non_nan_values = all_bits[~torch.isnan(all_bits)].contiguous()
    finite_values = all_bits[torch.isfinite(all_bits)].contiguous()
    negative_values = finite_values[finite_values < 0].contiguous()
    out = torch.full((), -1, dtype=torch.int64, device="cpu")

    for candidate in (
        non_nan_values,
        non_nan_values.flip(0).contiguous(),
        finite_values,
        finite_values.flip(0).contiguous(),
        negative_values,
        negative_values.flip(0).contiguous(),
        all_bits.contiguous(),
        all_bits.flip(0).contiguous(),
    ):
        out.fill_(-1)
        infini.ops.argmax(
            candidate,
            None,
            False,
            out,
            implementation_index=implementation_index,
        )
        assert out.item() == torch.argmax(candidate).item()


@pytest.mark.parametrize(
    "dtype",
    (torch.float32, torch.float16, torch.bfloat16),
)
def test_argmax_cpu_large_input(dtype, device, implementation_index):
    if device != "cpu":
        pytest.skip("test targets CPU argmax")

    input = torch.randn(1_000_003, dtype=dtype, device="cpu")
    input[731_917] = 1000.0
    input[912_345] = 1000.0
    out = torch.full((), -1, dtype=torch.int64, device="cpu")

    infini.ops.argmax(
        input,
        None,
        False,
        out,
        implementation_index=implementation_index,
    )

    assert out.item() == 731_917
    assert out.item() == torch.argmax(input).item()


def test_argmax_cpu_default_dispatch_and_adjacent_storage(device, implementation_index):
    _require_cpu_native_argmax(device, implementation_index)

    storage = torch.zeros(4, dtype=torch.int64, device="cpu")
    input = storage.view(torch.float32)[:6]
    input.copy_(torch.tensor([1.0, 2.0, 9.0, 9.0, 5.0, 6.0], dtype=torch.float32))
    out = storage[3]
    out.fill_(-1)

    infini.ops.argmax(input, None, False, out)

    assert out.item() == 2
    assert out.item() == torch.argmax(input).item()


def test_argmax_cpu_size_one_arbitrary_stride(device, implementation_index):
    _require_cpu_native_argmax(device, implementation_index)

    backing = torch.tensor([1.0, 9.0, 4.0, 9.0], dtype=torch.float32, device="cpu")
    input = backing.as_strided((1, 4), (0, 1))
    out = torch.full((), -1, dtype=torch.int64, device="cpu")

    infini.ops.argmax(
        input, None, False, out, implementation_index=implementation_index
    )

    assert out.item() == 1
    assert out.item() == torch.argmax(input).item()


@pytest.mark.parametrize(
    "input_factory, dim, keepdim, out_factory",
    (
        pytest.param(
            lambda: torch.empty((0,), dtype=torch.float32),
            None,
            False,
            lambda: torch.full((), -1, dtype=torch.int64),
            id="empty_1d",
        ),
        pytest.param(
            lambda: torch.empty((2, 0, 3), dtype=torch.float32),
            None,
            False,
            lambda: torch.full((), -1, dtype=torch.int64),
            id="empty_3d",
        ),
        pytest.param(
            lambda: torch.randn(8, dtype=torch.float32),
            0,
            False,
            lambda: torch.full((), -1, dtype=torch.int64),
            id="dim_0",
        ),
        pytest.param(
            lambda: torch.randn(8, dtype=torch.float32),
            -1,
            False,
            lambda: torch.full((), -1, dtype=torch.int64),
            id="dim_neg1",
        ),
        pytest.param(
            lambda: torch.randn(3, 4, dtype=torch.float32),
            1,
            False,
            lambda: torch.full((3,), -1, dtype=torch.int64),
            id="dim_1_2d",
        ),
        pytest.param(
            lambda: torch.randn(8, dtype=torch.float32),
            None,
            True,
            lambda: torch.full((), -1, dtype=torch.int64),
            id="keepdim_true_scalar_out",
        ),
        pytest.param(
            lambda: torch.randn(8, dtype=torch.float32),
            None,
            True,
            lambda: torch.full((1,), -1, dtype=torch.int64),
            id="keepdim_true_1d_out",
        ),
        pytest.param(
            lambda: torch.randn(8, dtype=torch.float32),
            None,
            False,
            lambda: torch.full((1,), -1, dtype=torch.int64),
            id="out_shape_1d",
        ),
        pytest.param(
            lambda: torch.randn(8, dtype=torch.float32),
            None,
            False,
            lambda: torch.full((1, 1), -1, dtype=torch.int64),
            id="out_shape_2d",
        ),
        pytest.param(
            lambda: torch.randn(8, dtype=torch.float32),
            None,
            False,
            lambda: torch.full((), -1, dtype=torch.int32),
            id="out_dtype_int32",
        ),
        pytest.param(
            lambda: torch.randn(8, dtype=torch.float64),
            None,
            False,
            lambda: torch.full((), -1, dtype=torch.int64),
            id="input_dtype_float64",
        ),
        pytest.param(
            lambda: torch.arange(8, dtype=torch.int32),
            None,
            False,
            lambda: torch.full((), -1, dtype=torch.int64),
            id="input_dtype_int32",
        ),
        pytest.param(
            lambda: torch.randn(4, 5, dtype=torch.float32).t(),
            None,
            False,
            lambda: torch.full((), -1, dtype=torch.int64),
            id="non_contiguous_transposed",
        ),
        pytest.param(
            lambda: torch.randn(16, dtype=torch.float32)[::2],
            None,
            False,
            lambda: torch.full((), -1, dtype=torch.int64),
            id="non_contiguous_step2",
        ),
        pytest.param(
            lambda: torch.randn(3, 8, dtype=torch.float32)[:, :5],
            None,
            False,
            lambda: torch.full((), -1, dtype=torch.int64),
            id="non_contiguous_sliced",
        ),
        pytest.param(
            lambda: torch.randn(4, dtype=torch.float32).as_strided((3, 4), (0, 1)),
            None,
            False,
            lambda: torch.full((), -1, dtype=torch.int64),
            id="non_contiguous_broadcast",
        ),
    ),
)
def test_argmax_cpu_rejects_unsupported_inputs(
    input_factory, dim, keepdim, out_factory, device, implementation_index
):
    _require_cpu_native_argmax(device, implementation_index)

    input = input_factory()
    out = out_factory()

    with pytest.raises(ValueError):
        infini.ops.argmax(
            input, dim, keepdim, out, implementation_index=implementation_index
        )

    assert torch.all(out == -1)


def test_argmax_cpu_rejects_overlapping_storage(device, implementation_index):
    _require_cpu_native_argmax(device, implementation_index)

    # Warm the operator cache with a valid call sharing identical metadata so
    # subsequent overlapping calls exercise the cached `operator()` path too.
    disjoint_input = torch.randn(6, dtype=torch.float32, device="cpu")
    disjoint_out = torch.full((), -1, dtype=torch.int64, device="cpu")
    infini.ops.argmax(
        disjoint_input,
        None,
        False,
        disjoint_out,
        implementation_index=implementation_index,
    )
    assert disjoint_out.item() == torch.argmax(disjoint_input).item()

    storage = torch.empty(4, dtype=torch.int64, device="cpu")
    storage.view(torch.float32).copy_(
        torch.tensor([1.0, 2.0, 9.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=torch.float32)
    )
    before = storage.clone()
    exact_input = storage.view(torch.float32)[:6]
    exact_out = storage[0]

    with pytest.raises(ValueError):
        infini.ops.argmax(
            exact_input,
            None,
            False,
            exact_out,
            implementation_index=implementation_index,
        )

    assert torch.equal(storage, before)

    partial_low_input = storage.view(torch.float32)[1:7]
    partial_low_out = storage[0]

    with pytest.raises(ValueError):
        infini.ops.argmax(
            partial_low_input,
            None,
            False,
            partial_low_out,
            implementation_index=implementation_index,
        )

    assert torch.equal(storage, before)

    partial_high_input = storage.view(torch.float32)[1:7]
    partial_high_out = storage[3]

    with pytest.raises(ValueError):
        infini.ops.argmax(
            partial_high_input,
            None,
            False,
            partial_high_out,
            implementation_index=implementation_index,
        )

    assert torch.equal(storage, before)

    # Verify a fresh (uncached) shape also rejects overlap during construction.
    infini.ops.Argmax.clear_cache()
    fresh_storage = torch.empty(5, dtype=torch.int64, device="cpu")
    fresh_storage.view(torch.float32).copy_(torch.arange(1, 11, dtype=torch.float32))
    fresh_before = fresh_storage.clone()
    fresh_input = fresh_storage.view(torch.float32)[:9]
    fresh_out = fresh_storage[2]

    with pytest.raises(ValueError):
        infini.ops.argmax(
            fresh_input,
            None,
            False,
            fresh_out,
            implementation_index=implementation_index,
        )

    assert torch.equal(fresh_storage, fresh_before)


def test_argmax_cpu_rejects_device_mismatch_and_invalid_pointers(
    device, implementation_index
):
    _require_cpu_native_argmax(device, implementation_index)

    input = torch.randn(8, dtype=torch.float32, device="cpu")
    out = torch.full((), -1, dtype=torch.int64, device="cpu")

    mismatched_index_out = _FakeTensorView(
        out, device=SimpleNamespace(type="cpu", index=1)
    )

    with pytest.raises(ValueError):
        infini.ops.argmax(
            input,
            None,
            False,
            mismatched_index_out,
            implementation_index=implementation_index,
        )

    null_input = _FakeTensorView(input, data_ptr=0)

    with pytest.raises(ValueError):
        infini.ops.argmax(
            null_input, None, False, out, implementation_index=implementation_index
        )

    null_out = _FakeTensorView(out, data_ptr=0)

    with pytest.raises(ValueError):
        infini.ops.argmax(
            input, None, False, null_out, implementation_index=implementation_index
        )

    misaligned_input = _FakeTensorView(input, data_ptr=input.data_ptr() + 1)

    with pytest.raises(ValueError):
        infini.ops.argmax(
            misaligned_input,
            None,
            False,
            out,
            implementation_index=implementation_index,
        )

    misaligned_out = _FakeTensorView(out, data_ptr=out.data_ptr() + 1)

    with pytest.raises(ValueError):
        infini.ops.argmax(
            input,
            None,
            False,
            misaligned_out,
            implementation_index=implementation_index,
        )

    negative_stride_input = _FakeTensorView(input, strides=(-1,))

    with pytest.raises(ValueError):
        infini.ops.argmax(
            negative_stride_input,
            None,
            False,
            out,
            implementation_index=implementation_index,
        )

    malformed_out_strides = _FakeTensorView(out, strides=(1,))

    with pytest.raises(ValueError):
        infini.ops.argmax(
            input,
            None,
            False,
            malformed_out_strides,
            implementation_index=implementation_index,
        )

    meta_out = torch.empty((), dtype=torch.int64, device="meta")

    with pytest.raises(ValueError):
        infini.ops.argmax(
            input, None, False, meta_out, implementation_index=implementation_index
        )

    if torch.cuda.is_available():
        cuda_out = torch.full((), -1, dtype=torch.int64, device="cuda")

        with pytest.raises(ValueError):
            infini.ops.argmax(
                input,
                None,
                False,
                cuda_out,
                implementation_index=implementation_index,
            )

    assert out.item() == -1


def test_argmax_cpu_operator_reuse_rejects_changed_metadata(
    device, implementation_index
):
    _require_cpu_native_argmax(device, implementation_index)

    input = torch.tensor([1.0, 4.0, 2.0, 4.0], dtype=torch.float32, device="cpu")
    out = torch.full((), -1, dtype=torch.int64, device="cpu")
    op = infini.ops.Argmax(input, None, False, out)

    op(input, None, False, out)
    assert out.item() == 1

    with pytest.raises(ValueError):
        op(torch.randn(5, dtype=torch.float32), None, False, out)

    with pytest.raises(ValueError):
        op(input.to(torch.float16), None, False, out)

    with pytest.raises(ValueError):
        op(input, 0, False, out)

    with pytest.raises(ValueError):
        op(input, None, True, out)

    with pytest.raises(ValueError):
        op(input, None, False, torch.full((1,), -1, dtype=torch.int64))

    with pytest.raises(ValueError):
        op(
            input,
            None,
            False,
            _FakeTensorView(out, device=SimpleNamespace(type="cpu", index=1)),
        )

    assert out.item() == 1
