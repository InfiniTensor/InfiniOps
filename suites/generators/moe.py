"""Shared fixtures. Expected values are independent of the tested kernels."""


def first_column(*weights):
    """One 8x8 matrix per weight, with a single active input channel."""
    return [x for w in weights for _ in range(8) for x in [w] + [0] * 7]


def diagonal(*weights):
    return [w if i == j else 0 for w in weights for i in range(8) for j in range(8)]


def moe_fused_dense():
    return {
        "contract": 'infini.moe_fused_dense@1:RoutedSwiGLU.OptionalBiases.out',
        "component": {
            "header": 'infini/ops/testing/tensor_cases.h',
            "fixture": 'testing::TensorCases',
            "runner": 'testing::run_nvidia_tensor_cases',
            "device": 'nvidia',
            "format": 'tensor_cases',
            "context_setup": 'testing::provide_nvidia_test_workspace',
        },
        "cases": [
            {
                "name": 'float16_prefill',
                "output": {
                    "values": [-37] * 16,
                    "shape": [2, 8],
                    "dtype": 'float16',
                    "expected": [
                        0.357177734375, 0.357177734375, 0.357177734375, 0.357177734375, 0.357177734375,
                        0.357177734375, 0.357177734375, 0.357177734375, 2.0234375, 2.0234375, 2.0234375,
                        2.0234375, 2.0234375, 2.0234375, 2.0234375, 2.0234375,
                    ],
                    "atol": 0,
                },
                "hidden": {
                    "values": [1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0],
                    "shape": [2, 8],
                    "dtype": 'float16',
                },
                "w13": {"values": first_column(1, 0.5, 2, 1.0), "shape": [2, 16, 8], "dtype": 'float16'},
                "w2": {"values": diagonal(0.5, 0.5), "shape": [2, 8, 8], "dtype": 'float16'},
                "weights": {"values": [0.25, 0.75, 0.625, 0.375], "shape": [2, 2], "dtype": 'float32'},
                "ids": {"values": [1, 0, 0, 1], "shape": [2, 2], "dtype": 'int32'},
                "sorted": {"values": [1, 2, 4, 4, 0, 3, 4, 4, 4, 4], "shape": [10], "dtype": 'int32'},
                "experts": {"values": [0, 1, -1], "shape": [3], "dtype": 'int32'},
                "total": {"values": [8], "shape": [1], "dtype": 'int32'},
                "bias1": None,
                "bias2": None,
                "attributes": {"block_size": 4},
            },
            {
                "name": 'float16_decode_bias',
                "output": {
                    "values": [-37] * 8,
                    "shape": [1, 8],
                    "dtype": 'float16',
                    "expected": [0.515625] * 8,
                    "atol": 0,
                },
                "hidden": {"values": [1, 0, 0, 0, 0, 0, 0, 0], "shape": [1, 8], "dtype": 'float16'},
                "w13": {"values": first_column(1, 0.5, 2, 1.0), "shape": [2, 16, 8], "dtype": 'float16'},
                "w2": {"values": diagonal(0.5, 0.5), "shape": [2, 8, 8], "dtype": 'float16'},
                "weights": {"values": [0.25, 0.75], "shape": [1, 2], "dtype": 'float32'},
                "ids": {"values": [1, 0], "shape": [1, 2], "dtype": 'int32'},
                "sorted": {"values": [1, 2, 2, 2, 0, 2, 2, 2], "shape": [8], "dtype": 'int32'},
                "experts": {"values": [0, 1], "shape": [2], "dtype": 'int32'},
                "total": {"values": [8], "shape": [1], "dtype": 'int32'},
                "bias1": {
                    "values": [
                        0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, -0.125, -0.125, -0.125, -0.125, -0.125,
                        -0.125, -0.125, -0.125, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, -0.125, -0.125,
                        -0.125, -0.125, -0.125, -0.125, -0.125, -0.125,
                    ],
                    "shape": [2, 16],
                    "dtype": 'float16',
                },
                "bias2": {
                    "values": [
                        0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.25, 0.25, 0.25, 0.25, 0.25,
                        0.25, 0.25, 0.25,
                    ],
                    "shape": [2, 8],
                    "dtype": 'float16',
                },
                "attributes": {"block_size": 4},
            },
            {
                "name": 'bfloat16_prefill_bias',
                "output": {
                    "values": [-37] * 16,
                    "shape": [2, 8],
                    "dtype": 'bfloat16',
                    "expected": [
                        0.515625, 0.515625, 0.515625, 0.515625, 0.515625, 0.515625, 0.515625, 0.515625, 2.203125,
                        2.203125, 2.203125, 2.203125, 2.203125, 2.203125, 2.203125, 2.203125,
                    ],
                    "atol": 0,
                },
                "hidden": {
                    "values": [1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0],
                    "shape": [2, 8],
                    "dtype": 'bfloat16',
                },
                "w13": {"values": first_column(1, 0.5, 2, 1.0), "shape": [2, 16, 8], "dtype": 'bfloat16'},
                "w2": {"values": diagonal(0.5, 0.5), "shape": [2, 8, 8], "dtype": 'bfloat16'},
                "weights": {"values": [0.25, 0.75, 0.625, 0.375], "shape": [2, 2], "dtype": 'float32'},
                "ids": {"values": [1, 0, 0, 1], "shape": [2, 2], "dtype": 'int32'},
                "sorted": {"values": [1, 2, 0, 3], "shape": [4], "dtype": 'int32'},
                "experts": {"values": [0, 0, 1, 1], "shape": [4], "dtype": 'int32'},
                "total": {"values": [4], "shape": [1], "dtype": 'int32'},
                "bias1": {
                    "values": [
                        0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, -0.125, -0.125, -0.125, -0.125, -0.125,
                        -0.125, -0.125, -0.125, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, -0.125, -0.125,
                        -0.125, -0.125, -0.125, -0.125, -0.125, -0.125,
                    ],
                    "shape": [2, 16],
                    "dtype": 'bfloat16',
                },
                "bias2": {
                    "values": [
                        0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.25, 0.25, 0.25, 0.25, 0.25,
                        0.25, 0.25, 0.25,
                    ],
                    "shape": [2, 8],
                    "dtype": 'bfloat16',
                },
                "attributes": {"block_size": 1},
            },
        ],
    }


def deepseek_moe():
    return {
        "contract": 'infini.deepseek_moe@1:RoutedSeparateExperts.out',
        "component": {
            "header": 'infini/ops/testing/tensor_cases.h',
            "fixture": 'testing::TensorCases',
            "runner": 'testing::run_nvidia_tensor_cases',
            "device": 'nvidia',
            "format": 'tensor_cases',
            "context_setup": 'testing::provide_nvidia_test_workspace',
        },
        "cases": [
            {
                "name": 'fp16_weighted_activation',
                "output": {
                    "values": [-37] * 10,
                    "shape": [1, 8],
                    "dtype": 'float16',
                    "expected": [
                        0.357421875, 0.357421875, 0.357421875, 0.357421875, 0.357421875, 0.357421875, 0.357421875,
                        0.357421875, -37, -37,
                    ],
                    "atol": 0,
                },
                "hidden": {"values": [1, 0, 0, 0, 0, 0, 0, 0], "shape": [1, 8], "dtype": 'float16'},
                "ids": {"values": [1, 0], "shape": [1, 2], "dtype": 'int32'},
                "weights": {"values": [0.25, 0.75], "shape": [1, 2], "dtype": 'float32'},
                "gate": [
                    {"values": first_column(1), "shape": [8, 8], "dtype": 'float16'},
                    {"values": first_column(2), "shape": [8, 8], "dtype": 'float16'},
                ],
                "up": [
                    {"values": first_column(0.5), "shape": [8, 8], "dtype": 'float16'},
                    {"values": first_column(1.0), "shape": [8, 8], "dtype": 'float16'},
                ],
                "down": [
                    {"values": diagonal(0.5), "shape": [8, 8], "dtype": 'float16'},
                    {"values": diagonal(0.5), "shape": [8, 8], "dtype": 'float16'},
                ],
                "attributes": {},
            },
            {
                "name": 'bf16_two_token_single_route',
                "output": {
                    "values": [-37] * 18,
                    "shape": [2, 8],
                    "dtype": 'bfloat16',
                    "expected": [
                        0.09130859375, 0.09130859375, 0.09130859375, 0.09130859375, 0.09130859375, 0.09130859375,
                        0.09130859375, 0.09130859375, 2.953125, 2.953125, 2.953125, 2.953125, 2.953125, 2.953125,
                        2.953125, 2.953125, -37, -37,
                    ],
                    "atol": 0,
                },
                "hidden": {
                    "values": [1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0],
                    "shape": [2, 8],
                    "dtype": 'bfloat16',
                },
                "ids": {"values": [0, 1], "shape": [2, 1], "dtype": 'int32'},
                "weights": {"values": [0.5, 0.75], "shape": [2, 1], "dtype": 'float32'},
                "gate": [
                    {"values": first_column(1), "shape": [8, 8], "dtype": 'bfloat16'},
                    {"values": first_column(2), "shape": [8, 8], "dtype": 'bfloat16'},
                ],
                "up": [
                    {"values": first_column(0.5), "shape": [8, 8], "dtype": 'bfloat16'},
                    {"values": first_column(1.0), "shape": [8, 8], "dtype": 'bfloat16'},
                ],
                "down": [
                    {"values": diagonal(0.5), "shape": [8, 8], "dtype": 'bfloat16'},
                    {"values": diagonal(0.5), "shape": [8, 8], "dtype": 'bfloat16'},
                ],
                "attributes": {},
            },
            {
                "name": 'zero_tokens_preserve_guards',
                "output": {
                    "values": [-37, -37],
                    "shape": [0, 8],
                    "dtype": 'float16',
                    "expected": [-37, -37],
                    "atol": 0,
                },
                "hidden": {"values": [], "shape": [0, 8], "dtype": 'float16'},
                "ids": {"values": [], "shape": [0, 2], "dtype": 'int32'},
                "weights": {"values": [], "shape": [0, 2], "dtype": 'float32'},
                "gate": [
                    {"values": first_column(1), "shape": [8, 8], "dtype": 'float16'},
                    {"values": first_column(2), "shape": [8, 8], "dtype": 'float16'},
                ],
                "up": [
                    {"values": first_column(0.5), "shape": [8, 8], "dtype": 'float16'},
                    {"values": first_column(1.0), "shape": [8, 8], "dtype": 'float16'},
                ],
                "down": [
                    {"values": diagonal(0.5), "shape": [8, 8], "dtype": 'float16'},
                    {"values": diagonal(0.5), "shape": [8, 8], "dtype": 'float16'},
                ],
                "attributes": {},
            },
        ],
    }


def build_suites():
    return {
        "moe_fused_dense": moe_fused_dense(),
        "deepseek_moe": deepseek_moe(),
    }
