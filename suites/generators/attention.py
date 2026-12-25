"""Shared fixtures. Expected values are independent of the tested kernels."""


def heads(*values):
    """Each constant head spans 32 lanes, including explicit masked outputs."""
    return [value for value in values for _ in range(32)]


def attention_with_kv_cache():
    return [
        {
            "name": 'fp16_gqa_device_lengths',
            "q": {"values": [0] * 128, "shape": [2, 1, 2, 32], "dtype": 'float16'},
            "k_cache": {
                "values": heads(1, 3, 7, 9, 2, 4, 6, 8),
                "shape": [2, 4, 1, 32],
                "dtype": 'float16',
                "expected": heads(1, 3, 7, 9, 2, 4, 6, 8),
                "atol": 0,
            },
            "v_cache": {
                "values": heads(1, 3, 7, 9, 2, 4, 6, 8),
                "shape": [2, 4, 1, 32],
                "dtype": 'float16',
                "expected": heads(1, 3, 7, 9, 2, 4, 6, 8),
                "atol": 0,
            },
            "out": {
                "values": [-37] * 128,
                "shape": [2, 1, 2, 32],
                "dtype": 'float16',
                "expected": heads(2.0, 2.0, 4.0, 4.0),
                "atol": 0.002,
            },
            "cache_seqlens": {"values": [2, 3], "shape": [2], "dtype": 'int32'},
            "block_table": None,
            "k": None,
            "v": None,
            "rotary_cos": None,
            "rotary_sin": None,
            "cache_batch_idx": None,
            "cache_leftpad": None,
            "alibi_slopes": None,
            "softmax_lse": None,
            "attributes": {"logical_kv_upper_bound": 3, "causal": False, "window_size": [-1, -1]},
        },
        {
            "name": 'bf16_local_masked_rows',
            "q": {"values": [0] * 384, "shape": [2, 3, 2, 32], "dtype": 'bfloat16'},
            "k_cache": {
                "values": heads(1, 3, 7, 9, 2, 4, 6, 8),
                "shape": [2, 4, 1, 32],
                "dtype": 'bfloat16',
                "expected": heads(1, 3, 7, 9, 2, 4, 6, 8),
                "atol": 0,
            },
            "v_cache": {
                "values": heads(1, 3, 7, 9, 2, 4, 6, 8),
                "shape": [2, 4, 1, 32],
                "dtype": 'bfloat16',
                "expected": heads(1, 3, 7, 9, 2, 4, 6, 8),
                "atol": 0,
            },
            "out": {
                "values": [-37] * 384,
                "shape": [2, 3, 2, 32],
                "dtype": 'bfloat16',
                "expected": heads(0, 0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 5.0, 5.0),
                "atol": 0.002,
            },
            "cache_seqlens": {"values": [2, 3], "shape": [2], "dtype": 'int32'},
            "block_table": None,
            "k": None,
            "v": None,
            "rotary_cos": None,
            "rotary_sin": None,
            "cache_batch_idx": None,
            "cache_leftpad": None,
            "alibi_slopes": None,
            "softmax_lse": None,
            "attributes": {"logical_kv_upper_bound": 3, "causal": True, "window_size": [1, 0]},
        },
        {
            "name": 'fp16_implicit_full_capacity',
            "q": {"values": [0] * 128, "shape": [2, 1, 2, 32], "dtype": 'float16'},
            "k_cache": {
                "values": heads(1, 3, 7, 9, 2, 4, 6, 8),
                "shape": [2, 4, 1, 32],
                "dtype": 'float16',
                "expected": heads(1, 3, 7, 9, 2, 4, 6, 8),
                "atol": 0,
            },
            "v_cache": {
                "values": heads(1, 3, 7, 9, 2, 4, 6, 8),
                "shape": [2, 4, 1, 32],
                "dtype": 'float16',
                "expected": heads(1, 3, 7, 9, 2, 4, 6, 8),
                "atol": 0,
            },
            "out": {
                "values": [-37] * 128,
                "shape": [2, 1, 2, 32],
                "dtype": 'float16',
                "expected": [5.0] * 128,
                "atol": 0.002,
            },
            "cache_seqlens": None,
            "block_table": None,
            "k": None,
            "v": None,
            "rotary_cos": None,
            "rotary_sin": None,
            "cache_batch_idx": None,
            "cache_leftpad": None,
            "alibi_slopes": None,
            "softmax_lse": None,
            "attributes": {"logical_kv_upper_bound": 0, "causal": False, "window_size": [-1, -1]},
        },
    ]


def flash_attn_varlen_func():
    return [
        {
            "name": 'fp16_packed_grouped_heads',
            "q": {"shape": [3, 2, 32], "dtype": 'float16', "values": [0] * 192},
            "k": {"shape": [5, 1, 32], "dtype": 'float16', "values": [0] * 160},
            "v": {"shape": [5, 1, 32], "dtype": 'float16', "values": heads(1, 2, 3, 4, 6)},
            "cu_seqlens_q": {"shape": [3], "dtype": 'int32', "values": [0, 2, 3]},
            "cu_seqlens_k": {"shape": [3], "dtype": 'int32', "values": [0, 3, 5]},
            "out": {
                "shape": [3, 2, 32],
                "dtype": 'float16',
                "values": [-37] * 192,
                "expected": heads(2, 2, 2, 2, 5, 5),
                "atol": 0.002,
            },
            "alibi_slopes": None,
            "block_table": None,
            "softmax_lse": None,
            "attributes": {"max_seqlen_q": 2, "max_seqlen_k": 3, "causal": False, "window_size": [-1, -1]},
        },
        {
            "name": 'bf16_local_causal_grouped_heads',
            "q": {"shape": [3, 2, 32], "dtype": 'bfloat16', "values": [0] * 192},
            "k": {"shape": [5, 1, 32], "dtype": 'bfloat16', "values": [0] * 160},
            "v": {"shape": [5, 1, 32], "dtype": 'bfloat16', "values": heads(1, 2, 3, 4, 6)},
            "cu_seqlens_q": {"shape": [3], "dtype": 'int32', "values": [0, 2, 3]},
            "cu_seqlens_k": {"shape": [3], "dtype": 'int32', "values": [0, 3, 5]},
            "out": {
                "shape": [3, 2, 32],
                "dtype": 'bfloat16',
                "values": [-37] * 192,
                "expected": heads(1.5, 1.5, 2.5, 2.5, 5, 5),
                "atol": 0.002,
            },
            "alibi_slopes": None,
            "block_table": None,
            "softmax_lse": None,
            "attributes": {"max_seqlen_q": 2, "max_seqlen_k": 3, "causal": True, "window_size": [1, 0]},
        },
        {
            "name": 'fp16_empty_key_sequence_zero_output',
            "q": {"shape": [3, 2, 32], "dtype": 'float16', "values": [0] * 192},
            "k": {"shape": [3, 1, 32], "dtype": 'float16', "values": [0] * 96},
            "v": {"shape": [3, 1, 32], "dtype": 'float16', "values": heads(1, 2, 3)},
            "cu_seqlens_q": {"shape": [3], "dtype": 'int32', "values": [0, 2, 3]},
            "cu_seqlens_k": {"shape": [3], "dtype": 'int32', "values": [0, 3, 3]},
            "out": {
                "shape": [3, 2, 32],
                "dtype": 'float16',
                "values": [-37] * 192,
                "expected": heads(2, 2, 2, 2, 0, 0),
                "atol": 0.002,
            },
            "alibi_slopes": None,
            "block_table": None,
            "softmax_lse": None,
            "attributes": {"max_seqlen_q": 2, "max_seqlen_k": 3, "causal": False, "window_size": [-1, -1]},
        },
    ]


def reshape_and_cache_flash():
    return [
        {
            "name": 'fp32_pitched_negative_and_untouched',
            "key": {
                "shape": [4, 2, 3],
                "dtype": 'float32',
                "strides": [19, 7, 1],
                "values": [
                    1, 2, 3, 99, 99, 99, 99, 4, 5, 6, 99, 99, 99, 99, 99, 99, 99, 99, 99, 9, 10, 11, 99, 99,
                    99, 99, 12, 13, 14, 99, 99, 99, 99, 99, 99, 99, 99, 99, 17, 18, 19, 99, 99, 99, 99, 20,
                    21, 22, 99, 99, 99, 99, 99, 99, 99, 99, 99, 25, 26, 27, 99, 99, 99, 99, 28, 29, 30,
                ],
            },
            "value": {
                "shape": [4, 2, 3],
                "dtype": 'float32',
                "strides": [23, 9, 1],
                "values": [
                    -1, -2, -3, 77, 77, 77, 77, 77, 77, -4, -5, -6, 77, 77, 77, 77, 77, 77, 77, 77, 77, 77,
                    77, -9, -10, -11, 77, 77, 77, 77, 77, 77, -12, -13, -14, 77, 77, 77, 77, 77, 77, 77, 77,
                    77, 77, 77, -17, -18, -19, 77, 77, 77, 77, 77, 77, -20, -21, -22, 77, 77, 77, 77, 77, 77,
                    77, 77, 77, 77, 77, -25, -26, -27, 77, 77, 77, 77, 77, 77, -28, -29, -30,
                ],
            },
            "slot_mapping": {"shape": [4], "dtype": 'int64', "values": [4, -1, 1, 3]},
            "key_cache": {
                "shape": [3, 2, 2, 3],
                "dtype": 'float32',
                "strides": [35, 15, 6, 1],
                "values": [-37] * 94,
                "expected": [
                    -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, 17, 18, 19,
                    -37, -37, -37, 20, 21, 22, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37,
                    -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, 25, 26, 27, -37,
                    -37, -37, 28, 29, 30, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, 1, 2, 3, -37,
                    -37, -37, 4, 5, 6, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37,
                    -37,
                ],
                "atol": 0,
            },
            "value_cache": {
                "shape": [3, 2, 2, 3],
                "dtype": 'float32',
                "strides": [39, 17, 7, 1],
                "values": [-29] * 105,
                "expected": [
                    -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -17,
                    -18, -19, -29, -29, -29, -29, -20, -21, -22, -29, -29, -29, -29, -29, -29, -29, -29, -29,
                    -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29,
                    -29, -29, -25, -26, -27, -29, -29, -29, -29, -28, -29, -30, -29, -29, -29, -29, -29, -29,
                    -29, -29, -29, -29, -29, -29, -1, -2, -3, -29, -29, -29, -29, -4, -5, -6, -29, -29, -29,
                    -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29,
                ],
                "atol": 0,
            },
            "attributes": {},
        },
        {
            "name": 'fp16_short_slot_mapping',
            "key": {
                "shape": [4, 2, 3],
                "dtype": 'float16',
                "strides": [6, 3, 1],
                "values": [1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 17, 18, 19, 20, 21, 22, 25, 26, 27, 28, 29, 30],
            },
            "value": {
                "shape": [4, 2, 3],
                "dtype": 'float16',
                "strides": [6, 3, 1],
                "values": [
                    -1, -2, -3, -4, -5, -6, -9, -10, -11, -12, -13, -14, -17, -18, -19, -20, -21, -22, -25,
                    -26, -27, -28, -29, -30,
                ],
            },
            "slot_mapping": {"shape": [3], "dtype": 'int64', "values": [5, -3, 0]},
            "key_cache": {
                "shape": [3, 2, 2, 3],
                "dtype": 'float16',
                "strides": [12, 6, 3, 1],
                "values": [-37] * 36,
                "expected": [
                    17, 18, 19, 20, 21, 22, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37,
                    -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, 1, 2, 3, 4, 5, 6,
                ],
                "atol": 0,
            },
            "value_cache": {
                "shape": [3, 2, 2, 3],
                "dtype": 'float16',
                "strides": [12, 6, 3, 1],
                "values": [-29] * 36,
                "expected": [
                    -17, -18, -19, -20, -21, -22, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29,
                    -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -1, -2, -3, -4, -5, -6,
                ],
                "atol": 0,
            },
            "attributes": {},
        },
        {
            "name": 'bf16_pitched',
            "key": {
                "shape": [4, 2, 3],
                "dtype": 'bfloat16',
                "strides": [19, 7, 1],
                "values": [
                    1, 2, 3, 99, 99, 99, 99, 4, 5, 6, 99, 99, 99, 99, 99, 99, 99, 99, 99, 9, 10, 11, 99, 99,
                    99, 99, 12, 13, 14, 99, 99, 99, 99, 99, 99, 99, 99, 99, 17, 18, 19, 99, 99, 99, 99, 20,
                    21, 22, 99, 99, 99, 99, 99, 99, 99, 99, 99, 25, 26, 27, 99, 99, 99, 99, 28, 29, 30,
                ],
            },
            "value": {
                "shape": [4, 2, 3],
                "dtype": 'bfloat16',
                "strides": [23, 9, 1],
                "values": [
                    -1, -2, -3, 77, 77, 77, 77, 77, 77, -4, -5, -6, 77, 77, 77, 77, 77, 77, 77, 77, 77, 77,
                    77, -9, -10, -11, 77, 77, 77, 77, 77, 77, -12, -13, -14, 77, 77, 77, 77, 77, 77, 77, 77,
                    77, 77, 77, -17, -18, -19, 77, 77, 77, 77, 77, 77, -20, -21, -22, 77, 77, 77, 77, 77, 77,
                    77, 77, 77, 77, 77, -25, -26, -27, 77, 77, 77, 77, 77, 77, -28, -29, -30,
                ],
            },
            "slot_mapping": {"shape": [4], "dtype": 'int64', "values": [4, 1, 5, 0]},
            "key_cache": {
                "shape": [3, 2, 2, 3],
                "dtype": 'bfloat16',
                "strides": [35, 15, 6, 1],
                "values": [-37] * 94,
                "expected": [
                    25, 26, 27, -37, -37, -37, 28, 29, 30, -37, -37, -37, -37, -37, -37, 9, 10, 11, -37, -37,
                    -37, 12, 13, 14, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37,
                    -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37,
                    -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, -37, 1, 2, 3, -37, -37,
                    -37, 4, 5, 6, -37, -37, -37, -37, -37, -37, 17, 18, 19, -37, -37, -37, 20, 21, 22,
                ],
                "atol": 0,
            },
            "value_cache": {
                "shape": [3, 2, 2, 3],
                "dtype": 'bfloat16',
                "strides": [39, 17, 7, 1],
                "values": [-29] * 105,
                "expected": [
                    -25, -26, -27, -29, -29, -29, -29, -28, -29, -30, -29, -29, -29, -29, -29, -29, -29, -9,
                    -10, -11, -29, -29, -29, -29, -12, -13, -14, -29, -29, -29, -29, -29, -29, -29, -29, -29,
                    -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29,
                    -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29, -29,
                    -29, -29, -29, -29, -29, -29, -1, -2, -3, -29, -29, -29, -29, -4, -5, -6, -29, -29, -29,
                    -29, -29, -29, -29, -17, -18, -19, -29, -29, -29, -29, -20, -21, -22,
                ],
                "atol": 0,
            },
            "attributes": {},
        },
        {
            "name": 'zero_slots_preserve_nonempty_cache',
            "key": {
                "shape": [4, 2, 3],
                "dtype": 'float32',
                "strides": [6, 3, 1],
                "values": [1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 17, 18, 19, 20, 21, 22, 25, 26, 27, 28, 29, 30],
            },
            "value": {
                "shape": [4, 2, 3],
                "dtype": 'float32',
                "strides": [6, 3, 1],
                "values": [
                    -1, -2, -3, -4, -5, -6, -9, -10, -11, -12, -13, -14, -17, -18, -19, -20, -21, -22, -25,
                    -26, -27, -28, -29, -30,
                ],
            },
            "slot_mapping": {"shape": [0], "dtype": 'int64', "values": []},
            "key_cache": {
                "shape": [3, 2, 2, 3],
                "dtype": 'float32',
                "strides": [12, 6, 3, 1],
                "values": [-37] * 36,
                "expected": [-37] * 36,
                "atol": 0,
            },
            "value_cache": {
                "shape": [3, 2, 2, 3],
                "dtype": 'float32',
                "strides": [12, 6, 3, 1],
                "values": [-29] * 36,
                "expected": [-29] * 36,
                "atol": 0,
            },
            "attributes": {},
        },
    ]


def build_cases():
    return {
        "attention_with_kv_cache": attention_with_kv_cache(),
        "flash_attn_varlen_func": flash_attn_varlen_func(),
        "reshape_and_cache_flash": reshape_and_cache_flash(),
    }
