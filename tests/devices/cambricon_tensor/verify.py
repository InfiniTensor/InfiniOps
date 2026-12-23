"""Run shared tensor operation fixtures against independently installed SDKs."""

import argparse
import itertools
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'cambricon_common'))
from verify import contiguous_strides, decode, encode, invoke


def operand(tensor, dtype):
    shape = tensor['shape']
    strides = tensor.get('strides', contiguous_strides(shape))
    values = [encode(v, dtype) for v in tensor['values']]
    return [len(shape), len(values), *shape, *strides, *values]


def logical_offsets(tensor):
    shape = tensor['shape']
    strides = tensor.get('strides', contiguous_strides(shape))
    for indices in itertools.product(*(range(n) for n in shape)):
        yield sum(x * stride for x, stride in zip(indices, strides))


def fill_variants(shared, device_cases):
    for case in shared:
        for dtype in ('f32', 'f16', 'bf16', 'i8', 'i16', 'i32', 'i64',
                      'u8', 'u16', 'u32', 'u64'):
            value = case['attributes']['value']
            out = case['out']
            for device_scalar in (False, True):
                rebound = (3 if dtype.startswith('u') else -3) if device_scalar else value
                result = list(out['values'])
                for i in logical_offsets(out):
                    result[i] = rebound
                fields = ['fill', int(device_scalar), value, *operand(out, dtype),
                          *operand({'shape': [], 'values': [value]}, dtype), encode(rebound, dtype)]
                yield case['name'], dtype, 'device_scalar' if device_scalar else 'literal', fields, \
                    [out['expected'], result], None
    for case in device_cases:
        out = case['out']
        scalar = case['value']
        dtype = {'float32': 'f32', 'float16': 'f16', 'bfloat16': 'bf16',
                 'int32': 'i32', 'int64': 'i64'}[out['dtype']]
        # Rebind a different scalar after preparation. Keep the first golden
        # byte-for-byte from the published suite.
        rebound = -scalar['values'][0] - 1
        expected = list(out['values'])
        for i in logical_offsets(out):
            expected[i] = rebound
        yield case['name'], dtype, 'device_scalar', [
            'fill', 1, 0, *operand(out, dtype), *operand(scalar, dtype), encode(rebound, dtype)
        ], [out['expected'], expected], None


def embedding_variants(shared):
    cases = list(shared)
    row = shared[0]
    cases.append({**row, 'name': 'deprecated_padding_and_gradient_flags', 'legacy_overload': 2})
    padded = {**row['out'], 'strides': [6, 3, 1], 'values': [-37] * 12, 'expected': [-37] * 12}
    for position, value in zip(logical_offsets(padded), row['out']['expected']):
        padded['expected'][position] = value
    cases.append({**row, 'name': 'noncontiguous_output_uses_bang', 'out': padded})
    renorm = {'name': 'renormalize_only_touched_rows',
              'input': {'shape': [2], 'values': [0, 0]},
              'weight': {'shape': [2, 2], 'values': [3, 4, 5, 6], 'expected': [1.5, 2, 5, 6]},
              'out': {'shape': [2, 2], 'values': [-37] * 4, 'expected': [1.5, 2, 1.5, 2]},
              'attributes': {'max_norm': 2.5}}
    cases.append(renorm)
    cases.append({**renorm, 'name': 'renormalize_then_gather_in_padded_output',
                  'out': {'shape': [2, 2], 'strides': [3, 1], 'values': [-37] * 5,
                          'expected': [1.5, 2, -37, 1.5, 2]}})
    cases.append({'name': 'scalar_index_short_overload',
                  'input': {'shape': [], 'values': [1]},
                  'weight': {'shape': [2, 2], 'values': [3, 4, 5, 6]},
                  'out': {'shape': [2], 'values': [-37, -37], 'expected': [5, 6]},
                  'attributes': {}})
    for case in cases:
        attrs = case['attributes']
        padding = attrs.get('padding_idx')
        maximum = attrs.get('max_norm')
        legacy = case.get('legacy_overload', 1 if not attrs else 0)
        for dtype in ('f32', 'f16', 'bf16'):
            for idx in ('i32', 'i64'):
                fields = ['embedding', int(idx[1:]), legacy, int(padding is not None), padding or 0,
                          int(maximum is not None), maximum or 0, attrs.get('norm_type', 2.0),
                          int(attrs.get('scale_grad_by_freq', False)), int(attrs.get('sparse', False)),
                          *operand(case['input'], idx), *operand(case['weight'], dtype), *operand(case['out'], dtype)]
                table = case['weight'].get('expected', case['weight']['values'])
                yield case['name'], dtype, idx, fields, [case['out']['expected']] * 2, [table] * 2


def rotary_fields(case, dtype, cache_dtype):
    attrs = case['attributes']
    key = case.get('key')
    return ['rotary_embedding', cache_dtype, attrs['head_size'], attrs['rope_dim_offset'],
            int(attrs['is_neox']), int(attrs['inverse']), int(key is not None),
            *operand(case['positions'], 'i64'), *operand(case['query'], dtype),
            *operand(case['cos_sin_cache'], cache_dtype),
            *(operand(key, dtype) if key is not None else []),
            *(encode(x, 'i64') for x in case.get('rebound_positions', case['positions']['values']))]


def rotary_variants(shared):
    # Two positions per batch, padded token/head/cache rows, and no key. Use
    # identity and quarter turns so the golden can use exact integer values.
    query = {'shape': [2, 2, 2, 6], 'strides': [47, 20, 8, 1], 'values': [-37] * 85}
    head_starts = [0, 8, 20, 28, 47, 55, 67, 75]
    for index, start in enumerate(head_starts):
        query['values'][start:start + 6] = list(range(1 + index, 7 + index))

    def rotate_at(positions):
        expected = list(query['values'])
        for start, position in zip(head_starts, itertools.chain.from_iterable((p, p) for p in positions)):
            if position == 1:
                x, y, z, w = expected[start + 1:start + 5]
                expected[start + 1:start + 5] = [-z, -w, x, y]
        return expected

    initial, rebound = [0, 1, 1, 0], [1, 0, 0, 1]
    batched = {'name': 'padded_batch_and_rebound_positions',
               'positions': {'shape': [2, 2], 'values': initial}, 'query': query,
               'rebound_positions': rebound,
               'cos_sin_cache': {'shape': [2, 4], 'strides': [6, 1],
                                 'values': [1, 1, 0, 0, -37, -37, 0, 0, 1, 1]},
               'attributes': shared[0]['attributes']}
    for case in shared:
        key = case.get('key')
        for dtype in ('f32', 'f16', 'bf16'):
            for cache_dtype in ('f32', 'f16', 'bf16'):
                yield case['name'], dtype, cache_dtype, rotary_fields(case, dtype, cache_dtype), \
                    [case['query']['expected']] * 2, [key['expected']] * 2 if key is not None else None
    for dtype in ('f32', 'f16', 'bf16'):
        yield batched['name'], dtype, 'f32', rotary_fields(batched, dtype, 'f32'), \
            [rotate_at(initial), rotate_at(rebound)], None


def gemm_fields(case, dtype, full_fp32=False):
    attrs = case['attributes']
    return ['gemm', int('alpha' in attrs), attrs.get('alpha', 1.0), attrs.get('trans_b', 0),
            int(full_fp32), *(field for name in ('a', 'b', 'y') for field in operand(case[name], dtype))]


def gemm_variants(shared):
    transposed, broadcast = shared
    # Keep the shared operation and oracle. The Cambricon CNNL provider accepts
    # a transposed physical view in place of the semantic transpose flag.
    b = transposed['b']
    m, n = b['shape']
    strides = contiguous_strides(b['shape'])
    scaled = {**transposed, 'attributes': {'alpha': transposed['attributes']['alpha']}}
    strided = {**scaled, 'name': 'stride_transposed_right_scaled',
               'b': {**b, 'shape': [n, m], 'strides': strides[::-1]}}
    packed = {**scaled, 'name': 'packed_right_scaled',
              'b': {'shape': [n, m], 'values': [b['values'][i * n + j] for j in range(n) for i in range(m)]}}
    for case in (strided, packed, broadcast):
        for dtype in ('f32', 'f16', 'bf16'):
            yield case['name'], dtype, 'native', gemm_fields(case, dtype), [case['y']['expected']] * 2, None


def silu_variants(shared):
    strided, empty = shared
    packed = {**strided, 'name': 'contiguous_rank_three',
              'input': {'shape': [1, *strided['input']['shape']],
                        'values': [strided['input']['values'][i] for i in logical_offsets(strided['input'])]},
              'out': {'shape': [1, *strided['out']['shape']],
                      'values': [strided['out']['values'][i] for i in logical_offsets(strided['out'])],
                      'expected': [strided['out']['expected'][i] for i in logical_offsets(strided['out'])]}}
    for case in (strided, empty, packed):
        for dtype in ('f32', 'f16', 'bf16'):
            yield case['name'], dtype, 'native', ['silu_and_mul', *operand(case['input'], dtype),
                                                *operand(case['out'], dtype)], [case['out']['expected']] * 2, None


def triangle_fields(name, source, out, diagonal, dtype='f32', shared_offset=-1):
    return [name, diagonal, shared_offset, *operand(source, dtype), *operand(out, dtype)]


def triangle_variants(name, shared):
    for case in shared:
        reference = case['out']
        offsets = list(logical_offsets(reference))
        dense = {key: [reference[key][i] for i in offsets] for key in ('values', 'expected')}
        dense['shape'] = reference['shape']
        diagonal = case['attributes']['diagonal']
        for alias in (-1, 0):
            yield case['name'].replace('padded', 'dense'), 'f32', 'in_place' if alias == 0 else 'disjoint', \
                triangle_fields(name, case['input'], dense, diagonal, shared_offset=alias), [dense['expected']] * 2, None

    rows, columns = 41, 13
    size = 2 * rows * columns
    source = {'shape': [2, rows, columns], 'values': [i % 31 - 15 for i in range(size)]}
    source['values'][0:2] = [-0.0, float('nan')]
    out = {'shape': source['shape'], 'values': [-37] * size}
    diagonal = 1 if name == 'tril' else 0
    expected = []
    for i, value in enumerate(source['values']):
        difference = i % columns - (i // columns) % rows
        keep = difference <= diagonal if name == 'tril' else difference >= diagonal
        expected.append(value if keep else 0.0)
    yield 'batched_across_kernel_tiles', 'f32', 'in_place', \
        triangle_fields(name, source, out, diagonal, shared_offset=0), [expected] * 2, None

    case = shared[0]['input']
    target = {'shape': case['shape'], 'values': [-37] * len(case['values'])}
    for d in (-(2 ** 63), 2 ** 63 - 1):
        expected = case['values'] if (d > 0) == (name == 'tril') else [0] * len(case['values'])
        yield 'int64_min' if d < 0 else 'int64_max', 'f32', 'disjoint', \
            triangle_fields(name, case, target, d), [expected] * 2, None


def fused_rms_fields(case, dtype):
    weight = case.get('weight')
    return ['fused_add_rms_norm', case['attributes']['epsilon'], int(weight is not None),
            *operand(case['input'], dtype), *operand(case['residual'], dtype),
            *(operand(weight, dtype) if weight is not None else [])]


def fused_rms_variants(shared):
    batched = {'name': 'uniform_padded_batches_with_distinct_mutation_strides',
               'input': {'shape': [2, 1, 2], 'strides': [3, 3, 1],
                         'values': [1, -1, 39, -3, 3], 'expected': [1, -1, 39, -1, 1]},
               'residual': {'shape': [2, 1, 2], 'strides': [4, 4, 1],
                            'values': [1, -1, 47, 48, 1, -1], 'expected': [2, -2, 47, 48, -2, 2]},
               'attributes': {'epsilon': 0}}
    for case in (*shared, batched):
        for dtype in ('f32', 'f16', 'bf16'):
            yield case['name'], dtype, 'native', fused_rms_fields(case, dtype), \
                [case['input']['expected']] * 2, [case['residual']['expected']] * 2


def kv_fields(case, dtype, slots, rebound, mode='auto'):
    slot_view = {**slots, 'values': slots['values'] or [-17]}
    return ['reshape_and_cache_flash', mode, *operand(case['key'], dtype), *operand(case['value'], dtype),
            *operand(slot_view, 'i64'), *operand(case['key_cache'], dtype), *operand(case['value_cache'], dtype),
            *(encode(x, 'i64') for x in (rebound or [-17]))]


def kv_reference(source, cache, slots):
    result = list(cache['values'])
    heads, width = source['shape'][1:]
    block = cache['shape'][1]
    src = source.get('strides', contiguous_strides(source['shape']))
    dst = cache.get('strides', contiguous_strides(cache['shape']))
    for token, slot in enumerate(slots):
        if slot < 0:
            continue
        block_index, page_index = divmod(slot, block)
        for head in range(heads):
            for coordinate in range(width):
                position = sum(x * stride for x, stride in zip((block_index, page_index, head, coordinate), dst))
                result[position] = source['values'][token * src[0] + head * src[1] + coordinate * src[2]]
    return result


def kv_variants(shared):
    for case in shared:
        slots = case['slot_mapping']
        pages, block = case['key_cache']['shape'][:2]
        rebound = [(slot + 1) % (pages * block) if slot >= 0 else slot for slot in slots['values']]
        dtype = {'float32': 'f32', 'float16': 'f16', 'bfloat16': 'bf16'}[case['key']['dtype']]
        expected = []
        for name in ('key', 'value'):
            source, cache = case[name], case[name+'_cache']
            if kv_reference(source, cache, slots['values']) != cache['expected']:
                raise ValueError(f'{case["name"]}: reference disagrees with shared {name} cache oracle')
            expected.append([cache['expected'], kv_reference(source, cache, rebound)])
        yield case['name'], dtype, 'native', kv_fields(case, dtype, slots, rebound), *expected


def activation_variants(name, shared):
    dtypes = ('f32', 'f16', 'bf16', 'i32', 'i64') if name == 'relu' else ('f32', 'f16', 'bf16')
    for case in shared:
        for dtype in dtypes:
            fields = [name, int(case['attributes'].get('tanh_approximation', False)), -1,
                      *operand(case['input'], dtype), *operand(case['out'], dtype)]
            yield case['name'], dtype, 'disjoint', fields, [case['out']['expected']] * 2, None
            x, y = case['input'], case['out']
            if name != 'relu' and 0 < math.prod(y['shape']) < len(y['values']):
                dense_x = {'shape': x['shape'], 'values': [x['values'][i] for i in logical_offsets(x)]}
                dense_y = {'shape': y['shape'], 'values': [y['values'][i] for i in logical_offsets(y)]}
                want = [y['expected'][i] for i in logical_offsets(y)]
                fields = [name, int(case['attributes'].get('tanh_approximation', False)), -1,
                          *operand(dense_x, dtype), *operand(dense_y, dtype)]
                yield case['name'] + '_dense', dtype, 'disjoint', fields, [want] * 2, None
    if name == 'relu':
        source = {'shape': [4], 'values': [-3, 1, -2, 4, -37]}
        out = {'shape': [4], 'values': [-37] * 4}
        fields = [name, 0, 1, *operand(source, 'f32'), *operand(out, 'f32')]
        yield 'overlapping_input_snapshot', 'f32', 'shifted', fields, [[-3, 0, 1, 0, 4]] * 2, None
        source = {'shape': [4], 'values': [-(2 ** 51), -1, 2 ** 51 + 13, 2 ** 50 + 21]}
        fields = [name, 0, -1, *operand(source, 'i64'), *operand(out, 'i64')]
        yield 'wide_signed_integer', 'i64', 'disjoint', fields, [[0, 0, *source['values'][2:]]] * 2, None
        source = {**source, 'values': [*source['values'], -37]}
        want = [source['values'][0], 0, 0, *source['values'][2:4]]
        fields = [name, 0, 1, *operand(source, 'i64'), *operand(out, 'i64')]
        yield 'wide_signed_integer_snapshot', 'i64', 'shifted', fields, [want] * 2, None
    if name == 'silu':
        case = shared[0]
        src = case['input']
        dense = {'shape': src['shape'], 'values': [src['values'][i] for i in logical_offsets(src)]}
        want = [case['out']['expected'][i] for i in logical_offsets(case['out'])]
        for dtype in ('f32', 'f16', 'bf16'):
            fields = [name, 0, 0, *operand(dense, dtype), *operand(dense, dtype)]
            yield 'exact_alias', dtype, 'in_place', fields, [want] * 2, None


def sampling_fields(case, dtype, first, second):
    out = case['out']
    output_dtype = 'i64' if out['dtype'] == 'int64' else 'i32'
    indices = case.get('indices')
    placement = 0 if not indices else 1 if indices.get('placement') == 'host' else 2
    return ['top_k_top_p_sampling_from_logits', int(output_dtype == 'i64'),
            int(case['attributes'].get('top_k_first', False)), placement, *first, *second,
            *operand(case['logits'], dtype), *operand(out, output_dtype),
            *(case['top_k']['values'][i] for i in logical_offsets(case['top_k'])),
            *(case['top_p']['values'][i] for i in logical_offsets(case['top_p'])),
            *(indices['values'] if indices else [])]


def cambricon_rng_witness(seed, offset):
    # The two equal logits contribute exactly 1+1 to the normalizer. With
    # this provider's documented uint32 mixing, sampling chooses by the high bit.
    def mix(x):
        x = ((x ^ (x >> 16)) * 0x7feb352d) & 0xffffffff
        x = ((x ^ (x >> 15)) * 0x846ca68b) & 0xffffffff
        return x ^ (x >> 16)

    return mix(seed ^ mix(offset)) >> 31


def sampling_variants(shared):
    types = {'float16': 'f16', 'bfloat16': 'bf16', 'float32': 'f32'}
    for case in shared:
        dtype = types[case['logits']['dtype']]
        state = case['invocation']['seed'], case['invocation']['offset']
        fields = sampling_fields(case, dtype, state, state)
        yield case['name'], dtype, 'native', fields, [case['out']['expected']] * 2, None

    case = {'logits': {'shape': [1, 2], 'values': [4, 4]},
            'out': {'shape': [1], 'dtype': 'int32', 'values': [-7, -7]},
            'top_k': {'shape': [1], 'values': [2]}, 'top_p': {'shape': [1], 'values': [1]},
            'attributes': {'top_k_first': True}}
    first = 42, 3
    first_token = cambricon_rng_witness(*first)
    for attribute, candidates in (
        ('seed', ((i, first[1]) for i in range(1, 128))),
        ('offset', ((first[0], i) for i in range(1, 128))),
    ):
        second = next(x for x in candidates if cambricon_rng_witness(*x) != first_token)
        fields = sampling_fields(case, 'f32', first, second)
        yield f'prepared_runtime_{attribute}', 'f32', 'native', fields, [[first_token, -7], [1 - first_token, -7]], None
    # Four equal logits give threshold 1 for top-k-first and 2 for joint
    # filtering. The chosen seed picks the second token when both survive.
    assert first_token == 1
    for order, want in ((True, 0), (False, 1)):
        filtering = {**case, 'logits': {'shape': [1, 4], 'values': [0] * 4},
                     'top_p': {'shape': [1], 'values': [0.5]}, 'attributes': {'top_k_first': order}}
        fields = sampling_fields(filtering, 'f32', first, first)
        yield 'observable_filter_order', 'f32', 'top_k_first' if order else 'joint', fields, [[want, -7]] * 2, None


def matches_output(rows, expected, dtype, op, mode, name):
    case = name.split('/')[0]
    if mode == 'legacy':
        if (case in ('sigmoid_with_strides', 'strided_output_preserves_padding') or
                (case == 'erf_with_strides' and dtype in ('f16', 'f32'))):
            # Fixed CNNL returns without writing for these views. Freeze the
            # observed storage bytes only for the old interface.
            return rows == [[encode(-37, dtype)] * len(want) for want in expected]
        if case == 'wide_signed_integer':
            return rows == [[0, 0, 13, 21]] * 2
        if case == 'wide_signed_integer_snapshot':
            return rows == [[encode(-(2 ** 51), dtype), 0, 0, 13, 21]] * 2
    if op in ('gelu', 'sigmoid', 'silu'):
        rel, absolute = {'f32': (3e-6, 3e-6), 'f16': (5e-3, 1e-3), 'bf16': (2e-2, 6e-3)}[dtype]
        return len(rows) == len(expected) and all(
            len(row) == len(want) and all(bits == encode(value, dtype) if value == -37 else
                                         math.isclose(decode(bits, dtype), value, rel_tol=rel, abs_tol=absolute)
                                         for bits, value in zip(row, want))
            for row, want in zip(rows, expected))
    if op != 'silu_and_mul' or (mode == 'modern' and dtype != 'f32'):
        return rows == [[encode(x, dtype) for x in row] for row in expected]
    # Preserve the frozen FP16 output at the two specifically observed sites.
    # The fixed kernel's intermediate arithmetic is not the modern oracle.
    frozen_fp16 = (mode == 'legacy' and dtype == 'f16' and name.split('/')[0] in
                   ('packed_gates_strided_rows', 'contiguous_rank_three'))
    rel, absolute = {'f32': (1e-6, 1e-6), 'f16': (3e-3, 1e-3), 'bf16': (2e-2, 8e-3)}[dtype]

    def matches(index, bits, value):
        if frozen_fp16 and index == 1:
            return bits == 48026
        if value == -37:
            return bits == encode(value, dtype)
        return math.isclose(decode(bits, dtype), value, rel_tol=rel, abs_tol=absolute)

    return len(rows) == len(expected) and all(
        len(row) == len(want) and all(matches(i, bits, value) for i, (bits, value) in enumerate(zip(row, want)))
        for row, want in zip(rows, expected))


def check(prefix, sdk, mode, dtype, fields, name, outputs_expected, table_expected):
    lines = invoke(prefix, sdk, mode, dtype, fields, name)
    metadata, = [list(map(int, line.split()[1:])) for line in lines if line.startswith('META ')]
    outputs = [list(map(int, line.split()[1:])) for line in lines if line.startswith('OUTPUT ')]
    auxiliary_label = {'rotary_embedding': 'KEY ', 'fused_add_rms_norm': 'RESIDUAL ',
                       'reshape_and_cache_flash': 'VALUE_CACHE '}.get(fields[0], 'TABLE ')
    tables = [list(map(int, line.split()[1:])) for line in lines if line.startswith(auxiliary_label)]
    if len(metadata) != 2 or metadata[1] != 0:
        raise ValueError(f'{name} unexpected workspace or capture metadata {metadata}')
    if fields[0] in ('rotary_embedding', 'tril', 'triu', 'fused_add_rms_norm',
                     'reshape_and_cache_flash') and metadata[0] != 0:
        raise ValueError(f'{name} unexpected workspace {metadata[0]}')
    if fields[0] == 'silu_and_mul':
        if mode == 'legacy':
            expected_workspace = int(fields[1]) * 32
        else:
            expected_workspace = 48 if name.startswith('packed_gates_strided_rows/') else 0
        if metadata[0] != expected_workspace:
            raise ValueError(f'{name} unexpected fused SiLU workspace {metadata[0]}')
    output_dtype = ('i64' if fields[1] else 'i32') if fields[0] == 'top_k_top_p_sampling_from_logits' else dtype
    if not matches_output(outputs, outputs_expected, output_dtype, fields[0], mode, name):
        raise ValueError(f'{name} output or guards differ from shared oracle: {outputs}')
    want_tables = [[encode(x, dtype) for x in row] for row in table_expected] if table_expected is not None else []
    if tables != want_tables:
        raise ValueError(f'{name} table state differs from shared oracle: {tables}')
    return {'workspace_capture': metadata, 'outputs': outputs, 'tables': tables}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('fixture', type=Path)
    parser.add_argument('--old', type=json.loads, required=True)
    parser.add_argument('--new', type=json.loads, required=True)
    parser.add_argument('--old-ops', required=True)
    parser.add_argument('--new-ops', required=True)
    parser.add_argument('--device-fill-suite', type=Path)
    parser.add_argument('--standalone', type=json.loads)
    parser.add_argument('--standalone-ops')
    args = parser.parse_args()
    data = json.loads(args.fixture.read_text(encoding='utf-8'))
    op = data['contract'].split('@', 1)[0]
    if (bool(args.standalone) != bool(args.standalone_ops) or
            (args.standalone and op not in ('infini.fill', 'infini.embedding',
                                            'infini.reshape_and_cache_flash', 'infini.tril', 'infini.triu',
                                            'infini.rotary_embedding', 'infini.silu_and_mul'))):
        parser.error('standalone consumer and SDK must be provided together for a supported contract')
    if op == 'infini.fill':
        if args.device_fill_suite is None:
            raise ValueError('Fill requires the published device-scalar suite')
        device_suite = json.loads(args.device_fill_suite.read_text(encoding='utf-8'))
        if (device_suite['contract'] != 'infini.fill@1:DeviceScalar.out' or
                device_suite['external_driver'] != 'cambricon.tensor'):
            raise ValueError('unexpected device-scalar suite contract or runner')
        variants = fill_variants(data['cases'], device_suite['cases'])
    elif op == 'infini.embedding':
        variants = embedding_variants(data['cases'])
    elif op == 'infini.rotary_embedding':
        variants = rotary_variants(data['cases'])
    elif op == 'infini.gemm':
        variants = gemm_variants(data['cases'])
    elif op == 'infini.silu_and_mul':
        variants = silu_variants(data['cases'])
    elif op in ('infini.tril', 'infini.triu'):
        variants = triangle_variants(op[7:], data['cases'])
    elif op == 'infini.fused_add_rms_norm':
        variants = fused_rms_variants(data['cases'])
    elif op == 'infini.reshape_and_cache_flash':
        variants = kv_variants(data['cases'])
    elif op in ('infini.relu', 'infini.gelu', 'infini.sigmoid', 'infini.silu'):
        variants = activation_variants(op[7:], data['cases'])
    elif op == 'infini.top_k_top_p_sampling_from_logits':
        variants = sampling_variants(data['cases'])
    else:
        raise ValueError(f'unexpected shared contract {op}')
    results = {}
    for name, dtype, variant, fields, outputs, table in variants:
        label = f'{name}/{dtype}/{variant}'
        runs = {
            'old': check(args.old, args.old_ops, 'legacy', dtype, fields, label, outputs, table),
            'legacy': check(args.new, args.new_ops, 'legacy', dtype, fields, label, outputs, table),
            'modern': check(args.new, args.new_ops, 'modern', dtype, fields, label, outputs, table),
        }
        if args.standalone:
            runs['standalone'] = check(args.standalone, args.standalone_ops, 'modern',
                                       dtype, fields, label, outputs, table)
            reference = 'modern' if op == 'infini.silu_and_mul' else 'old'
            if runs['standalone'] != runs[reference]:
                raise ValueError(f'{label} standalone output bits or metadata differ from {reference}')
        independent_modern = op in ('infini.silu_and_mul', 'infini.gelu', 'infini.sigmoid', 'infini.silu')
        independent_modern |= op == 'infini.relu' and name.startswith('wide_signed_integer')
        if runs['legacy'] != runs['old'] or (not independent_modern and runs['modern'] != runs['old']):
            raise ValueError(f'{label} output bits, table or metadata differ')
        results[label] = runs
        print('LEGACY_EXACT_MODERN_ORACLE' if independent_modern else 'EXACT', label, flush=True)
    rejections = []
    if op == 'infini.embedding':
        _, dtype, _, fields, _, _ = next(embedding_variants(data['cases']))
        fields[5:7] = [1, 1e100]
        for role, prefix, sdk in (('modern', args.new, args.new_ops),
                                  ('standalone', args.standalone, args.standalone_ops)):
            if prefix:
                if invoke(prefix, sdk, 'reject', dtype, fields, 'max_norm_outside_fp32') != ['REJECT']:
                    raise ValueError(f'{role} admitted a max_norm beyond FP32')
                rejections.append(f'max_norm_outside_fp32/{role}')
    if op == 'infini.fill':
        invalid_output = data['cases'][0]['out']
        for role, prefix, sdk in (('modern', args.new, args.new_ops),
                                  ('standalone', args.standalone, args.standalone_ops)):
            if not prefix:
                continue
            for device_scalar in (0, 1):
                fields = ['fill', device_scalar, 2, *operand(invalid_output, 'f64'),
                          *operand({'shape': [], 'values': [2]}, 'f64'), encode(3, 'f64')]
                if invoke(prefix, sdk, 'reject', 'f64', fields, 'unsupported_fill_fp64') != ['REJECT']:
                    raise ValueError(f'{role} admitted FP64 Fill')
                rejections.append(f'unsupported_fp64/{role}/{device_scalar}')
    if op == 'infini.rotary_embedding':
        case = dict(data['cases'][0], positions={'shape': [1], 'strides': [2], 'values': [0]})
        for role, prefix, sdk in (('modern', args.new, args.new_ops),
                                  ('standalone', args.standalone, args.standalone_ops)):
            if prefix:
                lines = invoke(prefix, sdk, 'reject', 'f32', rotary_fields(case, 'f32', 'f32'),
                               'strided_position_coordinates')
                if lines != ['REJECT']:
                    raise ValueError(f'{role} admitted strided position coordinates')
                rejections.append(f'strided_position_coordinates/{role}')
    if op == 'infini.gemm':
        transposed, broadcast = data['cases']
        checks = [('transpose_flag', args.new, args.new_ops, 'reject', gemm_fields(transposed, 'f32'))]
        checks.extend(('full_fp32', prefix, sdk, mode, gemm_fields(broadcast, 'f32', full_fp32=True))
                      for prefix, sdk, mode in ((args.old, args.old_ops, 'legacy-reject'),
                                                (args.new, args.new_ops, 'legacy-reject'),
                                                (args.new, args.new_ops, 'reject')))
        for label, prefix, sdk, mode, fields in checks:
            if invoke(prefix, sdk, mode, 'f32', fields, label) != ['REJECT']:
                raise ValueError(f'unexpected rejection output for {label}/{mode}')
        rejections.extend(f'{label}/{mode}' for label, _, _, mode, _ in checks)
    if op in ('infini.tril', 'infini.triu'):
        name = op[7:]
        fixture = data['cases'][0]
        x = fixture['input']
        dense = {'shape': x['shape'], 'values': [-37] * len(x['values'])}
        extended = {**x, 'values': [*x['values'], -37]}
        checks = [('strided_output', 'f32', triangle_fields(name, x, fixture['out'], 0)),
                  ('native_fp16', 'f16', triangle_fields(name, x, dense, 0, 'f16')),
                  ('partial_alias', 'f32', triangle_fields(name, extended, dense, 0, shared_offset=1))]
        for label, dtype, fields in checks:
            modes = (('old', args.old, args.old_ops, 'legacy-reject'),
                     ('legacy', args.new, args.new_ops, 'legacy-reject'),
                     ('modern', args.new, args.new_ops, 'reject'))
            if args.standalone:
                modes += (('standalone', args.standalone, args.standalone_ops, 'reject'),)
            for entry, prefix, sdk, mode in modes:
                if invoke(prefix, sdk, mode, dtype, fields, label) != ['REJECT']:
                    raise ValueError(f'unexpected rejection output for {label}/{entry}')
                rejections.append(f'{label}/{entry}')
    if op == 'infini.fused_add_rms_norm':
        case = data['cases'][0]
        strided = dict(case, weight={'shape': [2], 'strides': [2], 'values': [2, -37, 3]})
        if invoke(args.new, args.new_ops, 'reject', 'f32', fused_rms_fields(strided, 'f32'),
                  'noncontiguous_weight') != ['REJECT']:
            raise ValueError('unexpected fused residual RMS rejection output')
        rejections.append('noncontiguous_weight')
    if op == 'infini.reshape_and_cache_flash':
        case = data['cases'][0]
        slots = case['slot_mapping']
        strided = {**slots, 'strides': [2], 'values': [x for s in slots['values'] for x in (s, -17)]}
        invalid_slots = kv_fields(case, 'f32', strided, strided['values'])
        invalid_mode = kv_fields(case, 'f32', slots, slots['values'], 'fp8')
        for role, prefix, sdk in (('old', args.old, args.old_ops), ('legacy', args.new, args.new_ops)):
            for reason, fields in (('noncontiguous_slots', invalid_slots), ('non_auto_mode', invalid_mode)):
                if invoke(prefix, sdk, 'legacy-reject', 'f32', fields, reason) != ['REJECT']:
                    raise ValueError(f'unexpected KV rejection output for {reason}/{role}')
                rejections.append(f'{reason}/{role}')
        if invoke(args.new, args.new_ops, 'reject', 'f32', invalid_slots, 'noncontiguous_slots') != ['REJECT']:
            raise ValueError('unexpected modern KV rejection output')
        rejections.append('noncontiguous_slots/modern')
        if args.standalone:
            if invoke(args.standalone, args.standalone_ops, 'reject', 'f32',
                      invalid_slots, 'noncontiguous_slots') != ['REJECT']:
                raise ValueError('unexpected standalone KV rejection output')
            rejections.append('noncontiguous_slots/standalone')
    if op == 'infini.top_k_top_p_sampling_from_logits':
        case = data['cases'][0]
        invalid = {**case, 'indices': {**case['indices'], 'values': [case['logits']['shape'][0], 0]}}
        fields = sampling_fields(invalid, 'f32', (4, 0), (4, 1))
        if invoke(args.new, args.new_ops, 'invalid-host-index', 'f32', fields,
                  'out_of_range_host_row') != ['REJECT']:
            raise ValueError('unexpected sampling host row rejection output')
        rejections.append('out_of_range_host_row/modern')
        fields = sampling_fields(case, 'f32', (4, 0), (4, 1))
        if invoke(args.new, args.new_ops, 'unsupported-sampling-options', 'f32', fields,
                  'unsupported_native_controls') != ['REJECT']:
            raise ValueError('unexpected Cambricon sampling control admission')
        rejections.extend(('nondeterministic/modern', 'strided_host_top_k/modern'))
    strict_checks = {}
    if op == 'infini.silu_and_mul':
        large = float(2 ** 127)
        # gate*up would overflow before division in float32, even though the
        # final result fits FP32 and BF16. Evaluate SiLU before multiplication.
        gate = -4.0
        output = [[gate / (1.0 + math.exp(-gate)) * large]] * 2
        for dtype in ('f32', 'bf16'):
            fields = ['silu_and_mul', *operand({'shape': [1, 2], 'values': [gate, large]}, dtype),
                      *operand({'shape': [1, 1], 'values': [-37]}, dtype)]
            strict_checks[dtype] = check(args.new, args.new_ops, 'modern', dtype, fields,
                                         'finite_despite_gate_times_value_overflow', output, None)
            if args.standalone:
                standalone = check(args.standalone, args.standalone_ops, 'modern', dtype, fields,
                                   'finite_despite_gate_times_value_overflow', output, None)
                if standalone != strict_checks[dtype]:
                    raise ValueError(f'{dtype} standalone single-rounding overflow case differs')
    print(json.dumps({'status': op, 'results': results, **({'rejections': rejections} if op == 'infini.gemm' else
                                                       {'modern_rejections': rejections} if rejections else {}),
                      **({'strict_checks': strict_checks} if strict_checks else {}),
                      'raw_outputs': sum(len(r['outputs']) for case in results.values() for r in case.values())}), flush=True)


if __name__ == '__main__':
    main()
