"""Run shared operator fixtures against installed Cambricon SDKs."""

import argparse
import itertools
import json
import math
from pathlib import Path
import struct
import subprocess

# Raw words observed in the fixed BANG SDK, where some signed I64 arithmetic
# loses the sign extension or carries at bit 48. The typed view rejects I64.
LEGACY_I64_WORDS = {
    ('add', 'row_broadcast_padded_output_with_alpha', 1): 281474976710646,
    ('add', 'row_broadcast_padded_output_with_alpha', 4): 281474976710652,
    ('add', 'default_alpha_and_broadcast', 1): 281474976710657,
    ('add', 'default_alpha_and_broadcast', 3): 281474976710659,
    ('mul', 'row_broadcast_padded_output', 4): 281474976710640,
}


def contiguous_strides(shape):
    return [math.prod(shape[i + 1:]) for i in range(len(shape))]


def encode(value, dtype):
    if dtype in ('i8', 'u8', 'i16', 'u16', 'i32', 'u32', 'i64', 'u64'):
        return int(value) & ((1 << int(dtype[1:])) - 1)
    if dtype == 'f16':
        return int.from_bytes(struct.pack('<e', value), 'little')
    if dtype == 'f64':
        return int.from_bytes(struct.pack('<d', value), 'little')
    word = int.from_bytes(struct.pack('<f', value), 'little')
    if dtype == 'bf16':
        return (word + 0x7FFF + ((word >> 16) & 1)) >> 16
    return word


def decode(word, dtype):
    if dtype == 'f16':
        return struct.unpack('<e', word.to_bytes(2, 'little'))[0]
    if dtype == 'bf16':
        word <<= 16
    return struct.unpack('<f', word.to_bytes(4, 'little'))[0]


def binary_fields(case, operation, dtype):
    attrs = case['attributes']
    fields = [operation, attrs.get('alpha', 1.0), int('alpha' in attrs)]
    for name in ('input', 'other', 'out'):
        buffer = case[name]
        shape = buffer['shape']
        strides = buffer.get('strides', contiguous_strides(shape))
        values = [encode(x, dtype) for x in buffer['values']]
        fields.extend([len(shape), len(values), *shape, *strides, *values])
    return fields


def invoke(prefix, sdk_path, mode, dtype, fields, label):
    p = subprocess.run([*prefix, mode, dtype, ' '.join(map(str, fields))],
                       capture_output=True, text=True, timeout=90)
    if p.returncode:
        raise RuntimeError(f'{label} {mode} {dtype}: {p.stdout}\n{p.stderr[-4000:]}')
    loaded = [line.split('calling init:', 1)[1].strip() for line in p.stderr.splitlines()
              if 'calling init:' in line and '/libinfiniops.so' in line]
    if loaded != [sdk_path]:
        raise ValueError(f'{mode} loaded {loaded}, expected {sdk_path}')
    return p.stdout.splitlines()


def run_fused_rms(prefix, sdk_path, mode, dtype, case):
    buffers = [(name, case[name]) for name in ('input', 'residual', 'weight')
               if case[name] is not None]
    fields = [int(case['weight'] is not None), case['attributes'].get('epsilon', 1e-5)]
    gold = []
    for name, buffer in buffers:
        shape = buffer['shape']
        strides = buffer.get('strides', contiguous_strides(shape))
        values = [encode(x, dtype) for x in buffer['values']]
        fields.extend([len(shape), len(values), *shape, *strides, *values])
        gold.extend(values if name == 'weight' else [encode(x, dtype) for x in buffer['expected']])
    lines = invoke(prefix, sdk_path, mode, dtype, fields, case['name'])
    words = 'OUTPUT ' + ' '.join(map(str, gold))
    if lines != ['META 0 0', words, words]:
        raise ValueError(f'{mode} changed fused RMS plan metadata, guards, weights or output')
    return {'workspace_capture': [0, 0], 'outputs': [gold, gold]}


def run(prefix, sdk_path, mode, operation, dtype, case, in_place):
    if operation == 'fused_add_rms_norm':
        return run_fused_rms(prefix, sdk_path, mode, dtype, case)
    source, target = case['input'], case['out']
    in_shape, out_shape = tuple(source['shape']), tuple(target['shape'])
    in_stride = source.get('strides', contiguous_strides(in_shape))
    out_stride = target.get('strides', contiguous_strides(out_shape))
    inputs = [encode(x, dtype) for x in source['values']]
    initial = inputs if in_place else [encode(x, dtype) for x in target['values']]
    if operation in ('add', 'mul'):
        fields = binary_fields(case, operation, dtype)
    else:
        attrs = case['attributes']
        param = int(attrs.get('non_blocking', False)) if operation == 'copy' else attrs.get('dim', -1)
        fields = [param, len(in_shape), len(out_shape), len(inputs), len(initial),
                  int(in_place), *in_shape, *out_shape, *in_stride, *out_stride, *inputs, *initial]
    lines = invoke(prefix, sdk_path, mode, dtype, fields, case['name'])
    if mode == 'reject':
        if lines != ['REJECT']:
            raise ValueError('unexpected typed-support rejection output')
        return {'support_rejected': True}
    outputs = [list(map(int, line.split()[1:])) for line in lines
               if line == 'OUTPUT' or line.startswith('OUTPUT ')]
    meta, = [list(map(int, line.split()[1:])) for line in lines
             if line.startswith('META ')]
    if len(meta) != 2:
        raise ValueError(f'{mode} unexpected workspace or capture metadata {meta}')
    if operation == 'softmax':
        both_contiguous = in_stride == out_stride == contiguous_strides(in_shape)
        if bool(meta[0]) == both_contiguous:
            raise ValueError(f'{mode} unexpected workspace metadata {meta}')
    if len(outputs) != 2 or outputs[0] != outputs[1] or len(outputs[0]) != len(initial):
        raise ValueError(f'{mode} changed the rebound result or storage length')
    logical = {sum(i * stride for i, stride in zip(index, out_stride))
               for index in itertools.product(*(range(extent) for extent in out_shape))}
    fixed_legacy_differences = []
    for i, bits in enumerate(outputs[0]):
        if i in logical:
            expected = target['expected'][i]
            if operation != 'softmax':
                correct_word = encode(expected, dtype)
                observed_word = LEGACY_I64_WORDS.get((operation, case['name'], i))
                if dtype == 'i64' and mode == 'legacy' and observed_word is not None:
                    matches = bits == observed_word
                    fixed_legacy_differences.append({'index': i, 'mathematical_word': correct_word,
                                                     'frozen_word': observed_word})
                else:
                    matches = bits == correct_word
            else:
                tolerance = {'f32': 1e-6, 'f16': 1e-3, 'bf16': 5e-3}[dtype]
                matches = math.isclose(decode(bits, dtype), expected, abs_tol=tolerance, rel_tol=0.0)
            if not matches:
                raise ValueError(f'{mode} differs from the expected {operation} word at {i}: {bits}')
        elif bits != initial[i]:
            raise ValueError(f'{mode} overwrote a padding word at {i}')
    result = {'workspace_capture': meta, 'outputs': outputs}
    if fixed_legacy_differences:
        result['fixed_legacy_differences'] = fixed_legacy_differences
    return result


def cases_with_types(fixtures, operation):
    for case in fixtures:
        for dtype in ('f32', 'f16', 'bf16'):
            yield case, dtype, False
        if operation == 'fused_add_rms_norm':
            continue
        if operation == 'softmax':
            yield case, 'f32', True
            continue
        for dtype in ('i32', 'i64'):
            yield case, dtype, False
        if operation == 'mul':
            yield case, 'i16', False
            if all(x >= 0 for name in ('input', 'other', 'out') for x in case[name]['values']):
                for dtype in ('u16', 'u32', 'u64'):
                    yield case, dtype, False
        if operation == 'copy':
            for dtype in ('i8', 'u8', 'f64'):
                yield case, dtype, False
            view = case['input']
            yield {'name': case['name'] + '_same_view', 'input': view,
                   'out': {**view, 'expected': view['values']}, 'attributes': {}}, 'f32', True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('fixtures', type=Path)
    parser.add_argument('--old', type=json.loads, required=True)
    parser.add_argument('--new', type=json.loads, required=True)
    parser.add_argument('--old-ops', required=True)
    parser.add_argument('--new-ops', required=True)
    parser.add_argument('--standalone', type=json.loads)
    parser.add_argument('--standalone-ops')
    args = parser.parse_args()
    if bool(args.standalone) != bool(args.standalone_ops):
        parser.error('--standalone and --standalone-ops must be supplied together')
    fixtures = json.loads(args.fixtures.read_text(encoding='utf-8'))
    operation = fixtures['contract'].split('@', 1)[0].removeprefix('infini.')
    if operation not in ('copy', 'softmax', 'add', 'mul', 'fused_add_rms_norm'):
        raise ValueError(f'unsupported Cambricon test contract {operation}')
    results = {}
    for case, dtype, in_place in cases_with_types(fixtures['cases'], operation):
        arms = {'old': run(args.old, args.old_ops, 'legacy', operation, dtype, case, in_place),
                'legacy': run(args.new, args.new_ops, 'legacy', operation, dtype, case, in_place)}
        typed_reject = (operation in ('add', 'mul') and dtype == 'i64') or (
            operation == 'mul' and dtype == 'u64')
        if (not in_place or operation == 'copy') and not typed_reject:
            arms['modern'] = run(args.new, args.new_ops, 'modern', operation, dtype, case, in_place)
            if args.standalone:
                arms['standalone'] = run(args.standalone, args.standalone_ops, 'modern',
                                         operation, dtype, case, in_place)
        if any(arm != arms['old'] for arm in arms.values()):
            raise ValueError(f'{case["name"]} {dtype} output bits or metadata differ')
        if typed_reject:
            arms['modern'] = run(args.new, args.new_ops, 'reject', operation, dtype, case, in_place)
            if args.standalone:
                arms['standalone'] = run(args.standalone, args.standalone_ops, 'reject',
                                         operation, dtype, case, in_place)
        label = f'{case["name"]}/{dtype}' + ('/alias' if in_place else '')
        results[label] = arms
        print('EXACT', label, flush=True)
    print(json.dumps({'status': f'CAMBRICON_{operation.upper()}_TESTS_PASSED', 'results': results,
                      'raw_outputs': sum(len(arm.get('outputs', ())) for arms in results.values()
                                         for arm in arms.values())}), flush=True)


if __name__ == '__main__':
    main()
