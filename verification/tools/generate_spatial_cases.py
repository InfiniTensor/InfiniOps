#!/usr/bin/env python3
"""Independent CPU equations for shared spatial data; no provider/torch imports."""
import argparse
from collections import Counter
import itertools
import json
import math
from pathlib import Path
import struct


def cast(value, dtype):
    if dtype == "float16":
        return struct.unpack("e", struct.pack("e", value))[0]
    value = struct.unpack("f", struct.pack("f", value))[0]
    if dtype == "bfloat16":
        bits = struct.unpack("I", struct.pack("f", value))[0]
        bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
        value = struct.unpack("f", struct.pack("I", bits))[0]
    return value


def compact(values):
    fill = Counter(values).most_common(1)[0][0] if values else 0
    return {"count": len(values), "fill": fill,
            "updates": [[i, x] for i, x in enumerate(values) if x != fill]}


def coordinates(shape):
    return list(itertools.product(*(range(d) for d in shape)))


def dense_strides(shape):
    result = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        result[i] = result[i + 1] * max(1, shape[i + 1])
    return result


def tensor(values, shape, dtype="float32", expected=None, strides=None):
    layout = strides if strides is not None else dense_strides(shape)
    span = 0 if 0 in shape else 1 + sum((d - 1) * s for d, s in zip(shape, layout))
    initial = [-97.] * (span + 2)
    golden = initial.copy()
    assigned = {}
    assert len(values) == math.prod(shape)
    for i, coord in enumerate(coordinates(shape)):
        offset = sum(c * s for c, s in zip(coord, layout))
        value = cast(values[i], dtype)
        assert offset not in assigned or assigned[offset] == value
        assigned[offset] = value
        initial[offset] = value
        golden[offset] = cast(expected[i], dtype) if expected is not None else value
    result = {"values": compact(initial), "shape": shape, "dtype": dtype}
    if strides is not None or 0 in shape:
        result["strides"] = layout
    if expected is not None:
        result.update(expected=compact(golden), atol=.02 if dtype == "bfloat16" else .002 if dtype == "float16" else 2e-6)
    return result


def pattern(count, phase=0):
    return [((i * 7 + phase) % 13 - 6) / 8 for i in range(count)]


def convolution_case(name, shape, weight_shape, stride, padding, dilation, groups, dtype,
                     with_bias=True, input_strides=None, output_strides=None, broadcast=False):
    x = pattern(math.prod(shape), 1) if not broadcast else [.5] * math.prod(shape)
    weight = pattern(math.prod(weight_shape), 3)
    bias = pattern(weight_shape[0], 4) if with_bias else None
    output_shape = [shape[0], weight_shape[0]] + [
        (i + 2 * p - d * (k - 1) - 1) // s + 1
        for i, k, s, p, d in zip(shape[2:], weight_shape[2:], stride, padding, dilation)]
    xs, ws = dense_strides(shape), dense_strides(weight_shape)
    expected = []
    for coord in coordinates(output_shape):
        batch, oc, *spatial = coord
        group = oc // (weight_shape[0] // groups)
        total = bias[oc] if bias is not None else 0
        for ic in range(weight_shape[1]):
            for kernel in coordinates(weight_shape[2:]):
                source = [o * s - p + k * d for o, s, p, k, d in zip(spatial, stride, padding, kernel, dilation)]
                if all(0 <= v < bound for v, bound in zip(source, shape[2:])):
                    xc = [batch, group * weight_shape[1] + ic] + source
                    wc = [oc, ic] + list(kernel)
                    total += x[sum(c * s for c, s in zip(xc, xs))] * weight[sum(c * s for c, s in zip(wc, ws))]
        expected.append(total)
    return {"name": name, "attributes": {"stride": stride, "padding": padding, "dilation": dilation, "groups": groups},
            "input": tensor(x, shape, dtype, strides=input_strides), "weight": tensor(weight, weight_shape, dtype),
            "bias": tensor(bias, [weight_shape[0]], dtype) if bias is not None else None,
            "out": tensor([-11.] * len(expected), output_shape, dtype, expected, output_strides)}


def pad_case(name, shape, padding, fill, dtype="float32", input_strides=None, output_strides=None):
    values = pattern(math.prod(shape))
    left = [0] * len(shape)
    output_shape = shape.copy()
    for pair in range(len(padding) // 2):
        axis = len(shape) - 1 - pair
        left[axis] = padding[2 * pair]
        output_shape[axis] += sum(padding[2 * pair:2 * pair + 2])
    xs = dense_strides(shape)
    expected = []
    for coord in coordinates(output_shape):
        source = [c - l for c, l in zip(coord, left)]
        expected.append(values[sum(c * s for c, s in zip(source, xs))] if
                        all(0 <= c < d for c, d in zip(source, shape)) else fill)
    return {"name": name, "attributes": {"padding": padding, "value": fill},
            "input": tensor(values, shape, dtype, strides=input_strides),
            "out": tensor([-11.] * len(expected), output_shape, dtype, expected, output_strides)}


def resize_case(name, shape, output_hw, corners, dtype="float32", input_strides=None):
    x = pattern(math.prod(shape), 2)
    ih, iw = shape[-2:]
    oh, ow = output_hw
    sh = (ih - 1) / (oh - 1) if corners and oh > 1 else 0 if corners else ih / oh
    sw = (iw - 1) / (ow - 1) if corners and ow > 1 else 0 if corners else iw / ow
    expected = []
    for batch, channel, y, z in coordinates(shape[:2] + output_hw):
        h = y * sh if corners else (y + .5) * sh - .5
        w = z * sw if corners else (z + .5) * sw - .5
        h0, w0 = math.floor(h), math.floor(w)
        dh, dw = h - h0, w - w0
        def value(a, b):
            return x[((batch * shape[1] + channel) * ih + min(ih - 1, max(0, a))) * iw + min(iw - 1, max(0, b))]
        expected.append((1 - dh) * ((1 - dw) * value(h0, w0) + dw * value(h0, w0 + 1)) +
                        dh * ((1 - dw) * value(h0 + 1, w0) + dw * value(h0 + 1, w0 + 1)))
    return {"name": name, "attributes": {"align_corners": corners},
            "input": tensor(x, shape, dtype, strides=input_strides),
            "out": tensor([-11.] * len(expected), shape[:2] + output_hw, dtype, expected)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    conv = [convolution_case("grouped_1d_dilated_f16", [2, 4, 7], [6, 2, 3], [2], [1], [2], 2, "float16"),
            convolution_case("grouped_2d_strided_and_output_holes", [1, 4, 3, 4], [4, 2, 2, 2], [1, 2], [1, 0], [1, 1], 2,
                             "float32", input_strides=[64, 16, 4, 1], output_strides=[64, 16, 3, 1]),
            convolution_case("depthwise_3d_dilated_bf16", [1, 2, 3, 3, 3], [2, 1, 2, 2, 2], [1, 1, 1], [0, 1, 0], [1, 2, 1], 2, "bfloat16"),
            convolution_case("broadcast_input_without_bias", [1, 1, 4], [1, 1, 2], [1], [0], [1], 1,
                             "float32", with_bias=False, input_strides=[0, 0, 0], broadcast=True),
            convolution_case("empty_batch_preserves_guard", [0, 1, 4], [1, 1, 2], [1], [0], [1], 1, "float32")]
    pads = [pad_case("asymmetric_two_axes_f32", [2, 3], [1, 2, 2, 1], -.25),
            pad_case("three_axes_f16", [1, 2, 2], [1, 0, 0, 2, 1, 0], .5, "float16"),
            pad_case("strided_read_and_write_bf16", [2, 3], [1, 1], .25, "bfloat16", [1, 2], [7, 1]),
            pad_case("explicit_identity", [2, 3], [0, 0], 3.),
            pad_case("empty_source_fills_output", [0, 2], [1, 1, 1, 2], 1.25)]
    resize = [resize_case("half_pixel_strided_input_f32", [1, 1, 2, 3], [3, 5], False, input_strides=[6, 6, 1, 2]),
              resize_case("align_corners_multiple_channels_f16", [2, 2, 2, 3], [3, 5], True, "float16"),
              resize_case("half_pixel_bf16", [1, 2, 2, 3], [3, 5], False, "bfloat16"),
              resize_case("corner_output_one", [1, 1, 3, 2], [1, 1], True),
              resize_case("half_pixel_output_one", [1, 1, 3, 2], [1, 1], False),
              resize_case("single_input_pixel", [1, 2, 1, 1], [3, 4], False)]
    args.output.mkdir(parents=True, exist_ok=True)
    for name, overload, cases in [("convolution", "GroupedSpatial.CrossCorrelation.out", conv),
                                  ("pad_constant", "Floating.NonnegativePads.out", pads),
                                  ("resize_bilinear2d", "NCHW.ExplicitOutput.out", resize)]:
        component = {"header": "infini/ops/testing/tensor_cases.h", "fixture": "testing::TensorCases",
                     "runner": "testing::run_nvidia_tensor_cases", "device": "nvidia", "format": "tensor_cases"}
        suite = {"contract": "infini." + name + "@1:" + overload, "component": component, "cases": cases}
        (args.output / (name + ".json")).write_text(json.dumps(suite, indent=2) + "\n")


if __name__ == "__main__":
    main()
