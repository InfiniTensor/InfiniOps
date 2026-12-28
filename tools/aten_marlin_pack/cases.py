"""Forward packing oracle. The implementation uses an independent inverse axis transform."""
from copy import deepcopy
from math import prod


def tensor(shape, data, dtype="int32"):
    data = list(data)
    assert prod(shape) == len(data)
    if dtype == "int32":
        return dict(shape=list(shape), values=data, dtype=dtype, storage="integer")
    return dict(shape=list(shape), values=data, dtype=dtype)


def pack(values, bits):
    count = 32 // bits
    for i in range(0, len(values), count):
        word = sum(int(x) << (j*bits) for j, x in enumerate(values[i:i+count]))
        yield word - (1 << 32) if word >= (1 << 31) else word


def interleave(values, bits, i8):
    if i8 and bits == 8:
        return values
    width = 32 // bits
    step = 4 if i8 else 2
    return [values[i+j] for i in range(0, len(values), width)
            for start in range(step) for j in range(start, width, step)]


def packed_weight(q, bits, i8):
    # Walk the destination lanes in issue order, looking up the source
    # coordinate directly in the original mathematical [K,N] matrix.
    rows, cols = (32,32) if i8 else (16,64)
    values = []
    for y in range(0, len(q), rows):
        for x in range(0, len(q[0]), cols):
            for lane in range(32):
                for tile in range(0, cols, 16):
                    for side in (0,8):
                        col = x + tile + side + lane // 4
                        for half in (0,rows//2):
                            row = y + half + lane%4*(rows//8)
                            values.extend(q[row+i][col] for i in range(rows//8))
    return list(pack(interleave(values,bits,i8),bits))


def columns(values, grouped):
    count = 64 if grouped else 32
    stride = 1 if grouped else 2
    return [values[base+j+offset] for base in range(0,len(values),count)
            for j in range(0,8,stride) for row in range(0,count,8)
            for offset in range(row,row+stride)]


def sample(name, bits, dtype, *, i8=False, affine=False, indexed=False,
           flat=False, bias=False, grouped=False, weighted=True):
    k, n = (32 if i8 or grouped or indexed else 16), 64
    g = 2 if grouped or indexed else 1
    x = [(i%3)-1 for i in range(k)]
    qwords, scales, zwords, biases, perm, indices = [], [], [], [], [], []
    expected = []
    for expert in range(2):
        q = [[(1 << (bits-1)) + (i*j + i + 3*j + 5*expert) % 11 - 5
              for j in range(n)] for i in range(k)]
        z = [[(1 << (bits-1)) + (j%5-h if affine else 0) for j in range(n)] for h in range(g)]
        scale = [[(1+(3*j+h+expert)%7)/32 for j in range(n)] for h in range(g)]
        b = [((j+expert)%7-3)/8 if bias else 0 for j in range(n)]
        order = [(i*5+expert)%k if indexed else i for i in range(k)]
        ids = [i%g if indexed else i//(k//g) for i in range(k)]
        for j in range(n):
            value = sum(x[order[i]] * (q[i][j]-z[h][j]) * scale[h][j] for i,h in enumerate(ids))
            value = value*(.25 if i8 else 1)+b[j]
            expected.append(value*([.5,1.][expert] if weighted else 1))
        qwords.extend(packed_weight(q, bits, i8))
        scales.extend(columns(sum(scale,[]),g>1))
        packed_z = columns(sum(z,[]),True)
        zwords.extend(pack(packed_z if i8 else interleave(packed_z,bits,False),bits))
        biases.extend(columns(b,False))
        perm.extend(order)
        indices.extend(ids)
    out = tensor([2,n],[0]*(2*n),dtype)
    out.update(expected=expected, atol=.0001)
    return dict(name=name, attributes=dict(routes=2, block_rows=2, bits=bits),
                input=tensor([1,k],x,"int8" if i8 else dtype),
                packed=tensor([2,k//16,n*bits//2],qwords), scales=tensor([2,g,n],scales,dtype),
                zeros=tensor([2,g,n*bits//32],zwords) if affine else None,
                input_scales=tensor([1,1],[.25],"float32") if i8 else None,
                bias=tensor([2,n],biases,dtype) if bias else None,
                perm=tensor([2,k],perm) if indexed else None,
                group_index=tensor([2,k],indices) if indexed else None,
                order=tensor([5],[1,2,0,2,0]), groups=tensor([3],[1,0,1]),
                count=tensor([1],[4]), weights=tensor([2] if flat else [1,2],[.5,1.],"float32")
                if weighted else None, out=out)


def cases():
    first = sample("w4_fp16",4,"float16")
    yield first
    tail = deepcopy(first)
    tail.update(name="one_partial_block", order=tensor([1],[0]), groups=tensor([1],[0]),
                count=tensor([1],[1]), attributes=dict(routes=2, block_rows=65536, bits=4))
    tail["out"]["expected"][64:] = [0]*64
    yield tail
    masked = deepcopy(first)
    masked.update(name="masked_groups", groups=tensor([3],[-1,0,7]))
    masked["out"]["expected"][64:] = [0]*64
    yield masked
    dup = deepcopy(first)
    dup.update(name="duplicate_destination", count=tensor([1],[5]))
    out = dup["out"]["expected"]
    out[:64] = [a+b*.5 for a,b in zip(out[:64],out[64:])]
    yield dup
    yield sample("w8_fp16",8,"float16",flat=True)
    yield sample("w4_bf16_bias",4,"bfloat16",bias=True,weighted=False)
    yield sample("w8_bf16_groups",8,"bfloat16",affine=True,grouped=True)
    indexed = sample("w4_permutation",4,"float16",indexed=True,affine=True,bias=True)
    yield indexed
    i8 = sample("w4_int8",4,"float16",i8=True)
    yield i8
    yield sample("w8_int8",8,"float16",i8=True)
    for base, name, changes in [
            (first, "invalid_routes", dict(attributes=dict(first["attributes"],routes=0))),
            (first, "invalid_block", dict(attributes=dict(first["attributes"],block_rows=0))),
            (first, "bad_count", dict(count=tensor([2],[0,1]))),
            (first, "wrong_bits", dict(attributes=dict(first["attributes"],bits=2))),
            (first, "plain_bytes", dict(packed=tensor([2,1,128],[0]*256,"int8"))),
            (first, "block_capacity", dict(groups=tensor([1],[0]))),
            (first, "invalid_output", dict(out=tensor([1,128],[0]*128,"float16"))),
            (first, "wrong_weights", dict(weights=tensor([2],[1,1]))),
            (first, "invalid_zero_points", dict(zeros=tensor([2,1,1],[0,0]))),
            (indexed, "missing_perm", dict(perm=None)),
            (i8, "missing_scales", dict(input_scales=None))]:
        case = deepcopy(base)
        case.update(changes)
        case.update(name=name, expect_reject="contract")
        case["out"]["expected"] = case["out"]["values"]
        yield case
