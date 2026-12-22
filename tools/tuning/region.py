"""Canonical offline identity for *declared pure* static fusion regions.

The frontend verifies the cut, side uses, effects and typing before export.
An identity match can find a lowering template; it never authorizes execution.
"""
from dataclasses import dataclass
import json
import re


@dataclass(frozen=True)
class View:
    dtype: str
    shape: tuple
    strides: tuple
    storage: str  # local symbol, never a pointer
    byte_offset: int = 0


@dataclass(frozen=True)
class Node:
    contract: str        # id@version:overload
    digest: str          # complete contract/rule identity from the frontend
    inputs: tuple        # ordered value names
    outputs: tuple       # ordered (name, View)
    attributes: tuple    # fully expanded (name, type, canonical bit string)
    pure: bool = False


def canonical_region(inputs, nodes, outputs):
    """Encode data edges of one finite SSA DAG, including shared producers.

    Inputs and observable outputs use ABI slot order. Independent node
    declarations and names may vary. Opaque, stateful and control-flow nodes
    must use a separately qualified contract or retain the original sequence.
    """
    if not 0 < len(nodes) <= 128 or not outputs:
        raise ValueError("empty or oversized region")
    storage_ids = {}
    refs = {}
    producers = {}
    ordered = []
    active = set()
    used = set()

    def name(value):
        if not isinstance(value, str) or not value:
            raise ValueError("missing symbolic name")
        return value

    def view(v):
        if len(v.shape) != len(v.strides) or any(
                type(n) is not int or n < 0 or n >= 1 << 63
                for n in (*v.shape, *v.strides, v.byte_offset)):
            raise ValueError("unsupported static view")
        storage = storage_ids.setdefault(name(v.storage), len(storage_ids))
        return [name(v.dtype), v.shape, v.strides, storage, v.byte_offset]

    boundary = []
    for symbol, desc in inputs:
        if name(symbol) in refs:
            raise ValueError("duplicate input")
        refs[symbol] = ["input", len(boundary)]
        boundary.append(view(desc))

    for index, node in enumerate(nodes):
        if node.pure is not True or not node.outputs:
            raise ValueError("only pure value-producing nodes are eligible")
        if not re.fullmatch(r"[0-9a-f]{64}", node.digest):
            raise ValueError("invalid contract identity")
        for symbol, _ in node.outputs:
            if name(symbol) in refs or symbol in producers:
                raise ValueError("multiple definitions")
            producers[symbol] = index

    def visit(symbol):
        used.add(name(symbol))
        if symbol in refs:
            return refs[symbol]
        if symbol not in producers:
            raise ValueError("unbound input")
        index = producers[symbol]
        if index in active:
            raise ValueError("cyclic region")
        active.add(index)
        node = nodes[index]
        edges = [visit(source) for source in node.inputs]
        attrs = {}
        for key, kind, bits in node.attributes:
            if name(key) in attrs or not re.fullmatch(r"(?:[0-9a-f]{2})+", bits):
                raise ValueError("invalid or duplicate typed constant")
            attrs[key] = [name(kind), bits]
        descs = []
        for port, (value, desc) in enumerate(node.outputs):
            # The generic subset never assumes a write into an existing
            # storage is pure. Qualified in-place templates have their own ABI.
            if desc.storage in storage_ids:
                raise ValueError("aliased result requires an explicit contract")
            descs.append(view(desc))
            refs[value] = ["node", len(ordered), port]
        ordered.append([name(node.contract), node.digest, attrs, edges, descs])
        active.remove(index)
        return refs[symbol]

    returns = [visit(output) for output in outputs]
    if len(ordered) != len(nodes) or any(value not in used for value, _ in inputs):
        raise ValueError("unreachable definition or unused input")
    return json.dumps(["region-pure-v1", boundary, ordered, returns],
                      ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("ascii")
