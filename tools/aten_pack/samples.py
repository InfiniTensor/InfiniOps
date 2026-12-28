"""Order-independent capture ingestion for functional ATen generation."""
import hashlib
import json
import re

from generate_contracts import read_json


def concrete_schema(schema):
    # The lowerer passes concrete scalar integers only. Never rewrite tensor
    # lists, return types, defaults, names or alias annotations.
    params, sep, returns = schema.partition(" -> ")
    return re.sub(r"(?<=[(, ])SymInt (?=[a-zA-Z_])", "int ", params) + sep + returns


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def merge(paths):
    """Deduplicate identical rows, retain all source digests, reject conflicting oracles."""
    grouped, sources = {}, {}
    for path in paths:
        document = read_json(path)
        if not isinstance(document, dict):
            raise ValueError("expected a schema-to-captures object")
        digest = hashlib.sha256(canonical(document).encode()).hexdigest()
        for raw, rows in document.items():
            if not isinstance(raw, str) or not isinstance(rows, list):
                raise ValueError("expected an array of samples for each schema")
            schema = concrete_schema(raw)
            inputs = grouped.setdefault(schema, {})
            for row in rows:
                if not isinstance(row, list) or len(row) != 2:
                    raise ValueError(f"invalid capture for {schema}")
                key = canonical(row[0])
                previous = inputs.get(key)
                if (previous and previous[1] is not None and row[1] is not None and
                        canonical(previous[1]) != canonical(row[1])):
                    raise ValueError(f"conflicting captured results for {schema}")
                if previous is None or row[1] is not None:
                    inputs[key] = row
                source = sample_id(schema, row)
                sources.setdefault(source, set()).add(digest)
    samples = {schema: [items[key] for key in sorted(items)]
               for schema, items in sorted(grouped.items())}
    return samples, {key: sorted(values) for key, values in sorted(sources.items())}


def sample_id(schema, sample):
    payload = canonical([concrete_schema(schema), sample[0]])
    return hashlib.sha256(payload.encode()).hexdigest()
