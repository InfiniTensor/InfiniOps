"""Offline identity and workload-codec tests, with no runtime dependencies."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from generate_tuning_codec import generate, read_contract
from tuning.legacy_table import encode, observations, unique
from tuning.legacy_search import Trial, select
from tuning.region import Node, View, canonical_region


class LegacyTable(unittest.TestCase):
    def test_measured_winner(self):
        keys = [b.hex() for b in (b"CIOK1x", b"MIOK1x")]
        obs = observations([f"IOT1 observed {k} 74657374" for k in keys])

        def measure(data, name, phase):
            self.assertTrue(data.startswith(b"IOT1"))
            if phase == "verify":
                return dict.fromkeys(keys, name)
            return {keys[0]: Trial(1.1, (), False),
                    keys[1]: Trial(.9, (.7, .8) if name == "x" else (.8, .9), True)}

        packages = {"y": keys, "x": keys}
        self.assertEqual(select(obs, packages, measure, confirmations=2), {keys[1]: "x"})
        self.assertEqual(select(obs, packages, measure, confirmations=2, max_ratio=.75), {})
        with self.assertRaises(ValueError):
            select(obs, packages, measure, confirmations=3)
        with self.assertRaises(ValueError):
            select(obs, packages, lambda *_: {}, confirmations=2)

    def test_alias_suffix(self):
        plain = b"mIOK1x"
        tied = plain + b"AL1" + bytes(2) + bytes([1]) + bytes(10)
        observed = observations([f"IOT1 observed {k.hex()} 6162" for k in (plain, tied)])
        self.assertEqual(observed[1], {plain, tied})
        self.assertIn(tied, encode(observed, {plain.hex(): "base", tied.hex(): "alias"}))
        with self.assertRaises(ValueError):
            encode((b"ab", {plain}), {tied.hex(): "alias"})
        with self.assertRaises(ValueError):
            encode((b"ab", {b"?IOK1x"}), {b"?IOK1x".hex(): "alias"})

    def test_capture_scope(self):
        keys = [raw.hex() for raw in (b"cIOK1x", b"mIOK1x", b"iIOK1x",
                                        b"CIOK1x", b"MIOK1x", b"IIOK1x")]
        observed = observations([f"IOT1 observed {k} 6162" for k in keys])
        for group, expected in ((keys[:3], 1), (keys[3:], 2)):
            data = encode(observed, dict.fromkeys(group, "chosen"))
            offset = 8 + len(observed[0])
            self.assertEqual(int.from_bytes(data[offset:offset + 4], "little"), expected)
        with self.assertRaisesRegex(ValueError, "cannot mix"):
            encode(observed, dict.fromkeys(keys, "chosen"))

    def test_separate_intents(self):
        call, make = [b.hex() for b in (b"CIOK1abc", b"MIOK1abc")]
        lines = [f"IOT1 observed {k} 6162" for k in (call, make)]
        observed = observations(lines)
        winners = {make: "second", call: "first"}
        self.assertEqual(encode(observed, winners),
                         encode(observed, dict(reversed(list(winners.items())))))
        self.assertNotEqual(encode(observed, {make: "first"}),
                            encode(observed, {call: "first"}))
        with self.assertRaises(ValueError):
            observations(lines + [f"IOT1 observed {make} 61"])
        with self.assertRaises(ValueError):
            encode(observed, {make + "00": "second"})
        with self.assertRaises(ValueError):
            unique([(make, "a"), (make, "b")])


class RegionIdentity(unittest.TestCase):
    def setUp(self):
        self.x = View("bf16", (2, 3), (3, 1), "source")
        self.inputs = (("x", self.x), ("w", replace(self.x, storage="weight")))
        self.first = Node("ops.scale@1:out", "1"*64, ("x",),
                          (("a", replace(self.x, storage="intermediate")),),
                          (("alpha", "f32", "3f800000"), ("beta", "f32", "00000000")), True)
        self.last = Node("ops.add@1:out", "2"*64, ("a", "w"),
                         (("out", replace(self.x, storage="dest")),), (), True)
        self.key = canonical_region(self.inputs, (self.first, self.last), ("out",))

    def test_stable(self):
        first = replace(self.first, attributes=self.first.attributes[::-1],
                        outputs=(("temp", replace(self.x, storage="some_storage")),))
        last = replace(self.last, inputs=("temp", "w"))
        self.assertEqual(self.key, canonical_region(self.inputs, (last, first), ("out",)))

    def test_differences(self):
        for first, last, outputs in [
                (self.first, replace(self.last, inputs=("w", "a")), ("out",)),
                (self.first, self.last, ("a", "out")),
                (replace(self.first, digest="3"*64), self.last, ("out",)),
                (replace(self.first, attributes=(self.first.attributes[0],
                                                 ("beta", "f32", "80000000"))), self.last, ("out",))]:
            self.assertNotEqual(self.key, canonical_region(self.inputs, (first, last), outputs))
        for view in [replace(self.x, storage="weight"), replace(self.x, byte_offset=2),
                     replace(self.x, strides=(4, 1)), replace(self.x, dtype="f16")]:
            inputs = (("x", view), self.inputs[1])
            self.assertNotEqual(self.key, canonical_region(inputs, (self.first, self.last), ("out",)))

    def test_reject(self):
        for first in [replace(self.first, inputs=("out",)), replace(self.first, inputs=("absent",)),
                      replace(self.first, pure=False), replace(self.first, outputs=(("a", self.x),)),
                      replace(self.first, outputs=(("x", self.x),)),
                      replace(self.first, outputs=(("a", replace(self.x, strides=())),))]:
            with self.assertRaises(ValueError):
                canonical_region(self.inputs, (first, self.last), ("out",))
        with self.assertRaises(ValueError):
            canonical_region(self.inputs, (self.first, self.last), ("a",))

    def test_multi_output(self):
        first = replace(self.first, outputs=self.first.outputs +
                        (("b", replace(self.x, storage="extra")),))
        left = canonical_region(self.inputs, (first, self.last), ("out", "b"))
        right = canonical_region(self.inputs, (first, replace(self.last, inputs=("b", "w"))),
                                 ("out", "a"))
        self.assertNotEqual(left, right)

    def test_runtime_scalars(self):
        for name in ("creation/uniform", "creation/bernoulli_scalar",
                     "sampling/top_k_top_p_sampling_from_logits"):
            spec = read_contract(ROOT / "contracts" / (name + ".json"))
            codec = generate(spec)
            for field in spec["invocation"]:
                self.assertNotIn("args." + field["name"], codec)
            scalar = dict(spec["invocation"][0], name="runtime_data")
            self.assertNotIn("args.runtime_data", generate(dict(spec, invocation=[scalar])))
            for kind in ("float", "double", "std::optional<double>"):
                live = dict(scalar, type=kind, default=0.25)
                self.assertNotIn("args.runtime_data", generate(dict(spec, invocation=[live])))
            for invalid in (dict(scalar, extra=True), dict(scalar, type="std::vector<int64_t>"),
                            dict(scalar, default=1 << 64)):
                with self.assertRaises(ValueError):
                    generate(dict(spec, invocation=[invalid]))

    def test_generated_keys(self):
        def spec(path):
            return read_contract(ROOT / "contracts" / (path + ".json"))
        add = spec("arithmetic/add")
        self.assertIn("key.representation(attrs.alpha)", generate(add))
        fill = generate(spec("creation/fill"))
        self.assertIn("contracts::Fill::RuleTraits::representation", fill)
        self.assertIn("key.representation(attrs.value)", fill)
        norm = generate(spec("normalization/fused_add_rms_norm"))
        self.assertIn("key.representation(attrs.epsilon)", norm)
        self.assertIn("std::get<2>(metadata)", norm)
        self.assertIn("aliases.add(args.weight)", norm)
        self.assertIn("aliases.add(args.inputs)", generate(spec("movement/cat")))
        with self.assertRaises(ValueError):
            generate(dict(add, invocation=["per_call"]))


if __name__ == "__main__":
    unittest.main()
