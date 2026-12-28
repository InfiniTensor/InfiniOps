"""Offline tests for optional FlashInfer ABI and SDK bindings."""
from contextlib import nullcontext
from pathlib import Path
import inspect
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from flashinfer_pack.catalog import discover
from flashinfer_pack.sdk import FlashInfer, Unsupported


class FlashInferPack(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        (self.root / "_build_meta.py").write_text('__version__ = "1.2.3"')
        (self.root / "__init__.py").write_text("""
from .pointwise import add as plus
try:
    from .extra import optional
except ImportError:
    pass
from .pointwise import Wrapper

def helper():
    from .other import private_import
""")
        (self.root / "pointwise.py").write_text("""
@flashinfer_api
def add(x, *, alpha=1): pass
class Wrapper:
    def run(self, x): pass
    def _skip(self): pass
def internal(): pass
""")
        group = self.root / "group"
        group.mkdir()
        (group / "__init__.py").write_text("""
from .recurrence import fusion
__all__ = ["fusion"]
__all__ += ["more"]
""")
        (group / "recurrence.py").write_text("""
@flashinfer_api(trace=sample)
def fusion(x): pass
def unrelated(x): pass
""")
        (self.root / "testing").mkdir()
        (self.root / "testing/__init__.py").write_text("from .model import bench")
        self.catalog = discover(self.root)
        self.sdk = object.__new__(FlashInfer)
        self.sdk.version = self.catalog["version"]
        self.sdk.catalog = self.catalog
        self.sdk._cache = {}
        self.sdk.device = SimpleNamespace(type="cuda", index=0)
        self.sdk.torch = SimpleNamespace(Tensor=type("Tensor", (), {}),
                                         cuda=SimpleNamespace(device=lambda d: nullcontext(),
                                                              current_device=lambda: 0,
                                                              stream=lambda s: nullcontext()))
        class Wrapper:
            def run(self, x):
                return x + 2
        self.sdk.module = SimpleNamespace(plus=lambda x, *, alpha=1: x + alpha, Wrapper=Wrapper)

    def test_public_exports_and_paths(self):
        self.assertEqual(self.catalog["version"], "1.2.3")
        names = self.catalog["candidates"]
        self.assertEqual(set(names), {"plus", "pointwise.add", "Wrapper", "Wrapper.run",
                                      "optional", "group.fusion", "group.more",
                                      "group.recurrence.fusion"})
        self.assertEqual(names["pointwise.add"]["alias_of"], "plus")
        self.assertEqual(names["plus"]["schema"], "x, *, alpha=1")
        self.assertEqual(names["optional"]["kind"], "unresolved")
        (self.root / "pointwise.py").write_text("def a(:")
        self.assertIn("pointwise.py", discover(self.root)["parse_failures"])

    def test_binding_and_signature_drift(self):
        fn = self.sdk.bind("plus")
        self.assertIs(fn, self.sdk.bind("plus", signature=str(inspect.signature(fn))))
        self.assertEqual(fn(4, alpha=3), 7)
        with self.assertRaises(TypeError):
            fn(4, 3)
        with self.assertRaises(Unsupported):
            self.sdk.bind("plus", signature="(x)")
        with self.assertRaises(Unsupported):
            self.sdk.bind("optional")
        with self.assertRaises(Unsupported):
            self.sdk.bind("unknown")
        with self.assertRaises(Unsupported):
            FlashInfer(platform="hygon")

    def test_repeat_revalidates_layout_and_device(self):
        fn = self.sdk.bind("plus")
        self.assertEqual(fn(3, alpha=2), 5)
        self.assertEqual(fn(4, alpha=4), 8)
        with self.assertRaises(TypeError):
            fn(4, beta=4)
        with self.assertRaises(TypeError):
            fn(alpha=4)
        with self.assertRaises(Unsupported):
            fn.invoke((3,), {"alpha": 2}, stream=SimpleNamespace(device="other"))
        bad = self.sdk.torch.Tensor()
        bad.device = SimpleNamespace(type="cuda", index=1)
        with self.assertRaises(Unsupported):
            fn(2, alpha={"nested": (bad,)})

    def test_owner_and_stream(self):
        owner = self.sdk.bind("Wrapper")()
        run = self.sdk.bind("Wrapper.run", owner=owner)
        self.assertEqual(run.invoke((3,), {}, stream=SimpleNamespace(device=self.sdk.device)), 5)
        with self.assertRaises(Unsupported):
            run.invoke((3,), {}, stream=SimpleNamespace(device="wrong"))
        with self.assertRaises(Unsupported):
            self.sdk.bind("Wrapper.run")
        with self.assertRaises(Unsupported):
            self.sdk.bind("Wrapper.__init__", owner=owner)
        tensor = self.sdk.torch.Tensor()
        tensor.device = SimpleNamespace(type="cuda", index=1)
        with self.assertRaises(Unsupported):
            run({"nested": [tensor]})

    def test_quantization_oracles(self):
        import math
        from flashinfer_pack import operators
        examples = {name.split("/")[-1]: cases for name, _, _, _, cases in operators.additional_cases()}
        for case in examples["segment_pack_bits"]:
            if case.get("expect_reject"):
                continue
            offsets = case["offsets"]["values"]
            little = case["attributes"]["little_endian"]
            result = []
            for a, b in zip(offsets, offsets[1:]):
                for i in range(a, b, 8):
                    bits = case["input"]["values"][i:min(i+8, b)]
                    result.append(sum(x << (j if little else 7-j) for j, x in enumerate(bits)))
            self.assertEqual(result, case["out"]["expected"])
        for case in examples["group_quantize_i8"]:
            if case.get("expect_reject"):
                continue
            width = case["attributes"]["group_size"]
            values = case["input"]["values"]
            for i, scale in enumerate(case["scales"]["expected"]):
                group = values[i*width:(i+1)*width]
                self.assertAlmostEqual(max(case["attributes"]["eps"], max(map(abs, group))) / 127, scale)
                self.assertEqual([math.floor(x/scale + .5) for x in group],
                                 case["out"]["expected"][i*width:(i+1)*width])

    def test_offset_and_sampling_oracles(self):
        import math
        from flashinfer_pack import generate, operators
        examples = {key.split("/")[-1]: [c for c in cases if "expect_reject" not in c]
                    for key, _, _, _, cases in (*generate.cases(), *operators.sampling_cases(),
                                                *operators.additional_cases())}
        rms = examples["rms_norm_offset"]
        self.assertEqual({case["input"]["dtype"] for case in rms}, set(generate.DTYPES))
        for case in rms:
            values = case["input"]["values"]
            width = case["input"]["shape"][-1]
            eps = case["attributes"].get("eps", 1e-6)
            for i in range(0, len(values), width):
                row = values[i:i+width]
                norm = math.sqrt(sum(x*x for x in row)/width + eps)
                for j, x in enumerate(row):
                    self.assertAlmostEqual(x * (1 + case["weight"]["values"][j]) / norm,
                                           case["out"]["expected"][i+j])
        for case in examples["sample_from_logits"]:
            width = case["logits"]["shape"][-1]
            for i, index in enumerate(case["out"]["expected"]):
                row = case["logits"]["values"][i*width:(i+1)*width]
                self.assertGreater(row[index] - max(row[:index] + row[index+1:]), 100)
        for case in examples["chain_speculative_sampling"]:
            batch, count, width = case["draft"]["shape"]
            for i in range(batch):
                draft = case["token_ids"]["values"][i*count:(i+1)*count]
                offset = i * (count+1)
                target = [case["target"]["values"][j*width:(j+1)*width].index(1)
                          for j in range(offset, offset + count+1)]
                matched = [x == y for x, y in zip(draft, target)]
                prefix = (matched + [False]).index(False)
                self.assertEqual(case["accepted"]["expected"][i], sum(matched))
                self.assertEqual(case["emitted"]["expected"][i], prefix)
                self.assertEqual(case["out"]["expected"][offset:offset+count+1],
                                 target[:prefix+1] + [-1]*(count-prefix))

    def test_prefill_layout_equivalence(self):
        from flashinfer_pack import operators
        for causal in (True, False):
            for long in (True, False):
                page, ragged = [operators.batch_example(p, 64, "float16", causal, long) for p in (True, False)]
                for key in ("query", "query_offsets", "out", "log2_lse"):
                    self.assertEqual(page[key], ragged[key])
                offsets = page["indptr"]["values"]
                for operand in ("key", "value"):
                    flattened = []
                    cache = page[operand + "_cache"]["values"]
                    for i, used in enumerate(page["last_page_len"]["values"]):
                        ids = page["indices"]["values"][offsets[i]:offsets[i+1]]
                        for j, index in enumerate(ids):
                            length = used if j == len(ids) - 1 else 2
                            flattened.extend(cache[128*index:128*index+64*length])
                    self.assertEqual(flattened, ragged[operand]["values"])

    def test_extension_generation(self):
        from flashinfer_pack.generate import generate
        headers = self.root / "sdk/flashinfer"
        (headers / "attention").mkdir(parents=True)
        (headers / "activation.cuh").write_text("""
template<typename T, float(*Activation)(const float&), uint32_t vec_size>
__global__ void act_and_mul_kernel(T* out, const T* input, const int d) {}
""")
        norm = headers / "norm.cuh"
        norm.write_text("""
template<typename T>
cudaError_t GemmaRMSNorm(T* input,T* weight,T* output,uint32_t batch_size,uint32_t d,
  uint32_t stride_input,uint32_t stride_output,float eps,bool enable_pdl,cudaStream_t stream) {}
""")
        (headers / "attention/cascade.cuh").write_text("""
template <typename DTypeIn, typename DTypeO>
cudaError_t MergeState(DTypeIn* v_a, float* s_a, DTypeIn* v_b, float* s_b, DTypeO* v_merged,
  float* s_merged, uint32_t seq_len, uint32_t num_heads, uint32_t head_dim, cudaStream_t stream) {}
template <typename DTypeIn, typename DTypeO>
cudaError_t MergeStates(DTypeIn* v, float* s, DTypeO* v_merged, float* s_merged,
  uint32_t num_index_sets, uint32_t seq_len, uint32_t num_heads, uint32_t head_dim, cudaStream_t stream) {}
""")
        (headers / "quantization.cuh").write_text("""
cudaError_t PackBits(bool* input, uint8_t* output, int64_t num_elements,
  BitOrder bitorder, cudaStream_t stream) {}
""")
        out = self.root / "out"
        generate(headers.parent, out)
        self.assertIn("INFINIOPS_FI_EXPLICIT_VECTOR_WIDTH",
                      (out / "providers/extensions.cu").read_text())
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertEqual(len(manifest["generated"]), 5)
        for path in (out / "contracts").glob("*/*.json"):
            doc = json.loads(path.read_text())
            suite = json.loads((out / "suites" / path.parent.name / path.name).read_text())
            self.assertEqual(suite["contract"], doc["id"] + "@1:Tensor.out")
            self.assertIsNone(suite["cases"][0].get("expect_reject"))
            self.assertEqual(suite["cases"][-1]["expect_reject"], "contract")
        self.assertEqual(set(manifest["skipped"]), {
            "top_k_renorm_probs", "top_p_renorm_probs", "rotary_embedding_from_positions",
            "scaled_dot_product_attention_state", "scatter_paged_kv", "sample_from_probs",
            "chain_speculative_sampling", "paged_decode_attention_state", "sample_from_logits",
            "group_quantize_i8", "segment_pack_bits",
            "paged_prefill_attention_state", "ragged_prefill_attention_state"})
        (headers / "sampling.cuh").write_text("""
template <typename DType>
cudaError_t TopPRenormProb(DType* probs, DType* renormed_prob, float* top_p_arr,
  uint32_t batch_size, float top_p_val, uint32_t d, cudaStream_t stream = 0) {}
""")
        (headers / "topk.cuh").write_text("""
template <typename DType, typename IdType>
cudaError_t RadixTopKRenormProbMultiCTA(DType* probs, DType* renormed_prob, IdType* top_k_arr,
  uint32_t batch_size, uint32_t top_k_val, uint32_t vocab_size,
  RadixRowState* row_states_buffer, bool deterministic = false, cudaStream_t stream = 0) {}
""")
        (headers / "pos_enc.cuh").write_text("""
template <typename DType, typename IdType>
cudaError_t BatchQKApplyRotaryPosIds(DType* q, DType* k, DType* q_rope, DType* k_rope,
  IdType* __restrict__ pos_ids, uint32_t nnz, uint32_t num_qo_heads, uint32_t num_kv_heads,
  uint32_t rotary_dim, uint32_t head_dim, size_t q_stride_n, size_t q_stride_h,
  size_t k_stride_n, size_t k_stride_h, size_t q_rope_stride_n, size_t q_rope_stride_h,
  size_t k_rope_stride_n, size_t k_rope_stride_h, bool interleave, float rope_scale,
  float rope_theta, cudaStream_t stream = nullptr) {}
""")
        from flashinfer_pack import operators
        for name, text in operators.ATTENTION.items():
            (headers / name).write_text(text)
        for mapping in (operators.PAGED_DECODE, operators.PAGED_PREFILL, operators.RAGGED_PREFILL):
            for name, text in mapping.items():
                with (headers / name).open("a") as f:
                    f.write(text)
        for header, signatures in operators.ADDITIONAL.values():
            with (headers / header).open("a") as f:
                f.write("\n".join(signatures))
        expanded = self.root / "with_optional"
        generate(headers.parent, expanded)
        full = json.loads((expanded / "manifest.json").read_text())
        from check_generated_packages import audit
        self.assertEqual(audit([expanded])["with_findings"], 0)
        self.assertEqual(full["skipped"], {})
        self.assertEqual(set(full["generated"]), set(manifest["generated"]) | set(manifest["skipped"]))
        for name in manifest["skipped"]:
            suite = json.loads(next((expanded / "suites").glob(f"*/{name}.json")).read_text())
            self.assertTrue(any(c.get("expect_reject") == "contract" for c in suite["cases"]))
            self.assertTrue(any("expect_reject" not in c for c in suite["cases"]))
            for c in suite["cases"]:
                if "expect_reject" in c:
                    for slot in c.values():
                        if isinstance(slot, dict) and "expected" in slot:
                            self.assertEqual(slot["expected"], slot["values"])
        self.assertEqual(len(list((expanded / "providers").glob("prefill*.cu"))), 4)
        self.assertEqual(len(list((expanded / "providers").glob("decode*.cu"))), 4)
        self.assertEqual(len(list((expanded / "providers").glob("paged_decode*.cu"))), 4)
        for prefix in ("paged_prefill", "ragged_prefill"):
            self.assertEqual(len(list((expanded / "providers").glob(prefix + "*.cu"))), 4)
        from flashinfer_pack import execution_tests
        guards = execution_tests.generate(expanded)
        self.assertEqual(guards.count("check_live_indices<"), 22)
        self.assertEqual(guards.count("rejected intact"), 22)
        for source in (expanded / "execution_tests").glob("*.json"):
            for case in json.loads(source.read_text()):
                self.assertEqual(case["expect_reject"], "execution")
                self.assertTrue(any(isinstance(t, dict) and t.get("placement") == "host"
                                    for t in case.values()))
        prefill = headers / "attention/prefill.cuh"
        prefill.write_text(prefill.read_text().replace("bool USE_TOKEN_HEAD_SF,", ""))
        page = headers / "page.cuh"
        page.write_text(page.read_text().replace("IdType* positions", "int* positions"))
        sampling = headers / "sampling.cuh"
        sampling.write_text(sampling.read_text().replace("MinPSamplingFromProb", "Unknown"))
        limited = self.root / "incompatible"
        generate(headers.parent, limited)
        reduced = json.loads((limited / "manifest.json").read_text())
        self.assertEqual(set(reduced["skipped"]), {
            "scaled_dot_product_attention_state", "scatter_paged_kv", "sample_from_probs",
            "paged_prefill_attention_state", "ragged_prefill_attention_state"})
        self.assertIn("chain_speculative_sampling", reduced["generated"])
        self.assertEqual(list((limited / "providers").glob("prefill*.cu")), [])
        topk = headers / "topk.cuh"
        topk.write_text(topk.read_text().replace("bool deterministic", "int mode"))
        partial = self.root / "partial"
        generate(headers.parent, partial)
        self.assertEqual(set(json.loads((partial / "manifest.json").read_text())["skipped"]),
                         set(reduced["skipped"]) | {"top_k_renorm_probs"})
        norm.write_text("")
        with self.assertRaisesRegex(ValueError, "signature"):
            generate(headers.parent, self.root / "drift")


if __name__ == "__main__":
    unittest.main()
