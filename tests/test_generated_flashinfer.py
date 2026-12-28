"""Exercise FlashInfer SDK selection without requiring CUDA on the host."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import generate_providers as providers


ADAPTER = ROOT / "providers/nvidia/flashinfer/generated/provider_adapter.py"
PACKED = "activation/silu_and_mul"
RMS = "normalization/rms_norm"
GROUPED = "normalization/grouped_rms_norm"
QK = "normalization/fused_qk_rms_norm"
FUSED = "normalization/fused_add_rms_norm"
RESIDUAL = "normalization/rms_norm_residual_fp32"

ACTIVATION = """
template<typename T, float (*Activation)(const float&)>
__global__ void act_and_mul_kernel(T * __restrict__ out,
                                  const T* __restrict__ input, const int d) {}
"""
CUTLASS = """
template<class T>
struct SiLu {
  CUTLASS_HOST_DEVICE T operator()(T const &value) const { return value; }
};
"""
NORM = """
template<class T>
cudaError_t RMSNorm(T* input, T* weight, T* output, uint32_t batch_size, uint32_t d,
                    uint32_t stride_input, uint32_t stride_output, float eps = 1e-6,
                    bool enable_pdl = false, cudaStream_t stream = nullptr) {}
"""
QK_NORM = """
template <typename T>
cudaError_t QKRMSNorm(T* input, T* weight, T* output, uint32_t batch_size, uint32_t num_heads,
                      uint32_t d, uint32_t stride_input_n, uint32_t stride_input_h,
                      uint32_t stride_output_n, uint32_t stride_output_h, float eps = 1e-5,
                      bool enable_pdl = false, cudaStream_t stream = 0) {}
"""


class GeneratedFlashInfer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.sdk = Path(tmp.name) / "include"
        self.headers = self.sdk / "flashinfer"
        self.headers.mkdir(parents=True)
        self.out = self.sdk / "gen"
        self.module, self.keys = providers.load_adapter(ADAPTER)

    def resolve(self, **selection):
        ctx = providers.Generation(ADAPTER.parent, self.sdk, ROOT / "contracts",
                                   "nvidia", self.keys, **selection)
        self.module.generate(ctx)
        providers.publish(ctx, self.out, ADAPTER)
        return ctx

    def cutlass(self, root):
        path = root / "cutlass/epilogue/thread/activation.h"
        path.parent.mkdir(parents=True)
        path.write_text(CUTLASS)
        return path

    def test_silu_requires_cutlass_and_tracks_exact_header(self):
        (self.headers / "activation.cuh").write_text(ACTIVATION)
        (self.headers / "norm.cuh").write_text(NORM)
        self.assertIn("CUTLASS", self.resolve().skipped[PACKED])
        with self.assertRaisesRegex(ValueError, "CUTLASS"):
            self.resolve(only=[PACKED])
        wheel = self.cutlass(self.sdk.parent / "cutlass/include")
        ctx = self.resolve()
        self.assertIn(wheel, ctx.dependencies)
        self.assertIn("cutlass/epilogue/thread/activation.h", ctx.metadata["headers_sha256"])
        self.assertEqual(self.keys - ctx.skipped.keys(), {PACKED, RMS, GROUPED})
        first = self.cutlass(self.sdk)
        for incompatible in (CUTLASS.replace("CUTLASS_HOST_DEVICE", ""),
                             CUTLASS.replace("SiLu", "SiLu<Array<T, 4>>"),
                             "/*" + CUTLASS + "*/"):
            first.write_text(incompatible)
            self.assertEqual(self.keys - self.resolve().skipped.keys(), {RMS, GROUPED})

    def test_header_selection_and_refresh(self):
        self.cutlass(self.sdk)
        header = self.headers / "activation.cuh"
        header.write_text(ACTIVATION)
        ctx = self.resolve()
        self.assertIn(header, ctx.dependencies)
        self.assertIn(self.headers, ctx.dependencies)
        self.assertEqual(self.keys - ctx.skipped.keys(), {PACKED})
        cu = self.out / "flashinfer.cu"
        self.assertIn("nvidia.flashinfer.silu_and_mul", cu.read_text())
        self.assertEqual(ctx.metadata["activation_launch"], "scalar_tail")
        self.assertNotIn("INFINIOPS_FI_EXPLICIT_VECTOR_WIDTH", cu.read_text())
        self.assertNotIn("norm.cuh", cu.read_text())
        stamp = cu.stat().st_mtime_ns
        self.resolve()
        self.assertEqual(stamp, cu.stat().st_mtime_ns)
        header.write_text("// removed")
        self.assertIn(PACKED, self.resolve().skipped)
        self.assertFalse(cu.exists())

    def test_incompatible_activation_callback(self):
        (self.headers / "activation.cuh").write_text(
            ACTIVATION.replace("const float&", "float"))
        with self.assertRaisesRegex(ValueError, "unavailable"):
            self.resolve(only=[PACKED])

    def test_explicit_vector_width_dispatch(self):
        self.cutlass(self.sdk)
        kernel = ACTIVATION.replace("float&)>", "float&), uint32_t vec_size>")
        header = self.headers / "activation.cuh"
        (self.headers / "norm.cuh").write_text(NORM)
        for marker in ("__global__", "__global__ __launch_bounds__(256)"):
            header.write_text(kernel.replace("__global__", marker))
            ctx = self.resolve(only=[PACKED])
            self.assertEqual(ctx.metadata["activation_launch"], "explicit_width")
            self.assertIn("#define INFINIOPS_FI_EXPLICIT_VECTOR_WIDTH 1",
                          (self.out / "flashinfer.cu").read_text())
        for incompatible in (kernel.replace("vec_size>", "vec_size, uint32_t kUnroll>"),
                             kernel.replace("uint32_t vec_size", "bool enable_pdl"),
                             kernel.replace("__global__", "__global__ __launch_bounds__(128)")):
            header.write_text(incompatible)
            ctx = self.resolve()
            self.assertEqual(self.keys - ctx.skipped.keys(), {RMS, GROUPED})
            self.assertIn("act_and_mul_kernel", ctx.skipped[PACKED])
            self.assertNotIn("activation.cuh", (self.out / "flashinfer.cu").read_text())
            with self.assertRaisesRegex(ValueError, "unavailable"):
                self.resolve(only=[PACKED])

    def test_old_or_incompatible_apis(self):
        header = self.headers / "norm.cuh"
        header.write_text(NORM)
        self.assertEqual(self.keys - self.resolve().skipped.keys(), {RMS, GROUPED})
        with self.assertRaisesRegex(ValueError, "unavailable"):
            self.resolve(only=[FUSED])
        for incompatible in (
            NORM.replace("uint32_t d", "size_t d"),
            NORM.replace("input, T* weight", "weight, T* input"),
            NORM.replace("cudaStream_t stream", "void* stream"),
            "/*" + NORM + "*/",
        ):
            header.write_text(incompatible)
            with self.assertRaisesRegex(ValueError, "unavailable"):
                self.resolve(only=[RMS])

    def test_related_contracts_probe_their_own_entry_points(self):
        header = self.headers / "norm.cuh"
        add_rms = NORM.replace("RMSNorm", "FusedAddRMSNorm").replace(
            "T* weight, T* output", "T* residual, T* weight").replace(
            "stride_output", "stride_residual")
        header.write_text(QK_NORM + add_rms)
        self.assertEqual(self.keys - self.resolve().skipped.keys(), {QK, FUSED, RESIDUAL})
        self.resolve(only=[RESIDUAL])
        cu = (self.out / "flashinfer.cu").read_text()
        self.assertIn('install<RmsNormResidualFp32>', cu)
        self.assertNotIn('fused_add_rms_norm', cu)
        header.write_text(QK_NORM.replace("stride_input_n", "stride_input_h") + NORM)
        self.assertEqual(self.keys - self.resolve().skipped.keys(), {RMS, GROUPED})
        with self.assertRaisesRegex(ValueError, "unavailable"):
            self.resolve(only=[QK])

    def test_dependency_on_pack_types_is_private_to_older_norm_headers(self):
        (self.headers / "norm.cuh").write_text(NORM)
        reduction = self.headers / "trtllm/common/reduceKernelUtils.cuh"
        reduction.parent.mkdir(parents=True)
        declaration = "typename PackType<T, SZ>::type batchWarpReduceSum();"
        reduction.write_text(declaration)
        ctx = self.resolve(only=[RMS])
        self.assertIn(reduction, ctx.dependencies)
        self.assertTrue(ctx.metadata["requires_fp8_pack_types"])
        cu = self.out / "flashinfer.cu"
        self.assertLess(cu.read_text().index("#define ENABLE_FP8"),
                        cu.read_text().index("#include <flashinfer/norm.cuh>"))
        reduction.write_text("#ifdef ENABLE_FP8\n" + declaration + "\n#endif")
        self.resolve(only=[RMS])
        self.assertNotIn("#define ENABLE_FP8", cu.read_text())

    def test_selection_tracks_header_contents(self):
        header = self.headers / "norm.cuh"
        header.write_text(NORM)
        (self.headers / "activation.cuh").write_text(ACTIVATION)
        a = self.resolve(only=[RMS])
        header.write_text(NORM.replace("1e-6", "1e-5"))
        b = self.resolve(exclude=[PACKED, GROUPED])
        self.assertNotEqual(a.metadata, b.metadata)
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["generated"][0]["contracts"], [RMS])
        self.assertIn(PACKED, manifest["skipped"])

    def test_online_softmax_preserves_argument_order(self):
        header = self.headers / "sampling.cuh"
        spec = """
template <typename DType>
cudaError_t OnlineSoftmax(DType* logits, DType* output, uint32_t batch_size, uint32_t d,
 DType* temperature_arr, DType temperature_val, void* workspace_buffer,
 size_t workspace_buffer_size_in_bytes, bool enable_pdl, cudaStream_t stream = 0) {}
"""
        header.write_text(spec)
        key = "reduction/softmax"
        ctx = self.resolve(only=[key])
        self.assertIn(header, ctx.dependencies)
        self.assertIn("nvidia.flashinfer.softmax", (self.out / "flashinfer.cu").read_text())
        header.write_text(spec.replace("batch_size, uint32_t d", "d, uint32_t batch_size"))
        with self.assertRaisesRegex(ValueError, "unavailable"):
            self.resolve(only=[key])

    def test_only_nvidia_sdk_accepted(self):
        ctx = providers.Generation(ADAPTER.parent, self.sdk, ROOT / "contracts",
                                   "cpu", self.keys)
        with self.assertRaisesRegex(ValueError, "CUDA SDK"):
            self.module.generate(ctx)


if __name__ == "__main__":
    unittest.main()
