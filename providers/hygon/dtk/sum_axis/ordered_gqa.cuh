// Explicit alternative to reduce_nd for a dense [1,8,4,T,128] gradient.
// Pack adjacent outputs, never reduction terms. Plane lengths are multiples
// of 128, so neither a pair nor the final partial block can cross a head.
template <unsigned N>
__global__ void ordered_gqa(const __nv_bfloat16 *input, __nv_bfloat16 *out, unsigned plane) {
  static_assert(N == 1 || N == 2);
  const unsigned offset = (blockIdx.x * blockDim.x + threadIdx.x) * N;
  if (offset >= plane) return;
  const unsigned first = blockIdx.y * 4 * plane + offset;

  // Preserve reduce_nd's initial +0 (even for -0), ordered FP32 additions
  // and single final rounding. Copy BF16 bits without aliasing a vector type.
  constexpr unsigned bytes = N * sizeof(__nv_bfloat16);
  float sum[N] = {};
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    alignas(bytes) __nv_bfloat16 values[N];
    __builtin_memcpy(values, __builtin_assume_aligned(input + first + j * plane, bytes), bytes);
#pragma unroll
    for (unsigned k = 0; k < N; ++k)
      sum[k] += read_value(values[k]);
  }
  alignas(bytes) __nv_bfloat16 result[N];
#pragma unroll
  for (unsigned k = 0; k < N; ++k)
    result[k] = cast_value<__nv_bfloat16>(sum[k]);
  __builtin_memcpy(__builtin_assume_aligned(out + blockIdx.y * plane + offset, bytes), result, bytes);
}

Support supports_gqa(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
  const auto &x = args.input;
  if (x.dtype() != DataType::kBFloat16 || x.ndim() != 5 || x.size(0) != 1 ||
      x.size(1) != 8 || x.size(2) != 4 || x.size(3) < 256 || x.size(3) > 512 ||
      x.size(4) != 128 || !x.IsContiguous() || !nd_qualified(args, attrs) ||
      (attrs.dim->front() != 2 && attrs.dim->front() != -3) ||
      reinterpret_cast<std::uintptr_t>(x.data()) % alignof(__nv_bfloat16) ||
      reinterpret_cast<std::uintptr_t>(args.out.data()) % alignof(__nv_bfloat16))
    return Support::No("Ordered GQA Sum requires dense BF16 [1,8,4,256..512,128], axis 2, keepdim");
  return supports(ctx, args, attrs);
}

class OrderedGqaPlan final : public sdk::Implementation<Contract> {
 public:
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    const auto *input = static_cast<const __nv_bfloat16 *>(args.input.data());
    auto *out = static_cast<__nv_bfloat16 *>(const_cast<void *>(args.out.data()));
    const auto plane = static_cast<unsigned>(args.input.size(3)) * 128;
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    // Binding addresses may change after prepare.
    if ((reinterpret_cast<std::uintptr_t>(input) | reinterpret_cast<std::uintptr_t>(out)) % 4 == 0)
      ordered_gqa<2><<<dim3((plane + 511) / 512, 8), 256, 0, stream>>>(input, out, plane);
    else
      ordered_gqa<1><<<dim3((plane + 255) / 256, 8), 256, 0, stream>>>(input, out, plane);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
};
