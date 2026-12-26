// Explicit alternative to reduce_nd for a dense [1,8,4,T,128] gradient.
// One block per token and head. Keep the initial +0 (including for -0),
// four dependent FP32 additions in plane order, and one final BF16 round.
__global__ void ordered_gqa(const __nv_bfloat16 *input, __nv_bfloat16 *out) {
  const unsigned plane = gridDim.x * 128;
  const unsigned offset = blockIdx.x * 128 + threadIdx.x;
  const unsigned first = blockIdx.y * 4 * plane + offset;
  float value = 0;
#pragma unroll
  for (unsigned j = 0; j < 4; ++j)
    value += read_value(input[first + j * plane]);
  out[blockIdx.y * plane + offset] = cast_value<__nv_bfloat16>(value);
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
    const dim3 grid(static_cast<unsigned>(args.input.size(3)), 8);
    ordered_gqa<<<grid, 128, 0, static_cast<cudaStream_t>(ctx.stream)>>>(
        static_cast<const __nv_bfloat16 *>(args.input.data()),
        static_cast<__nv_bfloat16 *>(const_cast<void *>(args.out.data())));
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
};
