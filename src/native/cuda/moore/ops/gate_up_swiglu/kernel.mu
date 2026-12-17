#include <musa_runtime.h>
#include <mutlass/device_kernel.h>

#include <cassert>

#include "mate/gemm/deep_gemm/mp31_bf16_gemm.hpp"
#include "native/cuda/moore/ops/gate_up_swiglu/kernel.h"

namespace infini::ops {
namespace {

using namespace mute;
using Element = mutlass::bfloat16_t;
using MatrixStride = Stride<int64_t, _1, int64_t>;
constexpr int kRows = 16;
constexpr int kColumns = 64;
constexpr int kGateColumns = kColumns / 2;
constexpr int kReduction = 128;

struct GateUpSwiGLUKernel {
  using Tile = Shape<Int<kRows>, Int<kColumns>, Int<kReduction>>;
  using Base =
      mate::deep_gemm::Mp31Bf16Gemm<mate::deep_gemm::GemmType::Normal, Element,
                                    Element, Element, MatrixStride,
                                    MatrixStride, MatrixStride, Tile, 3, 1>;
  using Pipeline = typename Base::PipelineAB;
  using MMA = typename Base::TiledMma;
  using LayoutA = typename Base::SmemLayoutA;
  using LayoutB = typename Base::SmemLayoutB;
  using WeightLayout = decltype(slice(
      make_coord(make_coord(_, _0{}), _),
      logical_divide(take<0, 2>(LayoutB{}), make_shape(Int<kGateColumns>{}))));
  using WeightCopy =
      decltype(make_tme_copy<Base::TmeBInnerHint, Base::TmeBOuterHint>(
          MP31_TME_LOAD{},
          make_tensor(make_gmem_ptr(static_cast<const Element*>(nullptr)),
                      make_shape(0, 0, 1), MatrixStride{}),
          WeightLayout{}));
  static constexpr int kSquad = Base::NumThreadsPerWarpSquad;
  static constexpr int MaxThreadsPerBlock = Base::MaxThreadsPerBlock;
  static constexpr int MinBlocksPerMultiprocessor = 1;
  static constexpr int SharedStorageSize = Base::SharedStorageSize;
  static constexpr int SmemAlignmentBytes = 4096;

  struct Params {
    typename Base::Params gemm;
    WeightCopy weights;
  };

  MUTLASS_DEVICE void operator()(Params const& params, char* scratch) {
    const auto& p = params.gemm;
    const int tile = blockIdx.x;
    auto& shared = *reinterpret_cast<typename Base::SharedStorage*>(scratch);
    mutlass::arch::allocate_async_barriers(Pipeline::NumBarriers);
    typename Pipeline::Params pipe_args;
    pipe_args.transaction_bytes = Base::TmeTransactionBytesAB;
    pipe_args.num_consumers = Base::NumMmaWarps;
    pipe_args.num_producers = 1;
    Pipeline pipeline(pipe_args, 0);
    auto a = make_tensor(make_smem_ptr(shared.smem_a.data()), LayoutA{});
    auto b = make_tensor(make_smem_ptr(shared.smem_b.data()), LayoutB{});
    const int thread = threadIdx.x;
    __syncthreads();

    if (thread < Base::NumThreadsPerWarp) {
      auto input_copy = p.tme_a.get_slice(0);
      auto input = p.tme_a.get_tme_tensor(make_shape(p.m, p.k, 1));
      auto input_tiles =
          local_tile(input, make_shape(Int<kRows>{}, Int<kReduction>{}, _1{}),
                     make_coord(_, _, _));
      auto weight_copy = params.weights.get_slice(0);
      auto weights = params.weights.get_tme_tensor(make_shape(p.n / 2, p.k, 2));
      auto weight_tiles = local_tile(
          weights, make_shape(Int<kGateColumns>{}, Int<kReduction>{}, _1{}),
          make_coord(_, _, _));
      auto halves = logical_divide(b, make_shape(Int<kGateColumns>{}));
      auto write = mutlass::make_producer_start_state<Pipeline>();
      MUTLASS_PRAGMA_NO_UNROLL
      for (int kb = 0; kb < p.k_blocks; ++kb) {
        pipeline.producer_acquire(write);
        const auto stage = write.index();
        const auto barrier = pipeline.producer_get_barrier_id(write);
        copy(p.tme_a.with(barrier),
             input_copy.partition_S(input_tiles(_, _, _0{}, 0, kb, 0)),
             input_copy.partition_D(a(_, _, stage)));
        copy(params.weights.with(barrier),
             weight_copy.partition_S(weight_tiles(_, _, _0{}, tile, kb, 0)),
             weight_copy.partition_D(halves(make_coord(_, _0{}), _, stage)));
        copy(params.weights.with(barrier),
             weight_copy.partition_S(weight_tiles(_, _, _0{}, tile, kb, 1)),
             weight_copy.partition_D(halves(make_coord(_, _1{}), _, stage)));
        ++write;
      }
    } else if (thread >= kSquad) {
      MMA mma;
      auto lane = mma.get_thread_slice(thread - kSquad);
      auto accum = partition_fragment_C(mma, take<0, 2>(Tile{}));
      fill(accum, 0.f);
      auto input = lane.make_fragment_A(lane.partition_A(a));
      auto weights = lane.make_fragment_B(lane.partition_B(b));
      typename Pipeline::PipelineState read;
      MUTLASS_PRAGMA_NO_UNROLL
      for (int kb = 0; kb < p.k_blocks; ++kb) {
        pipeline.consumer_wait(read);
        const auto stage = read.index();
        MUTE_UNROLL
        for (int tile_k = 0; tile_k < size<2>(input); ++tile_k) {
          mute::gemm(mma, input(_, _, tile_k, stage),
                     weights(_, _, tile_k, stage), accum);
        }
        mate::warpsquad_commit_batch();
        mate::warpsquad_wait();
        pipeline.consumer_release(read);
        ++read;
      }
      const auto coords = lane.partition_C(
          make_identity_tensor(make_shape(Int<kRows>{}, Int<kColumns>{})));
      MUTE_UNROLL
      for (int i = 0; i < size(accum); ++i) {
        shared.smem_a.data()[get<0>(coords(i)) * kColumns + get<1>(coords(i))] =
            Element(accum(i));
      }
    }

    // Round each projection to BF16 before applying the activation.
    __syncthreads();
    for (int i = thread; i < p.m * kGateColumns; i += MaxThreadsPerBlock) {
      const int row = i / kGateColumns;
      const int column = i % kGateColumns;
      const float gate = float(shared.smem_a.data()[row * kColumns + column]);
      const float up =
          float(shared.smem_a.data()[row * kColumns + kGateColumns + column]);
      const float inverse = __frcp_rn(__fadd_rn(1.f, __expf(-gate)));
      p.ptr_d[row * (p.n / 2) + tile * kGateColumns + column] =
          Element(__fmul_rn(__fmul_rn(gate, inverse), up));
    }
  }
};

}  // namespace

bool Operator<internal::GateUpSwiglu, Device::Type::kMoore>::supports(
    const Tensor input, const Tensor weight, Tensor out) {
  return input.ndim() == 2 && weight.ndim() == 2 && out.ndim() == 2 &&
         input.device() == weight.device() && input.device() == out.device() &&
         input.dtype() == rt::DataType::kBFloat16 &&
         weight.dtype() == input.dtype() && out.dtype() == input.dtype() &&
         input.size(0) > 0 && input.size(0) <= kRows && input.size(1) > 0 &&
         input.size(1) % kReduction == 0 && out.size(1) > 0 &&
         out.size(1) % kGateColumns == 0 && input.size(1) == weight.size(1) &&
         out.size(1) * 2 == weight.size(0) && out.size(0) == input.size(0) &&
         input.stride(1) == 1 && input.stride(0) == input.size(1) &&
         weight.stride(1) == 1 && weight.stride(0) == weight.size(1) &&
         out.stride(1) == 1 && out.stride(0) == out.size(1) &&
         reinterpret_cast<uintptr_t>(input.data()) % 16 == 0 &&
         reinterpret_cast<uintptr_t>(weight.data()) % 16 == 0;
}

void Operator<internal::GateUpSwiglu, Device::Type::kMoore>::operator()(
    const Tensor input, const Tensor weight, Tensor out) const {
  using Kernel = GateUpSwiGLUKernel;
  using Base = Kernel::Base;
  const int64_t reduction = input.size(1);
  const int64_t width = out.size(1);
  const Base::Arguments args{
      .ptr_a = static_cast<const Element*>(input.data()),
      .ptr_b = static_cast<const Element*>(weight.data()),
      .ptr_d = static_cast<Element*>(out.data()),
      .stride_a = make_stride(reduction, _1{}, int64_t{0}),
      .stride_b = make_stride(reduction, _1{}, int64_t{0}),
      .stride_d = make_stride(2 * width, _1{}, int64_t{0}),
      .m = static_cast<int>(input.size(0)),
      .n = static_cast<int>(2 * width),
      .k = static_cast<int>(reduction),
  };
  const auto weights =
      make_tensor(make_gmem_ptr(args.ptr_b), make_shape(width, reduction, 2),
                  make_stride(reduction, _1{}, width * reduction));
  const auto copy_weights =
      make_tme_copy<Base::TmeBInnerHint, Base::TmeBOuterHint>(
          MP31_TME_LOAD{}, weights, Kernel::WeightLayout{});
  const Kernel::Params params{Base::to_underlying_arguments(args),
                              copy_weights};
  mutlass::device_kernel<Kernel>
      <<<width / kGateColumns, Kernel::MaxThreadsPerBlock,
         Kernel::SharedStorageSize, static_cast<musaStream_t>(stream_)>>>(
          params);
  assert(musaGetLastError() == musaSuccess);
}

}  // namespace infini::ops
