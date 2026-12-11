// One pinned source list for eager registration and linked descriptors.
INFINIOPS_CUDA_ATEN_BINDING(add, Add, CudaAtenAdd, 1)
INFINIOPS_CUDA_ATEN_BINDING(mul, Mul, CudaAtenMul, 8)
INFINIOPS_CUDA_ATEN_BINDING(relu, Relu, CudaAtenRelu, 8)
INFINIOPS_CUDA_ATEN_BINDING(gelu, Gelu, CudaAtenGelu, 8)
INFINIOPS_CUDA_ATEN_BINDING(sigmoid, Sigmoid, CudaAtenSigmoid, 8)
INFINIOPS_CUDA_ATEN_BINDING(silu, Silu, CudaAtenSilu, 8)
INFINIOPS_CUDA_ATEN_BINDING(avg_pool2d, AvgPool2d, CudaAtenAvgPool2d,
                           Slots::template value<Binding<AvgPool2d>>)
INFINIOPS_CUDA_ATEN_BINDING(cat, Cat, CudaAtenCat, Slots::template value<Binding<Cat>>)
INFINIOPS_CUDA_ATEN_BINDING(clip, Clip, CudaAtenClip, Slots::template value<Binding<Clip>>)
INFINIOPS_CUDA_ATEN_BINDING(expand_copy, ExpandCopy, CudaAtenExpandCopy,
                           Slots::template value<Binding<ExpandCopy>>)
INFINIOPS_CUDA_ATEN_BINDING(hardsigmoid, Hardsigmoid, CudaAtenHardsigmoid,
                           Slots::template value<Binding<Hardsigmoid>>)
INFINIOPS_CUDA_ATEN_BINDING(matmul, Matmul, CudaAtenMatmul, Slots::template value<Binding<Matmul>>)
INFINIOPS_CUDA_ATEN_BINDING(max_pool2d_with_indices, MaxPool2dWithIndices, CudaAtenMaxPool2dWithIndices,
                           Slots::template value<Binding<MaxPool2dWithIndices>>)
INFINIOPS_CUDA_ATEN_BINDING(mean, Mean, CudaAtenMean, Slots::template value<Binding<Mean>>)
INFINIOPS_CUDA_ATEN_BINDING(native_batch_norm, NativeBatchNorm, CudaAtenNativeBatchNorm,
                           Slots::template value<Binding<NativeBatchNorm>>)
INFINIOPS_CUDA_ATEN_BINDING(permute_copy, PermuteCopy, CudaAtenPermuteCopy,
                           Slots::template value<Binding<PermuteCopy>>)
INFINIOPS_CUDA_ATEN_BINDING(slice_copy, SliceCopy, CudaAtenSliceCopy,
                           Slots::template value<Binding<SliceCopy>>)
INFINIOPS_CUDA_ATEN_BINDING(softmax, Softmax, CudaAtenSoftmax, 8)
INFINIOPS_CUDA_ATEN_BINDING(convolution, Convolution, CudaAtenConvolution, 8)
