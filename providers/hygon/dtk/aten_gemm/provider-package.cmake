include("${CMAKE_CURRENT_LIST_DIR}/../linked_torch/TorchProvider.cmake")
infiniops_hygon_linked_torch_provider(hygon_dtk_aten_gemm gemm.cc linear_algebra/gemm)
