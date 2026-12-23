include("${CMAKE_CURRENT_LIST_DIR}/../linked_torch/TorchProvider.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
infiniops_metax_linked_torch_libraries(_metax_gemm_libraries)

if(NOT DEFINED INFINIOPS_METAX_ATEN_GEMM_PINNED_OPS)
  set(INFINIOPS_METAX_ATEN_GEMM_PINNED_OPS "" CACHE PATH
    "Fixed InfiniOps source for MACA ATen GEMM support headers")
endif()
set(_metax_gemm_native "${PROJECT_BINARY_DIR}/generated/metax-aten-gemm-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_ATEN_GEMM_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_metax_gemm_native}" "ATen GEMM")

infiniops_add_provider_package(NAME metax_maca_aten_gemm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS linear_algebra/gemm SOURCES gemm.cc LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_gemm_native}" LINK_LIBRARIES ${_metax_gemm_libraries})
infiniops_configure_metax_linked_torch(infiniops_package_metax_maca_aten_gemm)
