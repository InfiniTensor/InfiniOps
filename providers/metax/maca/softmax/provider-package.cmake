if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX Softmax requires the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX Softmax requires an explicitly selected mxcc CXX toolchain")
endif()

if(NOT DEFINED INFINIOPS_METAX_SOFTMAX_PINNED_OPS)
  set(INFINIOPS_METAX_SOFTMAX_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for the MACA Softmax kernel")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_metax_softmax_native "${PROJECT_BINARY_DIR}/generated/metax-softmax-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_SOFTMAX_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_metax_softmax_native}" "Softmax")

infiniops_add_provider_package(NAME metax_maca_softmax ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS long_row.cuh ../training_backend.h ../common/primary_handle.h
    native-source.sha256 ../../../common/cuda_style/softmax/domain.h
    ../../../common/cuda_style/softmax/submission.h
  REQUIRES_CONTRACTS reduction/softmax SOURCES softmax.cc LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_softmax_native}" LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_softmax PRIVATE -x maca -std=c++17)
set_property(TARGET infiniops_package_metax_maca_softmax PROPERTY
  INFINIOPS_METAX_PINNED_INCLUDE_DIR "${_metax_softmax_native}")
