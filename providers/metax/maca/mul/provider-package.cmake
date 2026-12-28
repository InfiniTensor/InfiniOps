if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX Mul requires the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX Mul requires an explicitly selected mxcc CXX toolchain")
endif()

if(NOT DEFINED INFINIOPS_METAX_MUL_PINNED_OPS)
  set(INFINIOPS_METAX_MUL_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for MetaX Mul")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_metax_mul_native "${PROJECT_BINARY_DIR}/generated/metax-mul-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_MUL_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_metax_mul_native}" "Mul")

infiniops_add_provider_package(NAME metax_maca_mul ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256 ../common/binary_plane.cuh context.h ../common/primary_handle.h ../training_backend.h
    submission.h ../../../common/cuda_style/metadata.h ../../../common/cuda_style/mul/submission.h ../../../common/cuda_style/binary/submission.h
  REQUIRES_CONTRACTS arithmetic/mul
  SOURCES mul.cc LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_mul_native}"
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_mul PRIVATE -x maca -std=c++17)
set_property(TARGET infiniops_package_metax_maca_mul PROPERTY
  INFINIOPS_METAX_PINNED_INCLUDE_DIR "${_metax_mul_native}")
