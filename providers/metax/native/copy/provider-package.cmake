if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX Copy requires the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX Copy requires an explicitly selected mxcc CXX toolchain")
endif()

if(NOT DEFINED INFINIOPS_METAX_COPY_PINNED_OPS)
  set(INFINIOPS_METAX_COPY_PINNED_OPS "" CACHE PATH "Source of the fixed InfiniOps MetaX Copy kernel")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_metax_copy_native "${PROJECT_BINARY_DIR}/generated/metax-copy-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_COPY_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_metax_copy_native}" "Copy")

infiniops_add_provider_package(NAME metax_native_copy ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/copy
  SOURCES copy.cc LANGUAGES CXX CUDA_RUNTIME maca
  PRIVATE_HEADERS
    ../../../common/copy/direct_copy.h ../../../common/copy/transfer.h
    native-source.sha256 launch.h execution.h head_slice.cuh ../../maca/common/primary_handle.h
    ../../maca/common/transpose_columns.cuh
    ../../../common/copy/inline_layout.h
    ../../../common/cuda_style/copy/inline.cuh
    ../../../common/copy/rows.h
    ../../../common/cuda_style/copy/rows.cuh
  INCLUDE_DIRS "${_metax_copy_native}"
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_native_copy PRIVATE -x maca -std=c++17)
