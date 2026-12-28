if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX Add requires the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX Add requires an explicitly selected mxcc CXX toolchain")
endif()

if(NOT DEFINED INFINIOPS_METAX_ADD_PINNED_OPS)
  set(INFINIOPS_METAX_ADD_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for MetaX Add")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_metax_add_native "${PROJECT_BINARY_DIR}/generated/metax-add-v2-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_ADD_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_metax_add_native}" "Add")

infiniops_add_provider_package(NAME metax_maca_add ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256 ../common/binary_plane.cuh ../training_backend.h ../common/primary_handle.h
    ../../../common/cuda_style/pointwise_layout.h
    ../../../common/cuda_style/metadata.h ../../../common/cuda_style/add/submission.h ../../../common/cuda_style/binary/submission.h
  REQUIRES_CONTRACTS arithmetic/add
  SOURCES add.cc LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_add_native}"
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_add PRIVATE -x maca -std=c++17)
set_property(TARGET infiniops_package_metax_maca_add PROPERTY
  INFINIOPS_METAX_PINNED_INCLUDE_DIR "${_metax_add_native}")
