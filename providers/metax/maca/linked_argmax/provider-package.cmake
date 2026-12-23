include("${CMAKE_CURRENT_LIST_DIR}/../linked_torch/TorchProvider.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
infiniops_metax_linked_torch_libraries(_metax_argmax_libraries)

if(NOT DEFINED INFINIOPS_METAX_ARGMAX_PINNED_OPS)
  set(INFINIOPS_METAX_ARGMAX_PINNED_OPS "" CACHE PATH
    "Fixed InfiniOps source for MACA ATen Argmax support headers")
endif()
set(_metax_argmax_native "${PROJECT_BINARY_DIR}/generated/metax-argmax-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_ARGMAX_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_metax_argmax_native}" "ATen Argmax")

infiniops_add_provider_package(NAME metax_maca_linked_argmax ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS reduction/argmax SOURCES argmax.cc LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_argmax_native}" LINK_LIBRARIES ${_metax_argmax_libraries})
infiniops_configure_metax_linked_torch(infiniops_package_metax_maca_linked_argmax)
