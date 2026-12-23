include("${CMAKE_CURRENT_LIST_DIR}/../linked_torch/TorchProvider.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
infiniops_metax_linked_torch_libraries(_metax_add_libraries)

if(NOT DEFINED INFINIOPS_METAX_ATEN_ADD_PINNED_OPS)
  set(INFINIOPS_METAX_ATEN_ADD_PINNED_OPS "" CACHE PATH
    "Fixed InfiniOps source for MACA ATen Add support headers")
endif()
set(_metax_add_native "${PROJECT_BINARY_DIR}/generated/metax-add-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_ATEN_ADD_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_metax_add_native}" "ATen Add")

infiniops_add_provider_package(NAME metax_maca_aten_add ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS arithmetic/add_v2 SOURCES add.cc LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_add_native}" LINK_LIBRARIES ${_metax_add_libraries})
infiniops_configure_metax_linked_torch(infiniops_package_metax_maca_aten_add)
