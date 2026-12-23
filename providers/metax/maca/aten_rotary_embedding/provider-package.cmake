include("${CMAKE_CURRENT_LIST_DIR}/../linked_torch/TorchProvider.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
infiniops_metax_linked_torch_libraries(_metax_rotary_libraries)

if(NOT DEFINED INFINIOPS_METAX_ATEN_ROTARY_PINNED_OPS)
  set(INFINIOPS_METAX_ATEN_ROTARY_PINNED_OPS "" CACHE PATH
    "Fixed InfiniOps source for MACA ATen RotaryEmbedding support headers")
endif()

set(_metax_rotary_native "${PROJECT_BINARY_DIR}/generated/metax-aten-rotary-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_ATEN_ROTARY_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_metax_rotary_native}" "ATen RotaryEmbedding")

infiniops_add_provider_package(NAME metax_maca_aten_rotary_embedding ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS position/rotary_embedding SOURCES rotary_embedding.cc LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_rotary_native}" LINK_LIBRARIES ${_metax_rotary_libraries})
infiniops_configure_metax_linked_torch(infiniops_package_metax_maca_aten_rotary_embedding)
