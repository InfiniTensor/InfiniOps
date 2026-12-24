if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon Embedding requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
if(NOT DEFINED INFINIOPS_HYGON_EMBEDDING_PINNED_OPS)
  set(INFINIOPS_HYGON_EMBEDDING_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for DTK Embedding")
endif()
set(_hygon_embedding_native "${PROJECT_BINARY_DIR}/generated/hygon-embedding-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_HYGON_EMBEDDING_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_hygon_embedding_native}" "Embedding")

infiniops_add_provider_package(NAME hygon_dtk_embedding ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256 ../common/device_qualification.h
    ../../../common/cuda_style/embedding/domain.h ../../../common/cuda_style/embedding/submission.h
  REQUIRES_CONTRACTS indexing/embedding
  SOURCES embedding.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_embedding_native}" "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart)
set_property(TARGET infiniops_package_hygon_dtk_embedding PROPERTY
  INFINIOPS_HYGON_PINNED_INCLUDE_DIR "${_hygon_embedding_native}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_embedding)
target_compile_definitions(infiniops_package_hygon_dtk_embedding PRIVATE WITH_HYGON=1)
