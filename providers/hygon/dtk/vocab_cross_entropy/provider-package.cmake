if(NOT InfiniRT_WITH_HYGON)
 message(FATAL_ERROR "Hygon provider requires DTK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_vocab_cross_entropy ROOT "${CMAKE_CURRENT_LIST_DIR}" REQUIRES_CONTRACTS loss/vocab_cross_entropy loss/vocab_cross_entropy_backward
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/vocab_loss/compute.cuh
  SOURCES provider.cc LANGUAGES CXX CUDA_RUNTIME dtk INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart)
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_vocab_cross_entropy)
