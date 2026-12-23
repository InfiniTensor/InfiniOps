if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon Add requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
if(NOT DEFINED INFINIOPS_HYGON_ADD_PINNED_OPS)
  set(INFINIOPS_HYGON_ADD_PINNED_OPS "" CACHE PATH
    "Fixed InfiniOps source for the DTK Add kernel")
endif()
set(_hygon_add_native "${PROJECT_BINARY_DIR}/generated/hygon-add-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_HYGON_ADD_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_hygon_add_native}" "Add")

infiniops_add_provider_package(NAME hygon_dtk_add_v2 ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/add_v2
  PRIVATE_HEADERS native-source.sha256 kernel.h qualification.h
    ../../../common/cuda_style/metadata.h ../../../common/cuda_style/binary/submission.h
    ../../../common/cuda_style/add/submission.h ../../../common/cuda_style/add/exact_alias.h
  SOURCES add_v2.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_add_native}" "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart)
set_property(TARGET infiniops_package_hygon_dtk_add_v2 PROPERTY
  INFINIOPS_HYGON_PINNED_INCLUDE_DIR "${_hygon_add_native}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_add_v2)
target_compile_definitions(infiniops_package_hygon_dtk_add_v2 PRIVATE WITH_HYGON=1)
