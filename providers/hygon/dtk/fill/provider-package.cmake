if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon Fill requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
if(NOT DEFINED INFINIOPS_HYGON_FILL_PINNED_OPS)
  set(INFINIOPS_HYGON_FILL_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for Hygon Fill")
endif()
set(_hygon_fill_native "${PROJECT_BINARY_DIR}/generated/hygon-fill-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_HYGON_FILL_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_hygon_fill_native}" "Fill")

infiniops_add_provider_package(NAME hygon_dtk_fill ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../../../common/cuda_style/pointwise_layout.h native-source.sha256
    ../../../common/cuda_style/metadata.h ../../../common/cuda_style/fill/submission.h ../../../common/cuda_style/fill/domain.h
  REQUIRES_CONTRACTS creation/fill
  SOURCES fill.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_fill_native}" "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart)
set_property(TARGET infiniops_package_hygon_dtk_fill
  PROPERTY INFINIOPS_HYGON_PINNED_INCLUDE_DIR "${_hygon_fill_native}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_fill)
target_compile_definitions(infiniops_package_hygon_dtk_fill PRIVATE WITH_HYGON=1)
