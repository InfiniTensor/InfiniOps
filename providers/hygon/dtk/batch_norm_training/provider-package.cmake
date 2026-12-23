if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon BatchNorm training requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
get_filename_component(_hygon_dtk_root "${HYGON_DTK_CUDA_ROOT}/../.." REALPATH)
find_library(_hygon_dtk_hip_runtime NAMES amdhip64 galaxyhip
  PATHS "${_hygon_dtk_root}/lib" "${_hygon_dtk_root}/lib64" "${_hygon_dtk_root}/hip/lib"
  NO_DEFAULT_PATH REQUIRED)
include("${CMAKE_CURRENT_LIST_DIR}/../linked_torch/HostCompiler.cmake")
if(NOT HYGON_DTK_MIOPEN_ROOT OR
   NOT EXISTS "${HYGON_DTK_MIOPEN_ROOT}/include/miopen/miopen.h" OR
   NOT EXISTS "${HYGON_DTK_MIOPEN_ROOT}/lib/libMIOpen.so")
  message(FATAL_ERROR "Hygon BatchNorm training requires DTK MIOpen headers and library")
endif()
infiniops_add_provider_package(NAME hygon_dtk_batch_norm_training ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS gradients.cc ../../../common/cuda_style/batch_norm/backward.cuh
    ../../../common/checked_create.h ../../../common/workspace.h
  REQUIRES_CONTRACTS normalization/batch_norm_training normalization/batch_norm_backward_v2
  SOURCES batch_norm_training.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}" "${HYGON_DTK_MIOPEN_ROOT}/include"
  LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}" "${HYGON_DTK_MIOPEN_ROOT}/lib/libMIOpen.so")
get_filename_component(_bn_frontend "${HYGON_DTK_CUDA_ROOT}/bin/nvcc" REALPATH)
get_filename_component(_bn_compiler "${CMAKE_CXX_COMPILER}" REALPATH)
if(_bn_compiler STREQUAL _bn_frontend)
  target_compile_definitions(infiniops_package_hygon_dtk_batch_norm_training PRIVATE INFINIOPS_BN_STRIDED_BACKWARD)
  # MIOpen uses HIP headers incompatible with the DTK CUDA frontend.
  # Keep the host translation unit separate from the device implementation.
  add_library(infiniops_dtk_bn_gradients STATIC "${CMAKE_CURRENT_LIST_DIR}/gradients.cc")
  set_target_properties(infiniops_dtk_bn_gradients PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(TARGET infiniops_build_settings)
    target_link_libraries(infiniops_dtk_bn_gradients PRIVATE infiniops_build_settings)
  else()
    target_link_libraries(infiniops_dtk_bn_gradients PRIVATE InfiniOps::ProviderSDK)
  endif()
  target_include_directories(infiniops_dtk_bn_gradients PRIVATE "${_hygon_dtk_include}")
  infiniops_hygon_dtk_device_code(infiniops_dtk_bn_gradients)
  target_link_libraries(infiniops_package_hygon_dtk_batch_norm_training PRIVATE infiniops_dtk_bn_gradients)
endif()
infiniops_hygon_linked_host_compiler(infiniops_package_hygon_dtk_batch_norm_training)
