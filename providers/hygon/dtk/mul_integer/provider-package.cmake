if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon provider requires DTK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
get_filename_component(_hygon_dtk_root "${HYGON_DTK_CUDA_ROOT}/../.." REALPATH)
find_library(_hygon_dtk_hip_runtime NAMES amdhip64 galaxyhip
  PATHS "${_hygon_dtk_root}/lib" "${_hygon_dtk_root}/lib64" "${_hygon_dtk_root}/hip/lib"
  NO_DEFAULT_PATH REQUIRED)
infiniops_add_provider_package(NAME hygon_dtk_mul_integer ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/mul_integer
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/pointwise_layout.h
    ../../../common/cuda_style/mul_integer/kernel.cuh
  SOURCES mul_integer.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_mul_integer)
