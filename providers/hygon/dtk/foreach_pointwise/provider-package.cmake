if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon foreach pointwise requires DTK InfiniRT")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
# Resolve galaxyhip through the exact DTK distribution selected by Runtime.cmake.
get_filename_component(_hygon_foreach_dtk_root "${HYGON_DTK_CUDA_ROOT}/../.." REALPATH)
find_library(_hygon_foreach_hip_runtime
  NAMES amdhip64 galaxyhip
  PATHS "${_hygon_foreach_dtk_root}/lib"
        "${_hygon_foreach_dtk_root}/lib64"
        "${_hygon_foreach_dtk_root}/hip/lib"
  NO_DEFAULT_PATH REQUIRED)
infiniops_add_provider_package(NAME hygon_dtk_foreach_pointwise ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS
    arithmetic/foreach_add arithmetic/foreach_mul_scalar arithmetic/foreach_lerp_scalar
    arithmetic/foreach_addcmul_scalar arithmetic/foreach_addcdiv_scalar arithmetic/foreach_div_scalar
    arithmetic/foreach_add_scalar arithmetic/foreach_sqrt
  SOURCES foreach_pointwise.cc LANGUAGES CXX CUDA_RUNTIME dtk
  PRIVATE_HEADERS addcdiv_rows.cuh
  INCLUDE_DIRS "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart "${_hygon_foreach_hip_runtime}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_foreach_pointwise)
