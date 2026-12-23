if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon Addmm requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
get_filename_component(_hygon_dtk_root "${HYGON_DTK_CUDA_ROOT}/../.." REALPATH)
find_library(_hygon_dtk_hip_runtime NAMES amdhip64 galaxyhip
  PATHS "${_hygon_dtk_root}/lib" "${_hygon_dtk_root}/lib64" "${_hygon_dtk_root}/hip/lib"
  NO_DEFAULT_PATH REQUIRED)
if(NOT EXISTS "${_hygon_dtk_cublas}")
  message(FATAL_ERROR "Hygon Addmm requires the DTK BLAS library: ${_hygon_dtk_cublas}")
endif()
infiniops_add_provider_package(NAME hygon_dtk_addmm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../../../common/workspace.h ../../../common/cuda_style/addmm/layout.cuh
    ../../../common/cuda_style/gemm/layout.h ../gemm/handle_policy.h ../gemm/submission.h
  REQUIRES_CONTRACTS linear_algebra/addmm linear_algebra/gemm
  SOURCES addmm.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}" "${_hygon_dtk_cublas}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_addmm)
target_compile_definitions(infiniops_package_hygon_dtk_addmm PRIVATE WITH_HYGON=1)
