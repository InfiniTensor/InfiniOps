include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_ordered_rms ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/ordered_rms_norm normalization/ordered_rms_norm_backward
  SOURCES provider.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_ordered_rms)
target_compile_options(infiniops_package_hygon_dtk_ordered_rms PRIVATE -ffp-contract=off)
