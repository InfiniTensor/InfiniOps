if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "RGB patch gradients require the DTK InfiniRT SDK")
endif()
# A binding-limited registration needs its existing explicit default.
if(NOT "hygon/dtk/convolution_backward" IN_LIST _selected_packages)
  message(FATAL_ERROR "Assemble RGB patch BLAS alongside hygon/dtk/convolution_backward")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")

# Verify the same compatibility headers and DSO used for the measured SGEMM.
set(_patch_lock "${CMAKE_CURRENT_LIST_DIR}/dtk-26.04.sha256")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_patch_lock}")
file(STRINGS "${_patch_lock}" _patch_entries)
list(LENGTH _patch_entries _patch_count)
if(NOT _patch_count EQUAL 3)
  message(FATAL_ERROR "Incomplete DTK patch BLAS lock")
endif()
set(_patch_required include/cublas_v2.h include/cublas_api.h lib64/libcublas.so)
foreach(_patch_line IN LISTS _patch_entries)
  if(NOT _patch_line MATCHES "^([a-f0-9]+) (include/cublas_(api|v2)[.]h|lib64/libcublas[.]so)$")
    message(FATAL_ERROR "Invalid DTK patch BLAS lock entry")
  endif()
  list(REMOVE_ITEM _patch_required "${CMAKE_MATCH_2}")
  set(_patch_hash "${CMAKE_MATCH_1}")
  set(_patch_file "${HYGON_DTK_CUDA_ROOT}/${CMAKE_MATCH_2}")
  file(SHA256 "${_patch_file}" _patch_actual)
  if(NOT _patch_actual STREQUAL _patch_hash)
    message(FATAL_ERROR "Unexpected DTK 26.04 patch BLAS dependency: ${_patch_file}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_patch_file}")
endforeach()
if(_patch_required)
  message(FATAL_ERROR "Missing DTK patch BLAS dependencies: ${_patch_required}")
endif()

infiniops_add_provider_package(NAME hygon_dtk_patch_backward_blas ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS spatial/convolution_backward
  PRIVATE_HEADERS dtk-26.04.sha256 ../gemm/handle_policy.h ../gemm/submission.h ../../../common/workspace.h
  SOURCES patch.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}" "${_hygon_dtk_cublas}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_patch_backward_blas)
