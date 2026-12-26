if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "FlashInfer staged gates require NVIDIA InfiniRT")
endif()
find_package(CUDAToolkit 12.8 REQUIRED)
set(INFINIOPS_FLASHINFER_SILU_ROOT "" CACHE PATH
    "Installed flashinfer directory from flashinfer-python 0.6.12")
function(_infiniops_gate_headers root output)
  if(NOT IS_ABSOLUTE "${root}")
    message(FATAL_ERROR "Set INFINIOPS_FLASHINFER_SILU_ROOT to an absolute wheel package directory")
  endif()
  # Use the same verified activation include closure as the packed provider.
  file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/../silu_and_mul/flashinfer.sha256" lock)
  list(LENGTH lock count)
  if(NOT count EQUAL 7)
    message(FATAL_ERROR "Incomplete FlashInfer activation lock")
  endif()
  foreach(item IN LISTS lock)
    if(NOT item MATCHES "^([0-9a-f]+)  ([a-zA-Z0-9_./]+)$")
      message(FATAL_ERROR "Malformed FlashInfer activation lock")
    endif()
    set(expected "${CMAKE_MATCH_1}")
    set(path "${root}/${CMAKE_MATCH_2}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
    file(SHA256 "${path}" actual)
    if(NOT actual STREQUAL expected)
      message(FATAL_ERROR "FlashInfer 0.6.12 SHA256 mismatch for ${path}")
    endif()
  endforeach()
  file(CONFIGURE OUTPUT "${output}/verified_gate.cuh"
    CONTENT "#include \"${root}/data/include/flashinfer/activation.cuh\"\n" @ONLY)
endfunction()
set(_fi_gate_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/flashinfer-gate")
_infiniops_gate_headers("${INFINIOPS_FLASHINFER_SILU_ROOT}" "${_fi_gate_dir}")
infiniops_add_provider_package(NAME nvidia_flashinfer_gated_activation
  ROOT "${CMAKE_CURRENT_LIST_DIR}" REQUIRES_CONTRACTS activation/gated_activation
  PRIVATE_HEADERS provider-package.cmake ../silu_and_mul/flashinfer.sha256 ../../cuda/common/active_stream.h
  SOURCES gated_activation.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${_fi_gate_dir}"
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
