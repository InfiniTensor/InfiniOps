if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "FlashInfer residual RMSNorm requires NVIDIA InfiniRT")
endif()
set(INFINIOPS_FLASHINFER_RMS_SITE "" CACHE PATH
    "Site directory containing the flashinfer-python 0.6.12 wheel")

function(_infiniops_flashinfer_residual site generated)
  if(NOT IS_ABSOLUTE "${site}")
    message(FATAL_ERROR "Set INFINIOPS_FLASHINFER_RMS_SITE to the absolute wheel installation root")
  endif()
  # This kernel and RMSNorm come from the same translation unit in the wheel.
  set(lock "${CMAKE_CURRENT_LIST_DIR}/wheel.sha256")
  set(adapter "${CMAKE_CURRENT_LIST_DIR}/separate_outputs.py")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${lock}" "${adapter}")
  file(STRINGS "${lock}" inputs)
  list(LENGTH inputs count)
  if(NOT count EQUAL 13)
    message(FATAL_ERROR "Incomplete FlashInfer source lock")
  endif()
  foreach(entry IN LISTS inputs)
    if(NOT entry MATCHES "^([0-9a-f]+) ([a-zA-Z0-9_./-]+)$")
      message(FATAL_ERROR "Invalid FlashInfer source lock")
    endif()
    set(expected "${CMAKE_MATCH_1}")
    set(path "${site}/${CMAKE_MATCH_2}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
    file(SHA256 "${path}" actual)
    if(NOT actual STREQUAL expected)
      message(FATAL_ERROR "FlashInfer wheel identity mismatch for ${path}")
    endif()
  endforeach()
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  execute_process(COMMAND "${Python3_EXECUTABLE}" -I -B "${adapter}"
    "${site}/flashinfer/data/include/flashinfer/norm.cuh"
    OUTPUT_VARIABLE body COMMAND_ERROR_IS_FATAL ANY)
  file(CONFIGURE OUTPUT "${generated}/residual.cuh" CONTENT "@body@" @ONLY)
endfunction()

set(_fi_residual_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/fi-residual")
_infiniops_flashinfer_residual("${INFINIOPS_FLASHINFER_RMS_SITE}" "${_fi_residual_dir}")
infiniops_add_provider_package(NAME nvidia_flashinfer_rms_norm_residual_fp32
  ROOT "${CMAKE_CURRENT_LIST_DIR}" REQUIRES_CONTRACTS normalization/rms_norm_residual_fp32
  SOURCES residual.cu LANGUAGES CXX CUDA
  PRIVATE_HEADERS provider-package.cmake separate_outputs.py wheel.sha256 ../../cuda/plan_metadata.h
  INCLUDE_DIRS "${_fi_residual_dir}" "${INFINIOPS_FLASHINFER_RMS_SITE}/flashinfer/data/include"
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
