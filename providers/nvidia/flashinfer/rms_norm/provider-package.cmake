if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "FlashInfer RMSNorm requires the NVIDIA InfiniRT SDK")
endif()

set(INFINIOPS_FLASHINFER_RMS_SITE "" CACHE PATH
    "Site directory containing the flashinfer-python 0.6.12 wheel")
function(_infiniops_check_flashinfer_rms site)
  if(NOT IS_ABSOLUTE "${site}")
    message(FATAL_ERROR "Set INFINIOPS_FLASHINFER_RMS_SITE to an absolute wheel installation root")
  endif()
  file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/wheel.sha256" inputs)
  list(LENGTH inputs count)
  if(NOT count EQUAL 13)
    message(FATAL_ERROR "Incomplete FlashInfer RMSNorm source lock")
  endif()
  foreach(entry IN LISTS inputs)
    if(NOT entry MATCHES "^([0-9a-f]+) ([^ ]+)$")
      message(FATAL_ERROR "Invalid FlashInfer RMSNorm source lock")
    endif()
    set(expected "${CMAKE_MATCH_1}")
    set(path "${site}/${CMAKE_MATCH_2}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
    file(SHA256 "${path}" actual)
    if(NOT actual STREQUAL expected)
      message(FATAL_ERROR "FlashInfer RMSNorm wheel identity mismatch for ${path}")
    endif()
  endforeach()
endfunction()
_infiniops_check_flashinfer_rms("${INFINIOPS_FLASHINFER_RMS_SITE}")

infiniops_add_provider_package(NAME nvidia_flashinfer_rms_norm
  ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/rms_norm
  PRIVATE_HEADERS wheel.sha256 ../../cuda/common/active_stream.h
  SOURCES rms_norm.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${INFINIOPS_FLASHINFER_RMS_SITE}/flashinfer/data/include"
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
