if(TARGET InfiniOps::infiniops AND NOT TARGET infiniops_build_settings)
  set(_metax_mrope_compat "${InfiniOps_ENABLE_LM_COMPAT}")
else()
  set(_metax_mrope_compat "${INFINIOPS_ENABLE_LM_COMPAT}")
endif()
if(NOT _metax_mrope_compat OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "The MetaX MRoPE extension requires the Linux LM compatibility SDK")
endif()

set(METAX_MROPE_SHARED_ROOT ""
  CACHE PATH "Source root containing the shared MRoPE device implementation")
include("${CMAKE_CURRENT_LIST_DIR}/../../../../../providers/common/cuda_style/PinnedInputs.cmake")
if(NOT METAX_MROPE_SHARED_ROOT)
  set(METAX_MROPE_SHARED_ROOT "${CMAKE_CURRENT_BINARY_DIR}/generated/pinned-mrope")
  infiniops_stage_cuda_style_inputs("" "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256"
    "${METAX_MROPE_SHARED_ROOT}" "MetaX mrope")
endif()
set(METAX_MROPE_CAST_ROOT "${PILOT_OLD_SOURCE}/src"
  CACHE PATH "Source root containing the pinned MetaX native caster")
set(_metax_mrope_sources "${CMAKE_CURRENT_BINARY_DIR}/generated/metax-mrope")

function(_metax_mrope_import root relative expected)
  set(path "${root}/${relative}")
  if(NOT EXISTS "${path}" OR IS_DIRECTORY "${path}")
    message(FATAL_ERROR "Missing MRoPE source input ${path}")
  endif()
  file(SHA256 "${path}" actual)
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "MRoPE source input differs from its verified bytes: ${path}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
  configure_file("${path}" "${_metax_mrope_sources}/${relative}" COPYONLY)
endfunction()

_metax_mrope_import("${METAX_MROPE_SHARED_ROOT}" native/cuda/ops/mrope/kernel.cuh
  15434f0b9108901d7944f0b7fee98eac6056b70c32eb62fb2cd670a7929961b7)
_metax_mrope_import("${METAX_MROPE_SHARED_ROOT}" native/cuda/caster.cuh
  fc3bbcb57e68b433361708b3117a1cfcf3a6a19c59998d2c4e00517248d44d64)
_metax_mrope_import("${METAX_MROPE_SHARED_ROOT}" caster.h
  ae4bee61bdaff3deb129bdf60e2eedb613d5b363ad67073c4d777282f142edde)
_metax_mrope_import("${METAX_MROPE_SHARED_ROOT}" data_type.h
  023fc976a06d5a0e09b8f64fef80c7e8b86744da28948a441ad790740dc4188a)
_metax_mrope_import("${METAX_MROPE_SHARED_ROOT}" device.h
  fdb14e8887ad178d67284b2c602f32aee80a5d6a7280cb0b60a1099f7d0970a5)
_metax_mrope_import("${METAX_MROPE_SHARED_ROOT}" common/traits.h
  61832b19ce1c9fbe92400a16894e8ade3aecc9cdeb59229671560dc02ef756ae)
_metax_mrope_import("${METAX_MROPE_CAST_ROOT}" native/cuda/metax/caster.cuh
  fd98570a8fc44b40b5de771d2e133b69caa1b0e127072581870d38c6858cd256)
_metax_mrope_import("${METAX_MROPE_CAST_ROOT}" native/cuda/metax/data_type_.h
  6d08c33366a28138b17e35962a0acdff550722341b5fab79ae64f85e11024c23)

include("${CMAKE_CURRENT_LIST_DIR}/../../../../../providers/metax/maca/VerifySDK.cmake")
infiniops_verify_maca_sdk("${METAX_LINKED_SDK_ROOT}")
set(_metax_mrope_runtime "${METAX_LINKED_SDK_ROOT}/lib/libmcruntime.so")
if(NOT EXISTS "${_metax_mrope_runtime}" OR
    NOT EXISTS "${METAX_LINKED_SDK_ROOT}/include/mcr/mc_runtime.h")
  message(FATAL_ERROR "Select the MACA SDK via METAX_LINKED_SDK_ROOT")
endif()
infiniops_add_provider_package(NAME metax_mrope ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_mrope_sources}" "${PROJECT_BINARY_DIR}/generated/compat/include"
  LINK_LIBRARIES "${_metax_mrope_runtime}")
target_include_directories(infiniops_package_metax_mrope SYSTEM PRIVATE "${METAX_LINKED_SDK_ROOT}/include")
target_compile_options(infiniops_package_metax_mrope PRIVATE -x maca -std=c++17 -fvisibility=hidden)
