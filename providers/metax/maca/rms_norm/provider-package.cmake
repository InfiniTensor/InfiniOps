if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX RMSNorm requires the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX RMSNorm requires an explicitly selected mxcc CXX toolchain")
endif()

if(NOT DEFINED INFINIOPS_METAX_RMS_PINNED_OPS)
  set(INFINIOPS_METAX_RMS_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for MetaX RMSNorm")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_metax_rms_native "${PROJECT_BINARY_DIR}/generated/metax-rms-norm-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_RMS_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_metax_rms_native}" "RMSNorm")

infiniops_add_provider_package(NAME metax_maca_rms_norm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/rms_norm
  SOURCES rms_norm.cc PRIVATE_HEADERS native-source.sha256 ../../../common/cuda_style/rms_norm/submission.h
  LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_rms_native}"
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_rms_norm PRIVATE -x maca -std=c++17)
set_property(TARGET infiniops_package_metax_maca_rms_norm PROPERTY
  INFINIOPS_METAX_PINNED_INCLUDE_DIR "${_metax_rms_native}")

if(INFINIOPS_ENABLE_TUNING)
  target_compile_definitions(infiniops_package_metax_maca_rms_norm PRIVATE INFINIOPS_TUNING_VARIANTS=1)
  set_property(TARGET infiniops_package_metax_maca_rms_norm APPEND PROPERTY
    INFINIOPS_TUNING_IDS metax.maca.rms_norm.b128)
endif()

if(INFINIOPS_ENABLE_TUNING)
  set_property(TARGET infiniops_package_metax_maca_rms_norm PROPERTY INFINIOPS_TUNING_TARGET ../../tuning_target.h)
  set_property(TARGET infiniops_package_metax_maca_rms_norm PROPERTY INFINIOPS_RECYCLABLE_PLAN_IDS metax.maca.rms_norm.b128)
endif()
