if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon fused residual RMS requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
if(NOT DEFINED INFINIOPS_HYGON_FUSED_RMS_PINNED_OPS)
  set(INFINIOPS_HYGON_FUSED_RMS_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for the DTK fused residual RMS kernel")
endif()
set(_hygon_fused_rms_native "${PROJECT_BINARY_DIR}/generated/hygon-fused-rms-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_HYGON_FUSED_RMS_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_hygon_fused_rms_native}" "fused residual RMS")

infiniops_add_provider_package(NAME hygon_dtk_fused_add_rms_norm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/fused_add_rms_norm
  SOURCES fused_add_rms_norm.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_fused_rms_native}" "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart)
set_property(TARGET infiniops_package_hygon_dtk_fused_add_rms_norm PROPERTY
  INFINIOPS_HYGON_PINNED_INCLUDE_DIR "${_hygon_fused_rms_native}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_fused_add_rms_norm)
target_compile_definitions(infiniops_package_hygon_dtk_fused_add_rms_norm PRIVATE WITH_HYGON=1)

if(INFINIOPS_ENABLE_TUNING)
  set(_variants 128 512)
  list(JOIN _variants "," _blocks)
  target_compile_definitions(infiniops_package_hygon_dtk_fused_add_rms_norm PRIVATE
    "INFINIOPS_DTK_NORM_BLOCKS=${_blocks}")
  foreach(_variant IN LISTS _variants)
    set_property(TARGET infiniops_package_hygon_dtk_fused_add_rms_norm APPEND PROPERTY
      INFINIOPS_TUNING_IDS "hygon.dtk.fused_add_rms_norm.b${_variant}")
    set_property(TARGET infiniops_package_hygon_dtk_fused_add_rms_norm APPEND PROPERTY
      INFINIOPS_RECYCLABLE_PLAN_IDS "hygon.dtk.fused_add_rms_norm.b${_variant}")
  endforeach()
endif()

if(INFINIOPS_ENABLE_TUNING)
  set_property(TARGET infiniops_package_hygon_dtk_fused_add_rms_norm PROPERTY INFINIOPS_TUNING_TARGET ../../tuning_target.h)
endif()
