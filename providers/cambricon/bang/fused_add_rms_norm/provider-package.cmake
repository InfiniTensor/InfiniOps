include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedKernel.cmake")
if(NOT DEFINED INFINIOPS_CAMBRICON_FUSED_RMS_PINNED_OPS)
  set(INFINIOPS_CAMBRICON_FUSED_RMS_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for BANG fused residual RMSNorm")
endif()
set(_fused_rms_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-bang-fused-add-rms-norm")
set(_fused_rms_pinned "${INFINIOPS_CAMBRICON_FUSED_RMS_PINNED_OPS}")
infiniops_stage_cambricon_bang_input("${_fused_rms_pinned}" "${_fused_rms_dir}"
  native/cambricon/ops/fused_add_rms_norm/kernel.mlu
  a612a47c7696e5527df41d9076d8006dd8096b8adb5c71c44279c6900c6708e7)
infiniops_stage_cambricon_bang_dispatch_headers("${_fused_rms_pinned}" "${_fused_rms_dir}")
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_fused_add_rms_norm_kernel
  fused_add_rms_norm "${CMAKE_CURRENT_LIST_DIR}" "${_fused_rms_dir}"
  "${_fused_rms_dir}/native/cambricon/common.h" "${_fused_rms_dir}/data_type.h"
  "${_fused_rms_dir}/device.h" "${_fused_rms_dir}/common/traits.h")
set(_resident_inputs)
if(INFINIOPS_ENABLE_TUNING)
  set(_resident_inputs PRIVATE_HEADERS rows.h rows.mlu launch.h device_include.h submission.h)
  infiniops_add_cambricon_bang_kernel(infiniops_cambricon_resident_rms_kernel
    fused_add_rms_norm "${CMAKE_CURRENT_LIST_DIR}" "${_fused_rms_dir}"
    "${_fused_rms_dir}/native/cambricon/common.h" "${_fused_rms_dir}/data_type.h"
    "${_fused_rms_dir}/device.h" "${_fused_rms_dir}/common/traits.h"
    "${CMAKE_CURRENT_LIST_DIR}/rows.h"
    SOURCE "${CMAKE_CURRENT_LIST_DIR}/rows.mlu" OBJECT_NAME rows.o)
endif()
infiniops_add_provider_package(NAME cambricon_bang_fused_add_rms_norm
  ROOT "${CMAKE_CURRENT_LIST_DIR}" REQUIRES_CONTRACTS normalization/fused_add_rms_norm
  ${_resident_inputs}
  SOURCES fused_add_rms_norm.cc LANGUAGES CXX INCLUDE_DIRS "${_fused_rms_dir}"
  LINK_LIBRARIES infiniops_cambricon_fused_add_rms_norm_kernel InfiniRT::BackendRuntime)
set_property(TARGET infiniops_package_cambricon_bang_fused_add_rms_norm PROPERTY
  INFINIOPS_CAMBRICON_PINNED_INCLUDE_DIR "${_fused_rms_dir}")
if(INFINIOPS_ENABLE_TUNING)
  target_compile_definitions(infiniops_package_cambricon_bang_fused_add_rms_norm PRIVATE
    INFINIOPS_MLU_RMS_VARIANTS=1)
  target_link_libraries(infiniops_package_cambricon_bang_fused_add_rms_norm PRIVATE
    infiniops_cambricon_resident_rms_kernel)
  set_property(TARGET infiniops_package_cambricon_bang_fused_add_rms_norm APPEND PROPERTY
    INFINIOPS_TUNING_IDS
    cambricon.bang.fused_add_rms_norm.resident.block cambricon.bang.fused_add_rms_norm.resident.all)
endif()

if(INFINIOPS_ENABLE_TUNING)
  set_property(TARGET infiniops_package_cambricon_bang_fused_add_rms_norm PROPERTY INFINIOPS_TUNING_TARGET ../../tuning_target.h)
endif()
