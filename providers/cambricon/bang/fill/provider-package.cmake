include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedKernel.cmake")
if(NOT DEFINED INFINIOPS_CAMBRICON_FILL_PINNED_OPS)
  set(INFINIOPS_CAMBRICON_FILL_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for BANG Fill")
endif()
set(_fill_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-bang-fill")
infiniops_stage_cambricon_bang_input("${INFINIOPS_CAMBRICON_FILL_PINNED_OPS}" "${_fill_dir}"
  native/cambricon/ops/fill/kernel.mlu
  48c095d1e368719a6ff3d935e7abb12ac0d09042fcb88b05bf5bb668e01e81ab)
infiniops_stage_cambricon_bang_input("${INFINIOPS_CAMBRICON_FILL_PINNED_OPS}" "${_fill_dir}"
  native/cambricon/kernel_utils.h
  cb6784355c9af388af7d6e764d6cce735cbc0e347b4e6dd074ec7f67df3e9419)
infiniops_stage_cambricon_bang_input("${INFINIOPS_CAMBRICON_FILL_PINNED_OPS}" "${_fill_dir}"
  native/cambricon/data_type_.h
  03f66e3dc0e5458943009d5f4da0f0132e98e84de3eb1a2c84425ac57ff2d32a)
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_fill_kernel fill
  "${CMAKE_CURRENT_LIST_DIR}" "${_fill_dir}"
  SOURCE "${CMAKE_CURRENT_LIST_DIR}/rows.mlu"
  "${_fill_dir}/native/cambricon/ops/fill/kernel.mlu"
  "${CMAKE_CURRENT_LIST_DIR}/../common/rows.h" "${CMAKE_CURRENT_LIST_DIR}/../common/rows.mlu.h" "${_fill_dir}/native/cambricon/kernel_utils.h")
infiniops_add_provider_package(NAME cambricon_bang_fill ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS device_include.h launch.h ../common/PinnedKernel.cmake rows.mlu ../common/rows.h ../common/rows.mlu.h submission.h
  REQUIRES_CONTRACTS creation/fill creation/fill_from_tensor
  SOURCES fill.cc LANGUAGES CXX
  LINK_LIBRARIES infiniops_cambricon_fill_kernel InfiniRT::BackendRuntime)

option(INFINIOPS_CAMBRICON_DENSE_ZERO_AUTO
  "Prefer the BANG dense BF16 zero candidate for large fills instead of online sampling" OFF)
if(INFINIOPS_CAMBRICON_DENSE_ZERO_AUTO)
  target_compile_definitions(infiniops_package_cambricon_bang_fill PRIVATE
    INFINIOPS_CAMBRICON_DENSE_ZERO_AUTO=1)
endif()
