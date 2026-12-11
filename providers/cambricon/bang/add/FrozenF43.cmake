include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedKernel.cmake")

function(infiniops_attach_cambricon_f43_add product bridge)
  set(INFINIOPS_CAMBRICON_F43_ADD_PINNED_OPS "" CACHE PATH
    "Verified f43 InfiniOps source snapshot for the fixed Cambricon Add")
  set(_package "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
  set(_stage "${PROJECT_BINARY_DIR}/generated/cambricon-bang-add-f43")
  set(_wrapper "${PROJECT_BINARY_DIR}/generated/cambricon-bang-add-f43-wrapper")
  set(_root "${INFINIOPS_CAMBRICON_F43_ADD_PINNED_OPS}")
  infiniops_stage_cambricon_bang_input("${_root}" "${_wrapper}"
    native/cambricon/ops/add/kernel.h
    cea201deebfc5e7a826b7115f030d33db6719dec75f1777ec1b8eb85bd9a660f)
  infiniops_stage_cambricon_bang_input("${_root}" "${_stage}"
    native/cambricon/ops/add/kernel.mlu
    a7947d62082efc3cd98f238b60ea968aade6223bd8fcd82e75a6520097247825)
  infiniops_stage_cambricon_bang_input("${_root}" "${_stage}"
    native/cambricon/common.h
    8e36dd0ab432d0b3022ac45130ef94c70356b194b04f5e7594fb7dab2f2b82ec)
  infiniops_stage_cambricon_bang_input("${_root}" "${_stage}"
    native/cambricon/data_type_.h
    1ea246b9cafe530b19e051737f7552df5f09c2079d186e07ecf12f4d97297b1e)
  infiniops_stage_cambricon_bang_input("${_root}" "${_stage}" dispatcher.h
    b531bab14814a748a0f1ecef9257e73fec5029c4fa7777f728d8c826d159eb76)
  infiniops_stage_cambricon_bang_input("${_root}" "${_stage}" data_type.h
    023fc976a06d5a0e09b8f64fef80c7e8b86744da28948a441ad790740dc4188a)
  infiniops_stage_cambricon_bang_input("${_root}" "${_stage}" device.h
    fdb14e8887ad178d67284b2c602f32aee80a5d6a7280cb0b60a1099f7d0970a5)
  infiniops_stage_cambricon_bang_input("${_root}" "${_stage}" common/traits.h
    61832b19ce1c9fbe92400a16894e8ade3aecc9cdeb59229671560dc02ef756ae)
  infiniops_add_cambricon_bang_kernel(infiniops_cambricon_f43_add_kernel add
    "${_package}" "${_stage}"
    "${_stage}/native/cambricon/common.h" "${_stage}/data_type.h"
    "${_stage}/device.h" "${_stage}/common/traits.h")
  target_sources(${product} PRIVATE "${bridge}")
  set_property(SOURCE "${bridge}" APPEND PROPERTY INCLUDE_DIRECTORIES
    "${_wrapper}" "${_stage}")
  # Unlike the newer runtime, f43's RT exposes the BANG half types to host code.
  set_property(SOURCE "${bridge}" APPEND PROPERTY COMPILE_OPTIONS
    -idirafter "$ENV{NEUWARE_HOME}/lib/clang/11.1.0/include")
  target_link_libraries(${product} PRIVATE infiniops_cambricon_f43_add_kernel
    InfiniRT::BackendRuntime)
endfunction()
