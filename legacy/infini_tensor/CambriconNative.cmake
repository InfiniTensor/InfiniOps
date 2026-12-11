include_guard(GLOBAL)
include("${PROJECT_SOURCE_DIR}/providers/cambricon/bang/common/PinnedKernel.cmake")
include("${PROJECT_SOURCE_DIR}/providers/cambricon/cnnl/common/Runtime.cmake")

function(infiniops_attach_infinitensor_cambricon_native product bang_bridge)
  set(_root "${INFINIOPS_CAMBRICON_F43_ADD_PINNED_OPS}")
  set(_stage "${PROJECT_BINARY_DIR}/generated/infinitensor-cambricon-f43")
  set(_rms_host "${_stage}/host")
  infiniops_stage_cambricon_bang_input("${_root}" "${_stage}"
    native/cambricon/ops/copy/cnnl.h
    3d776c680135aeae5462be318714ff0f9786e2933fb2c9218f374cc0c262928d)
  infiniops_stage_cambricon_bang_input("${_root}" "${_stage}"
    native/cambricon/cnnl_utils.h
    265883932d1797d8f25c175445fb32d5883887e9c72523bc3787901f9e933afd)
  infiniops_stage_cambricon_bang_input("${_root}" "${_stage}"
    native/cambricon/cnrt_utils.h
    78020c8ae042f0034935024639cb8d08a8520e7f6440c43303e08c5a1a1a0bab)
  infiniops_stage_cambricon_bang_input("${_root}" "${_rms_host}"
    native/cambricon/ops/rms_norm/rms_norm.h
    86e693a0f927ac8857139682ea3f82ba41591277f3e11b392e34aadfbd482ccd)
  infiniops_stage_cambricon_bang_input("${_root}" "${_stage}"
    native/cambricon/ops/rms_norm/kernel.mlu
    aed7c2e1d2e6dcfaf39ff38255385bf37cd360c9f05fdf1d014f0d70d6a34fba)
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

  # The device translation unit needs the kernel helpers and launch declaration.
  # Compile the frozen host specialization separately against generated legacy bases.
  infiniops_add_cambricon_bang_kernel(infiniops_cambricon_f43_rms_norm_kernel rms_norm
    "${PROJECT_SOURCE_DIR}/providers/cambricon/bang/rms_norm" "${_stage}"
    DEVICE_HEADER rms_norm.h
    "${_stage}/native/cambricon/common.h" "${_stage}/data_type.h"
    "${_stage}/device.h" "${_stage}/common/traits.h")

  infiniops_resolve_cambricon_cnnl(_cnnl_include _cnnl)
  set(_copy "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/src/cambricon_copy.cc")
  target_sources(${product} PRIVATE "${_copy}")
  set_property(SOURCE "${_copy}" APPEND PROPERTY INCLUDE_DIRECTORIES
    "${_stage}" "${_cnnl_include}")
  # Old Neuware headers define the host half operators out of line. Compile
  # the Add and RmsNorm host wrappers in one translation unit.
  # Search the host wrapper before the device-only shim in the kernel stage.
  set_property(SOURCE "${bang_bridge}" APPEND PROPERTY INCLUDE_DIRECTORIES
    "${_rms_host}" "${_stage}" "${_cnnl_include}")
  target_link_libraries(${product} PRIVATE infiniops_cambricon_f43_rms_norm_kernel
    InfiniRT::BackendRuntime "${_cnnl}")
endfunction()
