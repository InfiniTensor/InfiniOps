# KEEP_DTYPE mode 0 is qualified per complete SDK bundle on Ascend910B2C.
# The release manifest also pins OPP and driver. Do not mix library sets.
option(INFINIOPS_ASCEND_FULL_FP32_CANN91_PREVIEW
  "Use the CANN 9.1.0 preview bundle for enabled FullFp32 GEMM and Addmm" OFF)

function(infiniops_require_ascend_full_fp32 toolkit)
  infiniops_verify_ascend_aclnn_bundle("${toolkit}" "${INFINIOPS_ASCEND_FULL_FP32_CANN91_PREVIEW}")
endfunction()

function(infiniops_verify_ascend_aclnn_bundle toolkit cann91)
  if(cann91)
    if(INFINIOPS_ENABLE_LEGACY)
      message(FATAL_ERROR "The CANN 9.1.0 ACLNN preview requires the modern provider build")
    endif()
    set(_expected_ascendcl "67ef83d7878072f24e04a59db02fcf6c99ca6a6dcd288d7bb6aae7e8b437c0aa")
    set(_expected_nnopbase "d58b4faebcbcf945f95ffba95a6a5d165f87f7d06e99b7beecc5954f36b07e4c")
    set(_expected_opapi "a734f928a4eb8096d3a1a7505f81149dfcea4cdeb19caec5c1e5679bd58f9aba")
  else()
    set(_expected_ascendcl "3b490d0a8f718eec846b76f2696e2d084e84e607015cbc668b3ddca6a4c4cdda")
    set(_expected_nnopbase "169e69b8fc3fc0e1f4ce0895fb8d535eaf80feb52b7574e26c50b7046580b6ce")
    set(_expected_opapi "5edd511efaf6f2ccb7cb00b58d9c918668f7f0f504f5667384bf4205735cef79")
  endif()
  foreach(_component IN ITEMS ascendcl nnopbase opapi)
    file(SHA256 "${toolkit}/lib64/lib${_component}.so" _actual)
    if(NOT "${_actual}" STREQUAL "${_expected_${_component}}")
      message(FATAL_ERROR "Ascend requires the qualified native-library bundle: ${_component}")
    endif()
  endforeach()
endfunction()
