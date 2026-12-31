include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_gemm_cnnl_headers _gemm_cnnl)
option(INFINIOPS_CAMBRICON_GEMM_FULL_FP32
  "Enable the qualified CNNL FP32-compute, TF32-disabled GEMM policy" OFF)
option(INFINIOPS_CAMBRICON_GEMM_BIAS
  "Enable the BF16 NT Addmm domain with a single output rounding" OFF)
set(_gemm_extra_sources)
set(_gemm_extra_contracts)
if(INFINIOPS_CAMBRICON_GEMM_BIAS)
  function(_gemm_check_dependency path expected)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
    file(SHA256 "${path}" actual)
    if(NOT actual STREQUAL expected)
      message(FATAL_ERROR "Unqualified CNNL Gemm bias dependency: ${path} (${actual})")
    endif()
  endfunction()
  _gemm_check_dependency("${_gemm_cnnl_headers}/cnnl.h"
    b5113158e8cea0fc455b12c70d6ab5426536d41b8983fa7074f0583d4913eb20)
  _gemm_check_dependency("${_gemm_cnnl}"
    cc7c1a878a936c167e612c09162926b37e17ffc592b38cb8c60ce1aea4abf93b)
  list(APPEND _gemm_extra_sources bias.cc)
  list(APPEND _gemm_extra_contracts linear_algebra/addmm)
endif()
infiniops_add_provider_package(NAME cambricon_cnnl_gemm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS linear_algebra/gemm ${_gemm_extra_contracts}
  PRIVATE_HEADERS submission.h ../common/runtime.h ../common/workspace.h ../common/Runtime.cmake
  SOURCES gemm.cc ${_gemm_extra_sources} LANGUAGES CXX INCLUDE_DIRS "${_gemm_cnnl_headers}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_gemm_cnnl}")
if(INFINIOPS_CAMBRICON_GEMM_FULL_FP32)
  target_compile_definitions(infiniops_package_cambricon_cnnl_gemm
    PRIVATE INFINIOPS_CAMBRICON_GEMM_FULL_FP32)
endif()

# Require the qualified CNNL to define the entry points at final ELF link.
if(INFINIOPS_CAMBRICON_GEMM_BIAS)
  set_property(TARGET infiniops_package_cambricon_cnnl_gemm APPEND PROPERTY
    INFINIOPS_LOCKED_LINK_INPUTS
      "cc7c1a878a936c167e612c09162926b37e17ffc592b38cb8c60ce1aea4abf93b  cnnlBatchMatMulEx  ${_gemm_cnnl}"
      "cc7c1a878a936c167e612c09162926b37e17ffc592b38cb8c60ce1aea4abf93b  cnnlSetBatchMatMulExBiasActive  ${_gemm_cnnl}")
endif()
