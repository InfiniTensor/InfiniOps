if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "SwiGLU needs an Ascend InfiniRT SDK")
endif()
set(INFINIOPS_ASCEND_SWIGLU_INCLUDE "" CACHE PATH "CANN development include directory")
set(INFINIOPS_ASCEND_SWIGLU_CANN "" CACHE PATH "CANN runtime root containing lib64 and opp")
option(INFINIOPS_ASCEND_SWIGLU_FORWARD_DEFAULT "Use this variant as the sole packed SiLU forward default" OFF)
set(_sg_inc "${INFINIOPS_ASCEND_SWIGLU_INCLUDE}")
set(_sg_rt "${INFINIOPS_ASCEND_SWIGLU_CANN}")
if(NOT IS_ABSOLUTE "${_sg_inc}" OR NOT IS_ABSOLUTE "${_sg_rt}")
  message(FATAL_ERROR "Set absolute INFINIOPS_ASCEND_SWIGLU_INCLUDE and INFINIOPS_ASCEND_SWIGLU_CANN")
endif()
file(STRINGS "${_sg_rt}/opp/version.info" _sg_version REGEX "^Version=9[.]1[.]0$")
if(NOT _sg_version)
  message(FATAL_ERROR "SwiGLU requires the qualified CANN 9.1.0 OPP")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_sg_rt}/opp/version.info")
function(_swiglu_check path expected)
  file(SHA256 "${path}" actual)
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "SwiGLU SHA256 mismatch for ${path}: ${actual}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
endfunction()

# This deployment has separate development (8.2.RC1) and runtime (9.1.0) roots.
_swiglu_check("${_sg_inc}/acl/acl.h" 2f7d5a0c56840ff17baab073c794a0b21417b4fe4d0c856ec602cf1e8056561e)
_swiglu_check("${_sg_inc}/acl/acl_mdl.h" 82a22fcc0ef3dbdd09e236ef950e8fbc1b6ff541e227f9ac6fb59845e3963373)
_swiglu_check("${_sg_inc}/acl/acl_rt.h" 1a51b64e91f7e3d06c3081011949933ca52131e25bbc03e3f2b5bdf500bfd7d4)
_swiglu_check("${_sg_inc}/aclnn/acl_meta.h" 8411cc22f1df768ed2a5de8373091c12f5db165bab394c192a27540b3358fdb6)
_swiglu_check("${_sg_inc}/aclnn/aclnn_base.h" 5d689833240d3adb86bca36bca9116acca1b65e4fc4c5af1956178c2460242d7)
_swiglu_check("${_sg_inc}/aclnnop/aclnn_swi_glu.h" 20e999b2ccbeb985adf2142760491fa2730cd8cb69723dd3bf5c2c6ebdcef1e3)
_swiglu_check("${_sg_inc}/aclnnop/aclnn_swi_glu_grad.h" 7d0f7aeed66148b319d931b35d7b7abf360c103c3b5d01c3e93f33af00b8f8bd)
set(_sg_opapi a734f928a4eb8096d3a1a7505f81149dfcea4cdeb19caec5c1e5679bd58f9aba)
set(_sg_nnopbase d58b4faebcbcf945f95ffba95a6a5d165f87f7d06e99b7beecc5954f36b07e4c)
set(_sg_ascendcl 67ef83d7878072f24e04a59db02fcf6c99ca6a6dcd288d7bb6aae7e8b437c0aa)
set(_sg_libs)
foreach(_sg_name IN ITEMS opapi nnopbase ascendcl)
  set(_sg_path "${_sg_rt}/lib64/lib${_sg_name}.so")
  _swiglu_check("${_sg_path}" "${_sg_${_sg_name}}")
  list(APPEND _sg_libs "${_sg_path}")
endforeach()

infiniops_add_provider_package(NAME ascend_aclnn_swiglu ROOT "${CMAKE_CURRENT_LIST_DIR}"
  LANGUAGES CXX SOURCES swiglu.cc
  PUBLIC_HEADERS infiniops_swiglu/silu_and_mul_backward_v1.h
  PRIVATE_HEADERS ../common/status.h ../common/first_query_guard.h
    ../../common/stream_context.h ../../common/stream_binding.h
  REQUIRES_CONTRACTS activation/silu_and_mul activation/silu_and_mul_backward
  INCLUDE_DIRS "${_sg_inc}" "${_sg_inc}/aclnn" "${_sg_inc}/aclnnop"
  LINK_LIBRARIES ${_sg_libs})
set_property(TARGET infiniops_package_ascend_aclnn_swiglu APPEND PROPERTY INFINIOPS_LOCKED_LINK_INPUTS
  "${_sg_opapi}  aclnnSwiGlu  ${_sg_rt}/lib64/libopapi.so"
  "${_sg_opapi}  aclnnSwiGluGrad  ${_sg_rt}/lib64/libopapi.so"
  "${_sg_nnopbase}  aclCreateTensor  ${_sg_rt}/lib64/libnnopbase.so"
  "${_sg_ascendcl}  aclrtGetStreamOverflowSwitch  ${_sg_rt}/lib64/libascendcl.so")
if(INFINIOPS_ASCEND_SWIGLU_FORWARD_DEFAULT)
  target_compile_definitions(infiniops_package_ascend_aclnn_swiglu PRIVATE INFINIOPS_SWIGLU_FORWARD_DEFAULT=1)
endif()
