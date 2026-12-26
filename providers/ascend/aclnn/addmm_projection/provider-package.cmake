if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Addmm projection needs an Ascend InfiniRT SDK")
endif()
set(INFINIOPS_ASCEND_PROJECTION_INCLUDE "" CACHE PATH "CANN development include directory")
set(INFINIOPS_ASCEND_PROJECTION_CANN "" CACHE PATH "CANN runtime root containing lib64 and opp")
option(INFINIOPS_ASCEND_PROJECTION_STANDALONE "Use only when no other Ascend Addmm default is selected" OFF)
option(INFINIOPS_ASCEND_PROJECTION_DOMAIN "Extend a rejecting Addmm default with single-round BF16 bias fusion" OFF)
if(INFINIOPS_ASCEND_PROJECTION_DOMAIN AND INFINIOPS_ASCEND_PROJECTION_STANDALONE)
  message(FATAL_ERROR "Select either a domain extension or a standalone Addmm default")
endif()
set(_proj_inc "${INFINIOPS_ASCEND_PROJECTION_INCLUDE}")
set(_proj_rt "${INFINIOPS_ASCEND_PROJECTION_CANN}")
if(NOT IS_ABSOLUTE "${_proj_inc}" OR NOT IS_ABSOLUTE "${_proj_rt}")
  message(FATAL_ERROR "Set absolute INFINIOPS_ASCEND_PROJECTION_INCLUDE and INFINIOPS_ASCEND_PROJECTION_CANN")
endif()
file(STRINGS "${_proj_rt}/opp/version.info" _proj_version REGEX "^Version=9[.]1[.]0$")
if(NOT _proj_version)
  message(FATAL_ERROR "Addmm projection requires the qualified CANN 9.1.0 OPP")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_proj_rt}/opp/version.info")
function(_addmm_projection_check path expected)
  file(SHA256 "${path}" actual)
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "Addmm projection SHA256 mismatch for ${path}: ${actual}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
endfunction()

# This deployment has separate development (8.2.RC1) and runtime (9.1.0) roots.
_addmm_projection_check("${_proj_inc}/acl/acl.h" 2f7d5a0c56840ff17baab073c794a0b21417b4fe4d0c856ec602cf1e8056561e)
_addmm_projection_check("${_proj_inc}/acl/acl_mdl.h" 82a22fcc0ef3dbdd09e236ef950e8fbc1b6ff541e227f9ac6fb59845e3963373)
_addmm_projection_check("${_proj_inc}/acl/acl_rt.h" 1a51b64e91f7e3d06c3081011949933ca52131e25bbc03e3f2b5bdf500bfd7d4)
_addmm_projection_check("${_proj_inc}/aclnn/acl_meta.h" 8411cc22f1df768ed2a5de8373091c12f5db165bab394c192a27540b3358fdb6)
_addmm_projection_check("${_proj_inc}/aclnn/aclnn_base.h" 5d689833240d3adb86bca36bca9116acca1b65e4fc4c5af1956178c2460242d7)
_addmm_projection_check("${_proj_inc}/aclnnop/aclnn_addmm.h" 2f7561e64f235e2b2d1a52805cc2cf5a32cfe2b86e0017ea839d8f66957c2188)
_addmm_projection_check("${_proj_inc}/aclnnop/aclnn_util.h" 83972511571e3cf45ad7d38c4739d417cdc65e3bdc79a3700f2f3f6e195e95d9)
set(_proj_opapi a734f928a4eb8096d3a1a7505f81149dfcea4cdeb19caec5c1e5679bd58f9aba)
set(_proj_nnopbase d58b4faebcbcf945f95ffba95a6a5d165f87f7d06e99b7beecc5954f36b07e4c)
set(_proj_ascendcl 67ef83d7878072f24e04a59db02fcf6c99ca6a6dcd288d7bb6aae7e8b437c0aa)
set(_proj_libs)
foreach(_proj_name IN ITEMS opapi nnopbase ascendcl)
  set(_proj_path "${_proj_rt}/lib64/lib${_proj_name}.so")
  _addmm_projection_check("${_proj_path}" "${_proj_${_proj_name}}")
  list(APPEND _proj_libs "${_proj_path}")
endforeach()

infiniops_add_provider_package(NAME ascend_aclnn_addmm_projection ROOT "${CMAKE_CURRENT_LIST_DIR}"
  LANGUAGES CXX SOURCES projection.cc
  PRIVATE_HEADERS ../../../common/workspace.h ../common/status.h ../common/first_query_guard.h
    ../../common/stream_context.h ../../common/stream_binding.h
  REQUIRES_CONTRACTS linear_algebra/addmm
  INCLUDE_DIRS "${_proj_inc}" "${_proj_inc}/aclnn" "${_proj_inc}/aclnnop"
  LINK_LIBRARIES ${_proj_libs})
set_property(TARGET infiniops_package_ascend_aclnn_addmm_projection APPEND PROPERTY INFINIOPS_LOCKED_LINK_INPUTS
  "${_proj_opapi}  aclnnAddmm  ${_proj_rt}/lib64/libopapi.so"
  "${_proj_opapi}  aclnnAddmmGetWorkspaceSize  ${_proj_rt}/lib64/libopapi.so"
  "${_proj_nnopbase}  aclSetAclOpExecutorRepeatable  ${_proj_rt}/lib64/libnnopbase.so"
  "${_proj_nnopbase}  aclCreateTensor  ${_proj_rt}/lib64/libnnopbase.so"
  "${_proj_ascendcl}  aclrtGetStreamOverflowSwitch  ${_proj_rt}/lib64/libascendcl.so")
if(INFINIOPS_ASCEND_PROJECTION_STANDALONE)
  target_compile_definitions(infiniops_package_ascend_aclnn_addmm_projection PRIVATE INFINIOPS_PROJECTION_STANDALONE=1)
endif()
if(INFINIOPS_ASCEND_PROJECTION_DOMAIN)
  target_compile_definitions(infiniops_package_ascend_aclnn_addmm_projection PRIVATE INFINIOPS_PROJECTION_DOMAIN=1)
endif()
