if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "KV decode needs an Ascend InfiniRT SDK")
endif()
set(INFINIOPS_ASCEND_KV_DECODE_INCLUDE "" CACHE PATH "CANN development include directory")
set(INFINIOPS_ASCEND_KV_DECODE_CANN "" CACHE PATH "CANN runtime root containing lib64 and opp")
option(INFINIOPS_ASCEND_KV_DECODE_DEFAULT "Select KV variants in a standalone SDK without other defaults" OFF)
set(_kv_inc "${INFINIOPS_ASCEND_KV_DECODE_INCLUDE}")
set(_kv_rt "${INFINIOPS_ASCEND_KV_DECODE_CANN}")
if(NOT IS_ABSOLUTE "${_kv_inc}" OR NOT IS_ABSOLUTE "${_kv_rt}")
  message(FATAL_ERROR "Set absolute INFINIOPS_ASCEND_KV_DECODE_INCLUDE and INFINIOPS_ASCEND_KV_DECODE_CANN")
endif()
file(STRINGS "${_kv_rt}/opp/version.info" _kv_version REGEX "^Version=9[.]1[.]0$")
if(NOT _kv_version)
  message(FATAL_ERROR "KV decode requires the qualified CANN 9.1.0 OPP")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_kv_rt}/opp/version.info")
function(_kv_decode_check path expected)
  file(SHA256 "${path}" actual)
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "KV decode SHA256 mismatch for ${path}: ${actual}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
endfunction()

# This deployment has separate development (8.2.RC1) and runtime (9.1.0) roots.
_kv_decode_check("${_kv_inc}/acl/acl.h" 2f7d5a0c56840ff17baab073c794a0b21417b4fe4d0c856ec602cf1e8056561e)
_kv_decode_check("${_kv_inc}/acl/acl_mdl.h" 82a22fcc0ef3dbdd09e236ef950e8fbc1b6ff541e227f9ac6fb59845e3963373)
_kv_decode_check("${_kv_inc}/acl/acl_rt.h" 1a51b64e91f7e3d06c3081011949933ca52131e25bbc03e3f2b5bdf500bfd7d4)
_kv_decode_check("${_kv_inc}/aclnn/acl_meta.h" 8411cc22f1df768ed2a5de8373091c12f5db165bab394c192a27540b3358fdb6)
_kv_decode_check("${_kv_inc}/aclnn/aclnn_base.h" 5d689833240d3adb86bca36bca9116acca1b65e4fc4c5af1956178c2460242d7)
_kv_decode_check("${_kv_inc}/aclnnop/aclnn_incre_flash_attention_v4.h" b6d16b07d003e52020dc3420180acb30a2c202bae4d081fb63a194446e2b3efd)
set(_kv_opapi a734f928a4eb8096d3a1a7505f81149dfcea4cdeb19caec5c1e5679bd58f9aba)
set(_kv_nnopbase d58b4faebcbcf945f95ffba95a6a5d165f87f7d06e99b7beecc5954f36b07e4c)
set(_kv_ascendcl 67ef83d7878072f24e04a59db02fcf6c99ca6a6dcd288d7bb6aae7e8b437c0aa)
set(_kv_libs)
foreach(_kv_name IN ITEMS opapi nnopbase ascendcl)
  set(_kv_path "${_kv_rt}/lib64/lib${_kv_name}.so")
  _kv_decode_check("${_kv_path}" "${_kv_${_kv_name}}")
  list(APPEND _kv_libs "${_kv_path}")
endforeach()

infiniops_add_provider_package(NAME ascend_aclnn_kv_decode ROOT "${CMAKE_CURRENT_LIST_DIR}"
  LANGUAGES CXX SOURCES kv_decode.cc
  PRIVATE_HEADERS ../common/status.h ../common/first_query_guard.h
    ../../common/stream_context.h ../../common/stream_binding.h
  REQUIRES_CONTRACTS attention/attention_with_kv_cache attention/attention_paged_decode_cpu_control
  INCLUDE_DIRS "${_kv_inc}" "${_kv_inc}/aclnn" "${_kv_inc}/aclnnop"
  LINK_LIBRARIES ${_kv_libs})
set_property(TARGET infiniops_package_ascend_aclnn_kv_decode APPEND PROPERTY INFINIOPS_LOCKED_LINK_INPUTS
  "${_kv_opapi}  aclnnIncreFlashAttentionV4  ${_kv_rt}/lib64/libopapi.so"
  "${_kv_opapi}  aclnnIncreFlashAttentionV4GetWorkspaceSize  ${_kv_rt}/lib64/libopapi.so"
  "${_kv_nnopbase}  aclCreateTensor  ${_kv_rt}/lib64/libnnopbase.so"
  "${_kv_ascendcl}  aclrtGetStreamOverflowSwitch  ${_kv_rt}/lib64/libascendcl.so")
if(INFINIOPS_ASCEND_KV_DECODE_DEFAULT)
  target_compile_definitions(infiniops_package_ascend_aclnn_kv_decode PRIVATE INFINIOPS_KV_DECODE_DEFAULT=1)
endif()
