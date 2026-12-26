if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "LayerNorm backward needs an Ascend InfiniRT SDK")
endif()
set(INFINIOPS_ASCEND_LN_BACKWARD_INCLUDE "" CACHE PATH "CANN development include directory")
set(INFINIOPS_ASCEND_LN_BACKWARD_CANN "" CACHE PATH "CANN runtime root containing lib64 and opp")
option(INFINIOPS_ASCEND_LN_BACKWARD_STANDALONE "Select direct LayerNorm backward in a standalone SDK" OFF)
set(_lnb_inc "${INFINIOPS_ASCEND_LN_BACKWARD_INCLUDE}")
set(_lnb_rt "${INFINIOPS_ASCEND_LN_BACKWARD_CANN}")
if(NOT IS_ABSOLUTE "${_lnb_inc}" OR NOT IS_ABSOLUTE "${_lnb_rt}")
  message(FATAL_ERROR "Set absolute INFINIOPS_ASCEND_LN_BACKWARD_INCLUDE and INFINIOPS_ASCEND_LN_BACKWARD_CANN")
endif()
file(STRINGS "${_lnb_rt}/opp/version.info" _lnb_version REGEX "^Version=9[.]1[.]0$")
if(NOT _lnb_version)
  message(FATAL_ERROR "LayerNorm backward requires the qualified CANN 9.1.0 OPP")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_lnb_rt}/opp/version.info")
function(_layer_norm_backward_check path expected)
  file(SHA256 "${path}" actual)
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "LayerNorm backward SHA256 mismatch for ${path}: ${actual}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
endfunction()

# This deployment has separate development (8.2.RC1) and runtime (9.1.0) roots.
_layer_norm_backward_check("${_lnb_inc}/acl/acl.h" 2f7d5a0c56840ff17baab073c794a0b21417b4fe4d0c856ec602cf1e8056561e)
_layer_norm_backward_check("${_lnb_inc}/acl/acl_base.h" 8c35572f2ea2491c30833fab4bb000a375675f1c22c327e21bcd524c2041caef)
_layer_norm_backward_check("${_lnb_inc}/acl/acl_mdl.h" 82a22fcc0ef3dbdd09e236ef950e8fbc1b6ff541e227f9ac6fb59845e3963373)
_layer_norm_backward_check("${_lnb_inc}/acl/acl_rt.h" 1a51b64e91f7e3d06c3081011949933ca52131e25bbc03e3f2b5bdf500bfd7d4)
_layer_norm_backward_check("${_lnb_inc}/aclnn/acl_meta.h" 8411cc22f1df768ed2a5de8373091c12f5db165bab394c192a27540b3358fdb6)
_layer_norm_backward_check("${_lnb_inc}/aclnn/aclnn_base.h" 5d689833240d3adb86bca36bca9116acca1b65e4fc4c5af1956178c2460242d7)
_layer_norm_backward_check("${_lnb_inc}/aclnnop/aclnn_layer_norm_backward.h" 87f5c979e714e0d4a8ae3f5707c397acfa8586f8731b1d5711cebaab8cfb8ef4)
_layer_norm_backward_check("${_lnb_inc}/aclnnop/aclnn_util.h" 83972511571e3cf45ad7d38c4739d417cdc65e3bdc79a3700f2f3f6e195e95d9)
_layer_norm_backward_check("${_lnb_rt}/opp/version.info" 841279757459d4eabc1c8cfea69d3e1dc0fc9db3eb0c18100294cd5c1301b9e6)
set(_lnb_opapi a734f928a4eb8096d3a1a7505f81149dfcea4cdeb19caec5c1e5679bd58f9aba)
set(_lnb_nnopbase d58b4faebcbcf945f95ffba95a6a5d165f87f7d06e99b7beecc5954f36b07e4c)
set(_lnb_ascendcl 67ef83d7878072f24e04a59db02fcf6c99ca6a6dcd288d7bb6aae7e8b437c0aa)
set(_lnb_libs)
foreach(_lnb_name IN ITEMS opapi nnopbase ascendcl)
  set(_lnb_path "${_lnb_rt}/lib64/lib${_lnb_name}.so")
  _layer_norm_backward_check("${_lnb_path}" "${_lnb_${_lnb_name}}")
  list(APPEND _lnb_libs "${_lnb_path}")
endforeach()

# opapi loads the neural-network implementation at runtime.
_layer_norm_backward_check("${_lnb_rt}/lib64/libopapi_nn.so" 64d3158c088188354e80dda754a403b99fa2ad8ee7c472cc5bf1597bc08042e7)

infiniops_add_provider_package(NAME ascend_aclnn_layer_norm_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  LANGUAGES CXX SOURCES layer_norm_backward.cc
  PRIVATE_HEADERS ../common/status.h ../common/first_query_guard.h
    ../../common/stream_context.h ../../common/stream_binding.h
  REQUIRES_CONTRACTS normalization/layer_norm_backward
  INCLUDE_DIRS "${_lnb_inc}" "${_lnb_inc}/aclnn" "${_lnb_inc}/aclnnop"
  LINK_LIBRARIES ${_lnb_libs})
set_property(TARGET infiniops_package_ascend_aclnn_layer_norm_backward APPEND PROPERTY INFINIOPS_LOCKED_LINK_INPUTS
  "${_lnb_opapi}  aclnnLayerNormBackward  ${_lnb_rt}/lib64/libopapi.so"
  "${_lnb_opapi}  aclnnLayerNormBackwardGetWorkspaceSize  ${_lnb_rt}/lib64/libopapi.so"
  "${_lnb_nnopbase}  aclCreateTensor  ${_lnb_rt}/lib64/libnnopbase.so"
  "${_lnb_ascendcl}  aclrtGetStreamOverflowSwitch  ${_lnb_rt}/lib64/libascendcl.so")
if(INFINIOPS_ASCEND_LN_BACKWARD_STANDALONE)
  target_compile_definitions(infiniops_package_ascend_aclnn_layer_norm_backward PRIVATE INFINIOPS_LN_BACKWARD_STANDALONE=1)
endif()
