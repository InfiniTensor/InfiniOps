if(NOT TARGET InfiniOps::ProviderSDK)
  message(FATAL_ERROR "The typed Add ownership example requires an isolated installed-SDK consumer")
endif()

set(_typed_add_cann "${ASCEND_TYPED_ADD_CANN}")
if(NOT EXISTS "${_typed_add_cann}/include/aclnnop/aclnn_add.h")
  message(FATAL_ERROR "ASCEND_TYPED_ADD_CANN must point to the verified CANN toolkit")
endif()
file(SHA256 "${_typed_add_cann}/lib64/libascendcl.so" _typed_add_acl_hash)
file(SHA256 "${_typed_add_cann}/lib64/libnnopbase.so" _typed_add_base_hash)
file(SHA256 "${_typed_add_cann}/lib64/libopapi.so" _typed_add_op_hash)
if(NOT _typed_add_acl_hash STREQUAL "3b490d0a8f718eec846b76f2696e2d084e84e607015cbc668b3ddca6a4c4cdda"
   OR NOT _typed_add_base_hash STREQUAL "169e69b8fc3fc0e1f4ce0895fb8d535eaf80feb52b7574e26c50b7046580b6ce"
   OR NOT _typed_add_op_hash STREQUAL "5edd511efaf6f2ccb7cb00b58d9c918668f7f0f504f5667384bf4205735cef79")
  message(FATAL_ERROR "The Ascend typed Add example requires the measured CANN 8.2.RC1 libraries")
endif()

infiniops_add_provider_package(NAME ascend_typed_add
  ROOT "${CMAKE_CURRENT_LIST_DIR}" LANGUAGES CXX
  INCLUDE_DIRS "${_typed_add_cann}/include"
  LINK_LIBRARIES "${_typed_add_cann}/lib64/libascendcl.so"
    "${_typed_add_cann}/lib64/libnnopbase.so"
    "${_typed_add_cann}/lib64/libopapi.so")
