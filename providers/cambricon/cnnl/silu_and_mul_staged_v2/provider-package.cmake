include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_headers _cnnl)
infiniops_add_provider_package(NAME cambricon_cnnl_silu_and_mul_staged_v2 ROOT "${CMAKE_CURRENT_LIST_DIR}"
 REQUIRES_CONTRACTS activation/silu_and_mul_staged_v2 SOURCES staged.cc LANGUAGES CXX
 INCLUDE_DIRS "${_headers}" LINK_LIBRARIES InfiniRT::BackendRuntime "${_cnnl}")

include("${CMAKE_CURRENT_LIST_DIR}/../../common/Decode.cmake")
infiniops_cambricon_decode_profile(infiniops_package_cambricon_cnnl_silu_and_mul_staged_v2)
