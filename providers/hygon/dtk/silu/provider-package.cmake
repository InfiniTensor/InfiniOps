include("${CMAKE_CURRENT_LIST_DIR}/../common/UnaryActivation.cmake")
infiniops_add_hygon_unary_activation(silu "${CMAKE_CURRENT_LIST_DIR}" INFINIOPS_HYGON_UNARY_SILU_PINNED_OPS)
