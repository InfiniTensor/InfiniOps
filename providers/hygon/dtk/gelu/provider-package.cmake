include("${CMAKE_CURRENT_LIST_DIR}/../common/UnaryActivation.cmake")
infiniops_add_hygon_unary_activation(gelu "${CMAKE_CURRENT_LIST_DIR}" INFINIOPS_HYGON_GELU_PINNED_OPS)
