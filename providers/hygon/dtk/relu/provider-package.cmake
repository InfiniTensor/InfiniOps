include("${CMAKE_CURRENT_LIST_DIR}/../common/UnaryActivation.cmake")
infiniops_add_hygon_unary_activation(relu "${CMAKE_CURRENT_LIST_DIR}" INFINIOPS_HYGON_RELU_PINNED_OPS)
