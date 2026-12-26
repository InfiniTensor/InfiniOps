include("${CMAKE_CURRENT_LIST_DIR}/../../cnnl/common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_cnnl_headers _cnnl)
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedKernel.cmake")
set(_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-vision-pooling")
file(MAKE_DIRECTORY "${_dir}/native/cambricon")
file(WRITE "${_dir}/native/cambricon/data_type_.h" "")
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_vision_pooling_kernel vision_pooling
 "${CMAKE_CURRENT_LIST_DIR}" "${_dir}" USES_SOURCE_HEADERS SOURCE "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu" "${CMAKE_CURRENT_LIST_DIR}/launch.h")
infiniops_add_provider_package(NAME cambricon_bang_vision_pooling ROOT "${CMAKE_CURRENT_LIST_DIR}"
 PRIVATE_HEADERS kernel.mlu
 REQUIRES_CONTRACTS spatial/max_pool2d spatial/avg_pool2d SOURCES vision_pooling.cc LANGUAGES CXX
 INCLUDE_DIRS "${_cnnl_headers}" LINK_LIBRARIES infiniops_cambricon_vision_pooling_kernel InfiniRT::BackendRuntime "${_cnnl}")
