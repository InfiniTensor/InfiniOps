include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedKernel.cmake")
set(_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-optimizer-scalar")
file(MAKE_DIRECTORY "${_dir}/native/cambricon")
file(WRITE "${_dir}/native/cambricon/data_type_.h" "")
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_optimizer_scalar_kernel optimizer_scalar
 "${CMAKE_CURRENT_LIST_DIR}" "${_dir}" USES_SOURCE_HEADERS SOURCE "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu" "${CMAKE_CURRENT_LIST_DIR}/launch.h")
infiniops_add_provider_package(NAME cambricon_bang_optimizer_scalar ROOT "${CMAKE_CURRENT_LIST_DIR}"
 PRIVATE_HEADERS kernel.mlu
 REQUIRES_CONTRACTS arithmetic/div_scalar arithmetic/lerp_scalar SOURCES optimizer_scalar.cc LANGUAGES CXX
 INCLUDE_DIRS "$ENV{NEUWARE_HOME}/include" LINK_LIBRARIES infiniops_cambricon_optimizer_scalar_kernel InfiniRT::BackendRuntime)
