if(NOT InfiniRT_WITH_HYGON)
 message(FATAL_ERROR "Hygon index pairs requires DTK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_index_put_pairs ROOT "${CMAKE_CURRENT_LIST_DIR}" REQUIRES_CONTRACTS indexing/index_put_pairs SOURCES index_put_pairs.cc LANGUAGES CXX CUDA_RUNTIME dtk INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart)
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_index_put_pairs)

# Both gather and scatter compile the same device-side bounds check.
get_filename_component(_bounds "${CMAKE_CURRENT_LIST_DIR}/../index_pairs/index_bounds.h" ABSOLUTE)
set_property(TARGET infiniops_package_hygon_dtk_index_put_pairs APPEND PROPERTY
  INFINIOPS_PROVIDER_SOURCES "${_bounds}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_bounds}")
unset(_bounds)
