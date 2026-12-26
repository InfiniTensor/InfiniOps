if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon Cast requires DTK InfiniRT")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_int_cast ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS conversion/cast PRIVATE_HEADERS ../../../common/cuda_style/mask_cast/convert.cuh
  SOURCES cast.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_int_cast)

option(INFINIOPS_HYGON_CAST_SCORE_ROWS "Enable experimental gfx936 4096-wide attention score Cast" OFF)
option(INFINIOPS_HYGON_CAST_SCORE_PACKED "Use experimental gfx936 packed Cast for attention scores" OFF)
if(INFINIOPS_HYGON_CAST_SCORE_ROWS AND INFINIOPS_HYGON_CAST_SCORE_PACKED)
  message(FATAL_ERROR "Select only one attention score Cast experiment")
endif()
if(INFINIOPS_HYGON_CAST_SCORE_ROWS OR INFINIOPS_HYGON_CAST_SCORE_PACKED)
  if(NOT INFINIOPS_HYGON_ARCH STREQUAL "gfx936")
    message(FATAL_ERROR "Attention score Cast requires gfx936")
  endif()
  if(INFINIOPS_HYGON_CAST_SCORE_PACKED)
    target_compile_definitions(infiniops_package_hygon_dtk_int_cast PRIVATE INFINIOPS_HYGON_CAST_SCORE_PACKED=1)
    # Lock the DTK architecture recipe as well, distinguishing the packed build from rows.
    set_property(TARGET infiniops_package_hygon_dtk_int_cast APPEND PROPERTY
      INFINIOPS_PRIVATE_HEADERS ../Runtime.cmake)
  else()
    target_compile_definitions(infiniops_package_hygon_dtk_int_cast PRIVATE INFINIOPS_HYGON_CAST_SCORE_ROWS=1)
  endif()
  set_property(TARGET infiniops_package_hygon_dtk_int_cast APPEND PROPERTY
    INFINIOPS_PRIVATE_HEADERS provider-package.cmake)
endif()
