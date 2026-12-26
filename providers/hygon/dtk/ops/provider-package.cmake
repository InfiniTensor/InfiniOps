if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "DTK implementations require a Hygon InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
infiniops_hygon_dtk_options(_dtk_options hygon_dtk)
# Keep stream validation unconditional. Isolate the tiled Cast experiment
# from the dense score converter for independent numerical comparisons.
option(INFINIOPS_HYGON_CAST_PLANES "Enable experimental gfx936 strided BF16/FP32 Cast tiles" OFF)
set(_dtk_private ../Runtime.cmake)
if(INFINIOPS_HYGON_CAST_PLANES)
  if(NOT INFINIOPS_HYGON_ARCH STREQUAL "gfx936")
    message(FATAL_ERROR "Tiled Cast requires gfx936")
  endif()
  set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/conversion/cast/strided.cc"
    APPEND PROPERTY COMPILE_DEFINITIONS INFINIOPS_HYGON_CAST_PLANES=1)
  list(APPEND _dtk_private provider-package.cmake)
endif()
option(INFINIOPS_HYGON_TILE_ATTENTION "Enable gfx936 BF16 packed attention tiles" OFF)
if(INFINIOPS_HYGON_TILE_ATTENTION)
  if(NOT INFINIOPS_HYGON_ARCH STREQUAL "gfx936")
    message(FATAL_ERROR "Tiled attention requires gfx936")
  endif()
  set_property(SOURCE
    "${CMAKE_CURRENT_LIST_DIR}/attention/flash_attn_varlen_func/dense.cc"
    "${CMAKE_CURRENT_LIST_DIR}/attention/flash_attn_varlen_backward/native.cc"
    APPEND PROPERTY COMPILE_DEFINITIONS INFINIOPS_HYGON_TILE_ATTENTION=1)
  # The source lock follows the two file-relative tiled.cuh includes.
  list(APPEND _dtk_private provider-package.cmake)
  list(REMOVE_DUPLICATES _dtk_private)
endif()
infiniops_add_implementation_tree(NAME hygon_dtk DEVICE hygon
  ROOT "${CMAKE_CURRENT_LIST_DIR}" EXTENSIONS cc cpp cxx LANGUAGES CXX
  CUDA_RUNTIME dtk INCLUDE_DIRS "${_hygon_dtk_include}"
  COMPILE_OPTIONS ${_dtk_options} LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}"
  PRIVATE_HEADERS ${_dtk_private})
