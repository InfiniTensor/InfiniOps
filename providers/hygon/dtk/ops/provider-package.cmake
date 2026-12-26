if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "DTK implementations require a Hygon InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
infiniops_hygon_dtk_options(_dtk_options hygon_dtk)
infiniops_add_implementation_tree(NAME hygon_dtk DEVICE hygon
  ROOT "${CMAKE_CURRENT_LIST_DIR}" EXTENSIONS cc cpp cxx LANGUAGES CXX
  CUDA_RUNTIME dtk INCLUDE_DIRS "${_hygon_dtk_include}"
  COMPILE_OPTIONS ${_dtk_options} LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}"
  PRIVATE_HEADERS ../Runtime.cmake)
