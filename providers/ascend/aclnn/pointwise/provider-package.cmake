if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend ACLNN pointwise requires an Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_POINTWISE_PINNED_OPS)
  set(INFINIOPS_ASCEND_POINTWISE_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for ACLNN helpers")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_POINTWISE_CANN)
  set(INFINIOPS_ASCEND_POINTWISE_CANN "" CACHE PATH "CANN toolkit for Ascend pointwise")
endif()

set(_ascend_pointwise_toolkit "${INFINIOPS_ASCEND_POINTWISE_CANN}")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_POINTWISE_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_POINTWISE_PINNED_OPS}/src")
  message(FATAL_ERROR "Ascend ACLNN pointwise requires the fixed InfiniOps source snapshot")
endif()
if(NOT IS_ABSOLUTE "${_ascend_pointwise_toolkit}" OR
   NOT EXISTS "${_ascend_pointwise_toolkit}/include/aclnnop/aclnn_cast.h" OR
   NOT EXISTS "${_ascend_pointwise_toolkit}/include/aclnnop/aclnn_mul.h")
  message(FATAL_ERROR "Ascend pointwise requires CANN headers for ACLNN Cast and Mul")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_ascend_pointwise_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_POINTWISE_PINNED_OPS}/src" "${_ascend_pointwise_native}")
infiniops_ascend_aclnn_libraries(_ascend_pointwise_libraries "${_ascend_pointwise_toolkit}")
option(INFINIOPS_ASCEND_MUL_INTEGER_CANN91 "Enable wrapping integer Mul on pinned CANN 9.1" OFF)
set(_pointwise_sources providers/cast.cc providers/mul.cc)
set(_pointwise_contracts conversion/cast arithmetic/mul movement/copy)
set(_pointwise_headers execution.h mul_submission.h ../common/view_copy.h)
if(INFINIOPS_ASCEND_MUL_INTEGER_CANN91)
  include("${CMAKE_CURRENT_LIST_DIR}/../FullFp32.cmake")
  infiniops_verify_ascend_aclnn_bundle("${_ascend_pointwise_toolkit}" ON)
  list(APPEND _pointwise_sources providers/mul_integer.cc)
  list(APPEND _pointwise_contracts arithmetic/mul_integer)
  list(APPEND _pointwise_headers ../../common/stream_binding.h ../../common/stream_context.h)
endif()
infiniops_add_provider_package(NAME ascend_aclnn_pointwise ROOT "${CMAKE_CURRENT_LIST_DIR}"
  SOURCES ${_pointwise_sources}
  REQUIRES_CONTRACTS ${_pointwise_contracts}
  PRIVATE_HEADERS ${_pointwise_headers}
  LANGUAGES CXX
  INCLUDE_DIRS "${_ascend_pointwise_native}" "${_ascend_pointwise_toolkit}/include"
    "${_ascend_pointwise_toolkit}/include/aclnn" "${_ascend_pointwise_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_ascend_pointwise_libraries})
infiniops_ascend_decode_replay(ascend_aclnn_pointwise "${_ascend_pointwise_toolkit}")

option(INFINIOPS_ASCEND_CAST_CANN91_CAPTURE "Qualify CANN 9.1 BF16 decode Cast capture" OFF)
if(INFINIOPS_ASCEND_CAST_CANN91_CAPTURE)
  if(NOT INFINIOPS_ASCEND_ACLNN_DECODE_REPLAY)
    message(FATAL_ERROR "Cast capture requires the pinned CANN 9.1 decode profile")
  endif()
  get_filename_component(_capture_common "${CMAKE_CURRENT_LIST_DIR}/../../common" REALPATH)
file(REAL_PATH "${CMAKE_CURRENT_LIST_DIR}/../common/first_query_guard.h" _first_query)
  set(_cast_capture "${_first_query}"
                    "${CMAKE_CURRENT_LIST_DIR}/providers/cast_capture.h"
                    "${_capture_common}/stream_binding.h"
                    "${_capture_common}/stream_context.h")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_cast_capture})
  set_property(TARGET infiniops_package_ascend_aclnn_pointwise APPEND PROPERTY
    INFINIOPS_PROVIDER_SOURCES ${_cast_capture})
  target_compile_definitions(infiniops_package_ascend_aclnn_pointwise PRIVATE
    INFINIOPS_ASCEND_CAST_CANN91_CAPTURE=1)
  if(INFINIOPS_ASCEND_DYNAMIC_DECODE)
    target_compile_definitions(infiniops_package_ascend_aclnn_pointwise PRIVATE
      INFINIOPS_ASCEND_DYNAMIC_DECODE=1)
  endif()
endif()
