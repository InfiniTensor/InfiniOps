if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend foreach requires an Ascend InfiniRT SDK")
endif()
set(_foreach_toolkit "${INFINIOPS_ASCEND_GEMM_CANN}")
if(NOT IS_ABSOLUTE "${_foreach_toolkit}" OR
   NOT EXISTS "${_foreach_toolkit}/include/aclnnop/aclnn_foreach_add_list_v2.h" OR
   NOT EXISTS "${_foreach_toolkit}/include/aclnnop/aclnn_foreach_mul_scalar_v2.h")
  message(FATAL_ERROR "Ascend foreach requires the CANN V2 foreach headers")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
infiniops_ascend_aclnn_libraries(_foreach_libraries "${_foreach_toolkit}")
option(INFINIOPS_ASCEND_FOREACH_POINTWISE "Enable qualified Ascend foreach V2" OFF)
option(INFINIOPS_ASCEND_FOREACH_OPTIMIZER "Build Ascend FP32 foreach optimizer providers" OFF)
set(_foreach_optimizer_contracts)
if(INFINIOPS_ASCEND_FOREACH_OPTIMIZER)
  if(NOT INFINIOPS_ASCEND_FOREACH_POINTWISE)
    message(FATAL_ERROR "Ascend foreach optimizer requires the qualified pointwise package")
  endif()
  # Export the full optimizer contract group. For strict FP32 division, select
  # ascend/ascendc/foreach_quotient separately from these ACLNN kernels.
  list(APPEND _foreach_optimizer_contracts
    arithmetic/foreach_lerp_scalar
    arithmetic/foreach_addcmul_scalar
    arithmetic/foreach_addcdiv_scalar
    arithmetic/foreach_add_scalar
    arithmetic/foreach_div_scalar
    arithmetic/foreach_sqrt
  )
endif()
option(INFINIOPS_ASCEND_FOREACH_CANN91_PREVIEW "Validate foreach stream IDs with CANN 9.1" OFF)
# An explicit toolkit enables the private arithmetic kernel independently of
# which provider registries the consumer assembles into its target.
set(_foreach_arithmetic_inputs)
if(INFINIOPS_ASCEND_FOREACH_CANN91_PREVIEW AND INFINIOPS_ASCEND_FOREACH_QUOTIENT_CANN)
  set(_arithmetic ../../ascendc/foreach_quotient)
  include("${CMAKE_CURRENT_LIST_DIR}/${_arithmetic}/Arithmetic.cmake")
  list(APPEND _foreach_arithmetic_inputs
    ${_arithmetic}/Arithmetic.cmake ${_arithmetic}/arithmetic.h
    ${_arithmetic}/device/CMakeLists.txt ${_arithmetic}/device/device.cpp
    ../../common/Cann82.cmake ../../common/LazyKernel.cmake ../../common/WriteKernelPin.cmake
    ../../common/lazy_ascendc.h ../../common/stream_binding.h)
endif()
infiniops_add_provider_package(NAME ascend_aclnn_foreach_pointwise ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ${_foreach_arithmetic_inputs} ../../common/stream_context.h ../common/first_query_guard.h ../common/status.h
  REQUIRES_CONTRACTS arithmetic/foreach_add arithmetic/foreach_mul_scalar ${_foreach_optimizer_contracts}
  LANGUAGES CXX SOURCES foreach_pointwise.cc
  INCLUDE_DIRS "${_foreach_toolkit}/include" "${_foreach_toolkit}/include/aclnn" "${_foreach_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_foreach_libraries})
if(INFINIOPS_ASCEND_FOREACH_POINTWISE)
  target_compile_definitions(infiniops_package_ascend_aclnn_foreach_pointwise PRIVATE INFINIOPS_ASCEND_FOREACH_POINTWISE)
endif()

if(INFINIOPS_ASCEND_FOREACH_OPTIMIZER)
  target_compile_definitions(infiniops_package_ascend_aclnn_foreach_pointwise PRIVATE INFINIOPS_ASCEND_FOREACH_OPTIMIZER)
endif()

if(INFINIOPS_ASCEND_FOREACH_CANN91_PREVIEW)
  if(NOT INFINIOPS_ASCEND_FOREACH_POINTWISE)
    message(FATAL_ERROR "CANN 9.1 foreach preview requires qualified pointwise providers")
  endif()
  target_compile_definitions(infiniops_package_ascend_aclnn_foreach_pointwise
    PRIVATE INFINIOPS_ASCEND_FOREACH_CANN91_PREVIEW=1)
  if(_foreach_arithmetic_inputs)
    infiniops_attach_foreach_arithmetic(infiniops_package_ascend_aclnn_foreach_pointwise)
    target_compile_definitions(infiniops_package_ascend_aclnn_foreach_pointwise
      PRIVATE INFINIOPS_ASCEND_FOREACH_SCALED_ADD)
  endif()
endif()
