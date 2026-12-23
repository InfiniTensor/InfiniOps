if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Foreach quotient requires Ascend InfiniRT")
endif()
set(INFINIOPS_ASCEND_FOREACH_QUOTIENT_CANN "" CACHE PATH "CANN toolkit for FP32 foreach quotient")
include("${CMAKE_CURRENT_LIST_DIR}/Arithmetic.cmake")
infiniops_add_provider_package(NAME ascend_ascendc_foreach_quotient
  ROOT "${CMAKE_CURRENT_LIST_DIR}" LANGUAGES CXX SOURCES provider.cc
  PRIVATE_HEADERS device/CMakeLists.txt device/device.cpp arithmetic.h Arithmetic.cmake ../../common/Cann82.cmake
    ../../common/LazyKernel.cmake ../../common/WriteKernelPin.cmake
    ../../common/lazy_ascendc.h ../../common/stream_binding.h ../../common/stream_context.h
  REQUIRES_CONTRACTS arithmetic/foreach_div_scalar arithmetic/foreach_addcdiv_scalar
  INCLUDE_DIRS "${_quotient_toolkit}/include"
  LINK_LIBRARIES "${_quotient_toolkit}/lib64/libascendcl.so")
infiniops_attach_foreach_arithmetic(infiniops_package_ascend_ascendc_foreach_quotient)
