include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/../common/Cann82.cmake")

function(infiniops_ascend_torch_npu_runtime)
  if(TARGET infiniops_ascend_torch_npu_runtime)
    return()
  endif()
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT InfiniRT_WITH_ASCEND)
    message(FATAL_ERROR "Torch NPU requires an Ascend InfiniRT SDK on Linux")
  endif()
  set(INFINIOPS_ASCEND_TORCH_SITE "" CACHE PATH "Installed fixed torch and torch_npu Python site")
  set(INFINIOPS_ASCEND_TORCH_CANN "" CACHE PATH "CANN 8.2.RC1 toolkit for Torch NPU")
  if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_TORCH_SITE}" OR
     NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_TORCH_CANN}")
    message(FATAL_ERROR "Torch NPU requires absolute Torch site and CANN toolkit paths")
  endif()
  set(_torch "${INFINIOPS_ASCEND_TORCH_SITE}/torch")
  set(_npu "${INFINIOPS_ASCEND_TORCH_SITE}/torch_npu")
  set(_cann "${INFINIOPS_ASCEND_TORCH_CANN}")
  find_library(INFINIOPS_ASCEND_TORCH_PYTHON_LIBRARY
    NAMES python3.10 libpython3.10.so.1 REQUIRED)
  infiniops_require_cann82_input("${_torch}/lib/libtorch.so"
    6ec1772890c05dc8f4a4321946d1f0c5d3d8ec839dabbdb0a70a47efcbe7f0b5 "Torch")
  infiniops_require_cann82_input("${_torch}/lib/libtorch_cpu.so"
    7ba75b11bbcb70dc4e9790c2dbd44cc5025aa79b0c49a8f390004a701e3625d6 "Torch CPU")
  infiniops_require_cann82_input("${_torch}/lib/libc10.so"
    1b90e7d8c60253f97909014c129b02151d2b3a543bb7e7efc4c2daaa7435f4bf "Torch c10")
  infiniops_require_cann82_input("${_torch}/lib/libtorch_python.so"
    794aa4558a300488c2c6459667480d535108b7249d94d00d696daed4d26f433f "Torch Python")
  infiniops_require_cann82_input("${_npu}/lib/libtorch_npu.so"
    061b127f5071740dbb909d13b93feee2f3e240b1ba764ee078a421ab7cea07c9 "Torch NPU")
  infiniops_require_cann82_input("${_cann}/lib64/libascendcl.so"
    3b490d0a8f718eec846b76f2696e2d084e84e607015cbc668b3ddca6a4c4cdda "CANN runtime")
  infiniops_require_cann82_input("${_torch}/include/ATen/ops/max_pool2d.h"
    60e061742dce7baae782be8518764e21346808accf2671037f9f6870f9d39347 "Torch MaxPool header")
  set(_include "${_npu}/include/torch_npu/csrc")
  infiniops_require_cann82_input("${_include}/aten/common/from_blob.h"
    2317259239de245e61af936a05e87d556bf8fe0e3f4c17853885c222a09056a2 "Torch NPU tensor header")
  infiniops_require_cann82_input("${_include}/core/npu/NPUCachingAllocator.h"
    d16adcbbee0d6a071632358de7e00b4c357de0bfd326c4d3e42d712f73260fc3 "Torch NPU allocator header")
  infiniops_require_cann82_input("${_include}/core/npu/NPUGuard.h"
    c76d551fb0efb86f949bfe315f9a607b837444946a12fed2604636983af12fbc "Torch NPU guard header")
  infiniops_require_cann82_input("${_include}/core/npu/NPUStream.h"
    3d731445755f8e9b4507314e6e652a1b77b3b986524fe4f7130dc6fb2d2c9243 "Torch NPU stream header")

  # Only this private target uses Torch's ABI. The provider, SDK and consumer
  # use the normal product ABI and transfer plain values across the C interface.
  add_library(infiniops_ascend_torch_npu_runtime STATIC "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/backend.cc")
  set_target_properties(infiniops_ascend_torch_npu_runtime PROPERTIES
    POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
  target_compile_features(infiniops_ascend_torch_npu_runtime PRIVATE cxx_std_17)
  target_compile_options(infiniops_ascend_torch_npu_runtime PRIVATE
    -U_GLIBCXX_USE_CXX11_ABI -D_GLIBCXX_USE_CXX11_ABI=1)
  target_include_directories(infiniops_ascend_torch_npu_runtime SYSTEM PRIVATE
    "${_torch}/include" "${_torch}/include/torch/csrc/api/include"
    "${_npu}/include" "${_npu}/include/third_party/acl/inc" "${_cann}/include")
  target_link_libraries(infiniops_ascend_torch_npu_runtime PRIVATE
    "${_npu}/lib/libtorch_npu.so" "${_torch}/lib/libtorch.so"
    "${_torch}/lib/libtorch_cpu.so" "${_torch}/lib/libc10.so" "${_cann}/lib64/libascendcl.so"
    # The NPU wheel and its Torch Python dependency need the interpreter's
    # symbols even when the first consumer is a C++ executable.
    "-Wl,--push-state,--no-as-needed" "${_torch}/lib/libtorch_python.so"
    "${INFINIOPS_ASCEND_TORCH_PYTHON_LIBRARY}" "-Wl,--pop-state")
endfunction()
