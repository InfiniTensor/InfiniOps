find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c [=[
import importlib.util
import json
import torch

def location(package):
    spec = importlib.util.find_spec(package)
    if spec is None:
        raise RuntimeError(f"{package} is missing from the selected Python environment")
    return next(iter(spec.submodule_search_locations))

print(json.dumps({
    "torch": location("torch"),
    "torch_mlu": location("torch_mlu"),
    "torch_mlu_ops": location("torch_mlu_ops"),
    "cxx11_abi": int(torch.compiled_with_cxx11_abi()),
}))
]=]
    OUTPUT_VARIABLE _cambricon_tmo_paths
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
)
string(JSON _torch_root GET "${_cambricon_tmo_paths}" torch)
string(JSON _mlu_root GET "${_cambricon_tmo_paths}" torch_mlu)
string(JSON _tmo_root GET "${_cambricon_tmo_paths}" torch_mlu_ops)
string(JSON _cxx11_abi GET "${_cambricon_tmo_paths}" cxx11_abi)
set(_torch_lib "${_torch_root}/lib")
set(_mlu_lib "${_mlu_root}/csrc/lib")
set(_tmo_lib "${_tmo_root}/lib")

find_library(INFINIOPS_TMO_TORCH NAMES torch HINTS "${_torch_lib}" NO_DEFAULT_PATH REQUIRED)
find_library(INFINIOPS_TMO_TORCH_CPU NAMES torch_cpu HINTS "${_torch_lib}" NO_DEFAULT_PATH REQUIRED)
find_library(INFINIOPS_TMO_C10 NAMES c10 HINTS "${_torch_lib}" NO_DEFAULT_PATH REQUIRED)
find_library(INFINIOPS_TMO_MLU NAMES torch_mlu HINTS "${_mlu_lib}" NO_DEFAULT_PATH REQUIRED)
find_library(INFINIOPS_TMO_OPS NAMES torch_mlu_ops HINTS "${_tmo_lib}" NO_DEFAULT_PATH REQUIRED)

add_library(infiniops_cambricon_tmo SHARED bridge.cc)
target_compile_features(infiniops_cambricon_tmo PRIVATE cxx_std_20)
target_compile_definitions(infiniops_cambricon_tmo PRIVATE "_GLIBCXX_USE_CXX11_ABI=${_cxx11_abi}")
target_include_directories(infiniops_cambricon_tmo SYSTEM PRIVATE
    "${_torch_root}/include"
    "${_torch_root}/include/torch/csrc/api/include"
    "${_mlu_root}/csrc/include"
    "${_tmo_root}/include"
    "${NEUWARE_HOME}/include"
)
target_link_libraries(infiniops_cambricon_tmo PRIVATE
    "${INFINIOPS_TMO_OPS}"
    "${INFINIOPS_TMO_MLU}"
    "${INFINIOPS_TMO_TORCH}"
    "${INFINIOPS_TMO_TORCH_CPU}"
    "${INFINIOPS_TMO_C10}"
    Python::Module
)
set_target_properties(infiniops_cambricon_tmo PROPERTIES
    INSTALL_RPATH "${_torch_lib};${_mlu_lib};${_tmo_lib}"
)
install(TARGETS infiniops_cambricon_tmo LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
