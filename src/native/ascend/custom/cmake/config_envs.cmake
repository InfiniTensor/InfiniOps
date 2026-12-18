# Find the Python binary.
find_program(PYTHON_EXECUTABLE NAMES python3)

if (NOT EXISTS ${PYTHON_EXECUTABLE})
    message(FATAL_ERROR "`python3` is not found; install Python first.")
endif ()

# Get `torch`, `torch_npu`, and `pybind11` paths via a Python helper.
execute_process(
        COMMAND ${PYTHON_EXECUTABLE} "-c"
        "import json; import torch; import torch_npu; import os; import pybind11; import sysconfig;
torch_dir = os.path.realpath(os.path.dirname(torch.__file__));
torch_npu_dir = os.path.realpath(os.path.dirname(torch_npu.__file__));
pybind11_dir = os.path.realpath(os.path.dirname(pybind11.__file__));
abi_enabled=torch.compiled_with_cxx11_abi();
python_include_dir = sysconfig.get_path('include');
print('INFINI_ENV=' + json.dumps([torch_dir, torch_npu_dir, pybind11_dir, str(abi_enabled), python_include_dir]))
        "
        RESULT_VARIABLE EXEC_RESULT
        OUTPUT_VARIABLE probe_output)

# Driver initialization may print diagnostics to stdout on build-only hosts.
string(REGEX MATCH "INFINI_ENV=([^\n\r]+)" marker "${probe_output}")
set(env_json "${CMAKE_MATCH_1}")
if(NOT EXEC_RESULT EQUAL 0 OR NOT marker)
    message(FATAL_ERROR "Failed to probe Python build environment: ${probe_output}")
endif()
string(JSON TORCH_DIR GET "${env_json}" 0)
string(JSON TORCH_NPU_DIR GET "${env_json}" 1)
string(JSON PYBIND11_DIR GET "${env_json}" 2)
string(JSON TORCH_API_ENABLED GET "${env_json}" 3)
string(JSON PYTHON_INCLUDE_DIR GET "${env_json}" 4)

message(STATUS "SOC_VERSION=${SOC_VERSION}")
message(STATUS "TORCH_DIR=${TORCH_DIR}")
message(STATUS "TORCH_NPU_DIR=${TORCH_NPU_DIR}")
message(STATUS "PYBIND11_DIR=${PYBIND11_DIR}")
message(STATUS "PYTHON_INCLUDE_DIR=${PYTHON_INCLUDE_DIR}")

# Set `_GLIBCXX_USE_CXX11_ABI` to match the PyTorch build.
if (${TORCH_API_ENABLED} STREQUAL "True")
    add_compile_options(-D_GLIBCXX_USE_CXX11_ABI=1)
    message(STATUS "_GLIBCXX_USE_CXX11_ABI=1")
else ()
    add_compile_options(-D_GLIBCXX_USE_CXX11_ABI=0)
    message(STATUS "_GLIBCXX_USE_CXX11_ABI=0")
endif ()
