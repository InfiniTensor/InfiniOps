include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/../TorchPackage.cmake")
infiniops_add_cpu_aten_package(cpu_aten_argmax "${CMAKE_CURRENT_LIST_DIR}"
  argmax.cc reduction/argmax)
