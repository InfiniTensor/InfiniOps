# The package owns its CUDA/dependency setup once; further implementation and
# helper translation units under providers/ are discovered automatically.
add_library(external_rms_launch_config INTERFACE)
target_compile_definitions(external_rms_launch_config INTERFACE EXTERNAL_RMS_THREADS=64)
infiniops_add_provider_package(NAME external_cuda_rms
  ROOT "${CMAKE_CURRENT_LIST_DIR}" LANGUAGES CXX CUDA
  LINK_LIBRARIES external_rms_launch_config CUDA::cudart)
