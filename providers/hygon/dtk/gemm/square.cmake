# Literal includes are hashed even when disabled. Record this opt-in
# separately so it remains distinguishable alongside narrow BLAS.
target_compile_definitions(infiniops_package_hygon_dtk_gemm PRIVATE INFINIOPS_HYGON_SQUARE_BLAS=1)
set_property(TARGET infiniops_package_hygon_dtk_gemm APPEND PROPERTY
  INFINIOPS_PRIVATE_HEADERS square.h square.cmake)
