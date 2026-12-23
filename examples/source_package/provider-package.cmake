# Once per toolchain. Add a contract, source and suite without editing this file.
infiniops_add_implementation_tree(NAME example_native DEVICE cpu
  ROOT "${CMAKE_CURRENT_LIST_DIR}/ops" EXTENSIONS cc LANGUAGES CXX)
