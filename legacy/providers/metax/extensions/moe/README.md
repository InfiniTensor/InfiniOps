# Optional MetaX MoE alignment provider

The package compiles the hash-pinned `MoeAlignBlockSize` device kernel with `mxcc -x maca`
and a MACA-native launcher. It registers the existing typed contract and compatibility
overload against one implementation. The launcher uses `mcStream_t` and checks device and
context ownership. The package links the selected `libmcruntime.so` privately and keeps the
provider's graph capability disabled until qualified.

Add this directory to `INFINIOPS_PACKAGE_PATHS` in a MACA recipe with the LM compatibility
SDK, or include the package after `find_package(InfiniOps CONFIG REQUIRED)` in an installed
SDK consumer. Use `METAX_LINKED_SDK_ROOT` for MACA and `METAX_MOE_NATIVE_ROOT` if the pinned
native source tree lives outside this checkout. Only a recipe that opts in gets legacy slot 0.

The [installed conformance consumer](../../../../tests/devices/metax_moe_alignment) uses the
[shared MoE alignment fixture](../../../../suites/moe/moe_align_block_size.json).
Configure with `mxcc`, `METAX_LINKED_SDK_ROOT` and `CMAKE_PREFIX_PATH` pointing at the installed
SDK and fixed InfiniRT. Run `metax_moe_alignment_conformance DEVICE_ORDINAL PCI_BDF` on an
available C500. It compares both inputs and all three outputs across the typed Plan and compatibility
registry route. This package covers token alignment. Expert routing and matrix computation
require their own providers and model-level validation.

Set `INFINIOPS_METAX_MOE_TEST_INSTALLED=ON` to use an SDK with the MoE package already
installed and check the public `DefaultConfig`, `CanMake`, `Call` and `Make` interfaces.
