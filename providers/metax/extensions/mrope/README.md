# Optional MetaX MRoPE source package

Enable this package explicitly in a MACA recipe through
`INFINIOPS_PACKAGE_PATHS`. The package uses the installed LM compatibility
SDK, `mxcc`, and `METAX_LINKED_SDK_ROOT`. `METAX_MROPE_SHARED_ROOT` defaults
to the repository's shared native source root. `METAX_MROPE_CAST_ROOT` defaults
to the fixed InfiniOps `src` directory under `PILOT_OLD_SOURCE`.

The shared CUDA-style device kernel computes both query and key outputs.
The MACA provider selects native floating storage, launches on the current
MACA context and stream, and checks immediate launch errors with the vendor
runtime. It uses no device-side temporary storage. The provider supports the
existing MRoPE tensor and position layouts with contiguous head and angle
coordinates, including exact input/output aliases. Capture remains disabled.

The extension adds MetaX legacy slot 0 and the existing modern MRoPE contract
through one provider. The frozen SDK retains its original routing.

Build the shared MACA consumer in `tests/devices/metax_routed_ops` with
`INFINIOPS_METAX_TEST_MROPE=ON`. It reads the existing data in
`suites/position/mrope.json` and verifies typed and legacy outputs.
The installed mode also exercises the public `DefaultConfig`, `CanMake`,
`Call` and prepared object entry points.
