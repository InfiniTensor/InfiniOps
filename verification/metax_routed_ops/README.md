# MACA routed and INT8 operator conformance

Configure this directory with the MACA `mxcc` compiler, `METAX_LINKED_SDK_ROOT` and
`CMAKE_PREFIX_PATH` pointing to the installed InfiniOps and InfiniRT SDKs. Use the same
runtime library paths as the selected MACA recipe.

The default build assembles the MoE expert and INT8 source packages into its own Registry.
Run `metax_routed_ops_conformance DEVICE_ORDINAL PCI_BDF` on an admitted idle device.
The data comes from the three public fixtures. Derived cases reuse the expected values
for more dtype combinations and a blocked MoE prefill. Tests check both Plan paths,
unaltered input storage, and rejection before writes when the output aliases the workspace.

For a full SDK with these packages already selected, configure with
`INFINIOPS_METAX_TEST_INSTALLED=ON`. Run `run_installed.py` with the shared consumer, ordinal,
PCI BDF, and expected `--ops` and `--rt` files in the pinned MetaX Torch Python environment.
This mode additionally exercises the SDK's public `DefaultConfig`, `CanMake`, `Call`, and
`Make` interfaces and confirms the expected shared libraries are loaded.

Set `INFINIOPS_METAX_TEST_STATE=ON` to add the shared CausalConv1d, FusedGatedDeltaNetGating,
ChunkGatedDeltaRule, RecurrentGatedDeltaRule and MambaSelectiveScan cases. The recurrent suite checks distinct
values across all logical 32-lane groups on MACA. In source mode, set `METAX_STATE_NATIVE_ROOT`
to the verified native source root when working outside the checkout. In installed mode,
select a full SDK containing the state package.

Set `INFINIOPS_METAX_TEST_VISION=ON` to include the independent vision package's LayerNorm
cases. The installed-mode SDK must have the same package enabled.
