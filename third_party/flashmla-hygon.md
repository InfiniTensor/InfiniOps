# Optional Hygon FlashMLA dependency

Only WITH_HYGON builds targeting gfx936 or gfx938 stage these sources.
The default checkout and recursive submodule initialization skip them.
To prepare the dependency separately from the InfiniOps root, run

```sh
bash scripts/fetch-flashmla-hygon.sh
```

The script explicitly initializes two pinned submodules. The HYTLASS pin must match
the submodule recorded in FlashMLA-das.

- [HYGON-AI/FlashMLA-das](https://github.com/HYGON-AI/FlashMLA-das/tree/1cea260008b3f71cd0ec0a1f1cb9265f9e26b317)
- [HYGON-AI/hytlass](https://github.com/HYGON-AI/hytlass/tree/4fad709bb75d1854daca5c3343886b4e2cc2da74)

For offline builds, run the script on a connected checkout first.
Use `-DINFINIOPS_FETCH_HYGON_FLASHMLA=OFF` to skip Git operations.
For a transferred source tree also set
`-DINFINIOPS_HYGON_FLASHMLA_ROOT=/absolute/path` to the FlashMLA-das
directory including csrc/hytlass.

The DTK hipify-perl tool converts the required files in the build
directory. Upstream sources remain unchanged. Both licenses and
third-party notices are installed with the Hygon build.
