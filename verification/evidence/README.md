# Historical verification archive

[Browse the original 3,700 files](https://github.com/InfiniTensor/InfiniOps/tree/75a1c81ac842dbf095f73ee391a5d644a2889520/verification/evidence).
Git tree: `8b142eb5f76ad3541dffe238c4b6728bbc98b4ad`. These historical results
do not qualify new releases. Recreate a portable archive from a full clone:

```sh
git archive --format=tar.gz -o r2-history.tar.gz 75a1c81ac842dbf095f73ee391a5d644a2889520 verification/evidence profiles/infini_lm/inputs/lm-inventory.json
```

The original LM scan remains in this archive. The in-tree projection retains
the frozen class list for standalone CLI imports, its lexical counts and the
canonical digest of the full scan. Run the pinned inventory regression with
the fixed source cache to check the projection. New run logs belong in a
build or release artifact directory, outside this tree.
