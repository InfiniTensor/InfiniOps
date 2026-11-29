# gfx936 AOT sources

These sources reproduce the embedded GQA and INT8 kernel images used by the
Hygon generic paths. Run with the existing server DTK/PyTorch/Triton environment,
one process at a time; no dependency installation is needed. Set `AOT_OUTPUT`
to an empty output directory, then run `export_gqa.py` or `export_int8.py`.
The scripts export the binary, compiler metadata, SHA256 and a C++ header, and
perform correctness checks before producing the manifest. Compiler versions
can change binary hashes: verify correctness and both execution modes before
replacing a checked-in header. GQA additionally exports compiler IR/ISA.

The runtime enables INT8 AOT only for M=16,N=512,K=512 with supported alignment
and no bias. Other exported INT8 images are retained as provenance, not enabled
dispatch choices. Unsupported images use the normal runtime path. GQA applies
only to its checked layout (one 256-token page, D=128, GQA ratio 7).

These checks establish kernel correctness, not full-model or TP8 acceptance.
