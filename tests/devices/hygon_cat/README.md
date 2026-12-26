# Hygon DTK Cat conformance

Build from the source root with compatible Hygon InfiniRT and InfiniOps
installations in `RT` and `SDK`. The executable registers just the local Cat
provider in a private registry. It does not replace the SDK's default registry.

```bash
set -e
DTK=/opt/dtk/cuda/cuda
export LD_LIBRARY_PATH="$SDK/lib:$RT/lib:$DTK/lib64:/opt/dtk/lib:$LD_LIBRARY_PATH"
flags=(-O3 -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 -DINFINIOPS_REQUIRE_ABI_CONFIG=1
       -I"$DTK/include" -I"$SDK/include" -I"$RT/include")
"$DTK/bin/nvcc" "${flags[@]}" -x cu -arch=gfx936 -c providers/hygon/dtk/cat/cat.cc -o cat.o
"$DTK/bin/nvcc" "${flags[@]}" -c tests/devices/hygon_cat/main.cc -o regression.o
g++ -no-pie regression.o cat.o -L"$SDK/lib" -L"$RT/lib" -L"$DTK/lib64" -L/opt/dtk/lib \
    -linfiniops -linfinirt -lcudart -lamdhip64 -o regression
./regression "${DEVICE_ORDINAL:?select a visible Hygon device}"
```

The CPU oracle compares every byte, including guards and both source
allocations. Each plan runs twice on a nonblocking stream before synchronization.
The second binding shifts the live pointers by one element. Cases cover
transposed slices on both sides of the copy budget, variable widths, masks,
broadcasts, padded rows, empty inputs, dense inputs and invalid bindings.
