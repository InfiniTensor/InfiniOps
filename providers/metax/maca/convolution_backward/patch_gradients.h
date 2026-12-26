#pragma once

constexpr int packed_patch_columns = 4;

// One image, NCHW, 14x14 patches. Keep the generic kernel's 256 logical
// lanes and reduction tree, but reuse both operands across a filter tile.
template<int Side, int Threads, int Channels, bool Packed = false>
__global__ void patch_weight(const float *input, const float *dy, float *dw) {
  constexpr int positions = Side * Side, width = Side * 14;
  constexpr int columns = Packed ? packed_patch_columns : 7;
  constexpr int items = Channels * columns;
  static_assert(Threads == 64 || Threads == 128);
  static_assert(items % (Threads / 32) == 0);
  const int lane = threadIdx.x;
  // Sweep channels first for the largest image to reuse its input tile.
  const int oc = (Side == 64 ? blockIdx.x : blockIdx.y) * Channels;
  const int filter = (Side == 64 ? blockIdx.y : blockIdx.x) * columns;
  const int origin = (filter / 196 * width + filter / 14 % 14) * width + filter % 14;
  // Assign logical lanes separated by Threads to the same thread.
  constexpr int parts = 256 / Threads;
  float sums[parts][items] = {};
  constexpr int iterations = Packed && Side == 64 ? 4 : 1;
#pragma unroll iterations
  for (int start = 0; start < positions; start += 256) {
#pragma unroll
    for (int part = 0; part < parts; ++part) {
      const int p = start + part * Threads + lane;
      if (p >= positions) continue;
      const int pixel = origin + (p / Side * width + p % Side) * 14;
      float x[columns];
#pragma unroll
      for (int j = 0; j < columns; ++j) {
        if constexpr (Packed)
          x[j] = input[(filter + j) * positions + p];
        else
          x[j] = input[pixel + j];
      }
#pragma unroll
      for (int c = 0; c < Channels; ++c) {
        const float d = dy[(oc + c) * positions + p];
#pragma unroll
        for (int j = 0; j < columns; ++j) {
          float &s = sums[part][c * columns + j];
          s = fmaf(x[j], d, s);
        }
      }
    }
  }
  // Preserve offsets 128, 64, 32, then 16..1 in exactly that order.
  __shared__ float partial[items][Threads];
#pragma unroll
  for (int i = 0; i < items; ++i) {
    if constexpr (Threads == 64)
      partial[i][lane] = (sums[0][i] + sums[2][i]) + (sums[1][i] + sums[3][i]);
    else
      partial[i][lane] = sums[0][i] + sums[1][i];
  }
  __syncthreads();
  const int l = lane % 32;
  constexpr int groups = Threads / 32;
#pragma unroll
  for (int group = 0; group < items / groups; ++group) {
    const int i = group * groups + lane / 32;
    float sum;
    if constexpr (Threads == 64)
      sum = partial[i][l] + partial[i][l + 32];
    else
      sum = (partial[i][l] + partial[i][l + 64]) +
            (partial[i][l + 32] + partial[i][l + 96]);
#pragma unroll
    for (int delta = 16; delta; delta >>= 1)
      sum += __shfl_down_sync(~0ULL, sum, delta, 32);
    if (!l) dw[(oc + i / columns) * 588 + filter + i % columns] = sum;
  }
}

// Pack a slice of filter taps in position order. Each element is written
// once and read only by subsequent launches on the same stream.
template<int Side>
__global__ void pack_patch_taps(const float *x, float *packed, int first) {
  constexpr int width = Side * 14;
  const int p = blockIdx.x * 64 + threadIdx.x;
  const int f = first + blockIdx.y;
  const int row = f / 196 * width + p / Side * 14 + f / 14 % 14;
  packed[blockIdx.y * Side * Side + p] = x[row * width + p % Side * 14 + f % 14];
}

template<int Side, int Cout, class Check>
void launch_packed_patch_weight(const float *x, const float *dy, float *dw,
                                mcStream_t stream, Check check_launch) {
  constexpr int positions = Side * Side;
  constexpr int taps = Side == 64 ? 28 : 196;
  constexpr int tail = Side == 64 ? 216 : 192;
  constexpr int front = Cout - tail;
  constexpr int channels = Side == 64 ? 8 : 4;
  constexpr int columns = packed_patch_columns;
  static_assert((Side == 24 && Cout == 1024) || (Side == 64 && Cout == 1152));
  static_assert(588 % taps == 0 && taps % columns == 0 && front % channels == 0);
  static_assert(tail * 588 >= taps * positions && tail % 8 == 0);

  // The last output channels are still unused. Borrow only that disjoint
  // suffix for packing and overwrite it completely in the last launch.
  float *packed = dw + front * 588;
  const dim3 grid = Side == 64 ? dim3(front / channels, taps / columns)
                               : dim3(taps / columns, front / channels);
  for (int first = 0; first < 588; first += taps) {
    pack_patch_taps<Side><<<dim3(positions / 64, taps), 64, 0, stream>>>(x, packed, first);
    check_launch();
    patch_weight<Side, 64, channels, true><<<grid, 64, 0, stream>>>(packed, dy, dw + first);
    check_launch();
  }
  if constexpr (Side == 64)
    patch_weight<Side, 128, 8><<<dim3(tail / 8, 84), 128, 0, stream>>>(
        x, dy + front * positions, packed);
  else
    patch_weight<Side, 64, 4><<<dim3(84, tail / 4), 64, 0, stream>>>(
        x, dy + front * positions, packed);
  check_launch();
}

template<int Positions>
__global__ void patch_bias(const float *dy, float *db) {
  const int c = blockIdx.x, lane = threadIdx.x;
  float sum = 0;
#pragma unroll
  for (int p = 0; p < Positions; p += 256)
    if (p + lane < Positions) sum += dy[c * Positions + p + lane];
  __shared__ float partial[256];
  partial[lane] = sum;
  __syncthreads();
  if (lane < 64) {
    // Use the same 32-lane shuffle width as dW, including on wide waves.
    const auto *v = partial + lane % 32;
    sum = ((v[0] + v[128]) + (v[64] + v[192])) +
          ((v[32] + v[160]) + (v[96] + v[224]));
#pragma unroll
    for (int delta = 16; delta; delta >>= 1)
      sum += __shfl_down_sync(~0ULL, sum, delta, 32);
    if (lane == 0) db[c] = sum;
  }
}

// Non-overlapping patches give each pixel exactly one spatial position.
// Tile W^T * dY over filter elements and positions, folding oc in order.
template<int Side, int Cout>
__global__ void patch_input(const float *weight, const float *dy, float *dx) {
  constexpr int positions = Side * Side, width = Side * 14;
  __shared__ float w[16][32], d[16][64];
  const int lane = threadIdx.x, row = lane / 16, col = lane % 16;
  const int filter = blockIdx.x * 32, pos = blockIdx.y * 64;
  float sums[2][4] = {};
  for (int base = 0; base < Cout; base += 16) {
#pragma unroll
    for (int k = lane / 32; k < 16; k += 8) {
      const int f = filter + lane % 32;
      w[k][lane % 32] = f < 588 ? weight[(base + k) * 588 + f] : 0.f;
      d[k][lane % 32] = dy[(base + k) * positions + pos + lane % 32];
      d[k][lane % 32 + 32] = dy[(base + k) * positions + pos + lane % 32 + 32];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 16; ++k) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
          sums[i][j] = fmaf(w[k][row + i * 16], d[k][col + j * 16], sums[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int f = filter + row + i * 16;
    if (f >= 588) continue;
    const int origin = (f / 196 * width + f / 14 % 14) * width + f % 14;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int p = pos + col + j * 16;
      dx[origin + (p / Side * width + p % Side) * 14] = sums[i][j];
    }
  }
}

// Qualification and the public rule already guarantee contiguous FP32,
// dilation one and forward-compatible NCHW shapes. No address is cached.
template<int Side, int Cout, class Check>
void launch_patch_gradients(const Contract::Args &args, const float *dy,
                            mcStream_t stream, Check check_launch) {
  constexpr int positions = Side * Side;
  static_assert(positions % 64 == 0 && Cout % 16 == 0);
  if (args.grad_input) {
    auto *dx = static_cast<float *>(const_cast<void *>(args.grad_input->data()));
    const auto *w = static_cast<const float *>(args.weight.data());
    const dim3 grid((588 + 31) / 32, positions / 64);
    patch_input<Side, Cout><<<grid, 256, 0, stream>>>(w, dy, dx);
    check_launch();
  }
  if (args.grad_bias) {
    auto *db = static_cast<float *>(const_cast<void *>(args.grad_bias->data()));
    patch_bias<positions><<<Cout, 256, 0, stream>>>(dy, db);
    check_launch();
  }
  if (args.grad_weight) {
    auto *dw = static_cast<float *>(const_cast<void *>(args.grad_weight->data()));
    const auto *x = static_cast<const float *>(args.input.data());
    if constexpr (Side == 24 || Side == 64) {
      if (args.grad_bias && !args.grad_input)
        return launch_packed_patch_weight<Side, Cout>(x, dy, dw, stream, check_launch);
    }
    constexpr int threads = Side == 24 ? 64 : 128;
    constexpr int channels = Side == 24 ? 4 : 8;
    const dim3 grid = Side == 64 ? dim3(Cout / channels, 588 / 7)
                                 : dim3(588 / 7, Cout / channels);
    patch_weight<Side, threads, channels><<<grid, threads, 0, stream>>>(x, dy, dw);
    check_launch();
  }
}
