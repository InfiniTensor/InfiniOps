#include "../../inference.h"

struct BangPlePagedNgramIds {
  BangArray ids, history, state_indices, multipliers, vocab_sizes, vocab_offsets, out;
  int count, steps, heads, span;
  unsigned eos_lo, eos_hi;
};
void launch_bang_ple_paged_ngram_ids_strided(BangPlePagedNgramIds, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
// Keep every bit of signed int64 token IDs and modulo-2^64 products on
// architectures whose scalar execution unit is limited to 32-bit shifts.
struct Word { unsigned lo, hi; };
__mlu_func__ Word read_word(const BangArray &x, int i) {
  const unsigned *p = static_cast<const unsigned *>(x.data)+2*physical(x, i);
  return Word{p[0], p[1]};
}
__mlu_func__ Word plus_word(Word a, Word b) {
  const unsigned lo = a.lo+b.lo;
  return Word{lo, a.hi+b.hi+unsigned(lo < a.lo)};
}
__mlu_func__ Word inverse(Word a) {
  return Word{0u-a.lo, ~a.hi+unsigned(!a.lo)};
}
__mlu_func__ Word product(Word a, Word b) {
  const unsigned l = a.lo & 65535u, h = a.lo >> 16;
  const unsigned u = b.lo & 65535u, v = b.lo >> 16;
  const unsigned mid = h*u + ((l*u) >> 16);
  const unsigned carry = h*v + (mid >> 16) + (((mid & 65535u)+l*v) >> 16);
  return Word{a.lo*b.lo, carry + a.hi*b.lo + a.lo*b.hi};
}
__mlu_global__ void compute(BangPlePagedNgramIds a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const int width = a.heads*a.span, token = i / width, head = i % width;
    const int row = token / a.steps, col = token % a.steps;
    const int slot = read_index(a.state_indices, row, a.history.shape[0]);
    if (slot < 0) continue;
    const Word eos{a.eos_lo, a.eos_hi};
    Word hash = product(read_word(a.ids, token), read_word(a.multipliers, 0));
    bool done = false;
    for (int j = 1; j <= head / a.heads + 1; ++j) {
      const Word x = done ? eos : (col >= j ? read_word(a.ids, token-j) :
                                  read_word(a.history, (slot+1)*a.span + col-j));
      done = x.lo == eos.lo && x.hi == eos.hi;
      const Word part = product(x, read_word(a.multipliers, j));
      hash.lo ^= part.lo;
      hash.hi ^= part.hi;
    }
    const Word size = read_word(a.vocab_sizes, head);
    Word out{~0u, ~0u};
    if (int(size.hi) >= 0 && (size.lo || size.hi)) {
      const bool neg = int(hash.hi) < 0;
      if (neg) hash = inverse(hash);
      Word rem{0, 0};
      for (int j = 0; j < 64; ++j) {
        rem.hi = (rem.hi << 1) | (rem.lo >> 31);
        rem.lo = (rem.lo << 1) | (hash.hi >> 31);
        hash.hi = (hash.hi << 1) | (hash.lo >> 31);
        hash.lo <<= 1;
        if (rem.hi > size.hi || (rem.hi == size.hi && rem.lo >= size.lo))
          rem = plus_word(rem, inverse(size));
      }
      if (neg && (rem.lo || rem.hi)) rem = plus_word(size, inverse(rem));
      out = plus_word(read_word(a.vocab_offsets, head), rem);
    }
    const int idx = physical(a.out, i)*2;
    static_cast<unsigned *>(a.out.data)[idx] = out.lo;
    static_cast<unsigned *>(a.out.data)[idx+1] = out.hi;
  }
}
} // namespace
void launch_bang_ple_paged_ngram_ids_strided(BangPlePagedNgramIds a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/ple_paged_ngram_ids.h>
namespace {
struct Native final : Numeric<contracts::PlePagedNgramIds> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU PlePagedNgramIds exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && v.sequence <= INT32_MAX && v.ngram_size <= 4096 && v.heads_per_ngram <= (1<<20);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_ple_paged_ngram_ids_strided({
        array_of(a.ids), array_of(a.history), array_of(a.state_indices),
        array_of(a.multipliers), array_of(a.vocab_sizes), array_of(a.vocab_offsets),
        array_of(a.out), int(a.out.numel()), int(v.sequence), int(v.heads_per_ngram), int(v.ngram_size-1),
        unsigned(v.eos_token_id), unsigned(std::uint64_t(v.eos_token_id) >> 32)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
