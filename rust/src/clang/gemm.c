// A job owns whole output rows, possibly spanning a batch boundary. Cache a
// 128 x 32 panel of B (16 KiB) and keep an 8 x 32 output tile in ZMM registers.
#if HALF
typedef _Float16 input_t __attribute__((aligned(1), may_alias));
#else
typedef float input_t __attribute__((aligned(1), may_alias));
#endif
typedef float output_t __attribute__((aligned(1), may_alias));

static inline size_t smaller(size_t a, size_t b) { return a < b ? a : b; }

void run(unsigned char *dest, const unsigned char *const *inputs, unsigned long long start, unsigned long long end) {
  const input_t *a = (const input_t *)inputs[0];
  const input_t *b = (const input_t *)inputs[1];
  output_t *out = (output_t *)dest;
  float panel[128][32] __attribute__((aligned(64)));
  for (size_t row = start / N; row < end / N; ) {
    size_t stop = row + smaller(64, smaller(end / N - row, M - row % M));
    const input_t *rhs = b + (SHARED ? 0 : row / M * K * N);
    for (size_t col = 0; col < N; col += 32) {
      const size_t width = smaller(32, N - col);
      const __mmask16 lo = (1u << smaller(16, width)) - 1;
      const __mmask16 hi = width > 16 ? (1u << (width - 16)) - 1 : 0;
      for (size_t base = 0; base < K; base += 128) {
        const size_t depth = smaller(128, K - base);
        // Convert binary16 once per panel and accumulate products in float.
        for (size_t p = 0; p < depth; ++p) {
          for (size_t j = 0; j < width; ++j)
            panel[p][j] = rhs[TRANSPOSED ? (col+j)*K + base+p : (base+p)*N + col+j];
          for (size_t j = width; j < 32; ++j) panel[p][j] = 0;
        }
        for (size_t i = row; i < stop; i += 8) {
          const size_t rows = smaller(8, stop - i);
          __m512 x[8], y[8];
          output_t *c = out + (i*N - start) + col;
          #pragma clang loop unroll(full)
          for (size_t r = 0; r < 8; ++r) {
            x[r] = base && r < rows ? _mm512_maskz_loadu_ps(lo, c+r*N) : _mm512_setzero_ps();
            y[r] = base && r < rows && hi ? _mm512_maskz_loadu_ps(hi, c+r*N+16) : _mm512_setzero_ps();
          }
          for (size_t p = 0; p < depth; ++p) {
            __m512 u = _mm512_load_ps(panel[p]), v = _mm512_load_ps(panel[p]+16);
            #pragma clang loop unroll(full)
            for (size_t r = 0; r < 8; ++r) {
              __m512 w = _mm512_set1_ps(a[(i + (r < rows ? r : 0))*K + base+p]);
              x[r] = _mm512_fmadd_ps(w, u, x[r]);
              y[r] = _mm512_fmadd_ps(w, v, y[r]);
            }
          }
          #pragma clang loop unroll(full)
          for (size_t r = 0; r < 8; ++r) {
            if (r < rows) {
              _mm512_mask_storeu_ps(c+r*N, lo, x[r]);
              if (hi) _mm512_mask_storeu_ps(c+r*N+16, hi, y[r]);
            }
          }
        }
      }
    }
    row = stop;
  }
}
