// Unit horizontal stride gives consecutive pixels in each vector. Each job
// owns complete output planes for TILE filters of one group at a time.
typedef float value_t __attribute__((aligned(1), may_alias));
void run(unsigned char *dest, const unsigned char *const *inputs, unsigned long long start, unsigned long long end) {
  const size_t plane = (size_t)OH * OW;
  for (size_t pos = start; pos < end; pos += TILE * plane) {
    const size_t channel = pos / plane;
    const value_t *in = (const value_t *)inputs[0] + channel / CO * CI * H * W;
    const value_t *weight = (const value_t *)inputs[1] + channel % ((size_t)GROUPS * CO) * CI * KH * KW;
    value_t *out = (value_t *)dest + (pos - start);
    for (size_t y = 0; y < OH; ++y) {
      for (size_t x = 0; x < OW; x += 16) {
        const __mmask16 mask = OW-x >= 16 ? 0xffff : (1u << (OW-x)) - 1;
        __m512 acc[TILE] = {0};
        for (size_t c = 0; c < CI; ++c) {
          for (size_t r = 0; r < KH; ++r) {
            for (size_t s = 0; s < KW; ++s) {
              __m512 pixels = _mm512_maskz_loadu_ps(mask, in + ((c*H + y*SH + r*DH)*W + x + s*DW));
              #pragma clang loop unroll(full)
              for (size_t i = 0; i < TILE; ++i) {
                __m512 w = _mm512_set1_ps(weight[((i*CI+c)*KH+r)*KW+s]);
                acc[i] = _mm512_fmadd_ps(pixels, w, acc[i]);
              }
            }
          }
        }
        #pragma clang loop unroll(full)
        for (size_t i = 0; i < TILE; ++i)
          _mm512_mask_storeu_ps(out + (i*plane + y*OW + x), mask, acc[i]);
      }
    }
  }
}
