// Each thread produces a spatial position for several output channels.
// Within each warp neighboring positions share the same filter weights.
extern "C" __global__ void run(float *out, const float *x, const float *w) {
  const unsigned t = blockIdx.x*blockDim.x + threadIdx.x;
  if (t >= TOTAL) return;
  const unsigned pixel = t % (OH*OW);
  const unsigned tile = t / (OH*OW);
  const unsigned group = tile / (CO/TILE);
  const unsigned filters = tile*TILE % CO;
  x += group*CI*H*W + pixel/OW*SH*W + pixel%OW*SW;
  w += (group%GROUPS*CO+filters)*CI*KH*KW;
  out += tile*TILE*OH*OW + pixel;
  float acc[TILE] = {};
  #pragma unroll 1
  for (unsigned c=0; c<CI; ++c) {
    #pragma unroll
    for (unsigned r=0; r<KH; ++r) {
      #pragma unroll
      for (unsigned s=0; s<KW; ++s) {
        float v = x[c*H*W+r*DH*W+s*DW];
        #pragma unroll
        for (unsigned i=0; i<TILE; ++i)
          acc[i] += v * w[(i*CI+c)*KH*KW+r*KW+s];
      }
    }
  }
  #pragma unroll
  for (unsigned i=0; i<TILE; ++i) out[i*OH*OW] = acc[i];
}
