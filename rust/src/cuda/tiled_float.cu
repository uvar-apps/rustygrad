// 128 threads compute 64x64 outputs in 8x4 register tiles. Load K
// in groups of eight, coalescing reads for either layout of B.
extern "C" __global__ void run(float *out, const float *a, const float *b) {
  __shared__ float sa[8][64+4], sb[8][64+4];
  constexpr unsigned rows = (M+63)/64, cols = (N+63)/64;
  const unsigned batch = blockIdx.x / (rows*cols);
  const unsigned row = blockIdx.x / cols % rows * 64, col = blockIdx.x % cols * 64;
  a += batch*M*K;
  if (!SHARED_RHS) b += batch*K*N;
  out += batch*M*N;
  const unsigned t = threadIdx.x;
  float c[8][4] = {};
  for (unsigned k=0; k<K; k+=8) {
    float va[4], vb[4];
    #pragma unroll
    for (unsigned i=0; i<4; ++i) {
      const unsigned z = t+i*128, r = row+z/8, p = k+z%8;
      const unsigned s = col+(TRANSPOSED ? z/8 : z%64), q = k+(TRANSPOSED ? z%8 : z/64);
      va[i] = (r<M && p<K) ? a[r*K+p] : 0.f;
      vb[i] = (s<N && q<K) ? b[TRANSPOSED ? s*K+q : q*N+s] : 0.f;
    }
    if (k) __syncthreads();
    #pragma unroll
    for (unsigned i=0; i<4; ++i) {
      const unsigned z = t+i*128;
      sa[z%8][z/8] = va[i];
      sb[TRANSPOSED ? z%8 : z/64][TRANSPOSED ? z/8 : z%64] = vb[i];
    }
    __syncthreads();
    #pragma unroll
    for (unsigned p=0; p<8; ++p) {
      #pragma unroll
      for (unsigned i=0; i<8; ++i) {
        #pragma unroll
        for (unsigned j=0; j<4; ++j)
          c[i][j] += sa[p][t/16+i*8] * sb[p][t%16+j*16];
      }
    }
  }
  #pragma unroll
  for (unsigned i=0; i<8; ++i) {
    #pragma unroll
    for (unsigned j=0; j<4; ++j) {
      const unsigned r = row+t/16+i*8, s = col+t%16+j*16;
      if (r<M && s<N) out[r*N+s] = c[i][j];
    }
  }
}
