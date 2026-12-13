// One 32-lane wave owns a TM by TN matrix of 16x16 FP32 accumulators.
// RDNA3 replicates the K fragments across both halves of each wave.
using h = _Float16;
using h16 = h __attribute__((ext_vector_type(16)));
using h8 = h __attribute__((ext_vector_type(8)));
using f8 = float __attribute__((ext_vector_type(8)));
extern "C" __global__ void run(float *out, const h *a, const h *b) {
  constexpr int BM = 16 * TM * 2, BN = 16 * TN * 2;
  const int t = threadIdx.x, lane = t % 16, wave = t / 32;
  const unsigned block = blockIdx.x, batch = block / (M / BM * (N / BN));
  const unsigned row = block / (N / BN) % (M / BM) * BM, col = block % (N / BN) * BN;
  a += batch * M * K + row * K;
  b += (SHARED_RHS ? 0 : batch * N * K) + (TRANSPOSED ? col * K : col);
  out += batch * M * N + row * N + col;
  f8 acc[TM][TN] = {};
  constexpr int PA = BK + PAD, PB = (TRANSPOSED ? BK : BN) + PAD;
  __shared__ h sa[BM][PA], sb[TRANSPOSED ? BN : BK][PB];
#pragma unroll 1
  for (unsigned k = 0; k < K; k += BK) {
    h8 va[BM * BK / 1024], vb[BN * BK / 1024];
#pragma unroll
    for (int i = 0; i < BM * BK / 1024; i++) {
      const int z = (i * 128 + t) * 8;
      va[i] = *(const h8 *)(a + z / BK * K + k + z % BK);
    }
#pragma unroll
    for (int i = 0; i < BN * BK / 1024; i++) {
      const int z = (i * 128 + t) * 8;
      vb[i] = *(const h8 *)(b + (TRANSPOSED ? z / BK * K + k + z % BK : (k + z / BN) * N + z % BN));
    }
    if (k)
      __syncthreads();
#pragma unroll
    for (int i = 0; i < BM * BK / 1024; i++) {
      const int z = (i * 128 + t) * 8;
      *(h8 *)&sa[z / BK][z % BK] = va[i];
    }
#pragma unroll
    for (int i = 0; i < BN * BK / 1024; i++) {
      const int z = (i * 128 + t) * 8;
      constexpr int W = TRANSPOSED ? BK : BN;
      *(h8 *)&sb[z / W][z % W] = vb[i];
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < BK; p += 16) {
      h16 x[TM], y[TN];
#pragma unroll
      for (int i = 0; i < TM; i++) {
        int r = (wave / 2 * TM + i) * 16 + lane;
#pragma unroll
        for (int l = 0; l < 16; l++)
          x[i][l] = sa[r][p + l];
      }
#pragma unroll
      for (int j = 0; j < TN; j++) {
        int c = (wave % 2 * TN + j) * 16 + lane;
#pragma unroll
        for (int l = 0; l < 16; l++)
          y[j][l] = TRANSPOSED ? sb[c][p + l] : sb[p + l][c];
      }
#pragma unroll
      for (int i = 0; i < TM; i++) {
#pragma unroll
        for (int j = 0; j < TN; j++)
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x[i], y[j], acc[i][j]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < TM; i++) {
#pragma unroll
    for (int j = 0; j < TN; j++) {
#pragma unroll
      for (int v = 0; v < 8; v++)
        out[((wave / 2 * TM + i) * 16 + v * 2 + t / 16 % 2) * N + (wave % 2 * TN + j) * 16 + lane] = acc[i][j][v];
    }
  }
}
