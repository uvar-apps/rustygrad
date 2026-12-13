// A 64-thread workgroup accumulates a 64x64 tile in 8x8 register blocks.
// Transpose the A tile in LDS so both inputs have contiguous fragment reads.
constexpr unsigned NT = 64, TX = 8, TM = 8, TN = 8, BK = 16, PAD = 4;
using V = float __attribute__((ext_vector_type(4)));
extern "C" __global__ __launch_bounds__(NT) void run(float *out, const float *a, const float *b) {
  constexpr int BM = TM * (NT / TX), BN = TN * TX;
  const unsigned block = blockIdx.x, batch = block / (M / BM * (N / BN));
  const unsigned row = block / (N / BN) % (M / BM) * BM, col = block % (N / BN) * BN;
  a += batch * M * K + row * K;
  b += (SHARED_RHS ? 0 : batch * N * K) + col;
  out += batch * M * N + row * N + col;
  const unsigned t = threadIdx.x, r0 = t / TX * 4, c0 = t % TX * 4;
  __shared__ float sa[BK][BM + PAD], sb[BK][BN + PAD];
  float acc[TM][TN] = {};
#pragma unroll 1
  for (unsigned k = 0; k < K; k += BK) {
    V va[BM * BK / (NT * 4)], vb[BN * BK / (NT * 4)];
#pragma unroll
    for (int i = 0; i < BM * BK / (NT * 4); i++) {
      const unsigned z = (i * NT + t) * 4;
      va[i] = *(const V *)(a + z / BK * K + k + z % BK);
    }
#pragma unroll
    for (int i = 0; i < BN * BK / (NT * 4); i++) {
      const unsigned z = (i * NT + t) * 4;
      vb[i] = *(const V *)(b + (k + z / BN) * N + z % BN);
    }
    if (k)
      __syncthreads();
#pragma unroll
    for (int i = 0; i < BM * BK / (NT * 4); i++) {
      const unsigned z = (i * NT + t) * 4;
#pragma unroll
      for (int l = 0; l < 4; l++)
        sa[z % BK + l][z / BK] = va[i][l];
    }
#pragma unroll
    for (int i = 0; i < BN * BK / (NT * 4); i++) {
      const unsigned z = (i * NT + t) * 4;
      *(V *)&sb[z / BN][z % BN] = vb[i];
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < BK; p++) {
#pragma unroll
      for (int i = 0; i < TM; i++) {
        float v = sa[p][r0 + i / 4 * (NT / TX * 4) + i % 4];
#pragma unroll
        for (int j = 0; j < TN; j++)
          acc[i][j] += v * sb[p][c0 + j / 4 * (TX * 4) + j % 4];
      }
    }
  }
#pragma unroll
  for (int i = 0; i < TM; i++) {
#pragma unroll
    for (int j = 0; j < TN; j += 4) {
      V v;
#pragma unroll
      for (int l = 0; l < 4; l++)
        v[l] = acc[i][j + l];
      *(V *)(out + (r0 + i / 4 * (NT / TX * 4) + i % 4) * N + c0 + j / 4 * (TX * 4)) = v;
    }
  }
}
