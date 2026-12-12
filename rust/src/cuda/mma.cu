// One warp owns a 16x8 output tile. Lane layout follows the m16n8k8
// fragments in tinygrad/renderer/tc.py. All offsets count elements.
using index_t = unsigned long long;
using half_bits = unsigned short;
__device__ unsigned pair(half_bits a, half_bits b) {
  return (unsigned)a | ((unsigned)b << 16);
}
__device__ float widen(half_bits value) {
  float result;
  asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(value));
  return result;
}
extern "C" __global__ void run(float *out, const half_bits *a, const half_bits *b) {
  const index_t tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (tile >= TILES) return;
  const index_t batch = tile / ((M/16)*(N/8));
  const index_t row = (tile / (N/8)) % (M/16) * 16;
  const index_t col = tile % (N/8) * 8;
  a += batch*M*K;
  if (!SHARED_RHS) b += batch*K*N;
  out += batch*M*N;
  const unsigned group = (threadIdx.x % 32) / 4;
  const unsigned lane = (threadIdx.x % 4) * 2;
  float c[4] = {};
#if __CUDA_ARCH__ >= 750
  for (index_t r = 0; r < K; r += 8) {
    const index_t i = (row+group)*K + r+lane;
    const index_t j = TRANSPOSED ? (col+group)*K + r+lane : (r+lane)*N + col+group;
    const unsigned a0 = pair(a[i],a[i+1]);
    const unsigned a1 = pair(a[i+8*K],a[i+8*K+1]);
    const unsigned b0 = pair(b[j],b[j+(TRANSPOSED ? 1 : N)]);
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
  }
#endif
  for (int p = 0; p < 4; p++) {
    const index_t i = row + group + (p/2)*8;
    const index_t j = col + lane + p%2;
#if __CUDA_ARCH__ < 750
    for (index_t r = 0; r < K; r++)
      c[p] += widen(a[i*K+r]) * widen(b[TRANSPOSED ? j*K+r : r*N+j]);
#endif
    out[i*N+j] = c[p];
  }
}
