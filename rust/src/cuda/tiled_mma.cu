// Four warps share a 64x64 output tile. Each warp reuses four 8x8
// fragments of each operand across eight Tensor Core instructions.
using half_bits = unsigned short;

__device__ void fragments(unsigned (&v)[4], const half_bits *ptr, bool transpose) {
  const unsigned addr = __cvta_generic_to_shared(ptr);
  if (transpose) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr) : "memory");
  } else {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr) : "memory");
  }
}

extern "C" __global__ void run(float *out, const half_bits *a, const half_bits *b) {
  constexpr int BK = 32;
  // Padding shifts successive rows to different shared memory banks.
  __shared__ __align__(16) half_bits sa[64][BK+8];
  __shared__ __align__(16) half_bits sb[TRANSPOSED ? 64 : BK][TRANSPOSED ? BK+8 : 72];
  const unsigned batch = blockIdx.x / ((M/64)*(N/64));
  const unsigned row = blockIdx.x / (N/64) % (M/64) * 64;
  const unsigned col = blockIdx.x % (N/64) * 64;
  a += (batch*M+row)*K;
  b += (SHARED_RHS ? 0 : batch*K*N) + (TRANSPOSED ? col*K : col);
  out += (batch*M+row)*N+col;
  const unsigned t = threadIdx.x, lane = t % 32;
  const unsigned y = t / 64 * 32, x = (t / 32 % 2) * 32;
  float acc[2][4][4] = {};
  for (unsigned k = 0; k < K; k += BK) {
    uint4 va[2], vb[2];
    constexpr unsigned pitch = TRANSPOSED ? BK : 64;
    #pragma unroll
    for (int i=0; i<2; ++i) {
      unsigned z = (t + i*128)*8;
      va[i] = *reinterpret_cast<const uint4 *>(a + (z/BK)*K + k + z%BK);
      vb[i] = *reinterpret_cast<const uint4 *>(b + (TRANSPOSED ?
          (z/pitch)*K + k + z%pitch : (k+z/pitch)*N + z%pitch));
    }
    if (k) __syncthreads();
    #pragma unroll
    for (int i=0; i<2; ++i) {
      unsigned z = (t + i*128)*8;
      *reinterpret_cast<uint4 *>(&sa[z/BK][z%BK]) = va[i];
      *reinterpret_cast<uint4 *>(&sb[z/pitch][z%pitch]) = vb[i];
    }
    __syncthreads();
    #pragma unroll
    for (int r=0; r<BK; r+=8) {
      unsigned fa[4], fb[4];
      fragments(fa, &sa[y+lane][r], false);
      fragments(fb, TRANSPOSED ? &sb[x+lane][r] : &sb[r+lane%8][x+lane/8*8], !TRANSPOSED);
      #pragma unroll
      for (int i=0; i<2; ++i) {
        #pragma unroll
        for (int j=0; j<4; ++j) {
          float *c = acc[i][j];
          asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
              "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
              : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
              : "r"(fa[2*i]), "r"(fa[2*i+1]), "r"(fb[j]));
        }
      }
    }
  }
  #pragma unroll
  for (int i=0; i<4; ++i) {
    #pragma unroll
    for (int j=0; j<4; ++j) {
      float *v = &acc[i/2][j][i%2*2];
      const unsigned idx = (y+i*8+lane/4)*N + x+j*8+lane%4*2;
      *reinterpret_cast<float2 *>(out+idx) = make_float2(v[0], v[1]);
    }
  }
}
