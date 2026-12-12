// Keccak-f[1600], one independent message per thread.
using word = unsigned long long;
__device__ word rol(word v, int n) { return n ? ((v << n) | (v >> (64-n))) : v; }
__device__ __constant__ word rc[24] = {
  1,0x8082,0x800000000000808aULL,0x8000000080008000ULL,0x808b,0x80000001,
  0x8000000080008081ULL,0x8000000000008009ULL,0x8a,0x88,0x80008009,0x8000000a,
  0x8000808b,0x800000000000008bULL,0x8000000000008089ULL,0x8000000000008003ULL,
  0x8000000000008002ULL,0x8000000000000080ULL,0x800a,0x800000008000000aULL,
  0x8000000080008081ULL,0x8000000000008080ULL,0x80000001,0x8000000080008008ULL
};
extern "C" __global__ void run(unsigned char *out, const unsigned char *input) {
  const word row = (word)blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= ROWS) return;
  const int shift[25] = {0,1,62,28,27,36,44,6,55,20,3,10,43,25,39,41,45,15,21,8,18,2,61,56,14};
  word a[25] = {};
  #pragma unroll 1
  for (word off = 0; off <= WIDTH; off += RATE) {
    #pragma unroll 1
    for (int j = 0; j < RATE; ++j) {
      word b = off+j < WIDTH ? input[row*WIDTH+off+j] : (off+j == WIDTH ? DOMAIN : 0);
      if (j+1 == RATE && off+j >= WIDTH) b ^= 128;
      a[j/8] ^= b << (8*(j%8));
    }
    #pragma unroll 1
    for (int r = 0; r < 24; ++r) {
      word c[5], b[25];
      #pragma unroll
      for (int x = 0; x < 5; ++x) c[x] = a[x]^a[x+5]^a[x+10]^a[x+15]^a[x+20];
      #pragma unroll
      for (int i = 0; i < 25; ++i) {
        int x = i%5, y = i/5;
        const word d = c[(x+4)%5] ^ rol(c[(x+1)%5],1);
        b[y+5*((2*x+3*y)%5)] = rol(a[i]^d,shift[i]);
      }
      #pragma unroll
      for (int i = 0; i < 25; ++i) {
        a[i] = b[i] ^ (~b[5*(i/5)+(i+1)%5] & b[5*(i/5)+(i+2)%5]);
      }
      a[0] ^= rc[r];
    }
  }
  #pragma unroll
  for (int j = 0; j < DIGEST; ++j) out[row*DIGEST+j] = a[j/8] >> (8*(j%8));
}
