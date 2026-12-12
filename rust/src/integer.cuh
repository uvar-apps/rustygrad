__device__ unsigned long long threefry(unsigned long long counts, unsigned long long seed) {
  const unsigned lo = seed, hi = seed >> 32;
  const unsigned key[3] = {hi, lo ^ hi ^ 0x1bd11bda, lo};
  const unsigned rotations[8] = {13,15,26,6,17,29,16,24};
  unsigned x = (unsigned)counts + lo, y = (unsigned)(counts >> 32) + hi;
  #pragma unroll
  for (int r = 0; r < 5; r++) {
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      unsigned k = rotations[(r % 2) * 4 + j];
      x += y;
      y = x ^ ((y << k) | (y >> (32-k)));
    }
    x += key[r % 3];
    y += key[(r+1) % 3] + r + 1;
  }
  return ((unsigned long long)y << 32) | x;
}

__device__ unsigned long long intpow(unsigned long long a, unsigned long long b) {
  unsigned long long out = 1;
  while (b) {
    if (b & 1) out *= a;
    b >>= 1;
    a *= a;
  }
  return out;
}
