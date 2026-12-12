// Keep the row in registers across the maximum and sum reductions.
extern "C" __global__ void run(float *out, const float *x) {
  constexpr unsigned ITEMS = (WIDTH+127)/128;
  const unsigned row = blockIdx.x*WIDTH;
  float v[ITEMS], m = -__uint_as_float(0x7f800000U);
  #pragma unroll
  for (unsigned i=0; i<ITEMS; ++i) {
    const unsigned col = threadIdx.x + i*128;
    v[i] = col < WIDTH ? x[row+col] : -__uint_as_float(0x7f800000U);
    m = fmaxf(m,v[i]);
  }
  m = block_reduce<true,true>(m);
  float total = 0.f;
  #pragma unroll
  for (unsigned i=0; i<ITEMS; ++i) {
    v[i] = exp2f((v[i]-m)*1.4426950408889634f);
    total += v[i];
  }
  float inv = 1.f/block_reduce<false,true>(total);
  #pragma unroll
  for (unsigned i=0; i<ITEMS; ++i) {
    const unsigned col = threadIdx.x + i*128;
    if (col < WIDTH) out[row+col] = v[i]*inv;
  }
}
