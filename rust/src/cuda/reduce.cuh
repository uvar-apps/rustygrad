// Combine one value per warp through shared memory. The result is valid
// in lane zero. Broadcast only when another operation needs the result.
template<bool Max> __device__ float warp_reduce(float value) {
  #pragma unroll
  for (int offset=16; offset; offset/=2) {
    #ifdef __HIP_PLATFORM_AMD__
    float other = __shfl_down(value, offset, 32);
    #else
    float other = __shfl_down_sync(0xffffffff, value, offset);
    #endif
    value = Max ? fmaxf(value, other) : value + other;
  }
  return value;
}

template<bool Max, bool Broadcast=false> __device__ float block_reduce(float value) {
  __shared__ float partial[32];
  unsigned t = threadIdx.x;
  value = warp_reduce<Max>(value);
  if (t%32 == 0) partial[t/32] = value;
  __syncthreads();
  if (t < 32) {
    value = t < blockDim.x/32 ? partial[t] : (Max ? -__uint_as_float(0x7f800000U) : 0.f);
    value = warp_reduce<Max>(value);
    if (Broadcast && t==0) partial[0] = value;
  }
  if (Broadcast) {
    __syncthreads();
    return partial[0];
  }
  return value;
}
