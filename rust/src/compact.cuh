// Shared conversion for binary16, bfloat16 and the four tinygrad fp8 formats.
// M is the fraction width, S the sign bit, and I the first reserved exponent code.
template<int M, int B, unsigned S, unsigned I, bool FNUZ>
__device__ float unpack(unsigned bits) {
  unsigned mag = bits & (S-1);
  if ((FNUZ && bits == S) || mag > I || (I == 127 && mag == 127))
    return __uint_as_float(0x7fc00000U);
  int exp = mag >> M;
  unsigned mant = mag & ((1U << M)-1);
  float v = mag == I ? __uint_as_float(0x7f800000U)
                      : ldexpf((float)(mant + (exp ? 1U << M : 0)), (exp ? exp : 1) - B - M);
  return bits & S ? -v : v;
}

template<int M, int B, unsigned S, unsigned I, bool FNUZ>
__device__ unsigned pack(double x) {
  unsigned sign = signbit(x) ? S : 0;
  if (!isfinite(x)) return FNUZ ? S : (sign | (isnan(x) ? S-1 : I));
  x = fabs(x);
  int exp = (int)(__double_as_longlong(x) >> 52) - 1023 + B;
  if (exp < 1) exp = 1;
  unsigned limit = I - (S == 128);
  unsigned bits = limit;
  if (exp <= (int)(limit >> M)) {
    unsigned rounded = __double2uint_rn(ldexp(x, B + M - exp));
    bits = min(limit, ((unsigned)(exp-1) << M) + rounded);
  }
  return FNUZ && bits == 0 ? 0 : (sign | bits);
}
