// CPU expert kernels for cpu_moe.py: experts run straight from their quantized checkpoint bytes, decoded in
// registers, accumulated in fp32. Each kernel has its own target attribute (AVX-512 or AVX2); cm_init picks one
// at run time, so the library is built without -march.
#include <cpuid.h>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr int MAXK = 8;

struct LayerW {
  int fmt = -1;  // 0 = NVFP4, 1 = MXFP8
  bool owned = false;
  const uint8_t* gu = nullptr;  // [E][2I][row bytes], gate j = row 2j, up j = row 2j+1
  const uint8_t* gus = nullptr;
  const uint8_t* dn = nullptr;
  const uint8_t* dns = nullptr;
  float ggu[256], gdn[256];  // NVFP4 global scales per expert (1 for MXFP8)
  size_t gu_row, gus_row, dn_row, dns_row;
};

int H_ = 0, I_ = 0, E_ = 0, T_ = 1;
float GATE_CAP = 0, UP_CAP = 0;
std::vector<LayerW> L_;
float E4M3[256];
float E8M0x256[256];  // 2^(b-127) * 2^8: the 2^8 undoes the fp16 exponent bias trick
alignas(64) float XF[8192];
alignas(64) float HB[MAXK][4096];
std::vector<int> CPUS;
int PF = 0;

#define NI_AVX512 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,f16c")))
#define NI_AVX2 __attribute__((target("avx2,fma,f16c")))
#define NI_F16C __attribute__((target("f16c")))

constexpr int RB = 8;

inline float round_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fff + ((u >> 16) & 1);
  u &= 0xffff0000u;
  std::memcpy(&f, &u, 4);
  return f;
}
NI_F16C float round_f16(float f) { return _cvtsh_ss(_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT)); }
inline float softcap(float v, float cap) { return std::tanh(v / cap) * cap; }
// NVFP4 input order (XF, HB, PX, PH): per 32 inputs, the even ones first (0-15), then the odd ones (16-31).
inline int perm32(int j) { return (j & ~31) | ((j & 1) << 4) | ((j & 31) >> 1); }

namespace k512 {
// lanes 0-7 = block b, lanes 8-15 = block b + 1
NI_AVX512 inline __m512 scale2(const uint8_t* s) {
  return _mm512_mask_broadcastss_ps(_mm512_set1_ps(E4M3[s[0]]), 0xFF00, _mm_set_ss(E4M3[s[1]]));
}

// lane i: weight 2i in bits 0-3, 2i+1 in bits 4-7; vpermps reads only the low 4 bits, so evens need no mask.
NI_AVX512 inline float dot_nvfp4(const uint8_t* c, const uint8_t* s, const float* x, int K) {
  const __m512 lut = _mm512_setr_ps(0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
  __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
  int k = 0;
  for (; k + 64 <= K; k += 64) {
    if (PF) {
      _mm_prefetch((const char*)(c + k / 2 + PF), _MM_HINT_T0);
      if ((k & 511) == 0) _mm_prefetch((const char*)(s + k / 16 + PF / 8), _MM_HINT_T0);
    }
    const __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(c + k / 2)));
    const __m512i u = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(c + k / 2 + 16)));
    const __m512 ev = _mm512_permutexvar_ps(v, lut), od = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut);
    const __m512 eu = _mm512_permutexvar_ps(u, lut), ou = _mm512_permutexvar_ps(_mm512_srli_epi32(u, 4), lut);
    const __m512 t0 = _mm512_fmadd_ps(od, _mm512_load_ps(x + k + 16), _mm512_mul_ps(ev, _mm512_load_ps(x + k)));
    const __m512 t1 = _mm512_fmadd_ps(ou, _mm512_load_ps(x + k + 48), _mm512_mul_ps(eu, _mm512_load_ps(x + k + 32)));
    a0 = _mm512_fmadd_ps(t0, scale2(s + k / 16), a0);
    a1 = _mm512_fmadd_ps(t1, scale2(s + k / 16 + 2), a1);
  }
  for (; k < K; k += 32) {
    const __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(c + k / 2)));
    const __m512 ev = _mm512_permutexvar_ps(v, lut), od = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut);
    const __m512 t0 = _mm512_fmadd_ps(od, _mm512_load_ps(x + k + 16), _mm512_mul_ps(ev, _mm512_load_ps(x + k)));
    a0 = _mm512_fmadd_ps(t0, scale2(s + k / 16), a0);
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
}

NI_AVX512 inline __m512i e4m3_to_f16bits(__m512i b) {
  const __m512i m7f = _mm512_set1_epi16(0x7f), m80 = _mm512_set1_epi16(0x80);
  return _mm512_or_si512(_mm512_slli_epi16(_mm512_and_si512(b, m7f), 7), _mm512_slli_epi16(_mm512_and_si512(b, m80), 8));
}

NI_AVX512 inline float dot_mxfp8(const uint8_t* c, const uint8_t* s, const float* x, int K) {
  __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
  int k = 0;
  for (; k + 64 <= K; k += 64) {
    if (PF) {
      _mm_prefetch((const char*)(c + k + PF), _MM_HINT_T0);
      if ((k & 1023) == 0) _mm_prefetch((const char*)(s + k / 32 + PF / 32), _MM_HINT_T0);
    }
    __m512i h0 = e4m3_to_f16bits(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(c + k))));
    __m512i h1 = e4m3_to_f16bits(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(c + k + 32))));
    __m512 t0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm512_extracti64x4_epi64(h0, 1)), _mm512_load_ps(x + k + 16),
                                _mm512_mul_ps(_mm512_cvtph_ps(_mm512_castsi512_si256(h0)), _mm512_load_ps(x + k)));
    __m512 t1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm512_extracti64x4_epi64(h1, 1)), _mm512_load_ps(x + k + 48),
                                _mm512_mul_ps(_mm512_cvtph_ps(_mm512_castsi512_si256(h1)), _mm512_load_ps(x + k + 32)));
    a0 = _mm512_fmadd_ps(t0, _mm512_set1_ps(E8M0x256[s[k / 32]]), a0);
    a1 = _mm512_fmadd_ps(t1, _mm512_set1_ps(E8M0x256[s[k / 32 + 1]]), a1);
  }
  for (; k < K; k += 32) {
    __m512i h0 = e4m3_to_f16bits(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(c + k))));
    __m512 t0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm512_extracti64x4_epi64(h0, 1)), _mm512_load_ps(x + k + 16),
                                _mm512_mul_ps(_mm512_cvtph_ps(_mm512_castsi512_si256(h0)), _mm512_load_ps(x + k)));
    a0 = _mm512_fmadd_ps(t0, _mm512_set1_ps(E8M0x256[s[k / 32]]), a0);
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
}

template <int R>
NI_AVX512 inline void dotm_nvfp4(const uint8_t* c, const uint8_t* s, const float* x, size_t xs, int K, float* out) {
  const __m512 lut = _mm512_setr_ps(0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
  __m512 acc[R];
  for (int r = 0; r < R; r++) acc[r] = _mm512_setzero_ps();
  for (int k = 0; k < K; k += 32) {
    if (PF && (k & 63) == 0) _mm_prefetch((const char*)(c + k / 2 + PF), _MM_HINT_T0);
    const __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(c + k / 2)));
    // w x scale is exact in fp32 (e2m1 x e4m3)
    const __m512 sc = scale2(s + k / 16);
    const __m512 w0 = _mm512_mul_ps(_mm512_permutexvar_ps(v, lut), sc);
    const __m512 w1 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut), sc);
    for (int r = 0; r < R; r++) {
      acc[r] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x + r * xs + k), acc[r]);
      acc[r] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x + r * xs + k + 16), acc[r]);
    }
  }
  for (int r = 0; r < R; r++) out[r] = _mm512_reduce_add_ps(acc[r]);
}

template <int R>
NI_AVX512 inline void dotm_mxfp8(const uint8_t* c, const uint8_t* s, const float* x, size_t xs, int K, float* out) {
  __m512 acc[R];
  for (int r = 0; r < R; r++) acc[r] = _mm512_setzero_ps();
  for (int k = 0; k < K; k += 32) {
    if (PF) _mm_prefetch((const char*)(c + k + PF), _MM_HINT_T0);
    __m512i h0 = e4m3_to_f16bits(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(c + k))));
    const __m512 sc = _mm512_set1_ps(E8M0x256[s[k / 32]]);
    const __m512 w0 = _mm512_mul_ps(_mm512_cvtph_ps(_mm512_castsi512_si256(h0)), sc);
    const __m512 w1 = _mm512_mul_ps(_mm512_cvtph_ps(_mm512_extracti64x4_epi64(h0, 1)), sc);
    for (int r = 0; r < R; r++) {
      acc[r] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x + r * xs + k), acc[r]);
      acc[r] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x + r * xs + k + 16), acc[r]);
    }
  }
  for (int r = 0; r < R; r++) out[r] = _mm512_reduce_add_ps(acc[r]);
}

NI_AVX512 void dotm(int fmt, int R, const uint8_t* c, const uint8_t* s, const float* x, size_t xs, int K, float* out) {
#define NI_CASE(n) case n: fmt == 0 ? dotm_nvfp4<n>(c, s, x, xs, K, out) : dotm_mxfp8<n>(c, s, x, xs, K, out); break;
  switch (R) { NI_CASE(1) NI_CASE(2) NI_CASE(3) NI_CASE(4) NI_CASE(5) NI_CASE(6) NI_CASE(7) NI_CASE(8) }
#undef NI_CASE
}
NI_AVX512 float dot_nv(const uint8_t* c, const uint8_t* s, const float* x, int K) { return dot_nvfp4(c, s, x, K); }
NI_AVX512 float dot_mx(const uint8_t* c, const uint8_t* s, const float* x, int K) { return dot_mxfp8(c, s, x, K); }
}

// AVX2 (8 lanes). NVFP4: the 8-entry table stores magnitude m as value ^ (m << 28), so xor with (code << 28)
// restores the value and sets the sign bit in one op.
namespace k2 {
NI_AVX2 inline __m256 nvfp4_lut() {
  static const float v[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  int32_t b[8];
  for (int m = 0; m < 8; m++) {
    std::memcpy(&b[m], &v[m], 4);
    b[m] ^= (int32_t)((uint32_t)m << 28);
  }
  return _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i*)b));
}
NI_AVX2 inline __m256 dec4(__m256 lut, __m256i v) {
  return _mm256_xor_ps(_mm256_permutevar8x32_ps(lut, v), _mm256_castsi256_ps(_mm256_slli_epi32(v, 28)));
}
NI_AVX2 inline float hsum(__m256 v) {
  __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  a = _mm_add_ps(a, _mm_movehl_ps(a, a));
  return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a)));
}
// w[0], w[1] = even weights of blocks b, b + 1; w[2], w[3] = odd weights. They pair with perm32 x[0-31] in order.
NI_AVX2 inline void dec_nvfp4_32(__m256 lut, const uint8_t* c, __m256* w) {
  const __m256i v0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)c));
  const __m256i v1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(c + 8)));
  w[0] = dec4(lut, v0), w[1] = dec4(lut, v1);
  w[2] = dec4(lut, _mm256_srli_epi32(v0, 4)), w[3] = dec4(lut, _mm256_srli_epi32(v1, 4));
}
NI_AVX2 inline __m256i e4m3_to_f16bits(__m256i b) {
  const __m256i m7f = _mm256_set1_epi16(0x7f), m80 = _mm256_set1_epi16(0x80);
  return _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(b, m7f), 7), _mm256_slli_epi16(_mm256_and_si256(b, m80), 8));
}
NI_AVX2 inline void dec_mxfp8_32(const uint8_t* c, __m256* w) {
  const __m256i h0 = e4m3_to_f16bits(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)c)));
  const __m256i h1 = e4m3_to_f16bits(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(c + 16))));
  w[0] = _mm256_cvtph_ps(_mm256_castsi256_si128(h0)), w[1] = _mm256_cvtph_ps(_mm256_extracti128_si256(h0, 1));
  w[2] = _mm256_cvtph_ps(_mm256_castsi256_si128(h1)), w[3] = _mm256_cvtph_ps(_mm256_extracti128_si256(h1, 1));
}

NI_AVX2 float dot_nv(const uint8_t* c, const uint8_t* s, const float* x, int K) {
  const __m256 lut = nvfp4_lut();
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
  __m256 w[4], u[4];
  int k = 0;
  for (; k + 64 <= K; k += 64) {
    if (PF) {
      _mm_prefetch((const char*)(c + k / 2 + PF), _MM_HINT_T0);
      if ((k & 511) == 0) _mm_prefetch((const char*)(s + k / 16 + PF / 8), _MM_HINT_T0);
    }
    dec_nvfp4_32(lut, c + k / 2, w);
    dec_nvfp4_32(lut, c + k / 2 + 16, u);
    const __m256 t0 = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(x + k + 16), _mm256_mul_ps(w[0], _mm256_loadu_ps(x + k)));
    const __m256 t1 = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(x + k + 24), _mm256_mul_ps(w[1], _mm256_loadu_ps(x + k + 8)));
    const __m256 t2 = _mm256_fmadd_ps(u[2], _mm256_loadu_ps(x + k + 48), _mm256_mul_ps(u[0], _mm256_loadu_ps(x + k + 32)));
    const __m256 t3 = _mm256_fmadd_ps(u[3], _mm256_loadu_ps(x + k + 56), _mm256_mul_ps(u[1], _mm256_loadu_ps(x + k + 40)));
    a0 = _mm256_fmadd_ps(t0, _mm256_set1_ps(E4M3[s[k / 16]]), a0);
    a1 = _mm256_fmadd_ps(t1, _mm256_set1_ps(E4M3[s[k / 16 + 1]]), a1);
    a2 = _mm256_fmadd_ps(t2, _mm256_set1_ps(E4M3[s[k / 16 + 2]]), a2);
    a3 = _mm256_fmadd_ps(t3, _mm256_set1_ps(E4M3[s[k / 16 + 3]]), a3);
  }
  for (; k < K; k += 32) {
    dec_nvfp4_32(lut, c + k / 2, w);
    const __m256 t0 = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(x + k + 16), _mm256_mul_ps(w[0], _mm256_loadu_ps(x + k)));
    const __m256 t1 = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(x + k + 24), _mm256_mul_ps(w[1], _mm256_loadu_ps(x + k + 8)));
    a0 = _mm256_fmadd_ps(t0, _mm256_set1_ps(E4M3[s[k / 16]]), a0);
    a1 = _mm256_fmadd_ps(t1, _mm256_set1_ps(E4M3[s[k / 16 + 1]]), a1);
  }
  return hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}

NI_AVX2 float dot_mx(const uint8_t* c, const uint8_t* s, const float* x, int K) {
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
  __m256 w[4];
  for (int k = 0; k < K; k += 32) {
    if (PF) {
      _mm_prefetch((const char*)(c + k + PF), _MM_HINT_T0);
      if ((k & 1023) == 0) _mm_prefetch((const char*)(s + k / 32 + PF / 32), _MM_HINT_T0);
    }
    dec_mxfp8_32(c + k, w);
    const __m256 t0 = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(x + k + 8), _mm256_mul_ps(w[0], _mm256_loadu_ps(x + k)));
    const __m256 t1 = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(x + k + 24), _mm256_mul_ps(w[2], _mm256_loadu_ps(x + k + 16)));
    const __m256 sc = _mm256_set1_ps(E8M0x256[s[k / 32]]);
    a0 = _mm256_fmadd_ps(t0, sc, a0);
    a1 = _mm256_fmadd_ps(t1, sc, a1);
  }
  return hsum(_mm256_add_ps(a0, a1));
}

template <int R>
NI_AVX2 inline void dotm_nvfp4(const uint8_t* c, const uint8_t* s, const float* x, size_t xs, int K, float* out) {
  const __m256 lut = nvfp4_lut();
  __m256 acc[R], w[4];
  for (int r = 0; r < R; r++) acc[r] = _mm256_setzero_ps();
  for (int k = 0; k < K; k += 32) {
    if (PF && (k & 63) == 0) _mm_prefetch((const char*)(c + k / 2 + PF), _MM_HINT_T0);
    dec_nvfp4_32(lut, c + k / 2, w);
    const __m256 s0 = _mm256_set1_ps(E4M3[s[k / 16]]), s1 = _mm256_set1_ps(E4M3[s[k / 16 + 1]]);
    w[0] = _mm256_mul_ps(w[0], s0), w[2] = _mm256_mul_ps(w[2], s0);  // exact: e2m1 x e4m3
    w[1] = _mm256_mul_ps(w[1], s1), w[3] = _mm256_mul_ps(w[3], s1);
    for (int r = 0; r < R; r++)
      for (int q = 0; q < 4; q++) acc[r] = _mm256_fmadd_ps(w[q], _mm256_loadu_ps(x + r * xs + k + 8 * q), acc[r]);
  }
  for (int r = 0; r < R; r++) out[r] = hsum(acc[r]);
}

template <int R>
NI_AVX2 inline void dotm_mxfp8(const uint8_t* c, const uint8_t* s, const float* x, size_t xs, int K, float* out) {
  __m256 acc[R], w[4];
  for (int r = 0; r < R; r++) acc[r] = _mm256_setzero_ps();
  for (int k = 0; k < K; k += 32) {
    if (PF) _mm_prefetch((const char*)(c + k + PF), _MM_HINT_T0);
    dec_mxfp8_32(c + k, w);
    const __m256 sc = _mm256_set1_ps(E8M0x256[s[k / 32]]);
    for (int q = 0; q < 4; q++) w[q] = _mm256_mul_ps(w[q], sc);
    for (int r = 0; r < R; r++)
      for (int q = 0; q < 4; q++) acc[r] = _mm256_fmadd_ps(w[q], _mm256_loadu_ps(x + r * xs + k + 8 * q), acc[r]);
  }
  for (int r = 0; r < R; r++) out[r] = hsum(acc[r]);
}

NI_AVX2 void dotm(int fmt, int R, const uint8_t* c, const uint8_t* s, const float* x, size_t xs, int K, float* out) {
#define NI_CASE(n) case n: fmt == 0 ? dotm_nvfp4<n>(c, s, x, xs, K, out) : dotm_mxfp8<n>(c, s, x, xs, K, out); break;
  switch (R) { NI_CASE(1) NI_CASE(2) NI_CASE(3) NI_CASE(4) NI_CASE(5) NI_CASE(6) NI_CASE(7) NI_CASE(8) }
#undef NI_CASE
}
}

template <int ISA>
inline float dot_nv(const uint8_t* c, const uint8_t* s, const float* x, int K) {
  if constexpr (ISA == 2) return k512::dot_nv(c, s, x, K); else return k2::dot_nv(c, s, x, K);
}
template <int ISA>
inline float dot_mx(const uint8_t* c, const uint8_t* s, const float* x, int K) {
  if constexpr (ISA == 2) return k512::dot_mx(c, s, x, K); else return k2::dot_mx(c, s, x, K);
}
template <int ISA>
inline void dotm(int fmt, int R, const uint8_t* c, const uint8_t* s, const float* x, size_t xs, int K, float* out) {
  if constexpr (ISA == 2) k512::dotm(fmt, R, c, s, x, xs, K, out); else k2::dotm(fmt, R, c, s, x, xs, K, out);
}

NI_AVX512 __attribute__((flatten)) void run_part_512(int t);
NI_AVX2 __attribute__((flatten)) void run_part_2(int t);
void (*RUN_PART)(int) = run_part_2;
int ISA = 0;

int isa_max() {
  __builtin_cpu_init();
  unsigned a = 0, b = 0, c = 0, d = 0;
  const bool f16c = __get_cpuid(1, &a, &b, &c, &d) && (c & bit_F16C);
  if (!(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && f16c)) return 0;
  return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
                 __builtin_cpu_supports("avx512vl") ? 2 : 1;
}

int set_isa(int isa) {
  if (isa < 1 || isa > isa_max()) return -3;
  RUN_PART = isa == 2 ? run_part_512 : run_part_2;
  ISA = isa;
  return 0;
}

struct Job {
  int kind = 0;  // 1 = visit, 2 = fill layer, 3 = pairs, 4 = touch layer, 5 = copy
  int layer = 0, n = 0;
  int ex[MAXK];
  float wt[MAXK];
  float* y = nullptr;
  const uint8_t *src_gu, *src_gus, *src_dn, *src_dns;
  int ng = 0, np = 0;
  const int *gex = nullptr, *gst = nullptr, *gln = nullptr;
  const uint16_t* xb = nullptr;
  float* yp = nullptr;
  int nc = 0;
  uint8_t* const* cdst = nullptr;
  const uint8_t* const* csrc = nullptr;
  const size_t* clen = nullptr;
  size_t ctotal = 0;
  std::atomic<long> touched{0};
};
std::vector<float> PX, PH;
Job JOB;
std::atomic<uint64_t> GEN{0};
std::atomic<int> DONE{0};
std::atomic<int> BAR_COUNT{0};
std::atomic<int> BAR_SENSE{0};
std::atomic<bool> STOP{false};
std::vector<std::thread> WORKERS;

void barrier() {
  int s = BAR_SENSE.load(std::memory_order_acquire);
  if (BAR_COUNT.fetch_add(1, std::memory_order_acq_rel) == T_ - 1) {
    BAR_COUNT.store(0, std::memory_order_relaxed);
    BAR_SENSE.store(s ^ 1, std::memory_order_release);
  } else {
    while (BAR_SENSE.load(std::memory_order_acquire) == s) _mm_pause();
  }
}

inline void range(int n, int t, int& a, int& b) {
  a = (int)((long)n * t / T_);
  b = (int)((long)n * (t + 1) / T_);
}

void copy_row(const LayerW& w, int which, int e, int r) {
  const size_t rows = which == 0 ? 2 * (size_t)I_ : (size_t)H_;
  const size_t cb = which == 0 ? w.gu_row : w.dn_row, sb = which == 0 ? w.gus_row : w.dns_row;
  const size_t ci = ((size_t)e * rows + r) * cb, si = ((size_t)e * rows + r) * sb;
  std::memcpy(const_cast<uint8_t*>(which == 0 ? w.gu : w.dn) + ci, (which == 0 ? JOB.src_gu : JOB.src_dn) + ci, cb);
  std::memcpy(const_cast<uint8_t*>(which == 0 ? w.gus : w.dns) + si, (which == 0 ? JOB.src_gus : JOB.src_dns) + si, sb);
}

long touch_range(const uint8_t* p, size_t n) {
  long s = 0;
  for (size_t i = 0; i < n; i += 4096) s += ((const volatile uint8_t*)p)[i];
  if (n) s += ((const volatile uint8_t*)p)[n - 1];
  return s;
}

// Non-temporal stores: the page-locked destination is not pulled into the cache.
NI_AVX2 void copy_nt(uint8_t* d, const uint8_t* s, size_t n) {
  size_t head = (32 - ((uintptr_t)d & 31)) & 31;
  if (head > n) head = n;
  std::memcpy(d, s, head);
  d += head, s += head, n -= head;
  size_t i = 0;
  for (; i + 128 <= n; i += 128) {
    const __m256i v0 = _mm256_loadu_si256((const __m256i*)(s + i)), v1 = _mm256_loadu_si256((const __m256i*)(s + i + 32));
    const __m256i v2 = _mm256_loadu_si256((const __m256i*)(s + i + 64)), v3 = _mm256_loadu_si256((const __m256i*)(s + i + 96));
    _mm256_stream_si256((__m256i*)(d + i), v0), _mm256_stream_si256((__m256i*)(d + i + 32), v1);
    _mm256_stream_si256((__m256i*)(d + i + 64), v2), _mm256_stream_si256((__m256i*)(d + i + 96), v3);
  }
  std::memcpy(d + i, s + i, n - i);
}

void copy_part(int t) {
  const size_t a = JOB.ctotal * t / T_ & ~(size_t)63, b = t == T_ - 1 ? JOB.ctotal : JOB.ctotal * (t + 1) / T_ & ~(size_t)63;
  size_t base = 0;
  for (int i = 0; i < JOB.nc && base < b; i++) {
    const size_t lo = std::max(a, base), hi = std::min(b, base + JOB.clen[i]);
    if (lo < hi) copy_nt(JOB.cdst[i] + (lo - base), JOB.csrc[i] + (lo - base), hi - lo);
    base += JOB.clen[i];
  }
  _mm_sfence();  // streaming stores are weakly ordered: fence before the copy engine reads
}

template <int ISA>
inline void run_part_t(int t) {
  LayerW& w = L_[JOB.layer];
  int a, b;
  if (JOB.kind == 2) {  // first touch: each thread writes the rows it will read (its NUMA node)
    range(I_, t, a, b);
    for (int e = 0; e < E_; e++)
      for (int j = a; j < b; j++) copy_row(w, 0, e, 2 * j), copy_row(w, 0, e, 2 * j + 1);
    range(H_, t, a, b);
    for (int e = 0; e < E_; e++)
      for (int r = a; r < b; r++) copy_row(w, 1, e, r);
    return;
  }
  if (JOB.kind == 4) {
    long sum = 0;
    range(I_, t, a, b);
    for (int e = 0; e < E_; e++) {
      const size_t r0 = (size_t)e * 2 * I_ + 2 * (size_t)a, n = 2 * (size_t)(b - a);
      sum += touch_range(w.gu + r0 * w.gu_row, n * w.gu_row) + touch_range(w.gus + r0 * w.gus_row, n * w.gus_row);
    }
    range(H_, t, a, b);
    for (int e = 0; e < E_; e++) {
      const size_t r0 = (size_t)e * H_ + a, n = (size_t)(b - a);
      sum += touch_range(w.dn + r0 * w.dn_row, n * w.dn_row) + touch_range(w.dns + r0 * w.dns_row, n * w.dns_row);
    }
    JOB.touched += sum;
    return;
  }
  if (JOB.kind == 5) {
    copy_part(t);
    return;
  }
  if (JOB.kind == 3) {
    range(JOB.np, t, a, b);
    for (int p = a; p < b; p++)
      for (int i = 0; i < H_; i++) {
        uint32_t u = (uint32_t)JOB.xb[(size_t)p * H_ + i] << 16;
        std::memcpy(&PX[(size_t)p * H_ + (w.fmt == 0 ? perm32(i) : i)], &u, 4);
      }
    barrier();
    range(I_, t, a, b);
    float g[RB], u[RB];
    for (int q = 0; q < JOB.ng; q++) {
      const int e = JOB.gex[q];
      const size_t rows = 2 * (size_t)I_;
      const uint8_t* c = w.gu + (size_t)e * rows * w.gu_row;
      const uint8_t* s = w.gus + (size_t)e * rows * w.gus_row;
      for (int r0 = 0; r0 < JOB.gln[q]; r0 += RB) {
        const int R = std::min(RB, JOB.gln[q] - r0), p0 = JOB.gst[q] + r0;
        const float* x = &PX[(size_t)p0 * H_];
        for (int j = a; j < b; j++) {
          dotm<ISA>(w.fmt, R, c + (2 * j) * w.gu_row, s + (2 * j) * w.gus_row, x, H_, H_, g);
          dotm<ISA>(w.fmt, R, c + (2 * j + 1) * w.gu_row, s + (2 * j + 1) * w.gus_row, x, H_, H_, u);
          for (int r = 0; r < R; r++) {
            const float gg = g[r] * w.ggu[e], uu = u[r] * w.ggu[e];
            const float h = softcap(gg, GATE_CAP) * (1.f / (1.f + std::exp(-gg))) * softcap(uu, UP_CAP);
            if (w.fmt == 0)
              PH[(size_t)(p0 + r) * I_ + perm32(j)] = round_f16(h);
            else
              PH[(size_t)(p0 + r) * I_ + j] = round_bf16(h);
          }
        }
      }
    }
    barrier();
    range(H_, t, a, b);
    float d[RB];
    for (int q = 0; q < JOB.ng; q++) {
      const int e = JOB.gex[q];
      for (int r0 = 0; r0 < JOB.gln[q]; r0 += RB) {
        const int R = std::min(RB, JOB.gln[q] - r0), p0 = JOB.gst[q] + r0;
        const float* hh = &PH[(size_t)p0 * I_];
        for (int r = a; r < b; r++) {
          dotm<ISA>(w.fmt, R, w.dn + ((size_t)e * H_ + r) * w.dn_row, w.dns + ((size_t)e * H_ + r) * w.dns_row, hh, I_,
               I_, d);
          for (int k = 0; k < R; k++) JOB.yp[(size_t)(p0 + k) * H_ + r] = d[k] * w.gdn[e];
        }
      }
    }
    return;
  }
  range(I_, t, a, b);
  for (int k = 0; k < JOB.n; k++) {
    const int e = JOB.ex[k];
    const size_t rows = 2 * (size_t)I_;
    const uint8_t* c = w.gu + (size_t)e * rows * w.gu_row;
    const uint8_t* s = w.gus + (size_t)e * rows * w.gus_row;
    for (int j = a; j < b; j++) {
      float g, u;
      if (w.fmt == 0) {
        g = dot_nv<ISA>(c + (2 * j) * w.gu_row, s + (2 * j) * w.gus_row, XF, H_) * w.ggu[e];
        u = dot_nv<ISA>(c + (2 * j + 1) * w.gu_row, s + (2 * j + 1) * w.gus_row, XF, H_) * w.ggu[e];
      } else {
        g = dot_mx<ISA>(c + (2 * j) * w.gu_row, s + (2 * j) * w.gus_row, XF, H_);
        u = dot_mx<ISA>(c + (2 * j + 1) * w.gu_row, s + (2 * j + 1) * w.gus_row, XF, H_);
      }
      // round h as the GPU kernels do: fp16 (NVFP4) / bf16 (MXFP8)
      const float h = softcap(g, GATE_CAP) * (1.f / (1.f + std::exp(-g))) * softcap(u, UP_CAP);
      if (w.fmt == 0)
        HB[k][perm32(j)] = round_f16(h);
      else
        HB[k][j] = round_bf16(h);
    }
  }
  barrier();
  range(H_, t, a, b);
  for (int r = a; r < b; r++) {
    float acc = 0.f;
    for (int k = 0; k < JOB.n; k++) {
      const int e = JOB.ex[k];
      const uint8_t* c = w.dn + ((size_t)e * H_ + r) * w.dn_row;
      const uint8_t* s = w.dns + ((size_t)e * H_ + r) * w.dns_row;
      const float d = w.fmt == 0 ? dot_nv<ISA>(c, s, HB[k], I_) * w.gdn[e] : dot_mx<ISA>(c, s, HB[k], I_);
      acc += JOB.wt[k] * d;
    }
    JOB.y[r] = acc;
  }
}

NI_AVX512 __attribute__((flatten)) void run_part_512(int t) { run_part_t<2>(t); }
NI_AVX2 __attribute__((flatten)) void run_part_2(int t) { run_part_t<1>(t); }

void pin_to(int cpu) {
  if (cpu < 0) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

void worker(int t) {
  pin_to(t < (int)CPUS.size() ? CPUS[t] : -1);
  uint64_t seen = 0;  // GEN is 0 until the first dispatch, which comes after every worker exists
  for (;;) {
    auto t0 = std::chrono::steady_clock::now();
    int spins = 0;
    uint64_t g;
    while ((g = GEN.load(std::memory_order_acquire)) == seen) {
      if (STOP.load(std::memory_order_relaxed)) return;
      _mm_pause();
      if (++spins > 4096) {
        spins = 0;
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(20))
          std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
    }
    seen = g;
    RUN_PART(t);
    DONE.fetch_add(1, std::memory_order_acq_rel);
  }
}

void set_input(int fmt, const uint16_t* x) {
  for (int i = 0; i < H_; i++) {
    uint32_t u = (uint32_t)x[i] << 16;
    std::memcpy(&XF[fmt == 0 ? perm32(i) : i], &u, 4);
  }
}

void dispatch() {
  DONE.store(0, std::memory_order_relaxed);
  GEN.fetch_add(1, std::memory_order_acq_rel);
  RUN_PART(0);
  while (DONE.load(std::memory_order_acquire) != T_ - 1) _mm_pause();
}

}

extern "C" {

// cpus[0] = the calling thread
int cm_init(int n_layers, int E, int H, int I, int n_threads, const int* cpus, int n_cpus, float gate_cap, float up_cap) {
  if (H > 8192 || I > 4096 || E > 256 || H % 32 || I % 32) return -1;
  // -2: no AVX2/FMA/F16C; -3: avx512 asked, not available
  const char* want = std::getenv("NANO_INKLING_CPU_ISA");
  const int best = isa_max();
  if (best == 0) return -2;
  const int rc = set_isa(want && !std::strcmp(want, "avx2") ? 1 : want && !std::strcmp(want, "avx512") ? 2 : best);
  if (rc) return rc;
  H_ = H, I_ = I, E_ = E, T_ = n_threads, GATE_CAP = gate_cap, UP_CAP = up_cap;
  L_.assign(n_layers, LayerW());
  CPUS.assign(cpus, cpus + n_cpus);
  for (int b = 0; b < 256; b++) {
    // e4m3fn: bias 7, no inf; 0x7f / 0xff = NaN (never used as scales)
    int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    float v = e == 0 ? std::ldexp((float)m / 8.f, -6) : std::ldexp(1.f + (float)m / 8.f, e - 7);
    E4M3[b] = s ? -v : v;
    E8M0x256[b] = std::ldexp(1.f, b - 127 + 8);
  }
  pin_to(n_cpus > 0 ? cpus[0] : -1);
  for (int t = 1; t < T_; t++) WORKERS.emplace_back(worker, t);
  return 0;
}

void cm_set_prefetch(int bytes) { PF = bytes; }
int cm_isa() { return ISA; }
int cm_isa_max() { return isa_max(); }
int cm_set_isa(int isa) { return set_isa(isa); }

void cm_shutdown() {
  STOP.store(true);
  for (auto& w : WORKERS) w.join();
  WORKERS.clear();
}

void set_dims(LayerW& w, int fmt, const float* ggu, const float* gdn) {
  w.fmt = fmt;
  const int G = fmt == 0 ? 16 : 32;
  w.gu_row = fmt == 0 ? H_ / 2 : H_, w.gus_row = H_ / G;
  w.dn_row = fmt == 0 ? I_ / 2 : I_, w.dns_row = I_ / G;
  for (int e = 0; e < E_; e++) {
    w.ggu[e] = fmt == 0 ? ggu[e] : 1.f;
    w.gdn[e] = fmt == 0 ? gdn[e] : 1.f;
  }
}

// Copy one layer's experts (checkpoint layouts) into memory allocated here; each worker writes the rows it reads.
int cm_load_layer(int l, int fmt, const uint8_t* gu, const uint8_t* gus, const uint8_t* dn, const uint8_t* dns,
                  const float* ggu, const float* gdn) {
  LayerW& w = L_[l];
  set_dims(w, fmt, ggu, gdn);
  auto alloc = [](size_t n) {
    const size_t A = 2u << 20;
    void* p = std::aligned_alloc(A, (n + A - 1) / A * A);
    if (p) madvise(p, (n + A - 1) / A * A, MADV_HUGEPAGE);
    return (uint8_t*)p;
  };
  w.gu = alloc((size_t)E_ * 2 * I_ * w.gu_row);
  w.gus = alloc((size_t)E_ * 2 * I_ * w.gus_row);
  w.dn = alloc((size_t)E_ * H_ * w.dn_row);
  w.dns = alloc((size_t)E_ * H_ * w.dns_row);
  w.owned = true;
  if (!w.gu || !w.gus || !w.dn || !w.dns) return -1;
  JOB.kind = 2, JOB.layer = l, JOB.src_gu = gu, JOB.src_gus = gus, JOB.src_dn = dn, JOB.src_dns = dns;
  dispatch();
  return 0;
}

// Same without a copy: the caller keeps the memory alive and unchanged; any alignment is fine.
int cm_set_layer(int l, int fmt, const uint8_t* gu, const uint8_t* gus, const uint8_t* dn, const uint8_t* dns,
                 const float* ggu, const float* gdn) {
  LayerW& w = L_[l];
  set_dims(w, fmt, ggu, gdn);
  w.gu = gu, w.gus = gus, w.dn = dn, w.dns = dns, w.owned = false;
  return 0;
}

// Fault one layer's experts in, each worker its own rows (NUMA first touch). Returns a checksum.
long cm_touch_layer(int l) {
  JOB.kind = 4, JOB.layer = l, JOB.touched = 0;
  dispatch();
  return JOB.touched.load();
}

const uint8_t* cm_layer_ptr(int l, int which) {
  const LayerW& w = L_[l];
  return which == 0 ? w.gu : which == 1 ? w.gus : which == 2 ? w.dn : w.dns;
}

void cm_copy(int n, uint8_t* const* dst, const uint8_t* const* src, const size_t* len) {
  size_t total = 0;
  for (int i = 0; i < n; i++) total += len[i];
  if (!total) return;
  JOB.kind = 5, JOB.nc = n, JOB.cdst = dst, JOB.csrc = src, JOB.clen = len, JOB.ctotal = total;
  dispatch();
}

// One visit: y (fp32, H) = sum of wt * expert(x) over routed experts with on_gpu[e] == 0; x is bf16 bits [H].
// Returns the number of experts computed.
int cm_visit(int l, int top_k, const int* idx, const float* wt, const uint8_t* on_gpu, const uint16_t* x, float* y) {
  int n = 0;
  for (int k = 0; k < top_k; k++)
    if (!on_gpu[idx[k]]) JOB.ex[n] = idx[k], JOB.wt[n] = wt[k], n++;
  if (n == 0) {
    std::memset(y, 0, sizeof(float) * H_);
    return 0;
  }
  set_input(L_[l].fmt, x);
  JOB.kind = 1, JOB.layer = l, JOB.n = n, JOB.y = y;
  dispatch();
  return n;
}

void cm_experts(int l, int n, const int* ex, const float* wt, const uint16_t* x, float* y) {
  set_input(L_[l].fmt, x);
  for (int k = 0; k < n; k++) JOB.ex[k] = ex[k], JOB.wt[k] = wt[k];
  JOB.kind = 1, JOB.layer = l, JOB.n = n, JOB.y = y;
  dispatch();
}

// Prefill: y[row] (fp32, not weighted) = ex[g](x[row]) for the consecutive rows of group g; x bf16 [n][H].
void cm_pairs(int l, int ng, const int* ex, const int* start, const int* len, int n_rows, const uint16_t* x, float* y) {
  if (n_rows == 0) return;
  if (PX.size() < (size_t)n_rows * H_) PX.resize((size_t)n_rows * H_);
  if (PH.size() < (size_t)n_rows * I_) PH.resize((size_t)n_rows * I_);
  JOB.kind = 3, JOB.layer = l, JOB.ng = ng, JOB.np = n_rows, JOB.gex = ex, JOB.gst = start, JOB.gln = len;
  JOB.xb = x, JOB.yp = y;
  dispatch();
}

}
