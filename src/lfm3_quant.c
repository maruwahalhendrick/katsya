#include "lfm3_quant.h"

#include <math.h>
#include <string.h>

#if defined(__SSSE3__) || defined(__SSE4_1__) || defined(__AVX__)
#include <immintrin.h>
#define LFM3_HAVE_SSSE3 1
#endif

#if defined(__SSE4_1__)
#define LFM3_HAVE_SSE41 1
#endif

#if defined(__AVX__)
#define LFM3_HAVE_AVX 1
#endif

float g_fp16_to_fp32_lut[65536];
static int g_quant_inited = 0;

static float compute_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

void lfm3_quant_init(void) {
    if (g_quant_inited) return;
    for (uint32_t i = 0; i < 65536; i++) {
        g_fp16_to_fp32_lut[i] = compute_fp16_to_fp32((uint16_t)i);
    }
    g_quant_inited = 1;
}

ggml_fp16_t lfm3_fp32_to_fp16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) return (ggml_fp16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        return (ggml_fp16_t)(sign | ((mant + (1u << (shift - 1))) >> shift));
    } else if (exp >= 31) {
        if (exp == 143 && mant != 0) return (ggml_fp16_t)(sign | 0x7E00u);
        return (ggml_fp16_t)(sign | 0x7C00u);
    }
    uint32_t r = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (r & 0x00800000u) {
        r = 0;
        exp++;
        if (exp >= 31) return (ggml_fp16_t)(sign | 0x7C00u);
    }
    return (ggml_fp16_t)(sign | ((uint32_t)exp << 10) | (r >> 13));
}

const char *lfm3_simd_info(void) {
#if defined(LFM3_HAVE_AVX) && defined(LFM3_HAVE_SSE41)
    return "AVX1 (256-bit float) + SSSE3/SSE4.1 (128-bit int8 MAC, branchless K-unpack) + FP16-LUT";
#elif defined(LFM3_HAVE_SSE41)
    return "SSE4.1/SSSE3 (128-bit int8 MAC, branchless K-unpack) + FP16-LUT [x86-64-v2 portable]";
#elif defined(LFM3_HAVE_SSSE3)
    return "SSSE3 (128-bit int8 MAC) + FP16-LUT";
#elif defined(__aarch64__) || defined(__ARM_NEON)
    return "Portable Scalar C11 + FP16-LUT (ARM64 fallback)";
#else
    return "Portable Scalar C11 + FP16-LUT";
#endif
}

static inline void get_scale_min_k4(int j, const uint8_t * restrict q, uint8_t * restrict d, uint8_t * restrict m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4));
    }
}

/* Branchless 32-bit unpack of all 8 Q4_K scales (out[0..7]) and 8 mins (out[8..15]) */
static inline void unpack_q4k_scales_mins(const uint8_t scales[12], uint8_t out[16]) {
    uint32_t utmp[4];
    memcpy(utmp, scales, 12);
    const uint32_t kmask1 = 0x3f3f3f3fu;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    const uint32_t kmask3 = 0x03030303u;
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
    memcpy(out, utmp, 16);
}

#ifdef LFM3_HAVE_SSSE3
static inline int32_t hsum_i32_sse(__m128i v) {
    __m128i hi = _mm_unpackhi_epi64(v, v);
    v = _mm_add_epi32(v, hi);
    __m128i sh = _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 1, 1, 1));
    v = _mm_add_epi32(v, sh);
    return _mm_cvtsi128_si32(v);
}

static inline int32_t hsum_i16_8(__m128i v) {
    __m128i p32 = _mm_madd_epi16(v, _mm_set1_epi16(1));
    return hsum_i32_sse(p32);
}
#endif

/* ==================== Runtime Activation Quantization (AVX1 + SSE4.1) ==================== */

void lfm3_quantize_row_q8_K(const float * restrict x, block_q8_K * restrict y, int k) {
    const int nb = k / QK_K;
#if defined(LFM3_HAVE_AVX) && defined(LFM3_HAVE_SSE41)
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m128i ones_u8  = _mm_set1_epi8(1);
    for (int i = 0; i < nb; i++) {
        const float *xb = x + i * QK_K;
        __m256 vmax = _mm256_setzero_ps();
        for (int j = 0; j < QK_K; j += 8) {
            __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + j));
            vmax = _mm256_max_ps(vmax, v);
        }
        __m128 lo = _mm256_castps256_ps128(vmax);
        __m128 hi = _mm256_extractf128_ps(vmax, 1);
        __m128 m4 = _mm_max_ps(lo, hi);
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float amax = _mm_cvtss_f32(m4);

        if (amax == 0.0f) {
            y[i].d = 0.0f;
            memset(y[i].qs, 0, sizeof(y[i].qs));
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = 127.0f / amax;
        const __m128 vis = _mm_set1_ps(iscale);
        for (int j = 0; j < QK_K; j += 16) {
            __m128i q0 = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb + j +  0), vis));
            __m128i q1 = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb + j +  4), vis));
            __m128i q2 = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb + j +  8), vis));
            __m128i q3 = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb + j + 12), vis));
            __m128i p01 = _mm_packs_epi32(q0, q1);
            __m128i p23 = _mm_packs_epi32(q2, q3);
            __m128i p8  = _mm_packs_epi16(p01, p23);
            _mm_storeu_si128((__m128i *)(y[i].qs + j), p8);
            __m128i s16 = _mm_maddubs_epi16(ones_u8, p8);
            y[i].bsums[j >> 4] = (int16_t)hsum_i16_8(s16);
        }
        y[i].d = amax / 127.0f;
    }
#else
    for (int i = 0; i < nb; i++) {
        const float *xb = x + i * QK_K;
        float amax = 0.0f;
        for (int j = 0; j < QK_K; j++) {
            float ax = fabsf(xb[j]);
            if (ax > amax) amax = ax;
        }
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            memset(y[i].qs, 0, sizeof(y[i].qs));
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = 127.0f / amax;
        for (int j = 0; j < QK_K; j++) {
            int v = (int)lrintf(iscale * xb[j]);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            y[i].qs[j] = (int8_t)v;
        }
        for (int j = 0; j < QK_K / 16; j++) {
            int sum = 0;
            const int8_t *q = y[i].qs + j * 16;
            for (int l = 0; l < 16; l++) sum += q[l];
            y[i].bsums[j] = (int16_t)sum;
        }
        y[i].d = amax / 127.0f;
    }
#endif
}

void lfm3_quantize_row_q8_0(const float * restrict x, block_q8_0_fast * restrict y, int k) {
    const int nb = k / QK8_0;
#if defined(LFM3_HAVE_AVX) && defined(LFM3_HAVE_SSE41)
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m128i ones_u8  = _mm_set1_epi8(1);
    for (int i = 0; i < nb; i++) {
        const float *xb = x + i * QK8_0;
        __m256 v0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb +  0));
        __m256 v1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb +  8));
        __m256 v2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + 16));
        __m256 v3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + 24));
        __m256 vmax = _mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float amax = _mm_cvtss_f32(m4);

        if (amax == 0.0f) {
            y[i].d = 0.0f;
            y[i].sum_qs = 0;
            memset(y[i].qs, 0, sizeof(y[i].qs));
            continue;
        }
        const float id = 127.0f / amax;
        const __m128 vid = _mm_set1_ps(id);
        __m128i p8_0 = _mm_packs_epi16(
            _mm_packs_epi32(_mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb +  0), vid)),
                            _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb +  4), vid))),
            _mm_packs_epi32(_mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb +  8), vid)),
                            _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb + 12), vid))));
        __m128i p8_1 = _mm_packs_epi16(
            _mm_packs_epi32(_mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb + 16), vid)),
                            _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb + 20), vid))),
            _mm_packs_epi32(_mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb + 24), vid)),
                            _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb + 28), vid))));
        _mm_storeu_si128((__m128i *)(y[i].qs),      p8_0);
        _mm_storeu_si128((__m128i *)(y[i].qs + 16), p8_1);
        __m128i s16 = _mm_add_epi16(_mm_maddubs_epi16(ones_u8, p8_0), _mm_maddubs_epi16(ones_u8, p8_1));
        y[i].sum_qs = hsum_i16_8(s16);
        y[i].d = amax / 127.0f;
    }
#else
    for (int i = 0; i < nb; i++) {
        const float *xb = x + i * QK8_0;
        float amax = 0.0f;
        for (int j = 0; j < QK8_0; j++) {
            float ax = fabsf(xb[j]);
            if (ax > amax) amax = ax;
        }
        const float d  = amax / 127.0f;
        const float id = d ? 127.0f / amax : 0.0f;
        y[i].d = d;
        int32_t s = 0;
        for (int j = 0; j < QK8_0; j++) {
            int v = (int)lrintf(xb[j] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            y[i].qs[j] = (int8_t)v;
            s += v;
        }
        y[i].sum_qs = s;
    }
#endif
}

/* Quantize float vector to compact block_q8_0 (34 bytes per 32 floats) for Q8_0 KV cache */
void lfm3_quantize_q8_0_kv(const float * restrict x, block_q8_0 * restrict y, int k) {
    const int nb = k / QK8_0;
#if defined(LFM3_HAVE_AVX) && defined(LFM3_HAVE_SSE41)
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < nb; i++) {
        const float *xb = x + i * QK8_0;
        __m256 v0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb +  0));
        __m256 v1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb +  8));
        __m256 v2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + 16));
        __m256 v3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + 24));
        __m256 vmax = _mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float amax = _mm_cvtss_f32(m4);

        if (amax == 0.0f) {
            y[i].d = 0;
            memset(y[i].qs, 0, sizeof(y[i].qs));
            continue;
        }
        const float d  = amax / 127.0f;
        const float id = 127.0f / amax;
        const __m128 vid = _mm_set1_ps(id);
        const __m128i vmin = _mm_set1_epi8(-127);
        __m128i p8_0 = _mm_packs_epi16(
            _mm_packs_epi32(_mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb +  0), vid)),
                            _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb +  4), vid))),
            _mm_packs_epi32(_mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb +  8), vid)),
                            _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb + 12), vid))));
        __m128i p8_1 = _mm_packs_epi16(
            _mm_packs_epi32(_mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb + 16), vid)),
                            _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb + 20), vid))),
            _mm_packs_epi32(_mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb + 24), vid)),
                            _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb + 28), vid))));
        /* Clamp -128 -> -127 so _mm_sign_epi8 never overflows */
        p8_0 = _mm_max_epi8(p8_0, vmin);
        p8_1 = _mm_max_epi8(p8_1, vmin);
        _mm_storeu_si128((__m128i *)(y[i].qs),      p8_0);
        _mm_storeu_si128((__m128i *)(y[i].qs + 16), p8_1);
        y[i].d = lfm3_fp32_to_fp16(d);
    }
#else
    for (int i = 0; i < nb; i++) {
        const float *xb = x + i * QK8_0;
        float amax = 0.0f;
        for (int j = 0; j < QK8_0; j++) {
            float ax = fabsf(xb[j]);
            if (ax > amax) amax = ax;
        }
        const float d  = amax / 127.0f;
        const float id = d ? 127.0f / amax : 0.0f;
        y[i].d = lfm3_fp32_to_fp16(d);
        for (int j = 0; j < QK8_0; j++) {
            int v = (int)lrintf(xb[j] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            y[i].qs[j] = (int8_t)v;
        }
    }
#endif
}

/* Signed int8 x int8 dot product for Q8_0 KV attention (zero int16 overflow!) */
float lfm3_vec_dot_q8_0_q8_0(int n, const block_q8_0 * restrict a, const block_q8_0 * restrict b) {
    const int nb = n / QK8_0;
    float sumf = 0.0f;
#ifdef LFM3_HAVE_SSSE3
    const __m128i ones16 = _mm_set1_epi16(1);
    for (int i = 0; i < nb; i++) {
        __m128i a0 = _mm_loadu_si128((const __m128i *)a[i].qs);
        __m128i b0 = _mm_loadu_si128((const __m128i *)b[i].qs);
        __m128i a1 = _mm_loadu_si128((const __m128i *)(a[i].qs + 16));
        __m128i b1 = _mm_loadu_si128((const __m128i *)(b[i].qs + 16));

        __m128i p0 = _mm_maddubs_epi16(_mm_abs_epi8(a0), _mm_sign_epi8(b0, a0));
        __m128i p1 = _mm_maddubs_epi16(_mm_abs_epi8(a1), _mm_sign_epi8(b1, a1));
        __m128i s32 = _mm_add_epi32(_mm_madd_epi16(p0, ones16), _mm_madd_epi16(p1, ones16));
        sumf += (float)hsum_i32_sse(s32) * lfm3_fp16_to_fp32(a[i].d) * lfm3_fp16_to_fp32(b[i].d);
    }
#else
    for (int i = 0; i < nb; i++) {
        int32_t s = 0;
        for (int j = 0; j < QK8_0; j++) s += (int32_t)a[i].qs[j] * (int32_t)b[i].qs[j];
        sumf += (float)s * lfm3_fp16_to_fp32(a[i].d) * lfm3_fp16_to_fp32(b[i].d);
    }
#endif
    return sumf;
}

/* Fused Q8_0 dequant + weighted AXPY: out[j] += w * dequant(v[j]) */
void lfm3_vec_axpy_q8_0(int n, float w, const block_q8_0 * restrict v, float * restrict out) {
    const int nb = n / QK8_0;
#if defined(LFM3_HAVE_SSE41)
    for (int i = 0; i < nb; i++) {
        float s = w * lfm3_fp16_to_fp32(v[i].d);
        __m128 vs = _mm_set1_ps(s);
        const int8_t *qs = v[i].qs;
        float *dst = out + i * QK8_0;
        for (int j = 0; j < QK8_0; j += 16) {
            __m128i q16 = _mm_loadu_si128((const __m128i *)(qs + j));
            __m128 f0 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(q16));
            __m128 f1 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q16, 4)));
            __m128 f2 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q16, 8)));
            __m128 f3 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q16, 12)));
            _mm_storeu_ps(dst + j +  0, _mm_add_ps(_mm_loadu_ps(dst + j +  0), _mm_mul_ps(f0, vs)));
            _mm_storeu_ps(dst + j +  4, _mm_add_ps(_mm_loadu_ps(dst + j +  4), _mm_mul_ps(f1, vs)));
            _mm_storeu_ps(dst + j +  8, _mm_add_ps(_mm_loadu_ps(dst + j +  8), _mm_mul_ps(f2, vs)));
            _mm_storeu_ps(dst + j + 12, _mm_add_ps(_mm_loadu_ps(dst + j + 12), _mm_mul_ps(f3, vs)));
        }
    }
#else
    for (int i = 0; i < nb; i++) {
        float s = w * lfm3_fp16_to_fp32(v[i].d);
        float *dst = out + i * QK8_0;
        for (int j = 0; j < QK8_0; j++) dst[j] += s * (float)v[i].qs[j];
    }
#endif
}

/* ==================== Row Dequantization (Embeddings & Tests) ==================== */

void lfm3_dequantize_row(ggml_type_t type, const void *src, float *dst, int k) {
    if (type == GGML_TYPE_F32) {
        memcpy(dst, src, (size_t)k * sizeof(float));
        return;
    }
    if (type == GGML_TYPE_F16) {
        const ggml_fp16_t *s = (const ggml_fp16_t *)src;
        for (int i = 0; i < k; i++) dst[i] = lfm3_fp16_to_fp32(s[i]);
        return;
    }
    if (type == GGML_TYPE_Q4_0) {
        const block_q4_0 *b = (const block_q4_0 *)src;
        const int nb = k / QK4_0;
        for (int i = 0; i < nb; i++) {
            const float d = lfm3_fp16_to_fp32(b[i].d);
            float *out = dst + i * QK4_0;
            for (int j = 0; j < 16; j++) {
                uint8_t v = b[i].qs[j];
                out[j]      = ((int)(v & 0x0F) - 8) * d;
                out[j + 16] = ((int)(v >> 4)   - 8) * d;
            }
        }
        return;
    }
    if (type == GGML_TYPE_Q4_K) {
        const block_q4_K *b = (const block_q4_K *)src;
        const int nb = k / QK_K;
        for (int i = 0; i < nb; i++) {
            const float d    = lfm3_fp16_to_fp32(b[i].d);
            const float dmin = lfm3_fp16_to_fp32(b[i].dmin);
            const uint8_t *q = b[i].qs;
            float *out = dst + i * QK_K;
            int is = 0;
            for (int j = 0; j < QK_K; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4(is + 0, b[i].scales, &sc, &m);
                const float d1 = d * sc, m1 = dmin * m;
                get_scale_min_k4(is + 1, b[i].scales, &sc, &m);
                const float d2 = d * sc, m2 = dmin * m;
                for (int l = 0; l < 32; l++) out[l]      = d1 * (q[l] & 0x0F) - m1;
                for (int l = 0; l < 32; l++) out[l + 32] = d2 * (q[l] >> 4)   - m2;
                q   += 32;
                out += 64;
                is  += 2;
            }
        }
        return;
    }
    if (type == GGML_TYPE_Q6_K) {
        const block_q6_K *b = (const block_q6_K *)src;
        const int nb = k / QK_K;
        for (int i = 0; i < nb; i++) {
            const float d = lfm3_fp16_to_fp32(b[i].d);
            const uint8_t *ql = b[i].ql;
            const uint8_t *qh = b[i].qh;
            const int8_t  *sc = b[i].scales;
            float *out = dst + i * QK_K;
            for (int n = 0; n < QK_K; n += 128) {
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int8_t q3 = (int8_t)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int8_t q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                    out[l +  0] = d * sc[is + 0] * q1;
                    out[l + 32] = d * sc[is + 2] * q2;
                    out[l + 64] = d * sc[is + 4] * q3;
                    out[l + 96] = d * sc[is + 6] * q4;
                }
                out += 128; ql += 64; qh += 32; sc += 8;
            }
        }
        return;
    }
    memset(dst, 0, (size_t)k * sizeof(float));
}

/* ==================== Q4_K x Q8_K (Branchless Unpack + Vectorized Mins) ==================== */

float lfm3_vec_dot_q4_K_q8_K(int n, const void * restrict vx, const void * restrict vy) {
    const block_q4_K * restrict x = (const block_q4_K *)vx;
    const block_q8_K * restrict y = (const block_q8_K *)vy;
    const int nb = n / QK_K;
    float sumf = 0.0f;

#if defined(LFM3_HAVE_SSSE3) && defined(LFM3_HAVE_SSE41)
    const __m128i low_mask = _mm_set1_epi8(0x0F);

    for (int i = 0; i < nb; i++) {
        const float yd   = y[i].d;
        const float d    = yd * lfm3_fp16_to_fp32(x[i].d);
        const float dmin = yd * lfm3_fp16_to_fp32(x[i].dmin);

        uint8_t scm[16];
        unpack_q4k_scales_mins(x[i].scales, scm);
        const uint8_t *sc = scm;
        const uint8_t *m  = scm + 8;

        /* Vectorized min dot: m[0..7] . (bsums[2j] + bsums[2j+1]) */
        __m128i bs0 = _mm_loadu_si128((const __m128i *)(y[i].bsums));
        __m128i bs1 = _mm_loadu_si128((const __m128i *)(y[i].bsums + 8));
        __m128i bpair = _mm_hadd_epi16(bs0, bs1);
        __m128i vm16  = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)m));
        int32_t sum_mins = hsum_i32_sse(_mm_madd_epi16(vm16, bpair));

        const uint8_t *q4 = x[i].qs;
        const int8_t  *q8 = y[i].qs;
        __m128i acc32 = _mm_setzero_si128();

        for (int g = 0; g < 4; g++) {
            __m128i b0 = _mm_loadu_si128((const __m128i *)(q4));
            __m128i b1 = _mm_loadu_si128((const __m128i *)(q4 + 16));

            __m128i p0 = _mm_maddubs_epi16(_mm_and_si128(b0, low_mask), _mm_loadu_si128((const __m128i *)(q8)));
            __m128i p1 = _mm_maddubs_epi16(_mm_and_si128(b1, low_mask), _mm_loadu_si128((const __m128i *)(q8 + 16)));
            acc32 = _mm_add_epi32(acc32, _mm_madd_epi16(_mm_add_epi16(p0, p1), _mm_set1_epi16((int16_t)sc[2 * g])));

            __m128i p2 = _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(b0, 4), low_mask), _mm_loadu_si128((const __m128i *)(q8 + 32)));
            __m128i p3 = _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(b1, 4), low_mask), _mm_loadu_si128((const __m128i *)(q8 + 48)));
            acc32 = _mm_add_epi32(acc32, _mm_madd_epi16(_mm_add_epi16(p2, p3), _mm_set1_epi16((int16_t)sc[2 * g + 1])));

            q4 += 32;
            q8 += 64;
        }
        sumf += d * (float)hsum_i32_sse(acc32) - dmin * (float)sum_mins;
    }
#else
    for (int i = 0; i < nb; i++) {
        const float d = y[i].d * lfm3_fp16_to_fp32(x[i].d);
        const float dmin = y[i].d * lfm3_fp16_to_fp32(x[i].dmin);
        uint8_t scm[16];
        unpack_q4k_scales_mins(x[i].scales, scm);
        int32_t sum_mins = 0;
        for (int j = 0; j < 8; j++) sum_mins += (int32_t)scm[8 + j] * (y[i].bsums[2*j] + y[i].bsums[2*j+1]);
        int32_t sumi = 0;
        const uint8_t *q4 = x[i].qs;
        const int8_t  *q8 = y[i].qs;
        for (int g = 0; g < 4; g++) {
            int32_t s0 = 0, s1 = 0;
            for (int l = 0; l < 32; l++) {
                s0 += (int32_t)(q4[l] & 0x0F) * (int32_t)q8[l];
                s1 += (int32_t)(q4[l] >> 4)   * (int32_t)q8[l + 32];
            }
            sumi += scm[2 * g] * s0 + scm[2 * g + 1] * s1;
            q4 += 32; q8 += 64;
        }
        sumf += d * (float)sumi - dmin * (float)sum_mins;
    }
#endif
    return sumf;
}

void lfm3_vec_dot_q4_K_q8_K_2row(int n, const void * restrict w0, const void * restrict w1,
                                 const void * restrict act, float *out0, float *out1) {
#if defined(LFM3_HAVE_SSSE3) && defined(LFM3_HAVE_SSE41)
    const block_q4_K * restrict x0 = (const block_q4_K *)w0;
    const block_q4_K * restrict x1 = (const block_q4_K *)w1;
    const block_q8_K * restrict y  = (const block_q8_K *)act;
    const int nb = n / QK_K;
    const __m128i low_mask = _mm_set1_epi8(0x0F);
    float sumf0 = 0.0f, sumf1 = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float yd  = y[i].d;
        const float d0  = yd * lfm3_fp16_to_fp32(x0[i].d);
        const float dm0 = yd * lfm3_fp16_to_fp32(x0[i].dmin);
        const float d1  = yd * lfm3_fp16_to_fp32(x1[i].d);
        const float dm1 = yd * lfm3_fp16_to_fp32(x1[i].dmin);

        uint8_t scm0[16], scm1[16];
        unpack_q4k_scales_mins(x0[i].scales, scm0);
        unpack_q4k_scales_mins(x1[i].scales, scm1);

        __m128i bpair = _mm_hadd_epi16(
            _mm_loadu_si128((const __m128i *)(y[i].bsums)),
            _mm_loadu_si128((const __m128i *)(y[i].bsums + 8)));
        int32_t sm0 = hsum_i32_sse(_mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(scm0 + 8))), bpair));
        int32_t sm1 = hsum_i32_sse(_mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(scm1 + 8))), bpair));

        const uint8_t *q4_0 = x0[i].qs;
        const uint8_t *q4_1 = x1[i].qs;
        const int8_t  *q8   = y[i].qs;
        __m128i acc0 = _mm_setzero_si128();
        __m128i acc1 = _mm_setzero_si128();

        for (int g = 0; g < 4; g++) {
            __m128i y0 = _mm_loadu_si128((const __m128i *)(q8));
            __m128i y1 = _mm_loadu_si128((const __m128i *)(q8 + 16));
            __m128i y2 = _mm_loadu_si128((const __m128i *)(q8 + 32));
            __m128i y3 = _mm_loadu_si128((const __m128i *)(q8 + 48));

            __m128i a0 = _mm_loadu_si128((const __m128i *)(q4_0));
            __m128i a1 = _mm_loadu_si128((const __m128i *)(q4_0 + 16));
            __m128i alo = _mm_add_epi16(_mm_maddubs_epi16(_mm_and_si128(a0, low_mask), y0),
                                        _mm_maddubs_epi16(_mm_and_si128(a1, low_mask), y1));
            __m128i ahi = _mm_add_epi16(_mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(a0, 4), low_mask), y2),
                                        _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(a1, 4), low_mask), y3));
            acc0 = _mm_add_epi32(acc0, _mm_madd_epi16(alo, _mm_set1_epi16((int16_t)scm0[2 * g])));
            acc0 = _mm_add_epi32(acc0, _mm_madd_epi16(ahi, _mm_set1_epi16((int16_t)scm0[2 * g + 1])));

            __m128i b0 = _mm_loadu_si128((const __m128i *)(q4_1));
            __m128i b1 = _mm_loadu_si128((const __m128i *)(q4_1 + 16));
            __m128i blo = _mm_add_epi16(_mm_maddubs_epi16(_mm_and_si128(b0, low_mask), y0),
                                        _mm_maddubs_epi16(_mm_and_si128(b1, low_mask), y1));
            __m128i bhi = _mm_add_epi16(_mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(b0, 4), low_mask), y2),
                                        _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(b1, 4), low_mask), y3));
            acc1 = _mm_add_epi32(acc1, _mm_madd_epi16(blo, _mm_set1_epi16((int16_t)scm1[2 * g])));
            acc1 = _mm_add_epi32(acc1, _mm_madd_epi16(bhi, _mm_set1_epi16((int16_t)scm1[2 * g + 1])));

            q4_0 += 32; q4_1 += 32; q8 += 64;
        }
        sumf0 += d0 * (float)hsum_i32_sse(acc0) - dm0 * (float)sm0;
        sumf1 += d1 * (float)hsum_i32_sse(acc1) - dm1 * (float)sm1;
    }
    *out0 = sumf0;
    *out1 = sumf1;
#else
    *out0 = lfm3_vec_dot_q4_K_q8_K(n, w0, act);
    *out1 = lfm3_vec_dot_q4_K_q8_K(n, w1, act);
#endif
}

/* ==================== Q6_K x Q8_K (Single Horizontal Reduction per 256 Block!) ==================== */

float lfm3_vec_dot_q6_K_q8_K(int n, const void * restrict vx, const void * restrict vy) {
    const block_q6_K * restrict x = (const block_q6_K *)vx;
    const block_q8_K * restrict y = (const block_q8_K *)vy;
    const int nb = n / QK_K;
    float sumf = 0.0f;

#if defined(LFM3_HAVE_SSSE3) && defined(LFM3_HAVE_SSE41)
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i m2 = _mm_set1_epi8(0x03);

    for (int i = 0; i < nb; i++) {
        const float d = y[i].d * lfm3_fp16_to_fp32(x[i].d);
        const uint8_t *ql = x[i].ql;
        const uint8_t *qh = x[i].qh;
        const int8_t  *sc = x[i].scales;
        const int8_t  *q8 = y[i].qs;

        /* Vectorized bias correction: -32 * sum(sc[0..15] * bsums[0..15]) */
        __m128i vsc_all = _mm_loadu_si128((const __m128i *)sc);
        __m128i bc0 = _mm_madd_epi16(_mm_cvtepi8_epi16(vsc_all),
                                     _mm_loadu_si128((const __m128i *)(y[i].bsums)));
        __m128i bc1 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_srli_si128(vsc_all, 8)),
                                     _mm_loadu_si128((const __m128i *)(y[i].bsums + 8)));
        __m128i acc32 = _mm_sub_epi32(_mm_setzero_si128(), _mm_slli_epi32(_mm_add_epi32(bc0, bc1), 5));

        for (int half = 0; half < 2; half++) {
            for (int is = 0; is < 2; is++) {
                int l = is * 16;
                __m128i ql_a = _mm_loadu_si128((const __m128i *)(ql + l));
                __m128i ql_b = _mm_loadu_si128((const __m128i *)(ql + l + 32));
                __m128i qh_v = _mm_loadu_si128((const __m128i *)(qh + l));

                __m128i u1 = _mm_or_si128(_mm_and_si128(ql_a, m4),
                                          _mm_slli_epi16(_mm_and_si128(qh_v, m2), 4));
                __m128i u2 = _mm_or_si128(_mm_and_si128(ql_b, m4),
                                          _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_v, 2), m2), 4));
                __m128i u3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql_a, 4), m4),
                                          _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_v, 4), m2), 4));
                __m128i u4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql_b, 4), m4),
                                          _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_v, 6), m2), 4));

                __m128i p1 = _mm_maddubs_epi16(u1, _mm_loadu_si128((const __m128i *)(q8 + l +  0)));
                __m128i p2 = _mm_maddubs_epi16(u2, _mm_loadu_si128((const __m128i *)(q8 + l + 32)));
                __m128i p3 = _mm_maddubs_epi16(u3, _mm_loadu_si128((const __m128i *)(q8 + l + 64)));
                __m128i p4 = _mm_maddubs_epi16(u4, _mm_loadu_si128((const __m128i *)(q8 + l + 96)));

                acc32 = _mm_add_epi32(acc32, _mm_madd_epi16(p1, _mm_set1_epi16((int16_t)sc[is + 0])));
                acc32 = _mm_add_epi32(acc32, _mm_madd_epi16(p2, _mm_set1_epi16((int16_t)sc[is + 2])));
                acc32 = _mm_add_epi32(acc32, _mm_madd_epi16(p3, _mm_set1_epi16((int16_t)sc[is + 4])));
                acc32 = _mm_add_epi32(acc32, _mm_madd_epi16(p4, _mm_set1_epi16((int16_t)sc[is + 6])));
            }
            ql += 64; qh += 32; sc += 8; q8 += 128;
        }
        sumf += d * (float)hsum_i32_sse(acc32);
    }
#else
    for (int i = 0; i < nb; i++) {
        const float d = y[i].d * lfm3_fp16_to_fp32(x[i].d);
        const uint8_t *ql = x[i].ql;
        const uint8_t *qh = x[i].qh;
        const int8_t  *sc = x[i].scales;
        const int8_t  *q8 = y[i].qs;
        int32_t sumi = 0;
        for (int half = 0; half < 2; half++) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int32_t q1 = (int32_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int32_t q2 = (int32_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int32_t q3 = (int32_t)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                int32_t q4 = (int32_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                sumi += sc[is + 0] * q1 * q8[l +  0] + sc[is + 2] * q2 * q8[l + 32]
                      + sc[is + 4] * q3 * q8[l + 64] + sc[is + 6] * q4 * q8[l + 96];
            }
            ql += 64; qh += 32; sc += 8; q8 += 128;
        }
        sumf += d * (float)sumi;
    }
#endif
    return sumf;
}

void lfm3_vec_dot_q6_K_q8_K_2row(int n, const void * restrict w0, const void * restrict w1,
                                 const void * restrict act, float *out0, float *out1) {
#if defined(LFM3_HAVE_SSSE3) && defined(LFM3_HAVE_SSE41)
    const block_q6_K * restrict x0 = (const block_q6_K *)w0;
    const block_q6_K * restrict x1 = (const block_q6_K *)w1;
    const block_q8_K * restrict y  = (const block_q8_K *)act;
    const int nb = n / QK_K;
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i m2 = _mm_set1_epi8(0x03);
    float sumf0 = 0.0f, sumf1 = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d0 = y[i].d * lfm3_fp16_to_fp32(x0[i].d);
        const float d1 = y[i].d * lfm3_fp16_to_fp32(x1[i].d);

        __m128i bslo = _mm_loadu_si128((const __m128i *)(y[i].bsums));
        __m128i bshi = _mm_loadu_si128((const __m128i *)(y[i].bsums + 8));

        __m128i vsc0 = _mm_loadu_si128((const __m128i *)x0[i].scales);
        __m128i bc0  = _mm_add_epi32(_mm_madd_epi16(_mm_cvtepi8_epi16(vsc0), bslo),
                                     _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_srli_si128(vsc0, 8)), bshi));
        __m128i acc0 = _mm_sub_epi32(_mm_setzero_si128(), _mm_slli_epi32(bc0, 5));

        __m128i vsc1 = _mm_loadu_si128((const __m128i *)x1[i].scales);
        __m128i bc1  = _mm_add_epi32(_mm_madd_epi16(_mm_cvtepi8_epi16(vsc1), bslo),
                                     _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_srli_si128(vsc1, 8)), bshi));
        __m128i acc1 = _mm_sub_epi32(_mm_setzero_si128(), _mm_slli_epi32(bc1, 5));

        const uint8_t *ql0 = x0[i].ql, *qh0 = x0[i].qh;
        const int8_t  *sc0 = x0[i].scales;
        const uint8_t *ql1 = x1[i].ql, *qh1 = x1[i].qh;
        const int8_t  *sc1 = x1[i].scales;
        const int8_t  *q8  = y[i].qs;

        for (int half = 0; half < 2; half++) {
            for (int is = 0; is < 2; is++) {
                int l = is * 16;
                __m128i y1 = _mm_loadu_si128((const __m128i *)(q8 + l +  0));
                __m128i y2 = _mm_loadu_si128((const __m128i *)(q8 + l + 32));
                __m128i y3 = _mm_loadu_si128((const __m128i *)(q8 + l + 64));
                __m128i y4 = _mm_loadu_si128((const __m128i *)(q8 + l + 96));

                /* Row 0 */
                {
                    __m128i a = _mm_loadu_si128((const __m128i *)(ql0 + l));
                    __m128i b = _mm_loadu_si128((const __m128i *)(ql0 + l + 32));
                    __m128i h = _mm_loadu_si128((const __m128i *)(qh0 + l));
                    acc0 = _mm_add_epi32(acc0, _mm_madd_epi16(_mm_maddubs_epi16(_mm_or_si128(_mm_and_si128(a, m4), _mm_slli_epi16(_mm_and_si128(h, m2), 4)), y1), _mm_set1_epi16((int16_t)sc0[is + 0])));
                    acc0 = _mm_add_epi32(acc0, _mm_madd_epi16(_mm_maddubs_epi16(_mm_or_si128(_mm_and_si128(b, m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 2), m2), 4)), y2), _mm_set1_epi16((int16_t)sc0[is + 2])));
                    acc0 = _mm_add_epi32(acc0, _mm_madd_epi16(_mm_maddubs_epi16(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(a, 4), m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 4), m2), 4)), y3), _mm_set1_epi16((int16_t)sc0[is + 4])));
                    acc0 = _mm_add_epi32(acc0, _mm_madd_epi16(_mm_maddubs_epi16(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(b, 4), m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 6), m2), 4)), y4), _mm_set1_epi16((int16_t)sc0[is + 6])));
                }
                /* Row 1 */
                {
                    __m128i a = _mm_loadu_si128((const __m128i *)(ql1 + l));
                    __m128i b = _mm_loadu_si128((const __m128i *)(ql1 + l + 32));
                    __m128i h = _mm_loadu_si128((const __m128i *)(qh1 + l));
                    acc1 = _mm_add_epi32(acc1, _mm_madd_epi16(_mm_maddubs_epi16(_mm_or_si128(_mm_and_si128(a, m4), _mm_slli_epi16(_mm_and_si128(h, m2), 4)), y1), _mm_set1_epi16((int16_t)sc1[is + 0])));
                    acc1 = _mm_add_epi32(acc1, _mm_madd_epi16(_mm_maddubs_epi16(_mm_or_si128(_mm_and_si128(b, m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 2), m2), 4)), y2), _mm_set1_epi16((int16_t)sc1[is + 2])));
                    acc1 = _mm_add_epi32(acc1, _mm_madd_epi16(_mm_maddubs_epi16(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(a, 4), m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 4), m2), 4)), y3), _mm_set1_epi16((int16_t)sc1[is + 4])));
                    acc1 = _mm_add_epi32(acc1, _mm_madd_epi16(_mm_maddubs_epi16(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(b, 4), m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 6), m2), 4)), y4), _mm_set1_epi16((int16_t)sc1[is + 6])));
                }
            }
            ql0 += 64; qh0 += 32; sc0 += 8;
            ql1 += 64; qh1 += 32; sc1 += 8;
            q8  += 128;
        }
        sumf0 += d0 * (float)hsum_i32_sse(acc0);
        sumf1 += d1 * (float)hsum_i32_sse(acc1);
    }
    *out0 = sumf0;
    *out1 = sumf1;
#else
    *out0 = lfm3_vec_dot_q6_K_q8_K(n, w0, act);
    *out1 = lfm3_vec_dot_q6_K_q8_K(n, w1, act);
#endif
}

/* ==================== Q4_0 x Q8_0_fast (Zero _mm_sign_epi8! 6 SIMD ops/block!) ==================== */

float lfm3_vec_dot_q4_0_q8_0(int n, const void * restrict vx, const void * restrict vy) {
    const block_q4_0      * restrict x = (const block_q4_0 *)vx;
    const block_q8_0_fast * restrict y = (const block_q8_0_fast *)vy;
    const int nb = n / QK4_0;
    float sumf = 0.0f;

#ifdef LFM3_HAVE_SSSE3
    const __m128i m4     = _mm_set1_epi8(0x0F);
    const __m128i ones16 = _mm_set1_epi16(1);

    for (int i = 0; i < nb; i++) {
        __m128i qx = _mm_loadu_si128((const __m128i *)x[i].qs);
        __m128i lo = _mm_and_si128(qx, m4);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(qx, 4), m4);
        __m128i p  = _mm_add_epi16(
            _mm_maddubs_epi16(lo, _mm_loadu_si128((const __m128i *)y[i].qs)),
            _mm_maddubs_epi16(hi, _mm_loadu_si128((const __m128i *)(y[i].qs + 16))));
        int32_t s32 = hsum_i32_sse(_mm_madd_epi16(p, ones16)) - (y[i].sum_qs * 8);
        sumf += (float)s32 * lfm3_fp16_to_fp32(x[i].d) * y[i].d;
    }
#else
    for (int i = 0; i < nb; i++) {
        int32_t sumi = 0;
        for (int j = 0; j < 16; j++) {
            sumi += (int32_t)(x[i].qs[j] & 0x0F) * y[i].qs[j]
                  + (int32_t)(x[i].qs[j] >> 4)   * y[i].qs[j + 16];
        }
        sumf += (float)(sumi - (y[i].sum_qs * 8)) * lfm3_fp16_to_fp32(x[i].d) * y[i].d;
    }
#endif
    return sumf;
}

void lfm3_vec_dot_q4_0_q8_0_2row(int n, const void * restrict w0, const void * restrict w1,
                                 const void * restrict act, float *out0, float *out1) {
#ifdef LFM3_HAVE_SSSE3
    const block_q4_0      * restrict x0 = (const block_q4_0 *)w0;
    const block_q4_0      * restrict x1 = (const block_q4_0 *)w1;
    const block_q8_0_fast * restrict y  = (const block_q8_0_fast *)act;
    const int nb = n / QK4_0;
    const __m128i m4     = _mm_set1_epi8(0x0F);
    const __m128i ones16 = _mm_set1_epi16(1);
    float sumf0 = 0.0f, sumf1 = 0.0f;

    for (int i = 0; i < nb; i++) {
        __m128i y0 = _mm_loadu_si128((const __m128i *)y[i].qs);
        __m128i y1 = _mm_loadu_si128((const __m128i *)(y[i].qs + 16));
        int32_t corr = y[i].sum_qs * 8;
        float yd = y[i].d;

        __m128i q0 = _mm_loadu_si128((const __m128i *)x0[i].qs);
        __m128i p0 = _mm_add_epi16(_mm_maddubs_epi16(_mm_and_si128(q0, m4), y0),
                                   _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(q0, 4), m4), y1));
        sumf0 += (float)(hsum_i32_sse(_mm_madd_epi16(p0, ones16)) - corr) * lfm3_fp16_to_fp32(x0[i].d) * yd;

        __m128i q1 = _mm_loadu_si128((const __m128i *)x1[i].qs);
        __m128i p1 = _mm_add_epi16(_mm_maddubs_epi16(_mm_and_si128(q1, m4), y0),
                                   _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(q1, 4), m4), y1));
        sumf1 += (float)(hsum_i32_sse(_mm_madd_epi16(p1, ones16)) - corr) * lfm3_fp16_to_fp32(x1[i].d) * yd;
    }
    *out0 = sumf0;
    *out1 = sumf1;
#else
    *out0 = lfm3_vec_dot_q4_0_q8_0(n, w0, act);
    *out1 = lfm3_vec_dot_q4_0_q8_0(n, w1, act);
#endif
}

/* ==================== Register-Tiled Batched Prefill Microkernels (Zero Stack Spills!) ==================== */

void lfm3_vec_dot_q4_K_q8_K_batch(int n, const void * restrict w, const block_q8_K * restrict acts,
                                  int act_stride_blocks, int B, float * restrict out) {
    const block_q4_K * restrict x = (const block_q4_K *)w;
    const int nb = n / QK_K;
    for (int b = 0; b < B; b++) out[b] = 0.0f;

#if defined(LFM3_HAVE_SSSE3) && defined(LFM3_HAVE_SSE41)
    const __m128i low_mask = _mm_set1_epi8(0x0F);

    for (int i = 0; i < nb; i++) {
        const float xd    = lfm3_fp16_to_fp32(x[i].d);
        const float xdmin = lfm3_fp16_to_fp32(x[i].dmin);
        uint8_t scm[16];
        unpack_q4k_scales_mins(x[i].scales, scm);
        __m128i vm16 = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(scm + 8)));

        /* Process B in 4-token tiles -> 4 XMM accumulators + 4 weight XMMs fit cleanly in 16 XMMs! */
        int b = 0;
        for (; b + 4 <= B; b += 4) {
            const block_q8_K *y0 = &acts[(b + 0) * act_stride_blocks + i];
            const block_q8_K *y1 = &acts[(b + 1) * act_stride_blocks + i];
            const block_q8_K *y2 = &acts[(b + 2) * act_stride_blocks + i];
            const block_q8_K *y3 = &acts[(b + 3) * act_stride_blocks + i];

            __m128i a0 = _mm_setzero_si128();
            __m128i a1 = _mm_setzero_si128();
            __m128i a2 = _mm_setzero_si128();
            __m128i a3 = _mm_setzero_si128();

            const uint8_t *q4 = x[i].qs;
            for (int g = 0; g < 4; g++) {
                __m128i w0 = _mm_loadu_si128((const __m128i *)(q4));
                __m128i w1 = _mm_loadu_si128((const __m128i *)(q4 + 16));
                __m128i lo0 = _mm_and_si128(w0, low_mask);
                __m128i lo1 = _mm_and_si128(w1, low_mask);
                __m128i hi0 = _mm_and_si128(_mm_srli_epi16(w0, 4), low_mask);
                __m128i hi1 = _mm_and_si128(_mm_srli_epi16(w1, 4), low_mask);
                __m128i sc_lo = _mm_set1_epi16((int16_t)scm[2 * g]);
                __m128i sc_hi = _mm_set1_epi16((int16_t)scm[2 * g + 1]);
                int off = g * 64;

                #define ACC_Q4K_TOK(acc, yp) do { \
                    const int8_t *q8 = (yp)->qs + off; \
                    __m128i plo = _mm_add_epi16(_mm_maddubs_epi16(lo0, _mm_loadu_si128((const __m128i *)(q8))), \
                                                _mm_maddubs_epi16(lo1, _mm_loadu_si128((const __m128i *)(q8 + 16)))); \
                    __m128i phi = _mm_add_epi16(_mm_maddubs_epi16(hi0, _mm_loadu_si128((const __m128i *)(q8 + 32))), \
                                                _mm_maddubs_epi16(hi1, _mm_loadu_si128((const __m128i *)(q8 + 48)))); \
                    acc = _mm_add_epi32(acc, _mm_madd_epi16(plo, sc_lo)); \
                    acc = _mm_add_epi32(acc, _mm_madd_epi16(phi, sc_hi)); \
                } while (0)

                ACC_Q4K_TOK(a0, y0);
                ACC_Q4K_TOK(a1, y1);
                ACC_Q4K_TOK(a2, y2);
                ACC_Q4K_TOK(a3, y3);
                #undef ACC_Q4K_TOK
                q4 += 32;
            }

            #define FINISH_Q4K_TOK(idx, acc, yp) do { \
                __m128i bp = _mm_hadd_epi16(_mm_loadu_si128((const __m128i *)(yp)->bsums), \
                                            _mm_loadu_si128((const __m128i *)((yp)->bsums + 8))); \
                int32_t sm = hsum_i32_sse(_mm_madd_epi16(vm16, bp)); \
                out[idx] += (yp)->d * (xd * (float)hsum_i32_sse(acc) - xdmin * (float)sm); \
            } while (0)

            FINISH_Q4K_TOK(b + 0, a0, y0);
            FINISH_Q4K_TOK(b + 1, a1, y1);
            FINISH_Q4K_TOK(b + 2, a2, y2);
            FINISH_Q4K_TOK(b + 3, a3, y3);
            #undef FINISH_Q4K_TOK
        }

        for (; b < B; b++) {
            const block_q8_K *y = &acts[b * act_stride_blocks + i];
            __m128i bp = _mm_hadd_epi16(_mm_loadu_si128((const __m128i *)y->bsums),
                                        _mm_loadu_si128((const __m128i *)(y->bsums + 8)));
            int32_t sm = hsum_i32_sse(_mm_madd_epi16(vm16, bp));
            __m128i acc = _mm_setzero_si128();
            const uint8_t *q4 = x[i].qs;
            const int8_t  *q8 = y->qs;
            for (int g = 0; g < 4; g++) {
                __m128i w0 = _mm_loadu_si128((const __m128i *)(q4));
                __m128i w1 = _mm_loadu_si128((const __m128i *)(q4 + 16));
                __m128i plo = _mm_add_epi16(_mm_maddubs_epi16(_mm_and_si128(w0, low_mask), _mm_loadu_si128((const __m128i *)(q8))),
                                            _mm_maddubs_epi16(_mm_and_si128(w1, low_mask), _mm_loadu_si128((const __m128i *)(q8 + 16))));
                __m128i phi = _mm_add_epi16(_mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(w0, 4), low_mask), _mm_loadu_si128((const __m128i *)(q8 + 32))),
                                            _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(w1, 4), low_mask), _mm_loadu_si128((const __m128i *)(q8 + 48))));
                acc = _mm_add_epi32(acc, _mm_madd_epi16(plo, _mm_set1_epi16((int16_t)scm[2 * g])));
                acc = _mm_add_epi32(acc, _mm_madd_epi16(phi, _mm_set1_epi16((int16_t)scm[2 * g + 1])));
                q4 += 32; q8 += 64;
            }
            out[b] += y->d * (xd * (float)hsum_i32_sse(acc) - xdmin * (float)sm);
        }
    }
#else
    (void)x; (void)nb;
    for (int b = 0; b < B; b++) {
        out[b] = lfm3_vec_dot_q4_K_q8_K(n, w, &acts[b * act_stride_blocks]);
    }
#endif
}

void lfm3_vec_dot_q6_K_q8_K_batch(int n, const void * restrict w, const block_q8_K * restrict acts,
                                  int act_stride_blocks, int B, float * restrict out) {
    const block_q6_K * restrict x = (const block_q6_K *)w;
    const int nb = n / QK_K;
    for (int b = 0; b < B; b++) out[b] = 0.0f;

#if defined(LFM3_HAVE_SSSE3) && defined(LFM3_HAVE_SSE41)
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i m2 = _mm_set1_epi8(0x03);

    for (int i = 0; i < nb; i++) {
        const float xd = lfm3_fp16_to_fp32(x[i].d);
        const int8_t *sc_all = x[i].scales;
        __m128i vsc_all = _mm_loadu_si128((const __m128i *)sc_all);
        __m128i vsc_lo  = _mm_cvtepi8_epi16(vsc_all);
        __m128i vsc_hi  = _mm_cvtepi8_epi16(_mm_srli_si128(vsc_all, 8));

        int b = 0;
        for (; b + 4 <= B; b += 4) {
            const block_q8_K *y0 = &acts[(b + 0) * act_stride_blocks + i];
            const block_q8_K *y1 = &acts[(b + 1) * act_stride_blocks + i];
            const block_q8_K *y2 = &acts[(b + 2) * act_stride_blocks + i];
            const block_q8_K *y3 = &acts[(b + 3) * act_stride_blocks + i];

            #define INIT_Q6K_ACC(yp) _mm_sub_epi32(_mm_setzero_si128(), _mm_slli_epi32(_mm_add_epi32( \
                _mm_madd_epi16(vsc_lo, _mm_loadu_si128((const __m128i *)(yp)->bsums)), \
                _mm_madd_epi16(vsc_hi, _mm_loadu_si128((const __m128i *)((yp)->bsums + 8)))), 5))

            __m128i a0 = INIT_Q6K_ACC(y0);
            __m128i a1 = INIT_Q6K_ACC(y1);
            __m128i a2 = INIT_Q6K_ACC(y2);
            __m128i a3 = INIT_Q6K_ACC(y3);
            #undef INIT_Q6K_ACC

            for (int half = 0; half < 2; half++) {
                const uint8_t *ql = x[i].ql + half * 64;
                const uint8_t *qh = x[i].qh + half * 32;
                const int8_t  *sc = sc_all + half * 8;
                int h_off = half * 128;

                for (int is = 0; is < 2; is++) {
                    int l = is * 16;
                    __m128i qa = _mm_loadu_si128((const __m128i *)(ql + l));
                    __m128i qb = _mm_loadu_si128((const __m128i *)(ql + l + 32));
                    __m128i qv = _mm_loadu_si128((const __m128i *)(qh + l));

                    __m128i u1 = _mm_or_si128(_mm_and_si128(qa, m4), _mm_slli_epi16(_mm_and_si128(qv, m2), 4));
                    __m128i u2 = _mm_or_si128(_mm_and_si128(qb, m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qv, 2), m2), 4));
                    __m128i u3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qa, 4), m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qv, 4), m2), 4));
                    __m128i u4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qb, 4), m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qv, 6), m2), 4));

                    __m128i s1 = _mm_set1_epi16((int16_t)sc[is + 0]);
                    __m128i s2 = _mm_set1_epi16((int16_t)sc[is + 2]);
                    __m128i s3 = _mm_set1_epi16((int16_t)sc[is + 4]);
                    __m128i s4 = _mm_set1_epi16((int16_t)sc[is + 6]);
                    int o = h_off + l;

                    #define ACC_Q6K_TOK(acc, yp) do { \
                        const int8_t *q8 = (yp)->qs + o; \
                        acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_maddubs_epi16(u1, _mm_loadu_si128((const __m128i *)(q8 +  0))), s1)); \
                        acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_maddubs_epi16(u2, _mm_loadu_si128((const __m128i *)(q8 + 32))), s2)); \
                        acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_maddubs_epi16(u3, _mm_loadu_si128((const __m128i *)(q8 + 64))), s3)); \
                        acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_maddubs_epi16(u4, _mm_loadu_si128((const __m128i *)(q8 + 96))), s4)); \
                    } while (0)

                    ACC_Q6K_TOK(a0, y0);
                    ACC_Q6K_TOK(a1, y1);
                    ACC_Q6K_TOK(a2, y2);
                    ACC_Q6K_TOK(a3, y3);
                    #undef ACC_Q6K_TOK
                }
            }
            out[b + 0] += xd * y0->d * (float)hsum_i32_sse(a0);
            out[b + 1] += xd * y1->d * (float)hsum_i32_sse(a1);
            out[b + 2] += xd * y2->d * (float)hsum_i32_sse(a2);
            out[b + 3] += xd * y3->d * (float)hsum_i32_sse(a3);
        }

        for (; b < B; b++) {
            out[b] += lfm3_vec_dot_q6_K_q8_K(QK_K, &x[i], &acts[b * act_stride_blocks + i]);
        }
    }
#else
    (void)x; (void)nb;
    for (int b = 0; b < B; b++) {
        out[b] = lfm3_vec_dot_q6_K_q8_K(n, w, &acts[b * act_stride_blocks]);
    }
#endif
}

void lfm3_vec_dot_q4_0_q8_0_batch(int n, const void * restrict w, const block_q8_0_fast * restrict acts,
                                  int act_stride_blocks, int B, float * restrict out) {
    const block_q4_0 * restrict x = (const block_q4_0 *)w;
    const int nb = n / QK4_0;
    for (int b = 0; b < B; b++) out[b] = 0.0f;

#ifdef LFM3_HAVE_SSSE3
    const __m128i m4     = _mm_set1_epi8(0x0F);
    const __m128i ones16 = _mm_set1_epi16(1);

    int b = 0;
    for (; b + 4 <= B; b += 4) {
        const block_q8_0_fast *y0 = &acts[(b + 0) * act_stride_blocks];
        const block_q8_0_fast *y1 = &acts[(b + 1) * act_stride_blocks];
        const block_q8_0_fast *y2 = &acts[(b + 2) * act_stride_blocks];
        const block_q8_0_fast *y3 = &acts[(b + 3) * act_stride_blocks];
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

        for (int i = 0; i < nb; i++) {
            float xd = lfm3_fp16_to_fp32(x[i].d);
            __m128i qx = _mm_loadu_si128((const __m128i *)x[i].qs);
            __m128i lo = _mm_and_si128(qx, m4);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(qx, 4), m4);

            #define Q40_TILE(acc, yp) do { \
                __m128i p = _mm_add_epi16( \
                    _mm_maddubs_epi16(lo, _mm_loadu_si128((const __m128i *)(yp)[i].qs)), \
                    _mm_maddubs_epi16(hi, _mm_loadu_si128((const __m128i *)((yp)[i].qs + 16)))); \
                int32_t sv = hsum_i32_sse(_mm_madd_epi16(p, ones16)) - ((yp)[i].sum_qs * 8); \
                acc += (float)sv * xd * (yp)[i].d; \
            } while (0)

            Q40_TILE(s0, y0);
            Q40_TILE(s1, y1);
            Q40_TILE(s2, y2);
            Q40_TILE(s3, y3);
            #undef Q40_TILE
        }
        out[b + 0] = s0;
        out[b + 1] = s1;
        out[b + 2] = s2;
        out[b + 3] = s3;
    }

    for (; b < B; b++) {
        out[b] = lfm3_vec_dot_q4_0_q8_0(n, w, &acts[b * act_stride_blocks]);
    }
#else
    (void)x; (void)nb;
    for (int b = 0; b < B; b++) {
        out[b] = lfm3_vec_dot_q4_0_q8_0(n, w, &acts[b * act_stride_blocks]);
    }
#endif
}

/* ==================== Float & FP16 Dot Products (AVX1 256-bit!) ==================== */

float lfm3_vec_dot_f32(int n, const float * restrict a, const float * restrict b) {
    int i = 0;
#ifdef LFM3_HAVE_AVX
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i)));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float sum = _mm_cvtss_f32(s);
#else
    float sum = 0.0f;
#endif
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

float lfm3_vec_dot_f16_f32(int n, const ggml_fp16_t * restrict a, const float * restrict b) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += lfm3_fp16_to_fp32(a[i + 0]) * b[i + 0];
        s1 += lfm3_fp16_to_fp32(a[i + 1]) * b[i + 1];
        s2 += lfm3_fp16_to_fp32(a[i + 2]) * b[i + 2];
        s3 += lfm3_fp16_to_fp32(a[i + 3]) * b[i + 3];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) sum += lfm3_fp16_to_fp32(a[i]) * b[i];
    return sum;
}
