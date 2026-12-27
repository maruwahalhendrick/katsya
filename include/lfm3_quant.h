#ifndef LFM3_QUANT_H
#define LFM3_QUANT_H

#include <stddef.h>
#include <stdint.h>
#include "lfm3_gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

#define QK4_0 32
#define QK8_0 32
#define QK_K  256
#define K_SCALE_SIZE 12

typedef uint16_t ggml_fp16_t;

#pragma pack(push, 1)
typedef struct {
    ggml_fp16_t d;
    uint8_t     qs[QK4_0 / 2];
} block_q4_0;

typedef struct {
    ggml_fp16_t d;
    int8_t      qs[QK8_0];
} block_q8_0;

typedef struct {
    ggml_fp16_t d;
    ggml_fp16_t dmin;
    uint8_t     scales[K_SCALE_SIZE];
    uint8_t     qs[QK_K / 2];
} block_q4_K;

typedef struct {
    uint8_t     ql[QK_K / 2];
    uint8_t     qh[QK_K / 4];
    int8_t      scales[QK_K / 16];
    ggml_fp16_t d;
} block_q6_K;

typedef struct {
    float   d;
    int32_t sum_qs;
    int8_t  qs[QK8_0];
} block_q8_0_fast;

typedef struct {
    float   d;
    int8_t  qs[QK_K];
    int16_t bsums[QK_K / 16];
} block_q8_K;
#pragma pack(pop)

/* Initialize FP16 <-> FP32 LUT (must be called once at startup) */
void lfm3_quant_init(void);

extern float g_fp16_to_fp32_lut[65536];

static inline float lfm3_fp16_to_fp32(ggml_fp16_t h) {
    return g_fp16_to_fp32_lut[h];
}

ggml_fp16_t lfm3_fp32_to_fp16(float f);

/* Runtime activation quantization */
void lfm3_quantize_row_q8_K(const float * restrict x, block_q8_K * restrict y, int k);
void lfm3_quantize_row_q8_0(const float * restrict x, block_q8_0_fast * restrict y, int k);
void lfm3_quantize_q8_0_kv(const float * restrict x, block_q8_0 * restrict y, int k);

/* Dequantize single row to FP32 (embeddings & unit tests) */
void lfm3_dequantize_row(ggml_type_t type, const void *src, float *dst, int k);

/* Single-row dot products (weight x quantized activation) */
float lfm3_vec_dot_q4_K_q8_K(int n, const void * restrict vx, const void * restrict vy);
float lfm3_vec_dot_q6_K_q8_K(int n, const void * restrict vx, const void * restrict vy);
float lfm3_vec_dot_q4_0_q8_0(int n, const void * restrict vx, const void * restrict vy);
float lfm3_vec_dot_q8_0_q8_0(int n, const block_q8_0 * restrict a, const block_q8_0 * restrict b);
void  lfm3_vec_axpy_q8_0(int n, float w, const block_q8_0 * restrict v, float * restrict out);
float lfm3_vec_dot_f32(int n, const float * restrict a, const float * restrict b);
float lfm3_vec_dot_f16_f32(int n, const ggml_fp16_t * restrict a, const float * restrict b);

/* 2-row unrolled dot products (cuts activation cache loads in half!) */
void lfm3_vec_dot_q4_K_q8_K_2row(int n, const void * restrict w0, const void * restrict w1,
                                 const void * restrict act, float *out0, float *out1);
void lfm3_vec_dot_q6_K_q8_K_2row(int n, const void * restrict w0, const void * restrict w1,
                                 const void * restrict act, float *out0, float *out1);
void lfm3_vec_dot_q4_0_q8_0_2row(int n, const void * restrict w0, const void * restrict w1,
                                 const void * restrict act, float *out0, float *out1);

/* Batched multi-token dot products: 1 weight row x B activation rows simultaneously */
void lfm3_vec_dot_q4_K_q8_K_batch(int n, const void * restrict w, const block_q8_K * restrict acts,
                                  int act_stride_blocks, int B, float * restrict out);
void lfm3_vec_dot_q6_K_q8_K_batch(int n, const void * restrict w, const block_q8_K * restrict acts,
                                  int act_stride_blocks, int B, float * restrict out);
void lfm3_vec_dot_q4_0_q8_0_batch(int n, const void * restrict w, const block_q8_0_fast * restrict acts,
                                  int act_stride_blocks, int B, float * restrict out);

/* Query active SIMD backend string */
const char *lfm3_simd_info(void);

#ifdef __cplusplus
}
#endif

#endif /* LFM3_QUANT_H */
