#ifndef LFM3_GGUF_H
#define LFM3_GGUF_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12
} gguf_type_t;

typedef enum {
    GGML_TYPE_F32  = 0,
    GGML_TYPE_F16  = 1,
    GGML_TYPE_Q4_0 = 2,
    GGML_TYPE_Q4_1 = 3,
    GGML_TYPE_Q5_0 = 6,
    GGML_TYPE_Q5_1 = 7,
    GGML_TYPE_Q8_0 = 8,
    GGML_TYPE_Q8_1 = 9,
    GGML_TYPE_Q2_K = 10,
    GGML_TYPE_Q3_K = 11,
    GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q5_K = 13,
    GGML_TYPE_Q6_K = 14,
    GGML_TYPE_Q8_K = 15,
    GGML_TYPE_BF16 = 30
} ggml_type_t;

typedef struct {
    const char *data; /* Points directly into mmap (not null-terminated!) */
    uint64_t    len;
} gguf_str_t;

typedef struct {
    gguf_str_t  key;
    gguf_type_t type;
    gguf_type_t elem_type; /* Valid when type == GGUF_TYPE_ARRAY */
    uint64_t    arr_len;   /* Valid when type == GGUF_TYPE_ARRAY */
    const uint8_t *val_ptr;/* Pointer into mmap at start of value (or array elements) */
} gguf_kv_t;

typedef struct {
    gguf_str_t  name;
    uint32_t    n_dims;
    uint64_t    dims[4];
    ggml_type_t type;
    uint64_t    offset;    /* Relative to data_offset */
    const void *data;      /* Direct pointer into mmap */
} gguf_tensor_t;

typedef struct {
    int            fd;
    uint8_t       *mmap_base;
    size_t         file_size;
    uint32_t       version;
    uint64_t       n_tensors;
    uint64_t       n_kv;
    uint64_t       alignment;
    uint64_t       data_offset;

    gguf_kv_t     *kvs;
    gguf_tensor_t *tensors;

    /* Open-addressing hash tables for O(1) lookup */
    uint32_t       kv_hash_cap;
    int32_t       *kv_hash;
    uint32_t       tensor_hash_cap;
    int32_t       *tensor_hash;
} gguf_file_t;

int  gguf_open(gguf_file_t *g, const char *path);
void gguf_close(gguf_file_t *g);

const gguf_kv_t     *gguf_find_kv(const gguf_file_t *g, const char *key);
const gguf_tensor_t *gguf_find_tensor(const gguf_file_t *g, const char *name);

bool gguf_get_u32(const gguf_file_t *g, const char *key, uint32_t *out);
bool gguf_get_i32(const gguf_file_t *g, const char *key, int32_t *out);
bool gguf_get_f32(const gguf_file_t *g, const char *key, float *out);
bool gguf_get_bool(const gguf_file_t *g, const char *key, bool *out);
bool gguf_get_str(const gguf_file_t *g, const char *key, gguf_str_t *out);

bool gguf_get_u32_array(const gguf_file_t *g, const char *key, uint32_t *out, size_t max_n, size_t *out_n);
bool gguf_get_i32_array(const gguf_file_t *g, const char *key, int32_t *out, size_t max_n, size_t *out_n);
bool gguf_get_bool_array(const gguf_file_t *g, const char *key, bool *out, size_t max_n, size_t *out_n);

const char *ggml_type_name(ggml_type_t t);
size_t      ggml_type_block_size(ggml_type_t t);
size_t      ggml_type_row_bytes(ggml_type_t t, size_t ne0);

#ifdef __cplusplus
}
#endif

#endif /* LFM3_GGUF_H */
