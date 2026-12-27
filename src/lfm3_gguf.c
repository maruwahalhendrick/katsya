#include "lfm3_gguf.h"
#include "lfm3_quant.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static uint64_t fnv1a_hash(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static size_t gguf_scalar_size(gguf_type_t t) {
    switch (t) {
        case GGUF_TYPE_UINT8:   return 1;
        case GGUF_TYPE_INT8:    return 1;
        case GGUF_TYPE_BOOL:    return 1;
        case GGUF_TYPE_UINT16:  return 2;
        case GGUF_TYPE_INT16:   return 2;
        case GGUF_TYPE_UINT32:  return 4;
        case GGUF_TYPE_INT32:   return 4;
        case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64:  return 8;
        case GGUF_TYPE_INT64:   return 8;
        case GGUF_TYPE_FLOAT64: return 8;
        default:                return 0;
    }
}

typedef struct {
    const uint8_t *base;
    size_t         size;
    size_t         pos;
} reader_t;

static bool rd_bytes(reader_t *r, void *dst, size_t n) {
    if (r->pos + n > r->size) return false;
    memcpy(dst, r->base + r->pos, n);
    r->pos += n;
    return true;
}

static bool rd_u32(reader_t *r, uint32_t *v) { return rd_bytes(r, v, 4); }
static bool rd_u64(reader_t *r, uint64_t *v) { return rd_bytes(r, v, 8); }

static bool rd_str(reader_t *r, gguf_str_t *s) {
    uint64_t len = 0;
    if (!rd_u64(r, &len)) return false;
    if (r->pos + len > r->size) return false;
    s->data = (const char *)(r->base + r->pos);
    s->len  = len;
    r->pos += (size_t)len;
    return true;
}

static bool skip_val(reader_t *r, gguf_type_t t) {
    if (t == GGUF_TYPE_STRING) {
        gguf_str_t s;
        return rd_str(r, &s);
    }
    if (t == GGUF_TYPE_ARRAY) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!rd_u32(r, &et) || !rd_u64(r, &cnt)) return false;
        size_t esz = gguf_scalar_size((gguf_type_t)et);
        if (esz > 0) {
            if (cnt > (r->size - r->pos) / esz) return false;
            r->pos += (size_t)(cnt * esz);
            return true;
        }
        for (uint64_t i = 0; i < cnt; i++) {
            if (!skip_val(r, (gguf_type_t)et)) return false;
        }
        return true;
    }
    size_t sz = gguf_scalar_size(t);
    if (sz == 0 || r->pos + sz > r->size) return false;
    r->pos += sz;
    return true;
}

static uint32_t next_pow2(uint64_t v) {
    uint64_t p = 64;
    while (p < v * 2) p <<= 1;
    return (uint32_t)p;
}

int gguf_open(gguf_file_t *g, const char *path) {
    memset(g, 0, sizeof(*g));
    g->fd = -1;

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[gguf] Failed to open '%s': %s\n", path, strerror(errno));
        return -1;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 24) {
        fprintf(stderr, "[gguf] Invalid file size for '%s'\n", path);
        close(fd);
        return -1;
    }

    size_t fsz = (size_t)st.st_size;
    void *mem = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mem == MAP_FAILED) {
        fprintf(stderr, "[gguf] mmap failed for '%s': %s\n", path, strerror(errno));
        close(fd);
        return -1;
    }
    /* Do NOT set MADV_SEQUENTIAL (causes Linux aggressive drop-behind thrashing on low-RAM
     * autoregressive loops) or MADV_RANDOM (disables cold readahead). Default MADV_NORMAL
     * gives fast kernel readahead AND keeps hot weights promoted in the active LRU list. */
#ifdef MADV_NORMAL
    madvise(mem, fsz, MADV_NORMAL);
#endif

    g->fd        = fd;
    g->mmap_base = (uint8_t *)mem;
    g->file_size = fsz;
    g->alignment = 32;

    reader_t r = { g->mmap_base, g->file_size, 0 };
    char magic[4];
    if (!rd_bytes(&r, magic, 4) || memcmp(magic, "GGUF", 4) != 0) {
        fprintf(stderr, "[gguf] Bad GGUF magic in '%s'\n", path);
        gguf_close(g);
        return -1;
    }
    if (!rd_u32(&r, &g->version) || !rd_u64(&r, &g->n_tensors) || !rd_u64(&r, &g->n_kv)) {
        gguf_close(g);
        return -1;
    }
    if (g->version < 2 || g->version > 3) {
        fprintf(stderr, "[gguf] Unsupported GGUF version %u\n", g->version);
        gguf_close(g);
        return -1;
    }

    g->kvs = (gguf_kv_t *)calloc((size_t)g->n_kv, sizeof(gguf_kv_t));
    g->kv_hash_cap = next_pow2(g->n_kv + 1);
    g->kv_hash = (int32_t *)malloc(g->kv_hash_cap * sizeof(int32_t));
    if (!g->kvs || !g->kv_hash) { gguf_close(g); return -1; }
    memset(g->kv_hash, -1, g->kv_hash_cap * sizeof(int32_t));

    for (uint64_t i = 0; i < g->n_kv; i++) {
        gguf_kv_t *kv = &g->kvs[i];
        uint32_t vt = 0;
        if (!rd_str(&r, &kv->key) || !rd_u32(&r, &vt)) {
            gguf_close(g);
            return -1;
        }
        kv->type = (gguf_type_t)vt;
        if (kv->type == GGUF_TYPE_ARRAY) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!rd_u32(&r, &et) || !rd_u64(&r, &cnt)) { gguf_close(g); return -1; }
            kv->elem_type = (gguf_type_t)et;
            kv->arr_len   = cnt;
            kv->val_ptr   = r.base + r.pos;
            size_t esz = gguf_scalar_size(kv->elem_type);
            if (esz > 0) {
                if (cnt > (r.size - r.pos) / esz) { gguf_close(g); return -1; }
                r.pos += (size_t)(cnt * esz);
            } else {
                for (uint64_t j = 0; j < cnt; j++) {
                    if (!skip_val(&r, kv->elem_type)) { gguf_close(g); return -1; }
                }
            }
        } else {
            kv->val_ptr = r.base + r.pos;
            if (!skip_val(&r, kv->type)) { gguf_close(g); return -1; }
        }

        uint32_t mask = g->kv_hash_cap - 1;
        uint32_t slot = (uint32_t)fnv1a_hash(kv->key.data, (size_t)kv->key.len) & mask;
        while (g->kv_hash[slot] != -1) slot = (slot + 1) & mask;
        g->kv_hash[slot] = (int32_t)i;
    }

    uint32_t align_v = 32;
    if (gguf_get_u32(g, "general.alignment", &align_v) && align_v >= 1) {
        g->alignment = align_v;
    }

    g->tensors = (gguf_tensor_t *)calloc((size_t)g->n_tensors, sizeof(gguf_tensor_t));
    g->tensor_hash_cap = next_pow2(g->n_tensors + 1);
    g->tensor_hash = (int32_t *)malloc(g->tensor_hash_cap * sizeof(int32_t));
    if (!g->tensors || !g->tensor_hash) { gguf_close(g); return -1; }
    memset(g->tensor_hash, -1, g->tensor_hash_cap * sizeof(int32_t));

    for (uint64_t i = 0; i < g->n_tensors; i++) {
        gguf_tensor_t *t = &g->tensors[i];
        uint32_t tt = 0;
        if (!rd_str(&r, &t->name) || !rd_u32(&r, &t->n_dims) || t->n_dims > 4) {
            gguf_close(g);
            return -1;
        }
        t->dims[0] = t->dims[1] = t->dims[2] = t->dims[3] = 1;
        for (uint32_t d = 0; d < t->n_dims; d++) {
            if (!rd_u64(&r, &t->dims[d])) { gguf_close(g); return -1; }
        }
        if (!rd_u32(&r, &tt) || !rd_u64(&r, &t->offset)) {
            gguf_close(g);
            return -1;
        }
        t->type = (ggml_type_t)tt;

        uint32_t mask = g->tensor_hash_cap - 1;
        uint32_t slot = (uint32_t)fnv1a_hash(t->name.data, (size_t)t->name.len) & mask;
        while (g->tensor_hash[slot] != -1) slot = (slot + 1) & mask;
        g->tensor_hash[slot] = (int32_t)i;
    }

    g->data_offset = (r.pos + g->alignment - 1) / g->alignment * g->alignment;
    if (g->data_offset > g->file_size) {
        gguf_close(g);
        return -1;
    }

    for (uint64_t i = 0; i < g->n_tensors; i++) {
        uint64_t abs_off = g->data_offset + g->tensors[i].offset;
        if (abs_off >= g->file_size) {
            fprintf(stderr, "[gguf] Tensor offset out of bounds\n");
            gguf_close(g);
            return -1;
        }
        g->tensors[i].data = g->mmap_base + abs_off;
    }

    return 0;
}

void gguf_close(gguf_file_t *g) {
    if (!g) return;
    free(g->kvs);
    free(g->kv_hash);
    free(g->tensors);
    free(g->tensor_hash);
    if (g->mmap_base && g->mmap_base != MAP_FAILED) {
        munmap(g->mmap_base, g->file_size);
    }
    if (g->fd >= 0) close(g->fd);
    memset(g, 0, sizeof(*g));
    g->fd = -1;
}

const gguf_kv_t *gguf_find_kv(const gguf_file_t *g, const char *key) {
    size_t len = strlen(key);
    uint32_t mask = g->kv_hash_cap - 1;
    uint32_t slot = (uint32_t)fnv1a_hash(key, len) & mask;
    while (g->kv_hash[slot] != -1) {
        const gguf_kv_t *kv = &g->kvs[g->kv_hash[slot]];
        if (kv->key.len == len && memcmp(kv->key.data, key, len) == 0) {
            return kv;
        }
        slot = (slot + 1) & mask;
    }
    return NULL;
}

const gguf_tensor_t *gguf_find_tensor(const gguf_file_t *g, const char *name) {
    size_t len = strlen(name);
    uint32_t mask = g->tensor_hash_cap - 1;
    uint32_t slot = (uint32_t)fnv1a_hash(name, len) & mask;
    while (g->tensor_hash[slot] != -1) {
        const gguf_tensor_t *t = &g->tensors[g->tensor_hash[slot]];
        if (t->name.len == len && memcmp(t->name.data, name, len) == 0) {
            return t;
        }
        slot = (slot + 1) & mask;
    }
    return NULL;
}

bool gguf_get_u32(const gguf_file_t *g, const char *key, uint32_t *out) {
    const gguf_kv_t *kv = gguf_find_kv(g, key);
    if (!kv) return false;
    if (kv->type == GGUF_TYPE_UINT32) { memcpy(out, kv->val_ptr, 4); return true; }
    if (kv->type == GGUF_TYPE_INT32)  { int32_t v; memcpy(&v, kv->val_ptr, 4); *out = (uint32_t)v; return true; }
    if (kv->type == GGUF_TYPE_UINT64) { uint64_t v; memcpy(&v, kv->val_ptr, 8); *out = (uint32_t)v; return true; }
    return false;
}

bool gguf_get_i32(const gguf_file_t *g, const char *key, int32_t *out) {
    const gguf_kv_t *kv = gguf_find_kv(g, key);
    if (!kv) return false;
    if (kv->type == GGUF_TYPE_INT32)  { memcpy(out, kv->val_ptr, 4); return true; }
    if (kv->type == GGUF_TYPE_UINT32) { uint32_t v; memcpy(&v, kv->val_ptr, 4); *out = (int32_t)v; return true; }
    return false;
}

bool gguf_get_f32(const gguf_file_t *g, const char *key, float *out) {
    const gguf_kv_t *kv = gguf_find_kv(g, key);
    if (!kv) return false;
    if (kv->type == GGUF_TYPE_FLOAT32) { memcpy(out, kv->val_ptr, 4); return true; }
    if (kv->type == GGUF_TYPE_FLOAT64) { double v; memcpy(&v, kv->val_ptr, 8); *out = (float)v; return true; }
    return false;
}

bool gguf_get_bool(const gguf_file_t *g, const char *key, bool *out) {
    const gguf_kv_t *kv = gguf_find_kv(g, key);
    if (!kv || kv->type != GGUF_TYPE_BOOL) return false;
    *out = (*kv->val_ptr != 0);
    return true;
}

bool gguf_get_str(const gguf_file_t *g, const char *key, gguf_str_t *out) {
    const gguf_kv_t *kv = gguf_find_kv(g, key);
    if (!kv || kv->type != GGUF_TYPE_STRING) return false;
    uint64_t len = 0;
    memcpy(&len, kv->val_ptr, 8);
    out->data = (const char *)(kv->val_ptr + 8);
    out->len  = len;
    return true;
}

bool gguf_get_u32_array(const gguf_file_t *g, const char *key, uint32_t *out, size_t max_n, size_t *out_n) {
    const gguf_kv_t *kv = gguf_find_kv(g, key);
    if (!kv || kv->type != GGUF_TYPE_ARRAY) return false;
    size_t n = (size_t)kv->arr_len;
    if (n > max_n) n = max_n;
    if (kv->elem_type == GGUF_TYPE_UINT32 || kv->elem_type == GGUF_TYPE_INT32) {
        memcpy(out, kv->val_ptr, n * 4);
        if (out_n) *out_n = n;
        return true;
    }
    return false;
}

bool gguf_get_i32_array(const gguf_file_t *g, const char *key, int32_t *out, size_t max_n, size_t *out_n) {
    return gguf_get_u32_array(g, key, (uint32_t *)out, max_n, out_n);
}

bool gguf_get_bool_array(const gguf_file_t *g, const char *key, bool *out, size_t max_n, size_t *out_n) {
    const gguf_kv_t *kv = gguf_find_kv(g, key);
    if (!kv || kv->type != GGUF_TYPE_ARRAY || kv->elem_type != GGUF_TYPE_BOOL) return false;
    size_t n = (size_t)kv->arr_len;
    if (n > max_n) n = max_n;
    for (size_t i = 0; i < n; i++) out[i] = (kv->val_ptr[i] != 0);
    if (out_n) *out_n = n;
    return true;
}

const char *ggml_type_name(ggml_type_t t) {
    switch (t) {
        case GGML_TYPE_F32:  return "F32";
        case GGML_TYPE_F16:  return "F16";
        case GGML_TYPE_Q4_0: return "Q4_0";
        case GGML_TYPE_Q8_0: return "Q8_0";
        case GGML_TYPE_Q4_K: return "Q4_K";
        case GGML_TYPE_Q6_K: return "Q6_K";
        case GGML_TYPE_Q8_K: return "Q8_K";
        case GGML_TYPE_BF16: return "BF16";
        default:             return "UNKNOWN";
    }
}

size_t ggml_type_block_size(ggml_type_t t) {
    switch (t) {
        case GGML_TYPE_F32:  return 1;
        case GGML_TYPE_F16:  return 1;
        case GGML_TYPE_Q4_0: return QK4_0;
        case GGML_TYPE_Q8_0: return QK8_0;
        case GGML_TYPE_Q4_K: return QK_K;
        case GGML_TYPE_Q6_K: return QK_K;
        case GGML_TYPE_Q8_K: return QK_K;
        default:             return 1;
    }
}

size_t ggml_type_row_bytes(ggml_type_t t, size_t ne0) {
    switch (t) {
        case GGML_TYPE_F32:  return ne0 * 4;
        case GGML_TYPE_F16:  return ne0 * 2;
        case GGML_TYPE_Q4_0: return (ne0 / QK4_0) * sizeof(block_q4_0);
        case GGML_TYPE_Q8_0: return (ne0 / QK8_0) * sizeof(block_q8_0);
        case GGML_TYPE_Q4_K: return (ne0 / QK_K)  * sizeof(block_q4_K);
        case GGML_TYPE_Q6_K: return (ne0 / QK_K)  * sizeof(block_q6_K);
        case GGML_TYPE_Q8_K: return (ne0 / QK_K)  * sizeof(block_q8_K);
        default:             return 0;
    }
}
