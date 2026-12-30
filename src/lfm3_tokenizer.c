#include "lfm3_tokenizer.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t fnv1a_str(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static uint32_t next_pow2_u32(size_t n) {
    size_t p = 64;
    while (p < n * 2) p <<= 1;
    return (uint32_t)p;
}

static int encode_utf8(uint32_t cp, char out[4]) {
    if (cp < 0x80) {
        out[0] = (char)cp;
        return 1;
    } else if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    } else if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    return 0;
}

static int decode_utf8(const uint8_t *s, size_t len, uint32_t *cp) {
    if (len == 0) return 0;
    uint8_t c0 = s[0];
    if (c0 < 0x80) {
        *cp = c0;
        return 1;
    } else if ((c0 & 0xE0) == 0xC0 && len >= 2) {
        *cp = ((uint32_t)(c0 & 0x1F) << 6) | (uint32_t)(s[1] & 0x3F);
        return 2;
    } else if ((c0 & 0xF0) == 0xE0 && len >= 3) {
        *cp = ((uint32_t)(c0 & 0x0F) << 12) | ((uint32_t)(s[1] & 0x3F) << 6) | (uint32_t)(s[2] & 0x3F);
        return 3;
    } else if ((c0 & 0xF8) == 0xF0 && len >= 4) {
        *cp = ((uint32_t)(c0 & 0x07) << 18) | ((uint32_t)(s[1] & 0x3F) << 12) |
              ((uint32_t)(s[2] & 0x3F) << 6) | (uint32_t)(s[3] & 0x3F);
        return 4;
    }
    *cp = c0;
    return 1;
}

static void build_gpt2_byte_tables(lfm3_tokenizer_t *tok, int16_t cp_to_byte[512]) {
    for (int i = 0; i < 512; i++) cp_to_byte[i] = -1;
    bool direct[256] = {0};
    for (int b = 33; b <= 126; b++) direct[b] = true;
    for (int b = 161; b <= 172; b++) direct[b] = true;
    for (int b = 174; b <= 255; b++) direct[b] = true;

    int extra = 256;
    for (int b = 0; b < 256; b++) {
        uint32_t cp = direct[b] ? (uint32_t)b : (uint32_t)(extra++);
        tok->byte_to_utf8_len[b] = (uint8_t)encode_utf8(cp, tok->byte_to_utf8[b]);
        if (cp < 512) cp_to_byte[cp] = (int16_t)b;
    }
}

static int32_t tok_lookup(const lfm3_tokenizer_t *tok, const char *s, size_t len) {
    uint32_t mask = tok->tok_hash_cap - 1;
    uint32_t slot = (uint32_t)fnv1a_str(s, len) & mask;
    while (tok->tok_hash[slot] != -1) {
        int32_t id = tok->tok_hash[slot];
        if (tok->vocab_len[id] == len && memcmp(tok->vocab[id], s, len) == 0) {
            return id;
        }
        slot = (slot + 1) & mask;
    }
    return -1;
}

static int32_t merge_lookup(const lfm3_tokenizer_t *tok, int32_t a, int32_t b) {
    if (!tok->merge_ranks || tok->merge_hash_cap == 0) return -1;
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint32_t mask = tok->merge_hash_cap - 1;
    uint32_t slot = (uint32_t)hash_u64(key) & mask;
    while (tok->merge_ranks[slot] != -1) {
        if (tok->merge_keys[slot] == key) return tok->merge_ranks[slot];
        slot = (slot + 1) & mask;
    }
    return -1;
}

static const lfm3_tokenizer_t *g_sort_tok = NULL;
static int cmp_special_desc(const void *pa, const void *pb) {
    int32_t a = *(const int32_t *)pa;
    int32_t b = *(const int32_t *)pb;
    uint32_t la = g_sort_tok->vocab_len[a];
    uint32_t lb = g_sort_tok->vocab_len[b];
    if (lb != la) return (lb > la) ? 1 : -1;
    return (a > b) - (a < b);
}

int lfm3_tokenizer_init(lfm3_tokenizer_t *tok, const gguf_file_t *g) {
    memset(tok, 0, sizeof(*tok));
    tok->bos_id = -1;
    tok->eos_id = -1;
    tok->pad_id = -1;
    tok->im_start_id = -1;
    tok->im_end_id = -1;
    tok->eot_id = -1;
    tok->think_start_id = -1;
    tok->think_end_id = -1;

    int16_t cp_to_byte[512];
    build_gpt2_byte_tables(tok, cp_to_byte);

    const gguf_kv_t *kv_toks = gguf_find_kv(g, "tokenizer.ggml.tokens");
    if (!kv_toks || kv_toks->type != GGUF_TYPE_ARRAY || kv_toks->elem_type != GGUF_TYPE_STRING) {
        fprintf(stderr, "[tok] Missing tokenizer.ggml.tokens\n");
        return -1;
    }

    tok->n_vocab    = (int32_t)kv_toks->arr_len;
    tok->vocab      = (char **)calloc((size_t)tok->n_vocab, sizeof(char *));
    tok->vocab_len  = (uint32_t *)calloc((size_t)tok->n_vocab, sizeof(uint32_t));
    tok->token_type = (int32_t *)calloc((size_t)tok->n_vocab, sizeof(int32_t));
    tok->decoded    = (char **)calloc((size_t)tok->n_vocab, sizeof(char *));
    tok->decoded_len= (uint32_t *)calloc((size_t)tok->n_vocab, sizeof(uint32_t));

    tok->tok_hash_cap = next_pow2_u32((size_t)tok->n_vocab);
    tok->tok_hash     = (int32_t *)malloc(tok->tok_hash_cap * sizeof(int32_t));
    memset(tok->tok_hash, -1, tok->tok_hash_cap * sizeof(int32_t));

    /* Load token_type array */
    size_t n_tt = 0;
    if (!gguf_get_i32_array(g, "tokenizer.ggml.token_type", tok->token_type, (size_t)tok->n_vocab, &n_tt)) {
        for (int i = 0; i < tok->n_vocab; i++) tok->token_type[i] = 1;
    }

    /* Parse vocab strings directly from mmap */
    const uint8_t *p = kv_toks->val_ptr;
    int32_t n_spec = 0;
    for (int32_t i = 0; i < tok->n_vocab; i++) {
        uint64_t slen = 0;
        memcpy(&slen, p, 8);
        p += 8;
        tok->vocab[i] = (char *)malloc((size_t)slen + 1);
        memcpy(tok->vocab[i], p, (size_t)slen);
        tok->vocab[i][slen] = '\0';
        tok->vocab_len[i] = (uint32_t)slen;
        p += slen;

        /* Insert into hash table */
        uint32_t mask = tok->tok_hash_cap - 1;
        uint32_t slot = (uint32_t)fnv1a_str(tok->vocab[i], (size_t)slen) & mask;
        while (tok->tok_hash[slot] != -1) slot = (slot + 1) & mask;
        tok->tok_hash[slot] = i;

        /* Pre-decode GPT-2 unicode chars back to raw bytes */
        if (tok->token_type[i] == 3 || tok->token_type[i] == 4) {
            n_spec++;
            tok->decoded[i] = (char *)malloc((size_t)slen + 1);
            memcpy(tok->decoded[i], tok->vocab[i], (size_t)slen + 1);
            tok->decoded_len[i] = (uint32_t)slen;
        } else {
            char *buf = (char *)malloc((size_t)slen + 1);
            size_t out_n = 0;
            size_t pos = 0;
            while (pos < slen) {
                uint32_t cp = 0;
                int adv = decode_utf8((const uint8_t *)tok->vocab[i] + pos, (size_t)slen - pos, &cp);
                if (cp < 512 && cp_to_byte[cp] >= 0) {
                    buf[out_n++] = (char)cp_to_byte[cp];
                } else {
                    for (int k = 0; k < adv; k++) buf[out_n++] = tok->vocab[i][pos + k];
                }
                pos += (size_t)adv;
            }
            buf[out_n] = '\0';
            tok->decoded[i] = buf;
            tok->decoded_len[i] = (uint32_t)out_n;
        }
    }

    /* Collect special tokens (non-empty) sorted by length descending */
    tok->special_ids = (int32_t *)malloc((size_t)(n_spec + 1) * sizeof(int32_t));
    int32_t sp_i = 0;
    for (int32_t i = 0; i < tok->n_vocab; i++) {
        if ((tok->token_type[i] == 3 || tok->token_type[i] == 4) && tok->vocab_len[i] > 0) {
            /* Skip image tile placeholders to speed up scanning */
            if (tok->vocab_len[i] > 10 && strncmp(tok->vocab[i], "<|img_row_", 10) == 0) continue;
            tok->special_ids[sp_i++] = i;
        }
    }
    tok->n_special = sp_i;
    g_sort_tok = tok;
    qsort(tok->special_ids, (size_t)tok->n_special, sizeof(int32_t), cmp_special_desc);

    /* Read special IDs */
    uint32_t tmp_id = 0;
    if (gguf_get_u32(g, "tokenizer.ggml.bos_token_id", &tmp_id)) tok->bos_id = (int32_t)tmp_id;
    if (gguf_get_u32(g, "tokenizer.ggml.eos_token_id", &tmp_id)) tok->eos_id = (int32_t)tmp_id;
    if (gguf_get_u32(g, "tokenizer.ggml.padding_token_id", &tmp_id)) tok->pad_id = (int32_t)tmp_id;

    tok->im_start_id    = tok_lookup(tok, "<|im_start|>", 12);
    tok->im_end_id      = tok_lookup(tok, "<|im_end|>", 10);
    tok->eot_id         = tok_lookup(tok, "<|eot_id|>", 10);
    tok->think_start_id = tok_lookup(tok, "<think>", 7);
    tok->think_end_id   = tok_lookup(tok, "</think>", 8);

    /* Detect digit grouping rule from tokenizer.ggml.pre:
     * qwen2 & smollm split single digits (\p{N}); lfm2 & llama-bpe group up to 3 digits (\p{N}{1,3}). */
    tok->max_digit_chunk = 3;
    gguf_str_t pre_s;
    if (gguf_get_str(g, "tokenizer.ggml.pre", &pre_s)) {
        if ((pre_s.len == 5 && memcmp(pre_s.data, "qwen2", 5) == 0) ||
            (pre_s.len == 6 && memcmp(pre_s.data, "smollm", 6) == 0)) {
            tok->max_digit_chunk = 1;
        }
    }

    /* Load BPE merges */
    const gguf_kv_t *kv_merges = gguf_find_kv(g, "tokenizer.ggml.merges");
    if (kv_merges && kv_merges->type == GGUF_TYPE_ARRAY && kv_merges->elem_type == GGUF_TYPE_STRING) {
        size_t n_merges = (size_t)kv_merges->arr_len;
        tok->merge_hash_cap = next_pow2_u32(n_merges + 1);
        tok->merge_keys     = (uint64_t *)calloc(tok->merge_hash_cap, sizeof(uint64_t));
        tok->merge_ranks    = (int32_t *)malloc(tok->merge_hash_cap * sizeof(int32_t));
        memset(tok->merge_ranks, -1, tok->merge_hash_cap * sizeof(int32_t));

        const uint8_t *mp = kv_merges->val_ptr;
        uint32_t mask = tok->merge_hash_cap - 1;
        for (size_t i = 0; i < n_merges; i++) {
            uint64_t mlen = 0;
            memcpy(&mlen, mp, 8);
            mp += 8;
            const char *ms = (const char *)mp;
            mp += mlen;

            const char *sp = (const char *)memchr(ms, ' ', (size_t)mlen);
            if (!sp) continue;
            size_t len_a = (size_t)(sp - ms);
            size_t len_b = (size_t)mlen - len_a - 1;
            int32_t ida = tok_lookup(tok, ms, len_a);
            int32_t idb = tok_lookup(tok, sp + 1, len_b);
            if (ida < 0 || idb < 0) continue;

            uint64_t key = ((uint64_t)(uint32_t)ida << 32) | (uint32_t)idb;
            uint32_t slot = (uint32_t)hash_u64(key) & mask;
            while (tok->merge_ranks[slot] != -1) {
                if (tok->merge_keys[slot] == key) break;
                slot = (slot + 1) & mask;
            }
            if (tok->merge_ranks[slot] == -1) {
                tok->merge_keys[slot]  = key;
                tok->merge_ranks[slot] = (int32_t)i;
            }
        }
    }

    return 0;
}

void lfm3_tokenizer_free(lfm3_tokenizer_t *tok) {
    if (!tok) return;
    if (tok->vocab) {
        for (int32_t i = 0; i < tok->n_vocab; i++) free(tok->vocab[i]);
        free(tok->vocab);
    }
    if (tok->decoded) {
        for (int32_t i = 0; i < tok->n_vocab; i++) free(tok->decoded[i]);
        free(tok->decoded);
    }
    free(tok->vocab_len);
    free(tok->token_type);
    free(tok->decoded_len);
    free(tok->special_ids);
    free(tok->tok_hash);
    free(tok->merge_keys);
    free(tok->merge_ranks);
    memset(tok, 0, sizeof(*tok));
}

static bool is_letter_cp(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp >= 0xC0 && cp <= 0x024F && cp != 0xD7 && cp != 0xF7) return true;
    if (cp >= 0x0370 && cp <= 0x1FFF) return true;
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true;
    return false;
}

static bool is_digit_cp(uint32_t cp) {
    return (cp >= '0' && cp <= '9');
}

static bool is_space_cp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f';
}

/* Match contractions: '(?i:s|t|re|ve|m|ll|d) */
static size_t match_contraction(const char *s, size_t len) {
    if (len < 2 || s[0] != '\'') return 0;
    char c1 = (char)tolower((unsigned char)s[1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (len >= 3) {
        char c2 = (char)tolower((unsigned char)s[2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    return 0;
}

/* GPT-2 / LFM2 / Qwen2 pre-tokenizer: returns length of next piece from s[0..len) */
static size_t next_pretok_piece(const char *s, size_t len, int max_digit_chunk) {
    if (len == 0) return 0;

    /* 1. Contractions */
    size_t cl = match_contraction(s, len);
    if (cl > 0) return cl;

    uint32_t cp0 = 0;
    int adv0 = decode_utf8((const uint8_t *)s, len, &cp0);

    /* 2. [^\r\n\p{L}\p{N}]?\p{L}+ */
    if (is_letter_cp(cp0)) {
        size_t pos = (size_t)adv0;
        while (pos < len) {
            uint32_t cp = 0;
            int adv = decode_utf8((const uint8_t *)s + pos, len - pos, &cp);
            if (!is_letter_cp(cp)) break;
            pos += (size_t)adv;
        }
        return pos;
    }
    if (cp0 != '\r' && cp0 != '\n' && !is_digit_cp(cp0) && (size_t)adv0 < len) {
        uint32_t cp1 = 0;
        int adv1 = decode_utf8((const uint8_t *)s + adv0, len - (size_t)adv0, &cp1);
        if (is_letter_cp(cp1)) {
            size_t pos = (size_t)(adv0 + adv1);
            while (pos < len) {
                uint32_t cp = 0;
                int adv = decode_utf8((const uint8_t *)s + pos, len - pos, &cp);
                if (!is_letter_cp(cp)) break;
                pos += (size_t)adv;
            }
            return pos;
        }
    }

    /* 3. Digits: \p{N}{1,3} for lfm2/llama3 vs \p{N} for qwen2 */
    if (is_digit_cp(cp0)) {
        size_t pos = (size_t)adv0;
        int cnt = 1;
        while (pos < len && cnt < max_digit_chunk) {
            uint32_t cp = 0;
            int adv = decode_utf8((const uint8_t *)s + pos, len - pos, &cp);
            if (!is_digit_cp(cp)) break;
            pos += (size_t)adv;
            cnt++;
        }
        return pos;
    }

    /* 4.  ?[^\s\p{L}\p{N}]+[\r\n]* */
    if (!is_space_cp(cp0) || (cp0 == ' ' && len > 1)) {
        size_t pos = 0;
        if (cp0 == ' ') {
            uint32_t cp1 = 0;
            decode_utf8((const uint8_t *)s + 1, len - 1, &cp1);
            if (!is_space_cp(cp1) && !is_letter_cp(cp1) && !is_digit_cp(cp1)) {
                pos = 1;
            }
        }
        if (pos == 1 || !is_space_cp(cp0)) {
            size_t start = pos;
            while (pos < len) {
                uint32_t cp = 0;
                int adv = decode_utf8((const uint8_t *)s + pos, len - pos, &cp);
                if (is_space_cp(cp) || is_letter_cp(cp) || is_digit_cp(cp)) break;
                pos += (size_t)adv;
            }
            if (pos > start) {
                while (pos < len && (s[pos] == '\r' || s[pos] == '\n')) pos++;
                return pos;
            }
        }
    }

    /* 5. \s*[\r\n]+ */
    if (is_space_cp(cp0)) {
        size_t pos = 0;
        size_t last_nl = 0;
        bool has_nl = false;
        while (pos < len) {
            uint32_t cp = 0;
            int adv = decode_utf8((const uint8_t *)s + pos, len - pos, &cp);
            if (!is_space_cp(cp)) break;
            pos += (size_t)adv;
            if (cp == '\r' || cp == '\n') {
                has_nl = true;
                last_nl = pos;
            }
        }
        if (has_nl) return last_nl;
        /* \s+(?!\S) or \s+ */
        if (pos > 1 && pos < len) return pos - 1;
        return pos;
    }

    return (size_t)adv0;
}

/* Encode one pre-tokenized piece via byte-level BPE */
static int bpe_encode_piece(const lfm3_tokenizer_t *tok, const uint8_t *piece, size_t len,
                            int32_t *out, int max_out) {
    if (len == 0) return 0;

    /* Fast path: map piece directly to GPT-2 string and check if whole piece is already a single token */
    size_t max_u8 = len * 3 + 1;
    char stack_u8[512];
    char *u8 = max_u8 <= sizeof(stack_u8) ? stack_u8 : (char *)malloc(max_u8);
    size_t u8_len = 0;

    int32_t stack_syms[256];
    int32_t *syms = len <= 256 ? stack_syms : (int32_t *)malloc(len * sizeof(int32_t));
    int n_syms = 0;

    for (size_t i = 0; i < len; i++) {
        uint8_t b = piece[i];
        uint8_t bl = tok->byte_to_utf8_len[b];
        memcpy(u8 + u8_len, tok->byte_to_utf8[b], bl);
        u8_len += bl;
        int32_t tid = tok_lookup(tok, tok->byte_to_utf8[b], bl);
        if (tid >= 0) syms[n_syms++] = tid;
    }

    /* Fast whole-piece lookup (avoids BPE loop for common words) */
    int32_t whole = tok_lookup(tok, u8, u8_len);
    if (whole >= 0 && n_syms <= 2) {
        /* Note: only shortcut if single byte or guaranteed merge; for safety run BPE when n_syms > 1 */
    }
    if (u8 != stack_u8) free(u8);

    if (n_syms == 1) {
        if (max_out >= 1) out[0] = syms[0];
        if (syms != stack_syms) free(syms);
        return (max_out >= 1) ? 1 : 0;
    }

    /* Standard iterative BPE merge (lowest rank first) */
    char merged_buf[1024];
    while (n_syms >= 2) {
        int best_idx = -1;
        int32_t best_rank = 0x7FFFFFFF;
        for (int i = 0; i < n_syms - 1; i++) {
            int32_t r = merge_lookup(tok, syms[i], syms[i + 1]);
            if (r >= 0 && r < best_rank) {
                best_rank = r;
                best_idx = i;
            }
        }
        if (best_idx < 0) break;

        int32_t a = syms[best_idx];
        int32_t b = syms[best_idx + 1];
        size_t la = tok->vocab_len[a];
        size_t lb = tok->vocab_len[b];
        int32_t new_id = -1;
        if (la + lb < sizeof(merged_buf)) {
            memcpy(merged_buf, tok->vocab[a], la);
            memcpy(merged_buf + la, tok->vocab[b], lb);
            new_id = tok_lookup(tok, merged_buf, la + lb);
        } else {
            char *tmp = (char *)malloc(la + lb);
            memcpy(tmp, tok->vocab[a], la);
            memcpy(tmp + la, tok->vocab[b], lb);
            new_id = tok_lookup(tok, tmp, la + lb);
            free(tmp);
        }
        if (new_id < 0) break;

        syms[best_idx] = new_id;
        memmove(&syms[best_idx + 1], &syms[best_idx + 2], (size_t)(n_syms - best_idx - 2) * sizeof(int32_t));
        n_syms--;
    }

    int written = n_syms < max_out ? n_syms : max_out;
    for (int i = 0; i < written; i++) out[i] = syms[i];
    if (syms != stack_syms) free(syms);
    return written;
}

static int encode_plain_segment(const lfm3_tokenizer_t *tok, const char *seg, size_t len,
                                int32_t *out, int max_out) {
    int total = 0;
    size_t pos = 0;
    int dchunk = tok->max_digit_chunk > 0 ? tok->max_digit_chunk : 1;
    while (pos < len && total < max_out) {
        size_t plen = next_pretok_piece(seg + pos, len - pos, dchunk);
        if (plen == 0) plen = 1;
        total += bpe_encode_piece(tok, (const uint8_t *)(seg + pos), plen, out + total, max_out - total);
        pos += plen;
    }
    return total;
}

int lfm3_tokenize(const lfm3_tokenizer_t *tok, const char *text, size_t text_len,
                  int32_t *out_ids, int max_ids, bool parse_special) {
    if (!parse_special || tok->n_special == 0) {
        return encode_plain_segment(tok, text, text_len, out_ids, max_ids);
    }

    int total = 0;
    size_t pos = 0;
    size_t seg_start = 0;
    while (pos < text_len && total < max_ids) {
        int32_t matched_id = -1;
        size_t matched_len = 0;
        if (text[pos] == '<') {
            for (int32_t s = 0; s < tok->n_special; s++) {
                int32_t sid = tok->special_ids[s];
                size_t slen = tok->vocab_len[sid];
                if (pos + slen <= text_len && memcmp(text + pos, tok->vocab[sid], slen) == 0) {
                    matched_id  = sid;
                    matched_len = slen;
                    break;
                }
            }
        }
        if (matched_id >= 0) {
            if (pos > seg_start) {
                total += encode_plain_segment(tok, text + seg_start, pos - seg_start,
                                              out_ids + total, max_ids - total);
            }
            if (total < max_ids) out_ids[total++] = matched_id;
            pos += matched_len;
            seg_start = pos;
        } else {
            pos++;
        }
    }
    if (pos > seg_start && total < max_ids) {
        total += encode_plain_segment(tok, text + seg_start, pos - seg_start,
                                      out_ids + total, max_ids - total);
    }
    return total;
}

const char *lfm3_token_to_bytes(const lfm3_tokenizer_t *tok, int32_t id, size_t *out_len) {
    if (id < 0 || id >= tok->n_vocab) {
        if (out_len) *out_len = 0;
        return "";
    }
    if (out_len) *out_len = tok->decoded_len[id];
    return tok->decoded[id];
}

char *lfm3_detokenize(const lfm3_tokenizer_t *tok, const int32_t *ids, int n_ids, bool skip_special) {
    size_t total = 0;
    for (int i = 0; i < n_ids; i++) {
        int32_t id = ids[i];
        if (id < 0 || id >= tok->n_vocab) continue;
        if (skip_special && (tok->token_type[id] == 3 || tok->token_type[id] == 4)) continue;
        total += tok->decoded_len[id];
    }
    char *buf = (char *)malloc(total + 1);
    if (!buf) return NULL;
    size_t pos = 0;
    for (int i = 0; i < n_ids; i++) {
        int32_t id = ids[i];
        if (id < 0 || id >= tok->n_vocab) continue;
        if (skip_special && (tok->token_type[id] == 3 || tok->token_type[id] == 4)) continue;
        memcpy(buf + pos, tok->decoded[id], tok->decoded_len[id]);
        pos += tok->decoded_len[id];
    }
    buf[pos] = '\0';
    return buf;
}
