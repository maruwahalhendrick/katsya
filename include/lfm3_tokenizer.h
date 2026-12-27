#ifndef LFM3_TOKENIZER_H
#define LFM3_TOKENIZER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "lfm3_gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t   n_vocab;
    int32_t   bos_id;
    int32_t   eos_id;
    int32_t   pad_id;
    int32_t   im_start_id;
    int32_t   im_end_id;
    int32_t   eot_id;          /* Llama-3 <|eot_id|> */
    int32_t   think_start_id;
    int32_t   think_end_id;
    int32_t   max_digit_chunk; /* 3 for lfm2/llama3 (\p{N}{1,3}), 1 for qwen2 (\p{N}) */

    char    **vocab;        /* Raw GPT-2 token strings (null-terminated) */
    uint32_t *vocab_len;
    int32_t  *token_type;   /* 1=normal, 3=control/special, 4=user-defined */
    char    **decoded;      /* Decoded raw UTF-8/byte strings */
    uint32_t *decoded_len;

    /* Special tokens sorted by descending length for longest-match scanning */
    int32_t  *special_ids;
    int32_t   n_special;

    /* Hash table: token_str -> token_id */
    uint32_t  tok_hash_cap;
    int32_t  *tok_hash;

    /* Hash table: (left_id, right_id) -> merge rank (lower = higher priority) */
    uint32_t  merge_hash_cap;
    uint64_t *merge_keys;
    int32_t  *merge_ranks;

    /* GPT-2 byte <-> UTF-8 encoded codepoint mapping */
    char      byte_to_utf8[256][4];
    uint8_t   byte_to_utf8_len[256];
} lfm3_tokenizer_t;

int  lfm3_tokenizer_init(lfm3_tokenizer_t *tok, const gguf_file_t *g);
void lfm3_tokenizer_free(lfm3_tokenizer_t *tok);

/* Encode UTF-8 string into token IDs. Returns number of tokens written, or -1 on error. */
int  lfm3_tokenize(const lfm3_tokenizer_t *tok, const char *text, size_t text_len,
                   int32_t *out_ids, int max_ids, bool parse_special);

/* Decode a single token ID into raw bytes (pointer valid for lifetime of tokenizer). */
const char *lfm3_token_to_bytes(const lfm3_tokenizer_t *tok, int32_t id, size_t *out_len);

/* Decode token sequence into newly malloc'd null-terminated string. */
char *lfm3_detokenize(const lfm3_tokenizer_t *tok, const int32_t *ids, int n_ids, bool skip_special);

#ifdef __cplusplus
}
#endif

#endif /* LFM3_TOKENIZER_H */
