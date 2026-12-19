/* jxl_internal.h -- every cross-module declaration of the C JPEG XL decoder.
 *
 * One header for the whole library (djvudec convention): every source file
 * includes just this one. Sections below mirror the modules:
 *   core / bitread / container / headers / icc / coding / modular / frame /
 *   vardct / dct / filter / color / render / debug
 */
#ifndef JXL_INTERNAL_H
#define JXL_INTERNAL_H

#include "jxl.h"

#include <stdarg.h>
#include <string.h>

/* ===================================================================== */
/* core                                                                   */
/* ===================================================================== */

struct jxl_ctx {
    jxl_alloc_cb alloc;
    jxl_free_cb free_cb;
    jxl_error_cb error;
    void *user;

    int bgr;                 /* emit B,G,R[,A] instead of R,G,B[,A] */
    int keep_orientation;    /* skip the EXIF-style orientation fixup */
    int srgb_output;         /* encode linear-light output as sRGB */
    /* Cooperative abort (jxl_request_abort). abort_epoch is bumped from any
       thread; render_epoch is the value a render started with, set by
       jxl_render_begin on the thread doing the render. A ctx renders on one
       thread at a time, so render_epoch needs no synchronization. */
    volatile long abort_epoch;
    long render_epoch;
};

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
static inline long jxl_epoch_load(volatile long *p) {
    return _InterlockedCompareExchange(p, 0, 0);
}
static inline void jxl_epoch_bump(volatile long *p) { _InterlockedIncrement(p); }
#else
static inline long jxl_epoch_load(volatile long *p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
static inline void jxl_epoch_bump(volatile long *p) {
    __atomic_fetch_add(p, 1, __ATOMIC_RELEASE);
}
#endif

/* Called at the start of each public render entry point: aborts requested
   before this moment don't affect the render. */
static inline void jxl_render_begin(jxl_ctx *ctx) {
    ctx->render_epoch = jxl_epoch_load(&ctx->abort_epoch);
}

/* Non-zero once jxl_request_abort was called after jxl_render_begin. Checked
   between frames and between LF / pass groups. */
static inline int jxl_aborted(jxl_ctx *ctx) {
    return jxl_epoch_load(&ctx->abort_epoch) != ctx->render_epoch;
}

void *jxl_malloc(jxl_ctx *ctx, size_t size);
void *jxl_calloc(jxl_ctx *ctx, size_t count, size_t size);
void *jxl_realloc_array(jxl_ctx *ctx, void *ptr, size_t old_count,
                        size_t new_count, size_t size);
void jxl_free(jxl_ctx *ctx, void *ptr);

void jxl_errorf(jxl_ctx *ctx, jxl_severity sev, const char *fmt, ...);

#define JXL_ERR(ctx, ...)  jxl_errorf((ctx), JXLDEC_SEVERITY_ERROR, __VA_ARGS__)

/* Overflow-checked multiply for allocation sizes. Returns 0 on overflow. */
int jxl_size_mul(size_t a, size_t b, size_t *out);

/* 1 when the CPU has AVX2 *and* the OS saves YMM state. Cached after the
   first call. -DJXL_NO_AVX2 makes it always 0, which is how the AVX2 and
   SSE2 paths are diffed against each other. */
int jxl_has_avx2(void);

/* FMA is a separate CPUID feature from AVX2. It is used only by kernels that
   explicitly opt into fused rounding; keeping it separate prevents clang's
   fp-contract pass from changing the arithmetic in the other AVX2 paths. */
int jxl_has_avx2_fma(void);

/* AArch64 Advanced SIMD with vector floating-point division. */
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(JXL_NO_NEON)
#define JXL_HAVE_NEON 1
#include <arm_neon.h>
#endif

/* AVX2 kernels sit beside their SSE2 twins in the same translation unit so
   the dist/ amalgamation stays one file. MSVC needs nothing; clang and gcc
   need the target attribute per function. */
#if defined(__clang__) || defined(__GNUC__)
/* Note "avx2" and not "avx2,fma". Adding fma here would not just permit an
   explicit _mm256_fmadd_ps -- clang defaults to -ffp-contract=on, so it would
   also let it fuse the written-out multiply-then-add pairs in the spline, DCT
   and EPF kernels, which are spelled that way precisely so they round like
   their scalar twins. Measured: FMA in the upsample kernel bought ~0-1.5%
   (that loop is load-bound, not FLOP-bound) and cost cross-machine
   reproducibility, so the plain AVX2 kernels do not use it. The few that do
   -- the DCT, the dequantiser and EPF pass 1 -- are marked
   JXL_TARGET_AVX2_FMA one by one and selected with jxl_has_avx2_fma();
   those are not bit-identical to their scalar twins. */
#define JXL_TARGET_AVX2 __attribute__((target("avx2")))
#define JXL_TARGET_AVX2_FMA __attribute__((target("avx2,fma")))
#else
#define JXL_TARGET_AVX2
#define JXL_TARGET_AVX2_FMA
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define JXL_ALIGN32 __declspec(align(32))
#else
#define JXL_ALIGN32 __attribute__((aligned(32)))
#endif

#define JXL_MIN(a, b) ((a) < (b) ? (a) : (b))
#define JXL_MAX(a, b) ((a) > (b) ? (a) : (b))

/* ===================================================================== */
/* bitread -- LSB-first bit reader (jxl_br)                                */
/* ===================================================================== */

typedef struct {
    const uint8_t *data;   /* whole buffer                                */
    size_t len;            /* bytes in data                               */
    size_t byte_pos;       /* next byte to pull into buf                  */
    uint64_t buf;          /* bit buffer, LSB = next bit                  */
    int nbits;             /* valid bits in buf                           */
    int err;               /* sticky: 1 once a read ran past the end      */
} jxl_br;

/* Bytes pulled into the buffer minus the bits still there. Keeping this
   derived avoids a load/add/store on every entropy symbol. */
static inline size_t jxl_br_bits_read(const jxl_br *br) {
    return br->byte_pos * 8 - (size_t)br->nbits;
}

/* Seeds for the component fuzz targets (test/fuzz_icc.c, fuzz_entropy.c,
   fuzz_modular.c). Their inputs are bitstreams that start mid-byte inside a
   codestream, which no chunk extractor can cut out; built with
   -DJXL_FUZZ_SEEDS, each component's entry instead reports the bit at which
   its input starts and the parameters it was called with, and
   test/fuzz_seeds.c writes those out as seeds while decoding the corpus.
   Every other build compiles this to nothing. */
enum { JXL_SEED_ICC = 0, JXL_SEED_ENTROPY = 1, JXL_SEED_MODULAR = 2 };
#ifdef JXL_FUZZ_SEEDS
void jxl_fuzz_seed(int kind, const jxl_br *br, size_t bitpos,
                   const uint8_t *param, size_t param_len);
#define JXL_FUZZ_SEED(kind, br, bitpos, param, len) \
    jxl_fuzz_seed(kind, br, bitpos, param, len)
#else
#define JXL_FUZZ_SEED(kind, br, bitpos, param, len) ((void)0)
#endif

void jxl_br_init(jxl_br *br, const uint8_t *data, size_t len);
void jxl_br_refill(jxl_br *br);
/* peek / consume / read are defined inline further down, after the inline
   macro -- they are the hot three and need to inline into the entropy
   decoders. */
void jxl_br_skip(jxl_br *br, size_t n);
int jxl_br_bool(jxl_br *br);
uint32_t jxl_br_u32(jxl_br *br, uint32_t c0, int n0, uint32_t c1, int n1,
                    uint32_t c2, int n2, uint32_t c3, int n3);
uint64_t jxl_br_u64(jxl_br *br);
float jxl_br_f16(jxl_br *br);
uint32_t jxl_br_enum(jxl_br *br);
void jxl_br_zero_pad_to_byte(jxl_br *br);
/* Reposition to an absolute byte offset in the underlying buffer. */
void jxl_br_seek_byte(jxl_br *br, size_t byte_off);

/* jxl_br_u32 takes four (offset, nbits) alternatives; the value is
   offset + u(nbits), and nbits == 0 means the alternative is the constant. */

/* floor(log2(v)) for v >= 1. The Modular weighted predictor needs five of
   these per sample, and doing them as `while (v > 1) { v >>= 1; n++; }` was
   37% of a Modular decode -- a loop of up to 27 iterations where the machine
   has an instruction. Same value, so the output is unchanged. */
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define JXL_INLINE_HINT __forceinline
#elif defined(__clang__) || defined(__GNUC__)
#define JXL_INLINE_HINT inline __attribute__((always_inline))
#else
#define JXL_INLINE_HINT
#endif

/* The bit reader's hot three. Every entropy-decoded symbol goes through peek
   and consume, so they live here rather than in bitread.c: a -vs profile of a
   prefix-coded Modular file had jxl_br_peek showing up as its own 4.4% call
   next to pfx_read's 22.3%, against libjxl doing its entire Modular decode in
   25.6%.

   The refill is also conditional now. It used to run on every peek, loading
   eight bytes and OR-ing them in even when the buffer already held 56 bits --
   which cost a load and a shift per symbol and bought nothing. Peeking n bits
   reads only the low n of the buffer, and a refill only ever adds bits above
   position nbits, so skipping it while nbits >= n returns the identical
   value. When the stream really is short the refill still runs and consume
   still sets the sticky error, exactly as before. */
static JXL_INLINE_HINT uint32_t jxl_br_peek(jxl_br *br, int n) {
    if (br->nbits < n) jxl_br_refill(br);
    if (n == 0) return 0;
    return (uint32_t)(br->buf & ((n == 64) ? ~(uint64_t)0
                                           : (((uint64_t)1 << n) - 1)));
}

static JXL_INLINE_HINT void jxl_br_consume(jxl_br *br, int n) {
    if (br->nbits < n) {
        /* Ran off the end: report the failure and stop advancing. */
        br->err = 1;
        br->buf = 0;
        br->nbits = 0;
        return;
    }
    br->nbits -= n;
    br->buf >>= n;
}

static JXL_INLINE_HINT uint32_t jxl_br_read(jxl_br *br, int n) {  /* n <= 32 */
    uint32_t v;
    if (n <= 0) return 0;
    v = jxl_br_peek(br, n);
    jxl_br_consume(br, n);
    return br->err ? 0 : v;
}

static inline uint32_t jxl_floor_log2_u64(uint64_t v) {
#if defined(_MSC_VER) && !defined(__clang__) && defined(_WIN64)
    unsigned long idx;
    _BitScanReverse64(&idx, v);
    return (uint32_t)idx;
#elif defined(_MSC_VER) && !defined(__clang__)
    /* _BitScanReverse64 is x64/ARM64-only; on x86 use two 32-bit BSRs. */
    unsigned long idx;
    if ((uint32_t)(v >> 32)) {
        _BitScanReverse(&idx, (unsigned long)(v >> 32));
        return (uint32_t)idx + 32u;
    }
    _BitScanReverse(&idx, (unsigned long)v);
    return (uint32_t)idx;
#elif defined(__clang__) || defined(__GNUC__)
    return 63u - (uint32_t)__builtin_clzll(v);
#else
    uint32_t n = 0;
    while (v > 1) { v >>= 1; n++; }
    return n;
#endif
}

static inline int32_t jxl_unpack_signed(uint32_t u) {
    return (int32_t)((u >> 1) ^ (~(u & 1) + 1));
}

/* ===================================================================== */
/* container -- ISOBMFF box parsing                                       */
/* ===================================================================== */

typedef struct {
    uint8_t *cs;        /* codestream bytes                               */
    size_t cs_len;
    int cs_owned;       /* 1 when cs must be freed (concatenated jxlp)    */
} jxl_container;

int jxl_container_parse(jxl_ctx *ctx, const uint8_t *data, size_t len,
                        jxl_container *out);
void jxl_container_free(jxl_ctx *ctx, jxl_container *c);

/* ===================================================================== */
/* headers -- SizeHeader / ImageMetadata / ColourEncoding                 */
/* ===================================================================== */

typedef enum {
    JXL_EC_ALPHA = 0,
    JXL_EC_DEPTH = 1,
    JXL_EC_SPOT = 2,
    JXL_EC_SELECTION_MASK = 3,
    JXL_EC_BLACK = 4,
    JXL_EC_CFA = 5,
    JXL_EC_THERMAL = 6,
    JXL_EC_NON_OPTIONAL = 15,
    JXL_EC_OPTIONAL = 16
} jxl_ec_type;

typedef struct {
    int float_sample;
    uint32_t bits_per_sample;
    uint32_t exp_bits;
} jxl_bit_depth;

typedef struct {
    jxl_ec_type type;
    jxl_bit_depth bit_depth;
    uint32_t dim_shift;
    int alpha_associated;    /* JXL_EC_ALPHA                              */
    float spot[4];           /* JXL_EC_SPOT: r,g,b,solidity               */
} jxl_ec_info;

typedef enum {
    JXL_WP_D65 = 1,
    JXL_WP_CUSTOM = 2,
    JXL_WP_E = 10,
    JXL_WP_DCI = 11
} jxl_white_point;

typedef enum {
    JXL_PRIMARIES_SRGB = 1,
    JXL_PRIMARIES_CUSTOM = 2,
    JXL_PRIMARIES_2100 = 9,
    JXL_PRIMARIES_P3 = 11
} jxl_primaries;

typedef enum {
    JXL_TF_709 = 1,
    JXL_TF_UNKNOWN = 2,
    JXL_TF_LINEAR = 8,
    JXL_TF_SRGB = 13,
    JXL_TF_PQ = 16,
    JXL_TF_DCI = 17,
    JXL_TF_HLG = 18
} jxl_transfer_function;

typedef struct {
    int want_icc;
    jxl_color_space colour_space;
    jxl_white_point white_point;
    float white_xy[2];
    jxl_primaries primaries;
    float prim_xy[6];        /* red x,y green x,y blue x,y                */
    int tf_have_gamma;
    uint32_t tf_gamma;       /* gamma * 1e7 (inverse gamma)               */
    jxl_transfer_function tf;
} jxl_colour_encoding;

typedef struct {
    float intensity_target;
} jxl_tone_mapping;

typedef struct {
    uint32_t tps_numerator;
    uint32_t tps_denominator;
    int have_timecodes;
} jxl_animation_header;

typedef struct {
    uint32_t width, height;
} jxl_size_header;

typedef struct {
    uint32_t orientation;         /* 1..8                                 */
    int have_intr_size;
    jxl_size_header intrinsic;
    int have_preview;
    jxl_size_header preview;
    int have_animation;
    jxl_animation_header animation;

    jxl_bit_depth bit_depth;
    uint32_t num_extra;
    jxl_ec_info *ec_info;
    int alpha_index;              /* index into ec_info, or -1            */

    int xyb_encoded;
    jxl_colour_encoding colour;
    jxl_tone_mapping tone_mapping;

    float opsin_inv[9];           /* row-major 3x3                        */
    float opsin_bias[3];
    float quant_bias[3];
    float quant_bias_numerator;

    float up2[15], up4[55], up8[210];
} jxl_image_metadata;

/* Parses the 0xFF 0x0A signature, SizeHeader and ImageMetadata. */
/* A length-prefixed UTF-8 name; NULL when empty. Caller frees. */
void jxl_skip_name(jxl_br *br);
int jxl_read_image_header(jxl_ctx *ctx, jxl_br *br, jxl_size_header *size,
                          jxl_image_metadata *meta);
void jxl_image_metadata_free(jxl_ctx *ctx, jxl_image_metadata *meta);

/* Applies the orientation field to a (w,h) pair. */
void jxl_apply_orientation_dims(uint32_t orientation, uint32_t w, uint32_t h,
                                uint32_t *ow, uint32_t *oh);

extern const float jxl_default_up2[15];
extern const float jxl_default_up4[55];
extern const float jxl_default_up8[210];

/* ===================================================================== */
/* icc -- compressed ICC profile                                          */
/* ===================================================================== */

int jxl_read_icc(jxl_ctx *ctx, jxl_br *br, uint8_t **out, size_t *out_len);

/* ===================================================================== */
/* coding -- entropy decoding (prefix codes, ANS, LZ77, context maps)      */
/* ===================================================================== */

/* Number of bits needed to represent x (0 for x == 0). */
uint32_t jxl_bitlen(uint32_t x);

typedef struct {
    /* symbol/sub-table offset in bits 0..15, code length/sub-table mask in
       bits 16..23, and the nested-table flag in bit 24. */
    uint32_t bits;
} jxl_pfx_entry;

typedef struct {
    jxl_pfx_entry *root;
    jxl_pfx_entry *sub;
    int root_bits;
    uint32_t root_mask;
    int single_symbol;   /* >= 0 when the code has exactly one symbol */
} jxl_pfx_hist;

typedef struct {
    uint8_t alias_symbol;
    uint8_t alias_cutoff;
    uint16_t dist;
    uint32_t alias;  /* offset in high 16 bits, frequency in low 16 */
} jxl_ans_bucket;

typedef struct {
    jxl_ans_bucket *buckets;
    uint32_t log_bucket_size;
    uint32_t bucket_mask;
} jxl_ans_hist;

typedef struct {
    uint32_t split_exponent;
    uint32_t split;
    uint32_t msb_in_token;
    uint32_t lsb_in_token;
} jxl_int_config;

typedef struct {
    jxl_ctx *ctx;
    uint8_t *clusters;        /* num_dist entries -> cluster index */
    uint32_t num_dist;
    uint32_t num_clusters;
    jxl_int_config *configs;  /* per cluster */
    int use_prefix;
    jxl_pfx_hist *pfx;        /* per cluster (prefix codes) */
    jxl_ans_hist ans;         /* all clusters share the bucket geometry */
    uint32_t state;           /* ANS state */

    int lz77_enabled;
    uint32_t min_symbol;
    uint32_t min_length;
    jxl_int_config lz_len_conf;
    uint32_t *window;         /* 1 << 20 entries, allocated on first use */
    uint32_t num_to_copy;
    uint32_t copy_pos;
    uint32_t num_decoded;

    int err;
} jxl_dec;

int jxl_dec_init(jxl_ctx *ctx, jxl_dec *dec, jxl_br *br, uint32_t num_dist);
void jxl_dec_begin(jxl_dec *dec, jxl_br *br);
void jxl_dec_free(jxl_dec *dec);
uint32_t jxl_dec_read(jxl_dec *dec, jxl_br *br, uint32_t ctx_idx);
/* Same, but the caller already resolved the context to a cluster (the MA
   tree stores cluster indices directly in its leaves). */
uint32_t jxl_dec_read_clustered(jxl_dec *dec, jxl_br *br, uint32_t cluster,
                                uint32_t dist_multiplier);
/* One ANS symbol. In the header so a sample loop that stays on one cluster
   can keep the state in a register across samples instead of going through
   dec->state and two calls for each. */
static JXL_INLINE_HINT uint32_t jxl_ans_read_symbol(const jxl_ans_hist *h,
                                                    uint32_t cluster,
                                                    jxl_br *br,
                                                    uint32_t *state) {
    uint32_t idx = *state & 0xfff;   /* the 12-bit ANS table position */
    uint32_t i = idx >> h->log_bucket_size;
    uint32_t pos = idx & h->bucket_mask;
    /* Each cluster spans 4096 positions. Index the shared array directly. */
    uint32_t bucket = ((cluster << 12) | idx) >> h->log_bucket_size;
    const jxl_ans_bucket *b = &h->buckets[bucket];
    int map_to_alias = pos >= b->alias_cutoff;
    uint32_t symbol = map_to_alias ? b->alias_symbol : i;
    /* The primary frequency zero-extends to an entry with offset zero. */
    uint32_t entry = map_to_alias ? b->alias : b->dist;
    uint32_t offset = (entry >> 16) + pos;
    uint32_t dist = entry & 0xffffu;
    uint32_t next_state = (*state >> 12) * dist + offset;

    if (next_state < (1u << 16)) {
        next_state = (next_state << 16) | jxl_br_peek(br, 16);
        jxl_br_consume(br, 16);
    }
    *state = next_state;
    return symbol;
}
/* jxl_br_refill for a bit reader a hot loop holds in registers: the loop
   copies a jxl_br's byte_pos, buf and nbits into three scalar locals and
   passes their addresses only to inline helpers, so they never escape. Not a
   local jxl_br: MSVC splits one only partly, and reloading the half it keeps
   in memory as one 16-byte load, after two narrower stores, defeats store
   forwarding -- a stall on every symbol. Only the fast case: in a stream's
   last 8 bytes it does nothing, and the loop, finding too few bits, falls
   back to the jxl_br functions on the synced jxl_br. */
static JXL_INLINE_HINT void jxl_rbr_refill(const uint8_t *data, size_t len,
                                           size_t *pos, uint64_t *buf,
                                           int *nbits) {
    uint64_t bits;
    if (*pos + 8 > len) return;
    memcpy(&bits, data + *pos, sizeof(bits));
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    bits = __builtin_bswap64(bits);
#endif
    *buf |= bits << *nbits;
    *pos += (size_t)((63 - *nbits) >> 3);
    *nbits |= 56;
}
/* The hybrid-uint tail of a token that is not its own value. */
uint32_t jxl_dec_hybrid_uint(jxl_br *br, const jxl_int_config *cfg,
                             uint32_t token);
/* Literal-only entropy streams avoid the general LZ77 state machine. */
uint32_t jxl_dec_read_clustered_no_lz77(jxl_dec *dec, jxl_br *br,
                                        uint32_t cluster);
/* Fast path for prefix-coded LZ77 streams whose distance histogram is the
   constant one. The caller keeps the last value and remaining run, avoiding
   the general 4 MB history window. */
int jxl_dec_is_prefix_rle1(const jxl_dec *dec);
uint32_t jxl_dec_read_prefix_rle1(jxl_dec *dec, jxl_br *br, uint32_t cluster,
                                  uint32_t *last, uint32_t *run, int *have);

/* jxl_dec_read_prefix_rle1 for the effort-1 loop, on a bit reader held in
   registers (jxl_rbr_refill). A symbol takes at most 46 bits -- a code of at
   most 15 plus at most 31 raw bits -- so one refill when fewer remain covers
   it and nothing after it is checked, as in libjxl's
   ReadHybridUintClusteredHuffRleOnly. Returns 0 without consuming anything
   when it cannot guarantee that (the last 8 bytes of the buffer) or when the
   symbol is an error; the caller then takes jxl_dec_read_prefix_rle1, which
   decodes the same symbol and reports the error. */
static JXL_INLINE_HINT int jxl_dec_read_prefix_rle1_fast(
    const jxl_dec *dec, const jxl_pfx_hist *h, const uint8_t *data,
    size_t data_len, size_t *pos, uint64_t *bufp, int *nbitsp,
    uint32_t *last, uint32_t *run, int *have) {
    uint64_t buf;
    int nbits;
    uint32_t e, token, nb, len;
    if (*nbitsp < 46) {
        jxl_rbr_refill(data, data_len, pos, bufp, nbitsp);
        if (*nbitsp < 46) return 0;
    }
    buf = *bufp;
    nbits = *nbitsp;
    e = h->root[buf & h->root_mask].bits;
    if (e >> 24) {
        e = h->sub[(e & 0xffff) +
                   ((uint32_t)(buf >> h->root_bits) & ((e >> 16) & 0xff))].bits;
    }
    len = (e >> 16) & 0xff;
    token = e & 0xffff;
    buf >>= len;
    if (token >= dec->min_symbol) {
        const jxl_int_config *cfg = &dec->lz_len_conf;
        uint32_t n;
        if (!*have) return 0;
        token -= dec->min_symbol;
        if (token < cfg->split) {
            n = token;
            nb = 0;
        } else {
            nb = (cfg->split_exponent + token - cfg->split) & 31;
            n = (1u << nb) | ((uint32_t)buf & ((1u << nb) - 1));
        }
        if (n > 0xffffffffu - dec->min_length) return 0;
        *run = n + dec->min_length - 1;
    } else if (token == 0) {
        nb = 0;
        *last = 0;
        *have = 1;
    } else {
        nb = (token - 1) & 31;
        *last = (1u << nb) | ((uint32_t)buf & ((1u << nb) - 1));
        *have = 1;
    }
    *bufp = buf >> nb;
    *nbitsp = nbits - (int)(len + nb);
    return 1;
}
int jxl_dec_finalize(jxl_dec *dec);

int jxl_read_clusters(jxl_ctx *ctx, jxl_br *br, uint32_t num_dist,
                      uint8_t *clusters, uint32_t *num_clusters_out);
int jxl_read_permutation(jxl_ctx *ctx, jxl_dec *dec, jxl_br *br, uint32_t size,
                         uint32_t skip, uint32_t *out);

/* ===================================================================== */
/* modular -- MA trees, predictors, transforms, channel decoding           */
/* ===================================================================== */

typedef struct {
    uint32_t p1, p2, p3a, p3b, p3c, p3d, p3e;
    uint32_t w0, w1, w2, w3;
} jxl_wp_header;

/* Predictor ids, as encoded in MA tree leaves. */
typedef enum {
    JXL_PRED_ZERO = 0,
    JXL_PRED_WEST,
    JXL_PRED_NORTH,
    JXL_PRED_AVG_W_N,
    JXL_PRED_SELECT,
    JXL_PRED_GRADIENT,
    JXL_PRED_SELF_CORRECTING,
    JXL_PRED_NORTH_EAST,
    JXL_PRED_NORTH_WEST,
    JXL_PRED_WEST_WEST,
    JXL_PRED_AVG_W_NW,
    JXL_PRED_AVG_N_NW,
    JXL_PRED_AVG_N_NE,
    JXL_PRED_AVG_ALL
} jxl_predictor;

/* The binary MA tree as decoded. It is kept after the flat form is built so
   that the flat form can be rebuilt per channel with the tests on properties
   0 and 1 folded away -- see ma_specialize.
   Only one child index is stored: the rebuild in jxl_ma_config_read feeds a
   FIFO with strictly decreasing indices and pops two per decision node, so
   the children are always neighbours with the right one second. `child` is
   the left child and `child + 1` the right; jxl_ma_config_read rejects a tree
   where that does not hold. For a leaf, `child` indexes into the leaf list. */
typedef struct {
    int32_t property;     /* -1 marks a leaf */
    int32_t value;
    uint32_t child;
} jxl_ma_node;

/* What a leaf carries: the predictor to run and how to scale its residual. */
typedef struct {
    int32_t offset;
    uint32_t multiplier;
    uint8_t cluster;
    uint8_t predictor;
} jxl_ma_leaf;

/* The walked form. Decoding a sample is one root-to-leaf walk, and the walk
   is bound by the length of its chain of dependent loads, not by arithmetic
   and not by the size of the array (padding a node from 12 to 20 bytes costs
   nothing measurable). Average leaf depth is 16.7 on flower_alpha.lm_d1, so a
   node-per-level walk serialises ~17 loads per sample.

   So each entry holds *two* levels: its own test, plus the test at whichever
   child that first test selects. One load then advances two levels, which
   halves the chain. The four grandchildren sit contiguously at `child + 0..3`
   in the order LL, LR, RL, RR, so the second level picks `child + 2*o0 + o1`.
   A leaf carries its payload inline rather than pointing into a side array,
   which removes the last indirection at the end of every walk.

   When a child is a leaf there is no test to put in prop1/prop2. That slot
   gets property 0 (the channel index, always cheap and always defined) with
   a split of INT32_MAX so the comparison is unconditionally false, and both
   of its grandchild slots hold that same leaf. */
typedef struct {
    int32_t property;         /* -1 marks a leaf */
    union {
        struct {
            int32_t split0;
            int32_t split1, split2;  /* tests at the two children */
            uint32_t child;          /* base of LL, LR, RL, RR  */
            int16_t prop1, prop2;    /* properties at the two children */
        } dec;
        jxl_ma_leaf leaf;
    } u;
} jxl_ma_flat;

typedef struct {
    jxl_ma_flat *flat;
    uint32_t nflat;
    /* The binary tree the flat form was built from, retained so a channel can
       rebuild it with the constant tests folded out. */
    jxl_ma_node *raw;
    uint32_t nraw, root;
    jxl_ma_leaf *leaves;
    /* Cached WP-error lookup tables, built lazily and only when no node tests
       the channel or stream index -- then they are the same for every channel
       of every stream, and the leaf pointers into `flat` stay valid. The
       compact cluster table is present only when all leaves use identity WP. */
    const jxl_ma_leaf **wp_lut;
    uint8_t *wp_cluster_lut;
    jxl_dec dec;          /* histograms for the sample stream */
    int valid;
} jxl_ma_config;

int jxl_ma_config_read(jxl_ctx *ctx, jxl_br *br, jxl_ma_config *ma,
                       size_t node_limit);
void jxl_ma_config_free(jxl_ctx *ctx, jxl_ma_config *ma);

/* A channel: a view (pointer + stride) into some owning buffer. */
typedef struct {
    int32_t *data;
    size_t stride;         /* in int32_t units */
    uint32_t w, h;
    int hshift, vshift;
    uint32_t ow, oh;       /* size before the shift was applied */
} jxl_mchan;

typedef struct {
    int horizontal, in_place;
    uint32_t begin_c, num_c;
} jxl_sq_param;

typedef struct {
    int kind;              /* 0 = RCT, 1 = palette, 2 = squeeze */
    uint32_t begin_c;
    uint32_t rct_type;
    uint32_t num_c, nb_colours, nb_deltas;
    uint8_t d_pred;
    jxl_sq_param *sp;
    uint32_t nsp;
    /* palette runtime state */
    int32_t *pal_buf;      /* nb_colours * num_c, owned */
    jxl_mchan *saved;      /* member channels removed from the list */
    uint32_t nsaved;
} jxl_transform;

typedef struct {
    jxl_mchan *chans;
    uint32_t n;
    uint32_t cap;
    uint32_t nb_meta;
} jxl_chanlist;

typedef struct {
    int use_global_tree;
    jxl_wp_header wp;
    uint32_t ntransforms;
    jxl_transform *transforms;
} jxl_modular_header;

/* Declared channel geometry, before any transform. */
typedef struct {
    uint32_t w, h;
    int hshift, vshift;
} jxl_mchan_spec;

typedef struct {
    jxl_ctx *ctx;
    jxl_modular_header header;
    jxl_ma_config *ma;         /* global config, or &local */
    jxl_ma_config local;
    int has_local;
    uint32_t bit_depth;

    jxl_mchan *base;           /* declared channels, each owning a buffer */
    uint32_t nbase;
    int32_t **bufs;
    uint32_t nbufs;
} jxl_modular;

/* Reads the modular header (transforms + optional local MA tree) and
   allocates the declared channels. nspecs == 0 makes an empty image. */
int jxl_modular_init(jxl_ctx *ctx, jxl_modular *m, jxl_br *br,
                     const jxl_mchan_spec *specs, uint32_t nspecs,
                     jxl_ma_config *global_ma, uint32_t bit_depth);
/* Same, but over channel views that already exist (a group's sub-stream). */
int jxl_modular_init_over(jxl_ctx *ctx, jxl_modular *m, jxl_br *br,
                          const jxl_mchan *chans, uint32_t nchans,
                          jxl_ma_config *global_ma, uint32_t bit_depth);
void jxl_modular_free(jxl_ctx *ctx, jxl_modular *m);

/* Applies every transform to the channel list, producing the list of
   channels that are actually coded. */
int jxl_modular_transform_channels(jxl_ctx *ctx, jxl_modular *m,
                                   jxl_chanlist *cl);
/* Undoes every transform, writing back into the declared channels. */
int jxl_modular_inverse(jxl_ctx *ctx, jxl_modular *m, jxl_chanlist *cl);

/* Decodes one modular stream into the given channel list. */
int jxl_modular_decode(jxl_ctx *ctx, jxl_modular *m, jxl_chanlist *cl,
                       jxl_br *br, uint32_t stream_idx);

void jxl_chanlist_free(jxl_ctx *ctx, jxl_chanlist *cl);
int jxl_chanlist_push(jxl_ctx *ctx, jxl_chanlist *cl, const jxl_mchan *ch);

/* ===================================================================== */
/* frame -- frame header, restoration filters, table of contents          */
/* ===================================================================== */

typedef enum {
    JXL_FRAME_REGULAR = 0,
    JXL_FRAME_LF = 1,
    JXL_FRAME_REFERENCE_ONLY = 2,
    JXL_FRAME_SKIP_PROGRESSIVE = 3
} jxl_frame_type;

typedef enum {
    JXL_ENC_VARDCT = 0,
    JXL_ENC_MODULAR = 1
} jxl_encoding;

/* FrameHeader flags */
#define JXL_FF_NOISE                    0x01
#define JXL_FF_PATCHES                  0x02
#define JXL_FF_SPLINES                  0x10
#define JXL_FF_USE_LF_FRAME             0x20
#define JXL_FF_SKIP_ADAPTIVE_LF_SMOOTH  0x80

typedef enum {
    JXL_BLEND_REPLACE = 0,
    JXL_BLEND_ADD = 1,
    JXL_BLEND_BLEND = 2,
    JXL_BLEND_MULADD = 3,
    JXL_BLEND_MUL = 4
} jxl_blend_mode;

typedef struct {
    jxl_blend_mode mode;
    uint32_t alpha_channel;
    int clamp;
    uint32_t source;
} jxl_blending_info;

typedef struct {
    int enabled;
    float weights[3][2];
} jxl_gabor;

typedef struct {
    int enabled;
    uint32_t iters;
    float sharp_lut[8];
    float channel_scale[3];
    float quant_mul;
    float pass0_sigma_scale;
    float pass2_sigma_scale;
    float border_sad_mul;
    float sigma_for_modular;
} jxl_epf;

/* Numerator of the EPF inverse-sigma map. Keep the per-block division at
   metadata merge time; the filter then only multiplies this already-scaled
   inverse by its per-pass and block-border factors. */
#define JXL_EPF_INV_SIGMA_NUM \
    (6.6f * (0.70710678118654752f - 1.0f))

typedef struct {
    uint32_t num_passes;
    uint32_t num_ds;
    uint32_t shift[16];
    uint32_t downsample[8];
    uint32_t last_pass[8];
} jxl_passes;

typedef struct {
    jxl_frame_type frame_type;
    jxl_encoding encoding;
    uint64_t flags;
    int do_ycbcr;
    int encoded_color_channels;
    uint32_t jpeg_upsampling[3];
    uint32_t upsampling;
    uint32_t *ec_upsampling;      /* num_extra entries */
    uint32_t group_size_shift;
    uint32_t x_qm_scale, b_qm_scale;
    jxl_passes passes;
    uint32_t lf_level;
    int have_crop;
    int32_t x0, y0;
    uint32_t width, height;
    jxl_blending_info blending;
    jxl_blending_info *ec_blending;  /* num_extra entries */
    uint32_t duration;
    int is_last;
    uint32_t save_as_reference;
    int resets_canvas;
    int save_before_ct;
    jxl_gabor gab;
    jxl_epf epf;
} jxl_frame_header;

typedef enum {
    JXL_TOC_ALL = 0,
    JXL_TOC_LF_GLOBAL,
    JXL_TOC_LF_GROUP,
    JXL_TOC_HF_GLOBAL,
    JXL_TOC_GROUP_PASS
} jxl_toc_kind;

typedef struct {
    size_t offset;     /* absolute byte offset into the codestream buffer */
    size_t size;       /* bytes in the section; its reader stops there */
} jxl_toc_entry;

typedef struct {
    jxl_toc_entry *entries;   /* in "original" (semantic) order */
    uint32_t count;
    uint32_t num_lf_groups;
    uint32_t num_groups;
    uint64_t total_size;      /* sum of all section sizes */
    size_t end_off;           /* byte offset just past the TOC */
} jxl_toc;

int jxl_read_frame_header(jxl_ctx *ctx, jxl_br *br, const jxl_size_header *size,
                          const jxl_image_metadata *meta, jxl_frame_header *fh);
void jxl_frame_header_free(jxl_ctx *ctx, jxl_frame_header *fh);
int jxl_read_toc(jxl_ctx *ctx, jxl_br *br, const jxl_frame_header *fh,
                 jxl_toc *toc);
void jxl_toc_free(jxl_ctx *ctx, jxl_toc *toc);
/* Index into toc->entries for a given section. */
uint32_t jxl_toc_index(const jxl_toc *toc, jxl_toc_kind kind, uint32_t pass_idx,
                       uint32_t group_idx);

uint32_t jxl_frame_sample_width(const jxl_frame_header *fh, uint32_t upsampling);
uint32_t jxl_frame_sample_height(const jxl_frame_header *fh, uint32_t upsampling);
uint32_t jxl_frame_color_width(const jxl_frame_header *fh);
uint32_t jxl_frame_color_height(const jxl_frame_header *fh);
uint32_t jxl_frame_group_dim(const jxl_frame_header *fh);
uint32_t jxl_frame_num_groups(const jxl_frame_header *fh);
uint32_t jxl_frame_num_lf_groups(const jxl_frame_header *fh);
uint32_t jxl_frame_groups_per_row(const jxl_frame_header *fh);
uint32_t jxl_frame_lf_groups_per_row(const jxl_frame_header *fh);
/* The VarDCT block grid, rounded up to a whole number of subsampled blocks. */
uint32_t jxl_frame_blocks_w(const jxl_frame_header *fh);
uint32_t jxl_frame_blocks_h(const jxl_frame_header *fh);

/* ===================================================================== */
/* dct                                                                    */
/* ===================================================================== */

/* In-place separable 2D DCT over a w x h block (stride in floats).
   inverse == 0 is the analysis transform, 1 the synthesis transform. */
void jxl_dct_2d(float *data, size_t stride, int w, int h, int inverse);
/* Inverse transform of a block whose only nonzero coefficients are the
   (w/8) x (h/8) LF corner. */
void jxl_idct_2d_lf_only(float *data, size_t stride, int w, int h);
float jxl_scale_f(int c, int logb);

/* ===================================================================== */
/* vardct                                                                 */
/* ===================================================================== */

/* Varblock transform types, in bitstream order. */
typedef enum {
    JXL_TR_DCT8 = 0, JXL_TR_HORNUSS, JXL_TR_DCT2, JXL_TR_DCT4, JXL_TR_DCT16,
    JXL_TR_DCT32, JXL_TR_DCT16X8, JXL_TR_DCT8X16, JXL_TR_DCT32X8,
    JXL_TR_DCT8X32, JXL_TR_DCT32X16, JXL_TR_DCT16X32, JXL_TR_DCT4X8,
    JXL_TR_DCT8X4, JXL_TR_AFV0, JXL_TR_AFV1, JXL_TR_AFV2, JXL_TR_AFV3,
    JXL_TR_DCT64, JXL_TR_DCT64X32, JXL_TR_DCT32X64, JXL_TR_DCT128,
    JXL_TR_DCT128X64, JXL_TR_DCT64X128, JXL_TR_DCT256, JXL_TR_DCT256X128,
    JXL_TR_DCT128X256, JXL_TR_COUNT
} jxl_transform_type;

typedef struct {
    uint32_t global_scale;
    uint32_t quant_lf;
} jxl_quantizer;

typedef struct {
    uint32_t colour_factor;
    float base_correlation_x, base_correlation_b;
    uint32_t x_factor_lf, b_factor_lf;
} jxl_lf_chan_corr;

typedef struct {
    uint32_t nqf;
    uint32_t qf_thresholds[16];
    uint32_t nlf[3];
    int32_t lf_thresholds[3][16];
    uint8_t *block_ctx_map;
    uint32_t block_ctx_map_len;
    uint32_t num_block_clusters;
} jxl_hf_block_ctx;

/* Slots are materialized on demand. The largest is 256x256 floats per
   channel, and a frame typically uses a handful of transform sizes, so
   building all 17 up front dominates the decode of a small image. */
struct jxl_dq_encoding;
typedef struct {
    float *matrix[17][3];
    float *matrix_tr[17][3];
    struct jxl_dq_encoding *enc;   /* 17 parsed, not-yet-built encodings */
} jxl_dequant_matrices;

typedef struct {
    uint16_t *order[13][3];    /* NULL means "use the natural order" */
    jxl_dec dist;
    int have_dist;
} jxl_hf_pass;

/* Per-8x8-block varblock state. dct_select is JXL_BLK_* or a transform id. */
#define JXL_BLK_UNINIT   0xff
#define JXL_BLK_OCCUPIED 0xfe

typedef struct {
    uint8_t dct_select;
    uint8_t hf_nonzero_mask;
    uint8_t hf_transform_mask;
    int32_t hf_mul;
} jxl_block_info;

typedef struct {
    int32_t *x_from_y, *b_from_y;
    uint32_t cfl_w, cfl_h;
    jxl_block_info *block_info;
    uint32_t bw, bh;
    float *epf_sigma;
} jxl_hf_meta;

/* Natural (zig-zag-ish) coefficient orders, materialized on demand. */
typedef struct {
    uint16_t *order[13];
} jxl_natural_orders;

void jxl_natural_orders_free(jxl_ctx *ctx, jxl_natural_orders *no);

void jxl_quantizer_read(jxl_br *br, jxl_quantizer *q);
/* xyb: whether the frame is XYB-encoded, which decides the default Y-to-B
   correlation. */
void jxl_lf_chan_corr_read(jxl_br *br, jxl_lf_chan_corr *c);
/* Per-channel subsampling shifts implied by the frame's jpeg_upsampling. */
void jxl_jpeg_upsampling_shifts(const uint32_t ju[3], int idx, int *hs,
                                int *vs);
/* Doubles a subsampled chroma plane in place along the requested axes. */
void jxl_chroma_upsample(float *p, uint32_t w, uint32_t h, size_t stride,
                         int hs, int vs, uint32_t out_w, uint32_t out_h);
/* (Cb, Y, Cr) -> (R, G, B), in place. */
void jxl_ycbcr_to_rgb(float *cb, float *y, float *cr, size_t n);
/* Grayscale YCbCr: compute only the R/gray plane that output retains. */
void jxl_ycbcr_to_gray(float *gray, const float *y, const float *cr, size_t n);
int jxl_hf_block_ctx_read(jxl_ctx *ctx, jxl_br *br, jxl_hf_block_ctx *bc);
void jxl_hf_block_ctx_free(jxl_ctx *ctx, jxl_hf_block_ctx *bc);

int jxl_dequant_matrices_read(jxl_ctx *ctx, jxl_br *br,
                              jxl_dequant_matrices *dm, uint32_t bit_depth,
                              uint32_t num_lf_groups,
                              jxl_ma_config *global_ma);
void jxl_dequant_matrices_free(jxl_ctx *ctx, jxl_dequant_matrices *dm);
/* Builds the slot serving transform `tr`, if it is not built already. */
int jxl_dequant_matrices_ensure(jxl_ctx *ctx, jxl_dequant_matrices *dm, int tr);

int jxl_hf_pass_read(jxl_ctx *ctx, jxl_br *br, jxl_hf_pass *hp,
                     const jxl_hf_block_ctx *bc, uint32_t num_hf_presets,
                     jxl_natural_orders *no);
void jxl_hf_pass_free(jxl_ctx *ctx, jxl_hf_pass *hp);

/* Decodes one pass group's HF coefficients into three float planes (the
   quantized values are stored as int32 bit patterns). */
typedef struct {
    uint32_t num_hf_presets;
    const jxl_hf_block_ctx *bc;
    jxl_block_info *block_info;
    uint32_t bi_w, bi_h;
    size_t bi_stride;
    uint32_t jpeg_upsampling[3];
    const jxl_mchan *lf_quant[3];   /* NULL when there is no LF image */
    jxl_hf_pass *pass;
    uint32_t coeff_shift;
    jxl_natural_orders *no;
    uint8_t discard_mask;              /* decode entropy, omit coefficient store */
} jxl_hf_coeff_params;

int jxl_write_hf_coeff(jxl_ctx *ctx, jxl_br *br,
                       const jxl_hf_coeff_params *params, float *out[3],
                       size_t stride[3]);

void jxl_hf_meta_free(jxl_ctx *ctx, jxl_hf_meta *m);
int jxl_hf_meta_read(jxl_ctx *ctx, jxl_br *br, jxl_hf_meta *m,
                     uint32_t num_lf_groups, uint32_t lf_group_idx,
                     uint32_t lf_width, uint32_t lf_height,
                     const uint32_t jpeg_upsampling[3], uint32_t bit_depth,
                     jxl_ma_config *global_ma, const jxl_epf *epf,
                     uint32_t quantizer_global_scale);

/* The batched all-DCT8 path (jxl_dequant_dct8_plane + jxl_idct8x8_plane) has
   only AVX2+FMA kernels. They are compiled out by -DJXL_DCT_FORCE_SCALAR and
   -DJXL_VARDCT_FORCE_SCALAR and on a build without SSE2, where the two
   functions are empty stubs -- and jxl_has_avx2_fma() is a *run-time* CPU
   test that knows nothing about that, so the caller checks this as well. */
#if !defined(JXL_DCT_FORCE_SCALAR) && !defined(JXL_VARDCT_FORCE_SCALAR) && \
    (defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64) || \
     (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#define JXL_HAVE_BATCH_DCT8 1
#else
#define JXL_HAVE_BATCH_DCT8 0
#endif

void jxl_copy_lf_dequant(float *dst, size_t dstride, const jxl_mchan *src,
                         const jxl_quantizer *q, float m_lf,
                         int extra_precision);
int jxl_adaptive_lf_smoothing(jxl_ctx *ctx, float *plane[3], uint32_t width,
                              uint32_t height, size_t stride,
                              const float m_lf[3], const jxl_quantizer *q);
void jxl_cfl_lf(float *x, float *y, float *b, uint32_t w, uint32_t h,
                size_t stride, const jxl_lf_chan_corr *corr);
void jxl_cfl_hf(float *cx, float *cy, float *cb, size_t stride, uint32_t gw,
                uint32_t gh, const int32_t *x_from_y, const int32_t *b_from_y,
                uint32_t cfl_stride, const jxl_lf_chan_corr *corr, int skip_x);
void jxl_dequant_varblock(float *coeff, size_t stride, int tr, int32_t hf_mul,
                          int channel, const jxl_dequant_matrices *dm,
                          const jxl_quantizer *q, float qm_scale,
                          float quant_bias, float quant_bias_numerator);
void jxl_dequant_dct8_plane(float *coeff, size_t stride,
                            const jxl_block_info *blocks,
                            uint32_t blocks_w, uint32_t blocks_h,
                            int channel, const jxl_dequant_matrices *dm,
                            const jxl_quantizer *q, float qm_scale,
                            float quant_bias, float quant_bias_numerator);
void jxl_transform_varblock(float *coeff, size_t stride, int tr);
void jxl_transform_varblock_lf_only(float *coeff, size_t stride, int tr);
void jxl_idct8x8_plane(float *data, size_t stride,
                       const jxl_block_info *blocks, int channel,
                       uint32_t blocks_w, uint32_t blocks_h);
void jxl_fill_varblock_lf(float *coeff, size_t stride, int tr,
                          const float *lf, size_t lf_stride, uint32_t lf_x,
                          uint32_t lf_y);

/* ===================================================================== */
/* filter -- gaborish and the edge-preserving filter                      */
/* ===================================================================== */

/* Filters plane[0..nchan-1] in place, each with its own weights. */
int jxl_apply_gabor(jxl_ctx *ctx, float *plane[3], int nchan, uint32_t w,
                    uint32_t h, size_t stride, const float weights[3][2]);
/* gray: plane[0] is a grayscale image that libjxl would filter as three
   identical channels; only plane[0] is read or written, and the result is
   what filtering three identical channels gives. */
int jxl_apply_epf(jxl_ctx *ctx, float *plane[3], int gray, uint32_t w,
                  uint32_t h, size_t stride, const float *sigma,
                  uint32_t sigma_stride, const jxl_epf *epf);

/* ===================================================================== */
/* color -- XYB and transfer functions                                    */
/* ===================================================================== */

void jxl_xyb_to_linear(float *x, float *y, float *b, size_t n,
                       const float opsin_inv[9], const float opsin_bias[3],
                       float intensity_target);
void jxl_linear_to_tf(float *v, size_t n, const jxl_colour_encoding *enc,
                      float intensity_target);
/* The opsin inverse matrix adjusted for the image's primaries/white point
   (and collapsed to luminance weights for grayscale output). */
/* Also returns the luminance weights (the Y row of RGB -> XYZ) of the output
   primaries. */
void jxl_opsin_matrix_for(const jxl_image_metadata *meta, float out[9],
                          float luminances[3]);
void jxl_hlg_inverse_ootf(float *r, float *g, float *b, size_t n,
                          const float luminances[3], float intensity_target);

/* ===================================================================== */
/* patch -- rectangles blended in from a reference frame                  */
/* ===================================================================== */

typedef enum {
    JXL_PATCH_NONE = 0,
    JXL_PATCH_REPLACE,
    JXL_PATCH_ADD,
    JXL_PATCH_MUL,
    JXL_PATCH_BLEND_ABOVE,
    JXL_PATCH_BLEND_BELOW,
    JXL_PATCH_MULADD_ABOVE,
    JXL_PATCH_MULADD_BELOW
} jxl_patch_mode;

typedef struct {
    uint8_t mode;
    uint32_t alpha_channel;
    int clamp;
} jxl_patch_blend;

typedef struct {
    int32_t x, y;
    jxl_patch_blend *blending;   /* num_extra + 1 entries, into the ref's blends */
} jxl_patch_target;

typedef struct {
    uint32_t ref_idx;
    uint32_t x0, y0, width, height;
    jxl_patch_target *targets;
    uint32_t ntargets;
    jxl_patch_blend *blends;     /* ntargets x (num_extra + 1), one allocation */
} jxl_patch_ref;

typedef struct {
    jxl_patch_ref *refs;
    uint32_t n;
} jxl_patches;

int jxl_patches_read(jxl_ctx *ctx, jxl_br *br, const jxl_image_metadata *meta,
                     const jxl_frame_header *fh, jxl_patches *out);
void jxl_patches_free(jxl_ctx *ctx, jxl_patches *p);

/* ===================================================================== */
/* spline -- smooth colored strokes drawn over the frame                  */
/* ===================================================================== */

typedef struct {
    int64_t *px, *py;
    uint32_t npoints;
    int32_t xyb_dct[3][32];
    int32_t sigma_dct[32];
} jxl_quant_spline;

typedef struct {
    jxl_quant_spline *splines;
    uint32_t n;
    int32_t quant_adjust;
} jxl_splines;

int jxl_splines_read(jxl_ctx *ctx, jxl_br *br, const jxl_frame_header *fh,
                     jxl_splines *out);
void jxl_splines_free(jxl_ctx *ctx, jxl_splines *sp);

/* ===================================================================== */
/* noise -- regenerated photon/film noise                                 */
/* ===================================================================== */

typedef struct {
    float lut[8];
} jxl_noise_params;

int jxl_noise_params_read(jxl_br *br, jxl_noise_params *np);

/* ===================================================================== */
/* decode -- frame decoding into float planes                             */
/* ===================================================================== */

typedef struct {
    float *data;
    uint32_t w, h;
    size_t stride;      /* in floats */
    /* A plane that is still the Modular channel it was decoded into: `data`
       is NULL and sample (x, y) is idata[y * istride + x] * iscale. Only a
       frame that goes straight to the output writer is left like this (see
       jxl_frame_state.lazy_int_ok); jxl_fimage_materialize turns it into
       an ordinary float plane for anything else. */
    int32_t *idata;
    size_t istride;
    float iscale;
} jxl_fplane;

/* YCbCr or XYB to the image's colour space, a row at a time. jxl_ct_init
   settles everything that does not depend on the samples (the opsin matrix,
   the output transfer function after jxl_ctx_set_srgb_output). An XYB row is
   two steps because spot colours are mixed in linear light between them;
   for YCbCr the second step does nothing. */
enum { JXL_CT_YCBCR = 1, JXL_CT_XYB = 2 };
typedef struct {
    int mode;
    float opsin[9], luminances[3];
    jxl_colour_encoding enc;
    const jxl_image_metadata *meta;
} jxl_ct;
void jxl_ct_init(jxl_ctx *ctx, const jxl_image_metadata *meta, int ycbcr,
                 jxl_ct *ct);
void jxl_ct_row_linear(const jxl_ct *ct, float *r, float *g, float *b,
                       uint32_t w);
void jxl_ct_row_finish(const jxl_ct *ct, float *r, float *g, float *b,
                       uint32_t w);

/* One decoded frame: color planes first, then the extra channels. Planes
   can differ in size when a channel is subsampled. */
typedef struct {
    jxl_fplane *plane;
    uint32_t nplane;
    uint32_t ncolor;
    uint32_t w, h;      /* the frame's color-plane dimensions */
    /* Work jxl_frame_decode left for the output writer (see
       jxl_frame_state.lazy_int_ok): planes [0, up_nplane) are still at
       1 / (1 << up_shift) resolution, and with ct_pending the colour
       transform has not run either. write_pixels produces such a frame a
       band of rows at a time, so its full-resolution float planes -- 41 MB
       for a 2268x1512 RGB frame, about as costly to fault in as the filter
       is to run -- never exist. jxl_fimage_finish does the work in full, as
       jxl_frame_decode would have, for anything else. */
    uint32_t up_shift;
    uint32_t up_nplane;
    float *up_kernel;
    int ct_pending;
    jxl_ct ct;
    const jxl_image_metadata *defer_meta;
} jxl_fimage;

int jxl_fimage_alloc(jxl_ctx *ctx, jxl_fimage *img, uint32_t nplane);
int jxl_fplane_alloc(jxl_ctx *ctx, jxl_fplane *p, uint32_t w, uint32_t h);
/* Uninitialised variant -- only for callers that write every sample. */
int jxl_fplane_alloc_uninit(jxl_ctx *ctx, jxl_fplane *p, uint32_t w, uint32_t h);
void jxl_fimage_free(jxl_ctx *ctx, jxl_fimage *img);
/* Runs any upsampling and colour transform jxl_frame_decode deferred. */
int jxl_fimage_finish(jxl_ctx *ctx, jxl_fimage *img);
/* The size deferred plane i reaches once upsampled. */
void jxl_fimage_deferred_size(const jxl_fimage *img, uint32_t i, uint32_t *w,
                              uint32_t *h);

/* State carried across the frames of one document: the reference slots a
   frame can blend from, and the low-resolution image an LF frame leaves
   behind for the next frame to use as its LF. */
typedef struct {
    jxl_fimage refs[4];
    int refs_valid[4];
    jxl_fimage lf_image;
    int lf_valid;
    /* Noise is seeded from how many frames have been shown so far. */
    uint32_t visible_frames;
    uint32_t invisible_frames;
    /* Set by the caller for a frame whose planes nothing but the output
       writer will read: integer channels may then be handed over as they
       are instead of being converted to float planes, and upsampling and
       the colour transform left for the writer to do a band at a time. */
    int lazy_int_ok;
    /* Set by the frame walk for a wanted frame whose spot colours belong in
       linear light; jxl_frame_decode mixes them during the XYB transform
       and sets spot_done so the walk does not mix them again. */
    int spot_linear;
    int spot_done;
} jxl_frame_state;

void jxl_frame_state_free(jxl_ctx *ctx, jxl_frame_state *st);

int jxl_apply_patches(jxl_ctx *ctx, jxl_fimage *img, const jxl_patches *p,
                      const jxl_image_metadata *meta, jxl_fimage refs[4],
                      const int refs_valid[4]);
int jxl_has_spot_colour(const jxl_image_metadata *meta);
void jxl_apply_spot_colours(jxl_fimage *img, const jxl_image_metadata *meta);
void jxl_blend_frame(jxl_fimage *canvas, const jxl_fimage *frame,
                     const jxl_frame_header *fh,
                     const jxl_image_metadata *meta);
int jxl_fimage_blank_like(jxl_ctx *ctx, jxl_fimage *out, const jxl_fimage *like,
                          uint32_t w, uint32_t h);
/* Converts any integer planes (jxl_fplane.idata) to float planes. */
int jxl_fimage_materialize(jxl_ctx *ctx, jxl_fimage *img);
int jxl_render_splines(jxl_ctx *ctx, jxl_fimage *img, const jxl_splines *sp,
                       const jxl_frame_header *fh, float corr_x, float corr_b);
int jxl_render_noise(jxl_ctx *ctx, jxl_fimage *img, const jxl_noise_params *np,
                     const jxl_frame_header *fh, uint32_t visible_frames,
                     uint32_t invisible_frames, float corr_x, float corr_b);
int jxl_output_buffer_size(int w, int h, int bpp, int *stride, size_t *total);

/* upsample -- non-separable 2x/4x/8x upsampling                          */
/* Replaces the plane with its upsample by 1 << shift, cropped to out_w x
   out_h. shift == 0 is a no-op. */
/* The pieces jxl_upsample_plane is made of, for producing a band of output
   rows on demand (write_pixels, for a frame whose upsampling was deferred).
   jxl_upsample_rows writes the up-to-N output rows of input row y --
   rows y*N .. min(y*N + N, out_h) - 1 -- to drows[0..], each out_w wide. */
float *jxl_upsample_kernel(jxl_ctx *ctx, uint32_t shift,
                            const jxl_image_metadata *meta);
void jxl_upsample_rows(const jxl_fplane *p, uint32_t shift,
                       const float *kernel, uint32_t out_w, uint32_t out_h,
                       uint32_t y, float *const *drows);
int jxl_upsample_plane(jxl_ctx *ctx, jxl_fplane *p, uint32_t shift,
                       const jxl_image_metadata *meta, uint32_t out_w,
                       uint32_t out_h);

/* apply_ct == 0 leaves the frame in its pre-color-transform (XYB) form, which
   is what a frame saved "before CT" -- every LF frame -- must store. */
int jxl_frame_decode(jxl_ctx *ctx, jxl_doc *doc, const jxl_frame_header *fh,
                     const jxl_toc *toc, jxl_frame_state *st, int apply_ct,
                     jxl_fimage *out);

/* ===================================================================== */
/* doc -- top level state                                                 */
/* ===================================================================== */

struct jxl_doc {
    jxl_ctx *ctx;
    jxl_container container;

    jxl_size_header size;         /* codestream dimensions                */
    jxl_image_metadata meta;

    uint8_t *icc;                 /* decoded ICC profile, or NULL         */
    size_t icc_len;

    /* Byte offset (in container.cs) just past the image header, where the
       first frame starts. */
    size_t first_frame_off;
    int frame_count;              /* displayed frames; 0 until counted    */
};

#endif /* JXL_INTERNAL_H */
