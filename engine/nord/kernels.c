// Matmul kernels: every kernel takes N (1..NORD_MAXT) activation vectors per weight read.
// Tokens are processed in tiles of up to 4 against a weight row group that stays in L1, so DRAM sees each weight once.
#include "nord.h"
#include "tables.h"
#include <string.h>
#include <math.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <stdlib.h>
#if defined(__AVX2__) && !defined(__aarch64__)
#define NORD_AVX2 1   // kernels_avx2.c: the x86 backend
void mm_x4_avx2(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1);
void mm_q4s_avx2(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1);
void mm_q8s_avx2(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1);
void nvq2_row_avx2(const Mat *m, const Act *x, float *y, int ldy, float scale, int r);
#else
#define NORD_AVX2 0
#endif
#include "../nvqb/nvqb_kernel.c"   // nvq2_rows_batch: batched NVQ2 experts (decode once per tile of tokens)

static int nord_generic(void) { static int v = -1; if (v < 0) v = getenv("NORD_GENERIC") != NULL; return v; }   // force the portable C kernels (checks)
static int nvq_old(void) { static int v = -1; if (v < 0) v = getenv("NORD_NVQ_OLD") != NULL; return v; }
int mat_act_type(const Mat *m) {
    switch (m->fmt) {
        case NF_F32: return ACT_F32;
        case NF_Q8X4: case NF_Q4X4: case NF_Q41X4: case NF_IQ4X4: return ACT_Q8;
        case NF_Q2R: case NF_Q3R: return ACT_Q8B64;
        case NF_NVQ2: case NF_Q4S: return ACT_Q8K;
        case NF_Q4SA: case NF_Q4TA: return ACT_Q8B64;
        case NF_Q4T: return ACT_Q8K;
        case NF_Q8S: return m->stride / (m->K / 64) == 272 ? ACT_Q8B64 : ACT_Q8K;   // 64- or 256-wide superblocks
        default: return ACT_Q8K;
    }
}

static inline float h2f(const uint8_t *p) { uint16_t h; memcpy(&h, p, 2); return fp16_to_f32(h); }

// sign tables: sgn7[i] = 8 x (+-1) for ksigns_iq2xs[i]; sgn8[b] = 8 x (+-1) for raw sign byte b
static uint64_t sgn7[128], sgn8[256];
static int sgn_ready;
static void sgn_init(void) {
    if (sgn_ready) return;
    for (int b = 0; b < 256; b++) { int8_t v[8]; for (int j = 0; j < 8; j++) v[j] = (b >> j) & 1 ? -1 : 1; memcpy(&sgn8[b], v, 8); }
    for (int i = 0; i < 128; i++) sgn7[i] = sgn8[ksigns_iq2xs[i]];
    sgn_ready = 1;
}

// ---------------------------------------------------------------- F32 rows
static void mm_f32(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    const int K = m->K;
    for (int r = r0; r < r1; r++) {
        const float *w = (const float *)(m->data + (size_t)r * m->stride);
        for (int n = 0; n < x->N; n++) {
            const float *v = x->f[n];
#if defined(__aarch64__)
            float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
            for (int k = 0; k < K; k += 16) {
                a0 = vfmaq_f32(a0, vld1q_f32(w + k), vld1q_f32(v + k));
                a1 = vfmaq_f32(a1, vld1q_f32(w + k + 4), vld1q_f32(v + k + 4));
                a2 = vfmaq_f32(a2, vld1q_f32(w + k + 8), vld1q_f32(v + k + 8));
                a3 = vfmaq_f32(a3, vld1q_f32(w + k + 12), vld1q_f32(v + k + 12));
            }
            float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
            float acc[16] = {0};
            for (int k = 0; k < K; k += 16) for (int j = 0; j < 16; j++) acc[j] += w[k + j] * v[k + j];
            float s = 0; for (int j = 0; j < 16; j++) s += acc[j];
#endif
            y[(size_t)n * ldy + r] = s * scale;
        }
    }
}

// ---------------------------------------------------------------- X4 formats
// Q8X4 block: 4 x fp16 d, then 8 lanes-groups g: rows 0..3 x 4 int8 (k = 4g..4g+3)            (136 B)
// Q4X4 block: 4 x fp16 d, then 4 chunks c of 16 B: byte 4r+j low nibble = w[r][4c+j], high = w[r][16+4c+j],
//             nibbles signed 4-bit (two's complement)                                              ( 72 B)
// Q41X4 block: 4 x fp16 d, 4 x fp16 m, 4 x 16 B nibbles, row-major as Q4_1                         ( 80 B)
// Q8X4/Q4X4 use the by-element sdot: one weight register holds 4 rows x 4 k, the activation lane picks 4 k of
// one token, so each sdot lands directly in that token's 4 row sums (no horizontal reduction). A block is
// decoded once into 8 registers and reused for a tile of up to 8 tokens.
#if defined(__aarch64__)
#define LANE_KERNEL(NAME, Q4, NT)                                                                            \
static inline __attribute__((always_inline)) void NAME##_t##NT(const uint8_t *g, int nb, const Act *x, int n0, float32x4_t *out) { \
    enum { BB = Q4 ? 72 : 136 };                                                                             \
    float32x4_t acc[NT]; for (int n = 0; n < NT; n++) acc[n] = vdupq_n_f32(0);                                \
    const int8_t *xq[NT]; const float *xd[NT];                                                               \
    for (int n = 0; n < NT; n++) { xq[n] = x->q[n0 + n]; xd[n] = x->d[n0 + n]; }                             \
    const float dmul = Q4 == 1 ? 1.0f / 16 : 1.0f; const uint8x16_t hm = vdupq_n_u8(0xF0); (void)hm;          \
    static const int8_t kv_[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };  \
    const int8x16_t kv = vld1q_s8(kv_); const uint8x16_t lm = vdupq_n_u8(0x0F); (void)kv; (void)lm;           \
    for (int b = 0; b < nb; b++, g += BB) {                                                                  \
        __builtin_prefetch(g + 6 * BB);                                                                      \
        float32x4_t d4 = vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(g)));                                      \
        if (Q4) d4 = vmulq_n_f32(d4, dmul);                                                                  \
        int8x16_t w0, w1, w2, w3, w4, w5, w6, w7;                                                            \
        if (!Q4) {                                                                                           \
            const int8_t *q = (const int8_t *)g + 8;                                                         \
            w0 = vld1q_s8(q); w1 = vld1q_s8(q + 16); w2 = vld1q_s8(q + 32); w3 = vld1q_s8(q + 48);           \
            w4 = vld1q_s8(q + 64); w5 = vld1q_s8(q + 80); w6 = vld1q_s8(q + 96); w7 = vld1q_s8(q + 112);     \
        } else if (Q4 == 2) {                                                                                \
            const uint8_t *q = g + 8;                                                                        \
            uint8x16_t u0 = vld1q_u8(q), u1 = vld1q_u8(q + 16), u2 = vld1q_u8(q + 32), u3 = vld1q_u8(q + 48); \
            w0 = vqtbl1q_s8(kv, vandq_u8(u0, lm)); w1 = vqtbl1q_s8(kv, vandq_u8(u1, lm));                     \
            w2 = vqtbl1q_s8(kv, vandq_u8(u2, lm)); w3 = vqtbl1q_s8(kv, vandq_u8(u3, lm));                     \
            w4 = vqtbl1q_s8(kv, vshrq_n_u8(u0, 4)); w5 = vqtbl1q_s8(kv, vshrq_n_u8(u1, 4));                   \
            w6 = vqtbl1q_s8(kv, vshrq_n_u8(u2, 4)); w7 = vqtbl1q_s8(kv, vshrq_n_u8(u3, 4));                   \
        } else {                                                                                             \
            const int8_t *q = (const int8_t *)g + 8;                                                         \
            int8x16_t u0 = vld1q_s8(q), u1 = vld1q_s8(q + 16), u2 = vld1q_s8(q + 32), u3 = vld1q_s8(q + 48); \
            w0 = vshlq_n_s8(u0, 4); w1 = vshlq_n_s8(u1, 4); w2 = vshlq_n_s8(u2, 4); w3 = vshlq_n_s8(u3, 4);  \
            w4 = vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(u0), hm));                                 \
            w5 = vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(u1), hm));                                 \
            w6 = vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(u2), hm));                                 \
            w7 = vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(u3), hm));                                 \
        }                                                                                                    \
        for (int n = 0; n < NT; n++) {                                                                       \
            const int8_t *p = xq[n] + 32 * b;                                                                \
            int8x16_t x0 = vld1q_s8(p), x1 = vld1q_s8(p + 16);                                               \
            int32x4_t s0 = vdotq_laneq_s32(vdupq_n_s32(0), w0, x0, 0);                                       \
            int32x4_t s1 = vdotq_laneq_s32(vdupq_n_s32(0), w4, x1, 0);                                       \
            s0 = vdotq_laneq_s32(s0, w1, x0, 1); s1 = vdotq_laneq_s32(s1, w5, x1, 1);                        \
            s0 = vdotq_laneq_s32(s0, w2, x0, 2); s1 = vdotq_laneq_s32(s1, w6, x1, 2);                        \
            s0 = vdotq_laneq_s32(s0, w3, x0, 3); s1 = vdotq_laneq_s32(s1, w7, x1, 3);                        \
            acc[n] = vfmaq_f32(acc[n], vcvtq_f32_s32(vaddq_s32(s0, s1)), vmulq_n_f32(d4, xd[n][b]));         \
        }                                                                                                    \
    }                                                                                                        \
    for (int n = 0; n < NT; n++) out[n] = acc[n];                                                            \
}
#define LANE_ALL(NAME, Q4) LANE_KERNEL(NAME, Q4, 1) LANE_KERNEL(NAME, Q4, 2) LANE_KERNEL(NAME, Q4, 3) LANE_KERNEL(NAME, Q4, 4) \
    LANE_KERNEL(NAME, Q4, 5) LANE_KERNEL(NAME, Q4, 6) LANE_KERNEL(NAME, Q4, 7) LANE_KERNEL(NAME, Q4, 8)          \
static void NAME(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {                \
    const int nb = m->K / 32;                                                                                \
    for (int r = r0; r < r1; r += 4) {                                                                       \
        const uint8_t *g = m->data + (size_t)(r / 4) * m->stride;                                            \
        for (int n0 = 0; n0 < x->N; n0 += 8) {                                                               \
            int nt = x->N - n0 < 8 ? x->N - n0 : 8; float32x4_t o[8];                                        \
            switch (nt) { case 1: NAME##_t1(g, nb, x, n0, o); break; case 2: NAME##_t2(g, nb, x, n0, o); break; \
                          case 3: NAME##_t3(g, nb, x, n0, o); break; case 4: NAME##_t4(g, nb, x, n0, o); break; \
                          case 5: NAME##_t5(g, nb, x, n0, o); break; case 6: NAME##_t6(g, nb, x, n0, o); break; \
                          case 7: NAME##_t7(g, nb, x, n0, o); break; default: NAME##_t8(g, nb, x, n0, o); }   \
            for (int n = 0; n < nt; n++) vst1q_f32(y + (size_t)(n0 + n) * ldy + r, vmulq_n_f32(o[n], scale)); \
        }                                                                                                    \
    }                                                                                                        \
}
LANE_ALL(mm_q8x4, 0)
LANE_ALL(mm_q4x4, 1)
LANE_ALL(mm_iq4x4, 2)
// Q4_1 (row-major nibbles, standard sdot)
static void mm_q41x4(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    const int nb = m->K / 32; const uint8x16_t m4 = vdupq_n_u8(15);
    for (int r = r0; r < r1; r += 4) {
        const uint8_t *g0 = m->data + (size_t)(r / 4) * m->stride;
        for (int n = 0; n < x->N; n++) {
            float32x4_t acc = vdupq_n_f32(0); const uint8_t *g = g0;
            for (int b = 0; b < nb; b++, g += 80) {
                float32x4_t d4 = vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(g))), m4v = vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(g + 8)));
                const int8_t *xq = x->q[n] + 32 * b; int8x16_t x0 = vld1q_s8(xq), x1 = vld1q_s8(xq + 16); int32x4_t a[4];
                for (int rr = 0; rr < 4; rr++) {
                    uint8x16_t u = vld1q_u8(g + 16 + 16 * rr);
                    a[rr] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(u, m4)), x0), vreinterpretq_s8_u8(vshrq_n_u8(u, 4)), x1);
                }
                int32x4_t s = vpaddq_s32(vpaddq_s32(a[0], a[1]), vpaddq_s32(a[2], a[3]));
                acc = vfmaq_f32(acc, vcvtq_f32_s32(s), vmulq_n_f32(d4, x->d[n][b]));
                acc = vfmaq_n_f32(acc, m4v, x->s[n][b]);
            }
            vst1q_f32(y + (size_t)n * ldy + r, vmulq_n_f32(acc, scale));
        }
    }
}
#else
static inline int x4_w(int fmt, const uint8_t *g, int r, int k) {   // integer weight (Q8X4/Q4X4 lane layouts, Q41X4 row layout)
    if (fmt == NF_Q8X4) return ((const int8_t *)g)[8 + 16 * (k >> 2) + 4 * r + (k & 3)];
    if (fmt == NF_Q4X4) { int hi = k >= 16, kk = k & 15; int8_t b = (int8_t)g[8 + 16 * (kk >> 2) + 4 * r + (kk & 3)];
                          return hi ? (b >> 4) : (int8_t)(b << 4) >> 4; }
    if (fmt == NF_IQ4X4) { static const int8_t kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
                           int hi = k >= 16, kk = k & 15; uint8_t b = g[8 + 16 * (kk >> 2) + 4 * r + (kk & 3)]; return kv[hi ? b >> 4 : b & 15]; }
    const uint8_t *q = g + 16 + 16 * r; return k < 16 ? (q[k] & 15) : (q[k - 16] >> 4);
}
static void mm_x4_generic(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    const int nb = m->K / 32; const int BB = m->fmt == NF_Q8X4 ? 136 : m->fmt == NF_Q4X4 || m->fmt == NF_IQ4X4 ? 72 : 80;
    for (int r = r0; r < r1; r += 4) {
        const uint8_t *g0 = m->data + (size_t)(r / 4) * m->stride;
        for (int n = 0; n < x->N; n++) {
            float acc[4] = {0, 0, 0, 0};
            const uint8_t *g = g0;
            for (int b = 0; b < nb; b++, g += BB) {
                const int8_t *xq = x->q[n] + 32 * b; const float xd = x->d[n][b];
                for (int rr = 0; rr < 4; rr++) {
                    int isum = 0; float d = h2f(g + 2 * rr);
                    for (int j = 0; j < 32; j++) isum += x4_w(m->fmt, g, rr, j) * xq[j];
                    acc[rr] += (float)isum * (d * xd);
                    if (BB == 80) acc[rr] += h2f(g + 8 + 2 * rr) * x->s[n][b];
                }
            }
            for (int rr = 0; rr < 4; rr++) y[(size_t)n * ldy + r + rr] = acc[rr] * scale;
        }
    }
}
#endif


// ---------------------------------------------------------------- Q8S: 8-bit, one fp32 scale per (row, 256) superblock
// per (4-row group, 256 block): 4 x f32 d, then 64 lane groups g: rows 0..3 x 4 int8 (k = 4g..4g+3)   (1040 B)
// activation Q8K (one scale per 256), so the whole superblock accumulates in int32: 64 sdot per token, 3 float ops.
#if defined(__aarch64__)
#define Q8S_KERNEL(NT)                                                                                       \
static inline __attribute__((always_inline)) void q8s_t##NT(const uint8_t *g, int nb, const Act *x, int n0, float32x4_t *out, const int SB) { \
    float32x4_t acc[NT]; for (int n = 0; n < NT; n++) acc[n] = vdupq_n_f32(0);                                \
    const int8_t *xq[NT]; const float *xd[NT];                                                               \
    for (int n = 0; n < NT; n++) { xq[n] = x->q[n0 + n]; xd[n] = x->d[n0 + n]; }                             \
    for (int b = 0; b < nb; b++, g += 16 + 4 * SB) {                                                                \
        float32x4_t d4 = vld1q_f32((const float *)g);                                                        \
        const int8_t *q = (const int8_t *)g + 16;                                                            \
        int32x4_t s[NT]; for (int n = 0; n < NT; n++) s[n] = vdupq_n_s32(0);                                  \
        for (int j = 0; j < SB / 32; j++, q += 128) {                                                              \
            __builtin_prefetch(q + 1024);                                                                    \
            int8x16_t w0 = vld1q_s8(q), w1 = vld1q_s8(q + 16), w2 = vld1q_s8(q + 32), w3 = vld1q_s8(q + 48);   \
            int8x16_t w4 = vld1q_s8(q + 64), w5 = vld1q_s8(q + 80), w6 = vld1q_s8(q + 96), w7 = vld1q_s8(q + 112); \
            for (int n = 0; n < NT; n++) {                                                                   \
                const int8_t *p = xq[n] + SB * b + 32 * j;                                                  \
                int8x16_t x0 = vld1q_s8(p), x1 = vld1q_s8(p + 16);                                           \
                s[n] = vdotq_laneq_s32(s[n], w0, x0, 0); s[n] = vdotq_laneq_s32(s[n], w1, x0, 1);             \
                s[n] = vdotq_laneq_s32(s[n], w2, x0, 2); s[n] = vdotq_laneq_s32(s[n], w3, x0, 3);             \
                s[n] = vdotq_laneq_s32(s[n], w4, x1, 0); s[n] = vdotq_laneq_s32(s[n], w5, x1, 1);             \
                s[n] = vdotq_laneq_s32(s[n], w6, x1, 2); s[n] = vdotq_laneq_s32(s[n], w7, x1, 3);             \
            }                                                                                                \
        }                                                                                                    \
        for (int n = 0; n < NT; n++) acc[n] = vfmaq_f32(acc[n], vcvtq_f32_s32(s[n]), vmulq_n_f32(d4, xd[n][b])); \
    }                                                                                                        \
    for (int n = 0; n < NT; n++) out[n] = acc[n];                                                            \
}
Q8S_KERNEL(1) Q8S_KERNEL(2) Q8S_KERNEL(3) Q8S_KERNEL(4) Q8S_KERNEL(5) Q8S_KERNEL(6) Q8S_KERNEL(7) Q8S_KERNEL(8)
static inline __attribute__((always_inline)) void mm_q8s_sb(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1, const int SB) {
    const int nb = m->K / SB;
    for (int r = r0; r < r1; r += 4) {
        const uint8_t *g = m->data + (size_t)(r / 4) * m->stride;
        for (int n0 = 0; n0 < x->N; n0 += 8) {
            int nt = x->N - n0 < 8 ? x->N - n0 : 8; float32x4_t o[8];
            switch (nt) { case 1: q8s_t1(g, nb, x, n0, o, SB); break; case 2: q8s_t2(g, nb, x, n0, o, SB); break;
                          case 3: q8s_t3(g, nb, x, n0, o, SB); break; case 4: q8s_t4(g, nb, x, n0, o, SB); break;
                          case 5: q8s_t5(g, nb, x, n0, o, SB); break; case 6: q8s_t6(g, nb, x, n0, o, SB); break;
                          case 7: q8s_t7(g, nb, x, n0, o, SB); break; default: q8s_t8(g, nb, x, n0, o, SB); }
            for (int n = 0; n < nt; n++) vst1q_f32(y + (size_t)(n0 + n) * ldy + r, vmulq_n_f32(o[n], scale));
        }
    }
}
static void mm_q8s(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    if (m->stride / (m->K / 64) == 272) mm_q8s_sb(m, x, y, ldy, scale, r0, r1, 64); else mm_q8s_sb(m, x, y, ldy, scale, r0, r1, 256);
}
#else
static void mm_q8s_generic(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    const int SB = m->stride / (m->K / 64) == 272 ? 64 : 256, nb = m->K / SB;
    for (int r = r0; r < r1; r += 4) {
        const uint8_t *g0 = m->data + (size_t)(r / 4) * m->stride;
        for (int n = 0; n < x->N; n++) {
            float acc[4] = { 0, 0, 0, 0 }; const uint8_t *g = g0;
            for (int b = 0; b < nb; b++, g += 16 + 4 * SB) {
                const int8_t *q = (const int8_t *)g + 16, *xq = x->q[n] + SB * b;
                for (int rr = 0; rr < 4; rr++) {
                    int s = 0; for (int k = 0; k < SB; k++) s += q[16 * (k >> 2) + 4 * rr + (k & 3)] * xq[k];
                    float d; memcpy(&d, g + 4 * rr, 4); acc[rr] += (float)s * d * x->d[n][b];
                }
            }
            for (int rr = 0; rr < 4; rr++) y[(size_t)n * ldy + r + rr] = acc[rr] * scale;
        }
    }
}
#endif


// ---------------------------------------------------------------- NVQ2 (V2K4-F16 vector-quantized experts)
// Mat.data: 16 codebooks x [16 int8 c0][16 int8 c1], then M rows (stride): fp16 D | K/64 meta (lo s, hi book) | K/4 codes.
// 64-chunk c, code byte j: lo nibble -> w[64c+j] = c0[lo], w[64c+16+j] = c1[lo]; hi -> w[64c+32+j] = c0[hi], w[64c+48+j] = c1[hi],
// all times D*(s+1).  y = D * sum_256blocks xd * sum_chunks (s+1) * dot64.  Act Q8K. Each chunk is decoded once per tile of tokens.
#if defined(__aarch64__)
#define NVQ_KERNEL(NT)                                                                                       \
static inline __attribute__((always_inline)) void nvq_t##NT(const Mat *m, const Act *x, int n0, float *y, int ldy, float scale, int r0, int r1) { \
    const int nch = m->K / 64; const int8_t *books = (const int8_t *)m->data; const uint8_t *rows = m->data + 512;    \
    const uint8x16_t m4 = vdupq_n_u8(15);                                                                    \
    for (int r = r0; r < r1; r++) {                                                                          \
        const uint8_t *row = rows + (size_t)r * m->stride, *meta = row + 2, *codes = row + 2 + nch;           \
        float accf[NT]; for (int n = 0; n < NT; n++) accf[n] = 0;                                             \
        for (int b = 0; b < nch; b += 4) {                                                                   \
            int32x4_t acc[NT]; for (int n = 0; n < NT; n++) acc[n] = vdupq_n_s32(0);                          \
            for (int c = b; c < b + 4; c++) {                                                                \
                const uint8_t mb = meta[c]; const int8_t *cb = books + (mb >> 4) * 32; const int sc = 1 + (mb & 15); \
                const int8x16_t t0 = vld1q_s8(cb), t1 = vld1q_s8(cb + 16);                                   \
                const uint8x16_t v = vld1q_u8(codes + c * 16), lo = vandq_u8(v, m4), hi = vshrq_n_u8(v, 4);   \
                const int8x16_t w0 = vqtbl1q_s8(t0, lo), w1 = vqtbl1q_s8(t1, lo), w2 = vqtbl1q_s8(t0, hi), w3 = vqtbl1q_s8(t1, hi); \
                for (int n = 0; n < NT; n++) {                                                               \
                    const int8_t *xp = x->q[n0 + n] + c * 64;                                                \
                    int32x4_t d = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xp));                               \
                    d = vdotq_s32(d, w1, vld1q_s8(xp + 16)); d = vdotq_s32(d, w2, vld1q_s8(xp + 32));         \
                    d = vdotq_s32(d, w3, vld1q_s8(xp + 48));                                                 \
                    acc[n] = vmlaq_n_s32(acc[n], d, sc);                                                     \
                }                                                                                            \
            }                                                                                                \
            for (int n = 0; n < NT; n++) accf[n] += x->d[n0 + n][b / 4] * (float)vaddvq_s32(acc[n]);         \
        }                                                                                                    \
        const float D = h2f(row) * scale;                                                                    \
        for (int n = 0; n < NT; n++) y[(size_t)(n0 + n) * ldy + r] = D * accf[n];                            \
    }                                                                                                        \
}
NVQ_KERNEL(1) NVQ_KERNEL(2) NVQ_KERNEL(3) NVQ_KERNEL(4)
static void mm_nvq2(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    for (int n0 = 0; n0 < x->N; n0 += 4) {
        int nt = x->N - n0 < 4 ? x->N - n0 : 4;
        switch (nt) { case 1: nvq_t1(m, x, n0, y, ldy, scale, r0, r1); break; case 2: nvq_t2(m, x, n0, y, ldy, scale, r0, r1); break;
                      case 3: nvq_t3(m, x, n0, y, ldy, scale, r0, r1); break; default: nvq_t4(m, x, n0, y, ldy, scale, r0, r1); }
    }
}
#else
static void mm_nvq2(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    const int nch = m->K / 64; const int8_t *books = (const int8_t *)m->data; const uint8_t *rows = m->data + 512;
    for (int r = r0; r < r1; r++) {
        const uint8_t *row = rows + (size_t)r * m->stride, *meta = row + 2, *codes = row + 2 + nch;
        for (int n = 0; n < x->N; n++) {
            float accf = 0;
            for (int b = 0; b < nch; b += 4) {
                int acc = 0;
                for (int c = b; c < b + 4; c++) {
                    const int8_t *cb = books + (meta[c] >> 4) * 32; const int8_t *xp = x->q[n] + c * 64; int d = 0;
                    for (int j = 0; j < 16; j++) { int lo = codes[c * 16 + j] & 15, hi = codes[c * 16 + j] >> 4;
                        d += cb[lo] * xp[j] + cb[16 + lo] * xp[16 + j] + cb[hi] * xp[32 + j] + cb[16 + hi] * xp[48 + j]; }
                    acc += d * (1 + (meta[c] & 15));
                }
                accf += x->d[n][b / 4] * (float)acc;
            }
            y[(size_t)n * ldy + r] = scale * h2f(row) * accf;
        }
    }
}
#endif


// ---------------------------------------------------------------- Q4S (tools/dquant): 4-bit, int8 sub-scale per 32, f32 per (row, 256)
// per (4-row group, 256 block): 4 x f32 d | 8 chunks x 4 rows int8 sc | 8 chunks x 64 B codes (Q4X4 lane layout, signed nibbles)
// int32 accumulation over the superblock (sdot by element + one MLA by the 4 rows' sub-scales per chunk); act Q8K.
#if defined(__aarch64__)
// float accumulators live in a small L1 array (touched once per 256-superblock), so the 8-token tile keeps
// w0..w7 + 8 int accumulators + x/temps in registers without spills
#define Q4S_KERNEL(NT)                                                                                       \
static inline __attribute__((always_inline)) void q4s_t##NT(const uint8_t *g, int nb, const Act *x, int n0, float32x4_t *out) { \
    float accm[NT][4] __attribute__((aligned(16))); memset(accm, 0, sizeof accm);                          \
    const int8_t *xq[NT]; const float *xd[NT];                                                               \
    for (int n = 0; n < NT; n++) { xq[n] = x->q[n0 + n]; xd[n] = x->d[n0 + n]; }                             \
    const uint8x16_t hm = vdupq_n_u8(0xF0);                                                                  \
    for (int b = 0; b < nb; b++, g += 560) {                                                                 \
        __builtin_prefetch(g + 1120); __builtin_prefetch(g + 1184); __builtin_prefetch(g + 1248);             \
        __builtin_prefetch(g + 1312); __builtin_prefetch(g + 1376); __builtin_prefetch(g + 1440);             \
        const int8_t *sc = (const int8_t *)g + 16; const int8_t *q = (const int8_t *)g + 48;                  \
        int32x4_t s[NT]; for (int n = 0; n < NT; n++) s[n] = vdupq_n_s32(0);                                  \
        for (int c = 0; c < 8; c++, q += 64) {                                                               \
            int32x4_t sc4 = vmovl_s16(vget_low_s16(vmovl_s8(vreinterpret_s8_s32(vld1_dup_s32((const int32_t *)(sc + 4 * c)))))); \
            int8x16_t u0 = vld1q_s8(q), u1 = vld1q_s8(q + 16), u2 = vld1q_s8(q + 32), u3 = vld1q_s8(q + 48);   \
            int8x16_t w0 = vshlq_n_s8(u0, 4), w1 = vshlq_n_s8(u1, 4), w2 = vshlq_n_s8(u2, 4), w3 = vshlq_n_s8(u3, 4); \
            int8x16_t w4 = vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(u0), hm));                        \
            int8x16_t w5 = vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(u1), hm));                        \
            int8x16_t w6 = vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(u2), hm));                        \
            int8x16_t w7 = vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(u3), hm));                        \
            for (int n = 0; n < NT; n++) {                                                                            \
                const int8_t *p = xq[n] + 256 * b + 32 * c;                                                  \
                int8x16_t x0 = vld1q_s8(p), x1 = vld1q_s8(p + 16);                                           \
                int32x4_t t0 = vdotq_laneq_s32(vdupq_n_s32(0), w0, x0, 0), t1 = vdotq_laneq_s32(vdupq_n_s32(0), w4, x1, 0); \
                t0 = vdotq_laneq_s32(t0, w1, x0, 1); t1 = vdotq_laneq_s32(t1, w5, x1, 1);                    \
                t0 = vdotq_laneq_s32(t0, w2, x0, 2); t1 = vdotq_laneq_s32(t1, w6, x1, 2);                    \
                t0 = vdotq_laneq_s32(t0, w3, x0, 3); t1 = vdotq_laneq_s32(t1, w7, x1, 3);                    \
                s[n] = vmlaq_s32(s[n], vaddq_s32(t0, t1), sc4);                                              \
            }                                                                                                \
        }                                                                                                    \
        float32x4_t d4 = vmulq_n_f32(vld1q_f32((const float *)g), 1.0f / 16);                                 \
        for (int n = 0; n < NT; n++) vst1q_f32(accm[n], vfmaq_f32(vld1q_f32(accm[n]), vcvtq_f32_s32(s[n]), vmulq_n_f32(d4, xd[n][b]))); \
    }                                                                                                        \
    for (int n = 0; n < NT; n++) out[n] = vld1q_f32(accm[n]);                                                \
}
Q4S_KERNEL(1) Q4S_KERNEL(2) Q4S_KERNEL(3) Q4S_KERNEL(4) Q4S_KERNEL(5) Q4S_KERNEL(6) Q4S_KERNEL(7) Q4S_KERNEL(8)
#define Q4SA_KERNEL(NT)                                                                                       \
static inline __attribute__((always_inline)) void q4sa_t##NT(const uint8_t *g, int nb, const Act *x, int n0, float32x4_t *out) { \
    float accm[NT][4] __attribute__((aligned(16))); memset(accm, 0, sizeof accm);                          \
    const int8_t *xq[NT]; const float *xd[NT];                                                               \
    for (int n = 0; n < NT; n++) { xq[n] = x->q[n0 + n]; xd[n] = x->d[n0 + n]; }                             \
    const uint8x16_t hm = vdupq_n_u8(0xF0);                                                                  \
    for (int b = 0; b < nb; b++, g += 560) {                                                                 \
        __builtin_prefetch(g + 1120); __builtin_prefetch(g + 1184); __builtin_prefetch(g + 1248);             \
        __builtin_prefetch(g + 1312); __builtin_prefetch(g + 1376); __builtin_prefetch(g + 1440);             \
        const int8_t *sc = (const int8_t *)g + 16; const int8_t *q = (const int8_t *)g + 48;                  \
        int32x4_t s[NT]; for (int n = 0; n < NT; n++) s[n] = vdupq_n_s32(0);                                  \
        float32x4_t d4 = vmulq_n_f32(vld1q_f32((const float *)g), 1.0f / 16);                                 \
        for (int c = 0; c < 8; c++, q += 64) {                                                               \
            int32x4_t sc4 = vmovl_s16(vget_low_s16(vmovl_s8(vreinterpret_s8_s32(vld1_dup_s32((const int32_t *)(sc + 4 * c)))))); \
            int8x16_t u0 = vld1q_s8(q), u1 = vld1q_s8(q + 16), u2 = vld1q_s8(q + 32), u3 = vld1q_s8(q + 48);   \
            int8x16_t w0 = vshlq_n_s8(u0, 4), w1 = vshlq_n_s8(u1, 4), w2 = vshlq_n_s8(u2, 4), w3 = vshlq_n_s8(u3, 4); \
            int8x16_t w4 = vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(u0), hm));                        \
            int8x16_t w5 = vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(u1), hm));                        \
            int8x16_t w6 = vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(u2), hm));                        \
            int8x16_t w7 = vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(u3), hm));                        \
            for (int n = 0; n < NT; n++) {                                                                            \
                const int8_t *p = xq[n] + 256 * b + 32 * c;                                                  \
                int8x16_t x0 = vld1q_s8(p), x1 = vld1q_s8(p + 16);                                           \
                int32x4_t t0 = vdotq_laneq_s32(vdupq_n_s32(0), w0, x0, 0), t1 = vdotq_laneq_s32(vdupq_n_s32(0), w4, x1, 0); \
                t0 = vdotq_laneq_s32(t0, w1, x0, 1); t1 = vdotq_laneq_s32(t1, w5, x1, 1);                    \
                t0 = vdotq_laneq_s32(t0, w2, x0, 2); t1 = vdotq_laneq_s32(t1, w6, x1, 2);                    \
                t0 = vdotq_laneq_s32(t0, w3, x0, 3); t1 = vdotq_laneq_s32(t1, w7, x1, 3);                    \
                s[n] = vmlaq_s32(s[n], vaddq_s32(t0, t1), sc4);                                              \
            }                                                                                                \
            if (c & 1) { for (int n = 0; n < NT; n++) { vst1q_f32(accm[n], vfmaq_f32(vld1q_f32(accm[n]), vcvtq_f32_s32(s[n]), vmulq_n_f32(d4, xd[n][4 * b + c / 2]))); s[n] = vdupq_n_s32(0); } } \
        }                                                                                                    \
    }                                                                                                        \
    for (int n = 0; n < NT; n++) out[n] = vld1q_f32(accm[n]);                                                \
}
Q4SA_KERNEL(1) Q4SA_KERNEL(2) Q4SA_KERNEL(3) Q4SA_KERNEL(4) Q4SA_KERNEL(5) Q4SA_KERNEL(6) Q4SA_KERNEL(7) Q4SA_KERNEL(8)
static void mm_q4s(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    const int nb = m->K / 256;
    for (int r = r0; r < r1; r += 4) {
        const uint8_t *g = m->data + (size_t)(r / 4) * m->stride;
        for (int n0 = 0; n0 < x->N; n0 += 8) {
            int nt = x->N - n0 < 8 ? x->N - n0 : 8; float32x4_t o[8];
            if (m->fmt == NF_Q4SA)
            switch (nt) { case 1: q4sa_t1(g, nb, x, n0, o); break; case 2: q4sa_t2(g, nb, x, n0, o); break;
                          case 3: q4sa_t3(g, nb, x, n0, o); break; case 4: q4sa_t4(g, nb, x, n0, o); break;
                          case 5: q4sa_t5(g, nb, x, n0, o); break; case 6: q4sa_t6(g, nb, x, n0, o); break;
                          case 7: q4sa_t7(g, nb, x, n0, o); break; default: q4sa_t8(g, nb, x, n0, o); }
            else
            switch (nt) { case 1: q4s_t1(g, nb, x, n0, o); break; case 2: q4s_t2(g, nb, x, n0, o); break;
                          case 3: q4s_t3(g, nb, x, n0, o); break; case 4: q4s_t4(g, nb, x, n0, o); break;
                          case 5: q4s_t5(g, nb, x, n0, o); break; case 6: q4s_t6(g, nb, x, n0, o); break;
                          case 7: q4s_t7(g, nb, x, n0, o); break; default: q4s_t8(g, nb, x, n0, o); }
            for (int n = 0; n < nt; n++) vst1q_f32(y + (size_t)(n0 + n) * ldy + r, vmulq_n_f32(o[n], scale));
        }
    }
}
#else
static void mm_q4s(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    const int nb = m->K / 256;
    for (int r = r0; r < r1; r += 4) {
        const uint8_t *g0 = m->data + (size_t)(r / 4) * m->stride;
        for (int n = 0; n < x->N; n++) {
            float acc[4] = { 0, 0, 0, 0 }; const uint8_t *g = g0;
            for (int b = 0; b < nb; b++, g += 560) {
                const int8_t *sc = (const int8_t *)g + 16; const uint8_t *q = g + 48; const int8_t *xq = x->q[n] + 256 * b;
                for (int rr = 0; rr < 4; rr++) {
                    int s = 0; float fs = 0;
                    for (int ch = 0; ch < 8; ch++) {
                        int t = 0; const uint8_t *cd = q + 64 * ch;
                        for (int c = 0; c < 4; c++) for (int j = 0; j < 4; j++) {
                            int8_t byte = (int8_t)cd[16 * c + 4 * rr + j];
                            t += ((int8_t)(byte << 4) >> 4) * xq[32 * ch + 4 * c + j] + (byte >> 4) * xq[32 * ch + 16 + 4 * c + j];
                        }
                        s += t * sc[4 * ch + rr];
                        if (m->fmt == NF_Q4SA && (ch & 1)) { fs += (float)s * x->d[n][4 * b + ch / 2]; s = 0; }
                    }
                    float d; memcpy(&d, g + 4 * rr, 4); acc[rr] += m->fmt == NF_Q4SA ? fs * d : (float)s * d * x->d[n][b];
                }
            }
            for (int rr = 0; rr < 4; rr++) y[(size_t)n * ldy + r + rr] = acc[rr] * scale;
        }
    }
}
#endif


// ---------------------------------------------------------------- Q4T: Q4S layout with 4-bit sub-scales (|sc| <= 15)
// The sub-scale is folded into the weights once per chunk (q*sc fits int8), shared by all tokens of the tile, so the
// per-token work is 2 loads + 8 sdot straight into the superblock accumulator. A64: activations per 64 (flush per 2 chunks).
#if defined(__aarch64__)
#define Q4T_KERNEL(NT, A64)                                                                                  \
static inline __attribute__((always_inline)) void q4t_t##NT##_##A64(const uint8_t *g, int nb, const Act *x, int n0, float32x4_t *out) { \
    float accm[NT][4] __attribute__((aligned(16))); memset(accm, 0, sizeof accm);                          \
    const int8_t *xq[NT]; const float *xd[NT];                                                               \
    for (int n = 0; n < NT; n++) { xq[n] = x->q[n0 + n]; xd[n] = x->d[n0 + n]; }                             \
    static const uint8_t ix[16] = { 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3 };                        \
    const uint8x16_t idx = vld1q_u8(ix);                                                                     \
    for (int b = 0; b < nb; b++, g += 560) {                                                                 \
        __builtin_prefetch(g + 1120); __builtin_prefetch(g + 1184); __builtin_prefetch(g + 1248);             \
        __builtin_prefetch(g + 1312); __builtin_prefetch(g + 1376); __builtin_prefetch(g + 1440);             \
        const int8_t *sc = (const int8_t *)g + 16; const int8_t *q = (const int8_t *)g + 48;                  \
        const float32x4_t d4 = vld1q_f32((const float *)g);                                                  \
        int32x4_t s[NT]; for (int n = 0; n < NT; n++) s[n] = vdupq_n_s32(0);                                  \
        for (int c = 0; c < 8; c++, q += 64) {                                                               \
            int8x16_t scv = vqtbl1q_s8(vreinterpretq_s8_s32(vld1q_dup_s32((const int32_t *)(sc + 4 * c))), idx); \
            int8x16_t u0 = vld1q_s8(q), u1 = vld1q_s8(q + 16), u2 = vld1q_s8(q + 32), u3 = vld1q_s8(q + 48);   \
            int8x16_t w0 = vmulq_s8(vshrq_n_s8(vshlq_n_s8(u0, 4), 4), scv), w4 = vmulq_s8(vshrq_n_s8(u0, 4), scv); \
            int8x16_t w1 = vmulq_s8(vshrq_n_s8(vshlq_n_s8(u1, 4), 4), scv), w5 = vmulq_s8(vshrq_n_s8(u1, 4), scv); \
            int8x16_t w2 = vmulq_s8(vshrq_n_s8(vshlq_n_s8(u2, 4), 4), scv), w6 = vmulq_s8(vshrq_n_s8(u2, 4), scv); \
            int8x16_t w3 = vmulq_s8(vshrq_n_s8(vshlq_n_s8(u3, 4), 4), scv), w7 = vmulq_s8(vshrq_n_s8(u3, 4), scv); \
            for (int n = 0; n < NT; n++) {                                                                   \
                const int8_t *p = xq[n] + 256 * b + 32 * c;                                                  \
                int8x16_t x0 = vld1q_s8(p), x1 = vld1q_s8(p + 16);                                           \
                int32x4_t a = s[n];                                                                          \
                a = vdotq_laneq_s32(a, w0, x0, 0); a = vdotq_laneq_s32(a, w1, x0, 1);                         \
                a = vdotq_laneq_s32(a, w2, x0, 2); a = vdotq_laneq_s32(a, w3, x0, 3);                         \
                a = vdotq_laneq_s32(a, w4, x1, 0); a = vdotq_laneq_s32(a, w5, x1, 1);                         \
                a = vdotq_laneq_s32(a, w6, x1, 2); a = vdotq_laneq_s32(a, w7, x1, 3);                         \
                s[n] = a;                                                                                    \
            }                                                                                                \
            if (A64 && (c & 1)) { for (int n = 0; n < NT; n++) { vst1q_f32(accm[n], vfmaq_f32(vld1q_f32(accm[n]), vcvtq_f32_s32(s[n]), vmulq_n_f32(d4, xd[n][4 * b + c / 2]))); s[n] = vdupq_n_s32(0); } } \
        }                                                                                                    \
        if (!A64) for (int n = 0; n < NT; n++) vst1q_f32(accm[n], vfmaq_f32(vld1q_f32(accm[n]), vcvtq_f32_s32(s[n]), vmulq_n_f32(d4, xd[n][b]))); \
    }                                                                                                        \
    for (int n = 0; n < NT; n++) out[n] = vld1q_f32(accm[n]);                                                \
}
#define Q4T_ALL(A) Q4T_KERNEL(1, A) Q4T_KERNEL(2, A) Q4T_KERNEL(3, A) Q4T_KERNEL(4, A) Q4T_KERNEL(5, A) Q4T_KERNEL(6, A) Q4T_KERNEL(7, A) Q4T_KERNEL(8, A)
Q4T_ALL(0) Q4T_ALL(1)
#define Q4T_SW(A) switch (nt) { case 1: q4t_t1_##A(g, nb, x, n0, o); break; case 2: q4t_t2_##A(g, nb, x, n0, o); break; \
    case 3: q4t_t3_##A(g, nb, x, n0, o); break; case 4: q4t_t4_##A(g, nb, x, n0, o); break; case 5: q4t_t5_##A(g, nb, x, n0, o); break; \
    case 6: q4t_t6_##A(g, nb, x, n0, o); break; case 7: q4t_t7_##A(g, nb, x, n0, o); break; default: q4t_t8_##A(g, nb, x, n0, o); }
static void mm_q4t(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    const int nb = m->K / 256;
    for (int r = r0; r < r1; r += 4) {
        const uint8_t *g = m->data + (size_t)(r / 4) * m->stride;
        for (int n0 = 0; n0 < x->N; n0 += 8) {
            int nt = x->N - n0 < 8 ? x->N - n0 : 8; float32x4_t o[8];
            if (m->fmt == NF_Q4TA) { Q4T_SW(1) } else { Q4T_SW(0) }
            for (int n = 0; n < nt; n++) vst1q_f32(y + (size_t)(n0 + n) * ldy + r, vmulq_n_f32(o[n], scale));
        }
    }
}
#else
static void mm_q4t(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {   // same math as Q4S
    Mat t = *m; t.fmt = m->fmt == NF_Q4TA ? NF_Q4SA : NF_Q4S; mm_q4s(&t, x, y, ldy, scale, r0, r1);
}
#endif

// ---------------------------------------------------------------- IQ row formats (gguf layout, superblock 256)
// decode sub-block ib (32 weights) of a superblock into w[32] with integer scales ls0 (first 16) and ls1 (last 16)
static inline void iq_decode_c(int fmt, const uint8_t *p, int ib, int8_t *w, int *ls0, int *ls1) {
    uint64_t v[4];
    switch (fmt) {
    case NF_IQ2XXS: {
        uint32_t a0, a1; memcpy(&a0, p + 2 + 8 * ib, 4); memcpy(&a1, p + 2 + 8 * ib + 4, 4);
        for (int l = 0; l < 4; l++) v[l] = iq2xxs_grid[(a0 >> 8 * l) & 255];
        int8_t *wb = (int8_t *)v;
        for (int l = 0; l < 4; l++) { int8_t s[8]; memcpy(s, &sgn7[(a1 >> 7 * l) & 127], 8); for (int j = 0; j < 8; j++) w[8 * l + j] = wb[8 * l + j] * s[j]; }
        *ls0 = *ls1 = 2 * (a1 >> 28) + 1; break; }
    case NF_IQ2XS: {
        for (int l = 0; l < 4; l++) { uint16_t q; memcpy(&q, p + 2 + 2 * (4 * ib + l), 2);
            int8_t g[8], s[8]; memcpy(g, &iq2xs_grid[q & 511], 8); memcpy(s, &sgn7[q >> 9], 8);
            for (int j = 0; j < 8; j++) w[8 * l + j] = g[j] * s[j]; }
        uint8_t sc = p[66 + ib]; *ls0 = 2 * (sc & 15) + 1; *ls1 = 2 * (sc >> 4) + 1; break; }
    case NF_IQ3XXS: {
        const uint8_t *qs = p + 2 + 8 * ib; uint32_t a; memcpy(&a, p + 66 + 4 * ib, 4);
        for (int l = 0; l < 4; l++) {
            int8_t g[8], s[8]; memcpy(g, &iq3xxs_grid[qs[2 * l]], 4); memcpy(g + 4, &iq3xxs_grid[qs[2 * l + 1]], 4);
            memcpy(s, &sgn7[(a >> 7 * l) & 127], 8);
            for (int j = 0; j < 8; j++) w[8 * l + j] = g[j] * s[j];
        }
        *ls0 = *ls1 = 2 * (a >> 28) + 1; break; }
    case NF_IQ3S: {
        const uint8_t *qs = p + 2 + 8 * ib; uint8_t qh = p[66 + ib]; const uint8_t *sg = p + 74 + 4 * ib;
        for (int l = 0; l < 4; l++) {
            int8_t g[8], s[8];
            memcpy(g, &iq3s_grid[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)], 4);
            memcpy(g + 4, &iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)], 4);
            memcpy(s, &sgn8[sg[l]], 8);
            for (int j = 0; j < 8; j++) w[8 * l + j] = g[j] * s[j];
        }
        *ls0 = *ls1 = 2 * ((p[106 + ib / 2] >> 4 * (ib & 1)) & 15) + 1; break; }
    }
}
static inline int iq_sb_bytes(int fmt) { return fmt == NF_IQ2XXS ? 66 : fmt == NF_IQ2XS ? 74 : fmt == NF_IQ3XXS ? 98 : 110; }
static inline float iq_factor(int fmt) { return fmt == NF_IQ2XXS || fmt == NF_IQ2XS ? 0.125f : fmt == NF_IQ3XXS ? 0.25f : 1.0f; }

#if defined(__aarch64__)
#define V8(p) vld1_s8((const int8_t *)(p))
__attribute__((always_inline)) static inline void iq_decode_neon(int fmt, const uint8_t *p, int ib, int8x16_t *w0, int8x16_t *w1, int *ls0, int *ls1) {
    switch (fmt) {
    case NF_IQ2XXS: {
        uint32_t a0, a1; memcpy(&a0, p + 2 + 8 * ib, 4); memcpy(&a1, p + 2 + 8 * ib + 4, 4);
        int8x16_t g0 = vcombine_s8(V8(iq2xxs_grid + (a0 & 255)), V8(iq2xxs_grid + ((a0 >> 8) & 255)));
        int8x16_t g1 = vcombine_s8(V8(iq2xxs_grid + ((a0 >> 16) & 255)), V8(iq2xxs_grid + (a0 >> 24)));
        int8x16_t s0 = vcombine_s8(V8(sgn7 + (a1 & 127)), V8(sgn7 + ((a1 >> 7) & 127)));
        int8x16_t s1 = vcombine_s8(V8(sgn7 + ((a1 >> 14) & 127)), V8(sgn7 + ((a1 >> 21) & 127)));
        *w0 = vmulq_s8(g0, s0); *w1 = vmulq_s8(g1, s1); *ls0 = *ls1 = 2 * (a1 >> 28) + 1; break; }
    case NF_IQ2XS: {
        uint16_t q[4]; memcpy(q, p + 2 + 8 * ib, 8);
        int8x16_t g0 = vcombine_s8(V8(iq2xs_grid + (q[0] & 511)), V8(iq2xs_grid + (q[1] & 511)));
        int8x16_t g1 = vcombine_s8(V8(iq2xs_grid + (q[2] & 511)), V8(iq2xs_grid + (q[3] & 511)));
        int8x16_t s0 = vcombine_s8(V8(sgn7 + (q[0] >> 9)), V8(sgn7 + (q[1] >> 9)));
        int8x16_t s1 = vcombine_s8(V8(sgn7 + (q[2] >> 9)), V8(sgn7 + (q[3] >> 9)));
        *w0 = vmulq_s8(g0, s0); *w1 = vmulq_s8(g1, s1);
        uint8_t sc = p[66 + ib]; *ls0 = 2 * (sc & 15) + 1; *ls1 = 2 * (sc >> 4) + 1; break; }
    case NF_IQ3XXS: {
        const uint8_t *qs = p + 2 + 8 * ib; uint32_t a; memcpy(&a, p + 66 + 4 * ib, 4);
        uint32_t g[8] = { iq3xxs_grid[qs[0]], iq3xxs_grid[qs[1]], iq3xxs_grid[qs[2]], iq3xxs_grid[qs[3]],
                          iq3xxs_grid[qs[4]], iq3xxs_grid[qs[5]], iq3xxs_grid[qs[6]], iq3xxs_grid[qs[7]] };
        int8x16_t g0 = vreinterpretq_s8_u32(vld1q_u32(g)), g1 = vreinterpretq_s8_u32(vld1q_u32(g + 4));
        int8x16_t s0 = vcombine_s8(V8(sgn7 + (a & 127)), V8(sgn7 + ((a >> 7) & 127)));
        int8x16_t s1 = vcombine_s8(V8(sgn7 + ((a >> 14) & 127)), V8(sgn7 + ((a >> 21) & 127)));
        *w0 = vmulq_s8(g0, s0); *w1 = vmulq_s8(g1, s1); *ls0 = *ls1 = 2 * (a >> 28) + 1; break; }
    case NF_IQ3S: {
        const uint8_t *qs = p + 2 + 8 * ib; const uint32_t qh = p[66 + ib]; const uint8_t *sg = p + 74 + 4 * ib;
        uint32_t g[8] = { iq3s_grid[qs[0] | ((qh << 8) & 256)], iq3s_grid[qs[1] | ((qh << 7) & 256)],
                          iq3s_grid[qs[2] | ((qh << 6) & 256)], iq3s_grid[qs[3] | ((qh << 5) & 256)],
                          iq3s_grid[qs[4] | ((qh << 4) & 256)], iq3s_grid[qs[5] | ((qh << 3) & 256)],
                          iq3s_grid[qs[6] | ((qh << 2) & 256)], iq3s_grid[qs[7] | ((qh << 1) & 256)] };
        int8x16_t g0 = vreinterpretq_s8_u32(vld1q_u32(g)), g1 = vreinterpretq_s8_u32(vld1q_u32(g + 4));
        int8x16_t s0 = vcombine_s8(V8(sgn8 + sg[0]), V8(sgn8 + sg[1]));
        int8x16_t s1 = vcombine_s8(V8(sgn8 + sg[2]), V8(sgn8 + sg[3]));
        *w0 = vmulq_s8(g0, s0); *w1 = vmulq_s8(g1, s1);
        *ls0 = *ls1 = 2 * ((p[106 + ib / 2] >> 4 * (ib & 1)) & 15) + 1; break; }
    }
}
#endif

__attribute__((always_inline)) static inline void mm_iq_t(const int fmt, const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    const int nsb = m->K / 256, SB = iq_sb_bytes(fmt);
    const float fac = iq_factor(fmt) * scale;
    for (int r = r0; r < r1; r++) {
        const uint8_t *row = m->data + (size_t)r * m->stride;
        __builtin_prefetch(row + m->stride); __builtin_prefetch(row + m->stride + 64);
        for (int n0 = 0; n0 < x->N; n0 += 4) {
            const int nt = x->N - n0 < 4 ? x->N - n0 : 4;
            float sum[4] = {0, 0, 0, 0};
            for (int i = 0; i < nsb; i++) {
                const uint8_t *p = row + (size_t)i * SB;
                const float d = h2f(p);
#if defined(__aarch64__)
                if (nt == 1) {
                    const int8_t *xq = x->q[n0] + 256 * i;
                    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
                    const int32x4_t z = vdupq_n_s32(0);
                    for (int ib = 0; ib < 8; ib += 2) {
                        int8x16_t w0, w1, w2, w3; int l0, l1, l2, l3;
                        iq_decode_neon(fmt, p, ib, &w0, &w1, &l0, &l1);
                        iq_decode_neon(fmt, p, ib + 1, &w2, &w3, &l2, &l3);
                        int8x16_t x0 = vld1q_s8(xq + 32 * ib), x1 = vld1q_s8(xq + 32 * ib + 16);
                        int8x16_t x2 = vld1q_s8(xq + 32 * ib + 32), x3 = vld1q_s8(xq + 32 * ib + 48);
                        if (fmt == NF_IQ2XS) {
                            acc0 = vmlaq_n_s32(acc0, vdotq_s32(z, w0, x0), l0); acc1 = vmlaq_n_s32(acc1, vdotq_s32(z, w1, x1), l1);
                            acc0 = vmlaq_n_s32(acc0, vdotq_s32(z, w2, x2), l2); acc1 = vmlaq_n_s32(acc1, vdotq_s32(z, w3, x3), l3);
                        } else {
                            acc0 = vmlaq_n_s32(acc0, vdotq_s32(vdotq_s32(z, w0, x0), w1, x1), l0);
                            acc1 = vmlaq_n_s32(acc1, vdotq_s32(vdotq_s32(z, w2, x2), w3, x3), l2);
                        }
                    }
                    sum[0] += d * x->d[n0][i] * (float)vaddvq_s32(vaddq_s32(acc0, acc1));
                    continue;
                }
                int32x4_t acc[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
                for (int ib = 0; ib < 8; ib++) {
                    int8x16_t w0, w1; int ls0, ls1;
                    iq_decode_neon(fmt, p, ib, &w0, &w1, &ls0, &ls1);
                    for (int n = 0; n < nt; n++) {
                        const int8_t *xq = x->q[n0 + n] + 256 * i + 32 * ib;
                        const int32x4_t z = vdupq_n_s32(0);
                        if (fmt != NF_IQ2XS) acc[n] = vmlaq_n_s32(acc[n], vdotq_s32(vdotq_s32(z, w0, vld1q_s8(xq)), w1, vld1q_s8(xq + 16)), ls0);
                        else {
                            acc[n] = vmlaq_n_s32(acc[n], vdotq_s32(z, w0, vld1q_s8(xq)), ls0);
                            acc[n] = vmlaq_n_s32(acc[n], vdotq_s32(z, w1, vld1q_s8(xq + 16)), ls1);
                        }
                    }
                }
                for (int n = 0; n < nt; n++) sum[n] += d * x->d[n0 + n][i] * (float)vaddvq_s32(acc[n]);
#else
                int acc[4] = {0, 0, 0, 0};
                for (int ib = 0; ib < 8; ib++) {
                    int8_t w[32]; int ls0, ls1;
                    iq_decode_c(fmt, p, ib, w, &ls0, &ls1);
                    for (int n = 0; n < nt; n++) {
                        const int8_t *xq = x->q[n0 + n] + 256 * i + 32 * ib;
                        int s0 = 0, s1 = 0;
                        for (int j = 0; j < 16; j++) { s0 += w[j] * xq[j]; s1 += w[16 + j] * xq[16 + j]; }
                        acc[n] += s0 * ls0 + s1 * ls1;
                    }
                }
                for (int n = 0; n < nt; n++) sum[n] += d * x->d[n0 + n][i] * (float)acc[n];
#endif
            }
            for (int n = 0; n < nt; n++) y[(size_t)(n0 + n) * ldy + r] = sum[n] * fac;
        }
    }
}
static void mm_iq(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    sgn_init();
    switch (m->fmt) {
        case NF_IQ2XXS: mm_iq_t(NF_IQ2XXS, m, x, y, ldy, scale, r0, r1); break;
        case NF_IQ2XS: mm_iq_t(NF_IQ2XS, m, x, y, ldy, scale, r0, r1); break;
        case NF_IQ3XXS: mm_iq_t(NF_IQ3XXS, m, x, y, ldy, scale, r0, r1); break;
        default: mm_iq_t(NF_IQ3S, m, x, y, ldy, scale, r0, r1); break;
    }
}

// ---------------------------------------------------------------- Q2R / Q3R (decode-cheap experts)
// per (4-row group, 64-wide block): 4 x qb code bytes, then d0 m0 .. d3 m3 (fp16).  w = d*q + m.
// code byte j bits 2k..2k+1 = low bits of weight 16k+j; Q3R high bit of weight 16k+j is bit 2k+(j>>3) of byte 16+(j&7)
static void mm_qr_generic(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    const int bits = m->fmt == NF_Q2R ? 2 : 3, qb = bits == 2 ? 16 : 24, BB = 4 * qb + 16, nb = m->K / 64;
    for (int g = r0 / 4; g < r1 / 4; g++) {
        const uint8_t *p = m->data + (size_t)g * m->stride;
        float acc[NORD_MAXT][4] = { { 0 } };
        for (int b = 0; b < nb; b++, p += BB) {
            for (int r = 0; r < 4; r++) {
                const uint8_t *q = p + r * qb; int8_t L[64];
                for (int k = 0; k < 4; k++) for (int j = 0; j < 16; j++) {
                    int v = (q[j] >> (2 * k)) & 3;
                    if (bits == 3) v |= ((q[16 + (j & 7)] >> (2 * k + (j >> 3))) & 1) << 2;
                    L[16 * k + j] = v;
                }
                float d = h2f(p + 4 * qb + 4 * r), mm = h2f(p + 4 * qb + 4 * r + 2);
                for (int n = 0; n < x->N; n++) {
                    const int8_t *xq = x->q[n] + 64 * b; int s = 0;
                    for (int i = 0; i < 64; i++) s += L[i] * xq[i];
                    acc[n][r] += d * (float)s * x->d[n][b] + mm * x->s[n][b];
                }
            }
        }
        for (int n = 0; n < x->N; n++) for (int r = 0; r < 4; r++) y[(size_t)n * ldy + 4 * g + r] = acc[n][r] * scale;
    }
}
#if defined(__aarch64__)
static inline __attribute__((always_inline)) void mm_qr_t(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1, const int bits) {
    const int qb = bits == 2 ? 16 : 24, BB = 4 * qb + 16, nb = m->K / 64, N = x->N;
    const uint8x16_t m3 = vdupq_n_u8(3), m4 = vdupq_n_u8(4);
    static const int8_t shv[4][16] = { { 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1 }, { 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1 },
                                       { -2, -2, -2, -2, -2, -2, -2, -2, -3, -3, -3, -3, -3, -3, -3, -3 }, { -4, -4, -4, -4, -4, -4, -4, -4, -5, -5, -5, -5, -5, -5, -5, -5 } };
    const int8x16_t sh0 = vld1q_s8(shv[0]), sh1 = vld1q_s8(shv[1]), sh2 = vld1q_s8(shv[2]), sh3 = vld1q_s8(shv[3]);
    for (int g = r0 / 4; g < r1 / 4; g++) {
        const uint8_t *p = m->data + (size_t)g * m->stride;
        float32x4_t acc[NORD_MAXT];
        for (int n = 0; n < N; n++) acc[n] = vdupq_n_f32(0);
        for (int b = 0; b < nb; b++, p += BB) {
            __builtin_prefetch(p + 8 * BB);
            int8x16_t L[4][4];
            for (int r = 0; r < 4; r++) {
                uint8x16_t v = vld1q_u8(p + r * qb);
                uint8x16_t l0 = vandq_u8(v, m3), l1 = vandq_u8(vshrq_n_u8(v, 2), m3), l2 = vandq_u8(vshrq_n_u8(v, 4), m3), l3 = vshrq_n_u8(v, 6);
                if (bits == 3) {
                    uint8x8_t h = vld1_u8(p + r * qb + 16); uint8x16_t hh = vcombine_u8(h, h);
                    l0 = vorrq_u8(l0, vandq_u8(vshlq_u8(hh, sh0), m4)); l1 = vorrq_u8(l1, vandq_u8(vshlq_u8(hh, sh1), m4));
                    l2 = vorrq_u8(l2, vandq_u8(vshlq_u8(hh, sh2), m4)); l3 = vorrq_u8(l3, vandq_u8(vshlq_u8(hh, sh3), m4));
                }
                L[r][0] = vreinterpretq_s8_u8(l0); L[r][1] = vreinterpretq_s8_u8(l1); L[r][2] = vreinterpretq_s8_u8(l2); L[r][3] = vreinterpretq_s8_u8(l3);
            }
            float16x8_t dmv = vld1q_f16((const __fp16 *)(p + 4 * qb));
            float32x4_t lo = vcvt_f32_f16(vget_low_f16(dmv)), hi = vcvt_f32_f16(vget_high_f16(dmv));
            float32x4_t d = vuzp1q_f32(lo, hi), mm = vuzp2q_f32(lo, hi);
            for (int n = 0; n < N; n++) {
                const int8_t *xq = x->q[n] + 64 * b;
                int8x16_t x0 = vld1q_s8(xq), x1 = vld1q_s8(xq + 16), x2 = vld1q_s8(xq + 32), x3 = vld1q_s8(xq + 48);
                int32x4_t a[4];
                for (int r = 0; r < 4; r++) {
                    int32x4_t t = vdotq_s32(vdupq_n_s32(0), L[r][0], x0);
                    t = vdotq_s32(t, L[r][1], x1); t = vdotq_s32(t, L[r][2], x2); a[r] = vdotq_s32(t, L[r][3], x3);
                }
                int32x4_t s = vpaddq_s32(vpaddq_s32(a[0], a[1]), vpaddq_s32(a[2], a[3]));
                acc[n] = vfmaq_n_f32(acc[n], vmulq_f32(d, vcvtq_f32_s32(s)), x->d[n][b]);
                acc[n] = vfmaq_n_f32(acc[n], mm, x->s[n][b]);
            }
        }
        for (int n = 0; n < N; n++) vst1q_f32(y + (size_t)n * ldy + 4 * g, vmulq_n_f32(acc[n], scale));
    }
}
static void mm_q2r(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) { mm_qr_t(m, x, y, ldy, scale, r0, r1, 2); }
static void mm_q3r(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) { mm_qr_t(m, x, y, ldy, scale, r0, r1, 3); }
#endif

void mat_mul_rows(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    switch (m->fmt) {
#if defined(__aarch64__)
        case NF_Q2R: mm_q2r(m, x, y, ldy, scale, r0, r1); return;
        case NF_Q3R: mm_q3r(m, x, y, ldy, scale, r0, r1); return;
#else
        case NF_Q2R: case NF_Q3R: mm_qr_generic(m, x, y, ldy, scale, r0, r1); return;
#endif
#if defined(__aarch64__)
        case NF_Q8S: mm_q8s(m, x, y, ldy, scale, r0, r1); return;
#else
        case NF_Q8S: if (NORD_AVX2 && !nord_generic()) mm_q8s_avx2(m, x, y, ldy, scale, r0, r1); else mm_q8s_generic(m, x, y, ldy, scale, r0, r1); return;
#endif
        case NF_NVQ2: if (nvq_old()) mm_nvq2(m, x, y, ldy, scale, r0, r1); else nvq2_rows_batch(m, x, y, ldy, scale, r0, r1); return;
#if NORD_AVX2
        case NF_Q4S: case NF_Q4SA: case NF_Q4T: case NF_Q4TA: if (!nord_generic()) { mm_q4s_avx2(m, x, y, ldy, scale, r0, r1); return; } break;
#endif
        default: break;
    }
    switch (m->fmt) {
        case NF_Q4S: case NF_Q4SA: mm_q4s(m, x, y, ldy, scale, r0, r1); return;
        case NF_Q4T: case NF_Q4TA: mm_q4t(m, x, y, ldy, scale, r0, r1); return;
        case NF_F32: mm_f32(m, x, y, ldy, scale, r0, r1); return;
#if defined(__aarch64__)
        case NF_Q8X4: mm_q8x4(m, x, y, ldy, scale, r0, r1); return;
        case NF_Q4X4: mm_q4x4(m, x, y, ldy, scale, r0, r1); return;
        case NF_IQ4X4: mm_iq4x4(m, x, y, ldy, scale, r0, r1); return;
        case NF_Q41X4: mm_q41x4(m, x, y, ldy, scale, r0, r1); return;
#else
        case NF_Q8X4: case NF_Q4X4: case NF_IQ4X4: if (NORD_AVX2 && !nord_generic()) mm_x4_avx2(m, x, y, ldy, scale, r0, r1); else mm_x4_generic(m, x, y, ldy, scale, r0, r1); return;
        case NF_Q41X4: mm_x4_generic(m, x, y, ldy, scale, r0, r1); return;
#endif
        default: mm_iq(m, x, y, ldy, scale, r0, r1); return;
    }
}
