// NVQ2 (V2K4-F16) batched expert kernel: nvq2_rows_batch, a drop-in for the engine's mm_nvq2 (fmt NF_NVQ2, act ACT_Q8K).
// Same calling convention as mat_mul_rows: y[n*ldy + r] = scale * dot(row r, x_n), r in [r0, r1), n in [0, x->N), N <= 16.
//
// Layout (quant/nvq_convert.py): Mat.data = 16 books x [16 int8 c0][16 int8 c1] (512 B), then M rows of stride 2 + K/64 + K/4:
//   fp16 D | K/64 meta (lo nibble s, hi nibble book) | K/4 code bytes.  64-chunk c, code byte j: lo -> w[j] = c0[lo],
//   w[16+j] = c1[lo]; hi -> w[32+j] = c0[hi], w[48+j] = c1[hi]; all times D*(s+1).
//
// Paths (default in brackets); every one decodes a 64-weight chunk of a row once (4 TBL) and reuses it for all tokens of a tile:
//  * N >= 3 [lane v3]: activations of 4 tokens are interleaved once per call into [k/4][4 tokens][4 k] so one 16-byte
//    register holds 4 k of 4 tokens. A decoded weight register (16 k of one row) is used through SDOT-by-element:
//    acc(4 tokens) += X[k4] . W[lane]: 16 SDOT per 64 weights x 4 tokens, no horizontal reductions; 4 rows at a time with
//    their SDOT chains interleaved (in-order A55), each row's codebook pair loaded once per chunk, activations shared by the
//    4 rows. Tokens beyond N in the last quad are zero. Next 4-row group software-prefetched.
//  * N <= 2 [per-row]: one row at a time, 1-2 tokens per decode (as the engine's nvq_t1/t2, plus prefetch).
//  * lane v1/v2 and the 4-row "rowquad" small-N path are kept for the bench (nvqb_lanev / nvqb_small).
// Rows go in groups of 4 (the engine's row chunks are multiples of 4); unaligned starts and tails use a scalar row.
// K must be a multiple of 256 (ACT_Q8K blocks). Stack use: 4*K*ceil(N/4) bytes (32 KB at K=2048, N=16).
// Non-aarch64 builds get the scalar path (or the NEON paths through neon_emu.h with -DNVQB_EMU, for host checks).
#include "../nord/nord.h"
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#define NVQB_SIMD 1
#elif defined(NVQB_EMU)
#include "neon_emu.h"
#define NVQB_SIMD 1
#define __builtin_prefetch(...) ((void)0)
#else
#define NVQB_SIMD 0
#endif

static inline float nvqb_h2f(const uint8_t *p) {   // IEEE half -> float (portable)
    uint16_t h; memcpy(&h, p, 2); uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023, u;
    if (e == 31) u = s | 0x7f800000 | (m << 13);
    else if (e) u = s | ((e + 112) << 23) | (m << 13);
    else if (!m) u = s;
    else { e = 113; while (!(m & 1024)) { m <<= 1; e--; } u = s | (e << 23) | ((m & 1023) << 13); }
    float f; memcpy(&f, &u, 4); return f;
}


// scalar row (tails, unaligned starts, non-SIMD builds)

static void nvqb_row_scalar(const Mat *m, const Act *x, float *y, int ldy, float scale, int r) {
    const int nch = m->K / 64; const int8_t *books = (const int8_t *)m->data;
    const uint8_t *row = m->data + 512 + (size_t)r * m->stride, *meta = row + 2, *codes = row + 2 + nch;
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
        y[(size_t)n * ldy + r] = scale * nvqb_h2f(row) * accf;
    }
}

#if NVQB_SIMD
static int nvqb_pf = 1;   // software prefetch distance in 4-row groups (0 = off)

// ---------------------------------------------------------------- rowquad path (N = 1, 2)
#define NVQB_DEC(p, i)                                                                                         \
    do {                                                                                                       \
        const uint8_t mb = (p)[2 + c]; const int8_t *cb = books + (mb >> 4) * 32; sv[i] = 1 + (mb & 15);       \
        const int8x16_t t0 = vld1q_s8(cb), t1 = vld1q_s8(cb + 16);                                             \
        const uint8x16_t v = vld1q_u8((p) + 2 + nch + c * 16), lo = vandq_u8(v, m4), hi = vshrq_n_u8(v, 4);     \
        W##i##0 = vqtbl1q_s8(t0, lo); W##i##1 = vqtbl1q_s8(t1, lo); W##i##2 = vqtbl1q_s8(t0, hi); W##i##3 = vqtbl1q_s8(t1, hi); \
    } while (0)
#define NVQB_RQ(NT)                                                                                            \
static void nvqb_rq##NT(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {           \
    const int nch = m->K / 64; const size_t st = m->stride;                                                    \
    const int8_t *books = (const int8_t *)m->data; const uint8_t *rows = m->data + 512;                        \
    const uint8x16_t m4 = vdupq_n_u8(15);                                                                      \
    for (int r = r0; r < r1; r += 4) {                                                                         \
        const uint8_t *p0 = rows + (size_t)r * st, *p1 = p0 + st, *p2 = p1 + st, *p3 = p2 + st;                \
        float32x4_t accf[NT]; for (int n = 0; n < NT; n++) accf[n] = vdupq_n_f32(0);                           \
        for (int b = 0; b < nch; b += 4) {                                                                     \
            int32x4_t ia[NT]; for (int n = 0; n < NT; n++) ia[n] = vdupq_n_s32(0);                             \
            for (int c = b; c < b + 4; c++) {                                                                  \
                int32_t sv[4] __attribute__((aligned(16)));                                                    \
                int8x16_t W00, W01, W02, W03, W10, W11, W12, W13, W20, W21, W22, W23, W30, W31, W32, W33;      \
                NVQB_DEC(p0, 0); NVQB_DEC(p1, 1); NVQB_DEC(p2, 2); NVQB_DEC(p3, 3);                            \
                const int32x4_t s4 = vld1q_s32(sv);                                                            \
                for (int n = 0; n < NT; n++) {                                                                 \
                    const int8_t *xp = x->q[n] + c * 64;                                                       \
                    const int8x16_t x0 = vld1q_s8(xp), x1 = vld1q_s8(xp + 16), x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48); \
                    const int32x4_t z = vdupq_n_s32(0);                                                        \
                    int32x4_t a0 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(z, W00, x0), W01, x1), W02, x2), W03, x3);      \
                    int32x4_t a1 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(z, W10, x0), W11, x1), W12, x2), W13, x3);      \
                    int32x4_t a2 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(z, W20, x0), W21, x1), W22, x2), W23, x3);      \
                    int32x4_t a3 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(z, W30, x0), W31, x1), W32, x2), W33, x3);      \
                    ia[n] = vmlaq_s32(ia[n], vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)), s4);           \
                }                                                                                              \
            }                                                                                                  \
            for (int n = 0; n < NT; n++) accf[n] = vfmaq_n_f32(accf[n], vcvtq_f32_s32(ia[n]), x->d[n][b / 4]); \
        }                                                                                                      \
        float dv[4] __attribute__((aligned(16))) = { nvqb_h2f(p0), nvqb_h2f(p1), nvqb_h2f(p2), nvqb_h2f(p3) };  \
        const float32x4_t D4 = vmulq_n_f32(vld1q_f32(dv), scale);                                              \
        for (int n = 0; n < NT; n++) vst1q_f32(y + (size_t)n * ldy + r, vmulq_f32(accf[n], D4));               \
    }                                                                                                          \
}
NVQB_RQ(1) NVQB_RQ(2)

// ---------------------------------------------------------------- lane path (N >= 3)
// xi: interleaved activations of one token quad, K*4 bytes: xi[16*k4 + 4*t + j] = x_t[4*k4 + j]; xdq[b] = 4 tokens' scales.
static void nvqb_interleave(const Act *x, int n0, int K, int8_t *xi, float *xdq) {
    static const int8_t zero[64] __attribute__((aligned(16))) = { 0 };
    const int8_t *s[4]; int inc[4];
    for (int t = 0; t < 4; t++) { int n = n0 + t; s[t] = n < x->N ? x->q[n] : zero; inc[t] = n < x->N ? 16 : 0; }
    for (int k = 0; k < K; k += 16, xi += 64) {
        int32x4_t a = vreinterpretq_s32_s8(vld1q_s8(s[0])), b = vreinterpretq_s32_s8(vld1q_s8(s[1]));
        int32x4_t c = vreinterpretq_s32_s8(vld1q_s8(s[2])), d = vreinterpretq_s32_s8(vld1q_s8(s[3]));
        s[0] += inc[0]; s[1] += inc[1]; s[2] += inc[2]; s[3] += inc[3];
        int32x4_t t0 = vtrn1q_s32(a, b), t1 = vtrn2q_s32(a, b), t2 = vtrn1q_s32(c, d), t3 = vtrn2q_s32(c, d);
        vst1q_s8(xi,      vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2))));
        vst1q_s8(xi + 16, vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3))));
        vst1q_s8(xi + 32, vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2))));
        vst1q_s8(xi + 48, vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3))));
    }
    for (int b = 0; b < K / 256; b++)
        for (int t = 0; t < 4; t++) xdq[4 * b + t] = n0 + t < x->N ? x->d[n0 + t][b] : 0.f;
}

// one row of the 4-row group: decode chunk c and accumulate 4 tokens into ii
#define NVQB_LROW(p, ii)                                                                                       \
    do {                                                                                                       \
        const uint8_t mb = (p)[2 + c]; const int8_t *cb = books + (mb >> 4) * 32;                              \
        const int8x16_t t0 = vld1q_s8(cb), t1 = vld1q_s8(cb + 16);                                             \
        const uint8x16_t v = vld1q_u8((p) + 2 + nch + c * 16), lo = vandq_u8(v, m4), hi = vshrq_n_u8(v, 4);     \
        const int8x16_t w0 = vqtbl1q_s8(t0, lo), w1 = vqtbl1q_s8(t1, lo), w2 = vqtbl1q_s8(t0, hi), w3 = vqtbl1q_s8(t1, hi); \
        int32x4_t ta = vdotq_laneq_s32(vdupq_n_s32(0), X0, w0, 0), tb = vdotq_laneq_s32(vdupq_n_s32(0), X8, w2, 0); \
        ta = vdotq_laneq_s32(ta, X1, w0, 1);  tb = vdotq_laneq_s32(tb, X9, w2, 1);                             \
        ta = vdotq_laneq_s32(ta, X2, w0, 2);  tb = vdotq_laneq_s32(tb, X10, w2, 2);                            \
        ta = vdotq_laneq_s32(ta, X3, w0, 3);  tb = vdotq_laneq_s32(tb, X11, w2, 3);                            \
        ta = vdotq_laneq_s32(ta, X4, w1, 0);  tb = vdotq_laneq_s32(tb, X12, w3, 0);                            \
        ta = vdotq_laneq_s32(ta, X5, w1, 1);  tb = vdotq_laneq_s32(tb, X13, w3, 1);                            \
        ta = vdotq_laneq_s32(ta, X6, w1, 2);  tb = vdotq_laneq_s32(tb, X14, w3, 2);                            \
        ta = vdotq_laneq_s32(ta, X7, w1, 3);  tb = vdotq_laneq_s32(tb, X15, w3, 3);                            \
        ii = vmlaq_n_s32(ii, vaddq_s32(ta, tb), 1 + (mb & 15));                                               \
    } while (0)

static void nvqb_lane(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    const int K = m->K, nch = K / 64, nq = (x->N + 3) / 4; const size_t st = m->stride;
    const int8_t *books = (const int8_t *)m->data; const uint8_t *rows = m->data + 512;
    const uint8x16_t m4 = vdupq_n_u8(15);
    int8_t xi[4 * K * nq] __attribute__((aligned(64))); float xdq[4 * (K / 256) * nq] __attribute__((aligned(16)));
    for (int q = 0; q < nq; q++) nvqb_interleave(x, 4 * q, K, xi + (size_t)q * 4 * K, xdq + q * 4 * (K / 256));
    for (int r = r0; r < r1; r += 4) {
        const uint8_t *p0 = rows + (size_t)r * st, *p1 = p0 + st, *p2 = p1 + st, *p3 = p2 + st;
        const float D0 = nvqb_h2f(p0) * scale, D1 = nvqb_h2f(p1) * scale, D2 = nvqb_h2f(p2) * scale, D3 = nvqb_h2f(p3) * scale;
        for (int q = 0; q < nq; q++) {
            const int8_t *xq = xi + (size_t)q * 4 * K; const float *xd = xdq + q * 4 * (K / 256);
            float32x4_t f0 = vdupq_n_f32(0), f1 = f0, f2 = f0, f3 = f0;
            for (int b = 0; b < nch; b += 4) {
                int32x4_t i0 = vdupq_n_s32(0), i1 = i0, i2 = i0, i3 = i0;
                for (int c = b; c < b + 4; c++) {
                    const int8_t *xc = xq + c * 256;
                    const int8x16_t X0 = vld1q_s8(xc), X1 = vld1q_s8(xc + 16), X2 = vld1q_s8(xc + 32), X3 = vld1q_s8(xc + 48);
                    const int8x16_t X4 = vld1q_s8(xc + 64), X5 = vld1q_s8(xc + 80), X6 = vld1q_s8(xc + 96), X7 = vld1q_s8(xc + 112);
                    const int8x16_t X8 = vld1q_s8(xc + 128), X9 = vld1q_s8(xc + 144), X10 = vld1q_s8(xc + 160), X11 = vld1q_s8(xc + 176);
                    const int8x16_t X12 = vld1q_s8(xc + 192), X13 = vld1q_s8(xc + 208), X14 = vld1q_s8(xc + 224), X15 = vld1q_s8(xc + 240);
                    NVQB_LROW(p0, i0); NVQB_LROW(p1, i1); NVQB_LROW(p2, i2); NVQB_LROW(p3, i3);
                }
                const float32x4_t xb = vld1q_f32(xd + b);   // xd + 4*(b/4): 4 tokens' scales of this 256-block
                f0 = vfmaq_f32(f0, vcvtq_f32_s32(i0), xb); f1 = vfmaq_f32(f1, vcvtq_f32_s32(i1), xb);
                f2 = vfmaq_f32(f2, vcvtq_f32_s32(i2), xb); f3 = vfmaq_f32(f3, vcvtq_f32_s32(i3), xb);
            }
            f0 = vmulq_n_f32(f0, D0); f1 = vmulq_n_f32(f1, D1); f2 = vmulq_n_f32(f2, D2); f3 = vmulq_n_f32(f3, D3);
            // transpose rows x tokens -> tokens x rows
            float32x4_t u0 = vtrn1q_f32(f0, f1), u1 = vtrn2q_f32(f0, f1), u2 = vtrn1q_f32(f2, f3), u3 = vtrn2q_f32(f2, f3);
            float32x4_t o[4];
            o[0] = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(u0), vreinterpretq_f64_f32(u2)));
            o[1] = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(u1), vreinterpretq_f64_f32(u3)));
            o[2] = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(u0), vreinterpretq_f64_f32(u2)));
            o[3] = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(u1), vreinterpretq_f64_f32(u3)));
            for (int t = 0; t < 4 && 4 * q + t < x->N; t++) vst1q_f32(y + (size_t)(4 * q + t) * ldy + r, o[t]);
        }
    }
}


// lane v2: same math, scheduled for the in-order A55: a chunk is done in two halves (k 0..31 from the lo nibbles, k 32..63
// from the hi nibbles), 8 activation registers per half, and the 4 rows' SDOT chains are interleaved (4 independent chains).
#define NVQB_BK(p, i) mb##i = (p)[2 + c]; cb##i = books + (mb##i >> 4) * 32; v##i = vld1q_u8((p) + 2 + nch + c * 16)
#define NVQB_SD4(X, w, l) a0 = vdotq_laneq_s32(a0, X, w##0, l); a1 = vdotq_laneq_s32(a1, X, w##1, l); \
                          a2 = vdotq_laneq_s32(a2, X, w##2, l); a3 = vdotq_laneq_s32(a3, X, w##3, l)
static void nvqb_lane2(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    const int K = m->K, nch = K / 64, nq = (x->N + 3) / 4; const size_t st = m->stride;
    const int8_t *books = (const int8_t *)m->data; const uint8_t *rows = m->data + 512;
    const uint8x16_t m4 = vdupq_n_u8(15);
    int8_t xi[4 * K * nq] __attribute__((aligned(64))); float xdq[4 * (K / 256) * nq] __attribute__((aligned(16)));
    for (int q = 0; q < nq; q++) nvqb_interleave(x, 4 * q, K, xi + (size_t)q * 4 * K, xdq + q * 4 * (K / 256));
    for (int r = r0; r < r1; r += 4) {
        const uint8_t *p0 = rows + (size_t)r * st, *p1 = p0 + st, *p2 = p1 + st, *p3 = p2 + st;
        const float D0 = nvqb_h2f(p0) * scale, D1 = nvqb_h2f(p1) * scale, D2 = nvqb_h2f(p2) * scale, D3 = nvqb_h2f(p3) * scale;
        for (int q = 0; q < nq; q++) {
            const int8_t *xq = xi + (size_t)q * 4 * K; const float *xd = xdq + q * 4 * (K / 256);
            float32x4_t f0 = vdupq_n_f32(0), f1 = f0, f2 = f0, f3 = f0;
            for (int b = 0; b < nch; b += 4) {
                int32x4_t i0 = vdupq_n_s32(0), i1 = i0, i2 = i0, i3 = i0;
                for (int c = b; c < b + 4; c++) {
                    const int8_t *xc = xq + c * 256;
                    uint8_t mb0, mb1, mb2, mb3; const int8_t *cb0, *cb1, *cb2, *cb3; uint8x16_t v0, v1, v2, v3;
                    NVQB_BK(p0, 0); NVQB_BK(p1, 1); NVQB_BK(p2, 2); NVQB_BK(p3, 3);
                    int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
                    {   // k 0..31: lo nibbles, c0 then c1
                        const uint8x16_t l0 = vandq_u8(v0, m4), l1 = vandq_u8(v1, m4), l2 = vandq_u8(v2, m4), l3 = vandq_u8(v3, m4);
                        int8x16_t w0 = vqtbl1q_s8(vld1q_s8(cb0), l0), w1 = vqtbl1q_s8(vld1q_s8(cb1), l1), w2 = vqtbl1q_s8(vld1q_s8(cb2), l2), w3 = vqtbl1q_s8(vld1q_s8(cb3), l3);
                        int8x16_t X = vld1q_s8(xc); NVQB_SD4(X, w, 0); X = vld1q_s8(xc + 16); NVQB_SD4(X, w, 1);
                        X = vld1q_s8(xc + 32); NVQB_SD4(X, w, 2); X = vld1q_s8(xc + 48); NVQB_SD4(X, w, 3);
                        w0 = vqtbl1q_s8(vld1q_s8(cb0 + 16), l0); w1 = vqtbl1q_s8(vld1q_s8(cb1 + 16), l1); w2 = vqtbl1q_s8(vld1q_s8(cb2 + 16), l2); w3 = vqtbl1q_s8(vld1q_s8(cb3 + 16), l3);
                        X = vld1q_s8(xc + 64); NVQB_SD4(X, w, 0); X = vld1q_s8(xc + 80); NVQB_SD4(X, w, 1);
                        X = vld1q_s8(xc + 96); NVQB_SD4(X, w, 2); X = vld1q_s8(xc + 112); NVQB_SD4(X, w, 3);
                    }
                    {   // k 32..63: hi nibbles
                        const uint8x16_t h0 = vshrq_n_u8(v0, 4), h1 = vshrq_n_u8(v1, 4), h2 = vshrq_n_u8(v2, 4), h3 = vshrq_n_u8(v3, 4);
                        int8x16_t w0 = vqtbl1q_s8(vld1q_s8(cb0), h0), w1 = vqtbl1q_s8(vld1q_s8(cb1), h1), w2 = vqtbl1q_s8(vld1q_s8(cb2), h2), w3 = vqtbl1q_s8(vld1q_s8(cb3), h3);
                        int8x16_t X = vld1q_s8(xc + 128); NVQB_SD4(X, w, 0); X = vld1q_s8(xc + 144); NVQB_SD4(X, w, 1);
                        X = vld1q_s8(xc + 160); NVQB_SD4(X, w, 2); X = vld1q_s8(xc + 176); NVQB_SD4(X, w, 3);
                        w0 = vqtbl1q_s8(vld1q_s8(cb0 + 16), h0); w1 = vqtbl1q_s8(vld1q_s8(cb1 + 16), h1); w2 = vqtbl1q_s8(vld1q_s8(cb2 + 16), h2); w3 = vqtbl1q_s8(vld1q_s8(cb3 + 16), h3);
                        X = vld1q_s8(xc + 192); NVQB_SD4(X, w, 0); X = vld1q_s8(xc + 208); NVQB_SD4(X, w, 1);
                        X = vld1q_s8(xc + 224); NVQB_SD4(X, w, 2); X = vld1q_s8(xc + 240); NVQB_SD4(X, w, 3);
                    }
                    i0 = vmlaq_n_s32(i0, a0, 1 + (mb0 & 15)); i1 = vmlaq_n_s32(i1, a1, 1 + (mb1 & 15));
                    i2 = vmlaq_n_s32(i2, a2, 1 + (mb2 & 15)); i3 = vmlaq_n_s32(i3, a3, 1 + (mb3 & 15));
                }
                const float32x4_t xb = vld1q_f32(xd + b);
                f0 = vfmaq_f32(f0, vcvtq_f32_s32(i0), xb); f1 = vfmaq_f32(f1, vcvtq_f32_s32(i1), xb);
                f2 = vfmaq_f32(f2, vcvtq_f32_s32(i2), xb); f3 = vfmaq_f32(f3, vcvtq_f32_s32(i3), xb);
            }
            f0 = vmulq_n_f32(f0, D0); f1 = vmulq_n_f32(f1, D1); f2 = vmulq_n_f32(f2, D2); f3 = vmulq_n_f32(f3, D3);
            float32x4_t u0 = vtrn1q_f32(f0, f1), u1 = vtrn2q_f32(f0, f1), u2 = vtrn1q_f32(f2, f3), u3 = vtrn2q_f32(f2, f3);
            float32x4_t o[4];
            o[0] = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(u0), vreinterpretq_f64_f32(u2)));
            o[1] = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(u1), vreinterpretq_f64_f32(u3)));
            o[2] = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(u0), vreinterpretq_f64_f32(u2)));
            o[3] = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(u1), vreinterpretq_f64_f32(u3)));
            for (int t = 0; t < 4 && 4 * q + t < x->N; t++) vst1q_f32(y + (size_t)(4 * q + t) * ldy + r, o[t]);
        }
    }
}

// lane v3 (A55): each row's codebook pair is loaded once per chunk, lo/hi nibbles split up front, activations streamed one
// register at a time; 4 interleaved SDOT chains (one per row).
#define NVQB_SDX(off, w, l) { const int8x16_t X = vld1q_s8(xc + (off)); NVQB_SD4(X, w, l); }
static void nvqb_lane3(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    const int K = m->K, nch = K / 64, nq = (x->N + 3) / 4; const size_t st = m->stride;
    const int8_t *books = (const int8_t *)m->data; const uint8_t *rows = m->data + 512;
    const uint8x16_t m4 = vdupq_n_u8(15);
    int8_t xi[4 * K * nq] __attribute__((aligned(64))); float xdq[4 * (K / 256) * nq] __attribute__((aligned(16)));
    for (int q = 0; q < nq; q++) nvqb_interleave(x, 4 * q, K, xi + (size_t)q * 4 * K, xdq + q * 4 * (K / 256));
    for (int r = r0; r < r1; r += 4) {
        const uint8_t *p0 = rows + (size_t)r * st, *p1 = p0 + st, *p2 = p1 + st, *p3 = p2 + st;
        const float D0 = nvqb_h2f(p0) * scale, D1 = nvqb_h2f(p1) * scale, D2 = nvqb_h2f(p2) * scale, D3 = nvqb_h2f(p3) * scale;
        for (int q = 0; q < nq; q++) {
            const int8_t *xq = xi + (size_t)q * 4 * K; const float *xd = xdq + q * 4 * (K / 256);
            float f[4][4] __attribute__((aligned(16))) = { { 0 } };
            for (int b = 0; b < nch; b += 4) {
                if (q == 0 && nvqb_pf) { const size_t G = 4 * st; for (size_t o = (size_t)b * G / nch; o < (size_t)(b + 4) * G / nch; o += 64) __builtin_prefetch(p0 + nvqb_pf * G + o); }
                int32x4_t i0 = vdupq_n_s32(0), i1 = i0, i2 = i0, i3 = i0;
                for (int c = b; c < b + 4; c++) {
                    const int8_t *xc = xq + c * 256;
                    uint8_t mb0, mb1, mb2, mb3; const int8_t *cb0, *cb1, *cb2, *cb3; uint8x16_t v0, v1, v2, v3;
                    NVQB_BK(p0, 0); NVQB_BK(p1, 1); NVQB_BK(p2, 2); NVQB_BK(p3, 3);
                    const int8x16_t ta0 = vld1q_s8(cb0), ta1 = vld1q_s8(cb1), ta2 = vld1q_s8(cb2), ta3 = vld1q_s8(cb3);
                    const int8x16_t tb0 = vld1q_s8(cb0 + 16), tb1 = vld1q_s8(cb1 + 16), tb2 = vld1q_s8(cb2 + 16), tb3 = vld1q_s8(cb3 + 16);
                    const uint8x16_t l0 = vandq_u8(v0, m4), l1 = vandq_u8(v1, m4), l2 = vandq_u8(v2, m4), l3 = vandq_u8(v3, m4);
                    const uint8x16_t h0 = vshrq_n_u8(v0, 4), h1 = vshrq_n_u8(v1, 4), h2 = vshrq_n_u8(v2, 4), h3 = vshrq_n_u8(v3, 4);
                    int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
                    int8x16_t w0 = vqtbl1q_s8(ta0, l0), w1 = vqtbl1q_s8(ta1, l1), w2 = vqtbl1q_s8(ta2, l2), w3 = vqtbl1q_s8(ta3, l3);
                    NVQB_SDX(0, w, 0) NVQB_SDX(16, w, 1) NVQB_SDX(32, w, 2) NVQB_SDX(48, w, 3)
                    w0 = vqtbl1q_s8(tb0, l0); w1 = vqtbl1q_s8(tb1, l1); w2 = vqtbl1q_s8(tb2, l2); w3 = vqtbl1q_s8(tb3, l3);
                    NVQB_SDX(64, w, 0) NVQB_SDX(80, w, 1) NVQB_SDX(96, w, 2) NVQB_SDX(112, w, 3)
                    w0 = vqtbl1q_s8(ta0, h0); w1 = vqtbl1q_s8(ta1, h1); w2 = vqtbl1q_s8(ta2, h2); w3 = vqtbl1q_s8(ta3, h3);
                    NVQB_SDX(128, w, 0) NVQB_SDX(144, w, 1) NVQB_SDX(160, w, 2) NVQB_SDX(176, w, 3)
                    w0 = vqtbl1q_s8(tb0, h0); w1 = vqtbl1q_s8(tb1, h1); w2 = vqtbl1q_s8(tb2, h2); w3 = vqtbl1q_s8(tb3, h3);
                    NVQB_SDX(192, w, 0) NVQB_SDX(208, w, 1) NVQB_SDX(224, w, 2) NVQB_SDX(240, w, 3)
                    i0 = vmlaq_n_s32(i0, a0, 1 + (mb0 & 15)); i1 = vmlaq_n_s32(i1, a1, 1 + (mb1 & 15));
                    i2 = vmlaq_n_s32(i2, a2, 1 + (mb2 & 15)); i3 = vmlaq_n_s32(i3, a3, 1 + (mb3 & 15));
                }
                const float32x4_t xb = vld1q_f32(xd + b);
                vst1q_f32(f[0], vfmaq_f32(vld1q_f32(f[0]), vcvtq_f32_s32(i0), xb)); vst1q_f32(f[1], vfmaq_f32(vld1q_f32(f[1]), vcvtq_f32_s32(i1), xb));
                vst1q_f32(f[2], vfmaq_f32(vld1q_f32(f[2]), vcvtq_f32_s32(i2), xb)); vst1q_f32(f[3], vfmaq_f32(vld1q_f32(f[3]), vcvtq_f32_s32(i3), xb));
            }
            for (int t = 0; t < 4 && 4 * q + t < x->N; t++) {
                float *yo = y + (size_t)(4 * q + t) * ldy + r;
                yo[0] = f[0][t] * D0; yo[1] = f[1][t] * D1; yo[2] = f[2][t] * D2; yo[3] = f[3][t] * D3;
            }
        }
    }
}

// ---------------------------------------------------------------- per-row path (one row at a time, NT tokens), as the engine's
#define NVQB_PR(NT)                                                                                            \
static void nvqb_pr##NT(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {           \
    const int nch = m->K / 64; const int8_t *books = (const int8_t *)m->data; const uint8_t *rows = m->data + 512; \
    const uint8x16_t m4 = vdupq_n_u8(15);                                                                      \
    for (int r = r0; r < r1; r++) {                                                                            \
        const uint8_t *row = rows + (size_t)r * m->stride, *meta = row + 2, *codes = row + 2 + nch;             \
        if (nvqb_pf) for (size_t o = 0; o < m->stride; o += 64) __builtin_prefetch(row + 4 * nvqb_pf * m->stride + o); \
        float accf[NT]; for (int n = 0; n < NT; n++) accf[n] = 0;                                               \
        for (int b = 0; b < nch; b += 4) {                                                                     \
            int32x4_t acc[NT]; for (int n = 0; n < NT; n++) acc[n] = vdupq_n_s32(0);                            \
            for (int c = b; c < b + 4; c++) {                                                                  \
                const uint8_t mb = meta[c]; const int8_t *cb = books + (mb >> 4) * 32; const int sc = 1 + (mb & 15); \
                const int8x16_t t0 = vld1q_s8(cb), t1 = vld1q_s8(cb + 16);                                     \
                const uint8x16_t v = vld1q_u8(codes + c * 16), lo = vandq_u8(v, m4), hi = vshrq_n_u8(v, 4);     \
                const int8x16_t w0 = vqtbl1q_s8(t0, lo), w1 = vqtbl1q_s8(t1, lo), w2 = vqtbl1q_s8(t0, hi), w3 = vqtbl1q_s8(t1, hi); \
                for (int n = 0; n < NT; n++) {                                                                 \
                    const int8_t *xp = x->q[n] + c * 64;                                                       \
                    int32x4_t d = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xp)), e = vdotq_s32(vdupq_n_s32(0), w2, vld1q_s8(xp + 32)); \
                    d = vdotq_s32(d, w1, vld1q_s8(xp + 16)); e = vdotq_s32(e, w3, vld1q_s8(xp + 48));           \
                    acc[n] = vmlaq_n_s32(acc[n], vaddq_s32(d, e), sc);                                         \
                }                                                                                              \
            }                                                                                                  \
            for (int n = 0; n < NT; n++) accf[n] += x->d[n][b / 4] * (float)vaddvq_s32(acc[n]);                \
        }                                                                                                      \
        const float D = nvqb_h2f(row) * scale;                                                                 \
        for (int n = 0; n < NT; n++) y[(size_t)n * ldy + r] = D * accf[n];                                     \
    }                                                                                                          \
}
NVQB_PR(1) NVQB_PR(2)

static int nvqb_small = 0;   // N <= 2 path: 0 per-row, 1 rowquad
static int nvqb_lanev = 3;   // lane kernel version for N >= lane_min

static int nvqb_lane_min = 3;   // N at which the lane path takes over (tunable from the bench)

#endif   // NVQB_SIMD

void nvq2_rows_batch(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    const int N = x->N; int r4 = r0 + ((r1 - r0) & ~3); (void)N;
#if NORD_AVX2
    if (!getenv("NORD_GENERIC")) { for (int r = r0; r < r1; r++) nvq2_row_avx2(m, x, y, ldy, scale, r); return; }
#endif
    if (!NVQB_SIMD || (r0 & 3)) { for (int r = r0; r < r1; r++) nvqb_row_scalar(m, x, y, ldy, scale, r); return; }
#if NVQB_SIMD
    if (N >= nvqb_lane_min) { if (nvqb_lanev == 3) nvqb_lane3(m, x, y, ldy, scale, r0, r4); else if (nvqb_lanev == 2) nvqb_lane2(m, x, y, ldy, scale, r0, r4); else nvqb_lane(m, x, y, ldy, scale, r0, r4); }
    else {   // small N: pairs of tokens (+ a single)
        Act a = *x;
        for (int n0 = 0; n0 < N; n0 += 2) {
            for (int i = 0; i < 2 && n0 + i < N; i++) { a.q[i] = x->q[n0 + i]; a.d[i] = x->d[n0 + i]; }
            a.N = N - n0 < 2 ? N - n0 : 2; float *yy = y + (size_t)n0 * ldy;
            if (nvqb_small) { if (a.N == 2) nvqb_rq2(m, &a, yy, ldy, scale, r0, r4); else nvqb_rq1(m, &a, yy, ldy, scale, r0, r4); }
            else { if (a.N == 2) nvqb_pr2(m, &a, yy, ldy, scale, r0, r4); else nvqb_pr1(m, &a, yy, ldy, scale, r0, r4); }
        }
    }
#endif
    for (int r = r4; r < r1; r++) nvqb_row_scalar(m, x, y, ldy, scale, r);
}
