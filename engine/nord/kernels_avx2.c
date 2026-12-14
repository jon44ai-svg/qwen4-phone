// kernels_avx2.c: x86-64 (AVX2 + F16C) backend for the nord weight formats. Same layouts and the same integer math as the
// generic kernels in kernels.c; the only difference is float rounding order. Built only where __AVX2__ is defined.
//
// One idea serves every format: a weight group is 16 bytes = 4 rows x 4 consecutive k (the X4 lane layout), so one
// maddubs + madd gives, per 32-bit lane, the 4-element dot product of one row with 4 activations. Activations are
// broadcast to match with one pshufb. 4-bit codes become int8 through a 16-entry pshufb table (signed nibble or IQ4_NL
// values), the x86 twin of the NEON TBL path. Activations are int8 in [-127, 127] (act_quant), so maddubs never saturates.
#if defined(__AVX2__) && !defined(__aarch64__)
#include "nord.h"
#include <immintrin.h>
#include <string.h>

static inline __m256i dot4(__m256i w, __m256i x) {   // per int32 lane: sum of 4 int8 products
    return _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w)), _mm256_set1_epi16(1));
}
static inline __m128i fold(__m256i v) { return _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)); }   // 4 rows

// activations of one 32-k block arranged for the 4 groups of 16 bytes that pair with x[0..15] (lo) and x[16..31] (hi)
typedef struct { __m256i a0, a1, b0, b1; } XB;   // a: x[0..15] for groups (0,1) and (2,3); b: x[16..31] likewise
static inline XB xblock(const int8_t *x) {
    const __m256i i0 = _mm256_setr_epi8(0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3, 4,5,6,7,4,5,6,7,4,5,6,7,4,5,6,7);
    const __m256i i1 = _mm256_setr_epi8(8,9,10,11,8,9,10,11,8,9,10,11,8,9,10,11, 12,13,14,15,12,13,14,15,12,13,14,15,12,13,14,15);
    const __m256i lo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)x));
    const __m256i hi = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(x + 16)));
    XB r = { _mm256_shuffle_epi8(lo, i0), _mm256_shuffle_epi8(lo, i1), _mm256_shuffle_epi8(hi, i0), _mm256_shuffle_epi8(hi, i1) };
    return r;
}
// 64 code bytes (4 groups; lo nibble k, hi nibble k+16) of 4 rows x 32 k against one activation block -> 4 row sums
static inline __m128i dot_q4(const uint8_t *c, __m256i tab, const XB *x) {
    const __m256i m = _mm256_set1_epi8(15);
    const __m256i c0 = _mm256_loadu_si256((const __m256i *)c), c1 = _mm256_loadu_si256((const __m256i *)(c + 32));
    const __m256i l0 = _mm256_shuffle_epi8(tab, _mm256_and_si256(c0, m)), l1 = _mm256_shuffle_epi8(tab, _mm256_and_si256(c1, m));
    const __m256i h0 = _mm256_shuffle_epi8(tab, _mm256_and_si256(_mm256_srli_epi16(c0, 4), m));
    const __m256i h1 = _mm256_shuffle_epi8(tab, _mm256_and_si256(_mm256_srli_epi16(c1, 4), m));
    __m256i s = _mm256_add_epi32(_mm256_add_epi32(dot4(l0, x->a0), dot4(l1, x->a1)), _mm256_add_epi32(dot4(h0, x->b0), dot4(h1, x->b1)));
    return fold(s);
}
// 128 int8 bytes (8 groups, k = 4g + j) of 4 rows x 32 k
static inline __m128i dot_q8(const int8_t *q, const XB *x) {
    const __m256i v0 = _mm256_loadu_si256((const __m256i *)q), v1 = _mm256_loadu_si256((const __m256i *)(q + 32));
    const __m256i v2 = _mm256_loadu_si256((const __m256i *)(q + 64)), v3 = _mm256_loadu_si256((const __m256i *)(q + 96));
    __m256i s = _mm256_add_epi32(_mm256_add_epi32(dot4(v0, x->a0), dot4(v1, x->a1)), _mm256_add_epi32(dot4(v2, x->b0), dot4(v3, x->b1)));
    return fold(s);
}
static inline __m256i tab_signed4(void) { return _mm256_setr_epi8(0,1,2,3,4,5,6,7,-8,-7,-6,-5,-4,-3,-2,-1, 0,1,2,3,4,5,6,7,-8,-7,-6,-5,-4,-3,-2,-1); }
static inline __m256i tab_iq4nl(void) {
    return _mm256_setr_epi8(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113, -127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);
}
static inline void store4(float *y, int ldy, int n, int r, __m128 acc, float scale) {
    float t[4]; _mm_storeu_ps(t, _mm_mul_ps(acc, _mm_set1_ps(scale)));
    for (int rr = 0; rr < 4; rr++) y[(size_t)n * ldy + r + rr] = t[rr];
}

// Q8X4 / Q4X4 / IQ4X4: per (4-row group, 32 block): 4 x fp16 d, then the codes. act Q8 (scale per 32)
void mm_x4_avx2(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    const int nb = m->K / 32, q8 = m->fmt == NF_Q8X4, BB = q8 ? 136 : 72;
    const __m256i tab = m->fmt == NF_IQ4X4 ? tab_iq4nl() : tab_signed4();
    for (int r = r0; r < r1; r += 4) {
        const uint8_t *g0 = m->data + (size_t)(r / 4) * m->stride;
        for (int n = 0; n < x->N; n++) {
            __m128 acc = _mm_setzero_ps(); const uint8_t *g = g0;
            for (int b = 0; b < nb; b++, g += BB) {
                XB xb = xblock(x->q[n] + 32 * b);
                __m128i s = q8 ? dot_q8((const int8_t *)g + 8, &xb) : dot_q4(g + 8, tab, &xb);
                __m128 d = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)g)), _mm_set1_ps(x->d[n][b]));
                acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(s), d));
            }
            store4(y, ldy, n, r, acc, scale);
        }
    }
}

// Q4S / Q4SA (and Q4T / Q4TA, same layout): per (4-row group, 256 block) 560 B: 4 x f32 d | 8 chunks x 4 rows int8 sc |
// 8 chunks x 64 B codes (Q4X4 lanes, signed nibbles). Q4S: act Q8K (one scale per 256); Q4SA: act Q8B64 (per 64).
void mm_q4s_avx2(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    const int nb = m->K / 256, sa = m->fmt == NF_Q4SA || m->fmt == NF_Q4TA; const __m256i tab = tab_signed4();
    for (int r = r0; r < r1; r += 4) {
        const uint8_t *g0 = m->data + (size_t)(r / 4) * m->stride;
        for (int n = 0; n < x->N; n++) {
            __m128 acc = _mm_setzero_ps(); const uint8_t *g = g0;
            for (int b = 0; b < nb; b++, g += 560) {
                const int8_t *sc = (const int8_t *)g + 16; const uint8_t *q = g + 48; const int8_t *xq = x->q[n] + 256 * b;
                __m128i s = _mm_setzero_si128(); __m128 fs = _mm_setzero_ps();
                for (int ch = 0; ch < 8; ch++) {
                    XB xb = xblock(xq + 32 * ch);
                    int sc4; memcpy(&sc4, sc + 4 * ch, 4);
                    s = _mm_add_epi32(s, _mm_mullo_epi32(dot_q4(q + 64 * ch, tab, &xb), _mm_cvtepi8_epi32(_mm_cvtsi32_si128(sc4))));
                    if (sa && (ch & 1)) { fs = _mm_add_ps(fs, _mm_mul_ps(_mm_cvtepi32_ps(s), _mm_set1_ps(x->d[n][4 * b + ch / 2]))); s = _mm_setzero_si128(); }
                }
                const __m128 d = _mm_loadu_ps((const float *)g);
                acc = _mm_add_ps(acc, sa ? _mm_mul_ps(fs, d) : _mm_mul_ps(_mm_mul_ps(_mm_cvtepi32_ps(s), d), _mm_set1_ps(x->d[n][b])));
            }
            store4(y, ldy, n, r, acc, scale);
        }
    }
}

// Q8S: per (4-row group, SB block) 4 x f32 d, then SB/4 groups of 4 rows x 4 int8. SB 256 (act Q8K) or 64 (act Q8B64)
void mm_q8s_avx2(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1) {
    const int SB = m->stride / (m->K / 64) == 272 ? 64 : 256, nb = m->K / SB;
    for (int r = r0; r < r1; r += 4) {
        const uint8_t *g0 = m->data + (size_t)(r / 4) * m->stride;
        for (int n = 0; n < x->N; n++) {
            __m128 acc = _mm_setzero_ps(); const uint8_t *g = g0;
            for (int b = 0; b < nb; b++, g += 16 + 4 * SB) {
                const int8_t *q = (const int8_t *)g + 16, *xq = x->q[n] + SB * b; __m128i s = _mm_setzero_si128();
                for (int c = 0; c < SB / 32; c++) { XB xb = xblock(xq + 32 * c); s = _mm_add_epi32(s, dot_q8(q + 128 * c, &xb)); }
                acc = _mm_add_ps(acc, _mm_mul_ps(_mm_mul_ps(_mm_cvtepi32_ps(s), _mm_loadu_ps((const float *)g)), _mm_set1_ps(x->d[n][b])));
            }
            store4(y, ldy, n, r, acc, scale);
        }
    }
}

// NVQ2 (V2K4-F16), one row, all tokens: each 64-weight chunk is decoded once (4 pshufb against its codebook pair) and
// reused for every token. Same integer sums and float order as nvqb_row_scalar.
static inline float h2f1(const uint8_t *p) { uint16_t h; memcpy(&h, p, 2); return _cvtsh_ss(h); }
void nvq2_row_avx2(const Mat *m, const Act *x, float *y, int ldy, float scale, int r) {
    const int nch = m->K / 64, N = x->N; const int8_t *books = (const int8_t *)m->data;
    const uint8_t *row = m->data + 512 + (size_t)r * m->stride, *meta = row + 2, *codes = row + 2 + nch;
    const __m128i m4 = _mm_set1_epi8(15); float accf[NORD_MAXT]; __m256i acc[NORD_MAXT];
    for (int n = 0; n < N; n++) accf[n] = 0;
    for (int b = 0; b < nch; b += 4) {
        for (int n = 0; n < N; n++) acc[n] = _mm256_setzero_si256();
        for (int c = b; c < b + 4; c++) {
            const int8_t *cb = books + (meta[c] >> 4) * 32;
            const __m128i c0 = _mm_loadu_si128((const __m128i *)cb), c1 = _mm_loadu_si128((const __m128i *)(cb + 16));
            const __m128i code = _mm_loadu_si128((const __m128i *)(codes + c * 16));
            const __m128i lo = _mm_and_si128(code, m4), hi = _mm_and_si128(_mm_srli_epi16(code, 4), m4);
            const __m256i w01 = _mm256_set_m128i(_mm_shuffle_epi8(c1, lo), _mm_shuffle_epi8(c0, lo));   // w[0..15] | w[16..31]
            const __m256i w23 = _mm256_set_m128i(_mm_shuffle_epi8(c1, hi), _mm_shuffle_epi8(c0, hi));   // w[32..47] | w[48..63]
            const __m256i a01 = _mm256_sign_epi8(w01, w01), a23 = _mm256_sign_epi8(w23, w23), sc = _mm256_set1_epi16(1 + (meta[c] & 15));
            for (int n = 0; n < N; n++) {
                const int8_t *xp = x->q[n] + c * 64;
                const __m256i x01 = _mm256_loadu_si256((const __m256i *)xp), x23 = _mm256_loadu_si256((const __m256i *)(xp + 32));
                acc[n] = _mm256_add_epi32(acc[n], _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(a01, _mm256_sign_epi8(x01, w01)), sc),
                                                                   _mm256_madd_epi16(_mm256_maddubs_epi16(a23, _mm256_sign_epi8(x23, w23)), sc)));
            }
        }
        for (int n = 0; n < N; n++) {
            __m128i s = fold(acc[n]); s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e)); s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
            accf[n] += x->d[n][b / 4] * (float)_mm_cvtsi128_si32(s);
        }
    }
    const float D = h2f1(row);
    for (int n = 0; n < N; n++) y[(size_t)n * ldy + r] = scale * D * accf[n];
}
#endif
