// kernels_test: every SIMD kernel against the portable C kernel of the same format, on random weights and activations.
// Integer sums are identical by construction, so outputs must agree to float rounding (relative error < 1e-5).
#include "../kernels.c"
#include <stdio.h>
static uint32_t rs = 12345; static uint32_t rnd(void) { rs = rs * 1664525u + 1013904223u; return rs >> 8; }
static void fill(uint8_t *p, size_t n) { for (size_t i = 0; i < n; i++) p[i] = (uint8_t)rnd(); }
static void put_h(uint8_t *p, float f) { uint16_t h = f32_to_fp16(f); memcpy(p, &h, 2); }
static int check(const char *name, const float *a, const float *b, int n) {
    double worst = 0, mx = 0; for (int i = 0; i < n; i++) if (fabs(a[i]) > mx) mx = fabs(a[i]);
    for (int i = 0; i < n; i++) { double e = fabs(a[i] - b[i]) / (mx + 1e-30); if (e > worst) worst = e; }
    printf("%-8s worst rel error %.2e %s\n", name, worst, worst < 1e-5 ? "ok" : "FAIL"); return worst < 1e-5;
}
int main(void) {
#if NORD_AVX2
    enum { M = 64, K = 2048, N = 5 }; int ok = 1;
    static float xf[N][K], ya[N * M], yb[N * M]; static ActBuf ab[N];
    for (int n = 0; n < N; n++) for (int k = 0; k < K; k++) xf[n][k] = sinf(0.37f * k + n) * (1 + (k % 7));
    #define ACT(T_) Act a = { 0 }; a.type = T_; a.K = K; a.N = N; \
        for (int n = 0; n < N; n++) { ab[n].K = K; ab[n].q = malloc(K); ab[n].d = malloc(K * 4); ab[n].s = malloc(K * 4); ab[n].f = malloc(K * 4); \
            act_quant(T_, xf[n], K, &ab[n]); a.q[n] = ab[n].q; a.d[n] = ab[n].d; a.s[n] = ab[n].s; a.f[n] = ab[n].f; }
    {   // X4 formats: per (4 rows, 32 k) 4 fp16 d + codes
        int fm[3] = { NF_Q8X4, NF_Q4X4, NF_IQ4X4 }; const char *nm[3] = { "Q8X4", "Q4X4", "IQ4X4" };
        for (int f = 0; f < 3; f++) {
            int BB = fm[f] == NF_Q8X4 ? 136 : 72; size_t stride = (size_t)BB * (K / 32); uint8_t *d = malloc(stride * (M / 4)); fill(d, stride * (M / 4));
            for (int g = 0; g < M / 4; g++) for (int b = 0; b < K / 32; b++) for (int r = 0; r < 4; r++) put_h(d + g * stride + b * BB + 2 * r, 0.001f * (1 + (rnd() % 100)));
            Mat w = { fm[f], M, K, d, stride }; ACT(ACT_Q8)
            mm_x4_generic(&w, &a, ya, M, 0.5f, 0, M); mm_x4_avx2(&w, &a, yb, M, 0.5f, 0, M); ok &= check(nm[f], ya, yb, N * M);
        }
    }
    {   // Q4S / Q4SA: 560 B per (4 rows, 256)
        int fm[2] = { NF_Q4S, NF_Q4SA }; const char *nm[2] = { "Q4S", "Q4SA" };
        for (int f = 0; f < 2; f++) {
            size_t stride = 560 * (K / 256); uint8_t *d = malloc(stride * (M / 4)); fill(d, stride * (M / 4));
            for (int g = 0; g < M / 4; g++) for (int b = 0; b < K / 256; b++) for (int r = 0; r < 4; r++) { float v = 0.001f * (1 + rnd() % 50); memcpy(d + g * stride + b * 560 + 4 * r, &v, 4); }
            Mat w = { fm[f], M, K, d, stride }; ACT(fm[f] == NF_Q4S ? ACT_Q8K : ACT_Q8B64)
            mm_q4s(&w, &a, ya, M, 0.5f, 0, M); mm_q4s_avx2(&w, &a, yb, M, 0.5f, 0, M); ok &= check(nm[f], ya, yb, N * M);
        }
    }
    for (int sb = 64; sb <= 256; sb *= 4) {   // Q8S, 64- and 256-wide superblocks
        size_t stride = (size_t)(16 + 4 * sb) * (K / sb); uint8_t *d = malloc(stride * (M / 4)); fill(d, stride * (M / 4));
        for (int g = 0; g < M / 4; g++) for (int b = 0; b < K / sb; b++) for (int r = 0; r < 4; r++) { float v = 0.001f * (1 + rnd() % 50); memcpy(d + g * stride + b * (16 + 4 * sb) + 4 * r, &v, 4); }
        Mat w = { NF_Q8S, M, K, d, stride }; ACT(sb == 64 ? ACT_Q8B64 : ACT_Q8K)
        mm_q8s_generic(&w, &a, ya, M, 0.5f, 0, M); mm_q8s_avx2(&w, &a, yb, M, 0.5f, 0, M); ok &= check(sb == 64 ? "Q8S-64" : "Q8S-256", ya, yb, N * M);
    }
    {   // NVQ2: 512 B books, rows of 2 + K/64 + K/4
        size_t stride = 2 + K / 64 + K / 4; uint8_t *d = malloc(512 + stride * M); fill(d, 512 + stride * M);
        for (int r = 0; r < M; r++) put_h(d + 512 + r * stride, 0.001f * (1 + rnd() % 100));
        Mat w = { NF_NVQ2, M, K, d, stride }; ACT(ACT_Q8K)
        for (int r = 0; r < M; r++) { nvqb_row_scalar(&w, &a, ya, M, 0.5f, r); nvq2_row_avx2(&w, &a, yb, M, 0.5f, r); }
        ok &= check("NVQ2", ya, yb, N * M);
    }
    printf(ok ? "PASS\n" : "FAIL\n"); return !ok;
#else
    printf("no AVX2 in this build\n"); return 0;
#endif
}
