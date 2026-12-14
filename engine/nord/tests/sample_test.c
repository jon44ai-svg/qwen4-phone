// sample_test: speculative sampling must emit exactly the distribution sample_token draws from, and greedy must stay argmax.
#include "../sample.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
int main(void) {
    enum { V = 4000, N = 400000 };
    static float lg[V]; uint64_t r = 7;
    for (int i = 0; i < V; i++) { r = r * 6364136223846793005ULL + 1; lg[i] = (float)((r >> 33) % 1000) / 100.0f; }
    int hist[8] = { 12, 40, 12, 7, 99, 3, 12, 40 };
    Sampler s; sampler_init(&s); sampler_seed(&s, 1);
    s.temp = 0.8f; s.top_p = 0.95f; s.top_k = 50; s.min_p = 0.02f; s.rep_pen = 1.1f; s.rep_last = 64;
    static SampleDist d; sample_dist(&s, lg, V, hist, 8, &d);
    int fail = 0;
    for (int dr = 0; dr < 3; dr++) {   // draft = top token, a mid token, a token outside the candidates
        int draft = dr == 0 ? d.id[0] : dr == 1 ? d.id[d.n / 2] : V - 1;
        static int cnt[V]; for (int i = 0; i < V; i++) cnt[i] = 0;
        for (int k = 0; k < N; k++) { int ok; cnt[sample_verify(&s, lg, V, hist, 8, draft, &ok)]++; }
        double maxdev = 0; for (int i = 0; i < d.n; i++) { double e = d.p[i], o = (double)cnt[d.id[i]] / N, sd = sqrt(e * (1 - e) / N) + 1e-9; if (fabs(o - e) / sd > maxdev) maxdev = fabs(o - e) / sd; }
        int outside = N; for (int i = 0; i < d.n; i++) outside -= cnt[d.id[i]];
        printf("draft %d: worst deviation %.2f sigma over %d candidates, %d draws outside\n", draft, maxdev, d.n, outside);
        if (maxdev > 5 || outside) fail = 1;
    }
    Sampler g; sampler_init(&g); int b = 0; for (int i = 1; i < V; i++) if (lg[i] > lg[b]) b = i;
    int ok; if (sample_token(&g, lg, V, hist, 8) != b || sample_verify(&g, lg, V, hist, 8, b, &ok) != b || !ok) { printf("greedy is not argmax\n"); fail = 1; }
    printf(fail ? "FAIL\n" : "PASS\n"); return fail;
}
