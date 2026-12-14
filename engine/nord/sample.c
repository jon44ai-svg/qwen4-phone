// sample.c: see sample.h
#include "sample.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t next_u64(uint64_t *x) {   // splitmix64
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static double uniform(uint64_t *x) { return (next_u64(x) >> 11) * (1.0 / 9007199254740992.0); }

void sampler_seed(Sampler *s, uint64_t seed) { s->rng = seed; }
void sampler_init(Sampler *s) {
    memset(s, 0, sizeof *s);
    s->top_p = 1; s->rep_pen = 1; s->rep_last = 64;
    struct timespec t; clock_gettime(CLOCK_REALTIME, &t);
    sampler_seed(s, (uint64_t)t.tv_sec * 1000000007ULL ^ (uint64_t)t.tv_nsec);
}

// indices of the n largest of v (n <= SAMPLE_CAND), sorted descending: a min-heap of size n, then a sort
static void heap_down(const float *v, int *h, int n, int i) {
    for (;;) { int l = 2 * i + 1, r = l + 1, m = i;
        if (l < n && v[h[l]] < v[h[m]]) m = l;
        if (r < n && v[h[r]] < v[h[m]]) m = r;
        if (m == i) return; int t = h[i]; h[i] = h[m]; h[m] = t; i = m; }
}
static int top_n(const float *v, int V, int n, int *out) {
    if (n > V) n = V;
    for (int i = 0; i < n; i++) out[i] = i;
    for (int i = n / 2 - 1; i >= 0; i--) heap_down(v, out, n, i);
    for (int i = n; i < V; i++) if (v[i] > v[out[0]]) { out[0] = i; heap_down(v, out, n, 0); }
    for (int k = n - 1; k > 0; k--) { int t = out[0]; out[0] = out[k]; out[k] = t; heap_down(v, out, k, 0); }   // ascending heap sort -> descending order
    return n;
}

void sample_dist(const Sampler *s, const float *logits, int V, const int *hist, int nhist, SampleDist *d) {
    d->n = top_n(logits, V, SAMPLE_CAND, d->id);
    float *l = d->p;
    for (int i = 0; i < d->n; i++) l[i] = logits[d->id[i]];
    if (s->rep_pen != 1 && nhist > 0) {   // llama.cpp style: positive logits divided, negative multiplied
        int from = nhist - s->rep_last; if (from < 0 || s->rep_last <= 0) from = 0;
        for (int i = 0; i < d->n; i++) for (int j = from; j < nhist; j++) if (hist[j] == d->id[i]) { l[i] = l[i] > 0 ? l[i] / s->rep_pen : l[i] * s->rep_pen; break; }
        for (int i = 1; i < d->n; i++) {   // keep descending order (insertion sort: the penalty moves few entries)
            float lv = l[i]; int iv = d->id[i], j = i - 1;
            while (j >= 0 && l[j] < lv) { l[j + 1] = l[j]; d->id[j + 1] = d->id[j]; j--; }
            l[j + 1] = lv; d->id[j + 1] = iv;
        }
    }
    int n = d->n;
    if (s->top_k > 0 && s->top_k < n) n = s->top_k;
    double z = 0; const float mx = l[0];
    for (int i = 0; i < n; i++) { l[i] = expf((l[i] - mx) / s->temp); z += l[i]; }
    for (int i = 0; i < n; i++) l[i] /= z;
    if (s->min_p > 0) { const float lim = s->min_p * l[0]; int k = 1; while (k < n && l[k] >= lim) k++; n = k; }
    if (s->top_p < 1) { double c = 0; int k = 0; while (k < n) { c += l[k++]; if (c >= s->top_p) break; } n = k; }
    z = 0; for (int i = 0; i < n; i++) z += l[i];
    for (int i = 0; i < n; i++) l[i] /= z;
    d->n = n;
}

static int draw(uint64_t *rng, const SampleDist *d, int skip) {   // skip: index removed from the draw (-1 none)
    double z = 1; if (skip >= 0) z -= d->p[skip];
    if (z <= 0) return d->id[0];
    double u = uniform(rng) * z, c = 0;
    for (int i = 0; i < d->n; i++) { if (i == skip) continue; c += d->p[i]; if (u < c) return d->id[i]; }
    for (int i = d->n - 1; i >= 0; i--) if (i != skip) return d->id[i];
    return d->id[0];
}

static int argmax_v(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }

int sample_token(Sampler *s, const float *logits, int V, const int *hist, int nhist) {
    if (sampler_greedy(s)) return argmax_v(logits, V);
    static SampleDist d; sample_dist(s, logits, V, hist, nhist, &d);
    return draw(&s->rng, &d, -1);
}

int sample_verify(Sampler *s, const float *logits, int V, const int *hist, int nhist, int draft, int *accepted) {
    if (sampler_greedy(s)) { int p = argmax_v(logits, V); *accepted = p == draft; return p; }
    static SampleDist d; sample_dist(s, logits, V, hist, nhist, &d);
    int at = -1; for (int i = 0; i < d.n; i++) if (d.id[i] == draft) { at = i; break; }
    if (at >= 0 && uniform(&s->rng) < d.p[at]) { *accepted = 1; return draft; }
    *accepted = 0; return draw(&s->rng, &d, at);
}
