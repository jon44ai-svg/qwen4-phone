// sample.h: token choice for nord. temp <= 0 = greedy (argmax), the engine's behaviour before sampling existed.
// The distribution is defined over the SAMPLE_CAND highest raw logits: repetition penalty, temperature, top-k, min-p,
// top-p, then a draw. sample_verify accepts a deterministic draft token with probability p(draft) and otherwise draws
// from p with the draft removed, so speculative decoding returns exactly the distribution sample_token draws from.
#pragma once
#include <stdint.h>

#define SAMPLE_CAND 1024

typedef struct {
    float temp, top_p, min_p, rep_pen;   // rep_pen 1 = off
    int top_k, rep_last;                 // top_k 0 = off; rep_last = how many recent tokens the penalty sees
    uint64_t rng;
} Sampler;

typedef struct { int id[SAMPLE_CAND]; float p[SAMPLE_CAND]; int n; } SampleDist;

void sampler_init(Sampler *s);                     // greedy, seed from the clock
void sampler_seed(Sampler *s, uint64_t seed);
static inline int sampler_greedy(const Sampler *s) { return s->temp <= 0; }

// the processed distribution at one position (hist = the tokens before it)
void sample_dist(const Sampler *s, const float *logits, int V, const int *hist, int nhist, SampleDist *d);
int  sample_token(Sampler *s, const float *logits, int V, const int *hist, int nhist);
// returns the token to emit; *accepted = 1 if it is the draft
int  sample_verify(Sampler *s, const float *logits, int V, const int *hist, int nhist, int draft, int *accepted);
