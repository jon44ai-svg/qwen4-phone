// nord_api.h: the public C API of OGAI-E (libnord, the nord core). Every host calls only this: the CLI's --serve adapter (main.c), OGAD's
// local server, and the nord lane in our llama.rn fork (OGAM). Token ids in, token ids out; the host owns the tokenizer,
// chat template and tool format (llama.cpp's), the engine owns weights, memory, decoding and the prompt cache.
#pragma once
#ifdef __cplusplus
extern "C" {
#endif

typedef struct NordEngine NordEngine;

typedef struct {
    const char *model, *mtp, *vocab;                    // model GGUF; draft head GGUF + its vocab map (NULL = no draft head)
    const char *experts, *mtp_experts, *dense, *nvq_rank, *expmap;   // optional side files (NVQ2 experts, requantized dense, hot ranking)
    int nvq_hot;                                        // experts per layer kept in RAM (0 = all)
    int threads; const int *cpus; int ncpus;            // cpus pins the worker threads (ncpus 0 = threads, unpinned)
    int ctx, batch, stop, maxng;                        // context, prompt chunk, end-of-turn token (-1 none), n-gram drafter length
    const char *draft;                                  // drafting "K:mtpk:ngmin:pskip:pth" (NULL = MTP-2 at pth 0.8)
} NordConfig;

typedef struct {                                        // temp <= 0: greedy (exact argmax)
    float temp, top_p, min_p, rep_pen;
    int top_k, rep_last;
    unsigned long long seed; int seeded;
} NordSampling;

typedef struct {
    void *u;
    void (*on_prefill)(void *u, int n_prompt, int n_reused, double seconds);   // the prompt is in; the first token follows
    int  (*on_tokens)(void *u, const int *ids, int n);  // tokens one pass committed; return nonzero to stop after this pass
    void (*on_error)(void *u, const char *msg);
} NordEvents;

typedef struct { int ngen, passes, drafted, accepted; double decode_s; } NordStats;

NordEngine *nord_open(const NordConfig *c, char *err, int errlen);   // one engine per process
int  nord_vocab(const NordEngine *e);
int  nord_embd(const NordEngine *e);
// an image for the next nord_generate: rows from nordvis ('NVE1' file) placed at prompt position start
int  nord_image(NordEngine *e, int start, int nx, int ny, unsigned long long key, const char *path, char *err, int errlen);
// the whole conversation as ids; reuses any exact cached prefix. 0 = ok, -1 = error (reported through on_error)
int  nord_generate(NordEngine *e, const int *ids, int n, int max_new, const NordSampling *s, const NordEvents *ev, NordStats *out);
void nord_close(NordEngine *e);

#ifdef __cplusplus
}
#endif
