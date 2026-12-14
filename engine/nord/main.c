// nord CLI.
//   nord -m MODEL --ref REF.bin            teacher-forced check vs llama.cpp logits (tools/ref)
//   nord -m MODEL --bench NGEN [--ref R]   greedy decode NGEN tokens after the ref prompt (or token 760), tok/s + per-op profile
// options: -t THREADS, --cpus 7,6,0,1,2,3,4,5, --ctx N, --batch N (tokens per forward for the prompt)
#define _GNU_SOURCE
#include "nord.h"
#include "draft.h"
#include "sample.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
static long majflt_now(void) { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_majflt; }
static long pswpin_now(void) { FILE *f = fopen("/proc/vmstat", "r"); char k[64]; long v, out = -1; if (!f) return -1; while (fscanf(f, "%63s %ld", k, &v) == 2) if (!strcmp(k, "pswpin")) out = v; fclose(f); return out; }
static long memavail_kb(void) { FILE *f = fopen("/proc/meminfo", "r"); char k[64], u[16]; long v, out = -1; if (!f) return -1; while (fscanf(f, "%63s %ld %15s", k, &v, u) >= 2) if (!strcmp(k, "MemAvailable:")) out = v; fclose(f); return out; }

static void noop_unit(void *c, int u, int t) { (void)c; (void)u; (void)t; }
static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }
// serve images: "I <start> <nx> <ny> <key hex> <file>" lines before a "G" (file from nordvis: 'NVE1' nx ny n_embd + rows).
// Loaded rows are kept per key so a follow-up turn with the same picture does not reread it.
static NordImg img_pend[NORD_MAXIMG]; static int n_img_pend;
static struct { uint64_t key; float *emb; int nx, ny; } img_have[NORD_MAXIMG]; static int img_have_i;
static float *img_load(const char *path, int nx, int ny, int E, uint64_t key, char *err) {
    for (int k = 0; k < NORD_MAXIMG; k++) if (img_have[k].emb && img_have[k].key == key && img_have[k].nx == nx && img_have[k].ny == ny) return img_have[k].emb;
    FILE *f = fopen(path, "rb"); if (!f) { sprintf(err, "cannot open image embeddings %.200s", path); return NULL; }
    int32_t h[4]; float *e = NULL; size_t n = (size_t)nx * ny * E;
    if (fread(h, 4, 4, f) != 4 || h[0] != 0x3145564e || h[1] != nx || h[2] != ny || h[3] != E) sprintf(err, "bad image embeddings header in %.200s", path);
    else if (!(e = malloc(n * 4)) || fread(e, 4, n, f) != n) { sprintf(err, "short image embeddings %.200s", path); free(e); e = NULL; }
    fclose(f); if (!e) return NULL;
    int k = 0;
    for (int tries = 0; tries < NORD_MAXIMG; tries++) {   // evict a slot this request does not use (the live layout is replaced at "G")
        k = img_have_i++ % NORD_MAXIMG; int used = 0;
        for (int i = 0; i < n_img_pend; i++) used |= img_pend[i].emb && img_pend[i].emb == img_have[k].emb;
        if (!used) break;
    }
    free(img_have[k].emb); img_have[k].emb = e; img_have[k].key = key; img_have[k].nx = nx; img_have[k].ny = ny;
    return e;
}
// do images a, b agree on every image that starts before position lim (same start, grid and picture)?
static int img_same(const NordImg *a, int na, const NordImg *b, int nb, int lim) {
    int i = 0, j = 0;
    for (;;) {
        int ea = i < na && a[i].start < lim, eb = j < nb && b[j].start < lim;
        if (!ea || !eb) return ea == eb;
        if (a[i].start != b[j].start || a[i].key != b[j].key || a[i].nx != b[j].nx || a[i].ny != b[j].ny) return 0;
        i++; j++;
    }
}

int main(int argc, char **argv) {
    const char *mpath = NULL, *ref = NULL, *pfile = NULL; int nth = 8, ngen = 0, ctx = 2048, batch = 1; int cpus[64], ncpu = 0;
    int serve = 0, spec = 0, check = 0, stop = -1, maxng = 4, ngmin = 1, mtpk = 0; float pth = 0, pskip = 0; int skipped = 0; const char *sweep = NULL; const char *mtpf = NULL, *vocf = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m")) mpath = argv[++i];
        else if (!strcmp(argv[i], "--ref")) ref = argv[++i];
        else if (!strcmp(argv[i], "-t")) nth = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bench")) ngen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx")) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prompt")) pfile = argv[++i];     // whitespace-separated token ids
        else if (!strcmp(argv[i], "--spec")) { spec = atoi(argv[++i]); if (spec > NORD_MAXV - 1) spec = NORD_MAXV - 1; }
        else if (!strcmp(argv[i], "--maxng")) maxng = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ngmin")) ngmin = atoi(argv[++i]);   // shortest n-gram match that counts
        else if (!strcmp(argv[i], "--mtp")) mtpf = argv[++i];
        else if (!strcmp(argv[i], "--sweep")) sweep = argv[++i];
        else if (!strcmp(argv[i], "--experts")) { extern const char *nord_experts_path; nord_experts_path = argv[++i]; }
        else if (!strcmp(argv[i], "--vocab")) vocf = argv[++i];
        else if (!strcmp(argv[i], "--mtp-experts")) { extern const char *nord_mtp_experts_path; nord_mtp_experts_path = argv[++i]; }
        else if (!strcmp(argv[i], "--dense")) { extern const char *nord_dense_path; nord_dense_path = argv[++i]; }
        else if (!strcmp(argv[i], "--nvq-rank")) { extern const char *nord_nvq_rank_path; nord_nvq_rank_path = argv[++i]; }
        else if (!strcmp(argv[i], "--nvq-hot")) { extern int nord_nvq_hot; nord_nvq_hot = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--expmap")) { extern const char *nord_expmap_path; nord_expmap_path = argv[++i]; }
        else if (!strcmp(argv[i], "--mtpk")) mtpk = atoi(argv[++i]);     // MTP chain length when n-gram finds nothing
        else if (!strcmp(argv[i], "--pth")) pth = atof(argv[++i]);
        else if (!strcmp(argv[i], "--pskip")) pskip = atof(argv[++i]);  // no draft at all if the first MTP draft prob is below this      // stop the MTP chain below this draft prob
        else if (!strcmp(argv[i], "--serve")) serve = 1;            // resident chat engine, protocol on stdin/stdout (see below)
        else if (!strcmp(argv[i], "--check")) check = 1;              // also run plain greedy decode and compare
        else if (!strcmp(argv[i], "--stop")) stop = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch")) batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cpus")) { char *s = argv[++i]; while (*s) { cpus[ncpu++] = strtol(s, &s, 10); if (*s == ',') s++; } }
    }
    if (ncpu) nth = ncpu;
    if (batch < 1) batch = 1;
    if (batch > NORD_MAXT) { fprintf(stderr, "--batch %d capped to NORD_MAXT %d\n", batch, NORD_MAXT); batch = NORD_MAXT; }
    pool_init(nth, ncpu ? cpus : NULL);
    if (getenv("NORD_PREFILL_CPUS")) {   // e.g. 4,5: cores that join prefill chunks only
        int xc[16], nx = 0; const char *q = getenv("NORD_PREFILL_CPUS");
        while (*q && nx < 16) { xc[nx++] = atoi(q); while (*q && *q != ',') q++; if (*q) q++; }
        pool_add_extra(nx, xc); fprintf(stderr, "pool: %d extra prefill cores\n", nx);
    }
    if (getenv("POOLTEST")) {
        double t = now_sec(); for (int i = 0; i < 10000; i++) pool_run(noop_unit, NULL, 64);
        printf("pool_run(64 empty units): %.2f us\n", (now_sec() - t) / 10000 * 1e6);
        // matmul microbench: 2048 x 8192 q8x4-like via random Q8_0 data
        return 0;
    }
    if (getenv("KBENCH")) {   // single-matrix kernel throughput: KBENCH=fmt (4=IQ2XXS... see nord.h), N tokens via --batch
        int fmt = atoi(getenv("KBENCH")); int fmt_in = fmt; if (fmt == 12) fmt = NF_Q8S; if (fmt == 13) fmt = NF_Q4S; if (fmt == 15) fmt = NF_Q4T; int M = getenv("KBM") ? atoi(getenv("KBM")) : 512 * 16, K = getenv("KBK") ? atoi(getenv("KBK")) : 2048;
        size_t rb = fmt == NF_Q4S || fmt == NF_Q4T ? 140 * 8 : fmt_in == 12 ? 68 * 32 : fmt == NF_Q8S ? 260 * 8 : fmt == NF_Q2R ? 20 * 32 : fmt == NF_Q3R ? 28 * 32 : fmt == NF_IQ2XXS ? 66 * 8 : fmt == NF_IQ2XS ? 74 * 8 : fmt == NF_IQ3XXS ? 98 * 8 : fmt == NF_IQ3S ? 110 * 8 : fmt == NF_Q8X4 ? 34 * 64 : 18 * 64; rb = rb * K / 2048;
        uint8_t *d = malloc(rb * M); for (size_t i = 0; i < rb * M; i++) d[i] = (uint8_t)(i * 2654435761u >> 13);
        for (size_t r = 0; r < (size_t)M; r++) { uint16_t one = 0x2000; memcpy(d + r * rb, &one, 2); }
        Mat w = { fmt, M, K, d, NF_IS_X4(fmt) ? rb * 4 : rb };
        ActBuf b[16]; Act a = { 0 }; a.type = mat_act_type(&w); a.K = K; a.N = batch;
        float *xf = malloc(K * 4); for (int i = 0; i < K; i++) xf[i] = sinf(i);
        for (int n = 0; n < batch; n++) { b[n].q = malloc(K); b[n].d = malloc(K); b[n].s = malloc(K); b[n].f = malloc(K * 4); act_quant(a.type, xf, K, &b[n]); a.q[n] = b[n].q; a.d[n] = b[n].d; a.s[n] = b[n].s; a.f[n] = b[n].f; }
        float *y = malloc((size_t)M * 4 * batch);
        int rows = fmt == NF_Q8X4 || fmt == NF_Q4X4 ? M : M;
        mat_mul_rows(&w, &a, y, M, 1.f, 0, rows);
        double t = now_sec(); int it = getenv("KBM") ? 400 : 10; for (int i = 0; i < it; i++) mat_mul_rows(&w, &a, y, M, 1.f, 0, rows);
        t = now_sec() - t; printf("fmt %d N=%d: %.2f GB/s single thread (%.2f ms per %.1f MB)\n", fmt, batch, rb * M * it / t / 1e9, t / it * 1e3, rb * M / 1e6);
        return 0;
    }
    if (!mpath) { fprintf(stderr, "need -m\n"); return 1; }
    Model m; double t0 = now_sec();
    if (model_load(&m, mpath, true)) return 1;
    fprintf(stderr, "loaded in %.1fs, %d threads\n", now_sec() - t0, nth);
    State *st = state_new(&m, ctx);
    int ms = 0;
    if (mtpf) { if (model_load_mtp(&m, mtpf, vocf)) return 1; ms = 1; }
    nord_gpu_setup(&m);
    nord_dsp_setup(&m);
    const int V = m.n_vocab;
    float *logits = malloc((size_t)V * 4 * NORD_MAXV);   // all-row logits only in verify passes (N <= NORD_MAXV)

    int nref = 0, nprompt = 0, rv = 0; int *rtok = NULL; FILE *rf = NULL;
    if (ref) {
        rf = fopen(ref, "rb"); if (!rf) { perror(ref); return 1; }
        fread(&nref, 4, 1, rf); fread(&nprompt, 4, 1, rf); fread(&rv, 4, 1, rf);
        rtok = malloc(nref * 4); fread(rtok, 4, nref, rf);
    }
    if (getenv("KLDBASE")) {
        // KLDBASE=llama-perplexity --kl-divergence-base file [KLDN=chunks]: score like llama-perplexity --kl-divergence
        // (each n_ctx chunk from an empty state, second half scored): PPL, mean KLD(base||ours), same top token
        FILE *kf = fopen(getenv("KLDBASE"), "rb"); char mg[8]; uint32_t nctx; int nvb, nch;
        if (!kf || fread(mg, 1, 8, kf) != 8 || memcmp(mg, "_logits_", 8) || fread(&nctx, 4, 1, kf) != 1 || fread(&nvb, 4, 1, kf) != 1 || fread(&nch, 4, 1, kf) != 1) { fprintf(stderr, "bad KLDBASE\n"); return 1; }
        int *kt = malloc((size_t)nctx * nch * 4); if (fread(kt, 4, (size_t)nctx * nch, kf) != (size_t)nctx * nch) return 1;
        int nuse = getenv("KLDN") ? atoi(getenv("KLDN")) : nch; if (nuse > nch) nuse = nch;
        const int nv = 2 * ((nvb + 1) / 2) + 4, first = nctx / 2, nsc = nctx - 1 - first, VV = V < nvb ? V : nvb;
        uint16_t *bp0 = malloc((size_t)nv * 2); float *lb = malloc((size_t)NORD_MAXT * V * 4);   // stream: one ref row at a time
        double snll = 0, skld = 0; long same = 0, cnt = 0; double t0 = now_sec();
        FILE *ktop = getenv("KLDTOP") ? fopen(getenv("KLDTOP"), "wb") : NULL;   // test: per scored position, our top token and the base's
        for (int c = 0; c < nuse; c++) {
            state_reset(&m, st); const int *tk = kt + (size_t)c * nctx;
            for (int i = 0; i < (int)nctx - 1; i += batch) {
                int n = (int)nctx - 1 - i < batch ? (int)nctx - 1 - i : batch, want = i + n > first;
                forward(&m, st, tk + i, n, want ? lb : logits, want);
                if (!want) continue;
                for (int k = 0; k < n; k++) {
                    int pos = i + k; if (pos < first) continue;
                    if (fread(bp0, 2, nv, kf) != (size_t)nv) { fprintf(stderr, "short KLDBASE\n"); return 1; }
                    const float *lg = lb + (size_t)k * V; const uint16_t *bp = bp0; float sc, mn; memcpy(&sc, bp, 4); memcpy(&mn, bp + 2, 4); bp += 4;
                    int im = 0; float mx = lg[0]; for (int v = 1; v < VV; v++) if (lg[v] > mx) { mx = lg[v]; im = v; }
                    double se = 0; for (int v = 0; v < VV; v++) se += exp(lg[v] - mx); double lse = mx + log(se);
                    snll += lse - lg[tk[pos + 1]];
                    double kl = 0; int ib = 0; float pb = -1e30f;
                    for (int v = 0; v < VV; v++) { float plb = sc * bp[v] + mn; if (plb > pb) { pb = plb; ib = v; } if (plb > -16.f) kl += exp(plb) * (plb - (lg[v] - lse)); }
                    skld += kl; same += ib == im; cnt++;
                    if (ktop) { int pr[2] = { im, ib }; fwrite(pr, 4, 2, ktop); }
                }
            }
            printf("chunk %3d  PPL %.4f  KLD %.5f  same top %.2f%%  (%.0f s)\n", c + 1, exp(snll / cnt), skld / cnt, 100.0 * same / cnt, now_sec() - t0); fflush(stdout);
        }
        if (ktop) fclose(ktop);
        printf("KLDSUMMARY: chunks %d  PPL %.4f  mean KLD %.5f  same top %.2f%%\n", nuse, exp(snll / cnt), skld / cnt, 100.0 * same / cnt);
        return 0;
    }
    if (ref && !ngen) {
        // teacher forcing: feed ref tokens one at a time, compare logits at every position
        float *rl = malloc((size_t)rv * 4); int match = 0, gen_match = 0, gen_n = 0; double worst = 0, sum_rel = 0, sum_kl = 0;
        if (getenv("REFN") && atoi(getenv("REFN")) < nref) nref = atoi(getenv("REFN"));
        int refb = getenv("REFB") ? atoi(getenv("REFB")) : 1; if (refb < 1) refb = 1; if (refb > NORD_MAXT) refb = NORD_MAXT;
        float *lbuf = refb > 1 ? malloc((size_t)refb * V * 4) : NULL;   // REFB=n: score n tokens per forward (batched path)
        for (int i = 0; i < nref; i++) {
            if (refb == 1) forward(&m, st, &rtok[i], 1, logits, false);
            else { int k = i % refb; if (!k) { int n = nref - i < refb ? nref - i : refb; forward(&m, st, &rtok[i], n, lbuf, true); }
                   memcpy(logits, lbuf + (size_t)k * V, (size_t)V * 4); }
            fread(rl, 4, rv, rf);
            int a = argmax(logits, V), b = argmax(rl, rv);
            double md = 0, mx = 0, num = 0, den = 0;
            for (int j = 0; j < V; j++) { double d = fabs(logits[j] - rl[j]); if (d > md) md = d; if (fabs(rl[j]) > mx) mx = fabs(rl[j]); num += d * d; den += (double)rl[j] * rl[j]; }
            // KL(ref || ours)
            double mr = -1e30, mo = -1e30; for (int j = 0; j < V; j++) { if (rl[j] > mr) mr = rl[j]; if (logits[j] > mo) mo = logits[j]; }
            double zr = 0, zo = 0; for (int j = 0; j < V; j++) { zr += exp(rl[j] - mr); zo += exp(logits[j] - mo); }
            double kl = 0; for (int j = 0; j < V; j++) { double pr = exp(rl[j] - mr) / zr; if (pr > 1e-12) kl += pr * ((rl[j] - mr - log(zr)) - (logits[j] - mo - log(zo))); }
            double rel = sqrt(num / den); sum_rel += rel; sum_kl += kl; if (md > worst) worst = md;
            match += a == b;
            if (i >= nprompt - 1 && i + 1 < nref) { gen_n++; gen_match += a == rtok[i + 1]; }
            printf("pos %3d tok %6d  top1 ours %6d ref %6d %s  maxdiff %.3f  rel_rms %.4f  KL %.5f\n", i, rtok[i], a, b, a == b ? "ok" : "MISMATCH", md, rel, kl);
        }
        printf("SUMMARY: top1 agree %d/%d, greedy-continuation tokens matching ref %d/%d, mean rel_rms %.4f, mean KL %.5f, worst maxdiff %.3f\n",
               match, nref, gen_match, gen_n, sum_rel / nref, sum_kl / nref, worst);
        return 0;
    }
    if (getenv("NBENCH")) {   // cost of one forward vs N (verification width)
        int toks[48]; for (int i = 0; i < 48; i++) toks[i] = 760 + 37 * i;
        if (pfile) { FILE *pf = fopen(pfile, "r"); for (int i = 0; pf && i < 48 && fscanf(pf, "%d", &toks[i]) == 1; i++); if (pf) fclose(pf); }
        extern double nord_uexp, nord_ffn_calls;
        int bs[16] = { 1, 2, 3, 4, 8, 16 }, nbs = 6;
        if (getenv("NBN")) { nbs = 0; for (char *s = getenv("NBN"); *s && nbs < 16; ) { bs[nbs++] = strtol(s, &s, 10); if (*s == ',') s++; } }
        for (int r = 0; r < 2; r++)
            for (int bi = 0; bi < nbs; bi++) {
                int b = bs[bi]; state_reset(&m, st);
                memset(prof_t, 0, sizeof prof_t); memset(prof_bytes, 0, sizeof prof_bytes); nord_uexp = nord_ffn_calls = 0; { extern double nord_gdn_sub[4]; memset(nord_gdn_sub, 0, sizeof(double) * 4); }
                double t = now_sec(); int nf = 0;
                for (int i = 0; i + b <= 48; i += b, nf++) forward(&m, st, toks + i, b, logits, b > 1 && b <= NORD_MAXV);
                t = now_sec() - t;
                if (r) {
                    printf("N=%2d: %.1f ms per forward, %.1f ms per token, %.1f distinct experts/layer |", b, 1e3 * t / nf, 1e3 * t / (nf * b), nord_uexp / nord_ffn_calls);
                    for (int i = 0; i < P_COUNT; i++) if (prof_t[i] > 0) printf(" %s %.1f/%.0fMB", prof_names[i], 1e3 * prof_t[i] / nf, prof_bytes[i] / nf / 1e6);
                    { extern double nord_gdn_sub[4]; printf(" | gdn: conv %.1f rec %.1f norm %.1f", 1e3 * nord_gdn_sub[0] / nf, 1e3 * nord_gdn_sub[1] / nf, 1e3 * nord_gdn_sub[2] / nf); }
                    printf("\n");
                    nord_dsp_report();
                }
            }
        return 0;
    }
    if (serve) {
        // Resident mode for nordchat. stdin: "G <max_new> <n> <id_1> ... <id_n>" (whole conversation). stdout, one flushed line
        // each: "R <n_vocab>" once after load; "P <n_prompt> <n_reused> <prefill_s>"; "T <ids>" per verify pass (the tokens
        // that pass committed); "D <n_gen> <decode_s> <passes> <drafted> <accepted>". Drafting: first --sweep config
        // "K:mtpk:ngmin:pskip:pth" (default MTP-2 at pth 0.8).
        // Prompt cache (exact): snapshots of the full engine state (GDN + conv + PLE states, KV rows, MTP KV) taken during a
        // prefill at 16-aligned positions: P = the last multiple of 16 before the end of the previous prompt, S = the last
        // multiple of 16 inside the system turn. A request that starts with a snapshot's tokens restores it and prefills only
        // the rest; the GDN sub-chunks are aligned to absolute positions, so this gives the same bits as a fresh prefill.
        // The state after generation (prompt + reply) is NOT reused by default: its GDN/conv rows came from verify passes,
        // whose float order differs from a prefill's, so a follow-up could pick a different near-tie token than a fresh
        // prefill would. NORD_CACHE_LIVE=1 reuses it anyway (old behaviour: prefill only the new tail; not bit-exact).
        // The recurrent state cannot roll back, so only an exact token prefix is ever reused. NORD_NOCACHE=1: no reuse.
        // sized from --ctx: no other limit on the conversation (a request line is read whole, whatever its length)
        int *ctxt = malloc((size_t)(ctx + NORD_MAXT) * 4), *in = malloc((size_t)(ctx + NORD_MAXT) * 4); char *line = NULL; size_t linecap = 0; int len = 0;   // state holds ctxt[0..len-1); ctxt[len-1] pending
        int K = 0, mk = 2, ng = 3; float pk = 0, pt = 0.8f;
        if (sweep) sscanf(sweep, "%d:%d:%d:%f:%f", &K, &mk, &ng, &pk, &pt);
        if (K > NORD_MAXV - 1) K = NORD_MAXV - 1; if (mk > NORD_MAXV - 1) mk = NORD_MAXV - 1;
        Drafter *dm = ms ? drafter_mtp(&m, ctx, mk, pt, pk) : NULL, *dn = drafter_ngram(maxng, ng);
        int lim = ctx - NORD_MAXV - 1;   // prompt + reply, with room for the last verify pass
        const int nocache = getenv("NORD_NOCACHE") != NULL, live = getenv("NORD_CACHE_LIVE") != NULL;
        if (batch % NORD_MAXV) fprintf(stderr, "serve: --batch %d is not a multiple of %d: prompt-cache snapshots are exact only for multiples\n", batch, NORD_MAXV);
        enum { SNAPMAX = 2048 };
        typedef struct { State *st; void *mt; int *tok; int len, cap, nokv; NordImg img[NORD_MAXIMG]; int nimg; } Snap;   // img: images inside tok[0..len)
        static NordImg prev_img[NORD_MAXIMG]; int prev_nimg = 0;   // layout of the request in ctxt (live reuse)
        Snap ss = { 0 }, ps = { 0 };   // ss: system turn (max SNAPMAX tokens), ps: previous prompt (max ctx)
        // ps keeps no KV rows of its own (nokv): they are the live state's rows [0, ps.len), unchanged as long as nothing
        // writes below ps.len. kv_clean = the lowest row written since ps was taken; ps is usable while ps.len <= kv_clean.
        // So a long context costs its KV once, not twice.
        int kv_clean = 0;
        Snap *sn[2] = { &ps, &ss };
        int caps[2] = { ctx, SNAPMAX };
        for (int k = 0; k < 2; k++) sn[k]->cap = caps[k];
        Sampler smp; sampler_init(&smp);   // greedy until an S line asks otherwise
        printf("R %d\n", V); fflush(stdout);
        while (getline(&line, &linecap, stdin) > 0) {
            if (line[0] == 'S' && line[1] == ' ') {   // sampling for the next G: S <temp> <top_p> <top_k> <min_p> <rep_pen> <rep_last> <seed>
                Sampler t; sampler_init(&t); unsigned long long seed = 0;
                int got = sscanf(line + 2, "%f %f %d %f %f %d %llu", &t.temp, &t.top_p, &t.top_k, &t.min_p, &t.rep_pen, &t.rep_last, &seed);
                if (got >= 1) { if (got >= 7) sampler_seed(&t, seed); smp = t; }
                continue;
            }
            if (line[0] == 'I' && line[1] == ' ') {   // image for the next G: I <start> <nx> <ny> <key hex> <file>
                NordImg g = { 0 }; char path[1024], err[300] = ""; unsigned long long key = 0;
                if (n_img_pend < NORD_MAXIMG && sscanf(line + 2, "%d %d %d %llx %1023s", &g.start, &g.nx, &g.ny, &key, path) == 5 && g.nx > 0 && g.ny > 0) {
                    g.key = key; g.emb = img_load(path, g.nx, g.ny, m.n_embd, g.key, err);
                    if (g.emb) img_pend[n_img_pend++] = g; else { fprintf(stderr, "serve: %s\n", err); g.nx = -1; img_pend[n_img_pend++] = g; }
                }
                continue;
            }
            int max, n, off; if (sscanf(line, "G %d %d%n", &max, &n, &off) != 2 || n < 1) continue;
            {   // this request's image layout (sorted by start); a failed image fails the request
                int bad = 0; for (int i = 0; i < n_img_pend; i++) bad |= img_pend[i].nx < 0 || img_pend[i].start < 0 || img_pend[i].start + img_pend[i].nx * img_pend[i].ny > n || (i && img_pend[i].start < img_pend[i - 1].start + img_pend[i - 1].nx * img_pend[i - 1].ny);
                nord_nimg = 0; int ni = n_img_pend; n_img_pend = 0;
                if (bad) { printf("E image could not be loaded\n"); printf("D 0 0 0 0 0\n"); fflush(stdout); len = 0; continue; }
                memcpy(nord_img, img_pend, sizeof(NordImg) * ni); nord_nimg = ni;
            }
            if (n > lim) { printf("E context too long (%d > %d tokens)\n", n, lim); printf("D 0 0 0 0 0\n"); fflush(stdout); continue; }
            char *s = line + off; for (int i = 0; i < n; i++) in[i] = strtol(s, &s, 10);
            if (max > lim - n) max = lim - n; if (max < 1) max = 1;
            int keep = (live && !nocache && len && n > len - 1 && !memcmp(in, ctxt, (size_t)(len - 1) * 4) && img_same(prev_img, prev_nimg, nord_img, nord_nimg, len - 1)) ? len - 1 : 0;
            {   // drafting config may be changed between requests: DRAFTCFG file "K:mtpk:ngmin:pskip:pth"
                FILE *cf = fopen(getenv("NORD_DRAFTCFG") ? getenv("NORD_DRAFTCFG") : "/data/local/tmp/chat/draft.cfg", "r");
                if (cf) { if (fscanf(cf, "%d:%d:%d:%f:%f", &K, &mk, &ng, &pk, &pt) >= 2) { if (K > NORD_MAXV - 1) K = NORD_MAXV - 1; if (mk > NORD_MAXV - 1) mk = NORD_MAXV - 1;
                          if (dm) drafter_mtp_set(dm, mk, pt, pk); free(dn->self); free(dn); dn = drafter_ngram(maxng, ng); } fclose(cf); }
            }
            const char *how = keep ? "live" : "none";
            if (!keep) {   // the longest snapshot that is a prefix of the request (and leaves at least one token to prefill)
                state_reset(&m, st); if (dm) drafter_mtp_clear(dm);
                Snap *best = NULL;
                for (int k = 0; k < 2 && !nocache; k++) { Snap *x = sn[k]; if (x->len && x->len < n && (!x->nokv || x->len <= kv_clean) && !memcmp(in, x->tok, (size_t)x->len * 4) && img_same(x->img, x->nimg, nord_img, nord_nimg, x->len) && (!best || x->len > best->len)) best = x; }
                if (best) { if (best->nokv) state_copy_nokv(&m, st, best->st); else { state_copy_prefix(&m, st, best->st, 0); kv_clean = 0; }
                            if (dm) drafter_mtp_restore(dm, best->mt); keep = best->len; how = best == &ps ? "prompt" : "system"; }
            }
            // snapshot points of this prefill (16-aligned, after keep): A_s inside the system turn (first <|im_end|> + newline),
            // A_p the last multiple of 16 before n. Taken only from a clean (fresh or snapshot-restored) state.
            int As = -1, Ap = -1;
            if (!nocache && strcmp(how, "live")) {
                if (stop >= 0) { int sp = 0; for (int i = 0; i < n && i < SNAPMAX; i++) if (in[i] == stop) { sp = i + 1 + (i + 1 < n && in[i + 1] == 198); break; }
                                 As = sp / NORD_MAXV * NORD_MAXV; if (As <= keep || As > SNAPMAX || As >= n) As = -1; }
                Ap = (n - 1) / NORD_MAXV * NORD_MAXV; if (Ap < keep || Ap <= 0 || Ap > ctx) Ap = -1;
            }
            pool_wide = 1;   // prefill + MTP catch-up may use the extra (NORD_PREFILL_CPUS) cores
            double tp = now_sec(), tsnap = 0;
            for (int i = keep; ; ) {
                for (int k = 0; k < 2; k++) {
                    Snap *x = sn[k]; int at = x == &ps ? Ap : As;
                    if (at != i || (x->len == i && i == keep && !memcmp(in, x->tok, (size_t)i * 4) && img_same(x->img, x->nimg, nord_img, nord_nimg, i))) continue;   // (already holds this state)
                    double t0 = now_sec();
                    if (!x->st) { x->nokv = x == &ps; x->st = state_new(&m, x->nokv ? 1 : x->cap); x->tok = malloc((size_t)x->cap * 4);
                                  if (x->nokv) { free(x->st->tok_hist); x->st->tok_hist = calloc((size_t)x->cap + NORD_MAXT, sizeof(int)); }
                                  free(x->st->gdn_buf); free(x->st->conv_save); free(x->st->conv_in); free(x->st->ple_save); free(x->st->ple_norm); free(x->st->h_out);
                                  x->st->gdn_buf = x->st->conv_save = x->st->conv_in = x->st->ple_save = x->st->ple_norm = x->st->h_out = NULL;   // spec scratch: unused by a snapshot
                                  if (x == &ps) { int na = 0, nl = 0; for (int l = 0; l < m.n_layer; l++) { if (m.L[l].recurrent) nl++; else na++; }
                                      const int S = m.ssm_d_state, cd = 2 * m.ssm_n_group * S + m.ssm_dt_rank * S;
                                      fprintf(stderr, "prompt cache: %.1f MB fixed per snapshot (GDN %.1f, conv %.1f, PLE %.1f); its target KV (%.1f KB/token) is the live state's, + %.1f KB/token MTP (pages touched only)\n",
                                          ((double)nl * m.ssm_dt_rank * S * S * 4 + (double)nl * (m.ssm_d_conv - 1) * cd * 4 + (double)(m.ple_conv_k - 1) * m.ple_ngram * m.hc * m.n_embd * 4) / 1e6,
                                          (double)nl * m.ssm_dt_rank * S * S * 4 / 1e6, (double)nl * (m.ssm_d_conv - 1) * cd * 4 / 1e6, (double)(m.ple_conv_k - 1) * m.ple_ngram * m.hc * m.n_embd * 4 / 1e6,
                                          (double)na * m.n_head_kv * m.head_dim * 4 / 1e3, (double)m.n_head_kv * m.head_dim * 4 / 1e3); } }
                    if (x->nokv) { state_copy_nokv(&m, x->st, st); kv_clean = st->n_past; } else state_copy_prefix(&m, x->st, st, 0);
                    if (dm) { drafter_mtp_prefill(dm, in, i); x->mt = drafter_mtp_save(dm, x->mt, x->cap); }
                    memcpy(x->tok, in, (size_t)i * 4); x->len = i;
                    x->nimg = 0; for (int g = 0; g < nord_nimg; g++) if (nord_img[g].start < i) x->img[x->nimg++] = nord_img[g];
                    tsnap += now_sec() - t0;
                }
                if (i >= n) break;
                int b = n - i < batch ? n - i : batch;
                if (As > i && As < i + b) b = As - i;
                if (Ap > i && Ap < i + b) b = Ap - i;
                if (st->n_past < kv_clean) kv_clean = st->n_past;
                forward(&m, st, in + i, b, i + b >= n ? logits : NULL, false);   // logits of the last chunk only
                if (dm) dm->observe(dm, in + i, st->h_out, i, b);
                i += b;
            }
            memcpy(ctxt, in, (size_t)n * 4); len = n; memcpy(prev_img, nord_img, sizeof(NordImg) * nord_nimg); prev_nimg = nord_nimg;
            double tpre = now_sec() - tp;   // target prefill (incl. snapshot copies): the first token is known now
            int tok = sample_token(&smp, logits, V, in, n), ngot = 1, passes = 0, drafted = 0, accepted = 0;
            ctxt[len++] = tok; printf("P %d %d %.2f\n", n, keep, tpre); printf("T %d\n", tok); fflush(stdout);
            double tx = now_sec();
            if (dm) drafter_mtp_prefill(dm, in, n);   // MTP catch-up after the first token is out
            pool_wide = 0;
            if (getenv("NORD_SERVE_LOG")) fprintf(stderr, "serve: prompt %d reused %d (%s) prefill %.2fs (snapshots %.3fs), then MTP catch-up %.2fs\n", n, keep, how, tpre, tsnap, now_sec() - tx);
            double tg = tx;   // decode time includes the MTP catch-up (it would otherwise run at the first draft)
            while (ngot < max && tok != stop) {
                int draft[NORD_MAXT], nd = 0;
                if (K > 0) nd = dn->draft(dn, ctxt, len, K, draft);
                if (!nd && dm && mk > 0) nd = dm->draft(dm, ctxt, len, mk, draft);
                if (nd > max - ngot) nd = max - ngot;
                int vin[NORD_MAXT]; vin[0] = tok; for (int i = 0; i < nd; i++) vin[i + 1] = draft[i];
                int P0 = len - 1; passes++;
                if (st->n_past < kv_clean) kv_clean = st->n_past;
                st->spec = nd > 0; forward(&m, st, vin, nd + 1, logits, nd > 0); st->spec = 0;
                int a = 0;
                for (int i = 0; i <= nd; i++) {   // greedy: argmax; sampled: exact speculative sampling (sample.h)
                    int ok = 0, p = i < nd ? sample_verify(&smp, logits + (size_t)i * V, V, ctxt, len, draft[i], &ok)
                                           : sample_token(&smp, logits + (size_t)i * V, V, ctxt, len);
                    a = i + 1; ctxt[len++] = p; ngot++; tok = p;
                    if (ok) { accepted++; if (p == stop || ngot >= max) break; continue; }
                    break;
                }
                drafted += nd;
                if (dm) dm->observe(dm, ctxt + P0, st->h_out, P0, a);
                if (nd) spec_commit(&m, st, a);
                printf("T"); for (int i = len - a; i < len; i++) printf(" %d", ctxt[i]); printf("\n"); fflush(stdout);
            }
            printf("D %d %.2f %d %d %d\n", ngot, now_sec() - tg, passes, drafted, accepted); fflush(stdout);
        }
        return 0;
    }
    if (ngen && pfile) {
      // --prompt a.txt,b.txt,...: run the bench on each prompt in turn (one model load); state is reset between prompts
      static char plist[8192]; snprintf(plist, sizeof plist, "%s", pfile); char *psave = NULL; int pfirst = 1;
      for (char *pf1 = strtok_r(plist, ",", &psave); pf1; pf1 = strtok_r(NULL, ",", &psave)) {
        pfile = pf1; if (!pfirst) state_reset(&m, st); pfirst = 0;
        if (strchr(plist, ',') || psave) printf("== %s\n", pfile);
        // the prompt may fill the whole context, less the reply and the draft room (it was capped at 8192 tokens)
        static int *ctxt; if (!ctxt) ctxt = malloc((size_t)(ctx + NORD_MAXT + 1) * sizeof(int)); int np = 0;
        const int npmax = ctx - ngen - NORD_MAXV - 1;
        FILE *f = fopen(pfile, "r"); if (!f) { perror(pfile); return 1; }
        while (np < npmax && fscanf(f, "%d", &ctxt[np]) == 1) np++;
        { int extra; if (fscanf(f, "%d", &extra) == 1) fprintf(stderr, "prompt longer than the %d-token context less the reply: cut to %d tokens\n", ctx, np); }
        fclose(f);
        // configs "K:mtpk:ngmin:pskip:pth", comma separated; K = n-gram draft length (0 = off), mtpk = MTP chain when
        // the n-gram finds nothing (0 = off). The first config is the reference (use 0:0 for plain decode).
        char cfgs[512]; snprintf(cfgs, sizeof cfgs, "%s", sweep ? sweep : "0:0");
        int CK[32], CM[32], CN[32], nc = 0; float CP[32], CT[32];
        for (char *tk = strtok(cfgs, ","); tk && nc < 32; tk = strtok(NULL, ",")) { CK[nc] = 0; CM[nc] = 0; CN[nc] = ngmin; CP[nc] = pskip; CT[nc] = pth; sscanf(tk, "%d:%d:%d:%f:%f", &CK[nc], &CM[nc], &CN[nc], &CP[nc], &CT[nc]); if (CK[nc] > NORD_MAXV - 1) CK[nc] = NORD_MAXV - 1; if (CM[nc] > NORD_MAXV - 1) CM[nc] = NORD_MAXV - 1; nc++; }
        Drafter *dm = ms ? drafter_mtp(&m, ctx, 1, 0, 0) : NULL;
        long mf0 = majflt_now(), sw0 = pswpin_now(); extern int nord_rl_pause; nord_rl_pause = getenv("NORD_ROUTELOG_DEC") != NULL;
        double pf0[P_COUNT], pfb0[P_COUNT], gs0[4]; extern double nord_gdn_sub[4], nord_uexp, nord_ffn_calls; double ue0 = nord_uexp, fc0 = nord_ffn_calls; memcpy(pf0, prof_t, sizeof pf0); memcpy(pfb0, prof_bytes, sizeof pfb0); memcpy(gs0, nord_gdn_sub, sizeof gs0);
        double tp = now_sec();
        for (int i = 0; i < np; i += batch) {
            int n = np - i < batch ? np - i : batch; forward(&m, st, ctxt + i, n, i + n >= np ? logits : NULL, false);
            if (dm) dm->observe(dm, ctxt + i, st->h_out, i, n);
        }
        double tpm = now_sec();
        if (dm) drafter_mtp_prefill(dm, ctxt, np);
        tpm = now_sec() - tpm;
        tp = now_sec() - tp; nord_rl_pause = 0;
        if (getenv("NORD_PROF")) {   // where prefill time goes (ms per prompt token); mtp = MTP catch-up over the prompt
            double k = 1e3 / np, vs = 0; for (int i = 0; i < P_COUNT; i++) vs += prof_t[i] - pf0[i];
            printf("PREFILLPROF np %d batch %d total %.2f ms/tok | target %.2f [", np, batch, tp * k, (tp - tpm) * k);
            for (int i = 0; i < P_COUNT; i++) if (prof_t[i] - pf0[i] > 0) printf(" %s %.2f", prof_names[i], (prof_t[i] - pf0[i]) * k);
            printf(" ] gdn: conv %.2f rec %.2f norm %.2f | mtp %.2f | MB/tok:", (nord_gdn_sub[0] - gs0[0]) * k, (nord_gdn_sub[1] - gs0[1]) * k, (nord_gdn_sub[2] - gs0[2]) * k, tpm * k);
            for (int i = 0; i < P_COUNT; i++) if (prof_bytes[i] - pfb0[i] > 0) printf(" %s %.0f", prof_names[i], (prof_bytes[i] - pfb0[i]) / np / 1e6);
            printf(" | distinct experts/layer-call %.1f (incl. MTP)\n", (nord_uexp - ue0) / (nord_ffn_calls - fc0 + 1e-9));
        }
        { size_t lk = nord_lock_anon(); if (lk) fprintf(stderr, "mlocked %.2f GB anonymous\n", lk / 1e9); }
        int tok0 = argmax(logits, V);
        printf("prompt %d tokens prefill %.2fs (%.2f tok/s, batch %d)%s | majflt %ld pswpin %ld MemAvailable %ld MB\n", np, tp, np / tp, batch, dm ? " incl. MTP catch-up" : "", majflt_now() - mf0, pswpin_now() - sw0, memavail_kb() / 1024);
        State *st0 = state_new(&m, ctx); state_copy(&m, st0, st, 0);
        if (dm) dm->reset(dm);   // first call snapshots
        static int *base; if (!base) base = malloc((size_t)(ngen + NORD_MAXT + 1) * sizeof(int)); int nbase = 0; double tbase = 0;
        for (int ci = 0; ci < nc; ci++) {
            int K = CK[ci], mtpk = CM[ci];
            Drafter *dn = drafter_ngram(maxng, CN[ci]);
            state_copy(&m, st, st0, 0);
            if (dm) { dm->reset(dm); drafter_mtp_set(dm, mtpk, CT[ci], CP[ci]); dm->t_draft = 0; dm->n_calls = 0; }
            int len = np, tok = tok0; ctxt[len++] = tok; int ngot = 1, passes = 0, drafted = 0, accepted = 0, nmtp = 0, accmtp = 0, dmtp = 0;
            int dep[NORD_MAXT] = { 0 }, depn[NORD_MAXT] = { 0 }, nh[NORD_MAXT + 1] = { 0 }, dsteps = 0;   // nh: passes by width N; dsteps: MTP draft steps
            long mf1 = majflt_now(), sw1 = pswpin_now(); extern long nord_cold_hits; long ch1 = nord_cold_hits;
            const int PRF = getenv("NORD_PROF") != NULL; double pv[P_COUNT] = { 0 }, pb[P_COUNT] = { 0 }, pT[8] = { 0 };   // pT: 0 ngram, 1 mtp draft, 2 verify fwd, 3 verify argmax, 4 observe+commit
            memset(mtp_prof, 0, sizeof mtp_prof); extern double nord_hc_sub[5]; double hcs0[5] = { 0 }, hcv[5];
            double tg = now_sec();
            while (ngot < ngen && tok != stop) {
                int draft[NORD_MAXT], nd = 0, from_mtp = 0;
                double q0 = now_sec();
                if (K > 0) nd = dn->draft(dn, ctxt, len, K, draft);
                double q1 = now_sec(); pT[0] += q1 - q0;
                if (!nd && dm && mtpk > 0) { nd = dm->draft(dm, ctxt, len, mtpk, draft); from_mtp = nd > 0; }
                double q2 = now_sec(); pT[1] += q2 - q1; double ps[P_COUNT], psb[P_COUNT]; if (PRF) { memcpy(ps, prof_t, sizeof ps); memcpy(psb, prof_bytes, sizeof psb); memcpy(hcv, nord_hc_sub, sizeof hcv); }
                if (nd > ngen - ngot) nd = ngen - ngot;
                int in[NORD_MAXT]; in[0] = tok; for (int i = 0; i < nd; i++) in[i + 1] = draft[i];
                int P0 = len - 1; passes++; nh[nd + 1]++; if (from_mtp) dsteps += nd;
                st->spec = nd > 0;
                forward(&m, st, in, nd + 1, logits, nd > 0);
                st->spec = 0;
                double q3 = now_sec(); pT[2] += q3 - q2; if (PRF) { for (int i = 0; i < P_COUNT; i++) { pv[i] += prof_t[i] - ps[i]; pb[i] += prof_bytes[i] - psb[i]; } for (int i = 0; i < 5; i++) hcs0[i] += nord_hc_sub[i] - hcv[i]; }
                int a = 0;
                for (int i = 0; i <= nd; i++) {
                    int p = argmax(logits + (size_t)i * V, V); a = i + 1;
                    ctxt[len++] = p; ngot++; tok = p;
                    if (i < nd && p == draft[i]) { accepted++; if (p == stop || ngot >= ngen) break; continue; }
                    break;
                }
                double q4 = now_sec(); pT[3] += q4 - q3;
                drafted += nd;
                for (int i = 0; i < nd; i++) { depn[i]++; dep[i] += i < a - 1; }
                if (from_mtp) { nmtp++; dmtp += nd; accmtp += a - 1; }
                if (dm) dm->observe(dm, ctxt + P0, st->h_out, P0, a);
                if (nd) spec_commit(&m, st, a);
                pT[4] += now_sec() - q4;
            }
            tg = now_sec() - tg;
            if (getenv("GENIDS")) { printf("GENIDS"); for (int i = np; i < len; i++) printf(" %d", ctxt[i]); printf("\n"); }   // test: the generated tokens
            if (PRF) {   // ms per generated token
                double k = 1e3 / ngot, vs = 0; for (int i = 0; i < P_COUNT; i++) vs += pv[i];
                printf("PROF ngot %d passes %d tg_ms_tok %.2f | verify %.2f [", ngot, passes, tg * k, pT[2] * k);
                for (int i = 0; i < P_COUNT; i++) if (pv[i] > 0) printf(" %s %.2f", prof_names[i], pv[i] * k);
                printf(" unattributed %.2f ] vargmax %.2f | ngram %.2f | mtp %.2f [catchup %.2f (%d calls) chain %.2f (%d steps) | eh %.2f attn %.2f ffn %.2f head %.2f smax %.2f] | obs+commit %.2f | rest %.2f\n",
                       (pT[2] - vs) * k, pT[3] * k, pT[0] * k, pT[1] * k, mtp_prof[5] * k, (int)mtp_prof[8], mtp_prof[6] * k, (int)mtp_prof[7],
                       mtp_prof[0] * k, mtp_prof[1] * k, mtp_prof[2] * k, mtp_prof[3] * k, mtp_prof[4] * k, pT[4] * k,
                       (tg - pT[0] - pT[1] - pT[2] - pT[3] - pT[4]) * k);
                printf("PROFHC calls/pass %.1f norm %.3f down %.3f silu+q %.3f post %.3f ms/pass\n", hcs0[4] / passes, 1e3 * hcs0[0] / passes, 1e3 * hcs0[1] / passes, 1e3 * hcs0[2] / passes, 1e3 * hcs0[3] / passes);
                printf("PROFBW"); for (int i = 0; i < P_COUNT; i++) if (pv[i] > 0 && pb[i] > 0) printf(" %s %.1fMB/pass %.2fGB/s", prof_names[i], pb[i] / passes / 1e6, pb[i] / pv[i] / 1e9); printf("\n");
            }
            printf("[K=%d mtp=%d ngmin=%d pskip=%.2f pth=%.2f] %d tok in %.2fs = %.2f tok/s | %d passes, %.2f tok/pass | drafted %d accepted %d (%.0f%%)",
                   K, mtpk, CN[ci], CP[ci], CT[ci], ngot, tg, ngot / tg, passes, (double)ngot / passes, drafted, accepted, drafted ? 100.0 * accepted / drafted : 0);
            if (dm && dm->n_calls) printf(" | mtp: %d drafts, accepted %d/%d, %.1f ms per draft call", nmtp, accmtp, dmtp, 1e3 * dm->t_draft / dm->n_calls);
            { long mf = majflt_now() - mf1, sw = pswpin_now() - sw1; printf(" | majflt %ld (%.1f/tok) pswpin %ld (%.1f/tok) avail %ld MB", mf, (double)mf / ngot, sw, (double)sw / ngot, memavail_kb() / 1024);
              printf(" | cold experts %.2f/tok", (double)(nord_cold_hits - ch1) / ngot); }
            printf(" | Nhist"); for (int i = 1; i <= NORD_MAXT; i++) if (nh[i]) printf(" %d:%d", i, nh[i]); printf(" dsteps %d", dsteps);
            printf(" | accepted by depth:"); for (int i = 0; i < NORD_MAXT && depn[i]; i++) printf(" %d/%d", dep[i], depn[i]);
            printf("\n");
            if (ci == 0) { nbase = ngot; memcpy(base, ctxt + np, ngot * 4); tbase = tg; }
            else {
                int fd = -1; for (int i = 0; i < (nbase < ngot ? nbase : ngot); i++) if (base[i] != ctxt[np + i]) { fd = i; break; }
                printf("    identical to first config: %s (first diff %d), speedup %.2fx\n", fd < 0 && nbase == ngot ? "YES" : "NO", fd, (tbase / nbase) / (tg / ngot));
            }
            if (ci == 0 || getenv("SHOWTOK")) { printf("    tokens:"); for (int i = 0; i < ngot; i++) printf(" %d", ctxt[np + i]); printf("\n"); }
            fflush(stdout);
        }
      }
        return 0;
    }
    if (ngen) {
        int prompt[4096], np = 0;
        if (ref) { for (int i = 0; i < nprompt; i++) prompt[np++] = rtok[i]; } else prompt[np++] = 760;
        double tp = now_sec();
        for (int i = 0; i < np; i += batch) {
            int n = np - i < batch ? np - i : batch;
            forward(&m, st, prompt + i, n, logits, false);
        }
        tp = now_sec() - tp;
        int tok = argmax(logits, V);
        memset(prof_t, 0, sizeof prof_t); memset(prof_bytes, 0, sizeof prof_bytes);
        int out[4096], no = 0; out[no++] = tok;
        double tg = now_sec();
        for (int i = 0; i < ngen; i++) {
            forward(&m, st, &tok, 1, logits, false);
            tok = argmax(logits, V); out[no++] = tok;
        }
        tg = now_sec() - tg;
        printf("prompt %d tokens in %.2fs (%.2f tok/s, batch %d)\n", np, tp, np / tp, batch);
        printf("decode %d tokens in %.2fs: %.2f tok/s\n", ngen, tg, ngen / tg);
        printf("tokens:"); for (int i = 0; i < no; i++) printf(" %d", out[i]); printf("\n");
        if (ref) { int ok = 0, n = 0; for (int i = 0; i < no && nprompt + i < nref; i++, n++) ok += out[i] == rtok[nprompt + i]; printf("greedy tokens matching ref: %d/%d\n", ok, n); }
        double tot = 0, totb = 0; for (int i = 0; i < P_COUNT; i++) { tot += prof_t[i]; totb += prof_bytes[i]; }
        printf("per token: %.1f ms, weights read %.1f MB -> %.2f GB/s effective\n", 1e3 * tg / ngen, totb / ngen / 1e6, totb / tg / 1e9);
        for (int i = 0; i < P_COUNT; i++)
            if (prof_t[i] > 0) printf("  %-12s %7.2f ms/tok %5.1f%%  %7.1f MB/tok  %6.2f GB/s\n", prof_names[i], 1e3 * prof_t[i] / ngen,
                                      100 * prof_t[i] / tot, prof_bytes[i] / ngen / 1e6, prof_t[i] > 0 ? prof_bytes[i] / prof_t[i] / 1e9 : 0);
    }
    return 0;
}
