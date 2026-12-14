#!/usr/bin/env python3
"""NVQ2 encoder: routed experts of any MoE GGUF -> .nvq side file (2-dim VQ, 4-bit codes, 16 codebooks of 16 entries,
one 4-bit scale + 4-bit codebook id per 64 weights, fp16 row scale).  bpw = 2 + 8/64 + 16/K  (2.133 at K=2048).

For one command from a GGUF to an NVQ2 GGUF, use gguf_to_nvq2.py, which drives this.

usage: nvq_convert.py OUT.nvq --src MODEL.gguf [--imatrix IMAT.gguf] [--layers 0,1,..] [--gpu-budget-gb 24]
                      [--fq TARGET.gguf] [--log LOG.jsonl] [--fresh]
  --src        any GGUF (or any shard of a split GGUF) with blk.L.ffn_{gate,up,down}_exps.weight [K, M, E]. Q8_0 is read on the GPU (fast path,
               bit-identical to the original encoder); every other type (BF16/F16/F32/Q4_0../K-quants/MXFP4..)
               is dequantized with gguf-py first.
  --imatrix    llama-imatrix output in GGUF form (per-expert in_sum2 + counts). Without one every input column
               weighs the same (works, lower quality).
  --layers     subset of layers (default: every layer that has routed experts).
  --gpu-budget-gb  GPU memory one tensor may take. A tensor that fits is encoded whole (one set of 16 codebooks
               shared by all experts: the original method). A bigger one (DeepSeek-class experts) is encoded in
               expert slices, each slice with its own codebooks; the format stores codebooks per expert anyway.
  Resumable: progress lives in OUT.nvq.progress.json; rerunning the same command continues after the last finished
  tensor. --fresh starts over.
  Deterministic: the same command gives byte-identical output on every run and resume (vq.seg_sums replaced the
  atomic index_add_ that made the original encoder's bytes vary run to run).
  Tensors whose K is not a multiple of 256 (NVQ2 block size) are skipped and stay in their source type.

Side-file layout (little endian):
  char magic[4] = "NVQ2"; u32 version = 1; u32 n_layer; u32 n_expert;
  n_layer*3 entries (gate, up, down per layer): u32 M (rows), u32 K (inputs), u64 offset, u64 bytes_per_expert
     (M = 0: tensor not encoded)
  at offset: n_expert expert blobs, each = 512 B codebooks + M rows
     codebooks: 16 books x [16 int8 coord0][16 int8 coord1]
     row (K/4 + K/64 + 2 bytes): fp16 D | K/64 meta bytes (lo nibble s, hi nibble book) | K/4 code bytes
  weight decode for 64-chunk c of a row, byte j (0..15) of the chunk's 16 code bytes, book b, scale s (meta byte c):
     lo = code & 15 :  w[64c+j]    = D*(s+1)*cb[b].c0[lo],  w[64c+16+j] = D*(s+1)*cb[b].c1[lo]
     hi = code >> 4 :  w[64c+32+j] = D*(s+1)*cb[b].c0[hi],  w[64c+48+j] = D*(s+1)*cb[b].c1[hi]
"""
import os, sys, json, time, struct, argparse
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')   # fixed cuBLAS workspace: reproducible matmuls
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
GGUF_PY = os.environ.get('NVQ_GGUF_PY', os.path.expanduser('~/wednesday/oga-wt/ogai-e/llama.cpp-up/gguf-py'))
if os.path.isdir(GGUF_PY):
    sys.path.insert(0, GGUF_PY)          # recent gguf-py (dequantizes every current type); imported before vq.py
from gguf import GGUFReader, GGMLQuantizationType as QT   # can push its own older copy onto sys.path
from gguf.quants import dequantize
import gguf_io
from vq import load_q8, encode_q8, imatrix_weights, rel_err, dev

TYPES = ('gate', 'up', 'down')
MEM_FACTOR = 14   # peak GPU bytes per fp32 weight inside encode() (measured ~12x, kept with headroom)


def model_info(rd):
    """arch, n_layer, n_expert and {name: (L, ty, K, M, E, qtype)} of routed-expert tensors."""
    arch = rd.arch
    n_layer = rd.field(f'{arch}.block_count')
    exps = {}
    for t in rd.tensors:
        for ty in TYPES:
            pre, suf = 'blk.', f'.ffn_{ty}_exps.weight'
            if t.name.startswith(pre) and t.name.endswith(suf):
                L = int(t.name[len(pre):-len(suf)])
                K, M, E = (int(x) for x in t.shape[:3])
                exps[t.name] = (L, ty, K, M, E, t.tensor_type)
    n_expert = max((v[4] for v in exps.values()), default=0)
    if n_layer is None:
        n_layer = max((v[0] for v in exps.values()), default=-1) + 1
    return arch, n_layer, n_expert, exps


def nvq_row_bytes(K):
    return 2 + K // 64 + K // 4


def load_slice(t, e0, e1):
    """experts e0:e1 of a GGUF expert tensor -> float32 (E', M, K) on the GPU."""
    if t.tensor_type == QT.Q8_0:
        return load_q8_slice(t, e0, e1)
    raw = np.asarray(t.data)[e0:e1]
    if t.tensor_type == QT.F32:
        w = np.asarray(raw, dtype=np.float32)
    elif t.tensor_type == QT.F16:
        w = np.asarray(raw).astype(np.float32)
    else:
        w = dequantize(np.ascontiguousarray(raw), t.tensor_type)
    K, M = int(t.shape[0]), int(t.shape[1])
    return torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32).reshape(e1 - e0, M, K)).to(dev)


class _Slice:   # duck-types a GGUFReader tensor for vq.load_q8 (which reads .data)
    def __init__(self, data):
        self.data = data


def load_q8_slice(t, e0, e1):
    raw = np.asarray(t.data)
    return load_q8(t if (e0, e1) == (0, raw.shape[0]) else _Slice(raw[e0:e1]))


def imp_for(im, name, E, K):
    if im is not None and name + '.in_sum2' in im:
        return imatrix_weights(im, name, E, K)[0]
    return torch.ones(E, K, device=dev)


def expert_chunk(E, M, K, budget_gb):
    per_expert = M * K * 4 * MEM_FACTOR
    return max(1, min(E, int(budget_gb * 2**30 // per_expert)))


def encode_tensor(t, imp, chunk, encode):
    """-> (blob uint8 [E, 512 + M*rb], relerr). Whole tensor when chunk >= E (original method)."""
    E = int(t.shape[2])
    blobs = []; num = den = 0.0
    for e0 in range(0, E, chunk):
        e1 = min(E, e0 + chunk)
        W = load_slice(t, e0, e1); I = imp[e0:e1]
        What, blob = encode(W, I)
        r = rel_err(W, What, I)
        d = float(sum((I[i:i + 16].unsqueeze(1) * W[i:i + 16] ** 2).sum() for i in range(0, W.shape[0], 16)))
        num += r * d; den += d
        blobs.append(blob)
        last_What = What if chunk >= E else None
        del W, What; torch.cuda.empty_cache()
    return (blobs[0] if len(blobs) == 1 else np.concatenate(blobs, 0)), num / max(den, 1e-30), last_What


def convert(out, src, imatrix=None, layers=None, gpu_budget_gb=24.0, fq=None, log=None, fresh=False, quiet=False):
    from nvq_core import encode
    rd = gguf_io.open_model(src)
    arch, n_layer, n_expert, exps = model_info(rd)
    if not exps:
        raise SystemExit(f'{src}: no routed-expert tensors (blk.L.ffn_{{gate,up,down}}_exps.weight) found')
    T = {t.name: t for t in rd.tensors}
    im = {t.name: t for t in GGUFReader(imatrix).tensors} if imatrix else None
    tgt = {t.name: t for t in GGUFReader(fq, 'r+').tensors} if fq else None
    want = sorted({v[0] for v in exps.values()}) if layers is None else list(layers)
    todo = [(L, ty) for L in want for ty in TYPES if f'blk.{L}.ffn_{ty}_exps.weight' in exps]
    logf = open(log, 'a') if log else None

    def emit(rec):
        if not quiet:
            print(json.dumps(rec), flush=True)
        if logf:
            logf.write(json.dumps(rec) + '\n'); logf.flush()

    prog_path = out + '.progress.json'
    key = dict(src=os.path.abspath(src), imatrix=os.path.abspath(imatrix) if imatrix else None, layers=want,
               budget=gpu_budget_gb, n_layer=n_layer, n_expert=n_expert)
    prog = None
    if not fresh and os.path.exists(prog_path) and os.path.exists(out):
        p = json.load(open(prog_path))
        if p.get('key') == key:
            prog = p
        else:
            raise SystemExit(f'{prog_path} belongs to a different run (src/imatrix/layers/budget changed); '
                             f'pass --fresh to start over')
    hdr = struct.pack('<4sIII', b'NVQ2', 1, n_layer, n_expert)
    dir_off = len(hdr)
    entries = [(0, 0, 0, 0)] * (n_layer * 3)
    if prog is None:
        f = open(out, 'w+b'); f.write(hdr); f.write(b'\0' * (n_layer * 3 * 24))
        prog = dict(key=key, done={}, end=f.tell(), bits=0, n=0, skipped=[])
    else:
        f = open(out, 'r+b'); f.truncate(prog['end'])
        for k, e in prog['done'].items():
            entries[int(k)] = tuple(e)
        emit(dict(event='resume', done=len(prog['done']), of=len(todo)))
    f.seek(prog['end'])

    t0 = time.time()
    for i, (L, ty) in enumerate(todo):
        idx = L * 3 + TYPES.index(ty)
        if str(idx) in prog['done']:
            continue
        name = f'blk.{L}.ffn_{ty}_exps.weight'
        _, _, K, M, E, qt = exps[name]
        if K % 256 or E != n_expert:
            prog['skipped'].append(name)
            emit(dict(event='skip', tensor=name, reason=f'K={K} not a multiple of 256' if K % 256 else f'E={E}'))
            continue
        imp = imp_for(im, name, E, K)
        chunk = expert_chunk(E, M, K, gpu_budget_gb)
        blob, e, What = encode_tensor(T[name], imp, chunk, encode)
        off = f.tell(); f.write(blob.tobytes())
        entries[idx] = (M, K, off, blob.shape[1])
        f.seek(dir_off + idx * 24); f.write(struct.pack('<IIQQ', *entries[idx])); f.seek(0, 2)
        f.flush(); os.fsync(f.fileno())
        if tgt is not None:
            assert tgt[name].tensor_type == QT.Q8_0 and What is not None, '--fq needs a Q8_0 target and whole tensors'
            tgt[name].data[...] = encode_q8(What)
        prog['done'][str(idx)] = entries[idx]; prog['end'] = f.tell()
        prog['bits'] += (blob.shape[1] - 512) * 8 * E; prog['n'] += E * M * K
        json.dump(prog, open(prog_path + '.tmp', 'w')); os.replace(prog_path + '.tmp', prog_path)
        emit(dict(layer=L, type=ty, src_type=qt.name, relerr=e, experts_per_slice=chunk,
                  row_bytes=(blob.shape[1] - 512) // M, n=f'{len(prog["done"])}/{len(todo)}',
                  sec=round(time.time() - t0, 1)))
        del What; torch.cuda.empty_cache()
    size = f.tell(); f.close()
    summ = dict(done=True, tensors=len(prog['done']), skipped=prog['skipped'],
                expert_bpw_excl_books=prog['bits'] / max(prog['n'], 1), nvq_GB=round(size / 1e9, 3))
    emit(summ)
    return summ


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out'); ap.add_argument('--src', required=True); ap.add_argument('--imatrix')
    ap.add_argument('--layers'); ap.add_argument('--gpu-budget-gb', type=float, default=24.0)
    ap.add_argument('--fq'); ap.add_argument('--log'); ap.add_argument('--fresh', action='store_true')
    a = ap.parse_args()
    convert(a.out, a.src, a.imatrix, None if a.layers is None else [int(x) for x in a.layers.split(',')],
            a.gpu_budget_gb, a.fq, a.log, a.fresh)
