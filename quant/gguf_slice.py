#!/usr/bin/env python3
"""Cut a small test model out of a GGUF: the first N layers, optionally with the routed experts re-typed
(e.g. to BF16, to test the pipeline on a non-Q8 source without a 70 GB BF16 download).

  python gguf_slice.py SRC.gguf OUT.gguf --layers 2 [--expert-type bf16|f16|f32|q8_0|keep]

Keeps every non-block tensor (embeddings, output, ...) and blk.0..N-1; sets {arch}.block_count = N, cuts per-layer
metadata arrays to N and sets nextn_predict_layers to 0 (MTP layers sit after the last block). The result loads in
llama.cpp as a (useless but valid) N-layer model, so a pipeline output built from it can be smoke-tested end to end.
SRC may be any shard of a split GGUF.
"""
import os, sys, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nvq_convert as nc                                   # puts the recent gguf-py on sys.path
import gguf_io
from gguf import GGMLQuantizationType as QT
from gguf.quants import dequantize, quantize
from gguf.constants import GGML_QUANT_SIZES


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src'); ap.add_argument('out'); ap.add_argument('--layers', type=int, required=True)
    ap.add_argument('--expert-type', default='keep')
    a = ap.parse_args()
    md = gguf_io.open_model(a.src); arch = md.arch; N = a.layers
    old = md.field(f'{arch}.block_count')
    assert 0 < N <= old, (N, old)
    sets = {f'{arch}.block_count': N}
    if f'{arch}.nextn_predict_layers' in md.fields:
        sets[f'{arch}.nextn_predict_layers'] = 0
    if f'{arch}.leading_dense_block_count' in md.fields:
        sets[f'{arch}.leading_dense_block_count'] = min(N - 1, md.field(f'{arch}.leading_dense_block_count'))
    n_kv, kv = gguf_io.kv_blob(md, set_=sets, trim_to=N)
    et = None if a.expert_type == 'keep' else QT[a.expert_type.upper()]

    def keep(name):
        if not name.startswith('blk.'):
            return True
        return int(name.split('.')[1]) < N

    plan = []
    for t in md.tensors:
        if not keep(t.name):
            continue
        dims = [int(x) for x in t.shape]
        if et is not None and t.name.endswith('_exps.weight') and t.tensor_type != et:
            n = int(t.n_elements); bs, ts = GGML_QUANT_SIZES[et]

            def get(t=t):
                raw = np.asarray(t.data)
                w = raw.astype(np.float32) if t.tensor_type in (QT.F32, QT.F16) else dequantize(raw, t.tensor_type)
                w = w.reshape(-1, int(t.shape[0]))
                return w.view(np.uint8).reshape(-1) if et == QT.F32 else quantize(w, et).view(np.uint8).reshape(-1)
            plan.append((t.name, dims, int(et), n // bs * ts, get))
        else:
            plan.append((t.name, dims, int(t.tensor_type), int(t.n_bytes),
                         lambda t=t: np.asarray(t.data).view(np.uint8).reshape(-1)))
    gguf_io.write_gguf(a.out, n_kv, kv, plan, md.alignment,
                       lambda name, dims, ty, nb: print(name, QT(ty).name, dims) if name.endswith('_exps.weight') else None)
    print(f'wrote {a.out}: {arch}, {N} of {old} layers, {len(plan)} tensors, {os.path.getsize(a.out) / 1e9:.2f} GB')


if __name__ == '__main__':
    main()
