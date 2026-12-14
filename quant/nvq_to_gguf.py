#!/usr/bin/env python3
"""Write one standard GGUF whose routed experts are NVQ2 (ggml type 44), for llama.cpp with the OGAI-E NVQ2 patch.

  nvq_to_gguf.py SRC.gguf EXPERTS.nvq OUT.gguf

Every tensor of SRC.gguf is copied as is, except blk.L.ffn_{gate,up,down}_exps.weight for the layers in the .nvq file:
those become NVQ2 [K, M, E] plus a companion blk.L.ffn_X_exps.scale int8 [512, E] holding each expert's 16 codebooks.
Metadata (all KV pairs) is copied byte for byte.

NVQ2 block (256 weights, 70 bytes): fp16 d | 4 meta (lo nibble scale, hi nibble book) | 64 code bytes.
A .nvq row (fp16 D | K/64 meta | K/4 codes) becomes K/256 blocks with d = D, meta[4b:4b+4], codes[64b:64b+64].
"""
import sys, struct
import numpy as np
from gguf import GGUFReader

GGML_TYPE_I8, GGML_TYPE_NVQ2, QK = 24, 44, 256


def nvq_dir(path):
    with open(path, 'rb') as f:
        magic, ver, n_layer, n_expert = struct.unpack('<4sIII', f.read(16))
        assert magic == b'NVQ2' and ver == 1, (magic, ver)
        ents = [struct.unpack('<IIQQ', f.read(24)) for _ in range(n_layer * 3)]
    out = {}
    for i, (M, K, off, bpe) in enumerate(ents):
        if M == 0:
            continue
        L, ty = divmod(i, 3)
        out[f'blk.{L}.ffn_{("gate", "up", "down")[ty]}_exps.weight'] = (M, K, off, bpe)
    return n_expert, out


def to_blocks(blob, M, K):
    """blob: [E, 512 + M*rb] uint8 -> (books [E, 512] int8, blocks [E, M, K/256*70] uint8)"""
    E = blob.shape[0]; nch = K // 64; nb = K // QK; rb = 2 + nch + K // 4
    books = blob[:, :512].view(np.int8)
    rows = blob[:, 512:].reshape(E, M, rb)
    d = rows[:, :, 0:2]
    meta = rows[:, :, 2:2 + nch].reshape(E, M, nb, 4)
    codes = rows[:, :, 2 + nch:].reshape(E, M, nb, 64)
    blk = np.concatenate([np.broadcast_to(d[:, :, None, :], (E, M, nb, 2)), meta, codes], axis=3)
    return books, np.ascontiguousarray(blk).reshape(E, M, nb * 70)


def main(src_path, nvq_path, out_path):
    rd = GGUFReader(src_path)
    n_expert, nvq = nvq_dir(nvq_path)
    align = 32
    if 'general.alignment' in rd.fields:
        align = int(rd.fields['general.alignment'].parts[-1][0])
    kv_start = 24  # magic, version, n_tensors, n_kv
    kv_end = rd.tensors[0].field.offset
    raw = np.memmap(src_path, mode='r')
    n_kv = struct.unpack_from('<Q', raw, 16)[0]

    plan = []  # (name, dims, type, nbytes, writer)
    for t in rd.tensors:
        dims = [int(x) for x in t.shape]  # ggml order [ne0, ne1, ...]
        if t.name in nvq:
            M, K, off, bpe = nvq[t.name]
            assert dims[:2] == [K, M] and dims[2] == n_expert, (t.name, dims, K, M, n_expert)
            nbytes = n_expert * M * (K // QK) * 70
            plan.append((t.name, dims, GGML_TYPE_NVQ2, nbytes, ('w', t.name)))
            plan.append((t.name[:-len('weight')] + 'scale', [512, n_expert], GGML_TYPE_I8, 512 * n_expert, ('b', t.name)))
        else:
            plan.append((t.name, dims, int(t.tensor_type), int(t.n_bytes), ('c', t)))

    pad = lambda n: (n + align - 1) // align * align
    infos = bytearray(); off = 0
    for name, dims, ty, nbytes, _ in plan:
        nm = name.encode()
        infos += struct.pack('<Q', len(nm)) + nm + struct.pack('<I', len(dims))
        infos += struct.pack(f'<{len(dims)}Q', *dims) + struct.pack('<IQ', ty, off)
        off = pad(off + nbytes)

    cache = {}
    def blocks_of(name):
        if name not in cache:
            cache.clear()
            M, K, o, bpe = nvq[name]
            blob = np.fromfile(nvq_path, dtype=np.uint8, count=n_expert * bpe, offset=o).reshape(n_expert, bpe)
            cache[name] = to_blocks(blob, M, K)
        return cache[name]

    with open(out_path, 'wb') as f:
        f.write(struct.pack('<4sIQQ', b'GGUF', 3, len(plan), n_kv))
        f.write(raw[kv_start:kv_end].tobytes())
        f.write(infos)
        f.write(b'\0' * (pad(f.tell()) - f.tell()))
        base = f.tell()
        for i, (name, dims, ty, nbytes, (kind, ref)) in enumerate(plan):
            if kind == 'c':
                data = np.asarray(ref.data).view(np.uint8).reshape(-1)
            elif kind == 'b':
                data = blocks_of(ref)[0].view(np.uint8).reshape(-1)
            else:
                data = blocks_of(ref)[1].reshape(-1)
            assert data.nbytes == nbytes, (name, data.nbytes, nbytes)
            f.write(data.tobytes())
            f.write(b'\0' * (pad(f.tell() - base) - (f.tell() - base)))
            if kind != 'c':
                print(f'{name}: {"nvq2" if kind == "w" else "books"} {dims} {nbytes / 2**20:.1f} MiB', flush=True)
    print('wrote', out_path)


if __name__ == '__main__':
    main(*sys.argv[1:4])
