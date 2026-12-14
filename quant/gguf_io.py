"""GGUF plumbing for the NVQ2 pipeline: read single or split GGUFs as one model, copy metadata byte for byte
(minus split.* keys, plus overrides), write a GGUF v3 from a tensor plan.

  open_model(path)            any shard of NAME-0000k-of-0000n.gguf (or a plain file) -> Model
  Model.tensors / .fields     all tensors of all shards / metadata of shard 1 (gguf-py ReaderTensor / ReaderField)
  kv_blob(model, set_={}, trim_to=None) -> (n_kv, bytes)
  write_gguf(path, n_kv, kv, plan, align, log)   plan: [(name, dims, ggml_type, nbytes, get_bytes())]
"""
import os, re, struct
import numpy as np
from gguf import GGUFReader, GGUFValueType as VT

SPLIT_RE = re.compile(r'^(.*)-(\d{5})-of-(\d{5})\.gguf$')
SCALAR = {VT.UINT8: 'B', VT.INT8: 'b', VT.UINT16: 'H', VT.INT16: 'h', VT.UINT32: 'I', VT.INT32: 'i',
          VT.FLOAT32: 'f', VT.BOOL: '?', VT.UINT64: 'Q', VT.INT64: 'q', VT.FLOAT64: 'd'}


def shard_paths(path):
    m = SPLIT_RE.match(path)
    if not m:
        return [path]
    n = int(m.group(3))
    ps = [f'{m.group(1)}-{i:05d}-of-{n:05d}.gguf' for i in range(1, n + 1)]
    missing = [p for p in ps if not os.path.exists(p)]
    if missing:
        raise SystemExit(f'split GGUF incomplete, missing: {missing}')
    return ps


class Model:
    def __init__(self, path):
        self.paths = shard_paths(os.path.abspath(path))
        self.readers = [GGUFReader(p) for p in self.paths]
        self.first = self.readers[0]
        self.fields = self.first.fields
        self.tensors = [t for r in self.readers for t in r.tensors]
        self.alignment = int(self.fields['general.alignment'].parts[-1][0]) if 'general.alignment' in self.fields else 32
        self.nbytes = sum(os.path.getsize(p) for p in self.paths)

    def field(self, key, default=None):
        f = self.fields.get(key)
        if f is None:
            return default
        return f.contents()

    @property
    def arch(self):
        return self.field('general.architecture')


def open_model(path):
    return Model(path)


def _raw(model, f):
    return np.asarray(model.first.data[f.offset:f.offset + sum(int(p.nbytes) for p in f.parts)]).tobytes()


def _kv(name, vtype, value, atype=None):
    nm = name.encode()
    b = struct.pack('<Q', len(nm)) + nm + struct.pack('<I', vtype)
    if vtype == VT.ARRAY:
        b += struct.pack('<IQ', atype, len(value)) + struct.pack(f'<{len(value)}{SCALAR[atype]}', *value)
    else:
        b += struct.pack('<' + SCALAR[vtype], value)
    return b


def kv_blob(model, set_=None, trim_to=None):
    """Metadata of shard 1, raw bytes, without split.* keys. set_: {key: value} for existing scalar keys.
    trim_to: N -> numeric arrays under '{arch}.' whose length is the old block_count are cut to N."""
    set_ = set_ or {}
    arch = model.arch
    n_layer = model.field(f'{arch}.block_count')
    out = []; n = 0
    for name, f in model.fields.items():
        if name.startswith('GGUF.') or name.startswith('split.'):
            continue
        t = f.types[0]
        if name in set_:
            assert t in SCALAR, f'can only override scalar keys ({name})'
            out.append(_kv(name, t, set_[name]))
        elif (trim_to is not None and t == VT.ARRAY and name.startswith(arch + '.') and len(f.types) > 1
              and f.types[1] in SCALAR and len(f.data) == n_layer):
            vals = f.contents()[:trim_to]
            out.append(_kv(name, VT.ARRAY, vals, f.types[1]))
        else:
            out.append(_raw(model, f))
        n += 1
    return n, b''.join(out)


def write_gguf(path, n_kv, kv, plan, align=32, log=None):
    pad = lambda x: (x + align - 1) // align * align
    infos = bytearray(); off = 0
    for name, dims, ty, nbytes, _ in plan:
        nm = name.encode()
        infos += struct.pack('<Q', len(nm)) + nm + struct.pack('<I', len(dims))
        infos += struct.pack(f'<{len(dims)}Q', *dims) + struct.pack('<IQ', ty, off)
        off = pad(off + nbytes)
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sIQQ', b'GGUF', 3, len(plan), n_kv))
        f.write(kv); f.write(infos)
        f.write(b'\0' * (pad(f.tell()) - f.tell()))
        base = f.tell()
        for name, dims, ty, nbytes, get in plan:
            data = get()
            assert data.nbytes == nbytes, (name, data.nbytes, nbytes)
            f.write(memoryview(np.ascontiguousarray(data)).cast('B'))
            f.write(b'\0' * (pad(f.tell() - base) - (f.tell() - base)))
            if log:
                log(name, dims, ty, nbytes)
    return off
