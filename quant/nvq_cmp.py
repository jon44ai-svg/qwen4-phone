#!/usr/bin/env python3
"""Compare the expert blobs of two .nvq files tensor by tensor (byte for byte).
usage: nvq_cmp.py A.nvq B.nvq [--layers 0,1]   exit 0 if every tensor present in both (and selected) is identical."""
import sys, struct, argparse
import numpy as np


def ents(p):
    with open(p, 'rb') as f:
        mg, v, nl, ne = struct.unpack('<4sIII', f.read(16)); assert mg == b'NVQ2'
        return ne, [struct.unpack('<IIQQ', f.read(24)) for _ in range(nl * 3)]


ap = argparse.ArgumentParser(); ap.add_argument('a'); ap.add_argument('b'); ap.add_argument('--layers'); x = ap.parse_args()
na, ea = ents(x.a); nb, eb = ents(x.b); assert na == nb, (na, nb)
sel = None if x.layers is None else {int(v) for v in x.layers.split(',')}
bad = n = 0
for i, (A, B) in enumerate(zip(ea, eb)):
    L, ty = divmod(i, 3)
    if (sel is not None and L not in sel) or A[0] == 0 or B[0] == 0:
        continue
    n += 1
    if A[:2] != B[:2] or A[3] != B[3]:
        print(f'blk.{L} {"gud"[ty]}: shape/size differ {A} {B}'); bad += 1; continue
    da = np.fromfile(x.a, np.uint8, na * A[3], offset=A[2]); db = np.fromfile(x.b, np.uint8, nb * B[3], offset=B[2])
    d = int((da != db).sum())
    print(f'blk.{L} {("gate", "up", "down")[ty]}: {"IDENTICAL" if d == 0 else f"{d} of {da.size} bytes differ"}')
    bad += d != 0
print(f'{n} tensors compared, {bad} differ'); sys.exit(1 if bad or n == 0 else 0)
