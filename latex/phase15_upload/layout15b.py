"""Fixed size of each width-64 layout in the Phase 15B comparison.

Use two FP16 parameters for grids up to 10 bits and two FP32 parameters
for wider grids. A flag costs one bit per stored block. A required format
upgrade beyond the fixed layout is a budget violation, never a new price.
"""
import re
from functools import lru_cache


@lru_cache(None)
def layout_bits(method, config, n, h=64, p=64):
    fields = re.findall(r'([nrmkvcb])(u?\d+)', config)
    if ''.join(a + b for a, b in fields) != config:
        raise ValueError(config)
    f = dict(fields)
    def block(rows, cols, code):
        code = str(code)
        b = int(code.lstrip('u'))
        if b == 0:
            return 0
        size = rows * cols * b + 1
        if code not in ('16', '32'):
            size += rows * ((cols + 63) // 64) * (64 if b > 10 else 32)
        return size

    total = 32
    if method == 'mean':
        return total + block(1, p, f['b'])
    if method in ('kv', 'kv_freekey'):
        return total + block(n, p, f['v']) + block(h, n, f.get('k', 0))
    if method in ('recent', 'kmeans'):
        m = int(f['n'])
        extra = 16 * m if method == 'kmeans' else block(1, p, 16)
        return total + block(h, m, f['b']) + block(m, p, f['b']) + extra
    if method == 'lowrank':
        r, b = int(f['r']), f['b']
        return total + sum(block(r, n, b) + block(r, d, b) + block(1, d, b) for d in (h, p))
    if method == 'first' or method.startswith('second'):
        total += block(1, p, f['m']) + block(h, p, f['b'])
        if method != 'first':
            rank = int(f.get('r', h))
            width = rank * (rank + 1) // 2
            total += block(width, p, f['c'])
            if 'freekey' not in method:
                total += block(1, width, f['c'])
                if 'pca' in method:
                    total += block(rank, h, 8)
        return total
    raise ValueError(method)
