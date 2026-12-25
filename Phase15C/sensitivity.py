"""Phase 15C sensitivity analysis: when could the quantum attention row win?

One attention row at width d_h, keys/values classically available, K samples
or one state as output. Three output contracts:

  state   prepare sum_i sqrt(p_i)|i>. Classical-side alternative: compute the
          probabilities (A_N-type scan) and run the direct tree loader with
          N-1 rotations (v3 Sec. 6).
  vector  return sum_i p_i v_i to error eps. Quantum: K state preparations,
          each charged the v3 loader floor C_N (explicit SelectSwap access) or,
          with free QRAM, sqrt(M) oracle calls (v3 Prop. 2). Classical: the
          cheaper of a full scan A_N and rejection sampling with the same K
          (expected M proposals per accepted index, each a d_h dot product).
  token   end-to-end decoder (v3 Sec. 7): reported from the Table 8 arithmetic
          only; see ledger_audit.py.

Costs are logical operation counts. A wall-clock comparison multiplies by
per-operation times: classical FLOP rate f_c (default 1e14/s, one GPU) and
logical non-Clifford rate f_q (default 1e6/s, the repository's optimistic
setting) with 4 T per Toffoli. Every crossover below is therefore conditional
on those prices; we report the price ratio at which the counts would tie.
Usage: python sensitivity.py <out dir>
"""
import csv, math, sys
from pathlib import Path

def T(J, b, lam):
    return 4 * max(0, J / lam - 2) + 2 * b * (lam - 1)
def table_min(J, b, cap):
    best, lam = None, 1
    while lam <= J:
        if b * lam + max(0, math.log2(J / lam) - 1) <= cap:
            v = T(J, b, lam); best = v if best is None else min(best, v)
        lam *= 2
    return best
def loader_floor(N, b=26, cap=512, eps=1e-3):
    S = sum(table_min(J, b, cap) for J in [N, N, 2 * N, 4 * N, 8 * N, 16 * N, 32 * N])
    L = math.acosh(4 / eps) / math.atanh((1 - eps / 4) / 2)
    L = 2 * math.ceil((L - 1) / 2) + 1
    return L * (2 * S + 14 * b)
def scan(N, dh):
    # dot products (2dh-1)N, scale/softmax 6N-2, aggregation dh(2N-1)  (v3: 261N-66 at dh=64)
    return (2 * dh - 1) * N + 6 * N - 2 + dh * (2 * N - 1)

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
rows = []
for logN in range(8, 21):
    N = 2 ** logN
    for dh in (64, 128):
        for b in (26, 34, 40):
            C = loader_floor(N, b)
            A = scan(N, dh)
            for K in (1, 16, 64, 435, 15625):
                for regime, M in (('normalized', math.e ** (2 / N) if False else 1.03), ('native', N)):
                    q_loader = K * C                                     # CCX, explicit access
                    q_qram = K * (2 * math.ceil(2 * math.sqrt(M)) - 1)   # ideal oracle calls, free access
                    c_sample = K * M * (2 * dh + 1) + K * dh             # rejection sampling, exact envelope
                    c_best = min(A, c_sample)
                    rows.append(dict(N=N, d_h=dh, bits=b, K=K, regime=regime, M=round(M, 3),
                                     classical_scan=A, classical_sampling=round(c_sample), classical_best=round(c_best),
                                     quantum_loader_ccx=q_loader, quantum_free_qram_calls=q_qram,
                                     tie_price_ratio_loader=c_best / q_loader,
                                     tie_price_ratio_free_qram=c_best / q_qram,
                                     wallclock_ratio_loader=(q_loader * 4 / 1e6) / (c_best / 1e14),
                                     state_loader_over_direct=C / (2 * N - 3)))
with open(out / 'sensitivity.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# Summary: the price ratio (cost of one logical CCX or oracle call, in units of
# one classical scalar operation) below which the quantum count would win.
def pick(**kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]
lines = ['contract,regime,N,d_h,K,tie_price_ratio_loader,tie_price_ratio_free_qram,wallclock_quantum_over_classical_loader']
for regime in ('normalized', 'native'):
    for N in (256, 1024, 2 ** 14, 2 ** 20):
        for K in (1, 435):
            r = pick(N=N, d_h=64, bits=26, K=K, regime=regime)[0]
            lines.append(f"vector,{regime},{N},64,{K},{r['tie_price_ratio_loader']:.3g},{r['tie_price_ratio_free_qram']:.3g},{r['wallclock_ratio_loader']:.3g}")
for N in (256, 1024, 2 ** 14, 2 ** 20):
    r = pick(N=N, d_h=64, bits=26, K=1, regime='native')[0]
    lines.append(f"state,any,{N},64,1,{1 / r['state_loader_over_direct']:.3g},,")
(out / 'sensitivity_summary.csv').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
# Asymptotics of the loader floor relative to the scan at d_h = 64
for N in (2 ** 10, 2 ** 16, 2 ** 20, 2 ** 24):
    print('N', N, 'C_N/A_N', round(loader_floor(N) / scan(N, 64), 3))

# Free-QRAM native-scale crossover: smallest N at which the ideal query count
# advantage pays for the price of one coherent oracle call. A call must load a
# record and compute a d_h-dimensional dot product and an exponential
# reversibly, so it costs `call_ccx` logical Toffolis; `price` is the time of a
# Toffoli in units of one classical scalar operation.
lines = ['call_ccx,T_rate_per_s,price_ccx_over_flop,K,crossover_N']
for call in (1e2, 1e3, 1e4, 64 * 26 * 26):   # last: 64 schoolbook 26-bit products
    for rate in (1e6, 1e8, 1e11):
        price = 4 * 1e14 / rate
        for K in (1, 435):
            N = 256
            while N < 2 ** 200:
                c = min(scan(N, 64), K * N * 129 + K * 64)
                q = K * (2 * math.ceil(2 * math.sqrt(N)) - 1) * call * price
                if q < c:
                    break
                N *= 2
            lines.append(f"{call:g},{rate:g},{price:g},{K},{'2^%d' % round(math.log2(N)) if N < 2 ** 200 else 'none below 2^200'}")
(out / 'crossover_free_qram.csv').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
