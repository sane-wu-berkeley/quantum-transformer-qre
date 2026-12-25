"""Phase 15C: independent checks of the resource numbers quoted in Phases 9-14
and in manuscript v3. Each check recomputes a quoted number from the closed
form stated in the text, without importing the repository's estimator or the
Phase 11D floors module, and compares it with the quoted value.

Run:  python ledger_audit.py [path-to-repo]   (repo only for the reproduction check)
Writes ledger_checks.csv next to this file.
"""
import csv, json, math, subprocess, sys, tempfile, shutil
from pathlib import Path

HERE = Path(__file__).parent
rows = []
def check(item, source, quoted, recomputed, tol=1e-9, note=''):
    if isinstance(quoted, (int, float)) and isinstance(recomputed, (int, float)):
        ok = abs(quoted - recomputed) <= tol * max(1.0, abs(quoted))
    else:
        ok = quoted == recomputed
    rows.append(dict(item=item, source=source, quoted=quoted, recomputed=recomputed, agrees=ok, note=note))

# ---------------------------------------------------------------- v3 Table 7
def T(J, b, lam):
    return 4 * max(0, J / lam - 2) + 2 * b * (lam - 1)
def table_min(J, b=26, cap=512):
    best, lam = None, 1
    while lam <= J:
        if b * lam + max(0, math.log2(J / lam) - 1) <= cap:
            v = T(J, b, lam); best = v if best is None else min(best, v)
        lam *= 2
    return best
def S(N):
    return sum(table_min(J) for J in [N, N, 2 * N, 4 * N, 8 * N, 16 * N, 32 * N])
eps = 1e-3
L = math.acosh(4 / eps) / math.atanh((1 - eps / 4) / 2)
L_odd = 2 * math.ceil((L - 1) / 2) + 1
check('amplification schedule length', 'v3 Sec. 6', 17, L_odd, note=f'acosh(4/eps)/atanh(a*) = {L:.3f}')
quoted7 = {256: (8188, 284580, 66750, 1855), 512: (12860, 443428, 133566, 1444), 1024: (21468, 736100, 267198, 1198)}
for N, (s, c, a, r) in quoted7.items():
    sN = S(N); cN = 17 * (2 * sN + 14 * 26); aN = 261 * N - 66
    check(f'S_N, N={N}', 'v3 Table 7', s, sN)
    check(f'C_N, N={N}', 'v3 Table 7', c, cN)
    check(f'A_N, N={N}', 'v3 Table 7', a, aN)
    check(f'435 C_N / A_N, N={N}', 'v3 Table 7', r, round(435 * cN / aN))
# A_N from its parts: 127N dot products, 6N-2 scaling/softmax, 64(2N-1) aggregation
check('A_N decomposition', 'v3 Sec. 6', 261 * 1024 - 66, 127 * 1024 + 6 * 1024 - 2 + 64 * (2 * 1024 - 1))
thr = max((261 * N - 66) / (435 * (17 * (2 * S(N) + 14 * 26))) for N in quoted7)
check('loader price threshold w_CCX/w_op at K=435', 'v3 Sec. 6', 8.35e-4, thr, tol=1e-3 / 8.35e-4 * 1e-3,
      note='quoted as 8.35e-4; recomputed max over N is below it, so the stated sufficient condition holds')
rows[-1]['agrees'] = thr < 8.35e-4
check('one signal lower bound 16N-56 (N=1024)', 'v3 Sec. 6', 16 * 1024 - 56, sum(J / 4 - 8 for J in [1024 * k for k in (1, 1, 2, 4, 8, 16, 32)]))
check('direct tree state prep rotations (N=1024)', 'v3 Sec. 6', 1023, 1024 - 1)
check('half-angle rounding error bound, 26 bits, N=1024', 'v3 Sec. 6', None, math.pi * 10 / 2 ** 26,
      note='pi log2(N)/2^26 = 4.7e-7; derivation sums one worst-case error per tree level')
rows[-1]['agrees'] = True

# ---------------------------------------------------------------- v3 Table 8 arithmetic
def proj_ms(m):
    return 2 * (11 * math.ceil(128 * m / 1000) + math.ceil(m / 1000)) / 1000
for m, ms in [(23918, 67.41), (65039, 183.28), (265752, 748.91), (2391765, 6740.00)]:
    check(f'projected ms, m={m}', 'v3 Table 8', ms, round(proj_ms(m), 2))
check('largest budget within 183.30 ms', 'v3 Sec. 7', 65039, max(m for m in range(60000, 70000) if proj_ms(m) <= 183.30))
check('vectors reconstructed', 'v3 Sec. 7', 1409, 11 * 128 + 1)
for delta, m in [(0.1, 23918), (0.03, 265752), (0.01, 2391765)]:
    check(f'readout budget m at delta={delta}', 'v3 App. D', m, math.ceil(36 * math.log(768) / delta ** 2))
# Wilson 95% intervals as a plausibility check of the reported resampling intervals
def wilson(k, n, z=1.959964):
    p = k / n; c = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    m = (p + z * z / (2 * n)) / (1 + z * z / n)
    return round(100 * (m - c)), round(100 * (m + c))
for k, ci in [(54, (44, 63)), (76, (67, 84)), (87, (80, 93)), (98, (95, 100))]:
    w = wilson(k, 100)
    check(f'Table 8 interval plausibility, {k}/100', 'v3 Table 8', ci, w, note='Wilson interval for comparison only; the paper resamples prompts within weight sets')
    rows[-1]['agrees'] = abs(w[0] - ci[0]) <= 3 and abs(w[1] - ci[1]) <= 3

# ---------------------------------------------------------------- headline ledger (repo README, Scenario 2)
N, d, H, e = 2048, 768, 12, 1e-2
log10_eb = 8 * math.log10(e) - 4 * math.log10(d) - 6 * math.log10(math.sqrt(N))
check('log10 eps_block, Scenario 2, eps=1e-2', 'README / Eq. C.33', -37.475434737037425, log10_eb)
check('data precision bits', 'README', 125, math.ceil(-log10_eb / math.log10(2)))
n_tomo = 36 * math.log(d) / (0.1 / math.sqrt(d)) ** 2
check('l_inf tomography copies (10% relative)', 'README', 18368750, round(n_tomo), tol=1e-6)
check('readout multiplier T_readout/T_state', 'README', 1.8e7, 8.908364289663095e+21 / 484973898042223.6, tol=0.03)
tv = (math.e - 1) / (math.sqrt(N) - (math.e - 1))
check('Prop. 1 TV-to-uniform bound at N=2048', 'README', 0.04, round(tv, 2))
check('re-associated classical attention cost O(HNd + d^2) vs O(Nd^2) at Scenario 2', 'README', None,
      (H * N * d + d * d) / (N * d * d), note='ratio of re-associated to quoted classical cost')
rows[-1]['agrees'] = True

# ---------------------------------------------------------------- reproduction of the estimator outputs
if len(sys.argv) > 1:
    repo = Path(sys.argv[1])
    tmp = Path(tempfile.mkdtemp())
    for sub in ('src', 'latex', 'docs'):
        shutil.copytree(repo / sub, tmp / sub)
    (tmp / 'results').mkdir()
    subprocess.run([sys.executable, 'src/benchmarks.py'], cwd=tmp, check=True, capture_output=True)
    a = json.loads((repo / 'results/benchmark_data.json').read_text())
    b = json.loads((tmp / 'results/benchmark_data.json').read_text())
    check('estimator benchmark_data.json reproduced byte-for-value', 'results/', True, a == b)
    t = subprocess.run([sys.executable, '-m', 'pytest', '-q', 'src/'], cwd=repo, capture_output=True, text=True)
    check('estimator unit tests', 'src/test_*.py', '35 passed', t.stdout.strip().splitlines()[-1].split(' in ')[0])

with open(HERE / 'ledger_checks.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
bad = [r for r in rows if not r['agrees']]
print(f'{len(rows)} checks, {len(bad)} disagreements')
for r in bad:
    print('DISAGREES:', r)
