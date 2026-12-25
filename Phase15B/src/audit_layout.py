"""Reproduce the revised Table 4 from archived outputs. No model downloads.

Run from any directory. This checks summaries, not raw activation capture.
All archived maxima equal the compulsory layout, hence the calibration-only
maximum must be identical (it lies between those two numbers).
"""
import csv
import gzip
import math
from collections import defaultdict, Counter
from pathlib import Path
from statistics import mean, median
from layout15b import layout_bits

BASE = Path(__file__).resolve().parents[1] / 'results' / 'long_full'
KEY = ('model', 'n', 'regime', 'budget')


def key(r):
    return tuple(r[k] for k in KEY)


def read(name):
    path = BASE / name
    op = gzip.open if name.endswith('.gz') else open
    with op(path, 'rt', newline='') as stream:
        yield from csv.DictReader(stream)


def verify():
    if not __debug__:
        raise RuntimeError('Run without -O to keep the checks active.')
    count = 0
    for row in read('frontier_test.csv'):
        assert int(row['bits']) == layout_bits(row['method'], row['config'], int(row['n'])), row
        count += 1
    assert count == 10602
    print(f'Analytic charge equals archived maximum for all {count} configuration rows.')
    scores = defaultdict(dict)
    settings = defaultdict(set)
    for r in read('budget_selection.csv.gz'):
        k = key(r), r['family']
        assert int(r['bits']) == layout_bits(r['method'], r['config'], int(r['n'])) <= int(r['budget'])
        settings[k].add((r['method'], r['config']))
        assert int(r['prompt']) not in scores[k]
        scores[k][int(r['prompt'])] = float(r['score'])
    for k, vals in scores.items():
        assert len(settings[k]) == 1 and set(vals) == set(range(16, 32)), k
    avg = {k: mean(v.values()) for k, v in scores.items()}
    cells = {k for k, family in avg}
    assert len(cells) == 585
    print(f'{len(scores)} selections checked against 16 test scores each.')
    tests = {}
    families = defaultdict(list)
    for r in read('paired_tests.csv'):
        a, b = r['a'], r['b']
        k = key(r)
        if ('free' in a or 'free' in b) and k[2] != 'amplified':
            continue
        diff = avg[k, a] - avg[k, b]
        assert math.isclose(diff, float(r['mean_diff']), abs_tol=1e-11)
        tests[k, a, b] = [diff, float(r['q_bh'])]
        families[a, b].append((float(r['p']), k))
    # Correct the free-key comparisons over the amplified target alone.
    # Preserve the original q values too, for a sensitivity check.
    for (a, b), items in families.items():
        last = 1.0
        for rank, (pv, k) in reversed(list(enumerate(sorted(items), 1))):
            last = min(last, pv * len(items) / rank)
            tests[k, a, b].append(last)
    table = []
    for regime, second, ref in [('native', 'second_any', 'classical'),
                                ('normalized', 'second_any', 'classical'),
                                ('amplified', 'second_any', 'classical'),
                                ('amplified', 'second_free_any', 'kv_freekey')]:
        order = (ref, 'first', second)
        total = Counter()
        gains = []
        for n in (64, 128, 256, 512, 1024):
            c = Counter()
            for k in sorted(cells):
                if k[1:3] != (str(n), regime):
                    continue
                c['grid'] += 1
                if not all((k, f) in avg for f in order):
                    continue
                c['eligible'] += 1
                winner = min(order, key=lambda f: avg[k, f])
                c[winner] += 1
                pairs = [tests[k, second, f] for f in ('first', ref)]
                passed = [all(t[0] < -.1 and t[idx] < .05 for t in pairs) for idx in (1, 2)]
                assert passed[0] == passed[1], (k, pairs)
                if passed[1]:
                    assert winner == second
                    c['threshold'] += 1
                    c['below'] += int(int(k[3]) < n * 128 * 16)
                    gains.append(-pairs[0][0])
            table.append([regime, 'free' if 'free' in second else 'stored', n, c['grid'], c['eligible'],
                          c[ref], c['first'], c[second], c['threshold'], c['below']])
            total.update(c)
        print(regime, second, dict(total), 'median improvement vs first', median(gains) if gains else '-')
    assert [(sum(r[4] for r in table[i:i+5]), sum(r[8] for r in table[i:i+5]))
            for i in range(0,20,5)] == [(135,0),(135,9),(135,46),(111,27)]
    with open(BASE / 'matched_cells.csv', 'w', newline='') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow(['regime','keys','n','grid','all_fit','cache_best','first_best','second_best','pass_both','pass_below_fp16_payload'])
        out.writerows(table)


if __name__ == '__main__':
    verify()
