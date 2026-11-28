import sys, statistics as st

def load(path):
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        hdr = f.readline()
        for line in f:
            p = line.rstrip('\n').split('\t')
            if len(p) < 12:
                continue
            rows.append({
                'code': p[0], 'ms': float(p[1]), 'nfinal': int(p[2]),
                'nlead': int(p[3]), 'p1': float(p[4]), 'pa': float(p[5]),
                'pb': float(p[6]), 'lead1': p[7], 'leadA': p[8],
                'leadB': p[9], 'same': int(p[10]), 'marginA': float(p[11]),
                'first': p[12] if len(p) > 12 else '',
            })
    return rows

base = load(sys.argv[1])
mass = load(sys.argv[2])
n = len(base)
print('cases', n, '| mass cases', len(mass))

# ---- 0) 搜索侧不变性：同一批输入，nfinal/first/P1/PA 应与 base 逐行相同 ----
bad = 0
for a, b in zip(base, mass):
    if a['code'] != b['code'] or a['nfinal'] != b['nfinal'] or \
       a['first'] != b['first'] or abs(a['p1'] - b['p1']) > 1e-9 or \
       abs(a['pa'] - b['pa']) > 1e-9:
        bad += 1
        if bad <= 3:
            print('MISMATCH', a['code'], a['nfinal'], b['nfinal'],
                  a['first'], '|', b['first'])
print('search-invariance mismatches:', bad, '/', n)

# ---- 1) 耗时 ----
def ms(r, k):
    v = sorted(x[k] for x in r)
    return (st.mean(v), st.median(v), v[int(0.95 * (len(v) - 1))], max(v))
for name, r in (('base', base), ('mass', mass)):
    print('%-5s ms mean=%.3f med=%.3f p95=%.3f max=%.3f' % ((name,) + ms(r, 'ms')))

# ---- 2) finals 规模（top-20 截断丢了多少）----
nf = [x['nfinal'] for x in base]
print('finals: mean=%.1f med=%d p95=%d max=%d ; >20 的窗 %d/%d (%.1f%%)'
      % (st.mean(nf), st.median(nf), sorted(nf)[int(0.95*(n-1))], max(nf),
         sum(1 for v in nf if v > 20), n,
         100.0 * sum(1 for v in nf if v > 20) / n))

# ---- 3) 三档 P(lead) ----
print('\n%-4s %8s %8s %8s %8s' % ('', 'mean', 'med', 'p05', 'p95'))
for k in ('p1', 'pa', 'pb'):
    v = sorted(x[k] for x in mass)
    print('%-4s %8.4f %8.4f %8.4f %8.4f'
          % (k, st.mean(v), st.median(v), v[int(0.05*(n-1))], v[int(0.95*(n-1))]))

# ---- 4) 首词是否改变 ----
ch_a = sum(1 for x in mass if x['lead1'] != x['leadA'])
ch_b = sum(1 for x in mass if x['lead1'] != x['leadB'])
ch_ab = sum(1 for x in mass if x['leadA'] != x['leadB'])
print('\nlead 变化: top20->all %d (%.1f%%) | top20->mass %d (%.1f%%) | all->mass %d (%.1f%%)'
      % (ch_a, 100.0*ch_a/n, ch_b, 100.0*ch_b/n, ch_ab, 100.0*ch_ab/n))

# ---- 5) 0.95 阈值过门率（旧硬门口径）----
for thr in (0.95, 0.90, 0.80):
    g1 = sum(1 for x in mass if x['p1'] >= thr)
    ga = sum(1 for x in mass if x['pa'] >= thr)
    gb = sum(1 for x in mass if x['pb'] >= thr)
    print('P>=%.2f : top20 %3d (%.1f%%)  all %3d (%.1f%%)  mass %3d (%.1f%%)'
          % (thr, g1, 100.0*g1/n, ga, 100.0*ga/n, gb, 100.0*gb/n))

# ---- 6) 单窗方向性 ----
up_pa = sum(1 for x in mass if x['pa'] > x['p1'] + 1e-12)
dn_pa = sum(1 for x in mass if x['pa'] < x['p1'] - 1e-12)
up_pb = sum(1 for x in mass if x['pb'] > x['pa'] + 1e-12)
dn_pb = sum(1 for x in mass if x['pb'] < x['pa'] - 1e-12)
print('\nP(all finals) 相对 top20: 升 %d / 降 %d / 等 %d' % (up_pa, dn_pa, n - up_pa - dn_pa))
print('P(mass) 相对 all finals: 升 %d / 降 %d / 等 %d' % (up_pb, dn_pb, n - up_pb - dn_pb))

# ---- 7) 质量放大倍数（mass 相对单条 Viterbi 句）----
# mass 是 log Σ exp(路径分)；相对该 lead 最高句，放大倍数 = exp(mass - mx)，用 P 无法直接得，改看 mean 提升比
rat = [x['pb'] / x['p1'] for x in mass if x['p1'] > 1e-9]
rat.sort()
print('PB/P1 倍数: med=%.2f p10=%.2f p90=%.2f max=%.1f'
      % (st.median(rat), rat[int(0.10*(len(rat)-1))], rat[int(0.90*(len(rat)-1))], max(rat)))

# ---- 8) same 标志统计 ----
same = sum(1 for x in mass if x['same'])
print('三档 argmax 首词一致: %d/%d (%.1f%%)' % (same, n, 100.0*same/n))

# ---- 9) 低 P 的窗（mass 口径）举例 ----
low = sorted(mass, key=lambda x: x['pb'])[:5]
print('\n最低 PB 五例:')
for x in low:
    print('  %-24s nf=%3d p1=%.3f pa=%.3f pb=%.3f lead1=%s leadB=%s'
          % (x['code'], x['nfinal'], x['p1'], x['pa'], x['pb'], x['lead1'], x['leadB']))
