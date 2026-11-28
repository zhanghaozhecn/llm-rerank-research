import sys, statistics as st

def load(path):
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        f.readline()
        for line in f:
            p = line.rstrip('\n').split('\t')
            if len(p) < 12:
                continue
            rows.append({'code': p[0], 'ms': float(p[1]), 'nfinal': int(p[2]),
                         'nlead': int(p[3]), 'p1': float(p[4]), 'pa': float(p[5]),
                         'pb': float(p[6]), 'lead1': p[7], 'leadA': p[8],
                         'leadB': p[9], 'same': int(p[10]),
                         'marginA': float(p[11]),
                         'first': p[12] if len(p) > 12 else ''})
    return rows

mass = load(sys.argv[1])
n = len(mass)
empty = [x for x in mass if x['nfinal'] == 0]
ok = [x for x in mass if x['nfinal'] > 0]
m = len(ok)
print('cases=%d  0-finals(无组句)=%d (%.1f%%)  有效=%d' % (n, len(empty), 100.0*len(empty)/n, m))

def q(v, p):
    v = sorted(v)
    return v[min(len(v)-1, int(p*(len(v)-1)))]

print('\nfinals(有效窗): mean=%.1f med=%d p90=%d max=%d  >20 的 %d (%.1f%%)'
      % (st.mean([x['nfinal'] for x in ok]), st.median([x['nfinal'] for x in ok]),
         q([x['nfinal'] for x in ok], 0.9), max(x['nfinal'] for x in ok),
         sum(1 for x in ok if x['nfinal'] > 20), 100.0*sum(1 for x in ok if x['nfinal'] > 20)/m))
print('distinct leads(有效窗): mean=%.1f med=%d p90=%d max=%d'
      % (st.mean([x['nlead'] for x in ok]), st.median([x['nlead'] for x in ok]),
         q([x['nlead'] for x in ok], 0.9), max(x['nlead'] for x in ok)))

# ΔP
d_pa = [x['p1'] - x['pa'] for x in ok]
d_pb = [x['p1'] - x['pb'] for x in ok]
print('\nΔP(top20 - all): mean=%.4f med=%.4f p95=%.4f max=%.4f  负值窗=%d'
      % (st.mean(d_pa), st.median(d_pa), q(d_pa, 0.95), max(d_pa),
         sum(1 for d in d_pa if d < -1e-12)))
print('ΔP(top20 - mass): mean=%.4f med=%.4f p95=%.4f max=%.4f  负值窗=%d'
      % (st.mean(d_pb), st.median(d_pb), q(d_pb, 0.95), max(d_pb),
         sum(1 for d in d_pb if d < -1e-12)))
print('|ΔP| > 0.05 : all=%d  mass=%d  (有效窗 %d)'
      % (sum(1 for d in d_pa if abs(d) > 0.05),
         sum(1 for d in d_pb if abs(d) > 0.05), m))

# 阈值翻转
for thr in (0.95, 0.90):
    flip_a = [x['code'] for x in ok if (x['p1'] >= thr) != (x['pa'] >= thr)]
    flip_b = [x['code'] for x in ok if (x['p1'] >= thr) != (x['pb'] >= thr)]
    print('阈值 %.2f 翻转: all=%d %s | mass=%d %s'
          % (thr, len(flip_a), flip_a[:5], len(flip_b), flip_b[:5]))

# 首词变化
ch = [x for x in ok if x['lead1'] != x['leadB'] or x['lead1'] != x['leadA']]
print('\n首词与 top20 不同的窗: %d' % len(ch))
for x in ch[:8]:
    print('  %-20s p1=%.4f pa=%.4f pb=%.4f lead1=%s leadA=%s leadB=%s first=%s'
          % (x['code'], x['p1'], x['pa'], x['pb'], x['lead1'], x['leadA'],
             x['leadB'], x['first']))

# 有效窗里 P 的分布
print('\n%-4s %7s %7s %7s' % ('', 'mean', 'med', 'p90'))
for k in ('p1', 'pa', 'pb'):
    v = [x[k] for x in ok]
    print('%-4s %7.4f %7.4f %7.4f' % (k, st.mean(v), st.median(v), q(v, 0.9)))

print('\nP>=0.95 (有效窗): top20 %d (%.1f%%) all %d mass %d'
      % (sum(1 for x in ok if x['p1'] >= 0.95),
         100.0*sum(1 for x in ok if x['p1'] >= 0.95)/m,
         sum(1 for x in ok if x['pa'] >= 0.95),
         sum(1 for x in ok if x['pb'] >= 0.95)))
