# 前缀确认门 τ ↔（触发率, 精度）性价比散点图（MNN 换代的混合域 26k 行 OOF）。
# 数据 = mix_oof.npy / mix_y.npy（2 折 OOF，luna 4,816 + big 21,255 窗）。
# 输出 = tau_tradeoff.png + tau_tradeoff.csv（scratch 内，不动生产）。
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

HERE = Path(__file__).parent
rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

TAU_PROD = 0.922
TAU_OLD = 0.984472        # 2026-11-27 64 池 span 域重训值（历史）
TAU_99 = 0.9555           # 严格 99% 操作点（README 记 0.954–0.956）

oof = np.load(HERE / 'mix_oof.npy')
y = np.load(HERE / 'mix_y.npy')
fire = np.load(HERE / 'mix_fire.npy')
n = len(oof)
assert len(y) == n and len(fire) == n

tags = []
with open(HERE / 'prefix_class_rows_budget64_mnn.jsonl', encoding='utf-8') as f:
    for line in f:
        tags.append('luna' if '"luna"' in line else 'big')
tags = np.array(tags)
assert len(tags) == n, (len(tags), n)


def curve(taus):
    out = []
    for t in taus:
        sel = oof >= t
        k = int(sel.sum())
        if k == 0:
            continue
        out.append(dict(tau=float(t), k=k, vol=100.0 * k / n,
                        prec=100.0 * y[sel].mean(),
                        effect=100.0 * k / n * y[sel].mean()))
    return out


# 沿 τ 扫（只扫有决策意义的 [0.85, 0.9995]，低 τ 端精度崩、不是候选操作点）
lo, hi = 0.85, 0.9995
taus = np.unique(np.quantile(oof[(oof >= lo) & (oof <= hi)],
                             np.linspace(0.0, 1.0, 700)))
taus = np.append(taus, [TAU_PROD, TAU_OLD, TAU_99])
pts = curve(sorted(taus))
P = {k: np.array([p[k] for p in pts]) for k in ('tau', 'k', 'vol', 'prec',
                                                'effect')}


def at(t):
    sel = oof >= t
    return int(sel.sum()), 100.0 * sel.mean(), 100.0 * y[sel].mean()


def net1(t, lam):
    k, vol, prec = at(t)
    return vol * ((1 + lam) * prec / 100.0 - lam)


# 生产协议 90% 结构触发量
order = np.argsort(-oof)
k90, need = 0, 0.90 * fire.sum()
for i in order:
    if fire[i]:
        k90 += 1
        if k90 >= need:
            break
t90 = float(oof[i])

OPS = [
    ('现役 τ=0.922', TAU_PROD, '#d62728', 'o'),
    ('98.5% 操作点 τ=0.903', 0.903, '#ff7f0e', 'P'),
    ('99% 最大量 τ=0.9555', TAU_99, '#1f77b4', 's'),
    (f'90% 量 τ={t90:.4f}', t90, '#2ca02c', '^'),
    ('历史 τ=0.9845', TAU_OLD, '#7f7f7f', 'D'),
]

fig = plt.figure(figsize=(16.6, 9.8), dpi=110)
gs = fig.add_gridspec(2, 2, height_ratios=[3, 2], hspace=0.26, wspace=0.17)

# ── 上左：精度 × 触发率 ───────────────────────────────────────────────
ax = fig.add_subplot(gs[0, 0])
sm = ax.scatter(P['vol'], P['prec'], c=P['tau'], cmap='viridis', s=12,
                alpha=0.85, edgecolors='none', label='τ 扫描点')
# 等总效果曲线 v·p = const（常数取 78–88%，与扫描域同量级）
vv = np.linspace(50, 200, 800)
for c in (78, 80, 82, 84, 86, 88):
    ax.plot(vv, 100.0 * c / vv, ls='--', lw=0.8, color='#999999', alpha=0.5)
handles = []
for name, t, color, mk in OPS:
    k, vol, prec = at(t)
    h, = ax.plot(vol, prec, mk, ms=9, mfc='none', mew=2, color=color,
                 label=f'{name}：{vol:.1f}% / {prec:.2f}%')
    handles.append(h)
ax.set_xlabel('触发率（确认窗 / 门评估窗，%）')
ax.set_ylabel('确认精度（%）')
ax.set_title('τ 扫描：触发率 × 精度（灰虚线 = 等总效果 触发率×精度）',
             fontsize=11)
ax.grid(alpha=0.25)
ax.set_xlim(10, 92)
ax.set_ylim(97.9, 100.05)
ax.legend(handles=handles, fontsize=8, loc='lower right')
cb = fig.colorbar(sm, ax=ax, pad=0.01)
cb.set_label('τ')

# ── 上右：总效果 / 净收益 ─────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(P['vol'], P['effect'], lw=2.2, color='#1f77b4',
         label='总效果 = 触发率 × 精度')
for lam, st, c in ((1, ':', '#ff7f0e'), (3, '-.', '#2ca02c'),
                   (10, '--', '#9467bd')):
    ax2.plot(P['vol'], [net1(t, lam) for t in P['tau']], lw=1.4, ls=st,
             color=c, label=f'净收益 λ={lam}')
mk_handles = []
for name, t, color, mk in OPS[:2]:
    k, vol, prec = at(t)
    h, = ax2.plot(vol, vol * prec / 100.0, mk, ms=9, mfc='none', mew=2,
                  color=color, label=f'{name.split(" ")[0]} 总效果')
    mk_handles.append(h)
ax2.set_xlabel('触发率（%）')
ax2.set_ylabel('%')
ax2.set_title('总效果与净收益：λ≤3 时最优仍在最低 τ；λ=10 峰才移到 ~0.90',
              fontsize=11)
ax2.grid(alpha=0.25)
ax2.set_xlim(10, 92)
ax2.set_ylim(60, 92)
ax2.legend(fontsize=7.5, loc='lower right', ncol=1)

# ── 下左：高精度区放大（97.9–100%） ──────────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
ax3.scatter(P['vol'], P['prec'], c=P['tau'], cmap='viridis', s=16,
            alpha=0.9, edgecolors='none')
h3 = []
for name, t, color, mk in OPS:
    k, vol, prec = at(t)
    h, = ax3.plot(vol, prec, mk, ms=9, mfc='none', mew=2, color=color,
                  label=f'{name}：{prec:.3f}%')
    h3.append(h)
ax3.set_xlabel('触发率（%）')
ax3.set_ylabel('确认精度（%）')
ax3.set_title('放大：97.9%–100% 精度区（每 0.1pp 精度的代价）', fontsize=11)
ax3.grid(alpha=0.25)
ax3.set_xlim(10, 92)
ax3.legend(handles=h3, fontsize=8, loc='lower left')

# ── 下右：分段（单字 / 多字 lead、luna / big） ───────────────────────
ax4 = fig.add_subplot(gs[1, 1])
lead_single = np.zeros(n, dtype=bool)
with open(HERE / 'prefix_class_rows_budget64_mnn.jsonl', encoding='utf-8') as f:
    import json
    for i, line in enumerate(f):
        lead_single[i] = json.loads(line)['f']['lead_single'] > 0

grid = [0.90, 0.922, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995]
series = {'luna': tags == 'luna', 'big': tags == 'big',
          'lead 单字': lead_single, 'lead 多字': ~lead_single}
for nm, mask in series.items():
    vs, ps = [], []
    for t in grid:
        sel = mask & (oof >= t)
        if sel.sum() < 20:
            continue
        vs.append(100.0 * sel.sum() / mask.sum())
        ps.append(100.0 * y[sel].mean())
    ax4.plot(vs, ps, 'o-', ms=4, lw=1.3, label=nm)
ax4.set_xlabel('段内触发率（确认 / 该段行，%）')
ax4.set_ylabel('段内精度（%）')
ax4.set_title('分段性价比（τ = 0.90…0.995，左→右 τ 递增）', fontsize=11)
ax4.grid(alpha=0.25)
ax4.legend(fontsize=8, ncol=2)

fig.suptitle(f'前缀自动确认门 τ 扫描 · MNN 混合域 {n} 窗'
             f'（结构触发 {100.0*fire.mean():.2f}%）· 2 折 OOF', fontsize=13)
fig.savefig(HERE / 'tau_tradeoff.png', bbox_inches='tight')
plt.close(fig)

with open(HERE / 'tau_tradeoff.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['tau', 'n_confirm', 'trigger_pct', 'precision_pct',
                'effect_pct'])
    for p in pts:
        w.writerow([f"{p['tau']:.9f}", p['k'], f"{p['vol']:.5f}",
                    f"{p['prec']:.5f}", f"{p['effect']:.5f}"])

print(f'rows={n}  luna={int((tags=="luna").sum())}  big={int((tags=="big").sum())}')
print(f'{"τ":>8} {"确认":>7} {"触发率%":>9} {"精度%":>9} {"总效果%":>9}'
      f' {"净收益λ=1":>10}')
for t in [0.85, 0.90, 0.903, 0.922, 0.94, 0.9555, 0.97, 0.98, 0.99, 0.995]:
    k, vol, prec = at(t)
    print(f'{t:>8.4f} {k:>7d} {vol:>9.3f} {prec:>9.3f} '
          f'{vol*prec/100:>9.3f} {vol*(2*prec/100-1):>10.3f}')

k922, v922, p922 = at(TAU_PROD)
k955, v955, p955 = at(TAU_99)
print('\n[λ 敏感] 现役 τ=0.922 vs 严格 99% 操作点：')
print(f'  0.922 : 触发 {v922:.2f}% 精度 {p922:.3f}% → 错确认 '
      f'{v922*(1-p922/100):.3f}%')
print(f'  0.9555: 触发 {v955:.2f}% 精度 {p955:.3f}% → 错确认 '
      f'{v955*(1-p955/100):.3f}%')
dw = v922 * (1 - p922 / 100) - v955 * (1 - p955 / 100)
print(f'  收紧换来错确认 -{dw:.3f}pp，代价是确认量 -{v922-v955:.2f}pp')
num = v922 * p922 / 100.0 - v955 * p955 / 100.0
den = dw
print(f'  → 错确认代价需 ≥ {num/den:.1f}× 单次确认价值，收紧才回本')

# 反向问题：放宽 τ（0.922 → 0.85）值不值
k85, v85, p85 = at(0.85)
dcorr = v85 * p85 / 100.0 - v922 * p922 / 100.0
dwrong = v85 * (1 - p85 / 100) - v922 * (1 - p922 / 100)
print(f'  放宽到 τ=0.85：多确认 {v85-v922:.2f}pp / 多错确认 {dwrong:.3f}pp'
      f' → 错罚 ≥ {dcorr/dwrong:.1f}× 时 0.922 更优')

best = max(pts, key=lambda p: p['effect'])
print(f'\n总效果峰（τ≥0.85 扫描域）τ={best["tau"]:.4f}  触发 '
      f'{best["vol"]:.2f}%  精度 {best["prec"]:.3f}%  总效果 '
      f'{best["effect"]:.3f}%')
print('saved', HERE / 'tau_tradeoff.png')
