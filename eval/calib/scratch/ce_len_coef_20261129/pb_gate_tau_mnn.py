# prefix_big 侧（big 域）53 特征行 + τ 标定，全部用 MNN Q8_0 的 CE。
# 链路 = build_prefix_big assemble64（MNN CE）→ prefix_gate_pool64.build_source
#        → 2 折 OOF → τ（99.0% 精度操作点 / 生产 90% 量协议）。
# 前置：eval/ce_mnn_q8_0/results.jsonl 已跑完（pb_ce_mnn.log）。
import sys
from pathlib import Path

import numpy as np

ROOT = Path('D:/llm-rerank/llm-rerank-research')
sys.path.insert(0, str(ROOT / 'eval' / 'lib'))
sys.path.insert(0, str(ROOT / 'eval' / 'calib'))
import luna_mixed_lib as L  # noqa: E402

HERE = Path(__file__).parent
import os  # noqa: E402
TAG = os.environ.get('TAG', 'mnn')
if TAG == '06b':
    BIG_CE = L.OUT / 'ce64' / 'results.jsonl'
    LUNA_CE = L.OUT / 'ce' / 'results.jsonl'
else:
    BIG_CE = L.EVAL / 'ce_mnn_q8_0' / 'results.jsonl'
    LUNA_CE = L.OUT / 'ce_mnn_q8_0' / 'results.jsonl'
L.CE_RESULTS = BIG_CE
L.CE_RESULTS_EXT = LUNA_CE

import build_prefix_big as B  # noqa: E402

B.COHORT64_2 = HERE / f'cohort64_big_{TAG}.jsonl'

import prefix_gate_pool64 as PG  # noqa: E402
import prefix_confirm_model as M  # noqa: E402
import export_prefix_gate as E  # noqa: E402

TAU_PROD = 0.922


def main():
    if not BIG_CE.exists():
        raise SystemExit(f'缺 CE：{BIG_CE}（先跑 run_ce_cohort）')
    n = sum(1 for _ in open(BIG_CE, encoding='utf-8'))
    print(f'[ce] {BIG_CE.name}: {n} 行', flush=True)

    if not B.COHORT64_2.exists():
        print('[assemble64] 用 MNN CE 重建 big cohort64 …', flush=True)
        sys.argv = ['build_prefix_big.py', 'assemble64']
        B.main()
    else:
        print(f'[assemble64] 复用 {B.COHORT64_2}', flush=True)

    print('[rows] 建 big 域 53 特征行 …', flush=True)
    syls = {s['sid']: s['syls'] for s in L.jsonl_iter(B.SENTS2)}
    rows, miss = PG.build_source(B.COHORT64_2, syls, M.char_freq(),
                                 PG.load_syll(), 'big')
    rows = [r for r in rows if r['f']['ctx_len'] >= 4 and r['f']['p'] >= 0.5]
    y = np.array([1 if r['ok'] else 0 for r in rows])
    fire = np.array([1 if r['fire'] else 0 for r in rows])
    print(f'[rows] {len(rows)} 行（结构精度 {100*y.mean():.2f}%；'
          f'P≥0.95 触发 {int(fire.sum())}）', flush=True)

    X = np.array([[r['f'].get(c, r['g'].get(c, 0.0)) for c in E.DEP]
                  for r in rows], float)
    grp = np.array([M.half_of(r) for r in rows])
    import lightgbm as lgb
    oof = np.zeros(len(rows))
    for g in range(2):
        ite = grp == g
        clf = lgb.LGBMClassifier(**E.PARAMS).fit(X[~ite], y[~ite])
        oof[ite] = clf.predict_proba(X[ite])[:, 1]
    from sklearn.metrics import roc_auc_score
    print(f'[oof] AUC {roc_auc_score(y, oof):.4f}', flush=True)

    def stat(tag, tau):
        sel = oof >= tau
        prec = y[sel].mean() if sel.any() else float('nan')
        print(f'  {tag:<26} τ={tau:.4f}  确认 {int(sel.sum()):>6}'
              f'（{100*sel.mean():5.2f}%）  精度 {100*prec:6.3f}%', flush=True)
        return prec

    print(f'[{TAG}] τ 现役与重定：', flush=True)
    stat('现役 τ=0.922', TAU_PROD)
    # 99.0% 精度操作点 = **最大覆盖量** k，使 top-k 累计精度仍 ≥99%
    order = np.argsort(-oof)
    prec_cum = np.cumsum(y[order]) / np.arange(1, len(order) + 1)
    ok = np.where(prec_cum >= 0.99)[0]
    if len(ok):
        k99 = int(ok.max()) + 1          # 最后一个仍 ≥99% 的位置
        tau99 = float(oof[order][k99 - 1])
        stat(f'τ@99% 精度(max vol, k={k99})', tau99)
    else:
        print('  99% 精度不可达（样本不足）')
    # 生产协议：覆盖 90% 结构触发量
    firev = fire
    t90, n90 = PG.tau_at(oof, firev, 0.90)
    stat(f'τ(90%量, n={n90})', t90)
    print(f'  → τ_90 = {t90:.9f}；τ_99(max vol) = '
          f'{tau99 if len(ok) else float("nan"):.9f}')
    print(f'  现役 τ=0.922 下确认量 {int((oof >= TAU_PROD).sum())}，'
          f'目标 {n90}')

    # 分段（域内单/多字）
    print('[分段] @ τ=0.922：', flush=True)
    for nm, cond in (('lead 单字', lambda r: r['f']['lead_single'] > 0),
                     ('lead 多字', lambda r: r['f']['lead_single'] == 0)):
        idx = np.array([i for i, r in enumerate(rows) if cond(r)])
        sel = idx[oof[idx] >= TAU_PROD]
        if len(sel):
            print(f'  {nm}: 确认 {len(sel)} 精度 {100*y[sel].mean():.3f}%')


main()
