# MNN 换代的收尾标定（luna 64 池 CE 补完后跑）：
#   ① luna cohort64 用 MNN CE 重建（写 scratch，不动 0.6B 的）
#   ② luna + big 两域 53 特征行（= 复现 25,152 行训练口径，全 MNN CE）
#   ③ 混合域 τ：现役 0.922 / 99% 最大量 / 生产 90% 量；并 dump oof/y
#   ④ 漏斗总表（big 子集，--decomp）
# 前置：eval/luna_mixed/ce_mnn_q8_0 已覆盖 64 池（luna_ce_input_mnn64.jsonl 跑完）。
import json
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
    LUNA_CE = L.OUT / 'ce' / 'results.jsonl'
    BIG_CE = L.OUT / 'ce64' / 'results.jsonl'
else:
    LUNA_CE = L.OUT / 'ce_mnn_q8_0' / 'results.jsonl'
    BIG_CE = L.EVAL / 'ce_mnn_q8_0' / 'results.jsonl'
L.CE_RESULTS = LUNA_CE
L.CE_RESULTS_EXT = BIG_CE
L.COHORT_EXT = HERE / f'cohort64_luna_{TAG}.jsonl'      # ① 输出（scratch）

import luna_mixed_pool64 as P  # noqa: E402
import build_prefix_big as B  # noqa: E402
import prefix_gate_pool64 as PG  # noqa: E402
import prefix_confirm_model as M  # noqa: E402
import export_prefix_gate as E  # noqa: E402

B.COHORT64_2 = HERE / f'cohort64_big_{TAG}.jsonl'
PG.ROWS64 = HERE / f'prefix_class_rows_budget64_{TAG}.jsonl'
PG.SOURCES = [(L.COHORT_EXT, L.OUT / 'sentences.jsonl', 'luna'),
              (B.COHORT64_2, B.SENTS2, 'big')]
TAU_PROD = 0.922


def main():
    for p, nm in ((LUNA_CE, 'luna CE'), (BIG_CE, 'big CE')):
        if not p.exists():
            raise SystemExit(f'缺 {nm}: {p}')

    if not L.COHORT_EXT.exists():
        print('[①] luna cohort64（MNN CE）…', flush=True)
        sys.argv = ['luna_mixed_pool64.py', 'assemble']
        P.main()
    else:
        print(f'[①] 复用 {L.COHORT_EXT}', flush=True)

    if not B.COHORT64_2.exists():
        print('[①] big cohort64（assemble64）…', flush=True)
        sys.argv = ['build_prefix_big.py', 'assemble64']
        B.main()
    else:
        print(f'[①] 复用 {B.COHORT64_2}', flush=True)

    print('[②] luna + big 53 特征行 …', flush=True)
    rows = PG.build()
    print(f'[②] {len(rows)} 行 → {PG.ROWS64}', flush=True)

    y = np.array([1 if r['ok'] else 0 for r in rows])
    fire = np.array([1 if r['fire'] else 0 for r in rows])
    tag = np.array([r['tag'] for r in rows])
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
    print(f'[③] 混合域 {len(rows)} 行（luna {int((tag=="luna").sum())} / '
          f'big {int((tag=="big").sum())}）；结构精度 {100*y.mean():.2f}%；'
          f'AUC {roc_auc_score(y, oof):.4f}', flush=True)

    def stat(name, tau):
        sel = oof >= tau
        prec = y[sel].mean() if sel.any() else float('nan')
        print(f'  {name:<28} τ={tau:.4f}  确认 {int(sel.sum()):>6}'
              f'（{100*sel.mean():5.2f}%）  精度 {100*prec:6.3f}%', flush=True)

    stat('现役 τ=0.922', TAU_PROD)
    order = np.argsort(-oof)
    prec_cum = np.cumsum(y[order]) / np.arange(1, len(order) + 1)
    ok = np.where(prec_cum >= 0.99)[0]
    tau99 = float(oof[order][int(ok.max())]) if len(ok) else float('nan')
    stat('τ@99% 精度(max vol)', tau99)
    t90, n90 = PG.tau_at(oof, fire, 0.90)
    stat(f'τ(90%量, n={n90})', t90)
    print(f'  → τ_99 = {tau99:.9f} / τ_90 = {t90:.9f}', flush=True)

    np.save(HERE / f'mix_oof_{TAG}.npy', oof)
    np.save(HERE / f'mix_y_{TAG}.npy', y)
    np.save(HERE / f'mix_fire_{TAG}.npy', fire)
    print(f'[③] oof/y 已存 {HERE}/mix_*_{TAG}.npy（可任意扫操作点）', flush=True)

    if TAG != 'mnn':
        print('[④] 漏斗只跑 MNN 臂（见 run_funnel_mnn.py）', flush=True)
        return

    # ④ 漏斗（big 子集）
    try:
        import prefix_confirm_funnel as F
        F.COHORT = B.COHORT64_2
        F.DATA = PG.ROWS64
        sys.argv = ['prefix_confirm_funnel.py', '--data', str(PG.ROWS64),
                    '--tau', f'{TAU_PROD}', '--decomp']
        print('[④] 漏斗 …', flush=True)
        F.main()
    except Exception as ex:  # 漏斗失败不影响前三步
        print(f'[④] 漏斗跳过：{type(ex).__name__}: {ex}', flush=True)


main()
