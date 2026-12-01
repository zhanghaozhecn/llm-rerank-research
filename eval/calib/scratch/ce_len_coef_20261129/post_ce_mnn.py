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
# 2026-11-30 用户定案：big 单域标定（luna 域 = 本机真实用户句，本机语料已混入
# 大量打字测试句，不再用于标定/测试）。
BIG_ONLY = TAG in ('mnnwx', 'mnnwxb')
if TAG == '06b':
    LUNA_CE = L.OUT / 'ce' / 'results.jsonl'
    BIG_CE = L.OUT / 'ce64' / 'results.jsonl'
elif BIG_ONLY:
    # 万象池 big 单域：CE 追加写同一 MNN 缓存目录（sid 内容键控，重叠行自动复用）
    LUNA_CE = L.EVAL / 'ce_mnn_q8_0' / 'results.jsonl'
    BIG_CE = L.EVAL / 'ce_mnn_q8_0' / 'results.jsonl'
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
if BIG_ONLY:
    PG.SOURCES = [(B.COHORT64_2, B.SENTS2, 'big')]
else:
    PG.SOURCES = [(L.COHORT_EXT, L.OUT / 'sentences.jsonl', 'luna'),
                  (B.COHORT64_2, B.SENTS2, 'big')]
TAU_PROD = 0.922


def main():
    ce_checks = ((BIG_CE, 'big CE'),) if BIG_ONLY else (
        (LUNA_CE, 'luna CE'), (BIG_CE, 'big CE'))
    for p, nm in ce_checks:
        if not p.exists():
            raise SystemExit(f'缺 {nm}: {p}')

    if not BIG_ONLY:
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

    print('[②] big 53 特征行 …' if BIG_ONLY else '[②] luna + big 53 特征行 …',
          flush=True)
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
    domain = 'big 单域' if BIG_ONLY else '混合域'
    print(f'[③] {domain} {len(rows)} 行（luna {int((tag=="luna").sum())} / '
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
    # 2026-11-30 生产口径：98.5% 精度最大量操作点（big 单域重定）
    ok985 = np.where(prec_cum >= 0.985)[0]
    tau985 = float(oof[order][int(ok985.max())]) if len(ok985) else float('nan')
    stat('τ@98.5% 精度(max vol)', tau985)
    t90, n90 = PG.tau_at(oof, fire, 0.90)
    stat(f'τ(90%量, n={n90})', t90)
    print(f'  → τ_99 = {tau99:.9f} / τ_98.5 = {tau985:.9f} / '
          f'τ_90 = {t90:.9f}', flush=True)

    np.save(HERE / f'mix_oof_{TAG}.npy', oof)
    np.save(HERE / f'mix_y_{TAG}.npy', y)
    np.save(HERE / f'mix_fire_{TAG}.npy', fire)
    print(f'[③] oof/y 已存 {HERE}/mix_*_{TAG}.npy（可任意扫操作点）', flush=True)

    if TAG not in ('mnn', 'mnnwx', 'mnnwxb'):
        print('[④] 漏斗只跑 MNN 臂（见 run_funnel_mnn.py）', flush=True)
        return

    # ④ 漏斗（big 子集；big 单域 τ = 98.5% 操作点）
    tau_funnel = tau985 if BIG_ONLY else TAU_PROD
    try:
        import prefix_confirm_funnel as F
        F.COHORT = B.COHORT64_2
        F.DATA = PG.ROWS64
        funnel_args = ['prefix_confirm_funnel.py', '--data', str(PG.ROWS64),
                       '--tau', f'{tau_funnel}', '--decomp']
        if BIG_ONLY:
            # 2026-11-30 补 gen：cohort/行已按 gen_trim 重建，漏斗的 gen 也必须
            # 读 gen_trim，否则那 2,244 个组合仍会被判成 no_gen（下界）。
            funnel_args += ['--gen', str(B.GEN2.parent / 'gen_trim.tsv')]
        sys.argv = funnel_args
        print('[④] 漏斗 …', flush=True)
        F.main()
    except Exception as ex:  # 漏斗失败不影响前三步
        print(f'[④] 漏斗跳过：{type(ex).__name__}: {ex}', flush=True)


main()
