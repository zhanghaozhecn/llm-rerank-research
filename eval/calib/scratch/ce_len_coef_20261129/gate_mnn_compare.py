# 前缀确认门：换模型后「旧模型 + 旧 τ」的失准量化（luna 域）。
# 同一批窗，分别用 0.6B CE 与 MNN Q8_0 CE 生成 53 维特征行：
#   ⓪ 现役部署模型（rime-llm-rerank/user/prefix_gate_model.lua）直接打两套特征
#      → 这是线上真实风险（模型训练在 0.6B 特征上）
#   ① 同代代理：用 0.6B 特征 2 折 OOF 训练，再作用到 MNN 特征 → 漂移的干净度量
#   ② MNN 特征重训 → 新模型在新特征上的精度与 99.0% 精度操作点 τ
# 行按 wid 对齐（build_rows 的「fusion 序首选 = lead」过滤本身受 CE 影响，两侧行数不同）。
import sys
from pathlib import Path

import numpy as np

ROOT = Path('D:/llm-rerank/llm-rerank-research')
sys.path.insert(0, str(ROOT / 'eval' / 'lib'))
sys.path.insert(0, str(ROOT / 'eval' / 'calib'))
import luna_mixed_lib as L  # noqa: E402
import prefix_confirm_model as M  # noqa: E402
import prefix_class_gate as G  # noqa: E402
import export_prefix_gate as E  # noqa: E402

MNN_CE = L.OUT / 'ce_mnn_q8_0' / 'results.jsonl'
TAU_PROD = 0.922
OUT = Path('D:/probe-scratch/mnnck/gate_mnn_compare.txt')

NB = 300


def build_rows_with(ce_path):
    if ce_path is None:
        L.CE_RESULTS = L.OUT / 'ce' / 'results.jsonl'
        L.CE_RESULTS_EXT = L.OUT / 'ce64' / 'results.jsonl'
    else:
        L.CE_RESULTS = Path(ce_path)
        L.CE_RESULTS_EXT = Path(ce_path)
    rows = M.build_rows('luna', L.OUT, 'gen20.tsv', M.char_freq())
    return rows[0] if isinstance(rows, tuple) else rows


def mat(rows, cols):
    """f 优先、其次 g（rows 无 c 子字典；缺列 = 0.0）。"""
    return np.array([[r['f'].get(c, r['g'].get(c, 0.0)) for c in cols]
                     for r in rows], float)


def lua_score(feats, trees, row):
    """与 prefix_class_gate.lua_predict 同构，只把查表改成 f→g（无 c）。"""
    import math
    x = [float(row['f'].get(c, row['g'].get(c, 0.0))) for c in feats]
    s = 0.0
    for t in trees:
        f, th, lc, rc, val = t['f'], t['t'], t['l'], t['r'], t['v']
        node = 0
        while f[node] != 0:
            node = (lc[node] if x[f[node] - 1] <= th[node] else rc[node]) - 1
        s += val[node]
    return 1.0 / (1.0 + math.exp(-s))


def folds(rows):
    return np.array([M.half_of(r) for r in rows])


def oof_and_apply(X, y, grp, Xapply, folds=2):
    """2 折 OOF（训练折外的行），并把两折模型平均作用到 Xapply。"""
    import lightgbm as lgb
    oof = np.zeros(len(y))
    p_ap = np.zeros(len(Xapply))
    for g in range(folds):
        ite = grp == g
        clf = lgb.LGBMClassifier(**E.PARAMS).fit(X[~ite], y[~ite])
        oof[ite] = clf.predict_proba(X[ite])[:, 1]
        p_ap += clf.predict_proba(Xapply)[:, 1] / folds
    return oof, p_ap


def stat(name, p, y, tau):
    fire = p >= tau
    prec = y[fire].mean() if fire.any() else float('nan')
    return (f'  {name:<24} τ={tau:.3f}  开火 {int(fire.sum()):>4}/{len(y)} '
            f'({100*fire.mean():5.2f}%)  精度 {100*prec:6.3f}%'), fire


def tau_at(p, y, prec_target):
    order = np.argsort(-p)
    prec = np.cumsum(y[order]) / np.arange(1, len(order) + 1)
    ok = prec >= prec_target
    if not ok.any():
        return float('nan')
    i = int(np.argmax(ok))
    return float(p[order][i]), i + 1


def main():
    L_ = []

    def out(s):
        print(s, flush=True)
        L_.append(s)

    out('构建 0.6B 特征行 …')
    rows6 = build_rows_with(None)
    out(f'  0.6B 行 {len(rows6)}')
    out('构建 MNN 特征行 …')
    rowsM = build_rows_with(MNN_CE)
    out(f'  MNN 行 {len(rowsM)}')

    d6 = {r['wid']: r for r in rows6}
    dM = {r['wid']: r for r in rowsM}
    common = sorted(set(d6) & set(dM))
    only6 = sorted(set(d6) - set(dM))
    onlyM = sorted(set(dM) - set(d6))
    out(f'\n[行对齐] 交集 {len(common)}；仅 0.6B {len(only6)}；仅 MNN {len(onlyM)}')
    out('  （差异来源 = build_rows 的「lead 必须是融合序首位」过滤受 CE 影响）')
    ylab = sum(1 for w in common if d6[w]['ok'] != dM[w]['ok'])
    out(f'  交集内标签不一致 {ylab} 行（应为 0：ok 与模型无关）')

    r6 = [d6[w] for w in common]
    rM = [dM[w] for w in common]
    y = np.array([1 if r['ok'] else 0 for r in r6])
    out(f'\n[基准率] 交集内 ok 占比 {100*y.mean():.3f}%'
        f'（P≥0.95 结构触发 {sum(1 for r in r6 if r["fire"])} 行）')

    # ---- ⓪ 现役部署模型直接打分
    feats, tau_dep, trees = G.load_lua_model(G.LUA_MODEL)
    miss = [c for c in feats if c not in r6[0]['f'] and c not in r6[0]['g']]
    out(f'\n[⓪ 现役部署模型] {len(feats)} 特征 / τ={tau_dep:.9f}'
        f'；行内缺失特征 {len(miss)}：{miss[:6]}')
    p6d = np.array([lua_score(feats, trees, r) for r in r6])
    pMd = np.array([lua_score(feats, trees, r) for r in rM])
    s, f6d = stat('0.6B 特征', p6d, y, tau_dep)
    out(s)
    s, fMd = stat('MNN 特征（现役模型）', pMd, y, tau_dep)
    out(s)
    out(f'  p̂ 均值 0.6B {p6d.mean():.4f} / MNN {pMd.mean():.4f}'
        f'（Δ {pMd.mean()-p6d.mean():+.4f}）')
    flip = int((f6d != fMd).sum())
    new_off = int((f6d & ~fMd).sum())
    new_on = int((~f6d & fMd).sum())
    out(f'  决策翻转 {flip}/{len(y)}（{100*flip/len(y):.2f}%）：'
        f'关→关 {int((~f6d & ~fMd).sum())} / 开→关 {new_off} / 关→开 {new_on} / 开→开 {int((f6d & fMd).sum())}')
    if new_off:
        out(f'  开→关 里真值仍成立 {int((f6d & ~fMd)[y == 1].sum())} 行（漏确认）')
    if new_on:
        bad = int(((~f6d & fMd) & (y == 0)).sum())
        out(f'  关→开 里真值不成立 {bad} 行（错确认）← 线上风险')

    # ---- 特征漂移（CE 类特征均值）
    out('\n[特征漂移] 关键特征均值（0.6B → MNN）')
    for c in ('ce1', 'ce2', 'ce3', 'ce_w', 'ntok', 'ce1_gap', 'ss_ent',
              'win_ent', 'wm'):
        if c in r6[0]['f'] or c in r6[0]['g']:
            a = mat(r6, [c]).ravel()
            b = mat(rM, [c]).ravel()
            out(f'  {c:<8} {a.mean():9.4f} → {b.mean():9.4f} '
                f'（Δ {b.mean()-a.mean():+.4f}，相关 r={np.corrcoef(a, b)[0,1]:.3f}）')

    # ---- ① 同代代理（0.6B 训练 → 作用到 MNN）
    cols = E.DEP
    X6, XM = mat(r6, cols), mat(rM, cols)
    grp = folds(r6)
    oof6, p_from6 = oof_and_apply(X6, y, grp, XM)
    out('\n[① 用 0.6B 特征训练的门，作用到两种特征]（2 折 OOF / 折模型平均）')
    s, f6 = stat('0.6B 特征（OOF）', oof6, y, TAU_PROD)
    out(s)
    s, fMr = stat('MNN 特征（旧模型）', p_from6, y, TAU_PROD)
    out(s)
    flip2 = int((f6 != fMr).sum())
    out(f'  决策翻转 {flip2}/{len(y)}（{100*flip2/len(y):.2f}%）'
        f'：开→关 {int((f6 & ~fMr).sum())} / 关→开 {int((~f6 & fMr).sum())}')

    # ---- ② MNN 重训
    oofM, _ = oof_and_apply(XM, y, folds(rM), XM)
    out('\n[② MNN 特征重训]（2 折 OOF）')
    s, fM2 = stat('MNN 重训', oofM, y, TAU_PROD)
    out(s)
    from sklearn.metrics import roc_auc_score
    out(f'  AUC：0.6B 特征 {roc_auc_score(y, oof6):.4f} / '
        f'MNN 特征 {roc_auc_score(y, oofM):.4f}')
    for tgt in (0.990, 0.995):
        t, n = tau_at(oofM, y, tgt)
        s, f_ = stat(f'MNN 重训 + τ@{100*tgt:.1f}%', oofM, y, t)
        out(s)
        out(f'    （该点开火量 {n}，占 {100*n/len(y):.2f}%；'
            f'0.6B 同 τ 开火 {int((oof6 >= t).sum())}）')
    # 生产同款 τ 协议：覆盖「P≥0.95 结构触发量」的 90%
    firev = np.array([1 if r['fire'] else 0 for r in r6])
    target = int(round(0.90 * firev.sum()))
    o = np.argsort(-oofM)
    tau_prod_mnn = float(oofM[o][target - 1])
    tau_prod_6 = float(oof6[o][target - 1])
    s, f_ = stat('MNN 重训 + τ(90%量)', oofM, y, tau_prod_mnn)
    out(s)
    s, f_ = stat('0.6B 重训 + τ(90%量)', oof6, y, tau_prod_6)
    out(s)
    out(f'    （目标量 {target}；同协议 τ：0.6B 特征 {tau_prod_6:.4f} / '
        f'MNN 特征 {tau_prod_mnn:.4f}）')
    out(f'    （现役 τ=0.922：0.6B 重训开火 {int((oof6 >= TAU_PROD).sum())}'
        f'，MNN 重训开火 {int((oofM >= TAU_PROD).sum())}）')

    OUT.write_text('\n'.join(L_) + '\n', encoding='utf-8')
    print('\n报告:', OUT)


main()
