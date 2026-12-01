#!/usr/bin/env python3
"""前缀门新特征增量实验（2026-12-01，scratch，复现用）。

结论已固化进 `prefix_dyn_gate.py`：`FEATS_BASE`（59 维）+ `FEATS_NEW`（17 维）
= `FEATS_ALL`。本脚本只做**增量对照**：同一份 rows，把特征表切回基线跑一组
OOF，再切到全量跑一组，比 AUC 与 τ 操作点（研究库 README「新特征增量实验」
表的来源）。**不重复实现特征/词表**——rows 里已带 17 维，词表在 builder 的
`build` 阶段就算进去了；改 builder 后本脚本自动跟上。

用法（研究库根目录）：
    python -I eval/calib/scratch/dyn_feat_probe.py [--limit N]
"""
import argparse
import sys

import numpy as np

sys.path.insert(0, "eval/calib")
sys.path.insert(0, "eval/lib")
sys.stdout.reconfigure(encoding="utf-8")

import prefix_dyn_gate as G            # noqa: E402

TAUS = (0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98)


def tau_table(rows, score, name):
    nwin = len({r["wid"] for r in rows})
    print(f"  {name:<9} τ     确认窗  覆盖%   精度%   错   K=5净键")
    for tau in TAUS:
        ok, bad, conf, _ = G.decide(rows, score, tau)
        print(f"  {'':<9} {tau:5.2f} {conf:7d} {100*conf/max(nwin,1):6.1f} "
              f"{100*ok/max(ok+bad,1):7.2f} {bad:5d} {ok-5*bad:8d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from sklearn.metrics import roc_auc_score

    rows = G.load_rows()
    if a.limit:
        rows = rows[:a.limit]
    print(f"[load] 行 {len(rows)} 窗 {len({r['wid'] for r in rows})}")

    print(f"\n=== 基线 {len(G.FEATS_BASE)} 维 ===")
    G.FEATS_ALL[:] = G.FEATS_BASE
    oof0, y = G.oof_scores(rows)
    print(f"  AUC = {roc_auc_score(y, oof0):.4f}  正例 {int(y.sum())} "
          f"({100*y.mean():.2f}%)")
    tau_table(rows, oof0, "base")

    print(f"\n=== 全量 {len(G.FEATS_ALL)} 维 ===")
    G.FEATS_ALL[:] = G.FEATS_BASE + G.FEATS_NEW
    oof1, _ = G.oof_scores(rows)
    print(f"  AUC = {roc_auc_score(y, oof1):.4f}")
    tau_table(rows, oof1, "+new")

    import lightgbm as lgb
    X = np.array([G.feats_of(r) for r in rows], float)
    clf = lgb.LGBMClassifier(**G.PARAMS).fit(X, y)
    gain = clf.booster_.feature_importance("gain")
    names = list(G.FEATS_ALL)
    print("\n=== 增益 top12 ===")
    for k in np.argsort(-gain)[:12]:
        tag = " *NEW*" if names[k] in G.FEATS_NEW else ""
        print(f"  {names[k]:<18} {gain[k]:12.1f}{tag}")
    ng = sum(gain[names.index(n)] for n in G.FEATS_NEW)
    print(f"  新特征增益占比 {100*ng/max(gain.sum(), 1):.1f}%")

    print("\n=== τ=0.94 决策 ===")
    for tag, sc in (("base", oof0), ("+new", oof1)):
        ok, bad, conf, _ = G.decide(rows, sc, 0.94)
        print(f"  {tag:<5} 确认 {conf}  正确 {ok}  错 {bad} "
              f"精度 {100*ok/max(ok+bad,1):.2f}%")


if __name__ == "__main__":
    main()
