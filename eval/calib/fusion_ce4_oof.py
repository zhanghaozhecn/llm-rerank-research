#!/usr/bin/env python3
"""β/γ/τ 的 OOF 复核（2026-12-03，CE1-4 形状固定）。

动机：`fusion_ce4.py` 的 β/γ/τ refine 是样本内最优点（τ600/b_dec10/b_cum1.5），
未做 OOF，不能直接部署。本脚本在 pdsp big_60k 上做双半 OOF：
  · CE 形状固定为生产值 (w2,w3,w4,wt)=(1.10,0.60,0.45,0.20)；
  · 按窗口奇偶分两半；在半 A 上网格搜 (τ,b_dec,b_cum)，在半 B 上评估；
    交换再做一次，取两半平均（以及合并的 OOF 预测误差）；
  · 同时报告生产现役 (τ300,14,1.0) 的同口径误差与样本内最优点的 OOF 误差。

用法: python eval/calib/fusion_ce4_oof.py [--ce4 PATH]
输出: eval/fusion_ce4_oof_report.txt
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "lib"))
import corpus_std  # noqa: E402
import fusion_joint as FJ  # noqa: E402
from fusion_ce4 import load_ce4, shape4  # noqa: E402

EVAL = corpus_std.EVAL
W2, W3, W4, WT = 1.10, 0.60, 0.45, 0.20
TAUS = (150, 200, 300, 400, 600)
BDS = (10, 12, 14, 16, 18)
BCS = (0.75, 1.0, 1.25, 1.5)


def slice_data(d, c4, lp1, du, idx):
    out = {k: (v[idx] if isinstance(v, np.ndarray) and v.shape[:1] == (d["n"],)
                else v) for k, v in d.items()}
    return out, c4[idx], lp1[idx], du[idx]


def err(d, c4, lp1, du, w2, w3, w4, wt, bd, bc, k=5):
    L = shape4(d["c1"], d["c2"], d["c3"], c4, d["nt"], w2, w3, w4, wt)
    e, _ = FJ.fused_err(d, L, du, lp1, 1.0, bd, bc, k)
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ce4", default=os.path.join(
        tempfile.gettempdir(), "ce4_pdsp.tsv"))
    a = ap.parse_args()
    if not Path(a.ce4).exists():
        sys.exit(f"CE4 file not found: {a.ce4} (use --ce4 PATH)")
    d = FJ.load_matrices("big_60k", 30000, "ce_chime12l_q4km")
    d["chain"] = "big_60k"
    n = d["n"]
    ce4 = load_ce4(a.ce4)
    c4 = np.full((n, 10), -9.0)
    for r, i in enumerate(d["keep"]):
        rec = ce4.get(d["anch"][i]["sid"])
        if not rec:
            continue
        for j, w in enumerate(d["anch"][i]["win"]):
            if w in rec:
                c, nt = rec[w]
                d["c1"][r, j], d["c2"][r, j], d["c3"][r, j] = c[0], c[1], c[2]
                c4[r, j] = c[3]
                d["nt"][r, j] = nt
    import summary_4x4 as S
    m = S.cohort_matrices("big_60k", {30000}, ce_dir="ce_chime12l_q4km")[30000]
    lp1 = m["lp1"]
    del m
    du_by_tau = {t: FJ.eff_by_tau(d, t) for t in TAUS}

    half = np.zeros(n, dtype=bool)
    half[::2] = True
    report = []
    picks = []
    for train_half in (True, False):
        tr = np.where(half == train_half)[0]
        te = np.where(half != train_half)[0]
        dtr, c4tr, lp1tr, _ = slice_data(d, c4, lp1, du_by_tau[TAUS[0]], tr)
        best = (9.0, None)
        for t in TAUS:
            _, _, _, dutr = slice_data(d, c4, lp1, du_by_tau[t], tr)
            for bd in BDS:
                for bc in BCS:
                    e = err(dtr, c4tr, lp1tr, dutr, W2, W3, W4, WT, bd, bc)
                    if e < best[0]:
                        best = (e, (t, bd, bc))
        t, bd, bc = best[1]
        dte, c4te, lp1te, dute = slice_data(d, c4, lp1, du_by_tau[t], te)
        e_te = err(dte, c4te, lp1te, dute, W2, W3, W4, WT, bd, bc)
        # 生产现役同口径
        _, _, _, du0 = slice_data(d, c4, lp1, du_by_tau[300], te)
        e0 = err(dte, c4te, lp1te, du0, W2, W3, W4, WT, 14, 1.0)
        # 样本内最优点
        _, _, _, du_is = slice_data(d, c4, lp1, du_by_tau[600], te)
        e_is = err(dte, c4te, lp1te, du_is, W2, W3, W4, WT, 10, 1.5)
        report.append((best[1], e_te, e0, e_is, best[0]))
        picks.append((dte, dute, c4te, lp1te, bd, bc))
        print(f"train={('A' if train_half else 'B')} pick={best[1]} "
              f"train_err={100*best[0]:.3f}% test_err={100*e_te:.3f}% "
              f"prod={100*e0:.3f}% in_sample_best={100*e_is:.3f}%",
              flush=True)

    oof_parts = []
    for dte, dute, c4te, lp1te, bd, bc in picks:
        L = shape4(dte["c1"], dte["c2"], dte["c3"], c4te, dte["nt"],
                   W2, W3, W4, WT)
        L = np.where(dte["pad"], -1e9, L)
        s1 = np.where(dte["pad"], -1e9, bd * dute + bc * lp1te)
        order = np.argsort(-s1, axis=1, kind="stable")[:, :5]
        s2 = np.take_along_axis(s1, order, axis=1) + \
            np.take_along_axis(L, order, axis=1)
        win = order[np.arange(len(s2)), s2.argmax(1)]
        oof_parts.append((win != dte["widx"]))
    oof = np.concatenate(oof_parts)
    print(f"OOF (both halves, picked params) wrong={100*oof.mean():.3f}% "
          f"n={len(oof)}")

    out = EVAL / "fusion_ce4_oof_report.txt"
    lines = [f"shape=({W2},{W3},{W4},{WT})"]
    for (pick, e_te, e0, e_is, tr_e), tag in zip(report, ("A", "B")):
        lines.append(f"train={tag} pick={pick} train={100*tr_e:.3f}% "
                     f"test={100*e_te:.3f}% prod={100*e0:.3f}% "
                     f"is_best={100*e_is:.3f}%")
    lines.append(f"OOF wrong={100*oof.mean():.3f}%")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("report:", out)


if __name__ == "__main__":
    main()
