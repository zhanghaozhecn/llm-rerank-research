#!/usr/bin/env python3
"""ce_len_coef_20261129 补充分析：
① k=10 / k=6 基线；② 基线错误键结构（真值键→赢家键混淆）；③ 跨键错窗 margin；
④ 尺度-only 键（A6）与粗粒度键（A7）；⑤ 纯 CE 目标下的逐键最优系数（诊断）；
⑥ 已存 OOF 的精确 McNemar 与 95% CI。
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ce_len_lib as CL  # noqa: E402
import fit_len_coef as F  # noqa: E402


def exact_mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def ci95(b, c, n):
    d = (b - c) / n
    var = (b + c - (b - c) ** 2 / n) / n ** 2
    se = math.sqrt(max(var, 0.0))
    return d * 100, (d - 1.96 * se) * 100, (d + 1.96 * se) * 100


def keyname(b, c):
    return f"({b},{'4+' if c >= 4 else c})"


def main():
    d = CL.load()
    X = F.prep(d)
    n = len(X["widx"])
    tab0 = F.prod_tab()
    ar = np.arange(n)

    print("=" * 88)
    print("① 基线（生产权重 1.0/1.10/0.60，β=14）")
    for k in (10, 6):
        cols = np.argsort(-np.where(d["pad"], -1e9,
                                    F.BETA * d["du"] + np.log(d["uni"] + 1.0))
                          , axis=1, kind="stable")[:, :k]
        s1k = np.take_along_axis(np.where(d["pad"], -1e9,
                                          F.BETA * d["du"] + np.log(d["uni"] + 1.0)),
                                 cols, 1)
        cek = np.take_along_axis(np.where(d["ce"] >= -0.5, d["ce"], 0.0),
                                 cols[:, :, None], 1)
        badk = np.take_along_axis(
            ((d["ce"] < -0.5) & (np.arange(3)[None, None, :] < d["nb"][..., None]))
            .any(-1) | (d["nb"] == 0) | d["pad"], cols, 1)
        kb = np.take_along_axis(d["nb"], cols, 1)
        kc = np.take_along_axis(np.minimum(d["chars"], 4), cols, 1)
        kc = np.where(kb >= 3, np.maximum(kc, 3), kc)
        wt = tab0[kb, kc]
        s = np.where(badk, -1e9, -(cek * wt).sum(-1))
        ok2 = cols[ar, np.argmax(s1k + s, 1)] == d["widx"]
        okc = cols[ar, np.argmax(s, 1)] == d["widx"]
        ok1 = cols[:, 0] == d["widx"]
        print(f"  k={k:<2} 层2 {100*ok2.mean():.3f}%  纯CE {100*okc.mean():.3f}%  "
              f"层1 {100*ok1.mean():.3f}%")

    # ② 错误键结构（k=10）
    s_ce_all = F.ce_scores(X, tab0, ar)
    s2 = X["s1k"] + s_ce_all
    win_i = np.argmax(s2, 1)
    winner = X["cols"][ar, win_i]
    scope = X["truth_in_topk"]
    wrong = (winner != X["widx"]) & scope
    kb_w, kc_w = X["kb"][ar, win_i], X["kc"][ar, win_i]
    kb_t, kc_t = X["kb"][ar, X["truth_pos"]], X["kc"][ar, X["truth_pos"]]
    same = (kb_w == kb_t) & (kc_w == kc_t)
    print("\n② 基线错误结构（k=10）")
    print(f"  错窗 {int(wrong.sum())} / {int(scope.sum())}；同键内 "
          f"{int((wrong & same).sum())}（{100*(wrong & same).sum()/wrong.sum():.1f}%），"
          f"跨键 {int((wrong & ~same).sum())}（{100*(wrong & ~same).sum()/wrong.sum():.1f}%）")
    cm = Counter((keyname(b, c), keyname(b2, c2))
                 for b, c, b2, c2 in zip(kb_t[wrong], kc_t[wrong],
                                         kb_w[wrong], kc_w[wrong]))
    print("  真值键 → 赢家键（top10）:")
    for (a, b), v in cm.most_common(10):
        tag = "同键" if a == b else "跨键"
        print(f"    {a:>7} → {b:<7} {v:>5}  {tag}")

    # ③ 跨键错窗的 margin（层2 分差：赢家 − 真值）
    s2t = s2[ar, X["truth_pos"]]
    marg = s2[ar, win_i] - s2t
    cross = wrong & ~same
    print(f"\n③ 跨键错窗 margin（赢家−真值）: 中位 {np.median(marg[cross]):.2f}  "
          f"p25 {np.percentile(marg[cross], 25):.2f}  "
          f"p75 {np.percentile(marg[cross], 75):.2f}；"
          f"<1.0 的 {int((marg[cross] < 1.0).sum())} 窗")

    # ④ A6 尺度-only / A7 粗粒度键 / A9 仅字数键（OOF）
    okb, _ = F.oof(X, "base", sorted(set(X["ui"].tolist())))
    print(f"\n④ 补充臂（OOF，基线 {100*okb.mean():.3f}%）")
    free_scale = {k: ("t",) for k in F.FREE}
    ok6, _ = F.fit_oof(X, [(1, 2), (1, 3), (1, 4), (2, 2), (2, 3), (2, 4),
                           (3, 3), (3, 4)], free=free_scale, passes=2)
    report_arm("A6 尺度-only 键", ok6, okb, X)
    Xc = F.prep(d, kc_coarse=True)
    ok7, _ = F.fit_oof(Xc, [(1, 2), (1, 3), (2, 2), (2, 3), (3, 3)], passes=2)
    report_arm("A7 粗粒度键 (2/3+)", ok7, okb, X)
    # A9 仅字数键：忽略 ntok（b=0 行 = 通用三权重），键 = 字数
    Xk = F.prep(d, kc_only=True)
    free_kc = {(0, c): ("t", "r2", "r3") for c in (2, 3, 4)}
    ok9, _ = F.fit_oof(Xk, list(free_kc), free=free_kc, passes=2)
    report_arm("A9 仅字数键", ok9, okb, X)

    # ⑤ CE 项的量级（生产权重）按键 —— 取真值槽位（不能整行 mean，含 pad −1e9）
    print("\n⑤ 生产 CE 项（负分）按真值键的均值 / 中位")
    s_ce_t = s_ce_all[ar, X["truth_pos"]]
    tk = [(keyname(b, c)) for b, c in zip(kb_t, kc_t)]
    for k in ["(1,2)", "(2,2)", "(2,3)", "(3,3)", "(3,4+)", "(2,4+)"]:
        m = np.array([x == k for x in tk])
        if m.sum() < 50:
            continue
        print(f"  {k:>7} n={int(m.sum()):>6}  CE项均值 {s_ce_t[m].mean():>7.2f} "
              f"中位 {np.median(s_ce_t[m]):>7.2f}")

    # ⑥ 单键 in-sample 最优（只动该键，量的是各键的可修空间）
    print("\n⑥ 单键 in-sample 最优增益（只调该键参数，其余生产值）")
    for key in [(1, 3), (1, 4), (2, 2), (2, 3), (2, 4), (3, 3), (3, 4)]:
        P, _ = F.fit(X, ar, [key], passes=2)
        okk = F.predict(X, F.build_tab(P), ar)
        b = int((~okb & okk).sum())
        c = int((okb & ~okk).sum())
        print(f"  {keyname(*key):>7}: 全样本首选率 {100*okk.mean():.3f}% "
              f"(Δ {100*(okk.mean()-okb.mean()):+.3f}pp, +{b}/-{c}) "
              f"t={P[key]['t']:.1f} r2={P[key]['r2']:.1f} r3={P[key]['r3']:.1f}")

    # ⑦ 纯 CE 目标下的逐键最优（in-sample，诊断最优 CE 序）
    print("\n⑦ 纯 CE 目标逐键最优（in-sample；诊断 CE 序本身）")
    s_ce = F.ce_scores(X, tab0, ar)
    okc0 = X["cols"][ar, np.argmax(s_ce, 1)] == X["widx"]
    P, _ = F.fit(X, ar, list(F.FREE), free=None, objective="pure_ce")
    tab = F.build_tab(P)
    s = F.ce_scores(X, tab, ar)
    okc1 = X["cols"][ar, np.argmax(s, 1)] == X["widx"]
    b = int((~okc0 & okc1).sum())
    c = int((okc0 & ~okc1).sum())
    print(f"  纯CE 首选率 {100*okc0.mean():.3f}% → {100*okc1.mean():.3f}%"
          f"（in-sample；+{b}/-{c}）")
    for (bb, cc) in sorted(P):
        print(f"    {keyname(bb, cc)}: t={P[(bb, cc)]['t']:.2f} "
              f"r2={P[(bb, cc)]['r2']:.2f} r3={P[(bb, cc)]['r3']:.2f}")

    # ⑧ 各键尺度 t 的敏感曲线（in-sample，r2/r3 = 生产值）——可识别性
    print("\n⑧ 单键尺度 t 的 in-sample 首选率曲线（r2/r3 固定生产值）")
    for key in [(1, 3), (1, 4), (2, 2), (2, 3), (2, 4), (3, 3), (3, 4)]:
        vals = []
        for v in F.T_GRID:
            P = F.init_P()
            P[key]["t"] = float(v)
            vals.append(100 * F.acc(X, F.build_tab(P), ar))
        rng = max(vals) - min(vals)
        i = int(np.argmax(vals))
        print(f"  {keyname(*key):>7}: 峰值 t={F.T_GRID[i]:.1f} {vals[i]:.3f}%  "
              f"t=1.0 {vals[list(F.T_GRID).index(1.0) if 1.0 in F.T_GRID else 0]:.3f}%  "
              f"全网格极差 {rng:.3f}pp")

    # ⑨ 已存 OOF 的精确检验与 CI
    p = Path(__file__).resolve().parent / "oof_flags.json"
    if p.exists():
        flags = json.load(open(p, encoding="utf-8"))
        base = np.array(flags["base"], dtype=bool)
        print("\n⑥ 各臂精确 McNemar（双侧二项）与 95% CI")
        for k in flags:
            if k == "base":
                continue
            ok = np.array(flags[k], dtype=bool)
            b = int((~base & ok).sum())
            c = int((base & ~ok).sum())
            dd, lo, hi = ci95(b, c, len(base))
            print(f"  {k:<3} Δ {dd:+.3f}pp  95%CI [{lo:+.3f}, {hi:+.3f}]pp  "
                  f"b/c={b}/{c}  p_exact={exact_mcnemar(b, c):.4f}")


def report_arm(name, ok, okb, X):
    b = int((~okb & ok).sum())
    c = int((okb & ~ok).sum())
    dd, lo, hi = ci95(b, c, len(ok))
    ds = [100 * (ok[X["ui"] == u].mean() - okb[X["ui"] == u].mean())
          for u in sorted(set(X["ui"].tolist()))]
    print(f"  {name}: {100*ok.mean():.3f}%  Δ {dd:+.3f}pp CI[{lo:+.3f},{hi:+.3f}] "
          f"b/c={b}/{c} p={exact_mcnemar(b,c):.3f} 逐用户 正{sum(1 for x in ds if x>0)}"
          f"/负{sum(1 for x in ds if x<0)}")


if __name__ == "__main__":
    main()
