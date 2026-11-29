#!/usr/bin/env python3
"""按 (ntok, 字数) 键标定 CE123 系数的诚实交叉验证（2026-11-29）。

问题：生产融合对所有候选共用 (1.0, 1.10, 0.60)，CE 只算前 3 token。
若以 (token 数桶, 字数) 为键分别标定系数，首选率是否提高？

协议
- 数据 = cohort_big_60k（wiki 多字词域 60,000 窗）+ 0.6B ctx20 CE 缓存。
- 层1 = β·log1p(eff)+log(uni+1)（β=14），层1 取 top-10 窗；层2 = 层1 + CE 项；
  首选率 = 层2 argmax 命中真值占比（与 compare_models.evaluate 同口径）。
- 交叉验证 = 留一用户（`ui`=`ai`，20 组各 3,000 窗；严格避免同篇/同用户泄漏）。
  每次在 19 组上标定 → 留出组预测，拼成 60,000 窗 OOF 后与基线做配对 McNemar。
- 标定 = 直接优化训练折首选率（坐标下降 + 网格），平局时取离生产值最近者
  （向生产收缩，避免噪声漂移）。

键与参数
- ntok 桶 b = 1 / 2 / 3+（1-token 只有 ce1 可算）；字数桶 c = 2 / 3 / 4+
  （(b=3, c=2) 仅 21 候选，并入 (3,3)；训练折支持 <200 的键回退生产）。
- 权重形式 = t·(1, r2, r3)（t = 该键总尺度；(b=1,c=2) 锚定 t=1）。
  归一化臂 = (1,r2,r3)/(1+r2+r3)（按可用位权重和归一）× 全局尺度 gt。

臂（每臂都走同一 20 折 OOF）
- base  生产 (1.0,1.10,0.60) 不分键
- A1    全局重标（r2,r3 两参数，不分键）
- A2    仅 ntok 键（b=1 固定 1；b=2 (t,r2)；b=3+ (t,r2,r3)）
- A3    (ntok,字数) 键，非归一化
- A4    (ntok,字数) 键，按可用位权重和归一 + 全局尺度
- A5    A3 的全样本 in-sample 拟合（乐观上界，不参与判定）
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ce_len_lib as CL  # noqa: E402

BETA = 14.0
K_WIN = 10
CH_MAX = 4
T_GRID = np.round(np.arange(0.4, 1.61, 0.1), 2)
R2_GRID = np.round(np.arange(0.0, 1.61, 0.1), 2)
R3_GRID = np.round(np.arange(0.0, 1.21, 0.1), 2)
PROD = dict(t=1.0, r2=1.10, r3=0.60)
MIN_SUPPORT = 200

# 各键自由参数（其余固定生产值）。A2 用 (b,2) 键（字数塌缩到 2）。
FREE = {
    (1, 2): (), (1, 3): ("t",), (1, 4): ("t",),
    (2, 2): ("t", "r2"), (2, 3): ("t", "r2"), (2, 4): ("t", "r2"),
    (3, 2): ("t", "r2", "r3"),
    (3, 3): ("t", "r2", "r3"), (3, 4): ("t", "r2", "r3"),
}
GRID = dict(t=T_GRID, r2=R2_GRID, r3=R3_GRID)


def key_cls(nb, chars):
    kc = np.minimum(chars, CH_MAX)
    return nb, np.where(nb >= 3, np.maximum(kc, 3), kc)


def prod_tab():
    tab = np.zeros((4, CH_MAX + 1, 3))
    tab[1, :] = (1.0, 0.0, 0.0)
    tab[2, :] = (1.0, 1.10, 0.0)
    tab[3, :] = (1.0, 1.10, 0.60)
    return tab


def init_P(free=None):
    return {k: dict(PROD) for k in (free if free is not None else FREE)}


def build_tab(P, normalized=False, gt=1.0):
    tab = np.zeros((4, CH_MAX + 1, 3))
    for (b, c), prm in P.items():
        t, r2, r3 = prm["t"], prm["r2"], prm["r3"]
        # b==1 只有 ce1 可算；b==0 = 仅按字数分键（诊断臂），仍三参
        w = np.array([t, 0.0, 0.0]) if b == 1 else np.array([t, t * r2, t * r3])
        if normalized:
            s = w.sum()
            if s > 0:
                w = w / s * gt
        tab[b, c] = w
    return tab


def prep(d, kc_collapse=False, kc_coarse=False, kc_only=False):
    pad = d["pad"]
    s1 = np.where(pad, -1e9, BETA * d["du"] + np.log(d["uni"] + 1.0))
    cols = np.argsort(-s1, axis=1, kind="stable")[:, :K_WIN]
    s1k = np.take_along_axis(s1, cols, 1)
    ok = d["ce"] >= -0.5
    nb = d["nb"]
    need = np.arange(3)[None, None, :] < nb[..., None]
    bad = (~ok & need).any(-1) | (nb == 0) | pad
    kb, kc = key_cls(nb, d["chars"])
    if kc_only:
        kb = np.zeros_like(kb)
        kc = np.minimum(d["chars"], CH_MAX)
    if kc_collapse:
        kc = np.full_like(kc, 2)
    if kc_coarse:
        kc = np.minimum(kc, 3)
    X = dict(
        cols=cols, s1k=s1k,
        ce_k=np.take_along_axis(np.where(ok, d["ce"], 0.0), cols[:, :, None], 1),
        bad_k=np.take_along_axis(bad, cols, 1),
        kb=np.take_along_axis(kb, cols, 1),
        kc=np.take_along_axis(kc, cols, 1),
        widx=d["widx"], ui=d["ui"],
        truth_in_topk=(cols == d["widx"][:, None]).any(1),
    )
    X["truth_pos"] = np.where(X["truth_in_topk"],
                              (cols == d["widx"][:, None]).argmax(1), -1)
    return X


def ce_scores(X, tab, idx):
    wt = tab[X["kb"][idx], X["kc"][idx]]
    s = -(X["ce_k"][idx] * wt).sum(-1)
    return np.where(X["bad_k"][idx], -1e9, s)


def predict(X, tab, idx, objective="acc"):
    """→ 每窗胜者是否真值。objective=pure_ce 时只按 CE 项排序（诊断）。"""
    s = ce_scores(X, tab, idx)
    if objective == "acc":
        s = X["s1k"][idx] + s
    win = X["cols"][idx][np.arange(len(idx)), np.argmax(s, axis=1)]
    return win == X["widx"][idx]


def acc(X, tab, idx, objective="acc"):
    if len(idx) == 0:
        return 0.0
    return float(predict(X, tab, idx, objective).mean())


def fit(X, train_idx, keyset, normalized=False, passes=3, free=None,
        objective="acc"):
    F_ = FREE if free is None else free
    P = init_P(F_)
    masks = {}
    for key in keyset:
        hit = ((X["kb"] == key[0]) & (X["kc"] == key[1]) & ~X["bad_k"]).any(1)
        if int(hit[train_idx].sum()) >= MIN_SUPPORT:
            masks[key] = hit[train_idx]
    for _ in range(passes):
        changed = False
        for key in keyset:
            sub = train_idx[masks[key]] if key in masks else None
            if sub is None:
                continue
            for prm in F_[key]:
                cur = P[key][prm]
                best_v, best_k = cur, (round(acc(X, build_tab(P), sub, objective),
                                             12), -abs(cur - PROD[prm]))
                for v in GRID[prm]:
                    if v == cur:
                        continue
                    P[key][prm] = v
                    a = acc(X, build_tab(P), sub, objective)
                    kk = (round(a, 12), -abs(v - PROD[prm]))
                    if kk > best_k:
                        best_v, best_k = v, kk
                P[key][prm] = best_v
                if best_v != cur:
                    changed = True
        if not changed:
            break
    gt = 1.0
    if normalized:
        best_k = None
        for v in T_GRID:
            a = acc(X, build_tab(P, True, v), train_idx, objective)
            kk = (round(a, 12), -abs(v - 1.0))
            if best_k is None or kk > best_k:
                gt, best_k = float(v), kk
    return P, gt


def fit_oof(X, keyset, free=None, normalized=False, passes=3):
    """留一用户 OOF（供补充臂复用）。"""
    n = len(X["widx"])
    ok = np.zeros(n, dtype=bool)
    for u in sorted(set(X["ui"].tolist())):
        te = np.nonzero(X["ui"] == u)[0]
        tr = np.nonzero(X["ui"] != u)[0]
        P, gt = fit(X, tr, keyset, normalized=normalized, free=free,
                    passes=passes)
        ok[te] = predict(X, build_tab(P, normalized, gt), te)
    return ok, {}


def oof(X, arm, users):
    n = len(X["widx"])
    ok = np.zeros(n, dtype=bool)
    params = {}
    Xc = prep_collapsed if arm == "A2" else X
    for u in users:
        te = np.nonzero(X["ui"] == u)[0]
        tr = np.nonzero(X["ui"] != u)[0]
        if arm == "base":
            tab = prod_tab()
        elif arm == "A1":
            best, bv = (1.1, 0.6), None
            for r2 in R2_GRID:
                for r3 in R3_GRID:
                    P = init_P()
                    for k in P:
                        P[k].update(r2=float(r2), r3=float(r3))
                    a = acc(X, build_tab(P), tr)
                    kk = (round(a, 12), -abs(r2 - 1.1) - abs(r3 - 0.6))
                    if bv is None or kk > bv:
                        bv, best = kk, (float(r2), float(r3))
            P = init_P()
            for k in P:
                P[k].update(r2=best[0], r3=best[1])
            tab = build_tab(P)
            params[u] = dict(r2=best[0], r3=best[1])
        elif arm == "A2":
            P, gt = fit(Xc, tr, [(1, 2), (2, 2), (3, 2)], normalized=False)
            tab = build_tab(P)
            params[u] = {f"{b},{c}": dict(P[(b, c)]) for b in (1, 2, 3) for c in (2,)}
        elif arm == "A3":
            P, gt = fit(X, tr, list(FREE), normalized=False)
            tab = build_tab(P)
            params[u] = {f"{b},{c}": dict(P[(b, c)]) for (b, c) in sorted(P)}
        elif arm == "A4":
            P, gt = fit(X, tr, list(FREE), normalized=True)
            tab = build_tab(P, True, gt)
            params[u] = {f"{b},{c}": dict(P[(b, c)]) for (b, c) in sorted(P)}
            params[u]["gt"] = gt
        ok[te] = predict(X, tab, te)
    return ok, params


def mcnemar(b, c):
    if b + c == 0:
        return 0.0, 1.0
    chi = (abs(b - c) - 1) ** 2 / (b + c)
    return chi, math.erfc(math.sqrt(max(chi, 0.0) / 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-win", type=int, default=0)
    ap.add_argument("--arms", default="base,A1,A2,A3,A4,A5")
    ap.add_argument("--out", default="")
    ap.add_argument("--ce-sub", default="ce_06bb_base_q4km_c60k_c20",
                    help="CE 缓存子目录（换模型标定用，2026-11-29 MNN 0.3B）")
    a = ap.parse_args()
    t0 = time.time()
    global prep_collapsed
    d = CL.load(max_win=a.max_win, ce_sub=a.ce_sub)
    X = prep(d)
    prep_collapsed = prep(d, kc_collapse=True)
    n = len(X["widx"])
    users = sorted(set(X["ui"].tolist()))
    print(f"窗 {n} · 用户/文章组 {len(users)} · "
          f"真值在层1 top{K_WIN} {100*X['truth_in_topk'].mean():.2f}%", flush=True)

    arms = a.arms.split(",")
    okb = None
    res = {}
    if "base" in arms:
        okb, _ = oof(X, "base", users)
        res["base"] = okb
        print(f"base  首选率 {100*okb.mean():.3f}%", flush=True)

    # 基线误差的键结构：错窗里赢家键 == 真值键 的比例（仅真值在 top-k 的窗）
    tab0 = prod_tab()
    s2 = X["s1k"] + ce_scores(X, tab0, np.arange(n))
    win_i = np.argmax(s2, axis=1)
    winner = X["cols"][np.arange(n), win_i]
    scope = X["truth_in_topk"]
    wrong = (winner != X["widx"]) & scope
    kb_w = X["kb"][np.arange(n), win_i]
    kc_w = X["kc"][np.arange(n), win_i]
    kb_t = X["kb"][np.arange(n), X["truth_pos"]]
    kc_t = X["kc"][np.arange(n), X["truth_pos"]]
    same = (kb_w == kb_t) & (kc_w == kc_t)
    print(f"基线错窗 {int(wrong.sum())} / 可判 {int(scope.sum())}"
          f"（{100*wrong.sum()/scope.sum():.3f}%）：赢家键=真值键 "
          f"{int((wrong & same).sum())}"
          f"（{100*(wrong & same).sum()/max(1, wrong.sum()):.2f}%），跨键 "
          f"{int((wrong & ~same).sum())}", flush=True)

    for arm in arms:
        if arm in ("base", "A5"):
            continue
        ok, params = oof(X, arm, users)
        res[arm] = ok
        w, pp = mcnemar(int((~okb & ok).sum()), int((okb & ~ok).sum()))
        print(f"{arm:<4} 首选率 {100*ok.mean():.3f}%  "
              f"Δ {100*(ok.mean()-okb.mean()):+.3f}pp  配对 基线错→它对 "
              f"{int((~okb & ok).sum())} / 基线对→它错 {int((okb & ~ok).sum())}"
              f"  χ²={w:.2f} p={pp:.4g}", flush=True)
        ds = [100 * (ok[X["ui"] == u].mean() - okb[X["ui"] == u].mean())
              for u in users]
        print(f"     逐用户 Δ: 均值 {np.mean(ds):+.3f}pp 标准差 {np.std(ds):.3f}"
              f" 正 {sum(1 for x in ds if x > 0)}/负 {sum(1 for x in ds if x < 0)}"
              f"/零 {sum(1 for x in ds if x == 0)} min {min(ds):+.3f} "
              f"max {max(ds):+.3f}", flush=True)
        # 跨折参数稳定性（每键每参数取值的众数/极差）
        if params and "r2" not in params[users[0]]:
            print("     跨折参数（键: 参数 → 取值集合）", flush=True)
            for (b, c) in sorted(FREE):
                if f"{b},{c}" not in params[users[0]]:
                    continue
                cells = []
                for prm in ("t", "r2", "r3"):
                    vs = [p[f"{b},{c}"][prm] for p in params.values()]
                    if len(set(np.round(vs, 2))) > 1 or prm == "t":
                        cells.append(f"{prm}∈[{min(vs):.1f},{max(vs):.1f}]")
                print(f"       nb={b} ch={c if c < 4 else '4+'}: "
                      + " ".join(cells), flush=True)

    # 全样本拟合（部署候选表）；A5 = 其 in-sample 指标（乐观上界）
    P, gt = fit(X, np.arange(n), list(FREE), normalized=False)
    tab = build_tab(P)
    okf = predict(X, tab, np.arange(n))
    print("\n[A3 全样本拟合 · 部署候选表] 权重 = t·(1,r2,r3)", flush=True)
    for (b, c) in sorted(P):
        print(f"  nb={b} ch={c if c < 4 else '4+'}: t={P[(b, c)]['t']:.2f} "
              f"r2={P[(b, c)]['r2']:.2f} r3={P[(b, c)]['r3']:.2f}", flush=True)
    if okb is not None:
        w, pp = mcnemar(int((~okb & okf).sum()), int((okb & ~okf).sum()))
        print(f"  A5 in-sample 首选率 {100*okf.mean():.3f}% "
              f"Δ {100*(okf.mean()-okb.mean()):+.3f}pp （乐观上界）", flush=True)
        res["A5"] = okf
    print(f"\n耗时 {time.time()-t0:.0f}s")
    if a.out:
        json.dump({k: v.tolist() for k, v in res.items()},
                  open(a.out, "w", encoding="utf-8"))


if __name__ == "__main__":
    main()
