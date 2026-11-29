#!/usr/bin/env python3
"""现状统计 + 基线复现（ce_len_coef_20261129 第一步）。

输出：① (ntok, 字数) 键的候选/窗/真值分布；② CE 可算位一致性；
③ 生产权重基线（层2 / 纯 CE / 层1 首选率）与 compare_models 同口径对拍。
"""
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "eval/calib/scratch/ce_len_coef_20261129")
sys.path.insert(0, "eval/lib")
sys.path.insert(0, "eval/calib")
import ce_len_lib as CL  # noqa: E402
import corpus_std  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
CH = 7  # 字数桶：0..6（6 = 6+）


def prod_table():
    w = np.zeros((4, CH, 3))
    w[1, :] = (1.0, 0.0, 0.0)
    w[2, :] = (1.0, 1.10, 0.0)
    w[3, :] = (1.0, 1.10, 0.60)
    return w


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ce-sub", default="ce_06bb_base_q4km_c60k_c20")
    _a = ap.parse_args()
    d = CL.load(ce_sub=_a.ce_sub)
    n = d["n"]
    pad, nb, chars, ntok = d["pad"], d["nb"], d["chars"], d["ntok"]
    print(f"窗 {n}  候选 {int((~pad).sum())}  平均 {((~pad).sum())/n:.2f}/窗")

    # ① 原始 ntok 分布（候选级）
    cnt = Counter(ntok[~pad].tolist())
    print("\n[候选级 ntok 分布]")
    for k in sorted(cnt):
        print(f"  ntok={k:<3}{cnt[k]:>8}  {100*cnt[k]/(~pad).sum():>6.2f}%")

    # 校验：ntok=1 必须 ce2=-1；ntok=2 必须 ce3=-1；ntok>=3 三位齐
    ce = d["ce"]
    okp = ce >= -0.5
    for t in (1, 2):
        m = (~pad) & (ntok == t)
        bad = m & okp[..., t]  # 第 t 位（0 基 = ce_{t+1}）不该有
        print(f"  一致性 ntok={t} 多余 ce{t+1}: {int(bad.sum())}")
    m3 = (~pad) & (ntok >= 3)
    print(f"  一致性 ntok>=3 缺 ce3: {int((m3 & ~okp[..., 2]).sum())}")
    print(f"  无 CE 候选（ntok=0）: {int(((~pad) & (ntok == 0)).sum())}")

    # ② (ntok桶, 字数) 键分布
    print("\n[键分布] ntok桶×字数：候选数 / 含该键的窗数 / 真值落在该键")
    truth_nb = nb[np.arange(n), d["widx"]]
    truth_ch = chars[np.arange(n), d["widx"]]
    tot_c = int((~pad).sum())
    for b in (1, 2, 3):
        for c in range(0, CH):
            m = (~pad) & (nb == b) & (np.minimum(chars, CH - 1) == c)
            if not m.any():
                continue
            nc = int(m.sum())
            nw = int(m.any(1).sum())
            nt = int(((truth_nb == b) & (np.minimum(truth_ch, CH - 1) == c)).sum())
            print(f"  nb={b} ch={c:<2}{nc:>8} ({100*nc/tot_c:>5.2f}%)  窗 {nw:>6}"
                  f" ({100*nw/n:>5.2f}%)  真值 {nt:>6} ({100*nt/n:>5.2f}%)")
    m0 = (~pad) & (nb == 0)
    if m0.any():
        print(f"  nb=0（无 CE）{int(m0.sum())} 候选，窗 {int(m0.any(1).sum())}")

    # 无效候选（要求位缺失）——层2/纯CE 排除
    need = np.arange(3)[None, None, :] < nb[..., None]
    bad = (~okp & need).any(-1) | (nb == 0)
    print(f"\n层2 排除候选（缺位/无 CE）: {int((bad & ~pad).sum())} / {tot_c}"
          f"（{100*(bad & ~pad).sum()/tot_c:.2f}%）；"
          f"窗内全排除: {int((bad | pad).all(1).sum())}")

    # ③ 基线复现（生产权重表）
    tab = prod_table()
    ok2, okc, ok1 = CL.evaluate(d, tab)
    print(f"\n[基线 · 生产权重 (1.0,1.10,0.60) · β=14 k=10]")
    print(f"  层2 首选率 {100*ok2.mean():.3f}%   纯CE {100*okc.mean():.3f}%   "
          f"层1 {100*ok1.mean():.3f}%")

    # 同窗对拍 compare_models.evaluate（其 s_ce 由 summary_4x4.build_ce_matrix 生成）
    from compare_models import evaluate as cm_eval
    sys.path.insert(0, "eval/calib")
    dcm = dict(widx=d["widx"], pad=d["pad"], du=d["du"], uni=d["uni"],
               s_ce=CL.ce_term(d, tab), ce_ok=CL.ce_term(d, tab) > -1e8,
               min_ce=np.zeros(n), wins=d["wins"])
    ok2b, okcb, ok1b, _ = cm_eval(dcm, 14.0, 10)
    print(f"  对拍 compare_models.evaluate: 层2 一致 {100*(ok2b == ok2).mean():.4f}%"
          f"  纯CE 一致 {100*(okcb == okc).mean():.4f}%")

    # 真值键的层1 位次直方（说明窗是否够宽）
    s1 = np.where(pad, -1e9, 14.0 * d["du"] + np.log(d["uni"] + 1.0))
    order = np.argsort(-s1, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(order.shape[1])[None, :].repeat(n, 0), 1)
    tr = rank[np.arange(n), d["widx"]]
    print(f"\n真值层1 位次: 0={100*(tr == 0).mean():.2f}%  <=4={100*(tr <= 4).mean():.2f}%"
          f"  <=9={100*(tr <= 9).mean():.2f}%  >=10={int((tr >= 10).sum())}")


if __name__ == "__main__":
    main()
