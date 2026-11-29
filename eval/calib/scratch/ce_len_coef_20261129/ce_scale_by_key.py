#!/usr/bin/env python3
"""按键统计 CE 分量与生产 CE 项的量级（长度偏置有多大）+ 加载器对拍。

修正 extras.py ⑤ 的口径错误：CE 项是 (窗, 窗内槽位) 矩阵，取真值槽位
（X["truth_pos"]）才是"真值候选的 CE 项"，不能整行 mean（含 pad 的 -1e9）。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ce_len_lib as CL  # noqa: E402
import fit_len_coef as F  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
KEYS = ["(1,2)", "(1,3)", "(1,4+)", "(2,2)", "(2,3)", "(2,4+)", "(3,3)", "(3,4+)"]


def main():
    d = CL.load()
    X = F.prep(d)
    n = len(X["widx"])
    ar = np.arange(n)
    tp = X["truth_pos"]
    kb = X["kb"][ar, tp]
    kc = X["kc"][ar, tp]
    ce_k = X["ce_k"][ar, tp]           # 真值候选的 ce1/ce2/ce3（不可算位 = 0）
    s_ce = F.ce_scores(X, F.prod_tab(), ar)[ar, tp]
    names = {1: "1", 2: "2", 3: "3+"}
    print("真值键 | n | ce1 | ce2 | ce3 | 生产 CE 项 = -(c1+1.1c2+0.6c3)")
    for b in (1, 2, 3):
        for c in (2, 3, 4):
            m = (kb == b) & (kc == c)
            if m.sum() < 100:
                continue
            cc = ce_k[m]
            print(f"  ({names[b]},{c if c < 4 else '4+'}) n={int(m.sum()):>6}  "
                  f"ce1 {cc[:, 0].mean():>5.2f}  ce2 {cc[:, 1].mean():>5.2f}  "
                  f"ce3 {cc[:, 2].mean():>5.2f}  项 {s_ce[m].mean():>7.2f}"
                  f"  中位 {np.median(s_ce[m]):>7.2f}")
    # 键相对 CE 项差（1-token 键 vs 多 token 键）
    m1 = (kb == 1) & (kc == 2)
    for b, c in ((2, 2), (3, 3), (3, 4)):
        m = (kb == b) & (kc == c)
        print(f"  ΔCE项 (1,2) − ({names[b]},{c if c < 4 else '4+'}): "
              f"{s_ce[m1].mean() - s_ce[m].mean():+.2f} nats "
              f"（正=1-token 占优）")


if __name__ == "__main__":
    main()
