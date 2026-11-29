#!/usr/bin/env python3
"""加载器对拍：ce_len_lib.load vs derive_pairfix_ratio.load_domain（既有口径单源）。

校验 widx / pad / du / uni 逐元素一致，以及生产权重下的 CE 项与 s_ce 一致。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ce_len_lib as CL  # noqa: E402
import fit_len_coef as F  # noqa: E402
import corpus_std  # noqa: E402
from derive_pairfix_ratio import load_domain, load_w2codes  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def main():
    _, wc_sc3 = corpus_std.load_pdsp_dict_single3()
    _, first_code = load_w2codes()
    ref = load_domain("cohort_big_60k", "big", wc_sc3, first_code,
                      ce_sub="ce_06bb_base_q4km_c60k_c20")
    d = CL.load()
    bad = 0
    for k in ("widx", "pad"):
        same = np.array_equal(ref[k], d[k])
        print(f"{k}: {'OK' if same else 'MISMATCH'}")
        bad += not same
    for k in ("du", "uni"):
        if k == "uni":
            v = np.array_equal(ref[k], d[k])
        else:
            v = np.allclose(ref[k], d[k], atol=1e-12)
        print(f"{k}: {'OK' if v else 'MISMATCH'} "
              f"(max|Δ|={np.max(np.abs(ref[k]-d[k])):.3e})")
        bad += not v
    # 生产权重 CE 项对拍（窗口序，不经 top-k 重排；ce_ok 处逐元素）
    ok = d["ce"] >= -0.5
    need = np.arange(3)[None, None, :] < d["nb"][..., None]
    badc = (~ok & need).any(-1) | (d["nb"] == 0) | d["pad"]
    kc = np.where(d["nb"] >= 3, np.maximum(np.minimum(d["chars"], 4), 3),
                  np.minimum(d["chars"], 4))
    tab = F.prod_tab()
    mine = np.where(badc, -1e9,
                    -(np.where(ok, d["ce"], 0.0) * tab[d["nb"], kc]).sum(-1))
    ok_ref = ref["s_ce"] > -1e8
    both = ok_ref & (mine > -1e8)
    dm = np.max(np.abs(ref["s_ce"][both] - mine[both])) if both.any() else 0.0
    print(f"CE 项: 可用位交集 {int(both.sum())}/{int(ok_ref.sum())}；"
          f"max|Δ|={dm:.3e}；掩码一致 {np.array_equal(ok_ref, mine > -1e8)}")
    bad_n = int((ok_ref != (mine > -1e8)).sum())
    bad += (dm > 1e-9) + (bad_n > 0)
    print("对拍", "全部通过" if bad == 0 else f"存在 {bad} 项差异")


if __name__ == "__main__":
    main()
