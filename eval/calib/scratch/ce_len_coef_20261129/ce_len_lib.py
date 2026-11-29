#!/usr/bin/env python3
"""候选级 CE 张量装载（按 (ntok, 字数) 键标定 CE123 系数用，2026-11-29）。

与 `eval/calib/compare_models.py::evaluate` 同口径（层1 = β·log1p(eff) +
log(uni+1)，层1 取 top-k，层2 = 层1 + CE 项，纯 CE = 窗内 CE 项 argmax），
区别 = 保留**未加权的原始 ce1/ce2/ce3 + ntok + 字数**，供任意系数重算。

- 层1 词频态 = `derive_pairfix_ratio.load_domain` 同款 streams 重放（bump=big
  词典首码），窗集/顺序与 anchors 一致。
- CE：`results.jsonl` 的 `ce:{词:[c1,c2,c3]}` / `ntok:{词:n}`；-1.0 = 该位不可算。
  `ntok==0` / 缺记录 = 无 CE（层2 与纯 CE 均排除该候选，同既有口径）。
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EVAL = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(EVAL / "lib"))
import corpus_std  # noqa: E402
from corpus_std import MAX_CAND, FormulaReplay  # noqa: E402
from derive_pairfix_ratio import load_w2codes  # noqa: E402

PROJ = corpus_std.PROJ
NB = 3  # ntok 桶：1 / 2 / 3+


def load(dirname="cohort_big_60k", ce_sub="ce_06bb_base_q4km_c60k_c20",
         bump="big", max_win=0):
    d = PROJ / dirname
    anchors = [json.loads(l) for l in open(d / "anchors.jsonl", encoding="utf-8")]
    samples = [json.loads(l) for l in open(d / "samples.jsonl", encoding="utf-8")]
    if max_win:
        anchors, samples = anchors[:max_win], samples[:max_win]
    n = len(anchors)
    wins = [a["win"] for a in anchors]
    codes = [s["code"] for s in samples]
    lens = np.array([len(w) for w in wins], dtype=np.int64)
    pad = np.arange(MAX_CAND)[None, :] >= lens[:, None]
    widx = np.array([win.index(a["w"]) for a, win in zip(anchors, wins)],
                    dtype=np.int64)

    ce_recs = {}
    with open(d / ce_sub / "results.jsonl", encoding="utf-8") as f:
        for l in f:
            try:
                r = json.loads(l)
                ce_recs[r["sid"]] = (r.get("ce") or {}, r.get("ntok") or {})
            except Exception:
                pass

    ce = np.full((n, MAX_CAND, 3), -1.0)
    ntok = np.zeros((n, MAX_CAND), dtype=np.int64)
    chars = np.zeros((n, MAX_CAND), dtype=np.int64)
    for i, (a, win) in enumerate(zip(anchors, wins)):
        rec = ce_recs.get(a["sid"])
        for j, x in enumerate(win):
            chars[i, j] = len(x)
            if not rec:
                continue
            cem, ntm = rec
            if x in ntm:
                ntok[i, j] = int(ntm[x])
            if x in cem:
                ce[i, j] = [float(v) for v in cem[x]]

    # 层1 词频态：streams 重放（与 load_domain 同款）
    if bump == "sc":
        _, word_code = corpus_std.load_pdsp_dict_single3()
    else:
        w2codes, first_code = load_w2codes()
        word_code = first_code
    by_ac = defaultdict(list)
    for r, a in enumerate(anchors):
        by_ac[(a["ui"], a["ci"])].append(r)
    du = np.zeros((n, MAX_CAND))
    uni = np.zeros((n, MAX_CAND))
    with open(d / "streams.jsonl", encoding="utf-8") as f:
        for ui, line in enumerate(f):
            if max_win and ui > anchors[-1]["ui"]:
                break
            rp = FormulaReplay(400.0)
            uni_p = {}
            for ci, w in enumerate(json.loads(line)):
                for r in by_ac.get((ui, ci), ()):
                    c = codes[r]
                    for j, x in enumerate(wins[r]):
                        du[r, j] = math.log1p(rp.eff_of((x, c)))
                        uni[r, j] = uni_p.get((x, c), 0)
                kc = (w, word_code.get(w, ""))
                rp.bump(kc)
                uni_p[kc] = uni_p.get(kc, 0) + 1

    nb = np.where(ntok >= 3, 3, ntok)  # 0 = 无 CE
    return dict(n=n, wins=wins, codes=codes, lens=lens, pad=pad, widx=widx,
                ai=np.array([a["ai"] for a in anchors]),
                ui=np.array([a["ui"] for a in anchors]),
                ci=np.array([a["ci"] for a in anchors]),
                arm=np.array([a["arm"] for a in anchors]),
                du=du, uni=uni, ce=ce, ntok=ntok, nb=nb, chars=chars)


def ce_term(d, w, mask_unavail=None):
    """按候选级权重 w(nb, chars, 3) 算 CE 项（负分，越大越好）。

    w: callable(nb_arr, chars_arr) -> (..,3) 权重；或 ndarray 权重表。
    返回 (n, MAX_CAND) 的 CE 项；不可用/缺 CE = -1e9（层2 排除该候选）。
    """
    ce = d["ce"]
    nb = d["nb"]
    if callable(w):
        ww = w(nb, d["chars"])
    else:
        ww = w[nb, np.minimum(d["chars"], w.shape[1] - 1)]
    ok = ce >= -0.5            # 逐位可用
    need = np.arange(3)[None, None, :] < nb[..., None]
    bad = (~ok & need).any(-1) | (nb == 0)
    s = -(np.where(ok, ce, 0.0) * ww).sum(-1)
    return np.where(bad | d["pad"], -1e9, s)


def evaluate(d, w, beta=14.0, k=10):
    """→ (ok_layer2, ok_pure_ce, ok_layer1) 布尔数组（全窗）。"""
    n = d["n"]
    s1 = np.where(d["pad"], -1e9, beta * d["du"] + np.log(d["uni"] + 1.0))
    cols = np.argsort(-s1, axis=1, kind="stable")[:, :k]
    s1w = np.take_along_axis(s1, cols, 1)
    cew = np.take_along_axis(ce_term(d, w), cols, 1)
    s2w = s1w + cew
    f = cols[np.arange(n), np.argmax(s2w, axis=1)]
    c = cols[np.arange(n), np.argmax(cew, axis=1)]
    return f == d["widx"], c == d["widx"], cols[:, 0] == d["widx"]
