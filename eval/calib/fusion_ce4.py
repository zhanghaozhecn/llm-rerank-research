#!/usr/bin/env python3
"""CE1-4 + 尾长项标定（2026-12-03）。

新口径: L = -(c1 + w2*c2 + w3*c3 + w4*c4 + wt*max(0, ntok-4))
  w1 固定 1（尺度锚）；c4/ntok 由本机 12L Q4 批量补算（ce4_batch）。
两域:
  pdsp 字词: cohort_big_60k @30000, CE=ce_chime12l_q4km，含 streams 词频
             → 联合扫 w2,w3,w4,wt（β/γ/τ 先固定生产 14/1/300，后复核）
  luna 整句: eval/prefix_big 的 cohort64（冷账本，层1=0），CE 用 Q4 批量
             → 只扫 CE 形状（w2,w3,w4,wt），指标 wrong/nonideal
用法: python eval/calib/fusion_ce4.py [--ce4-luna PATH] [--ce4-pdsp PATH]
输出: eval/fusion_ce4_report.txt
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "lib"))
import corpus_std  # noqa: E402
import fusion_joint as FJ  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
EVAL = corpus_std.EVAL

W2S = [0.9, 1.0, 1.1, 1.2]
W3S = [0.3, 0.45, 0.6, 0.75]
W4S = [0.0, 0.15, 0.3, 0.45]
WTS = [0.0, 0.2, 0.4, 0.8]


def load_ce4(path):
    out = {}
    if not path or not Path(path).exists():
        return out
    for ln in open(path, encoding="utf-8"):
        f = ln.rstrip("\n").split("\t")
        if len(f) != 4:
            continue
        c = [float(x) for x in f[2].split(",")]
        out.setdefault(f[0], {})[f[1]] = (c, int(f[3]))
    return out


def shape4(c1, c2, c3, c4, nt, w2, w3, w4, wt):
    s = -c1
    has2 = nt >= 2
    has3 = nt >= 3
    has4 = nt >= 4
    s = np.where(has2, -(c1 + w2 * np.where(c2 > 0, c2, 0.0)), s)
    s = np.where(has3, -(c1 + w2 * np.where(c2 > 0, c2, 0.0)
                         + w3 * np.where(c3 > 0, c3, 0.0)), s)
    s = np.where(has4, -(c1 + w2 * np.where(c2 > 0, c2, 0.0)
                         + w3 * np.where(c3 > 0, c3, 0.0)
                         + w4 * np.where(c4 > 0, c4, 0.0)
                         + wt * np.maximum(nt - 4, 0)), s)
    bad = (nt == 0) | ((nt >= 2) & (c2 < 0)) | ((nt >= 3) & (c3 < 0)) \
        | ((nt >= 4) & (c4 < 0))
    return np.where(bad, -1e9, s)


def pdsp_grid(ce4_path):
    print("== pdsp ==", flush=True)
    d = FJ.load_matrices("big_60k", 30000, "ce_chime12l_q4km")
    d["chain"] = "big_60k"
    n = d["n"]
    ce4 = load_ce4(ce4_path)
    over = 0
    c4 = np.full((n, 10), -9.0)
    for r, i in enumerate(d["keep"]):
        sid = d["anch"][i]["sid"]
        rec = ce4.get(sid)
        if not rec:
            continue
        for j, w in enumerate(d["anch"][i]["win"]):
            if w in rec:
                c, nt = rec[w]
                d["c1"][r, j], d["c2"][r, j], d["c3"][r, j] = c[0], c[1], c[2]
                c4[r, j] = c[3]
                d["nt"][r, j] = nt
                over += 1
    print(f"windows={n} ce4_overlay={over}", flush=True)
    import summary_4x4 as S
    m = S.cohort_matrices("big_60k", {30000}, ce_dir="ce_chime12l_q4km")[30000]
    lp1 = m["lp1"]
    del m
    tau = 300
    du = FJ.eff_by_tau(d, tau)
    best = (9.0, None)
    for w2 in W2S:
        for w3 in W3S:
            for w4 in W4S:
                for wt in WTS:
                    L = shape4(d["c1"], d["c2"], d["c3"], c4, d["nt"],
                               w2, w3, w4, wt)
                    e, miss = FJ.fused_err(d, L, du, lp1, 1.0, 14, 1.0, 5)
                    if e < best[0]:
                        best = (e, (w2, w3, w4, wt, miss))
    print(f"pdsp best wrong={100*best[0]:.3f}% "
          f"w2={best[1][0]} w3={best[1][1]} w4={best[1][2]} "
          f"wt={best[1][3]} miss={100*best[1][4]:.2f}%", flush=True)
    # 现役 3-token 对照（c4/wt=0）
    L0 = shape4(d["c1"], d["c2"], d["c3"], c4, d["nt"], 1.10, 0.60, 0.0, 0.0)
    e0, m0 = FJ.fused_err(d, L0, du, lp1, 1.0, 14, 1.0, 5)
    print(f"pdsp current(1.10,0.60,0,0) wrong={100*e0:.3f}% "
          f"miss={100*m0:.2f}%", flush=True)
    # β/γ/τ 复核（CE 形状固定为最优）
    w2, w3, w4, wt = best[1][:4]
    L = shape4(d["c1"], d["c2"], d["c3"], c4, d["nt"], w2, w3, w4, wt)
    best2 = (best[0], (300, 14, 1.0))
    for t in (150, 200, 300, 400, 600):
        dut = FJ.eff_by_tau(d, t)
        for bd in (10, 12, 14, 16, 18):
            for bc in (0.75, 1.0, 1.25, 1.5):
                e, _ = FJ.fused_err(d, L, dut, lp1, 1.0, bd, bc, 5)
                if e < best2[0]:
                    best2 = (e, (t, bd, bc))
    print(f"pdsp refine beta/gamma: wrong={100*best2[0]:.3f}% "
          f"tau={best2[1][0]} b_dec={best2[1][1]} b_cum={best2[1][2]}",
          flush=True)
    return best


def luna_grid(ce4_path):
    print("== luna ==", flush=True)
    rows = [json.loads(l) for l in
            open(EVAL / "prefix_big" / "cohort64.jsonl", encoding="utf-8")]
    ce = {}
    for l in open(EVAL / "ce_chime12l_q8" / "results.jsonl", encoding="utf-8"):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        ce[r["sid"]] = (r.get("ce") or {}, r.get("ntok") or {})
    ce4 = load_ce4(ce4_path)
    n = len(rows)
    W = 10
    c1 = np.full((n, W), -9.0)
    c2 = np.full((n, W), -9.0)
    c3 = np.full((n, W), -9.0)
    c4 = np.full((n, W), -9.0)
    nt = np.zeros((n, W), dtype=int)
    good = np.zeros((n, W), dtype=bool)
    has = np.zeros((n, W), dtype=bool)
    pad = np.ones((n, W), dtype=bool)
    endp = np.zeros((n, W), dtype=int)
    clen = np.array([len(r["code"]) for r in rows])
    used = 0
    for i, r in enumerate(rows):
        # cohort64 的 sid 是合成 id；CE 缓存键 = md5(去空白 ctx + 候选)
        eng = r.get("eng", [])[:W]
        key = corpus_std.window_key_ctx(r["ctx"], [e[0] for e in eng])
        rec = ce4.get(key, {})
        if not rec:
            continue  # luna 只用 Q4/ctx20 自洽的 overlay 子集（maxlen≥4 窗）
        cce, cnt = ce.get(key, ({}, {}))
        for j, e in enumerate(eng):
            w = e[0]
            pad[i, j] = False
            good[i, j] = r["text"].startswith(w)
            endp[i, j] = e[2] if len(e) > 2 else 0
            if w in rec:
                c, ntok = rec[w]
                c1[i, j], c2[i, j], c3[i, j], c4[i, j] = c
                nt[i, j] = ntok
                has[i, j] = True
            elif w in cce:
                v = cce[w]
                c1[i, j], c2[i, j], c3[i, j] = v[0], v[1], v[2]
                nt[i, j] = cnt.get(w, 0)
                has[i, j] = True
            if has[i, j]:
                used += 1
    print(f"windows={n} ce_candidates={used}", flush=True)
    best = (9.0, None)

    def eval_at(w2, w3, w4, wt):
        L = shape4(c1, c2, c3, c4, nt, w2, w3, w4, wt)
        s = np.where(has, L, -1e18)
        top = s.argmax(1)
        ar = np.arange(n)
        g = good[ar, top]
        ideal = np.where(good, endp, -1).max(1)
        nonideal = (~g) | (endp[ar, top] < ideal)
        return float((~g).mean()), float(nonideal.mean())

    for w2 in W2S:
        for w3 in W3S:
            for w4 in W4S:
                for wt in WTS:
                    e = eval_at(w2, w3, w4, wt)
                    if e[0] < best[0]:
                        best = (e[0], (w2, w3, w4, wt, e[1]))
    print(f"luna best wrong={100*best[0]:.3f}% nonideal={100*best[1][4]:.3f}% "
          f"w2={best[1][0]} w3={best[1][1]} w4={best[1][2]} "
          f"wt={best[1][3]}", flush=True)
    e0 = eval_at(1.10, 0.60, 0.0, 0.0)
    print(f"luna current(1.10,0.60,0,0) wrong={100*e0[0]:.3f}% "
          f"nonideal={100*e0[1]:.3f}%", flush=True)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ce4-luna", default=r"D:/tmp/ce4_luna.tsv")
    ap.add_argument("--ce4-pdsp", default=r"D:/tmp/ce4_pdsp.tsv")
    a = ap.parse_args()
    r1 = pdsp_grid(a.ce4_pdsp)
    r2 = luna_grid(a.ce4_luna)
    out = EVAL / "fusion_ce4_report.txt"
    out.write_text(
        f"pdsp best wrong={100*r1[0]:.3f}% {r1[1]}\n"
        f"luna best wrong={100*r2[0]:.3f}% {r2[1]}\n", encoding="utf-8")
    print("report:", out)


if __name__ == "__main__":
    main()
