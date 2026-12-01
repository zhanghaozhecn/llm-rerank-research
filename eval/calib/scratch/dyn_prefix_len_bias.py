#!/usr/bin/env python3
"""候选侧动态前缀：长度偏置量化（2026-12-01）。

问题：CE 求和口径下短词分更高、排更前；但确认前缀应优先长词。
本脚本在 big 单域（原生 gen + MNN CE）上回答：
  * 窗内"前缀合格候选"（start=0、收在音节边界、剩余≥2 音节）里，
    按 CE 序第 1 的候选长度分布；
  * 该首选正确率 vs 更长候选的可确认机会（损失了多少长前缀）；
  * 按长度分档的候选数 / 正确率，给门设计提供样本量。

读：eval/prefix_big/{windows.jsonl,cands64.json,sentences.jsonl} +
    eval/ce_mnn_q8_0/results.jsonl
"""
import json
import sys
from collections import Counter

sys.path.insert(0, "eval/calib")
sys.path.insert(0, "eval/lib")
import luna_mixed_lib as L  # noqa: E402

KCE = (1.0, 1.10, 0.60)


def ce_parts(rec):
    comps = (rec[0] if rec else None) or []
    nt = min(int(rec[1] or 0), 3) if rec else 0
    s, first = 0.0, None
    for k in range(min(nt, len(comps))):
        v = comps[k]
        if v is None or v <= -1e8:
            continue
        if k == 0:
            first = v
        s += KCE[k] * v
    return (s, first, nt) if nt else None


def main():
    ce = L.load_ce("eval/ce_mnn_q8_0/results.jsonl")
    cands = json.load(open("eval/prefix_big/cands64.json", encoding="utf-8"))
    syls = {s["sid"]: s["syls"]
            for s in L.jsonl_iter("eval/prefix_big/sentences.jsonl")}
    rank_top = Counter()      # 首选长度分布
    rank_top_ok = Counter()
    n_win = 0
    n_cand = Counter()        # 全部前缀合格候选的长度分布
    n_cand_ok = Counter()
    long_lost = 0             # 首选正确但存在更长的正确前缀
    long_lost_win = 0
    best_ce_long = Counter()  # 最长正确前缀长度（每窗）
    top_ok_syl = Counter()
    for w in L.jsonl_iter("eval/prefix_big/windows.jsonl"):
        code, truth = w["code"], w["text"]
        pool = cands.get(code)
        if not pool:
            continue
        sy = syls.get(w["sid"], [])[w["m"]:]
        if not sy:
            continue
        # 音节边界（码偏移）与每段音节数
        bounds, cum = [], 0
        for s in sy:
            cum += len(s)
            bounds.append(cum)
        n = len(code)
        tot_syl = len(sy)
        # 本窗 CE
        ced = {}
        for ln, sid in L.ce_lines(w["ctx"], [c[0] for c in pool], k_pool=64):
            rr = ce.get(sid)
            if not rr:
                continue
            for t in ln["cands"]:
                if t in rr and rr[t][0] is not None:
                    ced[t] = rr[t]
        # 前缀合格候选
        elig = []
        seen = set()
        for c in pool:
            txt, st, en = c[0], c[1], c[2]
            if st != 0 or en <= 0 or en >= n or txt in seen:
                continue
            b = bounds.index(en) if en in bounds else -1
            if b < 0:
                continue
            lsyl = b + 1
            if tot_syl - lsyl < 2:
                continue
            r = ce_parts(ced.get(txt))
            if r is None:
                continue
            seen.add(txt)
            elig.append((r[0], lsyl, txt))
        if len(elig) < 2:
            continue
        elig.sort(key=lambda x: (x[0], x[1], x[2]))
        ce0, l0, t0 = elig[0]
        n_win += 1
        for _, ls, txt in elig:
            n_cand[ls] += 1
            if truth.startswith(txt):
                n_cand_ok[ls] += 1
        ok0 = truth.startswith(t0)
        rank_top[l0] += 1
        if ok0:
            rank_top_ok[l0] += 1
            top_ok_syl[l0] += 1
        # 最长正确前缀长度
        best = 0
        for _, ls, txt in elig:
            if ls > best and truth.startswith(txt):
                best = ls
        if best:
            best_ce_long[best] += 1
        if ok0 and best > l0:
            long_lost += 1
            long_lost_win += 1
    print(f"windows={n_win}")
    print("CE 首选长度分布（窗）：")
    for k in sorted(rank_top):
        print(f"  L={k}: {rank_top[k]:6d}  正确 {rank_top_ok[k]:6d} "
              f"({100*rank_top_ok[k]/rank_top[k]:.2f}%)")
    print("前缀合格候选（行）按长度：")
    for k in sorted(n_cand):
        print(f"  L={k}: {n_cand[k]:8d}  正确 {n_cand_ok[k]:8d} "
              f"({100*n_cand_ok[k]/n_cand[k]:.3f}%)")
    print(f"首选正确但存在更长正确前缀的窗：{long_lost} "
          f"({100*long_lost/max(n_win,1):.2f}%)")
    print("每窗最长正确前缀长度：", dict(sorted(best_ce_long.items())))


if __name__ == "__main__":
    main()
