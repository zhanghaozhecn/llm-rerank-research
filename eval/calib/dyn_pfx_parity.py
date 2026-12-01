#!/usr/bin/env python3
"""动态前缀 C++ / 训练侧特征对拍（2026-12-01）。

输入 = 源码版 filter 的导出（RIME_LLM_PREFIX_DYN_DUMP=<文件>）：
  dynraw: <code>|<seg_start>|<seg_end>|<eff_chars>|<n_pool>|win=...
          |pool=<i:text:start:end:type,ce1,ce2,ce3;...>
          |gen=<text~score~lead~lead_end;...>
  dynpfx: <code>\t<t_end>\t<text>\t<q>\t<x1..x59>
本脚本用**训练侧同一个 build_window**（win_override = 生产窗）重算 59 维，
逐特征比对（相对误差 > 1e-6 记为不一致），并汇总每个特征的不一致窗数。

跑法：python eval/calib/dyn_pfx_parity.py <dump 文件> [--max N]
"""
import argparse
import json
import sys
from collections import Counter, defaultdict

sys.path.insert(0, "eval/calib")
sys.path.insert(0, "eval/lib")
sys.stdout.reconfigure(encoding="utf-8")
import prefix_dyn_gate as G  # noqa: E402
import prefix_confirm_model as M  # noqa: E402


def parse(path):
    raws, pfx = [], defaultdict(list)
    cur = None
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        if line.startswith("dynraw: "):
            cur = line[len("dynraw: "):]
            raws.append(cur)
        elif line.startswith("dynpfx: "):
            f = line[len("dynpfx: "):].split("\t")
            if len(f) < 4 or cur is None:
                continue
            code, t_end, text, q = f[0], int(f[1]), f[2], float(f[3])
            xs = [float(v) for v in f[4:4 + len(G.FEATS_ALL)]]
            if len(xs) != len(G.FEATS_ALL):
                continue
            pfx[cur].append((t_end, text, q, xs))
    return raws, pfx


def parse_raw(raw):
    parts = raw.split("|")
    code, seg0, seg1, eff, npool = parts[0], int(parts[1]), int(parts[2]), \
        int(parts[3]), int(parts[4])
    win = [int(x) for x in parts[5][len("win="):].split(",") if x]
    pool = []
    body = parts[6][len("pool="):]
    byidx = {}
    for ent in body.split(";"):
        if not ent:
            continue
        i, text, st, en, tail = ent.split(":")
        typ, ce1, ce2, ce3 = tail.split(",")
        byidx[int(i)] = (text, int(st), int(en), 0.0, typ,
                         [float(ce1), float(ce2), float(ce3)])
    n = max(byidx) + 1 if byidx else 0
    for i in range(n):
        if i in byidx:
            text, st, en, q0, typ, _ = byidx[i]
            pool.append([text, st, en, q0, typ])
        else:
            pool.append(["", 0, 0, 0.0, "phrase"])
    gen = []
    gbody = parts[7][len("gen="):] if len(parts) > 7 else ""
    for ent in gbody.split(";"):
        if not ent:
            continue
        text, score, lead, le = ent.split("~")
        gen.append({"text": text, "score": float(score), "lead": lead,
                    "lead_end": int(le)})
    gen.sort(key=lambda x: -x["score"])
    ced = {}
    for i, v in byidx.items():
        text = v[0]
        comps = v[5]
        ntok = sum(1 for c in comps if c is not None and c > -1e8)
        if ntok:
            ced[text] = (comps, ntok)
    return dict(code=code, seg0=seg0, seg1=seg1, eff=eff, npool=npool,
                win=win, pool=pool, gen=gen, ced=ced)


def load_words():
    """eval/lgb/prefix_dyn_words.tsv（词\tlog1p 频）→ 词典特征表。"""
    p = G.OUT_LGB / "prefix_dyn_words.tsv"
    if not p.exists():
        print(f"[parity] 缺词表 {p}（in_dict/dict_lf 会按全 0 比对）")
        return None
    out = {}
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) == 2:
                out[f[0]] = float(f[1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args()
    words = load_words()
    raws, pfx = parse(a.path)
    print(f"[parity] dynraw {len(raws)} 行 / 有特征窗 {len(pfx)} / "
          f"词表 {0 if words is None else len(words)}")
    bad = Counter()
    bad_ex = {}
    n_cmp = 0
    n_win = 0
    rows_seen = 0
    for raw in raws:
        key = raw
        recs = pfx.get(key)
        if not recs:
            continue
        r = parse_raw(raw)
        w = dict(wid="P", sid="P", code=r["code"], ctx="",
                 text="", m=0, dyn=False)
        win = [i for i in r["win"] if i < len(r["pool"])]
        if len(win) < 2:
            continue
        rows, why, _ = G.build_window(w, r["pool"], r["gen"], r["ced"],
                                      M.char_freq(), win_override=win,
                                      dict_map=words)
        if why:
            print(f"[skip] code={r['code']} why={why}")
            continue
        by_text = {}
        for row in rows:
            by_text[(row["f"]["t_end"], row["lead"])] = row
        n_win += 1
        for t_end, text, q, xs in recs:
            row = by_text.get((t_end, text))
            if row is None:
                bad["__missing_row__"] += 1
                bad_ex["__missing_row__"] = (r["code"], t_end, text)
                continue
            pred = [row["f"].get(c, row["g"].get(c, 0.0))
                    for c in G.FEATS_ALL]
            # ctx_len 在 C++ 用有效上文（ctx+已确认前缀），训练侧是窗 ctx
            for k, (c, pv, cv) in enumerate(zip(G.FEATS_ALL, pred, xs)):
                n_cmp += 1
                if c == "ctx_len":
                    continue
                if abs(pv - cv) > 1e-6 * max(1.0, abs(pv), abs(cv)):
                    bad[c] += 1
                    if c not in bad_ex:
                        bad_ex[c] = (r["code"], text, pv, cv)
        rows_seen += len(recs)
        if a.max and n_win >= a.max:
            break
    print(f"[parity] 比对窗 {n_win} / 候选行 {rows_seen} / 特征值 {n_cmp}")
    if not bad:
        print(f"[parity] OK：{len(G.FEATS_ALL)} 维全部一致")
    else:
        print(f"[parity] 不一致特征 {len(bad)} 个：")
        for c, n in bad.most_common():
            print(f"  {c}: {n} 次  e.g. {bad_ex.get(c)}")


if __name__ == "__main__":
    main()
