#!/usr/bin/env python3
"""候选侧动态前缀门（2026-12-01）。

背景：原生 sentence 的 lead 是万象长词（今天天气 4 音节），按 lead 训练/
守卫后 class 行只剩 15。用户定案：lead 不必是 ngram 的 gram，可以是**动态
前缀**——取窗口候选文本 t 与 top-20 句子前缀匹配，P(t) = 以 t 开头的句子
质量份额（softmax 归一）。

「短词 CE 高、更容易排前面」的处理（本脚本的决策口径）：
  * **不用 CE 序挑确认目标**（CE 求和天然偏短）；CE 只作特征。
  * 每个候选前缀用模型输出 q(t) = P(真值以 t 开头 | 窗口特征)，q 是逐候选
    校准概率（长度 L 是特征之一，模型自己学长度偏置）。
  * 决策 = **q ≥ τ 的候选里取最长**（同长取 q 大）。理由：确认正确时，
    长前缀与短前缀按键成本相同（都是一个空格），但长前缀吃掉更多输入、
    把剩下的歧义变小 → 正确时长前缀弱占优；而错误时两者都要退格，代价
    由长度决定、已由 q 的校准吸收。τ 按 big 单域 K=5 净键口径扫。

数据：eval/prefix_big/{windows.jsonl,cands64.json,sentences.jsonl} +
      eval/ce_mnn_q8_0/results.jsonl + gen.tsv（原生 sentence）。

特征 = `FEATS_BASE`（59：旧 40 + ss12 + 7 候选侧）+ `FEATS_NEW`（17：
句首词边界 / 候选间相对量 / 长度归一化 / 词典词性）= `FEATS_ALL`（76）。

跑法（研究库根目录）：
  python eval/calib/prefix_dyn_gate.py build [--limit N] [--dict <dict.yaml>]
  python eval/calib/prefix_dyn_gate.py train
  python eval/calib/prefix_dyn_gate.py export [--tau 0.9]

`build` 的 `--dict` 缺省读 env `RIME_WANXIANG_DICT`；给了才带 `in_dict`/`dict_lf`
（词表 top `--dict-top`，默认 20000）。`export` 不给 dict 时复用
`eval/lgb/prefix_dyn_words.tsv`，保证导出模型自带同一份词表。
"""
import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, "eval/calib")
sys.path.insert(0, "eval/lib")
sys.stdout.reconfigure(encoding="utf-8")
import luna_mixed_lib as L            # noqa: E402
import prefix_confirm_model as M      # noqa: E402

KCE = (1.0, 1.10, 0.60)
ROWS = L.EVAL / "prefix_dyn_rows_big.jsonl"
OUT_LGB = L.EVAL / "lgb"

FEATS_BASE = [
    # ── 组句侧（锚 = 候选 t）──
    "p", "logit_p", "d", "top_score", "n_leads", "cnt_t", "n_gen",
    "st", "tl", "srem", "t_end", "t_chars_cov",
    # ── 窗口 / CE ──
    "wm", "n_window", "n_pool", "code_len", "ctx_len",
    "ce1", "ce2", "ce3", "ce_w", "ntok", "chars_per_tok", "ce_per_tok",
    "ce_per_char", "multi_tok",
    "ce1_r2", "ce_w_r2", "ntok_r2", "ce_per_tok_r2", "ntok_gap",
    "ce1_per_char", "r2_chars", "r2_single", "ce1_gap",
    "n_single", "n_same_span", "single_ratio", "char_freq", "char_freq_mean",
    # ── 候选侧新增（长度 / 前缀结构）──
    "l_syl", "t_rank_ce", "n_elig", "is_longest", "support_share",
    "p_ratio", "rem_syl",
] + M.DIST_SS

# ── 2026-12-01 新增 17 维（输入换成候选侧 t 后补的三类量；C++/lua 同构）──
# ① 句首词边界（原生句 lead/lead_end）：t 落在首词内部 vs 跨过首词
# ② 候选间相对位置（p 的窗口名次 / 更长候选的 p / 份额 / 熵）
# ③ 长度归一化质量（p^(1/L)、长度位置）
# ④ 词典词性（t 是不是一个词；可分发的 top-N 词表，已量过 top20k 足够）
FEATS_NEW = [
    "le_ge_p", "le_lt_p", "le_ge_n", "sw_gap", "is_best_lead",
    "p_rank", "n_longer", "p_max_longer", "p_gap_long", "p_argmax",
    "p_ce_gap", "p_share", "p_ent", "p_norm", "tl_ratio",
    "in_dict", "dict_lf",
]
FEATS_ALL = FEATS_BASE + FEATS_NEW


# ── CE ───────────────────────────────────────────────────────────────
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


def window_ced(ctx, pool, ce):
    d = {}
    for ln, sid in L.ce_lines(ctx, [c[0] for c in pool], k_pool=64):
        rr = ce.get(sid)
        if not rr:
            continue
        for t in ln["cands"]:
            if t in rr and rr[t][0] is not None:
                d[t] = rr[t]
    return d


# ── 组句前缀质量表（≤20 条句子 → 前缀 → 质量/计数/最优句长）──────────
def gen_prefix_table(gs):
    """gs = [{score, lead, lead_end, text}] → 前缀统计。

    mass[t]   = Σ exp(score−mx)（以 t 开头的句子）
    cnt[t]    = 句子条数
    best[t]   = 最高分句子文本（决定 st = 字符数 = 覆盖音节数）
    """
    mx = max(x["score"] for x in gs)
    mass, cnt, best = defaultdict(float), Counter(), {}
    tot = 0.0
    for x in gs:
        w = math.exp(x["score"] - mx)
        tot += w
        txt = x["text"]
        for k in range(1, len(txt) + 1):
            p = txt[:k]
            mass[p] += w
            cnt[p] += 1
            if p not in best:
                best[p] = txt
    return mx, tot, mass, cnt, best


# ── 一窗 → 候选行 ───────────────────────────────────────────────────
def build_window(w, pool, gs, ced, cfreq, win_override=None,
                 dict_map=None):
    code, truth = w["code"], w["text"]
    n = len(code)
    summ = dict(wid=w["wid"], sid=w["sid"], truth=truth, n_elig=0, max_l=0,
                fire_old=False, ok_old=False, l_old=0, p_old=0.0)
    if n < 4:
        return [], "code_short", summ
    gshow = gs[0]["text"] if gs else None
    usable = [i for i, c in enumerate(pool) if c[0] != gshow]
    # 生产准入：层1 序扫描（冷账本 = 引擎序），1-token 免费、多 token 花
    # min(ntok,3)-1，预算 12（与 llm_filter 的 ce_budget 同口径）
    win, budget = [], 12
    if win_override is not None:
        # 对拍用：直接给生产窗（C++ order），跳过预算模拟
        win = [i for i in win_override if i < len(pool)]
    else:
        for i in usable:
            r = ce_parts(ced.get(pool[i][0]))
            if r is None:
                continue
            nt = r[2]
            cost = 0 if nt <= 1 else min(nt, 3) - 1
            if cost <= budget:
                win.append(i)
                budget -= cost
    if len(win) < 2:
        return [], "win_lt2", summ
    cew, ce1v, ntok = {}, {}, {}
    for i in win:
        r = ce_parts(ced.get(pool[i][0]))
        cew[i], ce1v[i], ntok[i] = r
    ceord = sorted(win, key=lambda i: (cew[i], i))
    mx, tot, pmass, pcnt, pbest = gen_prefix_table(gs)
    # 旧规则对照（部署口径的结构触发域，不含模型/τ）：lead 质量 ≥0.95 ∧ lead
    # 在窗内 [0,le) ∧ 同字数档 CE 首选 ∧ 剩余 ≥2 音节
    lead_old, p_old, le_old, txt_old, _d = M.lead_stats(gs)
    summ["p_old"] = p_old
    if p_old >= 0.95 and le_old < n and txt_old and le_old > 0:
        i_old = next((i for i in win
                      if pool[i][0] == lead_old and pool[i][1] == 0
                      and pool[i][2] == le_old), None)
        sr_old = len(txt_old) - len(lead_old)
        if i_old is not None and sr_old >= 2:
            ls = len(lead_old) == 1
            cf = next((j for j in ceord
                       if (len(pool[j][0]) == 1) == ls), None)
            if cf == i_old:
                summ.update(fire_old=True,
                            ok_old=bool(truth.startswith(lead_old)),
                            l_old=len(lead_old))


    def is_elig(i):
        txt, st, en = pool[i][0], pool[i][1], pool[i][2]
        typ = pool[i][4] if len(pool[i]) > 4 else "phrase"
        if st != 0 or en <= 0 or en >= n:
            return False
        if typ in ("sentence", "completion"):
            return False
        if len(txt) < 2:            # 单字确认低价值、误差高 → 不参与
            return False
        return True

    elig = []
    for i in win:
        txt = pool[i][0]
        if not is_elig(i):
            continue
        # 剩余音节守卫：以组句句长（字符 = 音节）为口径
        bt = pbest.get(txt)
        if bt is not None:
            rem = len(bt) - len(txt)
        else:
            rem = (max((len(x["text"]) for x in gs), default=0)
                   - len(txt))
        if rem < 2:
            continue
        elig.append(i)
    if not elig:
        return [], "no_elig", summ
    max_l = max(len(pool[i][0]) for i in elig)
    summ["n_elig"] = len(elig)
    summ["max_l"] = max_l

    rows = []
    # 2026-12-01 修：n_single / n_pool 用**窗口**口径（生产 order）——训练侧
    # 的 64 池恒 64、生产收集池 ~30，池口径会造成分布偏移
    n_single = sum(1 for i in win if len(pool[i][0]) == 1)
    n_win_pool = len(win)
    max_sent = max((len(x["text"]) for x in gs), default=0)
    for rank_ce, i in enumerate(ceord):
        if i not in elig:
            continue
        txt, st_, en = pool[i][0], pool[i][1], pool[i][2]
        tl = len(txt)
        t_end = en
        bt = pbest.get(txt)
        stx = len(bt) if bt is not None else max_sent
        srem = stx - tl
        p_t = pmass.get(txt, 0.0) / tot if tot else 0.0
        cnt_t = pcnt.get(txt, 0)
        # d = 最高分句 − 不以 t 开头的最高分句
        best_other = -1e308
        for x in gs:
            if not x["text"].startswith(txt) and x["score"] > best_other:
                best_other = x["score"]
        dv = (mx - best_other) if best_other > -1e307 else 30.0
        dv = min(dv, 40.0)
        top_score = min(-mx, 60.0) if mx > -1e307 else 60.0
        # 窗口 CE 分布特征（锚 = t）
        lead_ce, lead_ce1, lead_nt = cew[i], ce1v[i], ntok[i]
        r2i = next((j for j in ceord if pool[j][0] != txt), None)
        r2_ce = cew[r2i] if r2i is not None else 0.0
        r2_ce1 = ce1v.get(r2i, -1.0) if r2i is not None else -1.0
        r2_chars = len(pool[r2i][0]) if r2i is not None else 0
        wm = (r2_ce - lead_ce) if r2i is not None else 0.0
        n_same_span = sum(1 for j in win if pool[j][2] == en)
        cf_min = min((cfreq.get(ch, -13.0) for ch in txt), default=-13.0)
        cf_mean = sum(cfreq.get(ch, -13.0) for ch in txt) / max(tl, 1)
        comps = ced.get(txt)[0] or []

        def comp(k):
            return (comps[k] if len(comps) > k and comps[k] is not None
                    and comps[k] > -1e8 else -1.0)

        f = dict(
            p=p_t, logit_p=math.log(max(p_t, 1e-6) /
                                    max(1 - p_t, 1e-6)),
            d=dv, top_score=top_score,
            n_leads=len({x["lead"] for x in gs}),
            cnt_t=cnt_t, n_gen=len(gs), st=stx, tl=tl, srem=srem,
            t_end=t_end, t_chars_cov=tl / max(t_end, 1),
            wm=wm, n_window=len(ceord), n_pool=n_win_pool, code_len=n,
            ctx_len=len(w["ctx"]),
            ce1=comp(0), ce2=comp(1), ce3=comp(2),
            ce_w=lead_ce, ntok=lead_nt,
            chars_per_tok=tl / max(lead_nt, 1),
            ce_per_tok=lead_ce / max(lead_nt, 1),
            ce_per_char=lead_ce / max(tl, 1),
            multi_tok=1.0 if lead_nt > 1 else 0.0,
            ce1_r2=r2_ce1, ce_w_r2=r2_ce,
            ntok_r2=ntok.get(r2i, 0) if r2i is not None else 0,
            ce_per_tok_r2=(r2_ce / max(ntok.get(r2i, 1), 1)
                           if r2i is not None else 0.0),
            ntok_gap=((ntok.get(r2i, 0) - lead_nt)
                      if r2i is not None else 0),
            ce1_per_char=(lead_ce1 / max(tl, 1)
                          if lead_ce1 is not None else -1.0),
            r2_chars=r2_chars,
            r2_single=1.0 if r2_chars == 1 else 0.0,
            ce1_gap=((r2_ce1 - lead_ce1) if (r2i is not None
                                             and lead_ce1 is not None
                                             and r2_ce1 is not None
                                             and r2_ce1 >= 0.0) else 0.0),
            n_single=n_single, n_same_span=n_same_span,
            single_ratio=n_single / max(n_win_pool, 1),
            char_freq=cf_min, char_freq_mean=cf_mean,
            l_syl=float(tl), t_rank_ce=float(rank_ce),
            n_elig=float(len(elig)),
            is_longest=1.0 if tl == max_l else 0.0,
            support_share=cnt_t / max(len(gs), 1),
            p_ratio=(pmass.get(txt, 0.0) /
                     pmass.get(txt[:-1], 1e-12)
                     if len(txt) > 1 and pmass.get(txt[:-1], 0.0) > 0.0
                     else 0.0),
            rem_syl=float(srem),
        )
        g = ss_feats(ceord, pool, cew, ce1v, i, lead_ce, en, n_window=len(ceord))
        rows.append(dict(wid=w["wid"], sid=w["sid"], tag="big",
                         ok=bool(truth.startswith(txt)), lead=txt,
                         text=truth, m=w["m"], l_syl=tl,
                         f=f, g=g))
    aug_window(rows, gs, dict_map)
    return rows, None, summ


# ── 17 维新特征（一窗内后处理；C++/lua 同构）──────────────────────────
def fnv1a32(s):
    h = 2166136261
    for b in s.encode("utf-8"):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def load_word_table(path, top=20000):
    """Rime dict.yaml → {词: log1p(累计频)}，只留频次最高的 top 个（可分发）。

    截断实验（2026-12-01）：top20k 与全量 2.18M 词表的增益相同（τ=0.94 K=5
    9,890 vs 9,895），所以分发用 top20k，表 20k 项（C++ 8B/项、lua 哈希键）。
    """
    acc = {}
    started = False
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not started:
                if line.startswith("..."):
                    started = True
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 3:
                continue
            try:
                w = int(float(f[2]))
            except ValueError:
                continue
            acc[f[0]] = acc.get(f[0], 0) + w
    top_items = sorted(acc.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
    out, seen = {}, set()
    for word, w in top_items:      # 哈希去重：两侧同样「先到先得」
        h = fnv1a32(word)
        if h in seen:
            continue
        seen.add(h)
        out[word] = math.log1p(w)
    return out


def aug_window(rows, gs, dict_map=None):
    """补 17 维（rows 必须同属一窗；就地修改 f）。"""
    if not rows:
        return rows
    max_l = max(r["l_syl"] for r in rows)
    ps = [r["f"]["p"] for r in rows]
    psum = sum(ps)
    ptot = psum if psum > 0 else 1.0
    p_max = max(ps)
    p_long = max(r["f"]["p"] for r in rows if r["l_syl"] == max_l)
    ent = 0.0
    for v in ps:
        q = v / ptot
        if q > 0:
            ent -= q * math.log(q)
    mx = max((x["score"] for x in gs), default=0.0)
    tot = 0.0
    for x in gs:
        tot += math.exp(x["score"] - mx)
    for r in rows:
        f = r["f"]
        p, L = f["p"], r["l_syl"]
        longer = [x["f"]["p"] for x in rows if x["l_syl"] > L]
        f["p_rank"] = float(sum(1 for v in ps if v > p))
        f["n_longer"] = float(len(longer))
        f["p_max_longer"] = max(longer) if longer else 0.0
        f["p_gap_long"] = p_long - p
        f["p_argmax"] = 1.0 if p >= p_max - 1e-15 else 0.0
        f["p_ce_gap"] = f["p_rank"] - f["t_rank_ce"]
        f["p_share"] = p / ptot
        f["p_ent"] = ent
        f["p_norm"] = p ** (1.0 / max(L, 1)) if p > 0 else 0.0
        f["tl_ratio"] = L / max(max_l, 1)
        # 句首词边界
        t = r["lead"]
        t_end = int(f["t_end"])
        le_ge = le_lt = 0.0
        n_ge = 0
        best = None
        for x in gs:
            if not x["text"].startswith(t):
                continue
            if best is None or x["score"] > best["score"]:
                best = x
            if x["lead_end"] >= t_end:
                le_ge += math.exp(x["score"] - mx)
                n_ge += 1
            else:
                le_lt += math.exp(x["score"] - mx)
        f["le_ge_p"] = le_ge / tot if tot else 0.0
        f["le_lt_p"] = le_lt / tot if tot else 0.0
        f["le_ge_n"] = n_ge / max(len(gs), 1)
        f["sw_gap"] = float(t_end - best["lead_end"]) if best else 0.0
        f["is_best_lead"] = (1.0 if (best is not None
                                     and best["lead"] == t) else 0.0)
        # 词典词性
        lf = (dict_map or {}).get(t)
        f["in_dict"] = 1.0 if lf is not None else 0.0
        f["dict_lf"] = lf if lf is not None else 0.0
    return rows


def ss_feats(ceord, pool, cew, ce1v, lead_i, lead_ce, le, n_window):
    """ss12（与研究侧 dist_feats / 生产同构；锚 = 候选 t）。"""
    S = []
    for i in ceord:
        if pool[i][2] != le:
            continue
        v1 = ce1v.get(i)
        S.append(dict(ce=cew[i], ce1=v1 if v1 is not None else 0.0,
                      is_lead=(i == lead_i), has1=v1 is not None,
                      txt=pool[i][0]))
    if not any(x["is_lead"] for x in S):
        S.append(dict(ce=lead_ce, ce1=ce1v.get(lead_i) or 0.0,
                      is_lead=True, has1=ce1v.get(lead_i) is not None,
                      txt=pool[lead_i][0]))
    S.sort(key=lambda x: (x["ce"], x["txt"]))
    out = dict(ss_n=float(len(S)), ss_lead_rank_w=0.0, ss_lead_rank_1=0.0,
               ss_wgap=0.0, ss_1gap=0.0, ss_ent=0.0, ss_pmass=1.0,
               ss_range=0.0, ss_top2gap=0.0, ss_best_is_lead=1.0,
               ss_near=0.0, ss_gap_ratio=0.0)
    if n_window >= 2 and S:
        pos = next(k for k, x in enumerate(S) if x["is_lead"])
        mn, mx = S[0]["ce"], S[-1]["ce"]
        near = sum(1 for x in S if x["ce"] <= lead_ce + 1.0)
        arr = np.array([x["ce"] for x in S])
        ws = np.exp(-(arr - mn))
        pmass = ws[pos] / ws.sum()
        ent = float(-(ws / ws.sum() * np.log(ws / ws.sum() + 1e-12)).sum())
        wgap = (S[1]["ce"] - lead_ce) if len(S) > 1 else 0.0
        cs = [k for k, x in enumerate(S) if x["has1"]]
        cs.sort(key=lambda k: (S[k]["ce1"], S[k]["txt"]))
        lead_c = next((t for t, k in enumerate(cs) if S[k]["is_lead"]), None)
        out.update(ss_n=float(len(S)), ss_lead_rank_w=float(pos),
                   ss_wgap=float(wgap), ss_ent=ent,
                   ss_pmass=float(pmass), ss_range=float(mx - mn),
                   ss_top2gap=float(S[1]["ce"] - S[0]["ce"]
                                    if len(S) > 1 else 0.0),
                   ss_best_is_lead=1.0 if pos == 0 else 0.0,
                   ss_near=float(near),
                   ss_gap_ratio=float(wgap / (mx - mn + 1e-6)))
        if lead_c is not None:
            out["ss_lead_rank_1"] = float(lead_c)
            out["ss_1gap"] = (S[cs[1]]["ce1"] - S[cs[lead_c]]["ce1"]
                              if len(cs) > 1 else 0.0)
    return out


# ── build ────────────────────────────────────────────────────────────
def build(limit=None, dict_path=None, dict_top=20000):
    cfreq = M.char_freq()
    dict_map = load_word_table(dict_path, dict_top) if dict_path else None
    print(f"[build] 词典 {'-（无，词典特征置 0）' if dict_map is None else len(dict_map)}",
          flush=True)
    cands = json.load(open(L.EVAL / "prefix_big" / "cands64.json",
                           encoding="utf-8"))
    gen = M.load_gen_map(L.EVAL / "prefix_big" / "gen.tsv")
    ce = L.load_ce("eval/ce_mnn_q8_0/results.jsonl")
    print(f"[load] gen wid={len(gen)} ce={len(ce)} cands={len(cands)}",
          flush=True)
    nw, nrow, miss = 0, 0, Counter()
    wpath = ROWS.with_name("prefix_dyn_windows_big.jsonl")
    with open(ROWS, "w", encoding="utf-8") as out, \
            open(wpath, "w", encoding="utf-8") as wout:
        for w in L.jsonl_iter(L.EVAL / "prefix_big" / "windows.jsonl"):
            if w.get("dyn"):
                continue
            gs = gen.get(w["wid"])
            if not gs:
                miss["gen"] += 1
                continue
            pool = cands.get(w["code"])
            if not pool or len(pool) < 2:
                miss["pool"] += 1
                continue
            rows, why, summ = build_window(
                w, pool, gs, window_ced(w["ctx"], pool, ce), cfreq,
                dict_map=dict_map)
            if why:
                miss[why] += 1
                continue
            wout.write(json.dumps(summ, ensure_ascii=False) + "\n")
            for r in rows:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
            nw += 1
            nrow += len(rows)
            if limit and nw >= limit:
                break
    print(f"[build] windows={nw} rows={nrow} miss={dict(miss)}")
    print(f"[build] → {ROWS}")


# ── train / eval ─────────────────────────────────────────────────────
PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=15,
              min_child_samples=60, subsample=0.9, subsample_freq=1,
              colsample_bytree=0.8, reg_lambda=1.0, random_state=7,
              verbose=-1)


def load_rows(path=None):
    rows = [json.loads(l) for l in open(path or ROWS, encoding="utf-8")]
    return rows


def feats_of(r):
    return [r["f"].get(c, r["g"].get(c, 0.0)) for c in FEATS_ALL]


def oof_scores(rows, folds=2):
    import lightgbm as lgb
    X = np.array([feats_of(r) for r in rows], float)
    y = np.array([1 if r["ok"] else 0 for r in rows])
    grp = np.array([int(r["sid"][-1], 16) % folds for r in rows])
    oof = np.zeros(len(rows))
    for g in range(folds):
        ite = grp == g
        itr = ~ite
        clf = lgb.LGBMClassifier(**PARAMS).fit(X[itr], y[itr])
        oof[ite] = clf.predict_proba(X[ite])[:, 1]
    return oof, y


def decide(rows, score, tau, rule=None, use_gain=False, kappa=5.0):
    """每窗决策。rule = (q, L) → 是否放行；缺省 q ≥ τ。

    use_gain=False：放行者里取最长（同长取 q 大）。
    use_gain=True ：放行者里取期望净键最大（q·(L−1) − (1−q)·κ·L）。
    → (ok, bad, confirmed, lens)
    """
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[r["wid"]].append(i)
    ok = bad = confirmed = 0
    lens = Counter()
    for wid, idxs in by.items():
        best = None
        for i in idxs:
            q = score[i]
            L = rows[i]["l_syl"]
            if rule is not None:
                if not rule(q, L):
                    continue
            elif use_gain:
                if q * (L - 1.0) - (1.0 - q) * kappa * L <= 0.0:
                    continue
            elif q < tau:
                continue
            if use_gain:
                key = (q * (L - 1.0) - (1.0 - q) * kappa * L, L, q)
            else:
                key = (L, q)
            if best is None or key > best[0]:
                best = (key, i)
        if best is None:
            continue
        confirmed += 1
        r = rows[best[1]]
        lens[r["l_syl"]] += 1
        if r["ok"]:
            ok += 1
        else:
            bad += 1
    return ok, bad, confirmed, lens


def train_eval(limit=None):
    rows = load_rows()
    print(f"[train] 行 {len(rows)} / 特征 {len(FEATS_ALL)}")
    oof, y = oof_scores(rows)
    print(f"[train] OOF AUC ≈ 参考；正例 {int(y.sum())} "
          f"({100*y.mean():.2f}%)")
    from sklearn.metrics import roc_auc_score
    print(f"[train] AUC = {roc_auc_score(y, oof):.4f}")
    nwin = len({r["wid"] for r in rows})
    print(f"[train] 窗 {nwin}；候选/窗 {len(rows)/max(nwin,1):.2f}")
    print("τ     确认窗  覆盖%   精度%   错   L分布                K=5净键")
    for tau in (0.70, 0.80, 0.85, 0.88, 0.90, 0.903, 0.92, 0.94, 0.95,
                0.96, 0.97, 0.98, 0.99):
        ok, bad, conf, lens = decide(rows, oof, tau)
        ld = " ".join(f"{k}:{v}" for k, v in sorted(lens.items()))
        print(f"{tau:5.3f} {conf:7d} {100*conf/nwin:6.1f} "
              f"{100*ok/max(ok+bad,1):7.2f} {bad:5d}  {ld:<18} "
              f"{ok-5*bad:8d}")
    # 分长度候选精度（行级）
    print("\n行级：长度档 候选数 正例 正例率 @q≥0.9 确认数 精度")
    for l in range(2, 8):
        idx = [i for i, r in enumerate(rows) if r["l_syl"] == l]
        if not idx:
            continue
        pos = sum(1 for i in idx if rows[i]["ok"])
        sel = [i for i in idx if oof[i] >= 0.9]
        oksel = sum(1 for i in sel if rows[i]["ok"])
        print(f"  L={l}: n={len(idx):7d} pos={pos:6d} "
              f"({100*pos/len(idx):5.2f}%)  确认={len(sel):6d} "
              f"精度={100*oksel/max(len(sel),1):6.2f}%")
    # 长度分档阈值 / 期望收益两种决策规则
    print("\n规则变体（窗级）：")
    print("rule                                   确认窗 覆盖%  精度%  错  K=5")
    for tau0, delta in ((0.94, 0.0), (0.94, 0.02), (0.94, 0.03),
                        (0.95, 0.03), (0.96, 0.04)):
        rule = (lambda q, L, t0=tau0, d=delta: q >= t0 - d * (L - 2))
        ok, bad, conf, lens = decide(rows, oof, 0.0, rule=rule)
        tag = f"tier τ0={tau0} δ={delta}"
        print(f"{tag:<38} {conf:6d} {100*conf/nwin:6.1f} "
              f"{100*ok/max(ok+bad,1):6.2f} {bad:5d} {ok-5*bad:7d}")
    for kappa in (1.0, 3.0, 5.0):
        ok, bad, conf, lens = decide(rows, oof, 0.0, use_gain=True,
                                     kappa=kappa)
        tag = f"gain argmax κ={kappa}"
        print(f"{tag:<38} {conf:6d} {100*conf/nwin:6.1f} "
              f"{100*ok/max(ok+bad,1):6.2f} {bad:5d} {ok-5*bad:7d}")
        ld = " ".join(f"{k}:{v}" for k, v in sorted(lens.items()))
        print(f"{'':<38} L分布 {ld}")
    # 对照：CE 序最靠前的合格候选（短词优先基线，不叠模型）
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[r["wid"]].append(i)
    ok_top = 0
    for wid, idxs in by.items():
        i = min(idxs, key=lambda k: rows[k]["f"]["t_rank_ce"])
        ok_top += 1 if rows[i]["ok"] else 0
    print(f"\n对照 CE 序最靠前合格候选（短词基线）：窗 {len(by)}，正确 "
          f"{ok_top} ({100*ok_top/max(len(by),1):.2f}%)")
    # 对照：每窗最长档里 CE 最靠前者（无门，上界参考）
    ok_long = n_long = 0
    long_lens = Counter()
    for wid, idxs in by.items():
        ml = max(rows[k]["l_syl"] for k in idxs)
        cand = [k for k in idxs if rows[k]["l_syl"] == ml]
        i = min(cand, key=lambda k: rows[k]["f"]["t_rank_ce"])
        n_long += 1
        long_lens[ml] += 1
        ok_long += 1 if rows[i]["ok"] else 0
    print(f"对照 每窗最长档首选（无门上界）：窗 {n_long}，正确 {ok_long} "
          f"({100*ok_long/max(n_long,1):.2f}%)  L分布 "
          + " ".join(f"{k}:{v}" for k, v in sorted(long_lens.items())))
    # 对照：旧结构规则（原生 lead，P≥0.95 + 同字数档 CE 首选 + 守卫）
    wpath = ROWS.with_name("prefix_dyn_windows_big.jsonl")
    if wpath.exists():
        wsum = [json.loads(l) for l in open(wpath, encoding="utf-8")]
        fire = [s for s in wsum if s["fire_old"]]
        ok_old = sum(1 for s in fire if s["ok_old"])
        ll = Counter(s["l_old"] for s in fire)
        print(f"对照 旧结构规则：窗 {len(wsum)}，触发 {len(fire)} "
              f"({100*len(fire)/max(len(wsum),1):.1f}%)，精度 "
              f"{100*ok_old/max(len(fire),1):.2f}%，K=5 "
              f"{ok_old-5*(len(fire)-ok_old)}，L分布 "
              + " ".join(f"{k}:{v}" for k, v in sorted(ll.items())))
        f2 = [s for s in fire if s["l_old"] >= 2]
        ok2 = sum(1 for s in f2 if s["ok_old"])
        print(f"     其中 L≥2：触发 {len(f2)}，精度 "
              f"{100*ok2/max(len(f2),1):.2f}%，K=5 "
              f"{ok2-5*(len(f2)-ok2)}")
        for tau in (0.90, 0.92, 0.94, 0.95):
            ok, bad, conf, lens = decide(rows, oof, tau)
            print(f"     新规则 τ={tau:.2f}：触发 {conf} "
                  f"({100*conf/max(len(wsum),1):.1f}%)，精度 "
                  f"{100*ok/max(ok+bad,1):.2f}%，K=5 {ok-5*bad}")
        # 每句（sid）链式覆盖：一句内任一点确认即算覆盖
        bysd = defaultdict(list)
        for s in wsum:
            bysd[s["sid"]].append(s)
        print(f"\n句级：{len(bysd)} 句（每句窗数 "
              f"{len(wsum)/max(len(bysd),1):.1f}）")
        # τ=0.94 决策后每句确认窗数 / 行级长度分布
        for tau in (0.90, 0.94):
            ok, bad, conf, lens = decide(rows, oof, tau)
            print(f"  τ={tau:.2f} 决策 L 分布："
                  + " ".join(f"{k}:{v}" for k, v in sorted(lens.items())))
            print(f"          L≥3 占比 "
                  f"{100*sum(v for k, v in lens.items() if k >= 3)/max(conf,1):.1f}%")
        # 行级分长度精度 @ τ=0.94
        print("\n行级 @q≥0.94：")
        for l in range(2, 8):
            idx = [i for i, r in enumerate(rows) if r["l_syl"] == l]
            if not idx:
                continue
            sel = [i for i in idx if oof[i] >= 0.94]
            oksel = sum(1 for i in sel if rows[i]["ok"])
            print(f"  L={l}: 候选 {len(idx):7d} 入选 {len(sel):6d} "
                  f"精度 {100*oksel/max(len(sel),1):6.2f}%")
    return rows, oof


def export(tau, path=None, dict_path=None, dict_top=20000):
    import export_prefix_gate as EP
    rows = load_rows()
    import lightgbm as lgb
    X = np.array([feats_of(r) for r in rows], float)
    y = np.array([1 if r["ok"] else 0 for r in rows])
    clf = lgb.LGBMClassifier(**PARAMS).fit(X, y)
    trees = EP.dump_trees(clf)
    EP.DEP = FEATS_ALL                  # 复用导出器（它读模块级 DEP）
    # 确认参数量化（与插件 lua `%.9g` + 树的 `<=` 比较同构）：导出前把阈值
    # 按 9 位有效数字取整，使两侧「x <= t」判定逐位一致（x 本身也是 9 位）。
    for f, th, _lc, _rc, _v in trees:
        for i in range(len(th)):
            th[i] = float("%.9g" % th[i])
    # 词表：字典路径优先；没给就读已有 prefix_dyn_words.tsv（保证导出带词表）
    wp_in = os.path.join(path or OUT_LGB, "prefix_dyn_words.tsv")
    if not dict_path and os.path.exists(wp_in):
        with open(wp_in, encoding="utf-8") as fh:
            wm = {}
            for line in fh:
                f = line.rstrip("\n").split("\t")
                if len(f) == 2:
                    wm[f[0]] = float(f[1])
        dict_path, dict_top = wp_in, len(wm)
        print(f"[export] 复用已有词表 {wp_in}（{len(wm)} 词）")
    os.makedirs(path or OUT_LGB, exist_ok=True)
    lp = os.path.join(path or OUT_LGB, "prefix_dyn_gate_model.lua")
    hp = os.path.join(path or OUT_LGB, "prefix_dyn_gate_model.h")
    note = ("2026-12-01 候选侧动态前缀 76 维（big 单域、原生 sentence、"
            "MNN CE、词表 top%d）" % dict_top)
    words = None
    if dict_path:
        wm = load_word_table(dict_path, dict_top)
        words = sorted(wm.items(), key=lambda kv: kv[0])
        wt = os.path.join(path or OUT_LGB, "prefix_dyn_words.tsv")
        with open(wt, "w", encoding="utf-8", newline=chr(10)) as wf:
            for w, v in words:
                wf.write("%s\t%.17g" % (w, v) + chr(10))
        print(f"[export] 词表 {len(words)} → {wt}")
    EP.write_lua(lp, trees, tau, M.char_freq(), note, words=words)
    EP.write_h(hp, trees, tau, M.char_freq(), note, words=words,
               sym="kDynPrefix")
    print(f"[export] {lp} ({os.path.getsize(lp)/1024:.0f} KB)")
    print(f"[export] {hp} ({os.path.getsize(hp)/1024:.0f} KB)")
    print("[export] 特征顺序：" + ", ".join(FEATS_ALL))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "train", "export"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tau", type=float, default=0.9)
    ap.add_argument("--out", default="")
    ap.add_argument("--dict", default=os.environ.get("RIME_WANXIANG_DICT", ""),
                    help="Rime dict.yaml（词典词性特征；也可用 env "
                         "RIME_WANXIANG_DICT）")
    ap.add_argument("--dict-top", type=int, default=20000,
                    help="词表截断条数（分发规模；默认 20000）")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.limit or None, a.dict or None, a.dict_top)
    elif a.cmd == "train":
        train_eval(a.limit or None)
    else:
        export(a.tau, a.out or None, a.dict or None, a.dict_top)


if __name__ == "__main__":
    main()
