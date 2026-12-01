#!/usr/bin/env python3
"""前缀自动确认的总效果：组合区首词漏斗（2026-11-29）。

口径（用户 2026-11-29 定案）：
  * 单位 = **组合区首词**：一次组合只取 m=0 的窗（句首 m 字已确认 = 0）。
    后面词的窗是前面窗的平移，按窗统计会把同一句重复计数、置信区间虚窄。
  * 数据 = **wiki 大 cohort**（`prefix_big` 12,001 句）+ 现 0.6B 的 CE 缓存
    （`prefix_class_rows_budget64.jsonl` 已内嵌 53 特征；不用用户语料）。
  * 门 = 53 特征模型（τ 见 `--tau`）+ 硬条件：
    **有效上文 ≥4 字 ∧ 剩余≥2 音节 ∧ ta 族黑名单**；结构域同 span 首选已由
    cohort 预筛。**p≥0.5 不再设门**（进 53 特征由树模型判断）；**码长也不设门**
    （3 字母由剩余≥2 音节挡掉）。上下文 ≥1 token 是 CE 的计算条件（行集只有
    含 CE 的预算窗），不是门——2026-11-29 实测：删掉 ≥4 字下限后短上文窗
    精度低（<8 字档 OK/T 98.5%），99% 精度约束下触发量反而下降（−9），故加回。

漏斗：
  N   组合（wiki 句子）数
  M   首词有可判定窗的组合数（m=0 窗过结构预筛、有 CE、过预算窗）
  T   现行门触发（同一组合取**最早 L** 的窗，模拟逐键打字的第一枪）
  OK  触发且 lead == 真值首词

指标：
  总触发率 = T/Nc       用户视角：每打一个可确认组合，首词被自动确认的比例
  条件触发率 = T/M      规则视角：给了机会时敢不敢确认
  总精度   = OK/T
  总效果   = OK/Nc = 总触发率 × 总精度

Nc = N − guard（确认后剩余 <2 音节 / 整句一词 / 码长<4 全短码 → 设计内不可
确认，移出分母）。

评分默认 **OOF**（按句 5 折，诚实，不 in-sample）；`--score insample` 用部署
模型直接打分（= 生产实际行为，但 big 句在训练集内，仅作对照）。

跑法（研究库根目录）：
  python eval/calib/prefix_confirm_funnel.py --tau 0.945 --sweep --decomp
  python eval/calib/prefix_confirm_funnel.py --model eval/lgb/prefix_gate_model_full.lua
                                              --score insample --tau 0.945
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "eval/calib")
sys.stdout.reconfigure(encoding="utf-8")
import prefix_class_gate as G  # noqa: E402
import prefix_confirm_model as M  # noqa: E402
import prefix_gate_pool64 as P64  # noqa: E402

TA = {"他", "它", "她", "他们", "它们", "她们"}
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "eval" / "prefix_class_rows_budget64.jsonl"
SENTS = ROOT / "eval" / "prefix_big" / "sentences.jsonl"
WINS = ROOT / "eval" / "prefix_big" / "windows.jsonl"
GEN = ROOT / "eval" / "prefix_big" / "gen.tsv"
COHORT = ROOT / "eval" / "prefix_big" / "cohort64.jsonl"
MODEL = ROOT.parent / "rime-llm-rerank" / "user" / "prefix_gate_model.lua"


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def load_rows(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def gate(r, sc, tau):
    """生产门（结构域已在 cohort 预筛 = 同 span 首选；行集 = 有 CE 的窗）。

    2026-11-29 定案：p 不设门（进 53 特征）、码长不设门（剩余≥2 音节已挡）；
    **有效上文 ≥4 字保留**（删掉后短上文窗精度低，99% 精度下触发量反而降）。"""
    f = r["f"]
    if not (f["ctx_len"] >= 4):
        return False
    if not (f["srem"] >= 2):
        return False
    if r["lead"] in TA:
        return False
    return sc >= tau


STRUCT = ("not_span_first", "lead_absent", "pool_lt2", "lead_tier1",
          "lead_not_in_window", "win_lt2")


def decomp_report(sids, m0_by_sid, guard_all, no_gen_sids, gen_path,
                  sent_path, cohort_path, fires, rs_sorted_of):
    """未触发组合的完整损失分解（一个组合只入一个桶；含抽样缺席）。

    窗口阶段与 `prefix_gate_pool64.build_source` 同构（64 池 eng / CE 预算 12 /
    同 span 首选 / 单字 lead 整读门槛），只对 m=0 窗；eng 与 CE 取
    `prefix_big/cohort64.jsonl`（行集的同一来源，故可与 M/T 对账）。组合级
    优先级：有行（可判定）→ 门结果；否则结构类 > no_gen > guard（码长<4
    全 short 的组合按 guard，实测无一可确认）。
    """
    import collections
    gen_map = M.load_gen_map(gen_path)
    syls = {s["sid"]: s["syls"] for s in load_rows(sent_path)}
    cfreq = M.char_freq()
    syll = P64.load_syll()

    pre = {}
    for ws in m0_by_sid.values():
        for w in ws:
            code = w["code"]
            if len(code) < 4:
                pre[w["wid"]] = "short_code"
                continue
            gs = gen_map.get(w["wid"])
            if not gs:
                pre[w["wid"]] = "no_gen"
                continue
            lead, p, le, sent, d = M.lead_stats(gs)
            if not (le < len(code) and len(sent) - len(lead) >= 2):
                pre[w["wid"]] = "guard"
                continue
            pre[w["wid"]] = "need_eng"
    want = {wid for wid, st in pre.items() if st == "need_eng"}
    m0w = {w["wid"]: w for ws in m0_by_sid.values() for w in ws}

    out = {}
    with open(cohort_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            wid = r["wid"]
            if wid not in want:
                continue
            w, gs = m0w[wid], gen_map[wid]
            eng = [e for e in (r.get("eng") or []) if e[5] is not None]
            pool = [(e[0], e[1], e[2]) for e in eng]
            lead, p, le, sent, d = M.lead_stats(gs)
            if len(pool) < 2:
                out[wid] = "pool_lt2"
                continue
            if not any(c[0] == lead and c[1] == 0 and c[2] == le for c in pool):
                out[wid] = "lead_absent"
                continue
            if len(lead) == 1 and lead not in syll.get(w["code"][:le], set()):
                out[wid] = "lead_tier1"
                continue
            ced = {e[0]: (e[5], e[6]) for e in eng}
            row, why = G.build_window(w, pool, gs, ced, syls.get(w["sid"], []),
                                      cfreq, "big", "budget", rule="span",
                                      syll=syll)
            out[wid] = "row" if row is not None else why
    miss_cohort = len(want - set(out))
    print(f"[decomp] m0 窗 {len(pre)}；需 eng 的 {len(want)}"
          f"（cohort 缺失 {miss_cohort}）", flush=True)

    cnt = collections.Counter()
    for sid in sids:
        ws = m0_by_sid.get(sid, [])
        if not ws:
            cnt["抽样缺席"] += 1
            continue
        if sid in guard_all:
            cnt["guard 剩余<2 音节"] += 1
            continue
        if sid in no_gen_sids:
            cnt["no_gen 组句为空"] += 1
            continue
        outs = []
        for w in ws:
            st = pre[w["wid"]]
            outs.append(out.get(w["wid"], "unscored") if st == "need_eng" else st)
        if "row" in outs:
            hit = fires.get(sid)
            if hit is not None:
                cnt["正确确认" if hit["ok"] else "触发但 lead 错"] += 1
            else:
                last = rs_sorted_of[sid][-1]
                if last["f"]["ctx_len"] < 4:
                    cnt["上文 <4 字（门）"] += 1
                elif any(r["lead"] in TA for r in rs_sorted_of[sid]):
                    cnt["ta 黑名单"] += 1
                else:
                    cnt["模型分 < τ"] += 1
            continue
        hard = [o for o in outs if o in STRUCT]
        if hard:
            order = sorted(range(len(ws)), key=lambda i: len(ws[i]["code"]))
            for i in order:
                if outs[i] in STRUCT:
                    cnt["结构·" + outs[i]] += 1
                    break
            continue
        if "no_gen" in outs:
            cnt["no_gen 组句为空"] += 1
            continue
        cnt["未入 cohort（无 CE 行）"] += 1

    ok = sum(1 for h in fires.values() if h is not None and h["ok"])
    bad = sum(1 for h in fires.values() if h is not None and not h["ok"])
    print()
    print("[损失分解] 组合数（每组合只算一次；m=0 窗口径）")
    print(f"  {'去向':<26}{'组合':>8}{'占比':>9}")
    order = ["正确确认", "触发但 lead 错", "抽样缺席", "no_gen 组句为空",
             "guard 剩余<2 音节"] + ["结构·" + k for k in STRUCT] + \
            ["上文 <4 字（门）", "ta 黑名单", "模型分 < τ"]
    tot = 0
    for k in order:
        if cnt[k]:
            print(f"  {k:<26}{cnt[k]:>8}{100.0 * cnt[k] / len(sids):>8.2f}%")
            tot += cnt[k]
    for k in cnt:
        if k not in order:
            print(f"  {k:<26}{cnt[k]:>8}{100.0 * cnt[k] / len(sids):>8.2f}%")
            tot += cnt[k]
    print(f"  {'合计':<26}{tot:>8}{100.0 * tot / len(sids):>8.2f}%"
          f"（N={len(sids)}）")
    print("  （no_gen = gen 表无该窗组句；若用 gen.tsv 口径会含「裁剪后可出句」"
          "的组合，需换 gen_trim.tsv 重跑）")
    assert tot == len(sids), (tot, len(sids))


def fmt_pct(x):
    return f"{100.0 * x:.2f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--sentences", default=str(SENTS))
    ap.add_argument("--windows", default=str(WINS))
    ap.add_argument("--gen", default=str(GEN))
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--tau", type=float, default=None,
                    help="门的 τ（缺省 = 模型文件里的 tau）")
    ap.add_argument("--score", default="oof", choices=["oof", "insample"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--train-min-ctx", type=int, default=0,
                    help="只用 ctx≥N 字的行训练/打分（0 = 全行；门仍要 ctx≥4）")
    ap.add_argument("--sweep", action="store_true",
                    help="扫 τ，给出精度 99.0% 的操作点")
    ap.add_argument("--decomp", action="store_true",
                    help="输出未触发组合的完整损失分解（读 cohort64 的 eng）")
    a = ap.parse_args()

    feats, tau, trees = G.load_lua_model(a.model)
    if a.tau is not None:
        tau = a.tau
    try:
        mrel = Path(a.model).resolve().relative_to(ROOT.parent)
    except ValueError:
        mrel = Path(a.model).name
    print(f"[model] {mrel}  feats={len(feats)}  tau={tau}")

    rows = load_rows(a.data)
    # 只用 wiki 大 cohort（prefix_big，sid 前缀 v）；用户语料（u）不进指标
    m0_all = [r for r in rows if r.get("m") == 0
              and str(r["sid"]).startswith("v")]
    sents = load_rows(a.sentences)
    wiki_sids = [str(s["sid"]) for s in sents if str(s["sid"]).startswith("v")]
    N = len(wiki_sids)

    # 抽样可见：windows.jsonl 里 m=0 的句（cohort 每句只抽 8 格，见文末注）
    m0_by_sid = defaultdict(list)
    try:
        for w in load_rows(a.windows):
            if w.get("m") == 0 and str(w["sid"]).startswith("v"):
                m0_by_sid[w["sid"]].append(w)
    except FileNotFoundError:
        pass
    win_m0 = set(m0_by_sid)

    # guard（确认后剩余 <2 音节 / 整句一词）是设计内不可确认 → 从分母移除。
    # 只用已抽到的 m0 窗判定；未抽到的句按同分布外推（见文末注）。
    gen_map = {}
    try:
        gen_map = M.load_gen_map(a.gen)
    except OSError:
        pass
    guard_sids, no_gen_sids = set(), set()
    for sid, ws in m0_by_sid.items():
        gws = []
        for w in ws:
            gs = gen_map.get(w["wid"])
            if not gs:
                continue
            lead, _p, le, sent, _d = M.lead_stats(gs)
            gws.append((w, lead, le, sent))
        if not gws:
            no_gen_sids.add(sid)     # 组句为空 → 裁剪后重判（生产已实施）
            continue
        if all(not (le < len(w["code"]) and len(sent) - len(lead) >= 2)
               for w, lead, le, sent in gws):
            guard_sids.add(sid)
    # 码长<4 且全部 m0 窗都是短码的组合：gen 只对 ≥4 码生成，实测（裁剪版
    # ngram，272 窗）无一可确认（2 字母 le==len、3 字母剩余<2）→ 设计内 guard。
    short_only = {sid for sid, ws in m0_by_sid.items()
                  if all(len(w["code"]) < 4 for w in ws)}
    N_conf = N - len(guard_sids | short_only)
    guard_n = len(guard_sids | short_only)

    # 评分：OOF 按句分折（训练域可限定 ctx≥N；wiki 子集评估）；或部署模型
    train_rows = [r for r in rows
                  if r["f"]["ctx_len"] >= a.train_min_ctx] if a.train_min_ctx \
        else rows
    if a.score == "oof":
        sc_all, _ = G.oof_scores(train_rows, G.BASE, folds=a.folds)
        sc_of = {id(r): float(s) for r, s in zip(train_rows, sc_all)}
        score_name = (f"OOF({a.folds}折,按句,训练行{len(train_rows)}"
                      f"{',ctx≥%d' % a.train_min_ctx if a.train_min_ctx else ''})")
    else:
        sc_of = {id(r): G.lua_predict(feats, trees, r) for r in rows}
        score_name = "部署模型(in-sample)"

    # 按 comb（sid）聚合 m=0 窗
    by_sid = defaultdict(list)
    for r in m0_all:
        by_sid[r["sid"]].append(r)

    N_M = len(by_sid)                          # 可判定首词的组合数
    rs_sorted_of, fires = {}, {}
    for sid, rs in by_sid.items():
        rs_sorted = sorted(rs, key=lambda r: r["f"]["code_len"])
        rs_sorted_of[sid] = rs_sorted
        fires[sid] = next((r for r in rs_sorted
                           if gate(r, sc_of[id(r)], tau)), None)
    hit_rows = [h for h in fires.values() if h is not None]
    T = len(hit_rows)
    OK = sum(1 for h in hit_rows if h["ok"])

    # 旧门对照（P≥0.95，不经模型）——同一最早 L 口径
    oldT, oldOK = 0, 0
    for sid, rs in by_sid.items():
        for r in sorted(rs, key=lambda r: r["f"]["code_len"]):
            f = r["f"]
            if f["p"] >= 0.95 and f["ctx_len"] >= 4 and f["srem"] >= 2 \
                    and r["lead"] not in TA:
                oldT += 1
                oldOK += 1 if r["ok"] else 0
                break

    print()
    print(f"[data] 评分={score_name}；wiki 句 N={N}；"
          f"guard 不可确认={guard_n}（已移出分母；含码长<4 {len(short_only)}）；"
          f"no_gen={len(no_gen_sids)}（裁剪后重判）；"
          f"m0 可判定组合 M={N_M}；m0 抽样可见句={len(win_m0)}")
    pTn, loTn, hiTn = wilson(T, N)
    pTc, loTc, hiTc = wilson(T, N_conf)
    pTM, loTM, hiTM = wilson(T, N_M)
    pOT, loOT, hiOT = wilson(OK, T)
    pON, loON, hiON = wilson(OK, N_conf)
    N_s = len(win_m0)
    Nc_s = N_s - len(guard_sids | short_only)   # 抽样可见句里的可确认数
    pMs = N_M / max(N_s, 1)          # 抽样可见句里的可判定率
    pMc = N_M / max(N_conf, 1)

    print()
    print("漏斗（组合区首词，模拟逐键打字的第一枪；guard 已从分母移除）")
    print(f"  N   组合（wiki 句子）           {N:>7}")
    print(f"  G   guard 不可确认（移出分母）   {guard_n:>7}   G/N={fmt_pct(guard_n / max(N, 1))}")
    print(f"  Nc  可确认组合（分母）           {N_conf:>7}   Nc/N={fmt_pct(N_conf / max(N, 1))}")
    print(f"  Ns  m0 窗被抽样到的句子         {N_s:>7}   Ns/N={fmt_pct(N_s / max(N, 1))}")
    print(f"  M   首词可判定                   {N_M:>7}   M/Nc={fmt_pct(pMc)}"
          f"  M/Ns={fmt_pct(pMs)}")
    print(f"  T   门触发                       {T:>7}   T/Nc={fmt_pct(pTc)}  "
          f"T/M={fmt_pct(pTM)}")
    print(f"  OK  触发且正确                   {OK:>7}   OK/T={fmt_pct(pOT)}  "
          f"OK/Nc={fmt_pct(pON)}")
    print()
    print("总指标（95% Wilson CI；分母 = 可确认组合 Nc）")
    print(f"  总触发率 T/Nc  {fmt_pct(pTc):>8}   [{fmt_pct(loTc)}, {fmt_pct(hiTc)}]")
    print(f"  条件触发率 T/M {fmt_pct(pTM):>8}   [{fmt_pct(loTM)}, {fmt_pct(hiTM)}]")
    print(f"  总精度   OK/T  {fmt_pct(pOT):>8}   [{fmt_pct(loOT)}, {fmt_pct(hiOT)}]")
    print(f"  总效果   OK/Nc {fmt_pct(pON):>8}   [{fmt_pct(loON)}, {fmt_pct(hiON)}]")
    # 抽样外推：未抽到 m=0 的句按已抽到句的分布估计（分母同样去掉 guard）
    print(f"  [外推] 未抽到 m=0 的句同分布：T/Nc≈"
          f"{fmt_pct(T / max(Nc_s, 1))}  OK/Nc≈{fmt_pct(OK / max(Nc_s, 1))}")

    if oldT:
        print()
        print(f"[对照] 旧门 P≥0.95（无模型）：触发 {oldT}（T/M={fmt_pct(oldT / max(N_M, 1))}）"
              f" 正确 {oldOK}  精度 {fmt_pct(oldOK / oldT)}")
    print()
    print("净键（每 N 个组合；正确省 1 键、错误赔 K 键）")
    print(f"  {'策略':<10}{'OK':>7}{'错':>7}" + "".join(f"{'K=' + str(k):>9}" for k in (1, 2, 5, 12)))
    for name, nok, nbad in (("现行门", OK, T - OK),
                            ("旧门P95", oldOK, oldT - oldOK)):
        nets = "".join(f"{nok - k * nbad:>9}" for k in (1, 2, 5, 12))
        print(f"  {name:<10}{nok:>7}{nbad:>7}{nets}")

    if a.sweep:
        def fire_at(tau_):
            t_, ok_ = 0, 0
            for _sid, rs in by_sid.items():
                for r in rs_sorted_of[_sid]:
                    f = r["f"]
                    if f["ctx_len"] < 4 or f["srem"] < 2:
                        continue
                    if r["lead"] in TA:
                        continue
                    if sc_of[id(r)] >= tau_:
                        t_ += 1
                        ok_ += 1 if r["ok"] else 0
                        break
            return t_, ok_

        print()
        print("[τ 扫描] 精度目标 ≥99.0%（同一最早 L 口径；ctx≥4 + srem≥2 + ta）")
        print(f"  {'τ':<8}{'T':>7}{'T/M':>9}{'OK':>7}{'OK/T':>9}{'OK/Nc':>9}")
        grid = tuple(round(0.84 + 0.005 * i, 3) for i in range(33))[::-1]
        best = None
        for tau_ in grid:
            t_, ok_ = fire_at(tau_)
            p_ = ok_ / max(t_, 1)
            print(f"  {tau_:<8.3f}{t_:>7}{fmt_pct(t_ / N_M):>9}{ok_:>7}"
                  f"{fmt_pct(p_):>9}{fmt_pct(ok_ / N_conf):>9}")
            if p_ >= 0.99 and (best is None or t_ > best[1]):
                best = (tau_, t_, ok_)
        if best:
            tau_, t_, ok_ = best
            print(f"  └ 99.0% 操作点：τ={tau_:.3f}  T={t_}"
                  f"（T/M={fmt_pct(t_ / N_M)}）  OK/T={fmt_pct(ok_ / t_)}"
                  f"  OK/Nc={fmt_pct(ok_ / N_conf)}")
            print(f"     净键 K=5：{ok_ - 5 * (t_ - ok_)}"
                  f"（现行 {OK - 5 * (T - OK)}）；K=12："
                  f"{ok_ - 12 * (t_ - ok_)}（现行 {OK - 12 * (T - OK)}）")

    # 分档：lead 字数 / 码长 / 上文长
    def bucket_report(name, keyfn, buckets):
        print()
        print(f"[分档] {name}")
        print(f"  {'档':<12}{'M':>7}{'T':>7}{'T/M':>9}{'OK':>7}{'OK/T':>9}")
        agg = defaultdict(lambda: [0, 0, 0])
        for sid, rs in by_sid.items():
            hit = fires[sid]
            ref = hit if hit is not None else rs_sorted_of[sid][-1]
            k = keyfn(ref, hit)
            agg[k][0] += 1
            if hit is not None:
                agg[k][1] += 1
                agg[k][2] += 1 if hit["ok"] else 0
        for b in buckets:
            n, t, ok = agg.get(b, (0, 0, 0))
            if n == 0:
                continue
            print(f"  {b:<12}{n:>7}{t:>7}{fmt_pct(t / n):>9}{ok:>7}"
                  f"{fmt_pct(ok / max(t, 1)):>9}")

    bucket_report("lead 字数", lambda r, h: "1 字" if r["f"]["lead_len"] == 1 else "≥2 字",
                  ["1 字", "≥2 字"])
    def cbucket(r):
        n = r["f"]["code_len"]
        if n >= 20:
            return "20+"
        b = (n // 4) * 4
        return f"{b}-{b + 3}"
    bucket_report("码长 L", lambda r, h: cbucket(r),
                  ["4-7", "8-11", "12-15", "16-19", "20+"])
    bucket_report("上文长",
                  lambda r, h: "<8" if r["f"]["ctx_len"] < 8 else
                  ("8-15" if r["f"]["ctx_len"] < 16 else "16+"),
                  ["<8", "8-15", "16+"])

    if a.decomp:
        print()
        decomp_report(wiki_sids, m0_by_sid, guard_sids | short_only,
                      no_gen_sids, a.gen, a.sentences, str(COHORT),
                      fires, rs_sorted_of)

    # 错例
    bad = [r for r in hit_rows if not r["ok"]]
    if bad:
        print()
        print(f"[错例] {len(bad)} 个（lead → 真值首词）")
        for r in bad[:20]:
            print(f"  sid={r['sid']} m=0 L={r['f']['code_len']} "
                  f"lead='{r['lead']}' truth='{r['truth_prefix']}' "
                  f"p={r['f']['p']:.3f} ctx={r['f']['ctx_len']}")

    print()
    print("[注] ① cohort 每句只抽 8 个 (m,L) 格 → 没抽到 m=0 的句在 M 里缺席，")
    print("     M/N 是下界；抽样可见率用 windows.jsonl 的 m=0 句数给出。")
    print("     ② L 也是抽样的：取最早可见 L 近似生产的第一枪，真实首枪可能更早。")
    print("     ③ ok = lead 与真值同长度切片逐字相等（不是「整个词」）。")


if __name__ == "__main__":
    main()
