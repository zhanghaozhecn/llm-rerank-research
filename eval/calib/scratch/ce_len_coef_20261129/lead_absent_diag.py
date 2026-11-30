# lead_absent 诊断：拆出「结构·lead 不在引擎池同 span」的具体情形。
# 只读 cohort64_big_mnn.jsonl（与 run_funnel_mnn 同源），复刻 decomp 的分类。
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
COHORT = HERE / "cohort64_big_mnn.jsonl"
SENTS = Path("D:/llm-rerank/llm-rerank-research/eval/prefix_big/sentences.jsonl")


def lead_stats(gs):
    # 与 luna_mixed_lib.lead_stats 同义：按 lead 分组 softmax 取最大质量 lead
    # 这里只需要 lead/le/sent 用于分类，p/d 不影响 lead_absent
    by = {}
    mx = max(g["score"] for g in gs)
    tot = 0.0
    for g in gs:
        w = 2.718281828459045 ** (g["score"] - mx)
        by.setdefault(g["lead"], [0.0, g["lead_end"], g["text"]])
        by[g["lead"]][0] += w
        tot += w
    lead = max(by.items(), key=lambda kv: (kv[1][0], kv[0]))
    return lead[0], lead[1]


syls = {}
for l in open(SENTS, encoding="utf-8"):
    s = json.loads(l)
    syls[s["sid"]] = s["syls"]

cnt = Counter()
ex = []
for line in open(COHORT, encoding="utf-8"):
    r = json.loads(line)
    code = r["code"]
    if len(code) < 4:
        continue
    gs = [dict(text=g[0], score=g[1], lead=g[2], lead_end=g[3])
          for g in (r.get("gen") or []) if g[2] and g[3] is not None]
    if not gs:
        continue
    gs.sort(key=lambda x: -x["score"])
    lead, info = lead_stats(gs)
    le, sent = info[1], info[2]
    if not (le < len(code) and len(sent) - len(lead) >= 2):
        continue
    eng = [e for e in (r.get("eng") or []) if e[5] is not None]
    pool = [(e[0], e[1], e[2]) for e in eng]
    if len(pool) < 2:
        continue
    if any(c[0] == lead and c[1] == 0 and c[2] == le for c in pool):
        continue
    # 本窗 = lead_absent
    cnt["absent"] += 1
    spans = [(c[1], c[2], c[0]) for c in pool if c[0] == lead]
    if spans:
        cnt["text_present_other_span"] += 1
    else:
        cnt["text_absent_from_pool"] += 1
    # 是否池里存在同 lead 的「前缀/更长」文本（同首字）
    same_prefix = [c for c in pool if c[0].startswith(lead)]
    same_suffix = [c for c in pool if lead.startswith(c[0])]
    if same_prefix:
        cnt["pool_has_longer_ext"] += 1
    if same_suffix:
        cnt["pool_has_shorter_prefix"] += 1
    if len(ex) < 12:
        at0 = [(c[2], c[0]) for c in pool if c[1] == 0]
        ex.append(dict(wid=r["wid"], sid=r["sid"], code=code, lead=lead, le=le,
                       sent=sent, pool_n=len(pool),
                       spans=spans[:4], at0=at0[:10],
                       top=[c[0] for c in pool[:8]]))

print("lead_absent 窗:", cnt["absent"])
print("  lead 文本在池但 span 不同:", cnt["text_present_other_span"])
print("  lead 文本完全不在池:", cnt["text_absent_from_pool"])
print("  池里有 lead+'更长文本':", cnt["pool_has_longer_ext"],
      " 池里有 lead 的前缀:", cnt["pool_has_shorter_prefix"])
for e in ex:
    print("\n---", e["wid"], e["sid"], e["code"], "lead=", e["lead"],
          "le=", e["le"], "pool=", e["pool_n"])
    print("  sent:", e["sent"])
    print("  lead 在池的其它 span:", e["spans"])
    print("  start=0 的池候选(end,text):", e["at0"])
    print("  池前 8:", e["top"])
