# 对拍：CPU500 vs 生产缓存 vs GPU500（同 500 窗）。
# 口径：scores = -(ce1 + 1.1*ce2 + 0.6*ce3)（-1 = 缺失分量不参与）。
import json
from pathlib import Path

HERE = Path(__file__).parent
ROOT = Path("D:/llm-rerank/llm-rerank-research")
CACHE = ROOT / "eval/ce_mnn_q8_0/results.jsonl"


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


sids = [l.strip() for l in open(HERE / "sample500_sids.txt", encoding="utf-8")]
cpu = load_jsonl(HERE / "cpu500.jsonl")
gpu = load_jsonl(HERE / "gpu500.jsonl")
cache = {}
with open(CACHE, encoding="utf-8") as f:
    for l in f:
        r = json.loads(l)
        if r["sid"] in set(sids):
            cache[r["sid"]] = r
ref = [cache[s] for s in sids]

W = (1.0, 1.10, 0.60)


def wce(ce):
    return sum(w * x for w, x in zip(W, ce) if x > -0.5)


def ranked(r):
    # 缓存行无 ranked：按 scores 降序还原（同 sim 排序）
    return sorted(r["scores"], key=lambda w: -r["scores"][w])


def cmp(name, a, b):
    ds, dce = [], []
    top1 = order = ntok_ok = 0
    big_flip = 0
    nwin = 0
    for ra, rb in zip(a, b):
        nwin += 1
        sa, sb = ra["scores"], rb["scores"]
        for w in sb:
            if w in sa:
                ds.append(sb[w] - sa[w])
        ta, tb = ra.get("ntok", {}), rb.get("ntok", {})
        if ta and tb and ta == tb:
            ntok_ok += 1
        oa, ob = ranked(ra), ranked(rb)
        if oa[:1] == ob[:1]:
            top1 += 1
        if oa == ob:
            order += 1
        else:
            # 翻转是否只发生在近邻：原 top1/top2 分差
            if len(oa) > 1:
                p1, p2 = oa[0], oa[1]
                if abs(sa[p1] - sa[p2]) > 0.05:
                    big_flip += 1
        # ce 分量差（按候选匹配）
        ca, cb = ra.get("ce", {}), rb.get("ce", {})
        for w in cb:
            if w in ca:
                dce.append(wce(cb[w]) - wce(ca[w]))
    ds.sort()
    dce.sort()
    n = len(ds)
    print(f"\n[{name}] windows={nwin} cands={n} ntok equal={ntok_ok}/{nwin}")
    print(f"  score Δ: mean {sum(ds)/n:+.4f}  median {ds[n//2]:+.4f}  "
          f"p95 {ds[int(n*0.95)]:+.4f}  p99 {ds[int(n*0.99)]:+.4f}  "
          f"max|Δ| {max(abs(x) for x in ds):.4f}  |Δ|>0.01 {sum(1 for x in ds if abs(x)>0.01)}/{n}")
    print(f"  wCE  Δ: mean {sum(dce)/len(dce):+.4f}  median {dce[len(dce)//2]:+.4f}  "
          f"p99 {dce[int(len(dce)*0.99)]:+.4f}  max|Δ| {max(abs(x) for x in dce):.4f}")
    print(f"  top1 same {top1}/{nwin}  full order same {order}/{nwin}  "
          f"flips with cpu gap>0.05: {big_flip}")


cmp("CPU500 vs 缓存(CPU)", cpu, ref)
cmp("GPU500 vs 缓存(CPU)", gpu, ref)
cmp("GPU500 vs CPU500", gpu, cpu)
