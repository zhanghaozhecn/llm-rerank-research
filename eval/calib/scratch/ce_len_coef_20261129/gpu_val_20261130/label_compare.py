# 汇总：GPU（分块）vs CPU（eng 内嵌）带标签对拍。
import json
from pathlib import Path

HERE = Path(__file__).parent
cpu = json.load(open(HERE / "label_chunks_cpu.json", encoding="utf-8"))
gpu_lines = [json.loads(l) for l in open(HERE / "label_chunks_gpu.jsonl",
                                         encoding="utf-8")]
meta = json.load(open(HERE / "label_chunks_meta.json", encoding="utf-8"))

# chunk 行顺序 = make_label_chunks 的生成顺序
chunk_scores = [r["scores"] for r in gpu_lines]
pos = 0
gpu_win = {}
for m in meta:
    sid2score = {}
    nch = max(1, (len(m["cid"]) + 9) // 10)
    # 更稳：从 cid 值集合推出该窗 chunk 数
    sids = []
    for t, sid in m["cid"].items():
        if not sids or sids[-1] != sid:
            sids.append(sid)
    # 上面按候选顺序去重会漏；改用集合顺序不可靠 → 直接按 sid 出现序
    seen = []
    for t, sid in m["cid"].items():
        if sid not in seen:
            seen.append(sid)
    for sid in seen:
        sc = chunk_scores[pos]
        pos += 1
        for t, s in sc.items():
            if t != "〇":
                sid2score[t] = s
    gpu_win[m["wid"]] = sid2score
print("chunk rows consumed", pos, "of", len(chunk_scores))

W = (1.0, 1.13, 0.61)


def rank_of(scores, text):
    order = sorted(scores, key=lambda w: -scores[w])
    return order.index(text) + 1 if text in order else None


ds, drel = [], []
t1c = t3c = 0
mrr_c = mrr_g = 0.0
n = 0
same_top1 = same_order = 0
for wid, ref in cpu.items():
    g = gpu_win[wid]
    c = ref["scores"]
    for t in c:
        if t in g:
            ds.append(g[t] - c[t])
            drel.append(abs(g[t] - c[t]) / max(abs(c[t]), 1e-9))
    rc = rank_of(c, ref["text"])
    rg = rank_of(g, ref["text"])
    if rc and rg:
        n += 1
        t1c += rc == 1
        t3c += rg <= 3
        mrr_c += 1.0 / rc
        mrr_g += 1.0 / rg
    oc = sorted(c, key=lambda w: -c[w])
    og = sorted(g, key=lambda w: -g[w])
    same_top1 += oc[:1] == og[:1]
    same_order += oc == og
ds.sort(); drel.sort()
print(f"cands {len(ds)}  Δscore mean {sum(ds)/len(ds):+.4f} median {ds[len(ds)//2]:+.4f} "
      f"p95 {ds[int(len(ds)*.95)]:+.4f} max|Δ| {max(abs(x) for x in ds):.4f}")
print(f"relative |Δ|/|score| median {drel[len(drel)//2]*100:.2f}% p95 {drel[int(len(drel)*.95)]*100:.2f}%")
print(f"windows {n}  truth-CE top1 CPU {t1c} vs GPU {sum(1 for wid,ref in cpu.items() if rank_of(gpu_win[wid],ref['text'])==1)}")
print(f"truth MRR CPU {mrr_c/max(n,1):.4f} vs GPU {mrr_g/max(n,1):.4f}  top1 same {same_top1}/{len(cpu)}  full order same {same_order}/{len(cpu)}")
