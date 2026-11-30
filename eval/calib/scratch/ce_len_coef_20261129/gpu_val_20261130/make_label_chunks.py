# 带标签的 GPU vs CPU CE：500 窗（wiki 真值在 64 池内）。
# CPU 真值 = cohort64_big_mnn 的 eng 内嵌 CE（≤10 候选分块计算，与生产
# sim_rerank 同口径）。here 按 L.ce_lines 同样的 10 候选分块喂 GPU。
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = Path("D:/llm-rerank/llm-rerank-research")
sys.path.insert(0, str(ROOT / "eval" / "lib"))
sys.path.insert(0, str(ROOT / "eval" / "calib"))
import corpus_std  # noqa: E402

COH = ROOT / "eval/calib/scratch/ce_len_coef_20261129/cohort64_big_mnn.jsonl"
N = 500

rows = []
for line in open(COH, encoding="utf-8"):
    d = json.loads(line)
    if d["text"] in [e[0] for e in d["eng"]]:
        rows.append(d)
step = max(1, len(rows) // N)
pick = rows[::step][:N]

chunks, meta = [], []          # meta: (wid, {text: chunk_idx})
for d in pick:
    pool = [e[0] for e in d["eng"]]
    cid = {}
    for i in range(0, len(pool), 10):
        ch = pool[i:i + 10]
        if len(ch) < 2:
            ch = ch + ["〇"]
        sid = corpus_std.window_key_ctx(d["ctx"], ch)
        chunks.append({"context": d["ctx"], "cands": ch, "sid": sid})
        for t in ch:
            cid[t] = sid
    meta.append((d["wid"], cid))

with open(HERE / "label_chunks.jsonl", "w", encoding="utf-8") as f:
    for c in chunks:
        f.write(json.dumps({"context": c["context"], "cands": c["cands"]},
                           ensure_ascii=False) + "\n")
with open(HERE / "label_chunks_meta.json", "w", encoding="utf-8") as f:
    json.dump([{"wid": w, "cid": m} for w, m in meta], f, ensure_ascii=False)
# CPU 参考（每候选 eng CE → 加权分）
with open(HERE / "label_chunks_cpu.json", "w", encoding="utf-8") as f:
    out = {}
    for d in pick:
        m = {}
        for e in d["eng"]:
            ce = e[5] or []
            s = 0.0
            for w, c in zip((1.0, 1.13, 0.61), ce):
                if c is not None and c > -0.5:
                    s -= w * c
            m[e[0]] = s
        out[d["wid"]] = {"ctx": d["ctx"], "text": d["text"], "scores": m}
    json.dump(out, f, ensure_ascii=False)
print(f"windows {len(pick)}, chunk windows {len(chunks)}")
