# GPU vs CPU CE：带标签（wiki 真值在池内）的 500 窗对拍。
# CPU 真值 = cohort64_big_mnn 的 eng 内嵌 CE（= eval/ce_mnn_q8_0 CPU 缓存口径）。
import json
from pathlib import Path

HERE = Path(__file__).parent
COH = Path("D:/llm-rerank/llm-rerank-research/eval/calib/scratch/"
           "ce_len_coef_20261129/cohort64_big_mnn.jsonl")
N = 500

rows = []
for line in open(COH, encoding="utf-8"):
    d = json.loads(line)
    cands = [e[0] for e in d["eng"]]
    if d["text"] in cands:
        rows.append(d)
print("truth-in-pool rows:", len(rows))
step = max(1, len(rows) // N)
pick = rows[::step][:N]
print("picked", len(pick))
with open(HERE / "label500.jsonl", "w", encoding="utf-8") as f:
    for d in pick:
        f.write(json.dumps({"context": d["ctx"],
                            "cands": [e[0] for e in d["eng"]]},
                           ensure_ascii=False) + "\n")
with open(HERE / "label500_truth.txt", "w", encoding="utf-8") as f:
    for d in pick:
        f.write(d["text"] + "\n")
# CPU 参考（eng 内嵌 CE → scores = -(1.0*c1 + 1.13*c2 + 0.61*c3)）
with open(HERE / "label500_cpu.jsonl", "w", encoding="utf-8") as f:
    for d in pick:
        sc = {}
        for e in d["eng"]:
            ce = e[5] or []
            s = 0.0
            for w, c in zip((1.0, 1.13, 0.61), ce):
                if c is not None and c > -0.5:
                    s -= w * c
            sc[e[0]] = s
        f.write(json.dumps({"scores": sc}, ensure_ascii=False) + "\n")
print("wrote label500.jsonl / label500_truth.txt / label500_cpu.jsonl")
