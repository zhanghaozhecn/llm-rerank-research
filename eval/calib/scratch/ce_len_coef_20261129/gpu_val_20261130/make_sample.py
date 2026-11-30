# GPU CE 验证样本：从现役 big CE 输入抽 500 窗（sid 必须命中 CPU 缓存，
# 保证有 CPU 真值可对拍），等距抽样覆盖输入序。
import json
import sys
from pathlib import Path

ROOT = Path("D:/llm-rerank/llm-rerank-research")
sys.path.insert(0, str(ROOT / "eval" / "lib"))
import corpus_std  # noqa: E402

HERE = Path(__file__).parent
INP = ROOT / "eval/calib/scratch/ce_len_coef_20261129/pb_ce_input_mnn_gen_trim.jsonl"
CACHE = ROOT / "eval/ce_mnn_q8_0/results.jsonl"
N = 500

cache_sids = set()
with open(CACHE, encoding="utf-8") as f:
    for line in f:
        cache_sids.add(json.loads(line)["sid"])

rows = []
with open(INP, encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        cands = list(d["cands"])
        sid = corpus_std.window_key_ctx(d["context"], cands)
        if sid in cache_sids:
            rows.append((sid, d["context"], cands))

print(f"matched {len(rows)} / {len(cache_sids)} cache sids")
step = max(1, len(rows) // N)
pick = rows[::step][:N]
with open(HERE / "sample500.jsonl", "w", encoding="utf-8") as fo:
    for _, ctx, cands in pick:
        fo.write(json.dumps({"context": ctx, "cands": cands},
                            ensure_ascii=False) + "\n")
with open(HERE / "sample500_sids.txt", "w", encoding="utf-8") as fo:
    for sid, _, _ in pick:
        fo.write(sid + "\n")
print(f"wrote {len(pick)} rows (step {step}) → sample500.jsonl")
