# 把 gen.tsv 里 gen_trim.tsv 还没有的 wid 行追加进 gen_trim.tsv。
# 背景：2026-11-29 的 gen_trim.tsv 是按裁剪版组句单独跑的口径；当前插件
# llm.ngram_sentences 默认已开裁剪（RIME_LLM_NGRAM_TRIM 缺省 on），所以新
# 生成的 gen.tsv 行就是 trim 口径，直接补齐即可（旧行不动）。
import json
import sys
from pathlib import Path

BIG = Path("D:/llm-rerank/llm-rerank-research/eval/prefix_big")
GEN = BIG / "gen.tsv"
TRIM = BIG / "gen_trim.tsv"


def wids(p):
    s = set()
    if not p.exists():
        return s
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                s.add(line.split("\t", 1)[0])
    return s


done = wids(TRIM)
n = 0
with open(GEN, encoding="utf-8") as fi, open(TRIM, "a", encoding="utf-8") as fo:
    for line in fi:
        if not line.strip():
            continue
        wid = line.split("\t", 1)[0]
        if wid in done:
            continue
        fo.write(line)
        done.add(wid)
        n += 1
print(f"appended {n} rows to {TRIM}; total wids {len(done)}")
