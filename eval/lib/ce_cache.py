"""通用 CE 缓存：sid = md5(归一 ctx + 窗口候选)，与 eval/ce/run_ce_cohort.py 同构。

缓存行格式（与历史 results.jsonl 一致）：
  {"sid": ..., "scores": {词: 负CE和}, "ce": {词: [ce1, ce2, ce3]}, "ntok": {词: n}}

用途：任何模型（0.3B / 12L / 其他）对同一窗口只算一遍；换模型只换 ce_sub 目录，
评测侧按 sid 精确对齐，逐窗配对比较，不需要重跑其它模型。
"""
from __future__ import annotations

import json
from pathlib import Path

import corpus_std


def window_sid(ctx: str, cands) -> str:
    return corpus_std.window_key_ctx(ctx, list(cands))


def load(path) -> dict:
    """path → {sid: {"scores": ..., "ce": ..., "ntok": ...}}"""
    out = {}
    p = Path(path)
    if not p.exists():
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            sid = r.get("sid")
            if sid:
                out[sid] = r
    return out


def append(path, rows) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()


def lookup(cache: dict, ctx: str, cands):
    return cache.get(window_sid(ctx, cands))


def weighted_ce(ce):
    """[ce1, ce2, ce3] → 生产 CE123 加权和（缺位 -1 不计）。"""
    if not ce or ce[0] is None or ce[0] < 0:
        return None
    s = ce[0]
    if len(ce) > 1 and ce[1] is not None and ce[1] >= 0:
        s += 1.10 * ce[1]
    if len(ce) > 2 and ce[2] is not None and ce[2] >= 0:
        s += 0.60 * ce[2]
    return s


def make_row(ctx: str, cands, per_cand, sum_ce):
    """per_cand: {word: (ce1,ce2,ce3,ntok)}；sum_ce: {word: 全 token CE 和}。"""
    return {
        "sid": window_sid(ctx, cands),
        "scores": {w: -float(sum_ce.get(w, 0.0)) for w in cands},
        "ce": {w: [float(x) for x in per_cand[w][:3]] for w in cands},
        "ntok": {w: int(per_cand[w][3]) for w in cands},
    }
