# 原型：跨键 CE 复用（token 级 memo）的命中率上限实测。
# 只读离线数据，不跑推理、不改生产。
#
# 问题：打 s → sh → she → sheng 时上文不变，CE(词|上文) 与码无关，
# 所以前几键算过的 (首 token) / (首,次) 行本可复用；现实现按整窗指纹缓存，
# 码一变整窗重算。
#
# 度量（同一 ctx 内、按码长递增、只认严格前缀贡献）：
#   每键的 step2 行 = 多 token 候选的去重首 token 集合
#   每键的 step3 行 = ntok>=3 候选的去重 (首,次) 对集合
#   命中 = 该行已在更短前缀（同一 ctx）算过
# 候选集合按生产预算规则裁剪：1-token 免费，多 token 花 min(ntok,3)-1，上限 12。
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path('D:/llm-rerank/llm-rerank-research')
sys.path.insert(0, str(ROOT / 'eval' / 'lib'))
sys.path.insert(0, str(ROOT / 'eval' / 'calib'))
import luna_mixed_lib as L  # noqa: E402
from gguf_bpe import BPE  # noqa: E402

MODEL = 'D:/gguf_models/mnn-pocket-0.3b-base/MNN-Pocket-0.3B-Base-Q8_0.gguf'
BUDGET = 12
MIN_CODE = 2


def main():
    t = BPE(MODEL)
    print('tokenizer ready', flush=True)
    cands = json.load(open(L.CANDS_EXT, encoding='utf-8'))
    wins = []
    for w in L.jsonl_iter(L.WINDOWS):
        if w.get('dyn') or len(w['code']) < MIN_CODE:
            continue
        wins.append(w)
    print(f'静态窗 {len(wins)}', flush=True)

    by_ctx = defaultdict(list)
    for w in wins:
        by_ctx[w['ctx']].append(w)
    multi = sum(1 for v in by_ctx.values() if len(v) > 1)
    print(f'上文组 {len(by_ctx)}（其中 ≥2 窗 {multi}）；'
          f'组内窗数中位 '
          f'{sorted(len(v) for v in by_ctx.values())[len(by_ctx)//2]}', flush=True)

    tokcache = {}

    def toks(text):
        r = tokcache.get(text)
        if r is None:
            p = t.pieces(text)
            r = tokcache[text] = p
            tokcache[text] = r
        return r

    def rows_of(w):
        """→ (step2 行集合, step3 行集合, 候选数, 需算 CE 的候选文本列表)。"""
        pool = cands.get(w['code'], [])[:L.K_COLLECT_EXT]
        used, budget = [], BUDGET
        s2, s3 = set(), set()
        for c in pool:
            text = c[0]
            p = toks(text)
            nt = len(p)
            if nt <= 1:
                used.append(text)          # 1-token 免费
                continue
            cost = min(nt, 3) - 1
            if cost > budget:
                continue
            budget -= cost
            used.append(text)
            s2.add(p[0])
            if nt >= 3:
                s3.add((p[0], p[1]))
        return s2, s3, len(used), used

    n_key = 0
    r2 = r3 = 0
    h2 = h3 = 0
    first_hit = 0
    skip3 = 0          # memo 后 step3 无剩余行 → 整步可跳
    left2 = left3 = 0
    # 词级 arm（实现上零风险：同 ctx 同词 CE 逐位相同）
    w_all = w_hit = 0
    wrow2 = wrow3 = 0
    wskip3 = 0
    w_by_dl = defaultdict(lambda: [0, 0, 0, 0])   # Δ → [词数, 命中, 剩row2, 剩row3]
    by_dl = defaultdict(lambda: [0, 0, 0, 0, 0])   # Δ码长 → [r2,h2,r3,h3,键数]
    ctx_groups = 0
    # 严格前缀复用：同 ctx 下更短码且是其前缀的窗贡献的行
    for ctx, ws in by_ctx.items():
        if len(ws) < 2:
            continue
        ctx_groups += 1
        ws = sorted(ws, key=lambda w: (len(w['code']), w['code']))
        memo2 = defaultdict(set)   # code -> rows
        memo3 = defaultdict(set)
        memow = defaultdict(set)   # code -> 已算过 CE 的候选文本
        for w in ws:
            s2, s3, ncand, used = rows_of(w)
            pre = [c for c in memo2 if c != w['code'] and w['code'].startswith(c)]
            old2 = set().union(*[memo2[c] for c in pre]) if pre else set()
            old3 = set().union(*[memo3[c] for c in pre]) if pre else set()
            oldw = set().union(*[memow[c] for c in pre]) if pre else set()
            n_key += 1
            r2 += len(s2)
            r3 += len(s3)
            a2 = len(s2 & old2)
            a3 = len(s3 & old3)
            h2 += a2
            h3 += a3
            rem2 = len(s2 - old2)
            rem3 = len(s3 - old3)
            left2 += rem2
            left3 += rem3
            if rem3 == 0:
                skip3 += 1
            if a2 or a3:
                first_hit += 1
            dl = min(max(len(w['code']) - max((len(c) for c in pre), default=0),
                         1), 6)
            b = by_dl[dl]
            b[0] += len(s2)
            b[1] += a2
            b[2] += len(s3)
            b[3] += a3
            b[4] += 1
            w_all += len(used)
            wh = len([x for x in used if x in oldw])
            w_hit += wh
            # 词级缓存后，仍**真正需要 decode 的行**（未缓存候选的去重 token 前缀）
            nr2 = set()
            nr3 = set()
            for x in used:
                if x in oldw:
                    continue
                p = toks(x)
                if len(p) >= 2:
                    nr2.add(p[0])
                if len(p) >= 3:
                    nr3.add((p[0], p[1]))
            wrow2 += len(nr2)
            wrow3 += len(nr3)
            if not nr3:
                wskip3 += 1
            wb = w_by_dl[dl]
            wb[0] += len(used)
            wb[1] += wh
            wb[2] += len(nr2)
            wb[3] += len(nr3)
            memo2[w['code']] |= s2
            memo3[w['code']] |= s3
            memow[w['code']] |= set(used)

    print(f'\n[汇总] 参与统计键 {n_key}（{ctx_groups} 个上文组）')
    print(f'  step2 行 {r2} 命中 {h2}（{100*h2/max(r2,1):.1f}%）'
          f'  → 每键 {r2/n_key:.2f} 行，命中后剩 {left2/n_key:.2f}')
    print(f'  step3 行 {r3} 命中 {h3}（{100*h3/max(r3,1):.1f}%）'
          f'  → 每键 {r3/n_key:.2f} 行，命中后剩 {left3/n_key:.2f}')
    print(f'  有任意命中的键 {100*first_hit/n_key:.1f}%；'
          f'step3 可整步跳过的键 {100*skip3/n_key:.1f}%')
    print('\n[按码长增量]（上一键→本键差 Δ 字符；数据里是稀疏抽样，Δ=1 才对应真机连打）')
    for dl in sorted(by_dl):
        a, b, c, d, n = by_dl[dl]
        wa, wb_, wr2, wr3 = w_by_dl[dl]
        print(f'  Δ={dl}: 键 {n:>5}  step2 每键 {a/n:5.2f} 行 命中 {100*b/max(a,1):5.1f}%'
              f'  → 剩 {a/n - b/n:5.2f}；step3 每键 {c/n:5.2f} 行 命中 {100*d/max(c,1):5.1f}%'
              f'；词级命中 {100*wb_/max(wa,1):5.1f}% → 仍需行 {wr2/n:.2f}/{wr3/n:.2f}')
    print(f'\n[词级 arm] 需算 CE 的候选 {w_all} 个，命中 {w_hit}'
          f'（{100*w_hit/max(w_all,1):.1f}%）；词级缓存后仍需 '
          f'step2 {wrow2/n_key:.2f} / step3 {wrow3/n_key:.2f} 行（原 '
          f'{r2/n_key:.2f} / {r3/n_key:.2f}），step3 可整步跳过 '
          f'{100*wskip3/n_key:.1f}% 的键')


main()
