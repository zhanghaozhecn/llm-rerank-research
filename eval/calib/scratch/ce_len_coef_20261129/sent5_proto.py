# 原型 2：#5「ngram top-5 句子做 CE 重排」的真实 token 成本 ——
# 句子 CE = 每 token 求和，所以成本 = 句子 token 序列的**公共前缀树节点数**，
# 而不是 5 条句子 token 数之和。再叠加「跨键复用」：同一上文的下一个键，
# 上一键已经算过的前缀节点可直接用（KV 前缀延伸，与 prep 路径②同构）。
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path('D:/llm-rerank/llm-rerank-research')
sys.path.insert(0, str(ROOT / 'eval' / 'lib'))
sys.path.insert(0, str(ROOT / 'eval' / 'calib'))
import luna_mixed_lib as L  # noqa: E402
from gguf_bpe import BPE  # noqa: E402

MODEL = 'D:/gguf_models/mnn-pocket-0.3b-base/MNN-Pocket-0.3B-Base-Q8_0.gguf'
import os
DOM = os.environ.get('DOM', 'luna')
if DOM == 'big':
    GEN = L.EVAL / 'prefix_big' / 'gen_trim.tsv'
    WINS = L.EVAL / 'prefix_big' / 'windows.jsonl'
else:
    GEN = L.GEN                                # luna 组句（gen.tsv，与 windows 同 wid）
    WINS = L.WINDOWS
TOPN = int(os.environ.get('TOPN', '5'))


def load_gen():
    out = defaultdict(list)
    for line in open(GEN, encoding='utf-8'):
        f = line.rstrip('\n').split('\t')
        if len(f) != 7:
            continue
        try:
            out[f[0]].append((float(f[2]), f[6], f[3]))   # score, text, lead
        except ValueError:
            pass
    for v in out.values():
        v.sort(key=lambda x: -x[0])
    return out


def nodes_of(seqs):
    """token 序列集合 → 前缀树节点集合（不含空前缀）。"""
    s = set()
    for t in seqs:
        for i in range(1, len(t) + 1):
            s.add(t[:i])
    return s


def main():
    t = BPE(MODEL)
    gen = load_gen()
    print(f'gen 窗 {len(gen)}', flush=True)
    wins = [w for w in L.jsonl_iter(WINS) if not w.get('dyn')]
    wins = [w for w in wins if w['wid'] in gen]
    print(f'静态且有组句的窗 {len(wins)}', flush=True)

    by_ctx = defaultdict(list)
    for w in wins:
        by_ctx[w['ctx']].append(w)
    multi = [v for v in by_ctx.values() if len(v) > 1]
    print(f'上文组 {len(by_ctx)}，含 ≥2 窗的 {len(multi)}', flush=True)

    n_win = 0
    naive = union = 0
    sent_tok = 0
    fresh = reused = 0
    lead_cov = 0            # 首词 token 数（词级窗已算过 → 句子 CE 免费）
    suf_nodes = 0           # 首词之后的前缀树节点数
    suf_fresh = 0           # 其中跨键未算过的
    # 全局缓存臂：ctx 作用域内累计（任何更早的键算过的节点/句子都可复用）
    g_fresh = g_reuse = g_suf_fresh = 0
    s_reuse = 0             # 整句 CE 结果可复用（同句文本早先算过）
    by_clen = defaultdict(lambda: [0, 0, 0, 0, 0, 0])  # 码长档 → [键,朴素,树,新算,复用,句命中]
    by_len = defaultdict(lambda: [0, 0, 0, 0, 0])   # 键序号 → [naive,union,fresh,reused,键数]
    for ws in by_ctx.values():
        if len(ws) < 2:
            continue
        ws = sorted(ws, key=lambda w: (len(w['code']), w['code']))
        prev = set()
        all_nodes, all_texts = set(), set()
        for i, w in enumerate(ws):
            ents = gen[w['wid']][:TOPN]
            seqs, sufs, texts = [], [], []
            lc = 0
            for _, txt, lead in ents:
                p = tuple(t.pieces(txt))
                if not p:
                    continue
                seqs.append(p)
                texts.append(txt)
                lt = len(t.pieces(lead)) if lead and txt.startswith(lead) else 0
                lc += min(lt, len(p))
                sufs.append(p[min(lt, len(p)):])
            if not seqs:
                continue
            nd = nodes_of(seqs)
            nsuf = nodes_of([s for s in sufs if s])
            n_win += 1
            naive += sum(len(s) for s in seqs)
            sent_tok += len(seqs)
            union += len(nd)
            lead_cov += lc
            suf_nodes += len(nsuf)
            f = len(nd - prev)
            r = len(nd & prev)
            fresh += f
            reused += r
            suf_fresh += len(nsuf - prev)
            g_fresh += len(nd - all_nodes)
            g_reuse += len(nd & all_nodes)
            g_suf_fresh += len(nsuf - all_nodes)
            s_hit = sum(1 for x in texts if x in all_texts)
            s_reuse += s_hit
            cl = len(w['code'])
            bk = ('2-4' if cl <= 4 else '5-7' if cl <= 7 else '8-11' if cl <= 11
                  else '12-15' if cl <= 15 else '16+')
            cb = by_clen[bk]
            cb[0] += 1
            cb[1] += sum(len(s) for s in seqs)
            cb[2] += len(nd)
            cb[3] += len(nsuf - all_nodes)
            cb[4] += len(nd & all_nodes)
            cb[5] += s_hit
            all_nodes |= nd
            all_texts |= set(texts)
            b = by_len[min(i, 6)]
            b[0] += sum(len(s) for s in seqs)
            b[1] += len(nd)
            b[2] += f
            b[3] += r
            b[4] += 1
            prev = nd

    print(f'\n[规模] 参与统计 {n_win} 键（{len(multi)} 个上文组）')
    print(f'  每键句子数 {sent_tok/n_win:.2f}；句子平均 token '
          f'{naive/max(sent_tok,1):.2f}')
    print(f'  朴素（5 条各跑一遍）每键 {naive/n_win:.2f} token')
    print(f'  前缀树（共享前缀，一次批量 prefill）每键 {union/n_win:.2f} 节点'
          f'（省 {100*(1-union/max(naive,1)):.1f}%）')
    print(f'  再叠加跨键复用：新算 {fresh/n_win:.2f} 节点 / 复用 '
          f'{reused/n_win:.2f} 节点（复用率 {100*reused/max(union,1):.1f}%）')
    print(f'\n[首词复用] 句子首词 token（词级窗里已算过，句子 CE 可白拿）'
          f' 每键 {lead_cov/n_win:.2f} / {naive/n_win:.2f} token'
          f'（{100*lead_cov/max(naive,1):.1f}%）')
    print(f'  扣掉首词后仍需 decode：前缀树 {suf_nodes/n_win:.2f} 节点/键'
          f'（占朴素 {100*suf_nodes/max(naive,1):.1f}%）')
    print(f'  其中跨键未算过（真正增量）：{suf_fresh/n_win:.2f} 节点/键')
    print(f'\n[ctx 作用域全局缓存]（任何更早的键算过的都可复用，不只上一键）')
    print(f'  前缀树节点 新算 {g_fresh/n_win:.2f} / 复用 {g_reuse/n_win:.2f}'
          f'（复用率 {100*g_reuse/max(union,1):.1f}%）')
    print(f'  扣首词后仍需 decode：{g_suf_fresh/n_win:.2f} 节点/键'
          f'（朴素 {naive/n_win:.2f}，省 {100*(1-g_suf_fresh/max(naive,1)):.1f}%）')
    print(f'  整句结果直接命中（同句文本早先算过）：{s_reuse/n_win:.2f}/'
          f'{sent_tok/n_win:.2f} 句（{100*s_reuse/max(sent_tok,1):.1f}%）')
    print('\n[按码长]（真机打十几个字落在 12+/16+ 档）')
    for k in ('2-4', '5-7', '8-11', '12-15', '16+'):
        if k not in by_clen:
            continue
        n, a, u, f, r, sh = by_clen[k]
        print(f'  码长 {k:<5} 键 {n:>5}  朴素 {a/n:6.2f}  树 {u/n:6.2f}'
              f'  新算(扣首词后) {f/n:6.2f}  复用 {r/n:5.2f}'
              f'  句命中 {100*sh/max(n*5,1):5.1f}%')
    print('\n[按键位置]（组内第 i 键；第 1 键无跨键复用）')
    for i in sorted(by_len):
        a, u, f, r, n = by_len[i]
        print(f'  第 {i+1} 键: {n:>5} 次  朴素 {a/n:6.2f}  前缀树 {u/n:6.2f}'
              f'  新算 {f/n:6.2f}  复用 {r/n:6.2f}')


main()
