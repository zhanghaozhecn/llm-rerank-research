# 统计 prefix_big 侧新模型 CE 的缺口规模，并生成 sim 输入（64 池口径，与
# build_prefix_big.assemble64 / 53 特征门训练行同构）。
# 只统计与现有缓存（luna 侧 ce_mnn_q8_0）不重叠的 sid，并给出耗时估计。
import json
import sys
from pathlib import Path

ROOT = Path('D:/llm-rerank/llm-rerank-research')
sys.path.insert(0, str(ROOT / 'eval' / 'lib'))
sys.path.insert(0, str(ROOT / 'eval' / 'calib'))
import luna_mixed_lib as L  # noqa: E402

PB = ROOT / 'eval' / 'prefix_big'
OUT = Path(__file__).parent / 'pb_ce_input_mnn.jsonl'


def gen_map(path):
    out = {}
    for line in open(path, encoding='utf-8'):
        f = line.rstrip('\n').split('\t')
        if len(f) != 7:
            continue
        out.setdefault(f[0], 0)
        out[f[0]] += 1
    return out


def main():
    cands = json.load(open(PB / 'cands64.json', encoding='utf-8'))
    print(f'cands64 码数 {len(cands)}', flush=True)
    have = set()
    for p in (L.OUT / 'ce_mnn_q8_0' / 'results.jsonl',):
        if p.exists():
            for line in open(p, encoding='utf-8'):
                try:
                    have.add(json.loads(line)['sid'])
                except Exception:
                    pass
    print(f'已有 MNN CE {len(have)} 行（luna 侧）', flush=True)

    wins = [json.loads(l) for l in open(PB / 'windows.jsonl', encoding='utf-8')]
    print(f'windows {len(wins)}', flush=True)

    for name in ('gen.tsv', 'gen_trim.tsv'):
        gm = gen_map(PB / name)
        n_win = n_line = n_new = 0
        sids = set()
        for w in wins:
            if w['wid'] not in gm:
                continue
            pool = cands.get(w['code'], [])[:L.K_COLLECT_EXT]
            if not pool:
                continue
            n_win += 1
            for ln, sid in L.ce_lines(w['ctx'], [c[0] for c in pool],
                                      k_pool=L.K_COLLECT_EXT):
                n_line += 1
                if sid not in sids and sid not in have:
                    sids.add(sid)
                    n_new += 1
        print(f'{name:<14} 有 gen 窗 {n_win}  CE 行 {n_line}  新需 {n_new}'
              f'  估计 {n_new/12.4/3600:.2f} h @12.4 行/s（单进程 14 线程）',
              flush=True)
        if True:
            dst = OUT.with_name(OUT.name.replace('.jsonl', '_' + name.replace('.tsv', '') + '.jsonl'))
            with open(dst, 'w', encoding='utf-8') as f:
                done = set()
                for w in wins:
                    if w['wid'] not in gm:
                        continue
                    pool = cands.get(w['code'], [])[:L.K_COLLECT_EXT]
                    if not pool:
                        continue
                    for ln, sid in L.ce_lines(w['ctx'], [c[0] for c in pool],
                                              k_pool=L.K_COLLECT_EXT):
                        if sid in done or sid in have:
                            continue
                        done.add(sid)
                        f.write(json.dumps(ln, ensure_ascii=False) + '\n')
            print(f'输入已写 {dst}（{len(done)} 行）', flush=True)


main()
