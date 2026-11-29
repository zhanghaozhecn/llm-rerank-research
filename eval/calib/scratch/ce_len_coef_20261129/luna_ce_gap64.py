# luna 侧 64 池 CE 缺口（第二阶段用）：现有 MNN luna 缓存只覆盖 16 池，
# 64 池 cohort 还需要 cands[10:20] / [20:30] … [60:63] 这些分块。
import json
import sys
from pathlib import Path

ROOT = Path('D:/llm-rerank/llm-rerank-research')
sys.path.insert(0, str(ROOT / 'eval' / 'lib'))
sys.path.insert(0, str(ROOT / 'eval' / 'calib'))
import luna_mixed_lib as L  # noqa: E402

OUT = Path(__file__).parent / 'luna_ce_input_mnn64.jsonl'


def main():
    cands = json.load(open(L.CANDS_EXT, encoding='utf-8'))
    print(f'cands64 码数 {len(cands)}', flush=True)
    have = set()
    for p in (L.OUT / 'ce_mnn_q8_0' / 'results.jsonl',):
        for line in open(p, encoding='utf-8'):
            try:
                have.add(json.loads(line)['sid'])
            except Exception:
                pass
    print(f'已有 luna MNN CE {len(have)} 行', flush=True)
    n_win = n_all = n_new = 0
    with open(OUT, 'w', encoding='utf-8') as f:
        done = set()
        for w in L.jsonl_iter(L.WINDOWS):
            if w.get('dyn'):
                continue
            pool = cands.get(w['code'], [])[:L.K_COLLECT_EXT]
            if not pool:
                continue
            n_win += 1
            for ln, sid in L.ce_lines(w['ctx'], [c[0] for c in pool],
                                      k_pool=L.K_COLLECT_EXT):
                n_all += 1
                if sid in have or sid in done:
                    continue
                done.add(sid)
                f.write(json.dumps(ln, ensure_ascii=False) + '\n')
                n_new += 1
    print(f'静态窗 {n_win}  64池 CE 行 {n_all}  新需 {n_new}'
          f'  估计 {n_new/12.4/3600:.2f} h @12.4 行/s', flush=True)
    print(f'输入 → {OUT}', flush=True)


main()
