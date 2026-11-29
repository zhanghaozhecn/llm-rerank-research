# 用 MNN-Pocket-0.3B Q8_0 补算 luna_mixed 的窗口 CE，写到独立目录（不污染 0.6B 的 ce/ 与 ce64/）。
# sid 口径复用 corpus_std.window_key_ctx，与 luna_mixed_lib.run_ce 完全一致。
# 用法: python -I _run.py run_mnn_luna_ce.py [--limit N]
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, 'D:/llm-rerank/llm-rerank-research/eval/lib')
sys.path.insert(0, 'D:/llm-rerank/llm-rerank-research/eval/calib')
import corpus_std
import luna_mixed_lib as L

MODEL = 'D:/gguf_models/mnn-pocket-0.3b-base/MNN-Pocket-0.3B-Base-Q8_0.gguf'
OUT_DIR = L.OUT / 'ce_mnn_q8_0'


def main():
    limit = 0
    if '--limit' in sys.argv:
        limit = int(sys.argv[sys.argv.index('--limit') + 1])
    src = L.OUT / 'ce_input.jsonl'
    lines = []
    with open(src, encoding='utf-8') as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            d = json.loads(line)
            lines.append((d, corpus_std.window_key_ctx(d['context'], d['cands'])))
    print(f'输入 {len(lines)} 窗（{src.name}）', flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = OUT_DIR / 'results.jsonl'
    have = set()
    if res.exists():
        with open(res, encoding='utf-8') as f:
            for line in f:
                try:
                    have.add(json.loads(line)['sid'])
                except Exception:
                    pass
    todo = [(ln, sid) for ln, sid in lines if sid not in have]
    print(f'已有 {len(have)}，待算 {len(todo)}', flush=True)
    if not todo:
        return

    env = dict(os.environ)
    env['SIM_NO_CE_PIPE'] = '1'
    env['SIM_THREADS'] = '14'
    payload = ''.join(json.dumps(ln, ensure_ascii=False) + '\n'
                      for ln, _ in todo).encode('utf-8')
    cmd = [str(L.SIM_CPU), MODEL, '--ce', '--ngl', '0', '--ctx', str(L.MAX_CTX)]
    p = subprocess.run(cmd, input=payload, capture_output=True, env=env,
                       timeout=7 * 86400)
    out_lines = p.stdout.decode('utf-8', 'replace').strip().split('\n')
    if p.returncode != 0 or len(out_lines) != len(todo):
        raise SystemExit(f'sim rc={p.returncode} 输出 {len(out_lines)} ≠ 输入 {len(todo)}\n'
                         + p.stderr.decode('utf-8', 'replace')[-800:])
    with open(res, 'a', encoding='utf-8') as f:
        for (ln, sid), ol in zip(todo, out_lines):
            r = json.loads(ol)
            f.write(json.dumps({'sid': sid, 'scores': r.get('scores', {}),
                                'ce': r.get('ce', {}), 'ntok': r.get('ntok', {})},
                               ensure_ascii=False) + '\n')
    print(f'写入 {len(todo)} 行 -> {res}', flush=True)


main()
