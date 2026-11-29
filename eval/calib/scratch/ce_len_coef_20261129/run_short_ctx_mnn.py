# short_ctx 在 MNN CE 上复跑（README「新模型重算清单」item 5）。
# 两个必须的补丁：
#   ① CE 写入/读取指向 MNN 缓存（原默认 = luna_mixed/ce = 0.6B，会把 MNN CE 写脏）
#   ② 强制 workers=2（脚本内硬编码 8 进程；6 进程 × 6 线程曾整机 0x101 死机）
import sys
from pathlib import Path

ROOT = Path('D:/llm-rerank/llm-rerank-research')
sys.path.insert(0, str(ROOT / 'eval' / 'lib'))
sys.path.insert(0, str(ROOT / 'eval' / 'calib'))
import luna_mixed_lib as L  # noqa: E402

L.CE_DIR = L.OUT / 'ce_mnn_q8_0'
L.CE_RESULTS = L.CE_DIR / 'results.jsonl'
L.CE_DIR_EXT = L.EVAL / 'ce_mnn_q8_0'
L.CE_RESULTS_EXT = L.CE_DIR_EXT / 'results.jsonl'

_real_run_ce = L.run_ce


def run_ce(lines, workers=1, out_dir=None):
    return _real_run_ce(lines, workers=min(int(workers), 2), out_dir=out_dir)


L.run_ce = run_ce

import short_ctx as S  # noqa: E402

sys.argv = ['short_ctx.py'] + sys.argv[1:]
S.main()
