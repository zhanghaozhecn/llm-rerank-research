# 在 MNN Q8_0 的 luna CE 缓存上重跑「按 token 数分桶」标定（原脚本默认走 0.6B 缓存）。
# 结果写 eval/token_bucket_sweep_mnn.tsv（TOKEN_BUCKET_SUFFIX），不覆盖 0.6B 历史。
import os
import sys
from pathlib import Path

ROOT = Path('D:/llm-rerank/llm-rerank-research')
sys.path.insert(0, str(ROOT / 'eval' / 'lib'))
sys.path.insert(0, str(ROOT / 'eval' / 'calib'))
import luna_mixed_lib as L

MNN_CE = L.OUT / 'ce_mnn_q8_0' / 'results.jsonl'
L.CE_RESULTS = MNN_CE
L.CE_RESULTS_EXT = MNN_CE
os.environ['TOKEN_BUCKET_SUFFIX'] = '_mnn'

import token_bucket_sweep as T  # noqa: E402

sys.argv = ['token_bucket_sweep.py', '--samples', '1500', '--seed', '1']
T.main()
