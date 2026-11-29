# 在 MNN Q8_0 的 luna CE 上复核「按 token 数分桶」标定。
# 关键：token_bucket_sweep 读的是静态 cohort（eval/luna_mixed/cohort.jsonl，
# 内嵌 0.6B 时代 CE），所以必须先按 MNN CE 重建 cohort —— 且写到独立文件，
# 不覆盖 0.6B 的 cohort.jsonl。
import os
import sys
from pathlib import Path

ROOT = Path('D:/llm-rerank/llm-rerank-research')
sys.path.insert(0, str(ROOT / 'eval' / 'lib'))
sys.path.insert(0, str(ROOT / 'eval' / 'calib'))
import luna_mixed_lib as L  # noqa: E402

MNN_CE = L.OUT / 'ce_mnn_q8_0' / 'results.jsonl'
L.CE_RESULTS = MNN_CE
L.CE_RESULTS_EXT = MNN_CE
L.COHORT = Path(__file__).parent / 'cohort_mnn.jsonl'   # 中间产物留在 scratch

import build_luna_mixed as B  # noqa: E402

print('=== 用 MNN CE 重建 cohort ===', flush=True)
if L.COHORT.exists():
    print(f'  已存在，跳过重建：{L.COHORT}', flush=True)
else:
    sys.argv = ['build_luna_mixed.py', 'assemble']
    B.main()

os.environ['TOKEN_BUCKET_SUFFIX'] = '_mnn'
import token_bucket_sweep as T  # noqa: E402

print('\n=== token_bucket 复核（MNN CE）===', flush=True)
sys.argv = ['token_bucket_sweep.py', '--samples', '1500', '--seed', '1']
T.main()
