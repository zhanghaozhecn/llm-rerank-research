# 漏斗在 MNN CE 上重出总表（README「重算清单」item 6）。
# 行集 = post_ce_mnn.py 产出的 26,071 行；cohort 用 big 的 MNN cohort。
import sys
from pathlib import Path

ROOT = Path('D:/llm-rerank/llm-rerank-research')
sys.path.insert(0, str(ROOT / 'eval' / 'lib'))
sys.path.insert(0, str(ROOT / 'eval' / 'calib'))
import prefix_confirm_funnel as F  # noqa: E402

HERE = Path(__file__).parent
F.COHORT = HERE / 'cohort64_big_mnn.jsonl'
F.DATA = HERE / 'prefix_class_rows_budget64_mnn.jsonl'
sys.argv = ['prefix_confirm_funnel.py', '--data', str(F.DATA)] + sys.argv[1:]
F.main()
