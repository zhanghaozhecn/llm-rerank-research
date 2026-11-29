# 以 -I（隔离模式）运行同目录脚本，同时把本目录加入 sys.path 以便本地模块导入。
# -I 会移除脚本目录且忽略 PYTHONPATH，故需显式插入。
# 用法: python -I _run.py <script.py> [args...]
import os
import runpy
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(here))))  # eval/ （corpus_std 等在 eval/lib）
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(here)), ''))  # eval/calib
sys.path.insert(0, os.path.abspath(os.path.join(here, '..', '..')))  # eval/calib
script = sys.argv[1]
sys.argv = [script] + sys.argv[2:]
runpy.run_path(os.path.join(here, script), run_name='__main__')
