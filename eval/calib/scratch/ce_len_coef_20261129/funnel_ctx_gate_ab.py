# funnel_ctx_gate_ab.py - A/B the "valid context >= N chars" gate on the MNN
# funnel, at a fixed tau. Reuses prefix_confirm_funnel by monkey-patching gate().
# usage: python -I funnel_ctx_gate_ab.py <min_ctx> [extra funnel args]
import sys
from pathlib import Path

ROOT = Path("D:/llm-rerank/llm-rerank-research")
sys.path.insert(0, str(ROOT / "eval" / "lib"))
sys.path.insert(0, str(ROOT / "eval" / "calib"))
import prefix_confirm_funnel as F  # noqa: E402

HERE = Path(__file__).parent
F.COHORT = HERE / "cohort64_big_mnn.jsonl"
F.DATA = HERE / "prefix_class_rows_budget64_mnn.jsonl"

min_ctx = int(sys.argv[1])


def gate(r, sc, tau):
    f = r["f"]
    if not (f["ctx_len"] >= min_ctx):
        return False
    if not (f["srem"] >= 2):
        return False
    if r["lead"] in F.TA:
        return False
    return sc >= tau


F.gate = gate
sys.argv = ["prefix_confirm_funnel.py", "--data", str(F.DATA)] + sys.argv[2:]
F.main()
