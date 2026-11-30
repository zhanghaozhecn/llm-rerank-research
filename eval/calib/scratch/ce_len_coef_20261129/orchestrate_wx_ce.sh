#!/bin/bash
# 万象池 CE 重跑编排（2026-11-30）：等 big windows 探针 → gen 新窗 → 补 trim →
# big 64 池计划/探针 → 重生成 CE 输入 → big CE（GPU）。
# CE 用 GPU（--ngl 99，单 CUDA 进程；2026-11-30 用户定案）；每步失败即退出（日志可续跑）。
# 2026-11-30 用户定案：**luna 域弃用**（本机语料混入大量打字测试句，不用于标定/测试）。
set -u
cd /d/llm-rerank/llm-rerank-research || exit 1
L=eval/calib/scratch/ce_len_coef_20261129
BIG_LOG=$L/rebuild_windows2_20261130.log
MODEL="d:/gguf_models/mnn-pocket-0.3b-base/MNN-Pocket-0.3B-Base-Q8_0.gguf"
say() { echo "[orchestrator $(date +%H:%M:%S)] $*"; }

say "waiting for big probe ..."
for i in $(seq 1 240); do
  if grep -q "probe done" "$BIG_LOG" 2>/dev/null; then break; fi
  sleep 20
done
grep -q "probe done" "$BIG_LOG" || { say "big probe timeout"; exit 11; }
say "probe done"

say "gen new windows"
python -I eval/calib/build_prefix_big.py gen --procs 4 || exit 21

say "append gen rows to gen_trim"
python -I "$L/append_gen_trim.py" || exit 22

say "big64 plan"
python -I eval/calib/scratch/big64_plan.py || exit 23

say "big 64-pool probe"
python -I eval/calib/scratch/big64_ce.py probe || exit 24

say "big CE input"
python -I "$L/pb_ce_gap.py" || exit 25

say "BIG CE start (GPU)"
SIM_THREADS=14 python -I eval/ce/run_ce_cohort.py \
  --input "$L/pb_ce_input_mnn_gen_trim.jsonl" \
  --out eval/ce_mnn_q8_0 --workers 1 --chunk 500 --ctx 20 \
  --model "$MODEL" --ngl 99 >> "$L/ce_mnnwx_big.log" 2>&1 || exit 31
say "BIG CE done"

say "ALL DONE"
