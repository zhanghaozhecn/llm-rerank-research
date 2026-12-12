# GPU 批推理提速：详细实验数据

> 摘自原 `README.md`「GPU 批推理提速」节（2026-11-04 / 2026-11-30）；摘要见 README。

  改判采纳**——选重率层面 2000 窗全融合回放 err −0.05pp / 选重率 +0.05pp / 翻转 4/2000 净改对，
  行为级无影响；生产源码自此绑新镜像（API 迁移三符号）。对拍方法论与构建树纪元考古见研究文档
  "llama.cpp 最新版尝试"（回滚）+"采纳反转"两节（新基建 = `llama.cpp 基线 worktree（本机）` worktree 86b 基线；
  **CE 对拍门禁必须同设备同库**）。

### GPU 跑批 CE（2026-11-30 用户定案：新的 CE 全部用 GPU）

- **范围**：研究侧所有**新增 CE 跑批**（`run_ce_cohort.py --ngl 99`）改 GPU；生产推理仍纯 CPU。
  仍守**单 CUDA 进程铁律**（`--nshards 1 --workers 1`，GPU 作业串行）。
- **运行目录**：`cpp/build_sim/Release_gpu/` = `sim_rerank_gpu.exe`（11-30 重链）+ build-cuda
  同纪元 `llama.dll`/`ggml*.dll`（11-30 重编，镜像 `be89e9330`）；`Release/` 里的 dll 是 11-15
  旧栈，exe 曾与导入库不同纪，故默认改指 `Release_gpu/`（`RIME_LLM_SIM_GPU` 可覆盖）。
- **验证（同日，`eval/calib/scratch/ce_len_coef_20261129/gpu_val_20261130/`）**：
  ① 生产形态 500 窗（≤10 候选/窗，与 `eval/ce_mnn_q8_0` CPU 缓存同窗）：CPU 重跑逐位复现
  （Δ=0）；GPU 平均分差 **+0.0015** / 中位 +0.0031 / p95 0.30 nats，wCE r=0.9995，
  CE 首选一致 **486/500（97.2%）**；
  ② 带标签 500 窗（wiki 真值在 64 池，按 `ce_lines` 10 条分块）：候选相对误差中位 0.57%、
  p95 1.99%；**真值 CE 首选 CPU 83 vs GPU 82**、**MRR 0.3957 vs 0.3953**、每窗 CE-首选一致 495/500。
  结论：差异为浮点上下浮动，无系统性变差。
- **吞吐**：10 候选窗 ≈**22 窗/s**（CPU 单进程 ≈10.6 窗/s）→ 万象 big CE（≈18 万行）≈2.3h。
- **标定语料 2026-11-30 用户定案：只用 wiki big 域**（`prefix_big` 12,001 句）。
  luna 混合域弃用——其 1,500 真实用户句取自本机语料，现已混入大量打字测试句，
  不用于标定/测试（新旧 MNN 行 A/B：big 单域 98.5% 操作点 τ=0.9018 vs 混合域
  τ=0.9025；big 测试集 86.66%/98.502% vs 86.48%/98.526%，结论不动）。
  编排只跑 big CE，`post_ce_mnn.py TAG=mnnwx` 为 big 单域口径（行/τ/漏斗）。
- **硬限制**：sim GPU 路径每窗 **≤10 候选**（`n_seq_max=11`，seq0 + 10 worker）；超过直接
  `GGML_ASSERT(seq_id_dst ...)` 崩。CE 输入由 `luna_mixed_lib.ce_lines` 按 10 条分块，
  正常链路不会触发；**不要**把 64 池整窗直接喂 sim。
- **缓存混合**：CE 缓存按 content-sid 键控、只追加；新池与旧 CPU 行重叠部分自动复用（CPU 值），
  其余 GPU 计算——同一标定池内设备混合按用户定案可接受（差异量级见上）。

---
