# eval/ — 评测工具链（2026-11-18 子目录重组）

42 个核心脚本按用途分 7 个子目录（重组前一轮大清洗 140→40、二轮合并 40→30；
2026-11-18 新增延迟/扫参/前沿/拟合工具 7 个：`lib/gguf_bpe`、`calib/fusion_sweep_all`、
`bench/latency_synth`、`bench/latency_grid`、`tools/pareto_front`、`tools/plot_latency`、
`tools/fit_prefill`；2026-11-20 新增 `calib/matrix_2x2`（LLM×词频四格，复用
fusion_sweep_all 装载器）与 `tools/audit_article_session`（真机文章逐词审计：
文章↔语料↔debug↔账本四方对照，见 freq-fusion-research.md 审计节）；
旧脚本见 `legacy-20261117/removed-scripts-20261117/`）。报告与工作数据 TSV
统一落 **eval 根**（`corpus_std.EVAL`），与本目录既有历史产物同目录。

## 目录与脚本

- **lib/**（10）共享模块，均可 import 亦可直接运行：
  `corpus_std`（口径单源: PROJ/EVAL、词典/语料解析、FormulaReplay、
  window_key、CE 缓存规范、**`is_nofreq`**——2026-11-24：W 行 `flags`
  含 `nofreq` = 无上文窗，窗内无 CE，CE/融合分/名次算术分析须剔除或
  单独统计）、`summary_4x4`（4×4 终表 + cohort_matrices/
  user_matrices/build_ce_matrix）、`derive_pairfix_ratio`（load_w2codes/
  load_domain/FADE 库；**load_domain 的累计项按词+码计数 = 生产口径**）、
  `calibrate_model`（kCeW×β 标定，`--protocol split|4half`）、
  `cohort_layer1_feat`（layer_eval）、`prep_cohort`（队列模拟引擎）、
  `pairfix_pron`（读音证据库）、`audit_xlsx`（TSV↔XLSX）、
  **`gguf_bpe`（2026-11-18：GGUF 词表复刻的字节级 BPE，选 3-token 候选/量 ctx 覆盖）**、
  **`wxgram`（2026-11-23：万象 LTS `.gram` 纯 Python 读取——Rime::Grammar/1.0
  与 DartsGrammar/3 双格式、Darts 双数组 lookup、`Octagram::Query` 复刻）**、
  **`ce_cache`（2026-12-02：通用 CE 缓存——sid = `window_key_ctx(ctx, 候选窗)`
  与 `run_ce_cohort` 同构；load/append/lookup + CE123 加权；换模型只换 `ce_sub`
  目录即可同窗配对，每个模型只算一遍）**
- **prep/**（7）语料/队列/用户域准备：`build_segment_cache`、
  `cohort_unigram`、`hanlp_seg_worker`（HanLP 常驻子进程, 由
  corpus_std.ensure_segment_cache 拉起）、`prep_cohort_full`（全枚举链）、
  `prep_user_sc`、`build_user_corpus`、`user_corpus_eval`
- **ce/**（1）`run_ce_cohort` = CE 跑批统一入口：anchors/samples/input
  三源 × 分片/线程池并行 × 断点续跑 × `--seed-from` 旧链播种
- **calib/**（33）标定与首选率：`analyze_sc`（单字/词码对 5 合 1）、
  `analyze_sel_by_code`、`grid_ctx_cand`（ctx×候选数网格，生产参数）、
  **`sweep_budget`（2026-11-26：纯 CE 首选率 × CE 预算 B 4–18，真实候选窗 + 生产
  CE 缓存，`budget_mask` 与 llm_filter 同构；替代旧 tok×cand 网格；产物
  `eval/sweep_budget_*.tsv`）**、
  `compare_models`（多模型同窗对照）、`fusion_joint`（单格联合扫参）、
  **`fusion_sweep_all`（2026-11-18：逐 (模型,ctx,k) 全网格扫参，
  输出 err / honest(split-half) / err_prod）**、
  **`matrix_2x2`（2026-11-20：LLM×词频四格（引擎序/层1/纯CE/两层融合），
  `--ce` 传完整 CE 目录名，固定生产点参数，双链可复算）**、
  **`length_formula_sweep`（2026-11-24：CE 权重 × 长度项联合标定——F0 现行 /
  F1 加权均值 / F2 n^α / F3 λ·n / F4 组合；复用 fusion_sweep_all 装载器）、
  `lenformula_compare`（定点复核 / `--isolate` 固定权重隔离 α/λ）**、
  **`build_luna_mixed`（2026-11-24：luna 混合窗 cohort——句子→逐字音节→
  窗口网格→无头引擎探针→CE/组句/全句 CE 批补，子命令
  sentences/windows/ce_input/gen/genfull/assemble）、`luna_mixed_lib`
  （探针、插件 DLL 批跑、按需补算的公共件 + `luna_mixed_gen.lua` 驱动）、
  `luna_mixed_eval`（混合窗上的排序公式族评测）、**`luna_mixed_budget`（2026-11-26：CE 预算 12 窗 vs 旧 6/16 窗——覆盖/窗宽/融合 wrong·nonideal 与公式族复核；预算窗 wrong 36.41%、覆盖 77.88%，旧 6 窗 45.41%/62.76%；产物 `eval/luna_mixed_budget.txt`）**、
  **`luna_mixed_pool64`（2026-11-26：收集池 16 → 64——探针上限 32→64（前 32 条逐字一致）、
  CE 池扩到 64（新算 124,671 行；sid 含整块词表，块 2–7 与旧块不重叠，故只有首块复用）、
  cohort64 组装与 16/32/64 + 预算窗并排；子命令 probe/gap/ce/assemble/compare，
  `ce` 按批断点续跑，驱动 `luna_mixed_pool64_ce_loop.bat`；产物 `cands64.json` /
  `cohort64.jsonl` / `ce64/results.jsonl` / `eval/luna_mixed_pool64.txt`；
  **2026-11-26 已完成**：ce64 新算 109,026 行、ce64 共 146,405 行全齐、0 真缺口
  （7 条单候选窗的「〇」补位无 CE，生产本就不重排，assemble 计为 pad 不计 miss）；
  结果 16→64 池 wrong 36.15%→29.44%、nonideal 54.41%→52.75%，预算 12 @ 64 池
  nonideal 52.43%）**、
  **`prefix_confirm_funnel`（2026-11-29：前缀自动确认的总效果——组合区
  首词漏斗 N→M→T→OK；wiki 大 cohort（prefix_big 12,001 句）+ 现 0.6B CE
  缓存，**不用用户语料**；只取 m=0 窗（后面词是平移，按窗统计会重复计数）；
  同一组合取最早 L 的窗模拟逐键第一枪；**guard（剩余 <2 音节）是设计内
  不可确认，从分母移除** Nc = N − guard（guard 含码长<4 的 256：实测裁剪版
  ngram 无一可确认）。**门 = 53 特征模型 + ctx≥4 ∧ srem≥2 ∧ ta 黑名单**
  （2026-11-29 定案：p 与码长不设门；`ctx≥4` 实测删掉后触发量反降，故保留；
  **ctx≥1 token 是 CE 的计算条件不是门**）。OOF（全行 26,145 行重训、5 折
  按句、τ=0.935）：N=12,001 / guard=1,776 / Nc=10,225 / M=4,301 /
  T=3,456 / OK=3,422 → T/Nc=33.80%、T/M=80.35%、OK/T=99.02%、
  OK/Nc=33.47%；旧门 P≥0.95 对照 T/M=76.01%/94.37%。**`--decomp`**：
  完整损失分解（读 cohort64 的 eng）——no_gen 2,247、结构 1,597
  （not_span_first 1,114 + lead_absent 481 + 2）、模型<τ 635、上文<4 177、
  ta 33、抽样 2,080。**`--sweep`** 给出 99.0% 操作点。
  **1-token 上文 CE 修复（2026-11-29）**：训练行 209 行 ctx 恰 1 token 的
  内嵌 CE 是锚前旧值 → 按锚后缓存重建（26,085→26,145 行，ok 零翻转）；
  修复后「去 p+ctx」在 99.0% 精度下 T 由 3,525 降到 3,463（去 ctx 反 −9，
  去 p +24）——早先 +78 是旧 CE 虚高假象，最终采用「去 p、留 ctx≥4」。
  **组句空键裁剪 2,244 能出句**，
  其中 1,195 组合出现可判定形状首词窗（660 guard / 389 lead 不在池 / 3 无句），
  评分待重建 cohort+CE。产物 `eval/prefix_confirm_funnel.txt`；**⚠ 以上全部为
  0.6B 口径——2026-11-29 晚生产模型换 MNN-Pocket-0.3B，CE 缓存 / 训练行 /
  门模型 / τ 需按新模型重算（清单见根 README「生产模型换代」节）**）**、
  （旧指标脚本 2×2 / precision / chain / by_position / real_corpus /
  guard_syllables 已于 2026-11-29 随漏斗脚本上线删除；历史结论见
  `freq-fusion-research.md`）、
  **`token_bucket_sweep`（2026-11-25：按候选总 token 数分桶的 CE 系数标定
  ——1-token 固定 1，其余 5 个系数 (a21,a22,a31,a32,a33) 随机采样+坐标下降
  联合搜索；句子分半诚实；产物 `eval/token_bucket_sweep.txt/.tsv`。
  6 窗结果 = wrong −0.15pp / nonideal −1.54pp，未改生产常数。
  **2026-11-28 锚口径重跑**：top6 选点与锚前完全一致、指标小幅改善；
  budget A→B 半区选点平缓面移动（±0.2pp 噪声级）→ 生产权重维持不动
  （txt 报告为旧手写版，现行脚本只写 tsv）**。**
  **`--window budget`（2026-11-26）**：预算窗下 36.42/54.61 → 36.16/51.22
  （−0.26 / −3.39pp），参数 a21=0.75/a22=1.00/a31=1.00/a32=0.70/a33=0.35；
  收益仍以 nonideal 为主，**生产常数未改**；产物 `*_budget.tsv`）**、
  **`build_prefix_big`（2026-11-25：前缀确认大 cohort——wiki 12,001 句（8×）
  与 luna_mixed 完全同口径；**只对判定区窗算 CE**（P≥0.5 ∧ lead 在引擎池同
  span ∧ 剩余 ≥2 音节，约 21% 窗），CE 落 luna_mixed 共用缓存；子命令
  sentences/windows/gen/ce/assemble）**、
  **`prefix_confirm_model`（2026-11-25：46 特征 + LightGBM/逻辑回归 + 结构性
  错判挖掘——句子奇偶分半诚实协议；易错项判据 = 错误率 CI 下界 > 1/(1+K) 才
  禁用、点估计超才加强；产物 `eval/prefix_confirm_model.txt`。
  结果（15,746 行 / 13,482 触发 / 错 820）：树模型 **+4.45pp**（93.92→
  98.37%，同触发量）、3 特征线性 `logitP/ce1/wm` **+3.10pp**；错确认
  **99.1% 是同音异字**；**ta 族（他/它/她/他们/它们/她们）40 触发 13 错
  （user 域 8/10）→ 禁用 +0.07~0.08pp（user 域 +0.55pp）**，数据挖掘式
  名单不做（两半不重合）；树模型部署成本 150 树/15 叶 = 130KB / 34µs
  （`export` 子命令导出平坦 Lua 表，与 LightGBM 对拍 <1e-12））**、
  **`export_prefix_gate`（2026-11-25：训练 + 双导出落地物——**53 特征 =
  41 可部署 + 12 项 `ss_*` CE 分布** / 300 树 / τ 由 OOF 90% 量分位
  （τ=0.973286、99.22%）；同时写 Lua 平坦表与 C++ 头文件
  （含 8,421 字字频表），落地到插件 `user/prefix_gate_model.lua` 与源码
  `librime/src/rime/gear/prefix_gate_model.h`）。**2026-11-29 增 `--rows-file`
  / `--tau`**：任意行文件全行训练 + 显式 τ；产 `eval/lgb/prefix_gate_model_full.
  {lua,h}`（26,145 行 / τ=0.945，**候选未部署**；0.6B 口径，换模型后需重训））**、
  **`xgb_vs_lgb`（2026-11-25：LightGBM vs XGBoost 同预算对照——同 41 特征 /
  同 OOF 分半 / 同 τ 规则；`--tune` 两库各扫 8 组超参、`--export` 导 XGB
  平坦表。结论 = 两库最好点 99.10% 对 99.10%（错误集 92/110 重合、判门
  76 µs 对 76 µs），**不换库**；XGB 移植需 float32 `<` 语义（double 比
  33% 行走错分支）**）、
  **`sentence_ambiguity`（2026-11-25：「最优组句 ≠ 实际句」能否当禁用信号
  ——oracle 分组 / 运行期句尾稳定性 / 同 span 竞争 / 挖码名单复现性 /
  叠在模型上的增量。结论 = 判据恒真（88% 触发）且依赖真值，运行期代理零
  区分度，能落地部分已在模型特征里，挖码名单两半不重合且无增量；
  产物 `eval/sentence_ambiguity.txt`）**、
  **`user_freq_feat`（2026-11-25：用户词频进树模型——wiki 预打 30k/79k 词
  冻结账本，eff/uni 各 2 项 + 差值加进 53 特征。结论 = 90% 量下零增益
  （99.22% 不变）、同量 +0.10~0.15pp；方向对（正确窗 uni 中位 8 vs 错误 2）
  但属语料词频、与 char_freq 同源，不加）**、
  **`short_ctx`（2026-11-25：短上文精度——句首窗截断 before 为 0–7 字，
  重跑组句+CE 后按生产口径判门；**12,000 句 / 96,000 变体**扩样版：
  0 字 **90.89%**（856 次 78 错）→ 取消；1 字 98.17%（p=0.0007）、
  2–3 字 99.20%（p=0.0014）都显著低于 4–7 字的 **99.81%** → 建议下限抬到
  ≥4 字；1 字与 2–3 字无显著差异（p=0.16），真正分界是 ≤3 vs ≥4。
  **2026-11-28 锚口径重跑**（96,000 变体 CE 全命中 + 旧模型 τ=0.973286
  隔离轮，见根 README 锚节清单③）：n≥2 与 11-25 逐字节一致；n=1 样本
  1,548→1,963（锚修复退化窗）、精度 97.68%；**≥4 字下限不放宽**）**、
  **`ce_bias_share`（2026-11-26：**字-音节 CE 偏置**转化式标定——贝叶斯
  `P(字|上文,读音) ∝ P(字|上文)·P(读音|字)`，候选式 T1 `λ·log share` /
  T2 logit / T3 尾部截断 / T4 上限；评测 = 单字档 top-1（前缀确认结构证据），
  16 池冷账本 12,819 窗：基线 78.72% → λ=1 **79.65%（+0.94pp）**，λ 不敏感；
  wiki 域「高频字低读被 CE 抬高」仅 6 例（主错因不在此），待真实打字域复核；
  产物 `eval/ce_bias_share.txt`。**2026-11-28 锚口径重跑**：16 池
  79.07%→80.00%（+0.94pp）、64 池 74.93%→76.33%（+1.40pp）——**λ=1 仍最优**，
  生产 ce_bias.tsv 不变（生成器与锚无关）**）**、
  **`scratch/ce_ctx_anchor_20261128/n0_{rerank,firstword}.py`（2026-11-28
  深夜：**n=0 真空上文锚收益专项**，见根 README 锚节清单⑧——
  `n0_rerank` = cohort m=0 句首窗两臂切片（生产口径：条件真值∈池、真值=
  完整词覆盖），结论 = 锚净效应随码长符号翻转；`n0_firstword` = wiki
  95.9 万条正文首句首词 Top10k 三臂（引擎原序 / 整句显示序 span 分组 /
  锚·span 分组），结论 = 首词人群锚加权 +25.52pp 净害；**定案 n=0 维持
  freq_only，若重启必须 ≥6 字母码长门**。**重放陷阱**：裸「。」反事实
  CE 须 `SIM_CTX_ANCHOR=0` 落共享临时目录 `n0_bare_punct_ce/`——主缓存
  ctx=「。」的 sid 行是「。。」锚口径，不可写回）**、
  **`reading_share`（2026-11-25：多音字读音占比——万象 jichu+shici 建字→
  读音权重表（缓存 `eval/char_readings.tsv`），候选 code span × 文本 DP 对齐
  取 P(读音|字)；按最小 share 分桶 + 5 个特征进模型。结论 = 近 1:1 档最差
  （92.86%，与用户提醒一致）但只占 0.3%，加特征无增量；
  `ss_cf_gap`（字频差）同样无增益，已回退）**、
  **`wm_budget`（2026-11-26：字词模式 CE2+CE3 总预算重放——层1 序、1-token
  免费；B=4/6/8/9/12 选重率 3.42/3.15/3.02/2.96/2.96%，B≥9 贴全池上限、
  B=12 = 旧 6 候选；总预算 4–18 全表在输出）**、
  **成本实测 `eval/tools/score_bench*.lua` / `ce_bench.lua`（2026-11-26：
  1-token 候选 0–1ms、多 token 按首 token 成行 ≈8.5ms/行、64 真实候选
  285ms；Step2/3 归一化改为按行一次后同词 64 条 205→38ms）**、
  （真机/词位口径的旧指标 `confirm_by_position` / `confirm_real_corpus`
  已于 2026-11-29 删除，统一由 `prefix_confirm_funnel` 的组合首词漏斗替代）、
  **`ss_ce_dist`（2026-11-25：CE **分布**特征扩展——同 span（lead 那段码）
  同音簇的 CE 熵/质量占比/极差/相对 margin/近似平局数（12 项）+ 整窗分布
  （4 项）；同 cohort 重算缓存 `eval/prefix_model_rows_v2.jsonl`。结论 =
  90% 量 99.09→**99.23%**（错 110→93，bootstrap CI 排除 0、随机列对照组
  更差），win4 无增益（与 wm/n_window ρ≈1）；**ss12 已落地**（53 特征模型，
  τ=0.973286 / 99.22%）；产物 `eval/ss_ce_dist.txt`）**、
  **`prefix_class_gate`（2026-11-26：同档比较（class-first）大样本验证——
  重建全部 class-first 行（旧脚本只收融合序第 1），特征按生产口径以 lead
  为锚；两窗口口径 top6 / CE 预算 12，句子 5 折 OOF。结构精度：新增触发
  budget 78.72%（top6 73.51%）、旧规则 96.21%；经树模型门后新增 98.5–99.6%，
  同精度下总确认量 +8%（budget V2 108%）/+20%（top6 V1 120%）→ **保留同档比较**。
  +16 项档位/跨档 CE 差特征无增益（V3−V2 跨口径符号不一致、CI 跨 0）→
  **维持 53 特征、不重训**。`cross` 子命令 = top6 训练→预算窗测试；产物
  `eval/prefix_class_gate*.txt` / `eval/prefix_class_cross.txt`）。
  **`current`（2026-11-26：固定发布 τ=0.973286 的召回/精度）**：整体
  可判 22,319 → 确认 15,912（**99.42% / 召回 71.29%**）；旧规则 99.62% /
  76.80%，新增 98.55% / 54.69%。四格（ngram lead × LLM 首词字数）：
  1/1 99.77% 召回 70.83%、1/多 100% 36.91%、多/1 98.51% 55.46%、
  多/多 99.42% 86.39%。**`ablate`（53 特征分组 LOO）**：只有
  ngram/lead 先验（−0.12pp / AUC −0.0094）与 ss12（−0.12pp / −0.0070）
  有实质贡献，其余组 Δ≤±0.05pp；最小 4 特征 p/d/ce1/wm 差 0.68pp。产物
  `eval/prefix_class_current.txt` / `eval/prefix_class_ablate.txt`）；**2026-11-26 晚已按新规则重训树**（训练集 = 预算窗 class-first 22,319 行、53 特征、5 折 OOF；τ=0.977630192，运行点 OOF 99.46% / 召回 75.80%；导出命令 `export_prefix_gate.py --rows class --min-ctx 4 --folds 5`）**
  **动态前缀门（2026-12-01）**：`prefix_dyn_gate`（build / train / export；`FEATS_BASE` 59 + `FEATS_NEW` 17 = 76 维，`--dict` 给万象词表则带词典词性）、`dyn_pfx_parity`（源码 dump ↔ 训练侧 `build_window` 逐维）、`dyn_pfx_lua_check`（lua `smoke_prefix_dyn.lua` 输出 ↔ 源码 dump）、`gen_dyn_lua_cases`（dump → lua 用例）；`scratch/dyn_feat_probe`（增量实验）、`scratch/dyn_prefix_len_bias`（CE 首选率的长度偏置量化）。
- **pairfix/**（4）现行链：`pairfix_pipeline`（SOP 驱动）、
  `derive_pairfix_full`（唯一现行推导）、`audit_tool`（batch/merge/deploy
  三合一）、`audit_review_union`（M1–M8 机械审查）
- **bench/**（7）`speed_bench`（推理速度）、`ctx_latency`（ctx×设备均值）、
  **`latency_synth`（2026-11-18：合成最坏情况候选取自 anchors，
  `--metric total|prep|step23` 分别给整窗/预填充/候选段，逐窗 SIM_* 计时）**、
  **`latency_budget`（2026-11-26：CE 预算口径的候选段最坏情况延迟——3-token 花 2、
  2-token 花 1，首/次 token 均两两不同；B 偶数 = B/2 个 3-token、奇数补 1 个 2-token，
  `--budgets 4-18`；产物 `eval/latency_budget_*.tsv`）**、
  **`latency_grid`（ctx×k×设备的分位延迟，均值口径）**、
  `ab_upgrade`（llama.cpp 升级 A/B）、`gguf_types`（GGUF 张量体检）
- **tools/**（21）`check_records_v2`、`run_tests`、`eval_rerank`、
  **`lgb/`（2026-11-25：树模型导出的 Lua 侧基准/加载/对拍四脚本
  （`bench_tree.lua` 通用 `<`/`<=` 两语义、支持 XGB `base` 偏置），
  配套 `calib/prefix_confirm_model.py export` 与 `calib/xgb_vs_lgb.py`；
  150 树/15 叶实测 130 KB / 34 µs/次、对拍 5e-13；300×15 两库均 76 µs）**、
  **`pareto_front`（2026-11-18：(中位延迟, 选重率) 帕累托前沿，可 `--metric
  err|honest|prod`、可选 ctx 池化）**、**`plot_latency`（②③ 的 2×2 拼图，部署档 Q4_K_M）**、
  **`plot_latency_budget`（2026-11-26：③ 的 CE 预算口径三联图）**、
  **`fit_prefill`（T_prefill 线性拟合 + ctx* 选择：<150ms 且 ≤20；`--extra` 可拟合量化变体）**、
  **`audit_article_session`（2026-11-20：真机文章逐词审计，文章↔语料↔debug↔账本四方
  对照 + W.ctx 文档核对 + 融合算术 + 账本对账；`--since/--until` 定会话）**、
  **`wiki_fp_pos`（2026-11-23：wiki 全拼候选位置分布，Collect 上限 16 的依据）**、
  **`precommit_conf_collect` / `precommit_conf_score.lua` /
  `precommit_conf_report`（2026-11-23：「确定前缀预提交」模式效果研究——
  真实引擎取头候选 → LLM 词级 CE → margin→准确率/覆盖率/按键成本；
  结论见设计文档 §十）**、
  **`wx_compat_bench.py`（2026-12-01：万象同口径整句评测——pinned 周刊语料、
  同义归一、macro CER；`engine` 出 top-1/top-3，`llm` 对同一语料做 k=2..5
  句整句 CE 重排（同时报 `sum_ce` 与 `mean_ce`）；需 `rime_cand_probe.exe`
  + 万象兼容沙箱。2026-11-30 语料结果：引擎 top-1 81.82%（与
  `rime_wanxiang_with_gram` 逐句对齐）、字 96.83%；LLM k=3 `sum_ce` 88.07%
  vs `mean_ce` 78.41%；A 路线上限 beam32 top-1 85.23% / top-10 90.34%，见研究
  库 README「万象同口径整句评测」）**、
  **`sentence_gen_gram` / `sgen_llm_rerank` / `sgen_llm3_rerank`（2026-11-23：
  **wiki A/B 产物与数字已于 2026-12-01 退役删除**，以下为历史记录；
  组句候选生成 + LLM 句级重排——任意 Rime 格式 `.gram`（万象 LTS / 官方
  八股文 bgw / 千问内置）+ 万象词库词级 beam 生成 top-5：万象两区命中率
  71%/62%（词表内 83%/85%）、官方 67%/53%、千问 54%/46%；LLM 整句 CE 重排
  top-1 万象 64%/57%、官方 62%/49%、千问 50%/43%；`sgen_llm3_rerank` 用生产
  DLL 的 3-token 加权 CE 做安全基线（万象 56%/41%，明显弱于全句）；配套
  `cpp/sent_score.cpp`（整句 CE 打分，链接同一 llama 静态库）；结论见设计
  文档 §十一）**、
  **`sentence_gen_gram --lm`（2026-11-23 晚：商业输入法 bigram 适配器接入——
  `lib/wxbigram_lm.py`（微信 `lmcnmac.bin`，纯哈希表：CityHash(词对 UTF-8)
  → 16-bit 量化条件分）、`lib/doubao_bigram_lm.py`（豆包 `sys_bigram` S6 +
  `sys.dat` 词表，id 索引 + Katz 退避）；同口径 A/B：微信 56%/41%、
  豆包 56%/32%（词表内 68.4/69.7）；格式推导与阻塞点见
  `商业输入法ngram逆向-微信豆包-2026-11-23.md`）**、
  **`sgen_latency.lua` / `sgen_latency.py`（2026-11-23：5 个组句候选的评分
  延迟基准——生产 3-token vs 插件新增 `llm.score_full` 整句 CE；199 句语料，
  8 线程 p50 65.5 / 252.2 ms；同日两路合并到同一 context 后 56.2 / 200.1 ms，
  回归 `51.0 + 3.99×Σtoken`；结论见设计文档 §11.7，跨键复用测量见 §11.8）**、
  **`ngram_parity_check.py`（2026-11-23 晚：生产组句器对拍——读留档
  `sgen_gram_*.test.jsonl`（**输入集已于 2026-12-01 删除**）→ 跑插件版
  `cpp/ngram_parity.lua`（C++ 组句器）
  → 逐句比对 top-k 文本/分数并复算 hit@k（只数前 k 条）；全参数下
  100/100 一致，生产裁剪参数 14–16ms/句、hit@5 73%/61%；`--t2s` 供繁体
  方案词典口径；结论见设计文档 §11.10）**、
  **`llm_gen_a_index.py` / `llm_gen_a_eval.py`（2026-11-24 夜：**A 路线**——
  拼音约束的 LLM 直接组句，不要 gram、不要 1.7M 词库。索引 = 词表 token 的
  「拼音字母串 → id」（读音取万象单字条、剔叹词野读音、只留简体）；评估 =
  整句/首词/字级 + **约束合规校验**（生成文本拼音逐字母等于输入码）。
  配套 `cpp/llm_gen_a.cpp`（约束 beam search，GPU；另有 `dump-vocab` /
  `selftest` / `next-top` / `mass` / `path-logp` / `beam-ref` 探查模式）与
  `cpp/bench_llm_gen.cpp`（纯延迟基准）。
  **实测（A/B 各 100 句，DIV=4 落点分组 beam）：hit@1 69/63%、hit@5 84/74%、
  首词 89/86%、字级 94.7/91.4%——全面超过 N-gram（50/40、71/62、83/85、85/86）；
  `lead_p≥0.95` 首词精度 95.7/91.9%（同精度覆盖率 70/89%，gram 门仅 42%）。
  代价 = 0.62–0.85s/句（gram 14–16ms CPU）。**注意**：初版曾因两个搜索 bug
  （完成态被丢 + 全局 top-B 压掉长 token 假设）误判为负结论，修正与证据见
  研究库 `freq-fusion-research.md`「2026-11-24 夜（三）」。
  **逐键增量**（`type` 模式，跨键复用前缀 KV）：K=1/rowcap8 每键 40ms（p50 18 /
  p95 80）但 hit@1 掉到 47%；K=2/rowcap24 每键 107ms、54%——质量与延迟强冲突，
  最优形态是 gram 管逐键、A 路线管异步句末。
  **2026-11-24 用户定案：结论记录在案、不采用**（理由 = 逐键延迟进不了按键路径；
  现行架构不变）。**2026-12-01 万象同口径重跑（仅上限参考）**：176 句、
  beam=16；MNN 0.3B（Q8/CPU）top-1 84.66%、top-5 89.77%、单句 2.62s；
  Qwen3-0.6B（Q4/CPU）76.70%/84.66%、6.13s；Qwen3-4B（Q4/GPU）
  84.66%/90.34%、top-10 90.91%、1.53s。0.3B 束宽 8/16/32 的 top-1 =
  84.09/84.66/85.23%、top-10 oracle 90.34%（beam 32）。均低于现行
  “ngram+LLM 3 句重排”的 88.07%，生产不可达）**、
  **`gen_ce_bias_share.py` / `gen_syll_chars.py`（2026-11-26：字-音节 CE 偏置
  表 + 整读表生成器）**——前者按 `char_readings.tsv` / `2-1-字.xlsx` 出
  `(字, 音节) → log 占比`（T1，λ=1，≤0 只打折）；后者按**引擎词库**出
  `音节 → 整读字串`（`syll_chars.tsv`，全拼 419 行/49,446 字，pdsp 603 行/
  9,166 字），供单字「整读 / 前缀简拼」分层与双拼「2 码音 + 形」偏置键解析
  （4 码自动生效）。两表都写各方案目录 `llm_rerank/<方案>/`；分析脚本见
  `calib/scratch/`：`prefix_probe.py`（引擎权重口径的前缀劫持）、
  `tier_probe2.py`（16 池 CE 口径）、`tier_gate_pool64.py`（64 池劫持率 +
  gate 取法结构口径）、`gate_span_eval.py`（「同字数档 vs 同 span 取首选」带
  现役树模型门的离线评估）、`budget_and_gate_single.py`（预算窗行数/CE 行 +
  单字 lead 的 1 字档占位）、`pool64_recal.py`（预算扫描 + 公式族重跑）、`gate_pick_probe.py`（gate 取法解锁窗）**
- **2026-11-27**：`big64_plan.py`（prefix_big 训练行廉价过滤 + CE 缺口估算）、`big64_ce.py`（prefix_big 64 池按需回填：probe64/bench/ce/assemble，只算能成为 gate 训练行的 31,001 窗，CE 写共享 `ce64/results.jsonl`）
- **门 64 池重训主线**（calib，非 scratch）：`prefix_gate_pool64.py`（build = cohort64→span 域训练行；train = 诚实 OOF + 三臂对比 + 导出`lgb/prefix_gate_model_pool64.{lua,h}`，2026-11-27 采用 τ=0.984372）
- **2026-11-27**：`comp_positions.py`（**W 行 v9 `comp` 类标统计**，todo P0-2「确认门新增触发精度」配套）——读 `comp=窗内位次;最终序位次`（只统计带该字段的行，旧行/skip 行不进分母）：①联想窗占比 ②窗内/最终序位次直方图 ③「联想占窗内第 1 位」窗数与占比（= 门新增触发候选窗上界，此前该窗必返回 nil）与「联想占最终序第 1 位」（显示序回归指标，大幅 >0 = 同 span 精确词没压住联想）④C 行 join（`C.ref`→W id，首词取 `path[0]`）：联想占窗首时提交首词==窗首联想词的比例（≈ 若门自动确认窗首联想的正确率）+ 联想被选重的位次分布。`--json` 另存。
- **真机逐键监控**（ime 仓 `scripts/type_monitor_wiki.py`，本机维护）：wiki 长句 × 上文 0-8 字、100ms/键，逐键读 corpus W + debug pfx；2026-11-27 深夜轮验证 重训模型确认链真机触发（日志 `scratch/type_wiki_*.log`，排障叙事见 ime 仓 `memory/fix-history.md`——TSF 三层上文缺陷 + debug 写入器轮转断笔）
- **2026-11-29**：`scratch/ce_len_coef_20261129/`（**按 (Token 数 × 字数) 分键标定 CE123 系数——负结论**，用户指令）：60k wiki 多字词域、留一文章 20 折 OOF（`ui`=`ai`）、生产权重基线层2 **96.817%**（纯 CE 95.257%）；分键臂 **+0.000pp**（56 窗改对/56 改错，CI[−0.035,+0.035]，p=1.00），**全样本 in-sample 上界也只有 +0.060pp**；对照 = 全局重标 +0.028 / 仅 ntok 键 −0.010 / 仅字数键 +0.003 / 粗粒度 +0.022 / **尺度-only −0.067（显著负）**；**按可用位权重和归一 −11.07pp**（= 2026-11-24 F1 加权均值的逐键版本，机理同：归一化翻转 1-token 与多 token 的相对优势，本域 1-token 真值占 65%）。机理 = 错窗 53.7% 同键内、跨键错 margin 中位 2.21 nats（<1 nats 仅 229 窗）、单键 t 曲线**峰顶正是生产 t=1.0**（(2,2) 全网格极差 11.2pp）。**生产常数 (1.0,1.10,0.60) 不动**；CE 求和这一族的权重已饱和，后续该转向窗口内候选对相对特征。报告 `scratch/ce_len_coef_20261129/REPORT.md`（含键分布/系数表/精确 McNemar）；加载器与 `derive_pairfix_ratio.load_domain` 逐元素对拍通过

## 万象同口径沙箱（2026-12-01）

`wx_compat_bench.py` 只负责评测，沙箱需自备（`probe-scratch/wxcompat/` 为
本机样例，不入库）：

1. `shared_data_dir` = `rime-llm-ime/bin/data`；`user_data_dir` = 独立沙箱
   （**不要**用 `%APPDATA%\Rime`）。
2. 沙箱放 `luna_pinyin.schema.yaml`（`engine/filters` 去掉 `llm_filter`）、
   `luna_pinyin.custom.yaml`、`build/luna_pinyin.*`、`wanxiang.dict.yaml`、
   `wanxiang-lts-zh-hans.gram`。
3. 引擎口径 patch：`dictionary: wanxiang`、`enable_user_dict: false`、
   `max_sentences: 3`、`sentence_cutoff_threshold: 0.1`、
   `sentence_over_phrase: false`、`max_homophones: 8`、`max_homographs: 2`、
   `contextual_suggestions: false`、grammar `6/2/-14/-6/-100/-18`。
4. LLM 口径把 `max_sentences` 改 20、`sentence_cutoff_threshold` 改 10、
   `sentence_over_phrase` 改 true（= 生产组句配置）。
5. 第一次跑 `rime_cand_probe.exe` 会自动触发沙箱部署（build 复用，仅重写
   schema）。示例：

```bash
python -I eval/tools/wx_compat_bench.py engine \
  --corpus <public_articles_YYYY-MM-DD.txt> \
  --probe ../rime-llm-ime/bin/rime_cand_probe.exe \
  --dll ../rime-llm-ime/bin/rime.dll \
  --shared ../rime-llm-ime/bin/data --user <sandbox_user> --topn 5
```

## 约定

- 跨目录 import 一律 `sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))`；
  lib 内互导无需 hack（脚本目录自动在 sys.path）。
- `corpus_std.PROJ` = 研究库根、`corpus_std.EVAL` = eval 根——**报告/工作
  数据写 EVAL，链数据写 PROJ**（cohort_* 链、CE 缓存等）。
- **C 行 v8（2026-11-26 整句词频归因）**：尾字段 `path` = `词:码/词:码/…`；
  `iter_commits` 解析为 `path=[(词, 码)…]`（旧行无该字段 = `[]`）；
  `iter_word_stream(expand=True)` 按 path 展开词流——整句模式的词流从
  「句子」变「词」（默认 False = 旧行为，既有标定口径不变）。归因机制
  （已确认段逐词入账 / 提交级 tick / 四重校验）见两版 README
  「整句词频归因」节。
- **W 行 v9（2026-11-27 联想类标）**：尾字段 `comp=窗内位次;最终序位次`
  （1 基、≤20、逗号分隔，空 = 无联想候选）；`iter_events` 解析为
  `comp_window` / `comp_final` 两个 int 元组（旧 14 字段行 = 空元组）。
  用途：离线统计联想/补全候选（原生 `type=completion`，词条码比输入长）的
  位次与选重率——**不要再用「字数 > 音节数」启发式**：同 span 不同切分
  （`余额`=yu+e vs `月`=yue）会误判，组句字数也≠音节数。
- 合并映射与归档原件见 `legacy-20261117/removed-scripts-20261117/merged-20261118/README.md`。
- **无头逐键延迟基准**（ime 仓 `scripts/bench_key.cpp` → `bin/bench_key.exe`，本机维护）：LoadLibrary 指定 rime.dll + 沙箱用户目录逐键 `process_key` 计时，隔离引擎/llm_filter 与 weasel IPC 层；需独占（先停 WeaselServer）。2026-11-27 以它 + 沙箱 A/B 定位「space 被吞」根因 = debug_fusion 逐行写税（整句 +288ms/键），见 fix-history。
