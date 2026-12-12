# Chime Route A 整句生成仿制（2026-12-02，正结果）

> 摘自原 `README.md`「旁支与历史结论」节（2026-12-12 拆分）；现行结论见 README。


**先辨清论文里的多种做法**：Chime 键盘路径的生产形态是 **Route A（Tier-1）**——
音节同步的拼音约束自回归 beam search，直接在 12L SNLM 内做
`argmax_Y [log P_LM(Y|C) + log P_channel(X|Y)]`。论文/代码里的其它形态不是这条：
Stage-2 是“统计词格 + 神经重排”，论文自己报告其天花板仅 71.39%；Tier-2
（14B-BI-16L QAT）只在 `Δs < 2.2` 时升级约 14.5% 的查询；H6 双向 listwise judge
是 exploratory；EAGLE-1L / SmartPunct 是提交后的续写/标点头；端到端生成式 P2C
属 related work。v0.22.0 CLI bench 的实际调用是
`decode_constrained_with_proposals_and_entities`：Route A beam（`beam_width=8`）
+ Stage-1 `core.imedict` 满覆盖候选按同一贝叶斯目标重打分后融合；无上文前缀 =
`。，`，有上文 = `。` + 末 96 字；评分 `logit(t) - snlm_log_z`（`log_z=12.521881`）；
`ClosedSentence` 模式加右边界标点 closure（`。，？！`，权重 1.05）；同表面不同
分词用 `logaddexp` 边缘化。

**仿制实现（本机原型，未入库）**：`../probe-scratch/chime_conv/routea12l.cpp`，
llama.cpp CPU + `chime12l-q4km.gguf`；数据直接取官方 v0.22.0 bundle 的
`token_pinyin.json`（24,871 个 CJK token 的读音、2,422 个繁体 token、9,485 个
英文 token）与 `vocab.json`，36,864 词表与 GGUF 逐 ID 对齐。全拼精确音节格 +
token 读音 trie（≤5 音节）→ 字节桶；每桶按 `(parent_seq, pending_token)` 惰性
推进 KV（`llama_memory_seq_cp` 复制父 KV、批量 decode pending），同表面用
`logaddexp` 合并；早筛窗口（`pos<=clamp(n/4,6,8)` 且前 8 名跨度 <6.5 时放宽到
18）、`root/early/late/step` 四档修剪、closure 与 SNLM log_z 均按 Rust 源码
逐项复刻。Stage-1 候选 = 生产 ngram 组句 top-5（`llm_k_20261130.json`），
按同一前缀、同一闭包口径贪心分词后整句重打分，与 beam 候选按文本去重合并。

**wanxiang176 同口径结果**（严格 / 归一 top-1；Chime 为 v0.22.0 macOS 官方 bench；
“union” = ngram top-5 + 引擎 top-20 中按 pypinyin 全拼覆盖过滤后的候选，实际只比
ngram top-5 多出 1 条 `时势造英雄`）：

| 系统 / 配置 | 严格 | 归一 | 冷启动单句 p50 |
|---|---:|---:|---:|
| Chime Route A（官方，beam 8，core.imedict） | 161/176（91.48%） | 166/176（94.32%） | 259.7 ms（M5 Pro） |
| 本仿制：纯 beam 8，无 Stage-1 | 154/176（87.50%） | 159/176（90.34%） | 255 ms |
| 本仿制：beam 8 + ngram top-5 | 162/176（92.05%） | 167/176（94.89%） | 255 ms |
| 本仿制：beam 8 + ngram top-5 + 30 字上文 | 163/176（92.61%） | 169/176（96.02%） | 296 ms |
| 本仿制：beam 8 + union | **163/176（92.61%）** | **168/176（95.45%）** | 275 ms |
| 本仿制：beam 8 + union + 30 字上文 | **163/176（92.61%）** | **169/176（96.02%）** | 309 ms |
| 本仿制：beam 4 + ngram top-5 | 161/176（91.48%） | 167/176（94.89%） | 177 ms |
| 本仿制：beam 4 + union | 162/176（92.05%） | 168/176（95.45%） | 197 ms |
| 本仿制：beam 2 + top-5 | 156/176（88.64%） | 161/176（91.48%） | 152 ms |
| 真值直注（上界，非可用配置） | 164/176（93.18%） | 169/176（96.02%） | — |

n=174（剔除 69/169 两句）同口径：本仿制 beam 8 + union 为严格 161/174
（92.53%）、归一 166/174（95.40%）；加 30 字上文为归一 167/174（95.98%）；
Chime 为 159/174（91.38%）/ 164/174（94.25%）。**结论**：Route A 的机制已复现；
与 Stage-1 融合后在这批 176 句上超过 Chime 官方（严格 +2 句、归一 +2 句，n=174
同向），归一 96.02%（169/176）已到真值直注的归一上界（169/176）；严格还差 1 句
（真值直注 164/176）。beam 4 保归一 95.45%、p50 197 ms；beam 4/8 的归一差距仅
0–1 句。

**互补性**：纯 beam 154、纯 ngram top-5 重打分 149、融合 162/163——beam 与
Stage-1 是互补候选源，融合才是 Chime 的完整形态。融合仅修不坏。剩余 13 句失败：
11 句 Chime 也失败（同音近义/代词，如 说得/说的、大于/大於、它的/他的）；真正只输
Chime 的 2 句：`现在架设个人网站`（真值不在 ngram top-5，也不在引擎 top-20——Stage-1
召回缺口）与`另一个是宽体客机油箱大`（真值在 top-5，但本机 Q4_K_M 打分把“壳机”排在
“客机”前，truth rank 4；Q8 反而更差，属量化近 tie）。

**Stage-1 对齐口径（重要）**：不能直接用 `token_pinyin.json` 的读音做满覆盖过滤——
它按“现代单字主读音”裁剪（和=he），而 benchmark 输入是 pypinyin 生成（和=huo），
会把真值 `微软和苹果` 误判为不覆盖。本实验改用 pypinyin 对候选做全拼覆盖过滤，再
关闭工具内的 token_pinyin 对齐过滤；生产接入应使用引擎候选自带的 `consumed_bytes`
/ 匹配 kind，而不是模型词表读音。

**两个负结果**：① proposal 批量打分（共享 prefix KV + 一次 decode 5 条）p50
36 ms vs 逐条 43–46 ms，但会因 batch 形状的浮点差异翻转 0.014 nats 的近 tie
（`当你移动食指`），增益不值得，已回到逐条打分；② Q8_0 模型 162/167、p50
398 ms，均差于 Q4_K_M（163/168、275 ms），量化不是主要瓶颈。

**代价与增量缓存（2026-12-02 已落地原型）**：单句冷启动 p50 197–309 ms（14 线程
CPU），是现行词级窗口（55.8 ms）的 3–5 倍。已实现 Chime `RouteABeamCache` 同构的
**持久 KV 增量缓存**：缓存每个 src 位置的存活转移（文本 / token 序列 / parent_seq /
lm / chan）；输入单调追加或退格且配置不变时，`reuse_until = common_prefix - 8`，
直接重放 `dt >= reuse_until` 的转移，**不重新 decode 前缀**；新增 seq 用
`llama_memory_seq_cp` 复制父 KV，运行结束按新缓存引用集 `seq_rm` 回收未引用序列。
seq 分配用 free-list（`alloc_seq/release_seq`），`n_ctx=4096`（21 字内约
`n×beam` 条活跃序列）。验证：

- **无损**：30/30 句增量最终 top-1 与冷启动完全一致（`incr_mismatch=0`），beam 8
  与 beam 4 均通过；**追加方向**逐位一致。**退格方向** 29/30 一致，1 句近 tie
  （`发布程序员招聘习` vs `喜`）——根因是旧 run 的 `can_reach_end` 是按旧长输入
  算的端依赖剪枝（搜索优化，不是精确束），旧 run 会剪掉“只能到新短端”的路径；
  严格退格无损需在 shrink 时冷启动，或构建缓存时关掉端剪枝。
- **每键延迟**（14 线程 CPU / Q4_K_M；首 9 键无复用、为冷启动，`warm_*` 只统计
  之后）：beam 8 warm p50 **65 ms**（p90 96），beam 4 warm p50 **39 ms**
  （p90 64）；冷启动对照 255 / 177 ms。beam 4 在 30 句子集上 strict 28、
  norm 28（beam 8 为 28/29）。
- 仍不是“逐键无感”：CPU 上 39–65 ms/键，且 `n_ctx` 对长上文（>21 字）会限制
  活跃序列数；生产建议 beam 4 + 异步修正，或换更大 `n_ctx` / 更激进的
  `reuse_until`。Chime 的 MLX COW KV 是零拷贝，延迟 13 ms/键，CPU 无法直接对齐。

未实现：模糊音/错键、混合简拼、英文/中英混输、动态实体、Tier-2。**音节变形
的统一路径**见下节。

#### 音节变形（简拼/模糊音/双拼）的统一路径（2026-12-03 已落地适配层，默认关）

现状是**三套并存**：ngram 组句自己构造 spelling 表（全拼 + 首字母 + `zh/ch/sh`
两字母缩写，见 `llm_ngram.cc`）；LLM Route A 原型只做精确全拼；引擎的
`speller/algebra` + `Syllabifier` 只服务于 `script_translator`。因此同一段简拼/
模糊音在 ngram 与 LLM 中可能切法/代价不同。

**源码版可以、也建议由 Rime 统一**：`Prism`（词典 syllabary + 方案 algebra）
+ `Syllabifier::BuildSyllableGraph(input, prism, &graph)` 已经产出
`SyllableGraph`，每个边带 `SyllableId`、`SpellingType`
（normal / fuzzy / abbreviation / completion）、`credibility`、`is_correction`。
`script_translator::Evaluate` 每键都在建这张图；`Syllabary` 已通过
`g_llm_publish_syllabary` 发布给 `llm_filter`/`llm_ngram`。做法是加一个
`RimeLattice` 适配层：

1. 把 `SyllableGraph` 转成统一的 `ChannelEdge{start,end,syllable_id,canonical,
   cost,exact,kind}`；`canonical` = `Syllabary[syllable_id]`（规范全拼），LLM 的
   token 读音索引按规范全拼匹配（双拼/简拼都能落到同一音节 ID）。
2. 成本模型仍需自建并与两边共用：`kNormal=0`，`kFuzzy/kAbbreviation` 用统一表
   （ngram 现在简拼罚 `log 0.1`，Chime 的 fuzzy 罚 0.52/次），`kCompletion` 更大；
   `credibility` 可作为初值或直接作为 log 罚。
3. ngram 的 `BuildGraph` 与 LLM 的 `build_lattice` 都改成消费该适配层；先用
   176 句全拼做逐位 A/B（必须与旧版一致），再开简拼/模糊音。

**已落地（2026-12-03）**：`script_translator::Evaluate` 在 `RIME_LLM_LATTICE=1`
时把 `SyllableGraph` 转成 `LlmLatticeEdge`（start/end/规范全拼/SpellingType/
credibility）发布；`llm_filter` 取快照后转成 `llm_ngram::ExternalEdge`；
`llm_ngram::Engine` 新增 `SetExternalLattice`/`ClearExternalLattice` +
`BuildExternalGraph`（finalize 与 `BuildGraph` 同口径：全拼可达时只留全拼边、
`has_multi_normal`/`nsyl_min`/`farthest` 统计一致）。一个实现坑：`syl_ids`
是构建期反向表、`BuildFromDicts` 结束后已清空，`SetExternalLattice` 必须用
常驻的 `syl_names` 临时重建反向表，否则外部边全被丢掉（症状 = 组句器返回 0 句）。

**对拍口径纠正（2026-12-03 晚）**：上午那次「176/176 一致」是**空转**——
`bin\rime.dll` 还是适配层之前的 12-02 18:45 构建，`RIME_LLM_LATTICE` 分支
根本不存在，两侧都走自建 spelling 表。教训：改动 librime 源后必须重编并
**确认 `bin\rime.dll` 时间戳/哈希晚于源文件**再 A/B（本次先加 `[lat]`
stderr 打印确认每组码都命中发布格，再删掉）。以下为真实适配层构建的结果
（沙箱临时加 `llm_filter` + `native_sent: false`，跑完已恢复）。

**全拼 A/B（2026-12-03，真实适配层）**：wanxiang176 的 176 个全拼码，
同一沙箱 `RIME_LLM_LATTICE=0/1`，候选列表逐 code **176/176 完全一致**。

**简拼 A/B（2026-12-03）**：用 `pypinyin` 对目标句取音节序列（176/176 与原
全拼码逐字吻合），首字母 + `zh/ch/sh` 两字母生成简拼码（5–25 字母，多数
≥5 音节走 ngram 组句）。同一沙箱 `LATTICE=0/1` → **176/176 完全一致**：
自建表与 Rime syllabifier 的首字母/`zh·ch·sh` 缩写边语义一致。

**模糊音 A/B（2026-12-03）**：临时在沙箱 algebra 追加
`pinyin:/zh_z_bufen` + `n_l_bufen` + `en_eng_bufen`（这三组用 `derive`，
落在 `kNormalSpelling`、credibility 0；Rime 的 `fuzz` 标签才会产生
`kFuzzySpelling`，luna 不用），对 176 句按优先级每音节做一处变换
（`zh/ch/sh→z/c/s`、`n→l`、`en→eng`，159 句可变换）：

| 口径 | top-1 = 目标句 | 目标句进候选 |
|------|----------------|--------------|
| `LATTICE=0`（自建表，无模糊拼写） | **0/159** | 1/159 |
| `LATTICE=1`（Rime 格） | **112/159（70.4%）** | 112/159 |

LATTICE=0 时组句器解析不了模糊拼写，整句槽只剩引擎自带的模糊句
（如「则利济路没走姿的风向的科技类容」）；开启后 ngram 直接用 Rime 的
模糊边生成正确整句（「这里记录每周值得分享的科技内容」）。47 个 miss 全是
**模糊本身的多义**（如 `gongsi` 可读「公司/公式」、`can` 可读「惨/产(chan)」），
命中时 112/112 都在 top-1。副作用：模糊组打开后，同样 176 个**全拼**码里
有 10 个 ngram 首句改变（Rime 的 `c→ch`/`s→sh` 派生边被采纳）——这是
「按方案 algebra 统一」的预期行为，关掉模糊组即回到 176/176。

**成本表（2026-12-03 落地）**：适配层把 Rime `SpellingType` 映射成组句器边类
（`llm_filter.cc` + `llm_ngram::edge_type_penalty`）：

| Rime SpellingType | 边类 | 罚分 | 剪枝 |
|---|---|---|---|
| `kNormalSpelling`（含 `derive` 派生的拼写纠正/模糊组） | 0 全拼 | 0 | 保留 |
| `kFuzzySpelling`（`fuzz`/`derive/.../fuzz` 标签） | 2 模糊 | `log 0.5 ≈ -0.69` | **免疫**全拼剪枝（对齐 librime `last_type` 下限） |
| `kAbbreviation` / `kCompletion` | 1 简拼/补全 | `log 0.1 ≈ -2.30`（补全语义归一档） | 存在全拼/模糊路径时剪掉 |
| ambiguous / invalid | 1 | 同上 | 同上 |

`BuildExternalGraph` 的 finalize 同步改成「`reach` 认可 0/2、只剪 1」+
`has_multi_normal` 认可 0/2（内部 `BuildGraph` 只有 0/1，语义逐位不变）。

**fuzz-tag 复核（2026-12-03）**：把沙箱模糊组改成 `fuzz/` 标签（产生
`kFuzzySpelling` 而非 `derive` 的 normal 边），同一批 159 个模糊码上
`LATTICE=1` 仍是 **112/159 top-1（70.4%）**，与 derive 版同分；两版 top-1
有 5 句互换（如「公式/公司」「微信/卫星」各胜一边），说明模糊边以
`-0.69` 参与 beam 排序、语义符合预期。`LATTICE=0` 仍 0/159。

**测试口径两个坑（2026-12-03 实拦）**：
1. **部署器 `var/last_build_time` 会掩盖 schema 改动**：`DetectModifications`
   只比较 yaml mtime 与上次构建时间；一次失败/空转的部署也会把
   `last_build_time` 推到当前时刻，之后同一份（更早 mtime 的）schema 改动
   会被跳过。症状 = 改了 algebra 但 prism.bin 不变、候选像「没生效」。
   解决 = 改完 schema 后 `touch`（或重写）文件使其 mtime 晚于
   `user.yaml` 的 `var/last_build_time`，再跑一次部署。
2. **`speller/algebra` 里 `__patch` 只能放补丁引用**（`pinyin:/xxx`），
   原始规则（`fuzz/...`）必须走 `speller/algebra/+`（custom.yaml）或
   `__append`；把 `fuzz/...` 直接写成 `__patch` 的列表项会导致该次部署
   失败（旧构建残留，表现为只有部分/零候选）。

**结论/默认值**：全拼与简拼逐位一致、模糊音从 0 到 70% 的可解率，证明
「ngram 组句的拼写/切分交给 Rime」可行。默认仍 `RIME_LLM_LATTICE` 关闭
（`RIME_LLM_LATTICE=1` 开），等真机验证后再考虑转正；插件版无法复用
（官方 dll 不导出 `Syllabifier`/`Prism`）。

**下一步**：把 LLM Route A 束搜索从离线原型（`probe-scratch/chime_conv/`）
移植进 librime，`build_lattice` 直接消费同一份 `ExternalEdge`，与 ngram
共享全拼/简拼/模糊音切分。

**插件版不能直接复用官方 `rime.dll` 内部**（`Syllabifier`/`Prism` 不导出，Lua
也拿不到句图）。可行的是把 ngram 现有的 spelling 表 + 成本模型抽成独立 C++ 模块，
`ngram.cpp` 与 `rime_llm.cpp` 共用——统一两个插件组件，但读不到方案的
`speller/algebra`；要方案级统一只能换自建 librime，即走源码版路径。

**风险**：`Syllabifier` 是为 translator 句图设计的，带 pruning / merge /
transpose / correction 语义，和我们的“带代价的格”不完全同构；Rime algebra 是
方案自定义的模糊音集合，与 Chime 的 `FuzzyConfig` 不完全相同（benchmark 是干净
全拼，不受影响）。~~上线前必须做全拼逐位一致 A/B，再逐步开简拼/模糊音~~ →
**已完成**（2026-12-03）：全拼 176/176、简拼 176/176 逐位一致，模糊音
112/159；剩余风险主要在真机逐键刷新与大词库延迟，转正前需真机验证。

**产品化（2026-12-03，v2026.12.03-1…-4）**：Route A beam 已移植进源码版
`gear/llm_beam.{h,cc}` 与插件版 `cpp/llm_beam.cc`（插件自建全拼/简拼音节格）。
产品层三次修订：① 全自信只显示候选 1（候选 2 仅不全自信时给最长自信前缀）；
② 引擎存在满覆盖词（非 sentence/联想）时 LLM 句不置顶、与满覆盖词同台比较
融合分；③ 增量重放只取冻结区父位置（`src < reuse_until`），修掉跨键
logaddexp 重复计权（同一 token 序列增量比冷算高 0.69/1.10/1.39 nats 的
log2/log3/2log2 模式，真机 `shuiwudaochu` 首选翻转）。增量 vs 冷 9 串 86 前缀
首选 86/86、前缀 85/86。

**产品化补记（2026-12-03 深夜，v2026.12.03-5）**：① 增量残余差异的三个根因
已修——缓存**全部入边**（不只合并后的胜出路径，否则冻结区次优路径永久丢失：
`zhonghuarenming` 位置 11 增量 p 0.777 vs 冷 0.815）、状态缓存键改
**`pos + token 序列`**（同文本不同分词不串 KV/logits）、冻结区 `pos_hyps`
快照复用；86 前缀对拍变为**首选 86/86、前缀 86/86**。② 长码新增 seq 预算：
parent seq 随码长超过 llama `LLAMA_MAX_SEQ=256` 会在 `seq_cp` 断言崩溃
（35+ 码 wiki 长句），`back` 上限 32→10 + `PruneSeqs` 保留 96 个、超出者
`parent_seq=-1` 重 decode。③ **自信前缀 τ 重标**（wiki176 逐键模拟打字，
5084 个前缀）：旧「取最后一个 p_j ≥ τ 的 j」在 τ=0.8 前缀精度仅 **78.26%**；
连续口径（p_0..p_j 全 ≥ τ）τ=0.95 96.88%、**τ=0.99 100%（31/31）**，满句
82 条 98.78%（norm）。部署 τ=0.99 + 连续规则。④ CE 系数复核（12L Q4
`cohort_big_60k` + `D:/tmp/ce4_pdsp.tsv`）：形状网格 best 3.428% @
(1.10,0.60,0.45,**0.80**)，`wt=0.80` 在网格边界且样本内 → 不部署；β/γ/τ
refine 3.392% @ (τ600, β_dec10, β_cum1.5)（与既有 OOF 噪声量级结论一致）。
免费候选（新准入）的 CE1 cohort 尚未生成，β/γ/τ 终验待补。
