# 词频融合（freq_beta，历史）

> 摘自原 `README.md`「旁支与历史结论」节（2026-12-12 拆分）；现行结论见 README。


`fused = score + β·log1p(eff)`（2026-09-02 对数域加法，词频无上限可翻盘；β=1.5 本机
真实窗标定，替换旧凸组合）；eff = Rime formula_d 时间衰减计数。详见 `freq-fusion-research.md`。
