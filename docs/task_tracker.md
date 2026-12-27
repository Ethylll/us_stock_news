# 小组任务进度

这是三个成员共用的任务清单。认领时填写 GitHub 用户名。A 为仓库维护者，B 和 C 待两位组员认领。[三人分工](collaboration_guide.md#三个人怎么分工)

| 角色 | 成员 |
|---|---|
| A | 仓库维护者 |
| B | 待认领 · 文本表征与叙事因子 |
| C | 待认领 · 监督模型与消融 |

| ID | 任务 | 负责人 | 依赖 | 状态 | 产物 / PR | 待解决问题 |
|---|---|---|---|---|---|---|
| D0 | 数据清洗、冻结与复现核验 | A | — | 已完成 | `d720ffe`，[数据字典](data_dictionary.md) | — |
| D1 | 研究计划与只读可行性检查 | A | D0 | 已完成 | `87fb5f0`，[研究方案](research_plan.md) | 第 9 节的审批见 A1 |
| A1 | 确认口径、成员身份和公共接口 | A | D1 | 待确认 | [待确认取舍](research_plan.md#9-审核决定) | 仓库已设为私有；待组员认领并确认方案 |
| A2 | 日期边界、共同配置、金融特征与 EDA | A | A1 | 未开始 | 计划 `config/research.json`、`splits.csv`、锚点日期索引 | 核对上游 Parquet 哈希；交付接口给 B/C |
| B1 | 共同文本范围、TF-IDF、编码器与等维 PCA | B | A1，A2 的接口 | 待审查 | 组员确认 A1/A2 已完成。[复现及交接](b_text_factors.md) · Python 3.12.14 CPU，`python -m pip check`、`python scripts/build_dataset.py --verify-only`（13/13）、`python scripts/check_b_inputs.py --snapshot <快照目录> --cpu`（8 项哈希）、`python scripts/test_b_text_factors.py -v`（7/7）通过。主文本截断率 82.2% / 97.0% / 98.7%，仅标题均为 0。1,800 篇拟合及验证特征已交接就绪，TF-IDF 5,000 维、嵌入 384 维、PCA 64 维取前 12 维 | 已核对冻结摘要中两处五日隔离，未重建原始日历。当前 ZIP 未含新版 A 接口，C 接入前按 article_id 和 split 核对行序 |
| B2 | 稀疏字典、稳定性与因子释义 | B | B1 | 待审查 | B1/B2 联跑 `python scripts/b_text_factors.py --snapshot <快照目录> --out outputs/research/local/B1-B2`。目录内见 `run.json`、`dictionary_search.csv`、`factor_catalog.csv`、`diagnostics.png`。9 组中仅 K=12、λ=0.10 达标，验证覆盖 100%，非零中位数 6，相对重构误差 0.8247，三种子匹配均值 0.8714。主文本和仅标题冻结变换回读通过，复跑一致 | C 接收两套特征和词频块，A 接收冻结变换及[全方向释义](b_text_factors.md)。需组员完成 48 组盲审、记录分歧并由 A 汇总研究日志。未读测试标签，最终测试由 A 运行 |
| C1 | 常数和价格基准、训练验证入口 | C | A1，A2 的接口 | 未开始 | 计划 `scripts/research_models.py` 与验证命令 | 先用合成输入复核缺行、错序和训练边界 |
| C2 | 文本模型、消融、验证与选参 | C | A2、B2、C1 | 未开始 | 计划 `validation_metrics.csv`、配置冻结记录与预测入口 | 交付 A 复核；测试前锁定配置 |
| A3 | 最终测试、配对区间与稳健性 | A | C2、小组确认 | 待审查 | [测试指标](../outputs/research/test_metrics.csv)、[配对区间](../outputs/research/paired_comparison.csv)、[稳健性](../outputs/research/robustness_metrics.csv)。600 篇，独立副本四项 SHA-256 一致 | 待 B/C 分别复核因子和指标 |
| A4 | 学术报告、程序说明和视频整合 | A，B/C 各交本模块 | A3 | 未开始 | 计划主报告、`docs/program_guide.md`、视频 | B/C 先准备方法及实验说明，结果以实际产物为准 |

**使用规则。** 仅使用 `待确认 → 未开始 → 进行中 → 待审查 → 已完成`，有依赖卡住时使用 `受阻` 并写清需要谁给什么。负责人开始、受阻、交接和合并时更新本人任务行；同一行由负责人更新。PR 里放复现命令、验证结果和产物链接。合并后用 PR 链接或提交号替换待定位置。若同时改表引起冲突，先合并最新 `main`，保留别人的行。需要研究决策时将结论记入 `research_log.md`，避免把同一进度重复维护在多个看板。
