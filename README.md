# 财经新闻叙事因子分解及市场反应研究

<<<<<<< Updated upstream
课程项目全称为《基于语义嵌入与稀疏表示的财经新闻叙事因子分解及市场反应研究》。准备阶段交付一套可复现的新闻样本、行情窗口和数据质量记录，供后续语义建模、市场反应分析和模型对比使用。
=======
本项目将美股财经新闻表示为一组可解释的叙事因子，并检验这些因子能否改善仅使用历史价格的预测。在冻结的 600 篇测试新闻上，加入叙事因子后，锚点日平均绝对误差降低 **0.041 个基点**。[测试指标](outputs/research/test_metrics.csv) · [配对区间](outputs/research/paired_comparison.csv)
>>>>>>> Stashed changes

## 数据与代码

| 路径 | 内容 |
|---|---|
| [`data/raw/`](data/raw/) | 两份原始 Parquet 和[原始数据文档](data/raw/原数据集的README.md)。原始 Parquet 保存在本地并由 Git 忽略 |
| [`data/processed/news_sample.parquet`](data/processed/news_sample.parquet) | 主样本。每行一篇新闻及一个代表股票日，拟合 1,500 篇、时间验证 300 篇、测试 600 篇 |
| [`data/processed/sample_stock_links.parquet`](data/processed/sample_stock_links.parquet) | 入样文章的同锚点合格股票关联及其价格窗口，供多股票口径复核 |
| [`data/intermediate/`](data/intermediate/) | 合格候选关联索引、近重复判定记录 |
| [`scripts/`](scripts/) | 原始探索、样本构建和描述统计程序 |
| [`docs/`](docs/) | [数据说明](docs/data_dictionary.md)、[正式抽样前的方案比较](docs/数据探索与抽样方案.md)、[后续研究与实验方案](docs/research_plan.md) |
| [`outputs/`](outputs/) | 筛选损耗、季度配额、样本前后统计、图表和构建校验清单 |
| [`research_log.md`](research_log.md) | 课程研究问题、决策依据、核验结果及后续实验记录 |

三人开发入口见[协作指南](docs/collaboration_guide.md)、[任务进度](docs/task_tracker.md)和[项目级 Agent 指令](AGENTS.md)。新克隆可先用 `--verify-only` 校验 Git 中的冻结样本。需要重建或读取原始锚点日历时，再按协作指南下载原始数据并核对哈希。

## 研究阶段

冻结样本已经通过质量检查。[后续研究与实验方案](docs/research_plan.md)待审核，推荐用锚点价格变动回归检验稀疏叙事因子的样本外增量。方案包含特征可用时点、同维 PCA 对照、时间验证、消融以及课程交付清单。[研究日志](research_log.md)记录本轮只读核查与关键取舍。

## 复现与运行展示

在项目根目录用 PowerShell 执行以下命令。构建环境为 Python 3.14.2，依赖版本见 `requirements.txt`。复现需要将原始训练和测试 Parquet 按原文件名放入 `data/raw/`。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/explore_news.py --output outputs/exploration_baseline.json
.\.venv\Scripts\python.exe scripts/build_dataset.py
.\.venv\Scripts\python.exe scripts/build_dataset.py --verify-only
```

在 Linux 或 macOS 上，将虚拟环境的 Python 路径换为 `.venv/bin/python`。`--raw-dir` 和 `--output-root` 可指定构建的原始文件目录和输出根目录。`--verify-only` 可用于校验已有构建结果，校验无需读取原始 Parquet。

运行展示可依次呈现构建命令及终端质量检查结果、[`filter_counts.csv`](outputs/filter_counts.csv) 的样本损耗、[`quarter_quotas.csv`](outputs/quarter_quotas.csv) 的配额，以及图表中的年份、股票集中度和正文长度变化。

```python
import pandas as pd

<<<<<<< Updated upstream
sample = pd.read_parquet("data/processed/news_sample.parquet")
print(sample.groupby("split").agg(articles=("article_id", "size"), stocks=("stock", "nunique")))
print(sample[["split", "date", "stock", "exact_trading_date", "return_h0"]].head())
```

数据来源为 [US Stock News With Price](https://huggingface.co/datasets/oliverwang15/us_stock_news_with_price)。按原始 README，仅用于学术研究，引用信息见原始数据文档。
=======
| 阶段 | 输入与处理 | 输出及用途 |
|---|---|---|
| 样本构建（A） | 清洗、去重、抽样，按时间固定划分为拟合 1,500 篇、验证 300 篇、测试 600 篇，两处边界各隔离五个交易日 | [冻结主表](data/processed/news_sample.parquet)、[样本关联表](data/processed/sample_stock_links.parquet)、[筛选损耗](outputs/filter_counts.csv) |
| 文本表示（B） | 标题与正文开头共用 128 token 预算。以 TF-IDF、冻结 MiniLM 嵌入和稀疏字典构造特征，另做仅标题对照 | 5,000 维词频、12 维 PCA 对照和 12 个稀疏因子；拟合期估计变换，验证期诊断并选择字典。[实现与因子释义](docs/b_text_factors.md) |
| 监督模型（C） | 以零收益和拟合期中位数为常数基准。Ridge 比较历史价格（B1）、价格加词频（B2）、价格加 PCA（B3）和价格加稀疏因子（M），并检验长度、仅标题等设定 | 按验证期锚点日 MAE 选择正则强度，冻结特征顺序、缩放参数和各窗口权重。完整工程包中附有验证预测与重放样例 |
| 最终测试（A） | 对同一批 600 篇新闻调用冻结模型。主价格特征为锚点前 1、5、20 日价格变动及 20 日波动率；预测完成后按文章 ID 对齐收益 | 35 个模型与窗口组合的指标，主比较的配对区间，以及两项稳健性检查 |

目标 `return_h0`、`return_h1`、`return_h5` 在主表中均为小数收益，计算式为 `ts_h / ts_-1 - 1`。模型预测和误差以基点（bp）表示，1 bp 等于 0.01%。主窗口为锚点日，另两个窗口分别延伸至其后第 1、5 个交易日。所有监督拟合只用拟合段。新闻时间精确到日，结论限于锚点附近个股价格变动的预测关联。[研究方案](docs/research_plan.md)

## 按需复现

**从原始数据重建样本。** 新检出可直接使用冻结主表。重建时先按原始数据说明准备两份 Parquet 并核对哈希，再指定独立输出根目录。探索统计、季度配额与分布图可在已交付的 outputs 目录查看。[探索结果](outputs/exploration_baseline.json) · [季度配额](outputs/quarter_quotas.csv) · [描述统计图](outputs/figures/)

```powershell
.\.venv\Scripts\python.exe scripts/build_dataset.py --raw-dir data/raw --output-root outputs/research/local/rebuild
.\.venv\Scripts\python.exe scripts/build_dataset.py --output-root outputs/research/local/rebuild --verify-only
```

**复核文本因子。** 根目录的 [B 模块说明](docs/b_text_factors.md) 给出 CPU 环境、历史权重 revision、下载及哈希核验命令。准备好环境与快照后，运行下面两项检查。需要从头生成开发集特征时，再调用 `scripts/b_text_factors.py` 并指定新的空输出目录。重放 C 的预测可以直接使用完整工程包里的 B 特征。

```powershell
.\.venv-research\Scripts\python.exe scripts/check_b_inputs.py --snapshot outputs/research/local/minilm --cpu
.\.venv-research\Scripts\python.exe scripts/test_b_text_factors.py -v
```

**重放 C 的验证预测。** [完整工程包](C1-C2-full-project.zip) 同时包含 C 的源码、冻结权重、B 特征和一批已对齐的验证输入。以下命令从仓库根目录开始，将包解压至独立目录。C 的独立环境使用 Python 3.12 和包内的 `requirements-c.txt`。重放输出应有 300 行、35 列预测，附文章 ID 和划分字段。可按 ID 与同目录的 `replay/predictions.parquet` 比较。参数、输入列与模型名称见包内 `docs/c_handoff.md`。

```powershell
Expand-Archive C1-C2-full-project.zip -DestinationPath outputs/research/local/c-demo
Push-Location outputs/research/local/c-demo/us_stock_news-main
py -3.12 -m venv .venv-c
.\.venv-c\Scripts\python.exe -m pip install -r requirements-c.txt
$r = "outputs/research/local/C/replay"
.\.venv-c\Scripts\python.exe scripts/research_models.py predict --financial "$r/financial.parquet" --text-dir $r --dest outputs/research/local/check.parquet
Pop-Location
```

**重放 A3 最终测试。** 提交版可直接查阅三张汇总表。逐篇预测、评分脚本 `outputs/research/local/A3-work/score.py` 和组装好的运行副本保存在组内本地目录。新检出若要从文本复算，需先向 A 取得该运行副本及核验过的 MiniLM 快照。副本使用 A2 提交 `b364e82` 的划分与原始锚点日历，以及完整工程包中的 B 变换和 C 权重。评分脚本的三个位置参数依次为运行副本、权重快照和输出目录；建议将本次输出写入新目录。实测版本、哈希和完整命令见 [A3 复现记录](research_log.md)。

## 测试结果与文件读法

| 文件 | 行与字段的含义 |
|---|---|
| [test_metrics.csv](outputs/research/test_metrics.csv) | 每行一个模型与窗口，含样本量、MAE、RMSE、Spearman 秩相关和相对同窗口 B1 的 MAE 差。常数预测的秩相关留空 |
| [paired_comparison.csv](outputs/research/paired_comparison.csv) | 在同一篇文章上计算 M 的绝对误差减去 B1 的绝对误差，再对 600 篇取均值。负值表示 M 的误差较低；主区块长 10 个交易日，5 日和 20 日用于区间敏感性检查 |
| [robustness_metrics.csv](outputs/research/robustness_metrics.csv) | 同一批预测分别按年份统计，并在剔除锚点日绝对收益超过 20% 的文章后重算配对差 |
| `outputs/research/local/A3/predictions.parquet`（组内） | 每篇一行，保留文章 ID、日期、划分、各模型预测（bp）、三个实际收益（小数）及主窗口配对误差差（bp） |

锚点日 B1 和 M 的 MAE 分别为 **249.439 bp** 和 **249.399 bp**。区间按年在原始交易日日历上移动抽块，同日文章共同入块，保留无样本交易日，抽样 2,000 次。2022 年（349 篇）的配对差为 +0.449 bp，2023 年（251 篇）为 −0.722 bp；去掉 3 篇大波动样本后为 −0.043 bp。
>>>>>>> Stashed changes
