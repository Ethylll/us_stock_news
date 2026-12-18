# 财经新闻叙事因子分解及市场反应研究

课程项目全称为《基于语义嵌入与稀疏表示的财经新闻叙事因子分解及市场反应研究》。准备阶段交付一套可复现的新闻样本、行情窗口和数据质量记录，供后续语义建模、市场反应分析和模型对比使用。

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

sample = pd.read_parquet("data/processed/news_sample.parquet")
print(sample.groupby("split").agg(articles=("article_id", "size"), stocks=("stock", "nunique")))
print(sample[["split", "date", "stock", "exact_trading_date", "return_h0"]].head())
```

数据来源为 [US Stock News With Price](https://huggingface.co/datasets/oliverwang15/us_stock_news_with_price)。按原始 README，仅用于学术研究，引用信息见原始数据文档。
