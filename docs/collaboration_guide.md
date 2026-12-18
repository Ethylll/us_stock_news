# 三人协作与项目交接

项目研究财经新闻如何分解为可解释的叙事因子，以及这些因子能否在历史价格之外改善时间外预测。数据已冻结为 2,400 篇（拟合 1,500、时间验证 300、测试 600）。[研究方案](research_plan.md)已成稿，第 9 节的关键取舍待小组确认。确认前可以完成环境核验和接口讨论；正式特征、训练和测试按[任务表](task_tracker.md)的依赖启动。

## 分工与验收

仓库维护者为 A，另两位组员分别认领 B、C。确定后只在任务表顶部填写姓名或 GitHub 用户名。A 已负责数据构建与方案设计，后续承担统筹、金融口径、最终评估和总稿。B、C 各自负责完整的研究模块及对应报告小节和视频片段。

| 负责人 | 输入和范围 | 交付与验收 | 交接 |
|---|---|---|---|
| **A · 你，统筹、数据与最终评估** | 冻结主表、数据字典、现有统计与原始锚点日历。负责共同配置、样本边界与泄露检查、金融特征、EDA。整合 B/C 成果，统一开放最终测试，负责报告和视频定稿 | 拟用 `config/research.json`、`scripts/run_research.py`、`scripts/research_report.py`；拟合/验证/测试清单、历史价格特征、质量检查、配对误差区间、稳健性表、报告和视频。验收时复核 1,500/300/600、负偏移特征白名单、五交易日间隔，以及各对照同一批文章 | 先发布接口清单给 B/C。C 交付冻结配置与测试入口后，由 A 在另一份检出运行并汇总。B 复核因子解释，C 复核指标 |
| **B · 组员一，文本表征与叙事因子** | A 的样本契约、`model_text` 和文本预算。实现共享文本范围、TF-IDF、历史 MiniLM 快照核验、PCA 与稀疏字典。生产载荷与因子释义 | 负责 `scripts/research_features.py` 的文本部分；交付可按训练折拟合/变换的接口、词表与向量维数、编码器来源和哈希、截断率、`dictionary_search.csv`、`factor_catalog.csv`。验收覆盖训练拟合边界、等维 PCA、随机种子稳定性和低支持因子标注 | 尽早给 C 一份接口说明及合成样例。最终交接拟合/变换命令及配置，给 A 因子图表和方法章节素材 |
| **C · 组员二，基准、监督模型与消融** | 使用 A 的金融特征、目标与划分，以及 B 的表示接口。实现常数、价格、词频、PCA、稀疏叙事 Ridge 与消融；完成 300 篇时间验证和选参 | 负责 `scripts/research_models.py`；交付 `validation_metrics.csv`、选参记录、可复现预测入口和评估函数。验收包括同样本、各折重新拟合、方向指标零收益处理，以及能用合成输入检查缺行、重复键、样本错位 | 可先用合成数据和价格基准开展。B 接口通过后接入文本模型，向 A 交付冻结参数和生成 `predictions.parquet` 的命令；同步实验结果和视频演示片段 |

**衔接顺序。** 三人先确认研究方案第 9 节和公用接口。A 发出共享配置和数据契约后，B 与 C 可并行。B 交付文本接口，C 完成验证并锁定参数。三人确认冻结记录后，再由 A 运行最终测试。A 管理集成入口和公共配置。`scripts/research_features.py` 由 B 负责，A 的金融部分若需单独文件，拟用 `scripts/research_financial.py`，避免两条分支改同一脚本。共享文件有改动需求时先在任务表指出并与负责人约定。

**统一交接。** 每个可合并产物附输入提交或数据哈希、可运行命令、依赖版本、配置与随机种子、预期输出和核验结果。样本以 `article_id` 唯一连接并保留 `split`。矩阵缓存同时交付行索引和列序，预测表以 `article_id × model × horizon` 为唯一键，收益口径和单位按研究方案。特征接口接收本次训练的文章 ID 和待变换 ID，由调用方负责每折重新拟合。报告只引用可回溯到配置、运行和产物的数值。

## 克隆、环境与数据

接受仓库邀请后，用自己的账号登录 GitHub，在终端运行以下命令。Windows 示例使用 Python 3.14，冻结数据构建已用 3.14.2 验证。

```powershell
git clone https://github.com/Ethylll/us_stock_news.git
cd us_stock_news
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/build_dataset.py --verify-only
```

macOS / Linux 用 `python3.14 -m venv .venv` 和 `.venv/bin/python`。每人记录 Python 版本、操作系统与 `python -m pip freeze`，并使用自己的环境。`requirements.txt` 锁定的是数据阶段的直接依赖。后续由 B/C 先验证 CPU 可用的 scikit-learn 和编码器运行时，约定兼容的 Python 版本，并在实施 PR 中统一锁定实验依赖。若需不同 Python，使用独立的 `.venv-research/`，复用相同冻结样本。

| 复现范围 | 获取方式与注意点 |
|---|---|
| 读取冻结样本、检查现有统计 | Git 中已有 `data/processed/`、候选索引与统计图表。先运行 `--verify-only` 校验 13 项构建产物，再逐列读取主表。此路径无需下载原始行情新闻 |
| 从头重建，或复现研究方案的交易日日历 | 下载 `train-00000-of-00001.parquet` 和 `test-00000-of-00001.parquet` 放入 `data/raw/`。使用数据目录显示的文件提交 `08b275abfeb27e2c8dcd7f07e6db73b34d15d1f1`，下载后对照 `outputs/summary.json` 的 `source_files` SHA-256。需要日历时读取原表 `exact_trading_date` 并去重排序；仅用抽样日会丢失无入样记录的交易日。A 可在实施时交付带来源哈希的日期索引，使 B/C 无需为此重复下载。[上游数据文件](https://huggingface.co/datasets/oliverwang15/us_stock_news_with_price/tree/main/data) |
| 本地重建与跨平台对照 | 使用 `python scripts/build_dataset.py --output-root .build-repro` 输出到独立目录，再用同一参数加 `--verify-only`。先比较样本 ID、字段、划分和目标，再比较产物哈希。跨平台图片渲染如有差异，记录环境和具体文件。配置及文档使用仓库相对路径，本地外部目录通过 CLI 指定 |

Windows 可用 `Get-FileHash -Algorithm SHA256 data/raw/*.parquet`，macOS / Linux 可用 `shasum -a 256 data/raw/*.parquet`。本次核查用 `HEAD` 的干净 Git 快照及已有项目环境复验了 13 项哈希和划分行数。两个原始文件的本地哈希与上游文件页公布值一致。跨机器全新安装和模型运行时仍需各负责人实测。 [训练文件元数据](https://huggingface.co/datasets/oliverwang15/us_stock_news_with_price/blob/main/data/train-00000-of-00001.parquet) · [测试文件元数据](https://huggingface.co/datasets/oliverwang15/us_stock_news_with_price/blob/main/data/test-00000-of-00001.parquet)

**公开仓库的数据处理。** 上游标注仅供学术用途，数据卡未见明确的再分发条款。当前 Git 历史中的冻结主表含新闻正文。请仓库所有者确认公开发布权限；确认前建议先把仓库改为私有，并复核课程的共享要求。如果必须保持公开，先与小组确定移除正文及清理历史或迁移仓库的方案。单次删除提交无法处理既有历史和外部副本。原始 Parquet 继续本地保留，通过上游获取。公开 Issue、PR、视频和日志使用汇总统计、合成数据或已授权的示例，不附正文、逐篇预测、私密信息、凭据、模型权重或缓存。若将仓库改为私有，应复核当前 GitHub 计划是否还支持所需分支保护。 [上游数据卡](https://huggingface.co/datasets/oliverwang15/us_stock_news_with_price) · [GitHub 分支保护适用范围](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)

## 分支、提交和 Pull Request

1. 先在[任务表](task_tracker.md)确认负责人和依赖。基于 `main` 开一个任务分支，命名 `work/<任务ID>-<简短主题>`。同一任务由一名成员负责工作分支，其他成员通过 PR 评论或代码建议参与审查。
2. 只暂存本任务文件，先运行 `git diff --cached --check` 并查看清单。PR 填任务 ID、改动范围、复现命令、检查结果、产物路径及已知问题。需要跨模块理解时可先开 Draft PR。
3. 已登录且受邀的成员推送自己的分支，在 GitHub 创建 base 为 `main` 的 Pull Request。至少一名非作者成员核验后合并。涉及研究口径变动时，用 PR 记录小组确认。若仓库计划无法强制分支保护，仍依照上述人工审查顺序。

```bash
git switch main
git pull --ff-only origin main
git switch -c work/B1-text-representation
# 任务完成后替换为自己的文件清单
git add -- scripts/research_features.py
git diff --cached --check
git diff --cached --stat
git commit -m "B1 Add text representation pipeline"
git push -u origin work/B1-text-representation
```

## 可复制给成员 AI Agent 的接手 Prompt

将方括号替换为你认领的角色、任务和分支。

```text
你负责 us_stock_news 课程项目的 [B 或 C] 模块，任务 [任务 ID]，工作分支 [分支名]。
请先读取 AGENTS.md、README.md、docs/research_plan.md、research_log.md、docs/data_dictionary.md、
docs/collaboration_guide.md 和 docs/task_tracker.md。查看 Git 分支、当前 diff、输入产物和已有代码，
使用仓库相对路径和本机虚拟环境运行冻结样本的 --verify-only。概述你的范围、接口、验收条件及阻塞。
如果任务已获批且依赖可用，继续实现、运行检查并交付本模块。接口未锁定时先用合成数据验证，
列出需要上游提供的信息。保持冻结样本、时间划分和标签边界，测试只在小组确认后进入最终评估。
用项目任务 ID 更新自己的进度行，记录复现命令、环境、数据哈希、配置、种子和产物位置，
给维护者准备 PR 摘要与交接说明。重大研究或公共接口调整先提交讨论。工作限于成员授权的分支，
仅在得到明确授权后推送或创建 PR。禁止向公共平台或外部服务上传正文、逐篇结果和凭据。
```

## 仓库所有者的 GitHub 操作

先确认仓库可见性和数据公开权限。审核并发布本轮协作文档后，在 GitHub 的 **Settings → Collaborators → Add people** 邀请两位成员，让其用本人账号接受。建议为 `main` 启用 Pull Request 合并与至少一次非作者审批，禁用强制推送和删除。现阶段无需配置必过的 CI 检查。把仓库地址和任务 ID 发给组员，让其自查环境、认领任务并对研究方案第 9 节作确认。 [邀请协作者](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/inviting-collaborators-to-a-personal-repository) · [配置分支保护前的设置说明](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)
