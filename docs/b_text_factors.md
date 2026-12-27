# B1 / B2 文本特征与叙事因子交接

本次运行按组员确认的 A1、A2 已完成及[研究方案](research_plan.md)第 4、6、7 节推荐口径执行。上传快照未含 A 的新版接口代码，B 模块独立运行。未改共享脚本、依赖或划分。正式集成时，C 应先用下面的核对方法对齐 A 的文章顺序。最终测试由 A 统一执行。

## 复跑

在项目根目录使用 Python 3.12 虚拟环境。以下为 Windows PowerShell 示例。云端实测 Linux x86_64、Python 3.12.14，CPU 推理。已有等价环境和本地快照时跳过安装及下载。权重约 91 MB，只下载指定文件，脚本在加载前核对 8 项 SHA-256。

```powershell
python -m venv .venv-research
$py = ".\.venv-research\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install scikit-learn==1.8.0 transformers==4.57.6 tokenizers==0.22.2 huggingface_hub==0.36.2 threadpoolctl==3.8.0
& $py -m pip check
& $py scripts/build_dataset.py --verify-only
& $py scripts/test_b_text_factors.py -v
$snap = "outputs/research/local/minilm"
& $py -c "import sys; sys.path.insert(0,'scripts'); from check_b_inputs import REVISION,HASHES; from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/paraphrase-MiniLM-L6-v2',revision=REVISION,allow_patterns=list(HASHES),local_dir=sys.argv[1])" $snap
& $py scripts/check_b_inputs.py --snapshot $snap --cpu
& $py scripts/b_text_factors.py --snapshot $snap --out outputs/research/local/B1-B2
```

输出目录须为空。已解压组内结果时，复跑可改用 `outputs/research/local/B-rerun`。Linux 用 `.venv-research/bin/python` 代替 `& $py`。这套隔离环境只用于 B 的复现。模型为 [paraphrase-MiniLM-L6-v2 的历史快照](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L6-v2/tree/7ee129e36ef975f203e09fd4de0bcb0345352a20)，预训练语料与拟合期新闻是否重叠未知。

## 输入和变换

- 从冻结主表直接读 `split`，用构建摘要中的两组隔离日期检查顺序。每组五个不同的交易日均落在两段之间。未从原始 Parquet 重建日历。未用收益、价格或异常标记。文章 ID 用于对齐，季度与正文长度用于诊断。
- 主文本为 `model_text`，对照为 `title`。按字符偏移截取，重新分词确保不超过 128 token，含两枚特殊 token。TF-IDF 复用主文本前缀，保留否定词、数字、百分比等，词级一、二元组，最低文档频率 3，最多 5,000 项。编码器按掩码均值池化后做 L2 归一化。测试仅做预定汇总长度检查。
- 各文本版本分别在 1,500 篇拟合段训练无白化 PCA，64 维坐标按拟合段均方 L2 范数的平方根缩放。字典学习和解码均使用坐标下降与相同惩罚，批量 64，最多 200 轮。按验证覆盖率 ≥80%、非零数中位数 2–6 筛选，再比较相对 Frobenius 重构误差，1% 内优先小 K、再优先大惩罚。无合格项时按最低误差标记探索。仅标题沿用选定参数重训。
- 三个种子为 20261218、20261219、20261220。后两次各自向第一个字典做匈牙利绝对余弦匹配并记录符号。验证激活按缩放前的 `abs(z)>1e-6`。Ridge 各输入块分别用自己的拟合段均方 L2 范数的平方根缩放，保留零值。

## C 接入与 A 复核

本地结果目录的 `run.json` 记录阶段、输入、版本、配置与产物哈希。先检查行序与哈希，再与 A 的表按 ID 一对一连接。下例假定当前目录为仓库根目录。

```python
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from scipy.sparse import load_npz

p = Path("outputs/research/local/B1-B2")
meta = json.loads((p / "run.json").read_text())
for name, sha in meta["artifacts"].items():
    assert hashlib.sha256((p / name).read_bytes()).hexdigest() == sha
order = pd.read_csv(p / "block_order.csv")
assert order.article_id.is_unique
dev = pd.read_parquet("data/processed/news_sample.parquet", columns=["article_id", "split"])
dev = dev[dev.split != "test"].reset_index(drop=True)
assert dev.equals(order)
main = np.load(p / "main_blocks.npz")
title = np.load(p / "title_blocks.npz")
tfidf = load_npz(p / "tfidf.npz")
assert tfidf.shape == (len(order), 5000)
for block in [main, title]:
    assert np.array_equal(block["ids"], order.article_id)
    assert block["pca"].shape == block["z"].shape == (len(order), 12)
fit = order.split.eq("fit").to_numpy()
validation = order.split.eq("validation").to_numpy()
```

- C 的 B2 词频基准接 `tfidf`，B3 接 `main["pca"]`，M、A1 和含因子的 A2 接 `main["z"]`。仅标题 B3、M 接 `title` 对应数组。价格和长度按方案另接。已有缩放不要重复拟合。若 A 的行序不同，先对两侧唯一 ID 集和 split 做全量核对，再用同一索引重排所有块。内部时序折不可直接复用全拟合段的词表和变换。
- A 可在小组锁定后用脚本内的 `encoder`、`prefixes`、`encode` 依序生成可见文本和向量，再调用 `transform_frozen(p, "main", vectors, texts)` 或 `transform_frozen(p, "title", vectors)`。加载冻结词表、IDF、PCA、字典和尺度，无需重新拟合。保留 ID 顺序。两套 `raw_z` 用于解释，`*_embeddings.npz` 供组内复核。当前没有测试特征或预测。
- `factor_catalog.csv` 保存拟合代表 ID、有符号载荷、相对拟合平均 TF-IDF 较高的词、验证 ID 及一致性。每方向正负各最多 5 篇。验证期字典和 PCA 同号等量取样，按正文长度四档匹配 100 组无放回随机对照，组内计算原始单位嵌入的平均成对余弦。不同组可重复抽到相同文章。
- 盲审时仅提供 `blind_review.csv`，按 ID 在本地只连接标题、正文。每组评为“统一主题”“混合主题”或“证据不足”，记录理由。两名审读人各自保存一份，之后用目录的 group 解盲，核对一致和分歧。人工复核前暂不判定 H1。

## 本次验证结果

主文本拟合、验证、测试的 token 中位数为 189、297、348.5，截断分别为 1,233/1,500、291/300、592/600。仅标题均未截断。长文信息损失在后两个阶段更明显。

九组中仅 K=12、λ=0.10 通过门槛。主种子第 40 批提前停止，12 个方向均有激活，验证覆盖 100%，单篇非零中位数 6、平均 6.24，相对误差 0.8247。仅标题相对误差 0.8431。两次匹配共 24 对的平均绝对余弦为 0.8714。验证集正负各 5 篇、每种方法共 24 组，字典平均余弦 0.3607，同长度随机 0.1878，等维 PCA 0.3295，同长度随机 0.1881。几何指标与人工主题一致性应分开报告。见 `dictionary_search.csv`、`runs.csv`、`stability.csv`、`token_summary.csv`、`quarter.csv` 和 `diagnostics.png`。

以下是基于拟合期代表标题和高权重词的暂定释义。编号和符号只对应本次主种子。激活率合计正负两侧，稳定性是另两次与主种子的匹配均值。部分方向主要捕捉公司名或固定栏目格式，符号不表示涨跌。

| 方向 | 正侧线索 | 负侧线索 | 验证激活率 | 稳定性 |
|---|---|---|---:|---:|
| D1 | 多家公司季度盈利预览、EPS 预估 | Google 广告限制与数据争议 | 68.3% | 0.944 |
| D2 | 新冠疫苗试验、有效性与授权 | 电商及流媒体股票，混合 | 57.0% | 0.923 |
| D3 | 高通、AMD 等芯片产品与审批 | Netflix 收视、订阅与奖项 | 53.7% | 0.953 |
| D4 | 旅游、消费服务评级与板块轮动 | Alexa 与微软技术服务，混合 | 56.7% | 0.913 |
| D5 | 英伟达游戏、AI 与目标价 | 特斯拉等诉讼及监管 | 51.0% | 0.936 |
| D6 | 特斯拉定价、生产及市场预期 | 生物医药审批与诊断合作 | 54.0% | 0.845 |
| D7 | 电动车队、驱动及自动驾驶 | Facebook 隐私、账号与 Libra | 51.0% | 0.917 |
| D8 | 分期、酒店及新服务，混合 | Catalyst Watch 栏目模板 | 51.0% | 0.704 |
| D9 | iPhone 定价、换电池与需求 | 并购审查与其他公司事件，混合 | 50.3% | 0.954 |
| D10 | Zoom 等科技业务增长，混合 | 卡、贷款与银行转账 | 50.3% | 0.900 |
| D11 | Netflix 内容夹杂药品事件，混合 | Google 业务扩张与审查 | 41.0% | 0.731 |
| D12 | 星巴克门店、促销与业绩 | Charter 融资与宽带业务 | 40.0% | 0.737 |

D1 支持度最高，D9 匹配较稳定，D8 匹配最低且一侧有明显模板效应。解释与展示应同时保留这些差异。全部逐篇索引和数组仅保存在组内，勿提交至 Git。
