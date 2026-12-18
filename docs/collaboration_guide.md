# 我们怎么一起做这个项目

我们想知道财经新闻里有哪些反复出现的叙事，以及这些叙事能不能帮助预测股价变化。2,400 篇新闻已经整理好了，[研究方案](research_plan.md)也写完了。开工前，三个人先把方案最后一节的几个选择确认一下。

## 三个人怎么分工

- **A 负责数据和最后汇总。** 先把样本划分、价格特征和大家要用的文件整理好，发给 B 和 C。等两边都交付后，由 A 统一跑最终测试。
- **B 负责新闻文本和叙事因子。** 把新闻转成模型能用的表示，找出可以解释的叙事因子。先告诉 C 怎么接入，交付时给出运行方法、因子说明和代表新闻，方便大家复核。
- **C 负责模型对比。** 可以先做只用历史价格的基准，等 B 的文本结果接上后，再比较加了文本和叙事因子的模型。交给 A 验证结果、选定的参数和运行方法。最终测试等大家确认后一起做。

先到[任务进度表](task_tracker.md)认领自己的任务。开始做、遇到卡点或者交付时，更新自己那一行，写清楚文件放哪儿、还需要谁帮忙。如果要改别人负责的文件，先跟对方说一声。

## 拿到项目

1. 仓库现在是私有的。先用自己的 GitHub 账号接受邀请，再用同一个账号登录 GitHub Desktop。
2. 在 GitHub Desktop 里点 **File → Clone Repository**，选择 `us_stock_news`，放到自己找得到的文件夹里。接着在编辑器里打开这个文件夹。
3. 把下面的接手提示发给自己的 AI Agent，让它先检查 Python 环境，再按 [README](../README.md) 装依赖、检查样本。整理好的样本已经在 `data/processed/`，可以直接用。只有要重建数据或核对完整交易日日历时，才需要下载原始数据；这部分先找 A 确认。 [GitHub Desktop 克隆说明](https://docs.github.com/en/desktop/adding-and-cloning-repositories/cloning-and-forking-repositories-from-github-desktop)

## 改完提交

1. 开始前，在 GitHub Desktop 切到 `main`，点 **Fetch origin**，有更新就点 **Pull origin**。然后从 **Current Branch → New Branch** 给自己的任务开一条分支，比如 `work/B1-text`。
2. 改完后，在 **Changes** 里看看改了哪些文件，只勾这次要交的内容。写一句话说明改了什么，点 **Commit to…**。第一次上传点 **Publish branch**，以后点 **Push origin**。
3. 点 **Preview Pull Request → Create Pull Request**，目标选 `main`。简单写一下做了什么、怎么检查的、结果在哪儿。 [GitHub Desktop 提交说明](https://docs.github.com/en/desktop/making-changes-in-a-branch/committing-and-reviewing-changes-to-your-project-in-github-desktop) · [提交合并请求](https://docs.github.com/en/desktop/working-with-your-remote-repository-on-github-or-github-enterprise/creating-an-issue-or-pull-request-from-github-desktop)

## 发给 AI Agent 的接手提示

把下面的角色和任务号换成自己的，再复制给 Agent。

> 我在做 `us_stock_news` 课程项目，负责 **[角色和任务号]**。仓库已经克隆到本机。请先读 `AGENTS.md`、`README.md`、`docs/research_plan.md`、`research_log.md`、`docs/data_dictionary.md` 和 `docs/task_tracker.md`。帮我检查环境和冻结样本，看看这项任务需要谁先交什么、我做完要交给谁。任务确认后，按方案完成我的部分并跑检查，把结果、运行方法和卡住的问题记到任务表。需要改公共接口、样本划分或实验做法时，先告诉我。最后列出这次要提交的文件和建议的提交说明，我会在 GitHub Desktop 里提交。
