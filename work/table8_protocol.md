# Rational Tuning Table 8 复现实验

## 目标与证据

检验 20–30 条平衡训练样本下，Rational Tuning（RT）相对 HEBO 贝叶斯优化（BO）的归一化测试误差–成本 AUC。对每个基准按相同的 26 个 Llama 级联配对，计算平均 AUC、逐级联百分比变化的均值、单侧与双侧 Wilcoxon 符号秩检验。官方判据重点关注 MMLU、MedMCQA、XSum、GSM8K 中有多少基准接近零、变差或失去显著性。[论文 v4 附录 B](https://arxiv.org/html/2501.09345v4) · [固定代码提交](https://github.com/mzelling/rational-llm-cascades/tree/0d9c8610de48960420ec2352855555a8c1e2c52f)

固定提交公开了六个基准的预测缓存和 312 条 RT／网格搜索（GS）曲线。缓存没有 BO、训练子集索引或种子，也没有 Table 8 的独立结果表。312 条曲线重算出的数值接近全样本 Table 7，不能直接用于 Table 8 的 RT／BO 检验。缓存的每对已存区间精确对应两种测试曲线的成本交集。用区间长度归一化原始准确率积分，再取 1 减该值，可复原全部存储 AUC。按成本去重再精确积分所得的最大差为 0.00002511。公开统计 Notebook 对 RT 和 GS 使用的是单侧配对 Wilcoxon **符号秩检验**，方向为基线 AUC 大于 RT。论文将其写为 paired rank-sum。[缓存审计](table8_cache_audit.json) · [审计日志](table8_cache_audit.log) · [作者分析代码](https://github.com/mzelling/rational-llm-cascades/blob/0d9c8610de48960420ec2352855555a8c1e2c52f/experiments/compare_cascade_performance_analysis.ipynb)

## 最小可执行方案

每个基准只抽一组数据。用 NumPy 的生成器和种子 2026，从每个模型的正确和错误样本各无放回抽 3 条，取五个模型索引的并集。XSum 的正确性使用作者 Notebook 的多项得分和 ≥20。用同一组样本重拟合各模型的置信度校准和 RT 概率模型，沿用固定提交的完整测试分割及 Llama 单价。每个基准只拟合一次概率模型，所有级联共享。模型组合是 Llama 1B、3B、8B、70B、405B 按模型大小排列的全部 26 个长度 ≥2 的子集。每个级联的结果独立写入 JSON，失败或中断后可跳过已完成的级联。[RT／GS 脚本](table8_replay.py) · [BO 脚本](table8_bo.py)

事前估计缓存读取和积分 1 分钟以内、不到 0.5 GB 内存。离线重跑预计 RT 与 GS 合计 10–25 CPU 分钟，HEBO 1–4 CPU 小时，取决于 λ 搜索和 GP 拟合次数。使用 10 个物理核心、16 个逻辑核心、约 16 GB 内存的 i5-13400F 台式机。在 6 个基准并行完成 RT／GS 后，每个基准分为两个进程重跑 BO。各进程将数值库和 Torch 限为一个线程。使用缓存预测，模型调用和生成费用为零。

## 实现与已知差异

- **RT** 使用论文仓库的校准、Markov-copula 拟合、连续优化和 Eq. 13 补点，保留源码的默认概率质量间隙 0.1。作者的 RT λ 调度从 0、10⁻¹⁰、10⁻⁸、10⁻⁶ 开始再翻倍，新增权重最多 24 个。公开实现的停机条件用整个模型组的首个模型成本作为基准，并设 1.25 倍容差，保留这一行为。
- **BO** 使用 HEBO 0.3.6、默认 GP 代理、每轮 4 个建议，前 4 个建议为初始样本。目标使用 Eq. 11 中的错误加 λ 乘成本。未知的训练正确概率用当前阈值路由到的模型在训练集上的平均校准置信度估计，与公开 GS 的经验目标一致。沿用公开 RT 的 λ 起点、倍增和轮数上限，BO 则以该级联的首模型成本乘 1.25 为停机阈值。每次 λ 重开优化器，至少 3 轮后，历史最优值单轮改善小于 10⁻⁵ 即停止，另设 64 轮防护上限。阈值范围是 [0,1]。按作者的 Eq. 13 逻辑在相邻 λ 最优阈值之间补点。论文未公开 Table 8 所用的 BO 代码、具体 λ 列表、训练子集和随机种子。BO 使用 2026 加级联在作者列表中的零基编号；每个基准重用这组种子。
- **GS** 使用作者的 2.5% 分位距，沿用源码的 1% 起点、99% 上限与 Skyline 筛选。训练集上阈值接受掩码相同时保留网格中首个阈值。按块计算相同的经验成本及正确率并筛选 Pareto 前沿，可避免五模型级联物化数百万候选。候选阈值在测试集上的路由可随等价候选的取舍而变化。
- **成本** 采用作者缓存单价与测试集每个模型的平均调用成本，累加到实际返回结果的模型，单位为美元／百万查询。主分析逐级联取 RT 和 BO 测试曲线的成本交集，线性映射到 [0,1]。相同成本保留最高正确率，线性插值后用梯形积分计算误差。另用同成本正确率均值、三种方法的交集、以及共同加入「总是首模型」「总是跑完整级联」两端点来检查敏感性。固定端点会改变被积分的成本范围。重叠区间宽度为零的配对在交集分析中记为缺失。
- **统计** 按基准和级联 ID 配对。AUC 差四舍五入至 12 位后输入 SciPy 1.17.0 的 Wilcoxon 符号秩检验（默认零差处理和 p 值算法），报告单侧与双侧 p 值。%Δ 为 100×mean((RT−BO)/BO)。从同五个模型及同一测试集构成的级联存在重叠，p 值按论文单位解释为名义显著性。只跑一个平衡子集，未估计跨种子方差。
- **软件** Windows 上使用两套 Python 3.11 环境。HEBO 使用 NumPy 1.26.4（超出 HEBO 0.3.6 声明的 <1.25 上限）、SciPy 1.12.0、GPy 1.13.2、GPyTorch 1.15.2 与 Torch 2.11 CPU。pymoo 0.6.0 使用未编译的实现。缓存审计与 RT 使用 SciPy 1.17.0、NumPy 2.4.2 和记录中的 Niagara 版本。[RT 环境版本](table8/environment-rt-core.txt) · [RT 本地依赖](table8/environment-rt-local.txt) · [BO 环境版本](table8/environment-bo.txt)

## 本地运行入口

以下命令均从项目目录执行。将 `mmlu` 改为目标基准名可运行对应基准。BO 的 `--shard 0` 和 `--shard 1` 分别跑作者级联列表中的偶数位和奇数位，可同时运行。省略分片参数会顺序处理该基准。

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
work/.venv-system/Scripts/python.exe work/table8_metrics.py work/author-repo/experiments/data/cascade_comparison_records.pkl work/table8_cache_audit.json
work/.venv-system/Scripts/python.exe -u work/table8_replay.py work/author-repo work/niagara work/table8 mmlu
work/.venv-hebo/Scripts/python.exe -u work/table8_bo.py work/author-repo work/table8 mmlu
work/.venv-system/Scripts/python.exe work/table8_report.py work/table8 work/table8_replay_summary.json
```

## 日志及数据

| 基准 | 抽样与规模 | RT／GS 日志 | BO 日志 |
|---|---|---|---|
| MMLU | [索引](table8/mmlu/setup.json) | [日志](table8-mmlu-rt.log) | [分片 0](table8-mmlu-bo-0.log) · [分片 1](table8-mmlu-bo-1.log) · [首个三级联](table8-mmlu-bo-smoke.log) |
| MedMCQA | [索引](table8/medmcqa/setup.json) | [日志](table8-medmcqa-rt.log) | [分片 0](table8-medmcqa-bo-0.log) · [分片 1](table8-medmcqa-bo-1.log) |
| TriviaQA | [索引](table8/triviaqa/setup.json) | [日志](table8-triviaqa-rt.log) | [分片 0](table8-triviaqa-bo-0.log) · [分片 1](table8-triviaqa-bo-1.log) |
| XSum | [索引](table8/xsum/setup.json) | [日志](table8-xsum-rt.log) | [分片 0](table8-xsum-bo-0.log) · [分片 1](table8-xsum-bo-1.log) |
| GSM8K | [索引](table8/gsm8k/setup.json) | [日志](table8-gsm8k-rt.log) | [分片 0](table8-gsm8k-bo-0.log) · [分片 1](table8-gsm8k-bo-1.log) |
| TruthfulQA | [索引](table8/truthfulqa/setup.json) | [日志](table8-truthfulqa-rt.log) | [分片 0](table8-truthfulqa-bo-0.log) · [分片 1](table8-truthfulqa-bo-1.log) |

[逐级联 AUC 与汇总 JSON](table8_replay_summary.json) · [计算 AUC 和检验](table8_metrics.py) · [汇总代码](table8_report.py)
