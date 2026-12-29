# 失败归因、ANN 与 MaAS｜复现说明

## 项目文件结构

以下路径以压缩包解压后的 **`ANN_MaAS/`** 为根目录。先在这里核验归档，再进入 `code/` 做实验。目录树列出主要入口，其余依赖见下表。

```text
ANN_MaAS/
├── README.md                        目录、代码说明与复现命令
├── 实验结果.docx                    实验结果与对应文件路径
├── verify.py、SHA256.json           离线复算与文件校验清单
├── data/source_questions.json       GSM-Hard 选取的题面与原始标签
├── results/                         本次交付的固定结果，复算时只读
│   ├── attribution_rows.json        匿名的参考标注与 33 组预测
│   ├── attribution.json             归因指标汇总
│   ├── reviewed.json                修订题面、计算标签、样本分区
│   ├── ann_training.json、ann_cases.json    适配摘要与第 43、46 题节点记录
│   ├── maas_train.json、routes.json         训练记录与路由计划对照
│   ├── maas_calls.json                      逐题实际算子及结束原因
│   ├── maas_checkpoint/             控制器权重、优化器状态、校验信息
│   ├── vanilla.json、ann.json、maas.json    各组逐题预测及调用数
│   ├── *_manifest.json              模型、种子、样本顺序与实验标识
│   └── comparison.json              三组汇总与相对单模型的逐题胜负
└── code/                            以下实验命令的工作目录
    ├── src/                         归因、ANN、MaAS 和公共运行模块
    │   ├── ann_v1/                  ANN 当前工作流与反向优化实现
    │   └── adaptation/              请求日志
    ├── scripts/                     数据核算、训练、评测与分析入口
    ├── tests/                       离线单测及合成实验
    ├── references/MaAS/             GSM8K 算子提示模板
    ├── experiments/reproduction/    policy.json：实验授权与预算约束
    ├── ANN-INDEPENDENT-RUNTIME-V1-SOURCE-MANIFEST.json  ANN 环境与源码指纹
    └── requirements*.txt、versions.txt                 依赖和实测版本
```

## 代码文件的作用

以下文件名均相对 `code/`。推荐沿 **数据 → 实验入口 → 对应模块 → 评分** 的顺序阅读。

| 部分 | 文件 | 主要职责 |
|---|---|---|
| 失败归因 | `src/data_prep.py` | 原始数据标准化和分区；完整预处理依赖未打包的原始数据。 |
| 失败归因 | `src/paper_faithful_prompts.py` | 构建三种归因策略的论文格式提示，解析智能体名称和错误步骤。 |
| 失败归因 | `src/failure_attribution.py` | 整段、二分、逐步归因；`score_attributions` 分别统计责任智能体、精确步骤与容差指标。 |
| 失败归因 | `scripts/archive_failure_attribution.py` | 在原项目中合并重试与替换记录、计算不同分母。压缩包内用根目录的 `verify.py` 复算原分母指标。 |
| ANN | `src/ann_v1/forward.py` | 建立候选团队，执行规划、求解、复核，传递节点输出并复核算式。 |
| ANN | `src/ann_v1/optimization.py`、`controller.py` | 前者定位错误、校验候选和配对增益，后者根据证据和尝试次数决定是否修改。 |
| ANN | `src/ann_v1/experiment.py` | `run` 遍历适配题，`attempt` 生成文本反馈与候选、执行 Gate 和提交，`evaluate` 单题评分。 |
| ANN | `src/ann_v1/checkpoint.py`、`protocol.py` | SQLite 日志、状态恢复、未知请求保护；核验运行环境、源码与数据身份。 |
| ANN | `src/ann_round33_provider.py`、`scripts/run_ann_v1.py` | 前者将工作流接到云端模型；后者只允许本地合成实验。 |
| MaAS | `src/maas_neural.py` | 文本编码、多层算子采样、策略对数概率和 `utility_loss`。 |
| MaAS | `src/maas_paper_workflow.py` | `PaperWorkflow.forward` 执行路由计划、处理算子异常、投票和验证。 |
| MaAS | `src/maas_arithmetic.py`、`maas_reference_prompts.py` | 受限算术执行与上游提示模板加载；模板为 `references/` 下的 `prompt.py`、`op_prompt.py`。 |
| MaAS | `src/maas_neural_checkpoint.py` | 保存或恢复控制器、Adam 状态，检查权重哈希及编码器身份。 |
| 共用 | `src/api_adapter.py`、`qwen_plus_config.py`、`adaptation/request_journal.py` | 模型请求、路由配置、超时与预算检查、调用记录及费用预留。 |
| 数据与实验 | `scripts/hard_reviewed.py` | `EDITS` 指定题面替换，`splits()` 按题面计算标签并检查分区隔离。 |
| 数据与实验 | `scripts/hard_trained.py` | `train_ann`、`train_maas` 训练，`evaluate_arm` 加载相应检查点完成三组评测。 |
| 数据与实验 | `scripts/hard_trained_report.py` | 读取新实验的日志和预测，核对顺序、标签与请求数，生成 `comparison.json`。 |
| 兼容依赖 | `scripts/hard_baselines.py`、`scale_baselines.py` | 提供历史抽样、配置导入和结果保存函数；旧实验入口依赖完整工作区。 |
| 兼容依赖 | `src/ann_forward.py`、`ann_full.py`、`mas_experiment.py` | 历史工作流及公共工具，含当前仍使用的数值解析 `ann_numeric` 和摘要函数。 |
| 兼容依赖 | `src/maas_controller.py`、`maas_contextual.py`、`maas_neural_sealed.py`、`maas_seal.py` | 历史控制器、测试编码器及封存评测支持，不作为本次训练入口。 |
| 试验与测试 | `tests/test_paper_faithful_prompts.py`、`test_ann_math_feedback.py`、`test_hard_reviewed.py` | 归因协议、节点反馈、算式、题面修订和分区测试。 |
| 试验与测试 | `tests/test_maas_policy.py`、`test_maas_math_contract.py`、`test_maas_neural.py` | 合成策略训练、算子恢复、控制器和测试用编码器。 |

## 如何复现和做实验

| 想做什么 | 从哪里开始 | 需要付费 API 吗？ |
|---|---|---|
| 复核报告中的 33 组归因指标、三组数学成绩 | A：解压后运行一个命令 | 否，仅需 Python 标准库 |
| 验证代码、运行 ANN 与 MaAS 合成实验 | B：创建环境，执行测试与演示 | 否，首次安装依赖可能需要联网 |
| 重新训练并产生新的模型回答 | C：配置云端模型与本地编码器 | 是，按调用量计费 |

### A. 离线复算已有结果（推荐先做）

在 `ANN_MaAS/` 打开终端，使用 Python 3.10 及以上版本。请先完整解压，不要单独移动 `verify.py`。

```powershell
python -B verify.py
```

预期看到 `Who&When: 33 groups checked`、`vanilla 48/50`、`ann 40/50`、`maas 44/50` 和最后的 `OK`。程序核对文件哈希、分区、预测、逐题胜负与调用数；不会重新请求模型。若提示文件哈希不符，先用未修改的解压副本核验。

**失败归因的单独实验：** 在同一目录执行下列命令，计算历史 Qwen 第 2 轮三个策略同时命中责任智能体和精确步骤的次数。将 `Qwen 2 /` 换成 `DeepSeek 3 /` 可比较其他轮次。匿名编号只在同一条样本内可比。

```powershell
python -c "from verify import read; d=read('results/attribution_rows.json'); print({k:sum(1 for (a,s,n),(b,t,ok) in zip(d['gold'],v) if ok and a==b and type(s) is int and 0<=s<n and s==t) for k,v in d['predictions'].items() if k.startswith('Qwen 2 /')})"
```

交付包不含 Who&When 对话原文和历史模型服务。若要重新生成归因预测，需要另行取得原始数据，按 `data_prep.py` 标准化，给 `paper_faithful_strategy(method, record, model_call)` 提供模型回调，再用 `score_attributions` 对齐参考标注。单靠匿名数据只能重算指标。

### B. 安装环境并运行离线机制实验

以下示例使用 Windows PowerShell，从 `ANN_MaAS/` 开始，虚拟环境建在包外。安装依赖后保持工作目录为 `code/`。实测环境为 Python 3.12.4、SQLite 3.45.3，精确版本见 [versions.txt](code/versions.txt)。

```powershell
py -3.12 -m venv ..\ann-maas-env
$py = (Resolve-Path ..\ann-maas-env\Scripts\python.exe).Path
cd code
& $py -m pip install -r requirements.txt
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install sentence-transformers safetensors numpy
& $py -B -c "from scripts.hard_reviewed import splits; print({k:len(v) for k,v in splits().items()})"
& $py -B -m unittest -q tests.test_paper_faithful_prompts tests.test_ann_math_feedback tests.test_hard_reviewed tests.test_maas_math_contract tests.test_maas_policy
```

预计得到 `adaptation: 12`、`gate: 4`、`test: 50` 和 `Ran 28 tests`、`OK`。上面安装的是可用版本；复现实验环境时按 `requirements-maas.txt` 和 `versions.txt` 核对版本及 CPU 构建。ANN 运行时严格检查 Python、SQLite 版本及源码指纹；如遇 `manifest ... mismatch`，先核对版本与文件是否被修改，不要关闭校验。

**ANN 合成试验**：先运行加法任务，观察 `attempts` 和 `decisions`。第二条命令读取同一已完成检查点；新实验需换一个未使用的输出目录。

```powershell
& $py -B -m scripts.run_ann_v1 --mode mock --profile addition --output ann_v1_runs/demo
& $py -B -m scripts.run_ann_v1 --mode mock --profile addition --output ann_v1_runs/demo --resume
```

实测加法任务出现 `committed`。想比较依赖关系或记忆约束，将 `--profile` 改为 `dependency`、`constraints` 或 `hybrid`，同时修改 `--output`。合成结果用于检查更新和恢复流程，不能作为真实数学任务的精度。

**MaAS 合成试验**：

```powershell
& $py -B -m tests.test_maas_policy
```

分别用种子 7、42、101 模拟策略更新。每行依次是种子、实际更新次数、路由变化题数、训练前和训练后的 `(正确数, 平均效用)`。对比三个种子可观察到路由变化与正确数变化不总是同向。

### C. 新建云端 GSM-Hard 对照实验（可选，产生费用）

**先检查条件。** 使用新的解压副本，从 `code/` 运行。保留上级 `data/` 和 `results/`，确保 `code/results/hard_reviewed_train01/` 和 `code/ann_v1_runs/` 中没有同名运行。先执行 `& $py -B -m scripts.hard_trained --help` 查看参数，不带 `--execute` 不发起实验。

1. **模型与授权**：由项目所有者在受信任的运行环境中配置 `LLM_API_KEY_2`，不把密钥写入命令、代码、文档或交付包。`LLM_BASE_URL_2` 使用已获授权的阿里云 HTTPS 兼容端点，主机名须以 `.maas.aliyuncs.com` 结尾。`LLM_MODEL_2` 必须为 `qwen3.7-plus` 才能通过共享配置检查；实验入口随后用 `QwenProvider(flash35=True)` 切换到实际评测模型 `qwen3.5-flash`。运行前确认该模型可用、当前价格和预算。
2. **请求与费用**：由所有者设定 `MAX_API_REQUESTS` 和 `MAX_COST_CNY`。缺省值仅 1 次和 1 元，通常无法完成。各组请求上限取配置与脚本上限中的较小值：原版 50、ANN 训练 1200、ANN 评测 600、MaAS 训练 72、MaAS 评测 300。单进程费用上限至多 15 元，长输出预留也占用可用预算。项目总上限不代表账户余额，多个进程没有共享实时余额。确认总预算后再逐项运行。
3. **编码器**：MaAS 需要手动准备 `sentence-transformers/all-MiniLM-L6-v2` 的完整本地模型目录，放在 `code/references/models/all-MiniLM-L6-v2/`，版本 `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`。程序只读本地文件。包中的 `results/maas_checkpoint/` 只含路由控制器与优化器，不能替代编码器。

按顺序执行，每步成功后再继续。前三条分别生成原版预测、ANN 首轮工作流和对应评测；后两条训练并评测 MaAS。最后一条只做本地汇总。

```powershell
& $py -B -m scripts.hard_trained vanilla --execute
& $py -B -m scripts.hard_trained ann_train --execute
& $py -B -m scripts.hard_trained ann --ann-source ann_train --execute
& $py -B -m scripts.hard_trained maas_train --execute
& $py -B -m scripts.hard_trained maas --execute
& $py -B -m scripts.hard_trained_report
```

**读取新结果**：查看 `code/results/hard_reviewed_train01/<组名>/summary.json` 和同级 `manifest.json`，三组全部完成后查看 `code/results/hard_reviewed_train01/comparison.json`。`wins`、`losses` 为相对本次单模型的题号。ANN 训练检查点在 `code/ann_v1_runs/`，MaAS 在 `maas_train/batch_*/`。遇到超时或身份不匹配先核对已有日志，保留未确认记录，避免重复计费。

**与历史实验的区别**：上述可重复流程让两条线使用同一批 12 道训练题，ANN 评测显式加载 `ann_train`。归档运行另做了追加尝试，最终采用 `ann_remaining`；两个历史检查点的工作流摘要相同，均未提交更新。`ann_extra`、`ann_tail`、`ann_remaining`、`ann_long` 含针对当时中断记录的检查，不要当作常规新实验步骤。云端模型输出可能变化，准确复核历史分数请使用 A。若要研究一个参数的影响，在另一份独立副本中仅改变一项，例如 `scripts/hard_trained.py` 中 Adam 的学习率；保持模型、题目、种子、评分和预算一致，对比逐题胜负与调用量。
