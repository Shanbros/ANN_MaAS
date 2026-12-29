# 实验结果目录

`qwen7b_1m_q8_context_81920_probe/`：2026-11-20新myaniu 7B单条完整最长输入容量探测，显式81920窗口、项目11435服务、q8 KV与Flash Attention。请求正在执行时仅有prompt与selection；返回后summary/response才是验收依据。无裁剪、无摘要，不是正式准确率实验。

`deepseek_paper_rerun1/`：本轮DeepSeek三策略论文文本profile全量重跑输出，运行脚本为 `scripts/run_deepseek_paper_rerun1.ps1`。各方法保存 `*.jsonl` 逐题checkpoint、`*.usage.jsonl` 逐请求日志、`*.config.json` 身份、`*.controls.json` 对照冻结变量和 `*.metrics.json` 完成率/指标。只在任务结束并核验后报告结果；不能与历史custom JSON实验混合。ANN设计位于docs，尚无ANN结果。

当前Qwen模型为 `myaniu/qwen2.5-1m:7b-instruct-q4_K_M`。第一轮正式三策略结果位于 `qwen7b_1m_paper_run1/`；14B旧容量探测与7B旧smoke均保留历史状态，不与当前模型混合。

`qwen_context_98304_probe/`：用户授权的单次长上下文容量探测，包含 `prompt.txt`（完整模型输入）、`selection.json`（样本、输入摘要和num_ctx）、`response.json`（若请求成功则为原始本地响应）及 `summary.json`（请求结束后的状态、token和耗时）。此为容量诊断，不是正式结果。已有目录不覆盖。

`attribution_preflight.json` 是本地生成的184条轨迹预算粗估，包含两子集和全体的数量、回合数、请求上界和输入token粗估；不是实际API用量或性能结果。`attribution_preflight --checkpoint` 可生成完成率报告，显式列出未完成样本，避免仅汇总成功样本。

`formal_comparison.md` 是三种正式归因策略的统一对比报告；原始逐题 checkpoint 保留在 `formal_all_at_once.jsonl`、`formal_binary_search.jsonl`、`formal_step_by_step.jsonl`，不能用 smoke test 文件替代。

Qwen两次复跑使用独立run label/checkpoint；DeepSeek使用独立provider/run label。`src/compare_repeated_runs.py` 可离线分别报告两次指标和预测一致率，不合并预测。第一轮Qwen正式结果见 `qwen7b_1m_paper_run1/README.md`。

新版运行在checkpoint旁生成同名 `.usage.jsonl`（逐请求用量及失败预留）和 `.config.json`（不含密钥的模型/数据/策略配置身份）。恢复时从usage日志重建累计预算；旧checkpoint无配置身份时使用新路径，不直接混用。费用是估算或未知usage预留，不是账单。历史v6之前的预算限制说明不代表新版行为。

未来新run可设置首次失败后最多6次校验修正，每次将上一输出及校验错误反馈给模型并单独记usage；耗尽标记`retry_exhausted`。此设置不会改写或自动重跑历史Qwen run1中的15条失败。

> 结果文件必须遵守项目根目录 [AGENTS.md](../AGENTS.md)。API 密钥绝不允许写入预测、指标、checkpoint、成本日志或任何其他结果文件。

本目录用于保存未来实验产生的配置、预测、指标和调用成本，负责让结果可以回溯到具体方法与输入数据。目前只有本说明文件，尚未运行实验，未生成任何性能结果。

## 未来产物约定（尚未实现）

最新验证见 [smoke_v6_summary.md](smoke_v6_summary.md)，对应三个 `smoke_v6_*.jsonl` 文件，记录真实短样本请求和逐请求 usage。历史 v5 说明曾误将 `--shortest` 选出的样本全部描述为 Algorithm-Generated，实际为混合子集，以 v6 的核对说明为准。费用均为配置单价估算，不是账单。

| 产物 | 意义 |
|---|---|
| 每次运行的独立子目录 | 区分不同方法、配置和运行时间，避免覆盖已有结果 |
| 运行配置 | 记录数据清单、源文件摘要、随机种子、模型与方法参数 |
| 逐题预测记录 | 对应样本 ID、预测答案或归因结果、失败状态与耗时 |
| 指标汇总 | 分别汇总 Who&When 的 agent/step 指标和 GSM8K 正确率 |
| API 用量与成本日志 | 记录请求、重试、token 与费用；缺失的用量明确标记为未知 |
| `failure_attribution_prompt_preview.json`（按需生成） | 离线预览的最多 N 条模型输入，只含题目和轨迹，不含评估标签；不是预测结果 |
| 归因 checkpoint JSONL（尚未正式命名） | 每题一行，记录 question ID、策略、成功/错误状态、预测、粗略 token 和时间；支持中断后 resume |
| `smoke_attribution.jsonl`（真实执行时生成） | smoke runner 的逐题 checkpoint；真实执行前需用户明确授权 |

离线输入预览和归因 checkpoint 核心已实现；smoke runner 的真实执行入口已实现但尚未执行真实请求。真实执行会写 `smoke_attribution.jsonl`；该文件不应包含密钥，真实 token usage 优先使用 provider 返回值，费用按 DeepSeek Flash CNY 配置估算。checkpoint 中的 token 是粗略估算，不能替代供应商 usage。

数据切分清单和归一化记录属于 `data/processed/`，不存放在这里。日志中不记录 API 密钥；结果必须区分适应、验证与最终测试，不能将不同数据轨道合成一个总分。可以记录脱敏后的请求次数、token usage、费用、延迟、超时、余额/额度状态和错误类型，但不能记录 Authorization header、完整请求头、密钥片段或任何可恢复密钥的信息。API 密钥只能由项目所有者本人修改；agent 发现余额、失效或延迟问题时只能报告。CPU 实验由用户亲自启动，运行前按重大步骤进行检查。
