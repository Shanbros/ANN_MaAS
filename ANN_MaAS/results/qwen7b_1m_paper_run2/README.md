# Qwen run2 最终结果（2026-11-21）

三策略均已尝试全部184条，不再运行；仍有校验失败，不能称为184条全部协议成功。模型 `myaniu/qwen2.5-1m:7b-instruct-q4_K_M`；11435项目服务、81920窗口、q8 KV、Flash Attention、单并发。使用 `who_when_appendix_g_v1`，temperature 0、top-p 1；首次失败后最多6次修正，共最多7次策略尝试。未改写run1。

| 策略 | 协议成功/失败 | 成功率 | Agent accuracy | Step exact | Step ±1 | Step ±2 |
|---|---:|---:|---:|---:|---:|---:|
| all-at-once | 170/14 | 92.39% | 105/184（57.07%） | 22/181（12.15%） | 62/181（34.25%） | 84/181（46.41%） |
| binary search | 178/6 | 96.74% | 89/184（48.37%） | 33/181（18.23%） | 65/181（35.91%） | 83/181（45.86%） |
| step-by-step | 177/7 | 96.20% | 76/184（41.30%） | 30/181（16.57%） | 59/181（32.60%） | 73/181（40.33%） |

失败保留在主指标分母中。3条原始越界gold step排除于step分母，agent分母为184；步骤为0-based。

| 策略 | 请求数 | 输入tokens | 输出tokens | 请求延迟累计 | 经修正后成功的样本 |
|---|---:|---:|---:|---:|---:|
| all-at-once | 271 | 2,295,040 | 51,169 | 3,479.72秒 | 1 |
| binary search | 881 | 2,299,794 | 2,643 | 1,333.99秒 | 32 |
| step-by-step | 794 | 1,648,737 | 131,247 | 4,898.06秒 | 37 |

合计1,946请求、6,243,571输入tokens、185,059输出tokens；累计请求延迟9,711.77秒（约161.86分钟，不是墙钟总耗时）。本地云API费用估算0，不包含电力及硬件成本。Step-by-step含10次transport_error，未知用量按adapter预留计入；token合计不是全部由服务端精确确认的消耗。

## 中断恢复及比较限制

Ollama服务触及工具7200秒超时而终止，旧实验进程随后停止。恢复脚本 `scripts/resume_qwen_run2_step.py` 检查源码和数据hash，保留成功与修正耗尽记录，只重做请求错误和未尝试样本。恢复时保留108条终态，处理76条；首次进度快照之后还写入5条transport错误，因此最终checkpoint共194行，包含10条历史请求错误。按 `(source_subset, question_id)` 保留成功或最终失败后为184条。usage保留全部请求，不删错误或覆盖历史。

本轮与run1存在修正反馈和最终预测校验差异，不能将指标变化全部归因于重试收益。新校验拒绝空agent或无有效step；run1某些策略可返回这类无效归因而仍记作ok。本轮修正成功代表格式/范围通过，不代表归因正确；all-at-once多1条协议成功，但正确数量没有增加。多请求策略的修正流程会重新执行整个策略，最多7次是策略尝试上限，并非每样本最多7个HTTP请求。当前实现还会将上一策略失败输出反馈给重启后的策略调用，不应声称这是论文原始协议。

usage内所有成功响应的finish_reason为stop；这不能独立证明全部输入均未截断，完整输入验收与服务端truncated证据应分开审阅。旧DeepSeek的binary step-0退化及论文区间语义审计仍是既有限制。

## 输出文件

| 策略 | 逐题原始checkpoint | 指标与失败清单 | 全部请求用量 | 配置 | 冻结控制 |
|---|---|---|---|---|---|
| all-at-once | [checkpoint](all_at_once.jsonl) | [metrics](all_at_once.metrics.json) | [usage](all_at_once.usage.jsonl) | [config](all_at_once.config.json) | [controls](all_at_once.controls.json) |
| binary search | [checkpoint](binary_search.jsonl) | [metrics](binary_search.metrics.json) | [usage](binary_search.usage.jsonl) | [config](binary_search.config.json) | [controls](binary_search.controls.json) |
| step-by-step | [checkpoint](step_by_step.jsonl) | [metrics](step_by_step.metrics.json) | [usage](step_by_step.usage.jsonl) | [config](step_by_step.config.json) | [controls](step_by_step.controls.json) |

首次运行脚本 `scripts/run_qwen7b_1m_paper_run2.ps1`；恢复脚本见上述说明。不要再次执行这些脚本以改写本轮结果。
