# Qwen run3（2026-11-22）

三种策略均处理了全部184条目标样本。模型 `myaniu/qwen2.5-1m:7b-instruct-q4_K_M`；11435项目服务、81920窗口、q8 KV、Flash Attention、单并发。协议profile为 `who_when_appendix_g_v1`，temperature 0、top-p 1，首次校验失败后最多6次修正。控制清单沿用run2。

## 全体结果

| 策略 | 最终状态 | 成功率 | Agent accuracy | Step exact | Step ±1 | Step ±2 |
|---|---:|---:|---:|---:|---:|---:|
| all-at-once | 170 ok / 14 retry_exhausted | 92.39% | 105/184（57.07%） | 22/181（12.15%） | 62/181（34.25%） | 84/181（46.41%） |
| binary search | 176 ok / 6 retry_exhausted / 2 error | 95.65% | 88/184（47.83%） | 33/181（18.23%） | 65/181（35.91%） | 83/181（45.86%） |
| step-by-step | 177 ok / 7 retry_exhausted | 96.20% | 76/184（41.30%） | 30/181（16.57%） | 59/181（32.60%） | 73/181（40.33%） |

Binary search日志中运行汇总早期将两条transport error算入失败、报称178条成功；最终checkpoint和usage核验显示实际为176 ok、6条修正耗尽、2条transport error。现指标已按最终checkpoint重算，采用176条通过校验。三条越界gold step从step指标分母排除；agent分母为184。所有失败均保留在准确率分母中。

## 请求与资源

| 策略 | 请求数 | 输入tokens | 输出tokens | usage日志延迟合计 | 经修正后成功样本 |
|---|---:|---:|---:|---:|---:|
| all-at-once | 271 | 2,295,040 | 51,169 | 5,152.83秒 | 1 |
| binary search | 874 | 2,299,794 | 10,808 | 1,225.45秒 | 30 |
| step-by-step | 779 | 1,636,501 | 89,720 | 3,752.77秒 | 37 |

合计1,924请求、6,231,335输入tokens、151,697输出tokens、usage记录延迟合计10,131.05秒（168.85分钟，不是端到端墙钟时长）。云API估算费用为0；本地电力和硬件成本未计。所有请求事件中有2条transport error，其余1,922条返回stop；stop并非独立的长输入无截断证明。

## 运行状态与复现限制

本轮三策略脚本均正常结束，没有中途恢复。修正次数表示再次执行整个策略调用的次数，不等于HTTP请求数；step-by-step、binary-search一次策略调用可能包含多次模型请求。binary-search原实现的区间定位仍有既有step-0语义审计风险，不能将其数值视作已验证论文实现。修正后的本地校验只保证输出可接受，不保证归因正确。

run2与run3采用相同冻结控制和修正规则，可做独立复跑稳定性分析；Qwen run1未启用相同修正规则及最终校验，不能将三轮无条件合并为同一协议。与DeepSeek比较仍受模型外协议和binary实现审计限制。

## 文件

| 策略 | Checkpoint | 离线指标 | 请求usage | Config | Controls |
|---|---|---|---|---|---|
| all-at-once | [JSONL](all_at_once.jsonl) | [JSON](all_at_once.metrics.json) | [JSONL](all_at_once.usage.jsonl) | [JSON](all_at_once.config.json) | [JSON](all_at_once.controls.json) |
| binary search | [JSONL](binary_search.jsonl) | [JSON](binary_search.metrics.json) | [JSONL](binary_search.usage.jsonl) | [JSON](binary_search.config.json) | [JSON](binary_search.controls.json) |
| step-by-step | [JSONL](step_by_step.jsonl) | [JSON](step_by_step.metrics.json) | [JSONL](step_by_step.usage.jsonl) | [JSON](step_by_step.config.json) | [JSON](step_by_step.controls.json) |

启动脚本为 `scripts/run_qwen7b_1m_paper_run3.ps1`。不要重复执行以覆盖已有实验目录。
