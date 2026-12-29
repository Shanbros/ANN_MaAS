# Gemma 3 4B 第三轮实验结果

日期：2026-11-24。三种策略各处理184个唯一的 `(source_subset, question_id)`。模型 `gemma3:4b`；Ollama 11435、q8 KV、Flash Attention、81,920上下文、单并发。使用Appendix G文本协议，temperature 0、top-p 1；首次失败后最多修正六次。

## 全体指标

| 策略 | ok / retry_exhausted | 校验通过率 | Agent accuracy | Step exact | Step ±1 | Step ±2 |
|---|---:|---:|---:|---:|---:|---:|
| All-at-once | 160 / 24 | 86.96% | 77/184 (41.85%) | 14/181 (7.73%) | 53/181 (29.28%) | 83/181 (45.86%) |
| Binary search | 171 / 13 | 92.93% | 78/184 (42.39%) | 23/181 (12.71%) | 62/181 (34.25%) | 78/181 (43.09%) |
| Step-by-step | 136 / 48 | 73.91% | 64/184 (34.78%) | 31/181 (17.13%) | 52/181 (28.73%) | 69/181 (38.12%) |

三条越界gold step不进入step分母；所有失败保留在主指标分母中。通过本地校验不代表归因正确。

## 请求与用量

| 策略 | 请求数 | 输入tokens | 输出tokens | usage延迟合计 | 修正后通过样本 |
|---|---:|---:|---:|---:|---:|
| All-at-once | 477 | 5,409,615 | 67,602 | 1,435.02 s | 125 |
| Binary search | 1,232 | 4,604,396 | 3,723 | 699.53 s | 44 |
| Step-by-step | 931 | 834,732 | 54,897 | 981.25 s | 23 |

合计2,640次请求、10,848,743输入tokens、126,222输出tokens。请求延迟合计3,115.80秒，不等于实验墙钟时长。全部usage事件为ok；本地云API费用为0，不含电力及硬件成本。

## 稳定性与限制

三轮汇总指标、状态数、token用量、请求数及attempt分布完全一致，延迟略有差异。它们是同数据、temperature 0下的独立复跑，不是不同随机种子的统计实验。最长轨迹smoke的格式解析未通过，格式风险需保留；binary search区间语义仍有既有审计限制。

## 输出文件

| 策略 | Checkpoint | 指标 | Usage | Config | 共享Controls |
|---|---|---|---|---|---|
| All-at-once | [JSONL](all_at_once.jsonl) | [JSON](all_at_once.metrics.json) | [JSONL](all_at_once.usage.jsonl) | [JSON](all_at_once.config.json) | [JSON](../gemma3_4b_paper_run1/all_at_once.controls.json) |
| Binary search | [JSONL](binary_search.jsonl) | [JSON](binary_search.metrics.json) | [JSONL](binary_search.usage.jsonl) | [JSON](binary_search.config.json) | [JSON](../gemma3_4b_paper_run1/binary_search.controls.json) |
| Step-by-step | [JSONL](step_by_step.jsonl) | [JSON](step_by_step.metrics.json) | [JSONL](step_by_step.usage.jsonl) | [JSON](step_by_step.config.json) | [JSON](../gemma3_4b_paper_run1/step_by_step.controls.json) |
