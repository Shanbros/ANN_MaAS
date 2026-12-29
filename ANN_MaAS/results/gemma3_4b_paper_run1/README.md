# Gemma 3 4B 三策略结果（2026-11-23）

模型 `gemma3:4b`（本机ID前缀68ceab7e468a）；项目Ollama服务11435，q8 KV、Flash Attention、单并发，窗口81920。使用Appendix G文本profile、temperature 0、top-p 1；首次校验失败后最多6次修正。三种策略各尝试全部184个(source_subset, question_id)样本。

## 全体结果

| 策略 | 最终状态 | 完成率 | Agent accuracy | Step exact | Step ±1 | Step ±2 |
|---|---|---:|---:|---:|---:|---:|
| all-at-once | 160 ok / 24 retry_exhausted | 86.96% | 77/184（41.85%） | 14/181（7.73%） | 53/181（29.28%） | 83/181（45.86%） |
| binary search | 171 ok / 13 retry_exhausted | 92.93% | 78/184（42.39%） | 23/181（12.71%） | 62/181（34.25%） | 78/181（43.09%） |
| step-by-step | 136 ok / 48 retry_exhausted | 73.91% | 64/184（34.78%） | 31/181（17.13%） | 52/181（28.73%） | 69/181（38.12%） |

失败保留在主分母；3条越界gold step从step分母排除。Retry exhausted表示六次修正后仍未通过本地输出/预测校验，不等于模型归因必然错误。smoke已正常stop且无输入截断，但单条smoke未通过Appendix G格式解析；本轮因此包含高格式失败风险。

## 请求和资源

| 策略 | 请求数 | 输入tokens | 输出tokens | usage延迟合计 | 修正后通过样本 |
|---|---:|---:|---:|---:|---:|
| all-at-once | 477 | 5,409,615 | 67,602 | 1,427.41秒 | 125 |
| binary search | 1,232 | 4,604,396 | 3,723 | 629.32秒 | 44 |
| step-by-step | 931 | 834,732 | 54,897 | 888.09秒 | 23 |

合计2,640次请求、10,848,743输入tokens、126,222输出tokens；逐请求延迟合计2,944.82秒（约49.08分钟，不是墙钟总时长）。本地推理云端费用0，不包括硬件和电力成本。三种策略usage事件全部为成功stop，无transport_error或length响应。

## 输入完整性及解释边界

最长轨迹为121 turns、308,845字符；Gemma 81,920窗口smoke报告prompt_eval_count=81,630、done_reason=stop、eval_count=128、约27.57秒。服务端输入未截断；但smoke response为`invalid_paper_format`。全量请求的finish_reason均为stop，但服务端prompt token并未对所有样本单独进行外部truncation审计。

六次修正指首次失败后最多六次完整策略重试；binary和step-by-step一次策略调用包含多个模型请求，所以不等于最多7个HTTP请求。修正成功只表示预测通过本地格式和范围校验，不代表归因正确。Binary search的区间实现仍有既有论文语义审计风险。

## 原始文件

| 策略 | checkpoint | metrics | usage | config | controls |
|---|---|---|---|---|---|
| all-at-once | [jsonl](all_at_once.jsonl) | [json](all_at_once.metrics.json) | [jsonl](all_at_once.usage.jsonl) | [json](all_at_once.config.json) | [json](all_at_once.controls.json) |
| binary search | [jsonl](binary_search.jsonl) | [json](binary_search.metrics.json) | [jsonl](binary_search.usage.jsonl) | [json](binary_search.config.json) | [json](binary_search.controls.json) |
| step-by-step | [jsonl](step_by_step.jsonl) | [json](step_by_step.metrics.json) | [jsonl](step_by_step.usage.jsonl) | [json](step_by_step.config.json) | [json](step_by_step.controls.json) |

长度smoke记录：[Gemma smoke summary](../gemma3_4b_longest_smoke_81920/summary.json)。首次错误窗口测试单独留在 `results/gemma3_4b_longest_smoke/`。
