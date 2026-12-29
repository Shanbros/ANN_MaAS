# Gemma 3 4B 第二轮三策略结果（2026-11-24）

三策略各184条均已尝试。模型`gemma3:4b`，项目Ollama服务11435、q8 KV、Flash Attention、81,920上下文、单并发；Appendix G文本profile，temperature 0、top-p 1，首次失败后最多6次修正。与run1独立请求、独立checkpoint，并复用相同冻结controls。

## 全体结果

| 策略 | 最终状态 | 完成率 | Agent accuracy | Step exact | Step ±1 | Step ±2 |
|---|---|---:|---:|---:|---:|---:|
| all-at-once | 160 ok / 24 retry_exhausted | 86.96% | 77/184（41.85%） | 14/181（7.73%） | 53/181（29.28%） | 83/181（45.86%） |
| binary search | 171 ok / 13 retry_exhausted | 92.93% | 78/184（42.39%） | 23/181（12.71%） | 62/181（34.25%） | 78/181（43.09%） |
| step-by-step | 136 ok / 48 retry_exhausted | 73.91% | 64/184（34.78%） | 31/181（17.13%） | 52/181（28.73%） | 69/181（38.12%） |

失败保留在全部样本分母；3条越界gold step不计入step分母。修正耗尽代表未通过本地输出/预测校验，不等于真实归因必错。Smoke输入完整性通过，但单条smoke输出为`invalid_paper_format`，本轮高格式失败风险需披露。

## 请求与用量

| 策略 | 请求数 | 输入tokens | 输出tokens | usage延迟合计 | 修正后通过样本 |
|---|---:|---:|---:|---:|---:|
| all-at-once | 477 | 5,409,615 | 67,602 | 1,431.36秒 | 125 |
| binary search | 1,232 | 4,604,396 | 3,723 | 630.80秒 | 44 |
| step-by-step | 931 | 834,732 | 54,897 | 888.95秒 | 23 |

合计2,640请求、10,848,743输入tokens、126,222输出tokens；usage中的请求延迟总计2,951.11秒（约49.19分钟，不等于墙钟总时长）。所有请求事件均为ok；本地推理云费用为0，不包含硬件/电力成本。

## 复跑观察与限制

三策略全体准确率、各状态数、请求数、输入/输出tokens和修正attempt分布均与run1完全相同；请求延迟略有不同。两轮使用相同样本、temperature 0、top-p 1及本地模型，结果具有高度一致性；这不代表第三个独立seed或统计独立样本，也不能替代run间不确定性分析。修正通过只代表本地格式/范围校验，不代表归因正确。Binary search区间语义仍有独立审计风险。

## 原始结果文件

| 策略 | checkpoint | metrics | usage | config | controls |
|---|---|---|---|---|---|
| all-at-once | [JSONL](all_at_once.jsonl) | [JSON](all_at_once.metrics.json) | [JSONL](all_at_once.usage.jsonl) | [JSON](all_at_once.config.json) | [JSON](all_at_once.controls.json) |
| binary search | [JSONL](binary_search.jsonl) | [JSON](binary_search.metrics.json) | [JSONL](binary_search.usage.jsonl) | [JSON](binary_search.config.json) | [JSON](binary_search.controls.json) |
| step-by-step | [JSONL](step_by_step.jsonl) | [JSON](step_by_step.metrics.json) | [JSONL](step_by_step.usage.jsonl) | [JSON](step_by_step.config.json) | [JSON](step_by_step.controls.json) |
