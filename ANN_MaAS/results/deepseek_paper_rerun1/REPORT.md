# DeepSeek Paper-Protocol Rerun 1

日期：2026-11-18。模型 `deepseek-flash`，paper profile `who_when_appendix_g_v1`，temperature 0、top-p 1、文本输出。数据为Who&When全部184条；Step以0-based计。3条越界gold step不进入step分母。每种策略单独调用/usage/config/control文件。

## 全体结果

| 策略 | 完成/184 | Agent accuracy | Step exact | Step ±1 | Step ±2 | Requests | Prompt tokens | Completion tokens | 估算CNY |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-at-once | 181/184 (98.37%) | 111/184 (60.33%) | 39/181 (21.55%) | 83/181 (45.86%) | 108/181 (59.67%) | 185 | 1,450,049 | 42,205 | 1.618869 |
| binary search | 184/184 (100%) | 61/184 (33.15%) | 19/181 (10.50%) | 55/181 (30.39%) | 66/181 (36.46%) | 624 | 1,499,102 | 1,248 | 1.504094 |
| step-by-step | 184/184 (100%) | 83/184 (45.11%) | 44/181 (24.31%) | 77/181 (42.54%) | 94/181 (51.93%) | 1,224 | 3,370,650 | 120,016 | 3.850714 |

All costs are estimates using configured CNY prices, not provider invoices. All-at-once had 3 parse/validation errors and 1 `finish_reason=length` event followed by a successful retry; the retry is included in usage. No final sample was accepted from a truncated response. The 3 errors remain in the full denominator.

## By subset

| Strategy | Algorithm agent | Algorithm step | Hand agent | Hand step |
|---|---:|---:|---:|---:|
| all-at-once | 78/126 (61.90%) | 34/126 (26.98%) | 33/58 (56.90%) | 5/55 (9.09%) |
| binary search | 61/126 (48.41%) | 19/126 (15.08%) | 0/58 (0%) | 0/55 (0%) |
| step-by-step | 48/126 (38.10%) | 33/126 (26.19%) | 35/58 (60.34%) | 11/55 (20.00%) |

## Known binary-search validity issue

Offline output inspection shows binary search predicts step 0 on 125/126 Algorithm-Generated rows and 57/58 Hand-Crafted rows. In Hand-Crafted, step 0 is the human query; the resulting predicted agent is null/incorrect. This strong left-boundary collapse indicates the current half-range prompt/recursion convention remains semantically defective or incompatible with the paper's ambiguous range placeholder. Although all requests completed, binary-search metrics are **not considered a valid paper-faithful baseline** pending protocol correction and a new run. Do not use its low scores as a model capability conclusion.

## Comparability and provenance

This run uses Appendix G-style text prompts; it is separate from historical `formal_*` JSON-prompt runs. The paper's official code files could not be retrieved in this environment; prompts were transcribed from the supplied PDF. The old DeepSeek full run did not preserve the actual prompt text and cannot be retroactively paired as “model-only difference”. The run manifest stores prompt hash, common temperature/top-p, text-mode, dataset digest and code/adapter hashes for future paired runs.

Artifacts: `all_at_once.jsonl`, `binary_search.jsonl`, `step_by_step.jsonl`; companion `.usage.jsonl`, `.config.json`, `.controls.json`, `.metrics.json`. No API key values are present in these files.
