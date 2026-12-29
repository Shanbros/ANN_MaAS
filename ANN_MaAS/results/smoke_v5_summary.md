# Smoke Test v5 Summary

本文件记录 5 条最短 Who&When 样本的流程 smoke test，不是正式论文结果。实际样本是 2 条 Algorithm-Generated 和 3 条 Hand-Crafted，因为当时 `--shortest` 对所有来源一起排序。

| 策略 | 成功记录 | 非成功记录 | 请求数 | Prompt tokens | Completion tokens | 估算费用（CNY） |
|---|---:|---:|---:|---:|---:|---:|
| all-at-once | 5 | 0 | 5 | 11,164 | 75 | 0.011464 |
| binary search | 3 | 1（预算中止） | 10 | 17,328 | 68 | 0.017600 |
| step-by-step | 5 | 0 | 14 | 17,678 | 174 | 0.018374 |

## 预测指标（仅成功记录）

| 策略 | Agent accuracy | Step exact accuracy | Step ±1 accuracy | Step 有效分母 |
|---|---:|---:|---:|---:|
| all-at-once | 0.80（4/5） | 0.75（3/4） | 1.00（4/4） | 4 |
| binary search | 0.667（2/3） | 0.667（2/3） | 1.00（3/3） | 3 |
| step-by-step | 0.60（3/5） | 0.50（2/4） | 1.00（4/4） | 4 |

Hand-Crafted 的越界 gold step 按既定规则不进入 step 分母。上述结果只说明当前调用链、输出格式、checkpoint、逐请求 usage 和指标计算可运行，样本量太小，不能用于方法排名或论文结论。

当前实际 `.env` 的 prompt token 上限为 20,000，因此 binary search 在第 4 条样本前触发预算中止。扩大到完整 184 条前，必须由项目所有者确认是否提高该非敏感上限、费用上限和分批策略。

## 全量运行前置条件

- 固定并记录不可变数据集 revision、文件摘要和最终样本清单。
- 确认 DeepSeek Flash 价格时段（峰值/低峰）和缓存命中假设；成本日志统一使用 CNY。
- 确认 `.env` 的 `MAX_API_REQUESTS`、`MAX_PROMPT_TOKENS`、`MAX_COMPLETION_TOKENS`、`MAX_COST_CNY`；密钥只能由项目所有者修改。
- 先完成预计请求数、token 和费用的分批预算；不能以 smoke test 费用线性外推长轨迹费用而不检查 prompt 长度。
- 规定失败请求的重试上限、429/5xx 处理、JSON 解析失败处理和 checkpoint resume 规则。
- 全量运行按策略和数据子集分开保存 checkpoint，不混合统计。
- 汇总时报告成功/失败/预算中止样本、agent/step 分母、step 容忍度、请求数、token、延迟和 CNY 费用。
- 真实全量 API 运行前再次获得项目所有者明确授权。
