# Qwen3.7-plus run2暂停与最终step状态（2026-11-25）

用户要求暂时暂停。All-at-once和binary search已完成；step-by-step运行到87/184条后按要求停止，随后只恢复未尝试样本和3条传输错误。现三策略checkpoint都有184个最终样本状态，进程已退出；step仍有请求错误。

| 策略 | 已尝试 | ok | retry_exhausted | error | requests | 估算CNY | 状态 |
|---|---:|---:|---:|---:|---:|---:|---|
| all-at-once | 184 | 181 | 3 | 0 | 206 | 4.275314 | 已结束 |
| binary search | 184 | 170 | 14 | 0 | 1,154 | 5.989736 | 已结束 |
| step-by-step | 184 | 24 | 64 | 96 | 707 | 11.855212 | 全覆盖但有请求错误 |

Step-by-step最终metrics从184条checkpoint重算；Agent 11/184（5.98%），Step exact 9/181（4.97%）、±1 11/181（6.08%）、±2 14/181（7.73%）。其中96条恢复期请求收到HTTP 400 `invalid_parameter_error`，另3条为旧transport_error。

诊断确认单条step prompt以4096输出上限会收到HTTP 400 `invalid_parameter_error`；移除top_p或enable_thinking任一单项仍报400。低额度/短输出诊断成功，但精确拒绝参数尚未确定。没有重发96条400错误。Step usage含请求与未知用量预留，11.855212 CNY不是账单，距15 CNY上限约3.14 CNY。

## 对96条HTTP 400的全量重跑成本评估

费用历史说明：79.48 CNY和46.22 CNY均为未实测前的粗略请求量预测，未正确反映策略在每条轨迹内可能早停，不用于实际花费报告。之后用户将96条失败样本置于独立目录完整起始step重跑，实际只发生96次请求；96/96均收到HTTP 400 `invalid_parameter_error`，usage中预留估算9.717438 CNY，没有有效预测。详见 `results/qwen37_plus_step_failed96_rerun1/README.md`。现已复现系统性API参数拒绝；具体字段仍未定位。暂停进一步重试，原checkpoint和usage均保留。
