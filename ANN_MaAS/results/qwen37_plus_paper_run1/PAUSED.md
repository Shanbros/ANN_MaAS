# Qwen3.7-plus run1最终状态（2026-11-25）

前置smoke已通过。all-at-once和binary search先完成；step-by-step曾暂停于50/184条，后按用户要求仅续跑134条从未尝试样本，旧的15 ok与35 retry_exhausted均保留、不重试。当前三种策略均已有184条最终状态。所有模型请求进程已停止。

| 策略 | checkpoint样本数 | ok | retry_exhausted | 请求数 | 状态 |
|---|---:|---:|---:|---:|---|
| all-at-once | 184 | 182 | 2 | 199 | 已结束 |
| binary search | 184 | 173 | 11 | 1,079 | 已结束 |
| step-by-step | 184 | 15 | 40 | 480 | 覆盖完成；另有129条请求错误 |

Smokes记录在 `results/qwen37_plus_acceptance/summary.json`：thinking关闭，短响应OK，最长输入协议输出解析通过；含smoke共2请求、79,308输入tokens、203输出tokens、估算0.16024 CNY（按用户价目及保守最高档预算估算，不是账单）。免费额度未抵扣。

评测请求费用估算：all-at-once 4.004960 CNY；binary search 5.515304 CNY；step-by-step 14.017560 CNY。Step-by-step评测中351次provider响应确认费用0.928068 CNY；129次transport_error的未知用量预留为13.089492 CNY（input 68,046、output 528,384 tokens），不是provider账单。step journal之后追加了6次诊断/适配器验证请求（其中一次在本地诊断代码异常前已计预留），最终journal累计预算数高于step metrics中的评测成本；这些诊断不计入184条预测，也不能混作策略评测用量。未知错误详情未保存，不能断言旧批次的具体拒绝原因。

## 恢复记录与限制

恢复脚本 `scripts/resume_qwen_plus_step_run1.py` 核对run identity、数据hash和样本顺序，只选择原checkpoint未出现的134条；50条已有终态未重试。usage journal自动恢复，恢复时尚余9,684请求预算。step-by-step最终状态为15 ok、40 retry_exhausted、129 RequestFailed；失败按错计后Agent准确率7/184（3.80%），Step exact 6/181（3.31%）、±1 8/181（4.42%）、±2 10/181（5.52%）。

恢复runner最初生成的metrics只覆盖134条pending输入，已通过 `attribution_preflight` 从完整184条checkpoint离线重算。未发额外模型请求。run目录不得再次执行原启动脚本或恢复脚本。

step-by-step替换重跑已完成，独立结果见 `results/qwen37_plus_step_rerun1/README.md`：184条中47 ok、137 retry_exhausted、0 transport_error；Agent accuracy 20/184（10.87%）。解释step-by-step的最终run1结果时采用替换run；本目录旧step checkpoint只用于审计，不能与替换checkpoint合并。

输出文件：[all-at-once](all_at_once.jsonl)、[binary search](binary_search.jsonl)、[step-by-step部分checkpoint](step_by_step.jsonl)，各自同名usage/config/controls文件保留。
