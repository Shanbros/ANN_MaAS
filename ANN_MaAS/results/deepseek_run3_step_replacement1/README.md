# DeepSeek第三轮step-by-step替换结果

全部184个复合样本键已尝试；144条ok、34条retry_exhausted、6条RequestFailed。首次后最多6次策略修正，3条样本经修正后通过校验。此结果替代 `results/deepseek_paper_run3/step_by_step.jsonl`，旧结果弃用且只保留审计。

| Agent accuracy | Step exact | Step ±1 | Step ±2 | 协议成功率 |
|---:|---:|---:|---:|---:|
| 84/184（45.65%） | 45/181（24.86%） | 60/181（33.15%） | 75/181（41.44%） | 144/184（78.26%） |

所有失败保留在准确率分母中；3条越界gold step不进入step分母。模型deepseek-flash，Appendix G文本profile、temperature 0、top-p 1。修正耗尽属于本地预测校验失败，不能由错误类别推断具体原始响应；6条请求错误对应usage中的transport_error，具体HTTP/网络原因未知。

共2670次请求、预算记账6,212,098输入tokens、271,629输出tokens、估算7.298614 CNY。其中2664次服务端响应确认6,204,425输入、247,053输出tokens、估算7.192637 CNY；6次未知usage预留7,673输入、24,576输出tokens、0.105977 CNY。费用不是实收账单；旧弃用运行的历史费用另外保留，不能视为退回。

输出：[checkpoint](step_by_step.jsonl)、[metrics](step_by_step.metrics.json)、[usage](step_by_step.usage.jsonl)、[config](step_by_step.config.json)、[替换状态](ACCEPTED.json)。六轮统一汇总见 [Failure Attribution.md](../../Failure%20Attribution.md)。
