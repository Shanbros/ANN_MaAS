# DeepSeek第三轮结果

本目录旧step-by-step已弃用，仅作审计记录。[替换重跑](../deepseek_run3_step_replacement1/README.md)已结束并进入统一归档：144条ok、34条修正耗尽、6条请求错误，Agent 45.65%、step exact 24.86%。下表step-by-step为已弃用历史值；all-at-once与binary search继续有效。

本轮三策略均已尝试184条，模型deepseek-flash，Appendix G文本profile，temperature 0、top-p 1、首次后最多6次策略修正。统一六轮归档见 [Failure Attribution.md](../../Failure%20Attribution.md)。

| 策略 | ok / 修正耗尽 / 请求错误 | Agent | Step exact | Step ±1 | Step ±2 |
|---|---:|---:|---:|---:|---:|
| all-at-once | 183 / 1 / 0 | 112/184 (60.87%) | 32/181 (17.68%) | 44.75% | 58.01% |
| binary search | 184 / 0 / 0 | 84/184 (45.65%) | 22/181 (12.15%) | 32.60% | 41.44% |
| step-by-step | 50 / 22 / 112 | 28/184 (15.22%) | 22/181 (12.15%) | 16.02% | 18.23% |

Step-by-step的112条RequestFailed对应transport_error，具体HTTP/网络原因未保存，不能断言余额或密钥问题。22条修正耗尽也保留在分母中。结果受到传输失败严重影响，不宜作为模型能力结论。没有自动重跑失败样本。

合计2323请求，预算记账输入5,963,941、输出610,667 tokens，估算8.406609 CNY。包含112次未知usage预留：55,473输入、458,752输出tokens、1.890481 CNY；服务端实际确认部分估算6.516128 CNY。费用均为配置单价估算而非账单。All-at-once两次length事件及扩容重试计入用量。

文件分别为三策略同名 `.jsonl` checkpoint、`.metrics.json`完整分母指标、`.usage.jsonl`逐请求日志、`.config.json`配置。各文件链接均已纳入根目录六轮归档。原始记录未覆盖；旧JSON协议、修正规则与binary-search实现审计限制见统一归档。
