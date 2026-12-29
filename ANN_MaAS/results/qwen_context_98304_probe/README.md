# Qwen 长上下文容量验收：未通过

请求：`qwen2.5:7b-instruct`，完整121回合Hand-Crafted轨迹，308,528字符；项目没有裁剪或摘要。请求指定 `num_ctx=98304`、`num_predict=4096`、temperature=0、top-p=1。

| 检查项 | 观察 |
|---|---|
| 请求返回 | 成功，约24.2秒 |
| 输出停止原因 | `stop`，输出163 tokens；未达到输出上限 |
| 输入处理统计 | `prompt_eval_count=16386`，`prompt_eval_cached_count=0` |
| 请求后的运行时窗口 | `ollama ps` 显示 CONTEXT=32768，未显示请求的98304 |
| 模型元数据窗口 | 32768 |
| Ollama版本 | 0.40.16 |
| 运行设备 | `ollama ps` 显示9%/91% CPU/GPU，非纯CPU推理 |

结论：有正常文本输出，但**完整长输入验收未通过**。设置num_ctx没有得到预期的实际加载窗口；输入处理统计也与完整输入需要的容量存在疑点。不能仅根据字符/token粗略比例确证丢失多少输入，也不能从当前证据确定内部截断位置或具体原因。未执行精确tokenizer计数或服务端截断诊断，因此不能宣称整条轨迹完整进入模型。

预测为WebSurfer/step0，但格式可解析不等于输入完整或归因正确，本记录不作为正式实验成绩。

文件：`prompt.txt`为完整实际输入；`selection.json`为样本和输入摘要；`response.json`为原始本地响应；`summary.json`为探测器的请求统计。summary的`status=response_received`只描述HTTP响应，不代表容量验证通过。本README补充请求完成后的运行时检查。

下一步应核实Ollama的实际上下文限制及模型支持范围，或使用经验证足够上下文的部署。禁止为完成实验而静默裁剪、摘要、丢弃长样本；改变样本范围需另立实验协议。
