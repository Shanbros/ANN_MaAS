# 新 Qwen 7B 单条最长输入 smoke test：通过

日期：2026-11-20。单次本地请求，无云端API费用，未启动全量实验。

## 配置及输入

- 模型：`myaniu/qwen2.5-1m:7b-instruct-q4_K_M`，本地标签ID前缀 `9d5daa5ceeff`，约4.7GB。
- 项目服务：127.0.0.1:11435，Flash Attention开启，K/V缓存q8_0，单并发。
- 显式窗口81920；最大生成4096，temperature=0，top-p=1。
- 选择当前论文profile字符数最多的完整轨迹：Hand-Crafted，121回合，308845字符。按字符数选择，不等同于已经用精确tokenizer验证所有184条输入中的最大token数。
- 输入摘要：`5dea3b2b61bd5ee5a1917b084fecab00d9cf8558e50f98f94b8af0602c787195`。

## 实际结果

| 项目 | 观察 |
|---|---:|
| 实际窗口 | 81920 |
| 输入tokens | 74678 |
| 缓存输入tokens | 0 |
| 输出tokens | 109 |
| 停止原因 | stop |
| 总墙钟耗时 | 101.63秒 |
| 加载耗时 | 约7.09秒 |
| 预填充耗时 | 约83.37秒，895.70 tokens/s |
| 生成耗时 | 约10.85秒，9.95 tokens/s |
| GPU offload | 25/29层 |
| CPU KV缓存 | 340 MiB |
| CUDA KV缓存 | 2040 MiB |
| 服务端最终截断标记 | **truncated=0** |

服务端日志的 `task.n_tokens=74678`、初始化采样时text/total均为74678、响应prompt_eval_count=74678三者一致。最终release日志明确 `truncated=0`，本条完整输入未被截断；输出也未达到4096上限。

完成后keep_alive=0自动卸载，项目服务加载模型数0；现场空闲物理内存约6.12GiB、虚拟内存余量约18.99GiB，pagefile当前103MiB/峰值111MiB。没有连续采样，不能把卸载后的内存余量当作推理时余量，也不能据此报告准确的RAM/显存峰值。

预测为WebSurfer/step14且附有解释；格式可解析，但本探测仅验收容量、运行与输入完整性，不据此宣称归因正确或模型性能达标。

## 文件及边界

`prompt.txt`保存完整无标签输入，`selection.json`保存选样和摘要，`response.json`保存原始本地响应，`summary.json`保存请求统计。本README补充服务端加载/结束日志审计。旧14B和普通7B失败探测仍保留，不混用结果。

结论：当前7B/Q4_K_M权重量化、q8 KV、Flash Attention、81920窗口在本机成功完成这一条74.7k输入请求；不能保证所有可能输入和并发负载均可运行，也不证明1M窗口可在本机承载。全量运行仍需相同部署、检查各实际prompt长度与停止标记、正确冻结论文提示及模型对照设置。
