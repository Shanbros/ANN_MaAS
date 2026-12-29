# Qwen 7B论文profile第一轮全量结果

模型：`myaniu/qwen2.5-1m:7b-instruct-q4_K_M`；Ollama项目服务11435；q8_0 KV、Flash Attention、81920上下文、单并发、temperature 0、top-p 1。使用 `who_when_appendix_g_v1`。All-at-once出现15个响应校验失败，仍保留184分母；未重跑、不把失败改成成功。3条原始越界gold step从step分母排除。费用0仅表示本地Ollama没有云API计费，不代表无电力/硬件成本。

| 策略 | ok/error | 完成率 | Agent accuracy | Step exact | Step ±1 | Step ±2 | 请求数 | 输入tokens | 输出tokens | 平均请求延迟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-at-once | 169/15 | 91.85% | 105/184 = 57.07% | 22/181 = 12.15% | 62/181 = 34.25% | 84/181 = 46.41% | 184 | 1,519,261 | 26,179 | 12,992.91 ms |
| binary search | 184/0 | 100% | 73/184 = 39.67% | 30/181 = 16.57% | 70/181 = 38.67% | 89/181 = 49.17% | 635 | 1,579,700 | 1,905 | 1,673.08 ms |
| step-by-step | 184/0 | 100% | 56/184 = 30.43% | 20/181 = 11.05% | 49/181 = 27.07% | 62/181 = 34.25% | 661 | 1,535,437 | 75,773 | 4,789.01 ms |

三策略共1480请求、4,634,398 prompt tokens、103,857 completion tokens；云API估算费用为0（本地推理），不计电费及硬件成本。

## 实验边界

- 本轮是Qwen第二模型的第一次独立运行，不是DeepSeek checkpoint续跑。旧DeepSeek正式运行提示来源不完整，不能宣称严格仅模型不同；新paper-profile对照需按冻结manifest重新运行两边。
- Checkpoint错误行缺少`source_subset`；每份checkpoint有184行且与归一化源数据逐行ID对齐，因此本报告按位置恢复子集。后续runner应在error/budget状态始终写入subset。
- All-at-once的15条失败响应原文未保存。错误类别为ValueError；逐请求usage表明请求正常返回，但无法进一步区分文本格式解析、候选名称检查等具体原因。失败保留并计入分母。
- 所有成功响应均无usage层truncated标记。运行结束后模型已卸载，空闲RAM约9.23GiB；运行期间未采集连续峰值RAM。
- Run label为`qwen7b-1m-paper-run1`；结果目录名为`qwen7b_1m_paper_run1`。第二次run尚未执行，等待用户确认。

原逐题checkpoint、逐请求usage、配置和metrics保留在本目录对应方法文件及旁置文件中。
