# 提示词保真与模型对比审计

审计日期：2026-11-18。本文对照项目提供的 `1.pdf` Appendix G、当前 `src/failure_attribution.py`、DeepSeek 正式运行身份清单，以及后续 Qwen smoke run 配置。此为离线代码/文档检查，没有模型请求。

## Appendix G 规定的提示形式

| 方法 | 论文模板要点 | 回复形式 |
|---|---|---|
| All-at-once | 给问题与完整 failure log；找负责 agent、首次错误 step、错误原因；候选集为空时仍要求心中选择一个 agent | `Agent Name:`、`Step Number:`、`Reason for Mistake:` 三行文本 |
| Step-by-step | 每次给问题与截至当前 step 的 history，询问“最近一个 agent 的 action 是否有妨碍解题的错误”，要求避免过度批评 | `Yes/No` 加判断理由；算法逐回合顺序调用 |
| Binary search | 给问题和当前 log segment，判断错误更可能在 upper 或 lower half；不要求解释 | 只输出 `upper half` 或 `lower half` |

论文 Algorithm 2 将当前区间下半段 `L[low:mid]` 提供给模型；回答 lower half 则收窄至该段，回答 upper half 则移动到剩余上段，最后从定位 turn 读取 agent。Appendix G 的 range 占位描述不够完整；当前实现以 Algorithm 2 伪代码的下半段输入和递推规则为准，并作为协议明确记录。

## 当前实现与论文差异

1. 当前 all-at-once、step-by-step、binary-search 都改成了自定义 JSON schema；论文要求文本格式，不是 JSON。
2. 当前 all-at-once 加入了较长的因果来源、禁止归咎 verifier、强制候选 agent/step 等额外指示；这些不是 Appendix G 原始模板的一部分。
3. 当前 step-by-step 使用 `is_error` JSON，并要求定位“导致最终失败的根因”；论文模板是对最近 action 的 Yes/No 判断加理由，且明确“avoid being overly critical”。两者判定边界不同。
4. 旧 binary search 使用 JSON `left/right`，与论文不符。新增 `who_when_appendix_g_v1` 使用文本 `upper half/lower half`，提供 Algorithm 2 当前下半段并按伪代码更新区间。
5. 当前响应解析和 agent 候选校验是项目新增后处理；可以保留为解析/评估层约束，但提示输出格式如改为论文模板，就必须实现对应的稳健文本解析，并把格式不合规样本记为失败，不能暗中改写 prompt。
6. Qwen smoke run 使用了后期加强的自定义因果提示。DeepSeek 正式运行的 checkpoint 记录源码 SHA-256，但未保存每条完整 prompt；源码在运行后已修改，且项目无 Git 提交历史可恢复旧版，因此不能从现有工件证明其逐字 prompt。
7. 新 profile 已将 DeepSeek/Ollama 的 temperature 与 top-p 设为共同显式参数，关闭 JSON mode，run manifest 记录 provider、解码设置和 prompt hash。仍需通过 dry-run comparison group 固定样本与 profile。

结论：当前 DeepSeek 正式结果与当前 Qwen smoke 结果**不是严格的“仅模型不同”对照**。历史结果保留不动，但必须标记为不同 prompt/运行版本下的结果，不得合并成受控模型比较。

## 严格模型对照的冻结协议

后续 DeepSeek 与两次 Qwen 对照必须固定并写入 run manifest：

- 同一个 prompt profile、逐字 prompt 模板和模板 SHA-256；
- 同一条样本顺序、Who&When 子集、0-based 回合定义和 gold 无效样本处理；
- 同一条轨迹序列化规则、候选 agent 生成规则和 system/user role 包装；
- 同一 temperature、top-p、seed（若 provider 支持）、JSON/text 模式和等价输出限制；
- 同一提示重试、响应解析与失败计分规则；
- 唯一允许变化的变量是模型/provider；provider 的必需协议差异单独记录。运行名、模型名、adapter 版本、代码摘要、prompt 摘要必须进入 manifest。

论文原文没有规定温度、top-p 或重复采样的统一跨模型值，因此若需要严格“仅模型变量不同”，应预先选定共同可实现的解码设置并声明这是受控复现设置，而非论文逐项原样配置。

## 当前实现与下一步

独立 `who_when_appendix_g_v1` profile、三种文本解析器和模板 hash 已实现并通过 fake-call 测试；旧 JSON profile 与历史 checkpoint 保留。旧 DeepSeek 正式 checkpoint 不含完整 prompt，不能回溯成 paper-faithful 结果。要达到“只改变模型变量”，需新建 comparison group：固定 Appendix G profile、样本顺序、step 索引、temperature=0、top-p=1、文本输出模式、输出限制和解析规则，然后重新运行 DeepSeek 一次、Qwen 两次。官方源码文件无法从当前网络读取，prompt 以用户提供 PDF Appendix G 转写，且与原文格式要点相符；需在论文报告说明来源。执行新 Qwen run 前仍需用户确认本地 CPU/RAM 负载；API key 只能由用户本人修改。
