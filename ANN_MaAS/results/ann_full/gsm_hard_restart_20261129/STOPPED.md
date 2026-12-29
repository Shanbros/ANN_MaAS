# GSM8K-Hard ANN restart: stopped

Date: 2026-11-29. No further model calls are authorized by this batch's continuation gate.

Requested order: qwen3.8-flash, deepseek-v4.1-flash, qwen3.7-plus; each with Vanilla-fixed, ANN-no-backward, ANN-adapted. Per-attempt estimated cost ceiling: 15 CNY. Gate: test_completed must equal test_total (50); after a failed first attempt, diagnose/fix and retry once, then stop the batch if still incomplete.

| Model | Condition | Attempt | Completed | Correct | Requests | Estimated CNY |
|---|---|---:|---:|---:|---:|---:|
| qwen3.8-flash | Vanilla-fixed | 1 | 49/50 | 27/50 | 308 | 0.4000133 |
| qwen3.8-flash | Vanilla-fixed | 2 | 49/50 | 27/50 | 301 | 0.3987236 |

Attempt 1 failed at numeric_validation (invalid_numeric_answer), after one repair. Its final aggregate contained null and repair did not yield a numeric answer. The repair context was extended to include existing final-layer node outputs, without reference answers or task re-solving.

Attempt 2 failed on a different sample at execute_team (missing_node_text), after one repair. All 301 requests returned stop; there were no length/HTTP/transport failures. A successfully terminated request is not sufficient to meet the node-output schema.

Both attempts remain separate historical records. Combined estimated cost: 0.7987369 CNY. Attempt 2 is the single authorized retry; its 98% completion rate triggers batch stop. No ANN-no-backward, ANN-adapted, DeepSeek, or Qwen-plus condition in this restart batch was launched.
