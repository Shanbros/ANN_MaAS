# DeepSeek GSM-Hard restart stopped

Date: 2026-11-29. The batch is paused under the user-defined completion gate.

| Vanilla-fixed attempt | Completed | Correct | Requests | Estimated CNY |
|---|---:|---:|---:|---:|
| 1 | 49/50 | 27/50 | 301 | 0.573188 |
| 2 (single repair retry) | 48/50 | 28/50 | 302 | 0.575922 |

Attempt 1 had one numeric_validation/invalid_numeric_answer failure after a local repair. The numerical-format repair context was amended to include the previous explicit candidate answer, without gold labels or permission to re-solve the task.

Attempt 2 still had two numeric_validation/invalid_numeric_answer failures, each after one repair. All 302 requests ended normally with stop; none was truncated, rejected by HTTP, or interrupted by transport failure. A completed HTTP request does not imply a valid numerical answer.

The authorized single retry did not achieve 100% completion. No DeepSeek ANN-no-backward, DeepSeek ANN-adapted, or subsequent Qwen-plus condition was launched. No third attempt is started. The two attempts are retained separately; combined estimated cost is 1.149110 CNY. Per-attempt limit remains 15 CNY.
