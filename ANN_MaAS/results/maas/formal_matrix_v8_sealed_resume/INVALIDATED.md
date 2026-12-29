# Formal matrix v8 single-model stage invalidated

The user directed that the previously started partial experiment be considered invalid. Preserve all original artifacts unchanged for audit; do not resume or combine these outputs with the new v2-heldout protocol.

Observed before invalidation:

- Conditions attempted: `single_model` for `qwen3.7-plus` and `qwen3.8-flash`.
- Each wrote 40 adaptation and 20 validation rows as frozen summaries.
- Usage ledger: 160 successful requests, estimated cost 0.0368989 CNY.
- Held-out stage was not started; no held-out targets from v2 were loaded.
- Failure reason for invalidation: the user explicitly marked the already-started partial experiment void before resuming; subsequent protocol now uses a new held-out manifest and seven-condition design.

No further requests are authorized from this output directory. Use a new matrix output for the future run.
