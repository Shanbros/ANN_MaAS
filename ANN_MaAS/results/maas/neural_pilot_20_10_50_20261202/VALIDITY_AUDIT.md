# Neural pilot validity audit

This run ended and revealed its held-out results, but did not successfully train either controller or complete Tuner validation. Do not report it as a successful Learned-pi + Tuner experiment or a paper reproduction rate.

| Executor | Successful training batches / 5 | Held-out valid / 50 | Observed correct / 50 | Full-denominator pipeline score |
|---|---:|---:|---:|---:|
| qwen3.7-plus | 0 | 0 | 0 | 0% |
| qwen3.8-flash | 0 | 17 | 17 | 34% |

All ten training batches failed before an optimizer step: Plus errors were 3 JSONDecodeError, 1 KeyError and 1 ValueError; Flash errors were 4 KeyError and 1 ValueError. Both post-training Tuner attempts failed with JSONDecodeError; no Judge usage journal was created.

Held-out Plus failures: 28 JSONDecodeError, 20 KeyError, 2 ValueError. Held-out Flash failures: 6 JSONDecodeError, 23 KeyError, 4 ValueError. These exception classes alone do not establish a specific missing key or malformed response pattern, because raw provider responses were not retained.

All 112 recorded requests returned provider status ok and finish_reason stop. Estimated cost: 0.3530981 CNY, comprising Plus executor 0.204722, Flash executor 0.0772961 and Tuner 0.07108. No transport or length failures were observed.

The held-out is now revealed and must not be reused as an untouched final test. Preserve original files. Any parser/schema repair should be validated on synthetic/development inputs first, not selected using this revealed held-out.
