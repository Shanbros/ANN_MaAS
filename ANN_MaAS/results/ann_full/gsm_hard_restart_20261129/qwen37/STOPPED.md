# Qwen3.7-plus GSM-Hard ANN-adapted: stopped

Both authorized attempts aborted during adaptation; neither reached the test phase. Do not report a test accuracy or completion rate for these runs. No third attempt is authorized by the existing retry rule.

| Attempt | Requests | Successful responses | Transport errors | Adaptation records (including failed terminal record) | Test records | Estimated CNY |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 231 | 230 | 1 | 25 | 0 | 0.689376 |
| 2 | 361 | 360 | 1 | 38 | 0 | 1.085808 |

Attempt 1 failed on an aggregate request. Attempt 2 failed on a repair_json request for execute_team. Both final usage events have status transport_error, no HTTP status/business code, and usage_source reserved_unknown. The logs cannot distinguish timeout, connection failure, SDK failure, or another transport-path exception. Attempt 2's final latency was 727110.52 ms; this is an observation, not a confirmed timeout diagnosis.

Combined estimated cost: 1.775184 CNY, including conservative reservations for both failed requests. Neither run exceeded the 15 CNY per-attempt estimate cap. Preserve both attempts as aborted audit records, separate from completed tests. Batch stopped; no further inference requests started.

## Subsequently authorized third attempt

The user explicitly authorized diagnosis, correction, and one additional attempt. `adapted_attempt3_transport_recovery` enabled one request-level retry for timeout/connection failures, with separate usage reservations and budget checks. This attempt has now aborted during test; no fourth experiment attempt has been started.

- Requests: 696 total, 693 successful responses, 3 transport failures, all classified `connection` by SDK exception type. HTTP status and business error code were absent; the underlying network cause remains unknown.
- Request 350 failed; its retry (351) succeeded. Requests 695 and 696 were the failed original request and its failed retry, ending the experiment.
- Adaptation: 40/40 rows have status `ok`. Five update proposals were rejected with `ValueError` at `local_gradient`; none reached performance validation or was accepted.
- Partial test: 34 records persisted, comprising 33 `ok` records and one terminal error; 20 recorded correct answers. The other 16 of the planned 50 records were not evaluated. This is an aborted partial test, not a completed accuracy result.
- Estimated cost: 2.185912 CNY, including conservative reservations for failed requests. Combined estimated cost of all three adapted attempts: 3.961096 CNY.

The transport retry recovered one connection failure but did not prevent the later consecutive failures. No evidence establishes a specific DNS, proxy, TLS, server-disconnect, or timeout root cause.
