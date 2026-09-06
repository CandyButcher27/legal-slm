# Few-shot prompts against the 1024-token window

`analysis/fewshot_window.py` · k=3 · shared_eval\code_probe.json · generated 2026-09-06T21:33:48


Does the context window explain the k=3 regression? No.


| task | n | k=0 tok | k=3 tok | over window | acc k=0 | acc k=3 | delta |
|---|---|---|---|---|---|---|---|
| chain_section:bns | 60 | 25 | 112 | 0 (0.0%) | 81.7 | 76.7 | -5.0 |
| cloze:bns | 38 | 143 | 808 | 8 (21.1%) | 50.0 | 50.0 | +0.0 |
| cloze:bnss | 60 | 125 | 756 | 10 (16.7%) | 51.7 | 50.0 | -1.7 |
| cloze:bsa | 28 | 128 | 733 | 5 (17.9%) | 46.4 | 50.0 | +3.6 |
| cloze:crpc | 60 | 141 | 776 | 7 (11.7%) | 40.0 | 36.7 | -3.3 |
| cloze:evid | 32 | 123 | 643 | 1 (3.1%) | 65.6 | 62.5 | -3.1 |
| cloze:ipc | 50 | 130 | 706 | 2 (4.0%) | 38.0 | 42.0 | +4.0 |
| code_id | 60 | 140 | 592 | 0 (0.0%) | 51.7 | 33.3 | -18.4 |
| illustration:bns | 48 | 72 | 316 | 0 (0.0%) | 29.2 | 35.4 | +6.2 |
| illustration:bsa | 60 | 65 | 298 | 0 (0.0%) | – | – | – |
| illustration:ipc | 55 | 73 | 313 | 0 (0.0%) | – | – | – |
| mapping:ipc_bns | 210 | 25 | 111 | 0 (0.0%) | – | – | – |
| punishment | 60 | 24 | 189 | 0 (0.0%) | – | – | – |

**33 of 821 prompts (4.0%) exceed the window.**

The two worst regressions truncate on NO items: `code_id` loses 18.4 points on a 592-token prompt and `chain_section:bns` 5.0 on a 112-token one. `cloze:bns`, the most-truncated task, does not move. The correlation runs backwards, so the cause lies in the model or the exemplar format, not the window.

