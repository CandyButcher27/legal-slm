# Few-shot prompts against the 1024-token window

`analysis/fewshot_window.py` · k=3 · shared_eval\code_probe.json · generated 2026-09-06T21:36:51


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


## Why only `code_id` collapses: the size of its answer space

| task | distinct golds | exemplar gold is an option |
|---|---|---|
| code_id | 5 | 137/180 (76.1%) |
| illustration:bns | 23 | 19/144 (13.2%) |
| illustration:bsa | 23 | 16/180 (8.9%) |
| cloze:ipc | 41 | 13/150 (8.7%) |
| illustration:ipc | 26 | 11/165 (6.7%) |
| cloze:bsa | 28 | 4/84 (4.8%) |
| punishment | 58 | 6/180 (3.3%) |
| cloze:evid | 32 | 3/96 (3.1%) |
| cloze:bns | 38 | 2/114 (1.8%) |
| chain_section:bns | 60 | 3/180 (1.7%) |
| cloze:bnss | 60 | 2/180 (1.1%) |
| cloze:crpc | 60 | 2/180 (1.1%) |
| mapping:ipc_bns | 179 | 5/630 (0.8%) |

Every other task answers with a section number unique to the item, so an exemplar's answer is almost never among the current item's options and the model cannot anchor on it. `code_id` answers from a closed set of five enactment names, so three exemplars hand the model three answers that are options for the item in front of it 76% of the time. Its golds are also skewed (IPC 19, CrPC 18, BNSS 12, Evidence 6, BNS 5), so a 3-shot sample is a noisy prior pointing at the wrong answer as often as the right one.

The task is also the one with the weakest content signal: BNSS is 7% novel against CrPC, BNS 13% against IPC and BSA 9% against the Evidence Act, so for most passages the old and new code read almost identically. A weak signal is what makes a prior able to override it.


## The window

The two worst regressions truncate on NO items: `code_id` loses 18.4 points on a 592-token prompt and `chain_section:bns` 5.0 on a 112-token one. `cloze:bns`, the most-truncated task, does not move. The correlation runs backwards, so the cause lies in the model or the exemplar format, not the window.

