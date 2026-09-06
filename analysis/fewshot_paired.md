# Few-shot, tested rather than eyeballed

`analysis/fewshot_paired.py` · ours:model_bf16.pt · items `e69a00f1663ffd7a` · 2026-09-06T22:59:12


Paired McNemar exact test on the items that changed. Concordant items carry no information about a change and are excluded.


| task | n | lost | gained | net | p |
|---|---|---|---|---|---|
| code_id | 60 | 20 | 9 | -11 | 0.061 |
| illustration:ipc | 55 | 10 | 4 | -6 | 0.180 |
| chain_section:bns | 60 | 5 | 2 | -3 | 0.453 |
| cloze:crpc | 60 | 2 | 0 | -2 | 0.500 |
| punishment | 60 | 11 | 9 | -2 | 0.824 |
| cloze:bnss | 60 | 3 | 2 | -1 | 1.000 |
| cloze:evid | 32 | 2 | 1 | -1 | 1.000 |
| cloze:bns | 38 | 1 | 1 | +0 | 1.000 |
| cloze:bsa | 28 | 2 | 3 | +1 | 1.000 |
| cloze:ipc | 50 | 8 | 10 | +2 | 0.815 |
| illustration:bns | 48 | 4 | 7 | +3 | 0.549 |
| illustration:bsa | 60 | 3 | 13 | +10 | 0.021 ** |
| mapping:ipc_bns | 210 | 9 | 19 | +10 | 0.087 |

Bonferroni threshold across 13 tasks: **0.0038**. Nothing clears it.

