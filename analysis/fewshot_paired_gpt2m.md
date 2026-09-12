# Few-shot, tested rather than eyeballed

`analysis/fewshot_paired.py` · openai-community/gpt2-medium · items `e69a00f1663ffd7a` · 2026-09-07T00:05:22


Paired McNemar exact test on the items that changed. Concordant items carry no information about a change and are excluded.


| task | n | lost | gained | net | p |
|---|---|---|---|---|---|
| code_id | 60 | 12 | 4 | -8 | 0.077 |
| cloze:crpc | 60 | 11 | 6 | -5 | 0.332 |
| cloze:bnss | 60 | 6 | 2 | -4 | 0.289 |
| cloze:evid | 32 | 6 | 3 | -3 | 0.508 |
| cloze:bsa | 28 | 4 | 2 | -2 | 0.688 |
| cloze:ipc | 50 | 12 | 10 | -2 | 0.832 |
| punishment | 60 | 7 | 5 | -2 | 0.774 |
| cloze:bns | 38 | 1 | 1 | +0 | 1.000 |
| chain_section:bns | 60 | 9 | 10 | +1 | 1.000 |
| illustration:bns | 48 | 5 | 6 | +1 | 1.000 |
| mapping:ipc_bns | 210 | 14 | 15 | +1 | 1.000 |
| illustration:ipc | 55 | 8 | 10 | +2 | 0.815 |
| illustration:bsa | 60 | 5 | 8 | +3 | 0.581 |

Bonferroni threshold across 13 tasks: **0.0038**. Nothing clears it.

