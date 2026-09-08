# Kit results

Generated 2026-09-08T21:31:24 · random baseline 25%

Models appear in the same table only when they answered the same items. Each heading names that item set.


## shared_eval · `e69a00f1663ffd7a`


**k = 0** — ours/final.pt (821 items), pythia-410m (821 items), SmolLM2-360M (821 items), Qwen2.5-0.5B (821 items), gpt2 (821 items), gpt2-medium (821 items)

| task | ours/final.pt | pythia-410m | SmolLM2-360M | Qwen2.5-0.5B | gpt2 | gpt2-medium | margin |
|---|---|---|---|---|---|---|---|
| chain_section:bns | 81.7% | 26.7% | 30.0% | 33.3% | 38.3% | 26.7% | +43.3 |
| cloze:bns | 50.0% | 31.6% | 42.1% | 36.8% | 34.2% | 36.8% | +7.9 |
| cloze:bnss | 51.7% | 51.7% | 55.0% | 55.0% | 43.3% | 46.7% | -3.3 |
| cloze:bsa | 46.4% | 35.7% | 39.3% | 39.3% | 39.3% | 42.9% | +3.6 |
| cloze:crpc | 40.0% | 38.3% | 38.3% | 35.0% | 33.3% | 40.0% | +0.0 |
| cloze:evid | 65.6% | 28.1% | 50.0% | 43.8% | 31.2% | 40.6% | +15.6 |
| cloze:ipc | 38.0% | 22.0% | 38.0% | 40.0% | 22.0% | 28.0% | -2.0 |
| code_id | 51.7% | 51.7% | 50.0% | 58.3% | 48.3% | 43.3% | -6.7 |
| illustration:bns | 29.2% | 50.0% | 27.1% | 41.7% | 27.1% | 33.3% | -20.8 |
| illustration:bsa | 31.7% | 48.3% | 45.0% | 45.0% | 35.0% | 40.0% | -16.7 |
| illustration:ipc | 65.5% | 36.4% | 47.3% | 56.4% | 36.4% | 49.1% | +9.1 |
| mapping:ipc_bns | 70.0% | 24.3% | 33.3% | 30.0% | 27.6% | 22.4% | +36.7 |
| punishment | 28.3% | 26.7% | 28.3% | 30.0% | 30.0% | 31.7% | -3.3 |

**k = 3** — ours/final.pt (821 items), gpt2-medium (821 items)

| task | ours/final.pt | gpt2-medium | margin |
|---|---|---|---|
| chain_section:bns | 76.7% | 28.3% | +48.3 |
| cloze:bns | 50.0% | 36.8% | +13.2 |
| cloze:bnss | 50.0% | 40.0% | +10.0 |
| cloze:bsa | 50.0% | 35.7% | +14.3 |
| cloze:crpc | 36.7% | 31.7% | +5.0 |
| cloze:evid | 62.5% | 31.2% | +31.2 |
| cloze:ipc | 42.0% | 24.0% | +18.0 |
| code_id | 33.3% | 30.0% | +3.3 |
| illustration:bns | 35.4% | 35.4% | +0.0 |
| illustration:bsa | 48.3% | 45.0% | +3.3 |
| illustration:ipc | 54.5% | 52.7% | +1.8 |
| mapping:ipc_bns | 74.8% | 22.9% | +51.9 |
| punishment | 25.0% | 28.3% | -3.3 |

## Not yet run

- `ours/predecay.pt`
- `Equall/Saul-7B-Base`
- `AdaptLLM/law-LLM`
- `Tizzzzy/LawLLM`
- `Pravincoder/pythia-legal-llm-v4`
- `mistralai/Mistral-7B-v0.1`
- `Qwen/Qwen2.5-7B`
- `ours/sft.pt`
