# Results

Execution Accuracy (EX): generated SQL and gold SQL are both run in DuckDB; the returned rows must match.

**From the Kaggle runs** (copied from the adapter repo `techietech22/ducktalk-qwen3-4b-lora`, folder `results/`):

| File | What it is |
|---|---|
| `base_4b__summary.json`, `ft_4b_v2__summary.json` | base Qwen3-4B vs DuckTalk v2 (fp16) on the 3 test sets |
| `base_1.7b__summary.json`, `ft_1.7b_v1__summary.json` | the failed first attempt (Qwen3-1.7B) and its base |
| `gguf_q8_0__summary.json`, `gguf_q6_k__summary.json`, `gguf_q4_k_m__summary.json` | quantized models on the 38 hand-written questions |
| `gguf_bench.json` | `llama-bench` CPU speed (Q6_K, Q8_0; Q4_K_M speed in the README came from the notebook output) |
| `ft_4b_v2__train_log.json` | training and validation loss per step |

**From the laptop** (`scripts/compare_base_vs_ducktalk_local.py`, CPU only):

| File | What it is |
|---|---|
| `local_<model>__handwritten.jsonl` | one row per question: gold SQL, predicted SQL, validity, error, EX, tok/s |
| `local_before_after.json` | base vs DuckTalk summary and the questions where they differ |
