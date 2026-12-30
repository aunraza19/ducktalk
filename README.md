# 🦆 DuckTalk — Offline English / Roman-Urdu Text-to-SQL with Qwen3-4B

**Ask your sales data questions in the language you actually speak — without uploading it anywhere.**

> *"Karachi ke kis retailer ka recovery ratio 80% se kam hai?"*
> → DuckTalk writes the DuckDB SQL, runs it on your local CSVs, and shows the answer. On a laptop, Wi-Fi off.

| | Link |
|---|---|
| 🎥 Demo video (LinkedIn) | <https://lnkd.in/p/dw_E_xK2> |
| 💻 Code | <https://github.com/aunraza19/ducktalk> |
| 🤗 LoRA adapter | <https://huggingface.co/techietech22/ducktalk-qwen3-4b-lora> |
| 🤗 GGUF (Q6_K / Q8_0 / Q4_K_M) | <https://huggingface.co/techietech22/ducktalk-qwen3-4b-GGUF> |

Built by Aun Raza ([@aunraza19](https://github.com/aunraza19)) and Anas Muqeem ([@techieworld2](https://github.com/techieworld2))
for the **Qwen Local Hackathon (Qwen Pakistan), 23–28 Nov 2026**.

### Quick start (Windows)

1. Download llama.cpp's CPU build (`llama-*-bin-win-cpu-x64.zip`) from <https://github.com/ggml-org/llama.cpp/releases> and unzip it to `C:\llama`.
2. Double-click **`run.bat`** (or run `python run.py`). The first run creates a Python environment, downloads the 3.3 GB model
   once, starts everything and opens <http://127.0.0.1:8000>. After that it works with Wi-Fi off.
3. Click **Load demo data** (or upload your own `.csv` files) and ask a question.

Details, other platforms and troubleshooting: [docs/user-manual.md](docs/user-manual.md).

### Repo layout

```
README.md                 this file: problem, results, method
run.py, run.bat           one-command start (finds llama-server, downloads the model once, opens the browser)
requirements*.txt         runtime and development dependencies
ducktalk/                 the application (Python package)
  app.py                    FastAPI routes + static frontend
  orchestrator.py           one question end to end: prompt, model, guard, execute, self-correct
  llm_client.py             streaming client for llama.cpp's llama-server
  sql_guard.py              only one read-only SELECT may run (checked by DuckDB's parser)
  executor.py               the user's CSVs in a read-only, locked-down DuckDB
  query_worker.py           runs one query in a child process so a runaway query can be killed
  schema_builder.py         CREATE TABLE text for the model, date cleanup
  prompts.py, config.py     prompt text and settings
  gold.py                   hand-written gold questions and execution-accuracy scoring
  static/                   index.html, style.css, app.js (no libraries, no CDN)
tests/                    174 automated tests (pytest; 1 needs a live model)
docs/                     requirements, architecture, design decisions, test report, risks, user manual
demo_data/                5 textile-wholesale CSVs for the demo
scripts/                  Kaggle: 01 data + train + evaluate, 02 quantize, 03 upload, app_kaggle_gpu.py
                          local: compare_base_vs_ducktalk_local.py (laptop before/after)
results/                  evaluation summaries (JSON) and the local before/after run
submission/               files copied into the Qwen Local Hackathon showcase PR (snapshot, see tag below)
```

The hackathon version of this project (Gradio app) is preserved as the git tag `hackathon-submission`.

---

## 1. The problem

Pakistani distributors, retailers and shops keep their sales, inventory and *udhaar* (credit) records in Excel/CSV or small
databases. Getting answers ("who owes us the most?", "which city's recovery is below 80%?") needs either SQL skills or pasting
private business data into a cloud chatbot — which many owners won't or can't do.

DuckTalk is a small Qwen model fine-tuned to turn **English and Roman-Urdu** business questions into **DuckDB SQL**, running
**entirely on the user's machine**:

- The model only sees the **table schema** (column names, types, a few category values), never the data rows.
- **Two safety layers.** (1) DuckDB's own parser must classify the generated SQL as exactly one `SELECT`; anything else (`DELETE`,
  `COPY`, stacked statements...) is refused. (2) The data lives in a **read-only DuckDB** with file and network access switched
  off and the configuration locked, so even a bypassed guard could not change data or read other files.
- Every answer is **execution-verified**: the SQL is run, and if DuckDB rejects it, the error is fed back to the model to fix it.

## 2. Results (before → after)

**Metric: Execution Accuracy (EX).** The generated SQL and the hand-checked gold SQL are both executed in DuckDB;
a question counts as correct only if the returned rows match (order-insensitive, numbers rounded to 2 decimals).

| Test set | n | Qwen3-4B base | **DuckTalk (fp16)** | Gain |
|---|---|---|---|---|
| Hand-written questions (unseen DB, free-form) | 38 | 63.2 | **73.7** | +10.5 |
| ↳ Roman-Urdu only | 20 | 45.0 | **60.0** | **+15.0** |
| Unseen database (textile wholesale schema) | 180 | 43.3 | **80.6** | **+37.3** |
| Unseen question types (never in training) | 60 | 25.0 | **30.0** | +5.0 |
| ↳ Roman-Urdu only | 39 | 12.8 | **20.5** | +7.7 |

SQL validity (query runs without error) on the hand-written set: **97.4 %**.

### Quantization (llama.cpp GGUF, CPU only)

| Version | Size | Hand-written EX | Prompt tok/s | Generation tok/s |
|---|---|---|---|---|
| fp16 (T4 GPU, Transformers) | 8.05 GB | 73.7 | — | ~19–23 (GPU) |
| Q8_0 | 4.28 GB | 71.1 | 12.7 | 4.9 |
| **Q6_K ← recommended** | **3.31 GB** | **73.7** | **18.6** | **6.1** |
| Q4_K_M | 2.50 GB | 63.2 | 24.9 | 7.0 |

CPU numbers: `llama-bench -p 512 -n 64`, **4 CPU threads, no GPU** (Kaggle CPU). Laptop numbers: see §6.

**Laptop re-check** (`scripts/compare_base_vs_ducktalk_local.py`; Q6_K GGUF for both models, i7-10810U, CPU only; same 38 hand-written
questions, one greedy attempt, no self-correction):

| | Base Qwen3-4B | DuckTalk |
|---|---|---|
| Execution accuracy | 60.5 % (23/38) | **73.7 % (28/38)** |
| Roman Urdu only (20) | 45.0 % | **65.0 %** |
| English only (18) | 77.8 % | **83.3 %** |
| Valid SQL | 89.5 % | **94.7 %** |

DuckTalk fixed 8 questions and broke 3. Its 73.7 % equals the Kaggle Q6_K run. The Roman-Urdu subset is 65 % here vs 60 % on Kaggle (one
question; we did not isolate the cause, the prompt's schema text differs slightly from the Kaggle eval). Per-question outputs are in `results/local_*__handwritten.jsonl`.

**Reading the table honestly**
- **Q6_K keeps full-precision accuracy at 41 % of the size**, so it is the release we recommend.
- Q8_0 scoring one question lower than Q6_K is noise (1 of 38), not a real effect.
- **Q4_K_M loses 4 questions.** We inspected every changed answer: the outputs are clean SQL (no prompt/template problem), but
  with real reasoning slips — filtering `province = 'Lahore'` instead of the district, `UNION` of two sums instead of `OR`,
  multiplying a percentage by 100 twice. Q4 is published as the "smallest" option with that caveat.
- The hand-written set has 38 questions, so one question ≈ 2.6 points. Treat small differences with care.

## 3. Data

All training data is **synthetic or openly licensed**; no real customer or personal data is used anywhere.

| Part | Rows | What it is |
|---|---|---|
| Synthetic Pakistani retail (train) | 1,278 | 3 generated business databases — **FMCG distribution, pharma supply, electronics dealers** — each with cities/regions, parties, products, sales and payments (JazzCash, Easypaisa, cash, cheque, bank transfer). Questions from 24 templates in English and Roman Urdu (894 Roman-Urdu / 384 English), 4–7 phrasings per template, Roman-Urdu spelling variants (`mein/me/main`, `kitni/ktni`, `kaun/kon`, `batao/btao`…), lakh amounts, casual prefixes ("bhai", "yaar", "plz"). Gold SQL is generated and **executed** in DuckDB; empty, all-NULL and tied top-N answers are dropped. |
| General text-to-SQL (train) | 1,200 | From [`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context) (Spider + WikiSQL questions with `CREATE TABLE` context), about two-thirds Spider-style. Each pair is **validated in DuckDB** (tables created, query must parse and bind); ~85 % pass. |
| Validation | 148 | 48 questions from 2 **held-out question types** + 100 general pairs. Because these are *not* the training templates, val loss can detect overfitting. |
| Test — unseen database | 180 | All 30 templates on a 4th database (**textile wholesale**) never used in training, with different table/column names. |
| Test — unseen question types | 60 | 4 templates (e.g. "who made no payment in month X", province-wise recovery %) never used in training or validation. |
| Test — hand-written | 38 | Written by hand on the textile DB, not template-shaped, each gold query checked to run and return a non-empty, tie-free answer. |

Each prompt contains the `CREATE TABLE` schema (with `-- one of: ...` hints for short category columns), an optional
business glossary (e.g. *udhaar* = sales − payments; *wasooli* % = payments / sales), and the question.

The data generator is fully reproducible (fixed seeds): `scripts/01_data_train_eval_kaggle.py`.
The 5 textile CSVs used in the demo are in `demo_data/`.

## 4. Method

| | |
|---|---|
| Base model | [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) (Apache-2.0), thinking mode disabled |
| Method | LoRA via [Unsloth](https://github.com/unslothai/unsloth): r = 16, α = 32, dropout 0, on all attention + MLP projections (`q,k,v,o,gate,up,down`) |
| Loss | Only on the SQL answer tokens (prompt tokens masked); prompts built with the exact chat template used at inference |
| Training | 1 epoch, lr 1e-4 cosine, warm-up 10, batch 4 × grad-accum 4 = 16, fp16, max length 1536, 155 steps |
| Model selection | Eval every 20 steps on the held-out-type val set; early stopping (patience 3); best checkpoint kept (it was the last one) |
| Quantization | LoRA merged into fp16 weights on CPU → `convert_hf_to_gguf.py` → `llama-quantize` (Q8_0, Q6_K, Q4_K_M) |
| Inference | llama.cpp `llama-server` (OpenAI-compatible API, prompt caching) + FastAPI web app (plain HTML/JS) + read-only DuckDB |

**Training curve** (val = unseen question types + general SQL):

| Step | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 155 |
|---|---|---|---|---|---|---|---|---|
| Train loss | 0.337 | 0.087 | 0.048 | 0.038 | 0.045 | 0.032 | 0.035 | 0.030 |
| Val loss | 0.236 | 0.161 | 0.141 | 0.129 | 0.118 | 0.113 | 0.113 | 0.113 |

### What we learned from a failed first attempt (v1)

Our first run (Qwen3-1.7B, 2 epochs, only templated data, val drawn from the *same* templates) reached a val loss of 0.00005
— and looked perfect. It wasn't. It scored **83.9 %** on the unseen database but **6.7 %** on unseen question types
(Roman Urdu: **0 %**) and got 0 of 3 hand-written English questions right. It had memorized 26 sentence patterns.
(An accidental cell re-run also stacked a second training pass on the already-trained adapter.)

v2 fixed this with: a val set that can detect overfitting, general SQL data, 3–4× more phrasings and spelling noise,
1 epoch at a lower learning rate, a larger base model, and a fresh-model guard in the training script.

| | v1 (1.7B) | v2 (4B) |
|---|---|---|
| Hand-written | 44.7 | **73.7** |
| Unseen database | **83.9** | 80.6 |
| Unseen question types | 6.7 | **30.0** |

## 5. Hardware

| Step | Hardware | Time |
|---|---|---|
| Data generation | Kaggle CPU | ~2 min |
| Fine-tuning | Kaggle, 1 × NVIDIA T4 16 GB (free tier) | 26.5 min |
| Baseline evaluation | Kaggle, 2nd T4 (in parallel) | — |
| GGUF conversion + quantization + CPU benchmark | Kaggle CPU (4 threads) | ~30 min |
| Demo | Windows 11 laptop, Intel Core i7-10810U (6 cores), 32 GB RAM, CPU only | — |

## 6. Run it on your laptop (Windows, CPU only)

See the quick start at the top, or [docs/user-manual.md](docs/user-manual.md). By hand:

```powershell
git clone https://github.com/aunraza19/ducktalk
cd ducktalk
python -m venv .venv ; .\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python run.py
```

`run.py` looks for `llama-server` (`DUCKTALK_LLAMA_SERVER`, PATH, `C:\llama\bin`), downloads `ducktalk-qwen3-4b-Q6_K.gguf` to
`~/.ducktalk/models` if it is missing, starts the model server on port 8080 and the web app on port 8000, and opens the browser.
Python 3.10–3.13. Q6_K needs about 4 GB of RAM. After the first download **everything works with Wi-Fi off**.

The first question on a new set of tables is slower because the model reads the schema once (then it is cached); the app does
this warm-up automatically right after loading data.

Laptop speed (Intel Core i7-10810U, 6 threads, CPU only, Q6_K): **6.6 tok/s generation, 36.6 tok/s prompt processing**
(`llama-bench -p 512 -n 64`, llama.cpp b12835). A typical answer takes 5–25 seconds. Measure your own machine with
`.\llama-bench.exe -m .\ducktalk-qwen3-4b-Q6_K.gguf -p 512 -n 64`.

## 7. Reproduce everything

The three numbered scripts are single Kaggle notebook cells (GPU: T4 × 2, Internet ON; training uses one T4, the baseline
evaluation runs on the other). Run each after **Run → Restart**.

| Script | Does |
|---|---|
| `scripts/01_data_train_eval_kaggle.py` | builds the 4 databases + all splits, starts baselines on GPU 1, fine-tunes Qwen3-4B on GPU 0, evaluates, prints the comparison |
| `scripts/ducktalk_eval.py` | the evaluator (EX, validity, per-language) — also written automatically by script 01 |
| `scripts/02_quantize_gguf_kaggle.py` | merge → GGUF → Q4/Q6/Q8 → `llama-bench` → EX of each quantized model |
| `scripts/03_upload_huggingface_kaggle.py` | publishes the adapter and GGUF files with model cards |
| `scripts/app_kaggle_gpu.py` | the original Gradio GPU demo for Kaggle (public link via Cloudflare tunnel); not used by the local app |
| `scripts/compare_base_vs_ducktalk_local.py` | re-runs the 38 hand-written questions on a laptop against base Qwen3-4B and DuckTalk (GGUF, llama.cpp) |

`results/` holds the evaluation summaries (`*_summary.json`), the training log and the CPU benchmark from the Kaggle runs, plus the
laptop before/after run (`local_*`). The per-question Kaggle prediction files were not kept; the laptop run reproduces them for the
hand-written set.

## 8. Limitations

- Trained on synthetic retail schemas: strongest on sales / payments / customers / products tables; weaker on very different
  domains and on question types far from training (30 % EX on unseen types).
- Hand-written test set is small (38); numbers are indicative, not precise.
- Real-world data is messy (`Karachi` vs `karachi`, blank payment methods); the SQL can be correct and still miss rows.
- The model was trained on multi-table schemas; single wide tables work, but joins across files need matching `*_id` columns.
- Always review the generated SQL before making business decisions.

## 9. Licenses & credits

- Base model: Qwen3-4B, Apache-2.0 (Qwen team).
- General SQL data: [`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context) — see its dataset card for license; built from Spider and WikiSQL.
- Synthetic data, code and demo data in this repo: ours.
- Tools: Unsloth, Hugging Face Transformers/PEFT, llama.cpp, DuckDB, FastAPI.
