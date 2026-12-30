> **Snapshot note:** this file is the text submitted with the hackathon PR. The app has since been rewritten (FastAPI, one-command start); for current run instructions see the top-level `README.md`. The Gradio version is the git tag `hackathon-submission`.

# DuckTalk - offline English / Roman-Urdu text-to-SQL

## What it does
A shop owner or distributor drops their sales CSVs into a local app and asks a question in English or Roman Urdu, for example
*"Karachi ke kis retailer ka recovery ratio 80% se kam hai?"*. DuckTalk (a fine-tuned Qwen3-4B) writes one DuckDB SQL query,
the app runs it on the local data and shows the table. The model only sees the table schema, never the rows, and nothing leaves the machine.

## Why we built it
Businesses keep sales, stock and credit (udhaar) data in CSV/Excel and cannot paste it into cloud chatbots. Base Qwen3-4B is weak on
Roman Urdu and on business metrics such as recovery ratio (43.3% on our unseen database), so we fine-tuned it on Pakistani retail
phrasing and schemas. The app also checks every answer by executing it, and feeds DuckDB errors back to the model for up to 2 fixes.

## Dataset
- **1,278 synthetic Pakistani retail pairs**: 3 generated databases (FMCG distribution, pharma supply, electronics dealers),
  24 question templates in English and Roman Urdu (894 / 384), 4-7 phrasings each, spelling variants (`mein/me/main`, `kitni/ktni`),
  lakh amounts. Gold SQL was executed in DuckDB; empty, all-NULL and tied answers were dropped. Generator: `scripts/01_data_train_eval_kaggle.py`.
- **1,200 general pairs** from [`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context) (Spider + WikiSQL), each validated in DuckDB (~85% passed).
- **Validation (148):** 2 held-out question types + 100 general pairs.
- **Tests, never trained on:** unseen textile-wholesale database (180), unseen question types (60), hand-written questions (38, 20 in Roman Urdu).
- No real customer or personal data. Synthetic data is our own; check the dataset card for the `sql-create-context` license.

## Training
Unsloth LoRA on `Qwen/Qwen3-4B` (thinking disabled): r=16, alpha=32, dropout 0, all attention + MLP projections; loss on SQL tokens only;
1 epoch, lr 1e-4 cosine, warm-up 10, batch 4 x grad-accum 4, fp16, max length 1536, 155 steps, early stopping on a held-out-type
validation set. Hardware: 1x Kaggle T4 16 GB, 26.5 min. Adapter: <https://huggingface.co/techietech22/ducktalk-qwen3-4b-lora>.
Then merged and quantized with llama.cpp (Q8_0 / Q6_K / Q4_K_M).
Not recorded: the exact `Qwen/Qwen3-4B` revision hash and the unsloth/transformers/peft versions of the Kaggle session.

## Run it locally (Windows, CPU only)
```powershell
# 1. llama.cpp release zip (bin-win-cpu-x64.zip) from github.com/ggml-org/llama.cpp/releases, unzipped to C:\llama
cd C:\llama
.\llama-server.exe -hf techietech22/ducktalk-qwen3-4b-GGUF:Q6_K --jinja -c 4096 --temp 0 --port 8080
# 2. second window, inside the repo folder
pip install gradio duckdb pandas
python demo\app_local.py
```
Runtime llama.cpp, Q6_K (3.3 GB), about 4 GB RAM, context 4096. System prompt: *"You are DuckTalk, an offline assistant that turns business
questions written in English or Roman Urdu into one DuckDB SQL query. Use only the tables and columns in the schema. Reply with the SQL query only, no explanation."*
After the first download, everything works with Wi-Fi off.

## Before and after
Execution Accuracy (EX): generated SQL and gold SQL are both run in DuckDB; rows must match (order-insensitive, numbers rounded to 2 decimals).

| Test set | n | Base Qwen3-4B | DuckTalk | Gain |
|---|---|---|---|---|
| Hand-written questions | 38 | 63.2 | **73.7** | +10.5 |
| Hand-written, Roman Urdu | 20 | 45.0 | **60.0** | +15.0 |
| Unseen database | 180 | 43.3 | **80.6** | +37.3 |
| Unseen question types | 60 | 25.0 | **30.0** | +5.0 |

SQL validity on the hand-written set: 97.4%. Quantized, hand-written EX: Q8_0 71.1, **Q6_K 73.7**, Q4_K_M 63.2.
CPU speed (llama-bench): Q6_K 6.1 tok/s generation / 18.6 tok/s prompt on 4 Kaggle CPU threads; **6.6 / 36.6 tok/s on our laptop** (Intel Core i7-10810U, 6 threads). Raw numbers are in `results/`.
On the laptop, DuckTalk Q6_K re-scored **73.7% EX (28/38)** with 94.7% valid SQL, identical to the Kaggle quantized run.

**Same prompt, base vs fine-tuned** (run on the laptop, both Q6_K GGUF, same schema prompt, greedy, one attempt). Question, hand-written and never in training, on the textile demo database:

> *"Chiffon Embroidered ki total kitne meter booking hui hai?"* ("how many meters of Chiffon Embroidered were booked in total?")

| Model | SQL | Rows correct? |
|---|---|---|
| Qwen3-4B base | `SELECT SUM(meters) FROM bookings WHERE fabric_id IN (SELECT fabric_id FROM fabrics WHERE fabric_name LIKE '%Chiffon%' AND fabric_type = 'Embroidered')` | No: it invents `fabric_type = 'Embroidered'` (the column holds Lawn, Cotton, Chiffon, ...), so the total is wrong |
| **DuckTalk** | `SELECT SUM(s.meters) AS total FROM bookings s JOIN fabrics p ON s.fabric_id = p.fabric_id WHERE p.fabric_name = 'Chiffon Embroidered'` | Yes, matches the hand-checked gold query |

This is one hand-picked win. The full 38-question laptop run (both models Q6_K, same prompt, one greedy attempt each):

| Laptop run, 38 hand-written questions | Base Qwen3-4B | DuckTalk |
|---|---|---|
| Execution accuracy | 60.5% (23/38) | **73.7% (28/38)** |
| Roman Urdu only (20) | 45.0% | **65.0%** |
| English only (18) | 77.8% | **83.3%** |
| Valid SQL | 89.5% | **94.7%** |

DuckTalk fixed 8 questions the base got wrong and broke 3 the base got right ("List fabrics that were never booked", "Karachi ke kitne retailers ne 2025 mein koi booking nahi ki?", "How many different fabrics have kids segment retailers booked?"). Per-question outputs: `results/local_*__handwritten.jsonl`, summary: `results/local_before_after.json`. Only 38 questions, so one question is 2.6 points.

**Limitations (honest):** only 30% EX on unseen question types (Roman Urdu 20.5%); the hand-written set has 38 questions, so one question is
2.6 points; Q4_K_M loses 4 questions to real reasoning slips; messy real data (`Karachi` vs `karachi`) can make correct SQL miss rows. Review SQL before acting on it.

## What we learned
Our first run (Qwen3-1.7B, 2 epochs, templated data only, validation drawn from the same templates) hit val loss 0.00005 and looked perfect,
but scored 6.7% on unseen question types and 0% on unseen Roman Urdu: it had memorized 26 sentence patterns. v2 fixed this with a validation set of
held-out question types, general SQL data, more phrasings and spelling noise, 1 epoch at a lower learning rate and a larger base model.
Still uncertain: how well it generalizes to real, messy business databases, since we tested on synthetic and hand-written data only.

## Team
Aun Raza ([aunraza19](https://github.com/aunraza19)) and Anas Muqeem ([techieworld2](https://github.com/techieworld2)). Code: <https://github.com/aunraza19/ducktalk>. Credits: Qwen team (Qwen3-4B), Unsloth, llama.cpp, DuckDB, Gradio, Hugging Face (`b-mc2/sql-create-context`, Spider, WikiSQL).
