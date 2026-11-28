# =====================================================================
# DuckTalk — UPLOAD TO HUGGING FACE (new cell)
# Before running: huggingface.co → Settings → Access Tokens → New token (type: Write)
#                 Kaggle notebook → Add-ons → Secrets → add it with the name  HF_TOKEN  → tick "attached"
# Creates two public repos:  <you>/ducktalk-qwen3-4b-lora   and   <you>/ducktalk-qwen3-4b-GGUF
# =====================================================================
import os, json, glob, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub"], check=False)
from huggingface_hub import HfApi
from kaggle_secrets import UserSecretsClient

OUT = "/kaggle/working/ducktalk"
token = UserSecretsClient().get_secret("HF_TOKEN")
api = HfApi(token=token)
user = api.whoami()["name"]
LORA_REPO, GGUF_REPO = f"{user}/ducktalk-qwen3-4b-lora", f"{user}/ducktalk-qwen3-4b-GGUF"
GITHUB = "https://github.com/aunraza19/ducktalk"

RESULTS = """| Model | Hand-written (38) | Hand-written, Roman Urdu | Unseen database | Unseen question types |
|---|---|---|---|---|
| Qwen3-4B (base, fp16) | 63.2 | 45.0 | 43.3 | 25.0 |
| **DuckTalk v2 (fp16)** | **73.7** | **60.0** | **80.6** | **30.0** |

Execution accuracy (EX, %): the generated SQL and the gold SQL are both run in DuckDB and the returned rows must match.

| Quantized GGUF | Size | Hand-written EX | CPU prompt tok/s | CPU generation tok/s |
|---|---|---|---|---|
| Q8_0 | 4.28 GB | 71.1 | 12.7 | 4.9 |
| **Q6_K (recommended)** | **3.31 GB** | **73.7** | **18.6** | **6.1** |
| Q4_K_M | 2.50 GB | 63.2 | 24.9 | 7.0 |

CPU numbers: llama.cpp `llama-bench`, 4 CPU threads, no GPU (Kaggle CPU). The Q8_0 vs Q6_K difference is one question out of 38 (noise)."""

COMMON = f"""DuckTalk turns business questions in **English or Roman Urdu** into **DuckDB SQL**, so a shop or distributor can query
their own CSV sales data **fully offline**: the model only sees the table schema, never the rows.

Example: *"Karachi ke kis retailer ka recovery ratio 80% se kam hai?"* → SQL with recovery-ratio CTEs, executed locally.

- **Base model:** [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) (Apache-2.0)
- **Method:** LoRA (r=16, alpha=32, all attention + MLP projections), 1 epoch, lr 1e-4, Unsloth, loss on SQL tokens only, thinking disabled
- **Data:** ~1.3k synthetic Pakistani retail/distribution questions (FMCG, pharma, electronics schemas; English + Roman Urdu, spelling variants)
  + 1.2k DuckDB-validated pairs from `b-mc2/sql-create-context` (Spider/WikiSQL). Test DB (textile wholesale) and 4 question types are never seen in training.
- **Hardware:** Kaggle, 1× Tesla T4 (16 GB) for training; CPU only for the GGUF benchmarks
- **Code, data generator and demo:** {GITHUB}

## Results
{RESULTS}

## Prompt format
System: `{json.load(open(f"{OUT}/data/meta.json"))["system"]}`

User:
```
### Schema
CREATE TABLE ... ;
### Glossary        (optional)
- outstanding balance (udhaar) = ...
### Question
<question in English or Roman Urdu>
```
Use Qwen3's chat template with **thinking disabled** (`enable_thinking=False`). Reply = one SQL query.

## Limitations
Trained on synthetic retail schemas; best on sales / payments / customers / products style tables. Weaker on question types far
from training (30% EX on unseen question types). Always review SQL before acting on results.
"""

LORA_CARD = f"""---
base_model: Qwen/Qwen3-4B
library_name: peft
license: apache-2.0
language: [en, ur]
tags: [text-to-sql, duckdb, lora, unsloth, roman-urdu, qwen3]
---
# DuckTalk — Qwen3-4B LoRA for offline English / Roman-Urdu Text-to-SQL (DuckDB)

{COMMON}
## Use
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
tok = AutoTokenizer.from_pretrained("{LORA_REPO}")
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", dtype="auto", device_map="auto"), "{LORA_REPO}")
```
Quantized GGUF versions for laptops: [{GGUF_REPO}](https://huggingface.co/{GGUF_REPO})
"""

GGUF_CARD = f"""---
base_model: Qwen/Qwen3-4B
license: apache-2.0
language: [en, ur]
tags: [text-to-sql, duckdb, gguf, llama.cpp, roman-urdu, qwen3]
---
# DuckTalk — GGUF (Q6_K / Q8_0 / Q4_K_M) for offline English / Roman-Urdu Text-to-SQL

Merged LoRA ([{LORA_REPO}](https://huggingface.co/{LORA_REPO})) → GGUF with llama.cpp. **Q6_K is recommended**: same accuracy as fp16 at 3.3 GB.

{COMMON}
## Run locally
```bash
# llama.cpp
llama-server -hf {GGUF_REPO}:Q6_K --jinja -c 4096 --temp 0
# then POST /v1/chat/completions with  "chat_template_kwargs": {{"enable_thinking": false}}

# Ollama
ollama run hf.co/{GGUF_REPO}:Q6_K
```
"""

# ---- adapter repo ----
api.create_repo(LORA_REPO, repo_type="model", exist_ok=True)
open(f"{OUT}/lora_ft_4b_v2/README.md", "w", encoding="utf-8").write(LORA_CARD)
api.upload_folder(repo_id=LORA_REPO, folder_path=f"{OUT}/lora_ft_4b_v2", commit_message="DuckTalk v2 LoRA adapter")
for f in glob.glob(f"{OUT}/results/*__summary.json") + [f"{OUT}/results/gguf_bench.json", f"{OUT}/results/ft_4b_v2__train_log.json"]:
    if os.path.exists(f):
        api.upload_file(path_or_fileobj=f, path_in_repo=f"results/{os.path.basename(f)}", repo_id=LORA_REPO)
print("✅ adapter:", f"https://huggingface.co/{LORA_REPO}")

# ---- GGUF repo ----
api.create_repo(GGUF_REPO, repo_type="model", exist_ok=True)
api.upload_file(path_or_fileobj=GGUF_CARD.encode("utf-8"), path_in_repo="README.md", repo_id=GGUF_REPO)
for f in sorted(glob.glob(f"{OUT}/gguf/*.gguf"), key=lambda p: "Q6_K" not in p):   # Q6_K first
    print("uploading", os.path.basename(f), f"({os.path.getsize(f) / 1e9:.2f} GB)...", flush=True)
    api.upload_file(path_or_fileobj=f, path_in_repo=os.path.basename(f), repo_id=GGUF_REPO)
print("✅ GGUF:", f"https://huggingface.co/{GGUF_REPO}")
