# User manual

## What you need

- Windows 10/11, 16 GB RAM recommended (the model uses about 4 GB), about 4 GB of free disk space
- Python 3.10 or newer (python.org)
- **llama.cpp**: from <https://github.com/ggml-org/llama.cpp/releases> download the CPU build for Windows (`llama-…-bin-win-cpu-x64.zip`) and unzip it so that `llama-server.exe` is in `C:\llama\bin`. (If it is somewhere else, set the environment variable `DUCKTALK_LLAMA_SERVER` to the full path.)
- Internet for the first run only (downloads the 3.3 GB model from Hugging Face, once)

## Start

Double-click **`run.bat`** (in PowerShell type `.\run.bat`, with the `.\`). On the first run it creates a private Python environment, installs the packages, downloads the model, starts the model server, starts the app and opens <http://127.0.0.1:8000>. If the model file is already in `C:\llama\models` it is used and nothing is downloaded. Later runs skip the downloads and work with Wi-Fi off. Loading the model takes about 10–30 seconds; the badge in the top corner turns green when it is ready.

Stop with **Ctrl+C** in the black window (or close it).

Other systems: `python -m venv .venv`, `pip install -r requirements.txt`, `python run.py`.

## Use

1. **Load data.** Click *Load demo data* (5 textile-wholesale tables), or *Upload CSV* / drag files onto the drop zone. Only `.csv` files up to 50 MB, at most 12 tables. The first row must be the column names.
2. **Check your tables.** Each table shows its row count. Click one to see its columns and first rows. The × removes it.
3. **Ask.** Type a question in English or Roman Urdu and press Enter, or click an example. Examples:
   - `Karachi ke kis retailer ka recovery ratio 80% se kam hai?`
   - `JazzCash se total kitni wasooli hui?`
   - `Which segment has the highest total booking amount?`
4. **Read the answer.** The SQL appears while the model writes it (first words in about 2 seconds; a full answer takes 6–40 seconds on a laptop CPU). Then the result table appears. *Download CSV* saves it.
5. **Always read the SQL.** The model is right in about 3 of 4 questions on the test set, and much less on unusual question types. If the SQL does not match what you asked, rephrase.
6. **Advanced → Glossary** (optional): explain your business terms in plain text, e.g. `recovery ratio = amount paid / amount billed`. The model will use it. For the demo data a glossary is filled in for you.

If a query fails, DuckTalk shows "retrying" and sends the error back to the model, up to 3 attempts in total. The status line shows how many attempts were needed.

## What DuckTalk will not do

- It only reads. Any question that leads to changing data (delete, update, insert, drop…) is refused.
- Only one query per question; only `SELECT`.
- It cannot read files on your computer or use the internet from SQL.
- A query that runs longer than 15 seconds is stopped. At most 1000 rows are shown.

## Your data and privacy

Your files are copied into a private temporary folder and deleted when the app closes normally. The model runs on your own machine. It receives the table and column names, the data types and a few example values of category columns (for example the list of payment methods), but not your rows. After the one-time model download nothing needs the internet.

## Settings (environment variables, all optional)

| Variable | Default | Meaning |
|----------|---------|---------|
| `DUCKTALK_PORT` | 8000 | web app port |
| `DUCKTALK_LLAMA_PORT` | 8080 | model server port |
| `DUCKTALK_LLAMA_SERVER` | (searched) | full path to `llama-server.exe` |
| `DUCKTALK_MODEL_DIR` | `~/.ducktalk/models` | where the model file is stored |
| `DUCKTALK_MAX_UPLOAD_MB` | 50 | largest CSV |
| `DUCKTALK_QUERY_TIMEOUT` | 15 | seconds before a query is stopped |
| `DUCKTALK_MAX_RESULT_ROWS` | 1000 | rows kept per answer |
| `DUCKTALK_DUCKDB_MEMORY` | 2GB | memory a query may use |

## Troubleshooting

| Problem | What to do |
|---------|------------|
| "llama-server not found" | Install llama.cpp as above, or set `DUCKTALK_LLAMA_SERVER` |
| It downloads a model I already have | Put `ducktalk-qwen3-4b-Q6_K.gguf` (exactly 3,306,261,440 bytes) in `C:\llama\models`, or set `DUCKTALK_MODEL_DIR` to its folder. A file with a different size is ignored |
| Download stops | Run again; it resumes where it stopped |
| Badge stays red ("model offline") | Wait 30 s after start. If it stays red, see the black window for the model server's error; a port conflict can be fixed with `DUCKTALK_LLAMA_PORT` |
| Page does not open | Go to <http://127.0.0.1:8000> yourself; if the port is taken, set `DUCKTALK_PORT` |
| "Could not read 'x.csv'" | The file is not valid CSV, or has no data rows. Save it again as plain CSV (UTF-8) |
| "The query took longer than 15 seconds" | Ask a narrower question |
| Answers are slow | Normal on CPU (about 6 tokens/s). Close other heavy programs |

## For developers

```
python -m venv .venv && .venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest -q            # about 90 s; add  -m live  with a running model for the end-to-end test
```

Architecture, decisions, risks and the test report are in this folder.
