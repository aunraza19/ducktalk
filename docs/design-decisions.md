# Design decisions

Each entry: the choice, the alternative, why, and what it costs.

## 1. Fine-tuned 4B model run locally, not a cloud API
- **Why:** the data is a business's own sales/customer files; sending rows to a third party is the problem this tool avoids. A 4B model fits on a laptop.
- **Cost:** accuracy. On 38 hand-written questions the fine-tuned model reaches 73.7 % execution accuracy (EX); on question *types* it has not seen it reaches only 30 %. The UI therefore always shows the SQL.

## 2. Quantization: Q6_K
Measured by the model authors on a 4-thread Kaggle CPU, 38 questions (`results/`):

| Format | EX | Size | Speed |
|--------|----|------|-------|
| Q8_0 | 71.1 % | 4.28 GB | 4.9 tok/s |
| **Q6_K** | **73.7 %** | **3.31 GB** | **6.1 tok/s** |
| Q4_K_M | 63.2 % | 2.50 GB | 7.0 tok/s |

Q6_K is both the most accurate and faster than Q8_0; Q4_K_M loses 10 points for 25 % less size. Differences of one or two questions are within noise (38 questions), so the safe reading is "Q4 is clearly worse, Q6 and Q8 are equal, Q6 is smaller and faster". On the CCP laptop (i7-10810U) Q6_K runs at 6.6 tok/s.

## 3. Send the schema, never the rows
The prompt contains table/column names, types, keys and up to ~12 example values for *category* columns (e.g. `status: one of 'paid', 'late'`). Rows are never sent. The example values are a deliberate leak of a little data, needed so the model writes `WHERE status = 'late'` instead of guessing spelling. Listed in `risks.md`.

## 4. FastAPI + plain JavaScript instead of Gradio
- **Before:** one 250-line file mixing UI, model client, schema code, SQL checks and database code; needed two terminals; no output for ~26 s while the model worked.
- **After:** a package of single-purpose modules, an HTTP API that tests call directly, and a ~400-line static page that works offline (no CDN, no build step).
- **Streaming:** the browser reads Server-Sent Events from `fetch` (`EventSource` cannot POST). First token appears after ~2 s instead of after the whole answer.
- **Cost:** more code than Gradio's few lines; the UI itself has no automated browser tests.

## 5. SQL guard by parsing, not regex
The old check was a regex on the first keyword. That accepts `WITH x AS (...) DELETE ...` and `SELECT 1; DROP TABLE t`. The new guard asks DuckDB's own parser (`extract_statements`): exactly one statement and its type must be `SELECT`. The guard is the *first* layer, not the only one (next entry).

## 6. Defence in depth: read-only, locked database
Testing found that the locked in-memory database still accepted `DELETE FROM districts`: `lock_configuration` stops *settings* changes, not data changes. So the guard was the only write barrier. Fix: build a scratch file, then reopen it `read_only=True` with `enable_external_access=false`. Eight bypass attempts (DELETE, UPDATE, INSERT, DROP, CREATE, ALTER, ATTACH, SET) are now in the tests and all fail without touching the data.
- **Cost:** DuckDB cannot load more files after locking, so every upload/remove rebuilds the database from the CSVs. Fine for demo-size files; slow for very large ones.

## 7. Hard time limit via a child process
DuckDB's `interrupt()` is best-effort. Measured: with a 5 s timer, `SELECT list(range(100000000))` ran 42 s with a 100 MB memory limit and more than 5 minutes with 2 GB, ignoring the interrupt. So each query runs in a short-lived worker process (`query_worker.py`) that the parent kills at the deadline. Verified: a `list(range(1e9))` query is stopped in ~3 s and the workspace keeps working.
- **Cost:** ~0.65 s start-up per query (mostly importing DuckDB on Windows). Small next to the 6–40 s the model needs. It also makes the test suite slower (~90 s).

## 8. One global workspace
The app serves one person on their own laptop. Per-user sessions would add IDs, storage and cleanup logic for a case that does not exist. If two browser tabs are open they share the data. Multi-user use is out of scope and would need sessions plus authentication.

## 9. Retry with the real error
Attempt 1 is greedy (reproduces the evaluated behaviour). If DuckDB or the guard rejects the SQL, the error text is added to the prompt and the model tries again with sampling, up to 3 attempts; repeating the same SQL is skipped. The UI shows each attempt, so a replaced query does not look like a glitch.

## 10. Auto-download the model on first run
`run.py` downloads the GGUF (3.3 GB) from Hugging Face once, resumable and size-checked, to `~/.ducktalk/models`. After that the app works fully offline. llama.cpp itself is not downloaded automatically (documented in the user manual).
