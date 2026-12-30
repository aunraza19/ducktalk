# Risks and known limits

Honest list. "Mitigation" says what exists today; "Residual" says what is left.

| # | Risk | Mitigation | Residual |
|---|------|------------|----------|
| 1 | **Wrong SQL.** The model produces a valid query that answers the wrong question. This is the main risk | SQL is always shown; retries on errors; the published accuracy is stated (73.7 % on 38 hand-written questions, 30 % on unseen question types) | Wrong answers that run without error are not detected. The user must read the SQL. Do not use for decisions without checking |
| 2 | **Prompt injection through the data.** Category values from a CSV are copied into the prompt; a malicious file could contain text that tries to steer the model | Whatever the model writes passes the guard and the read-only database, so the worst case is a wrong or unwanted `SELECT` on the user's own data | Misleading answers are possible. Only upload files you trust |
| 3 | **Data exposure to the model.** The prompt contains up to ~12 example values per category column | Only low-cardinality text columns; the model runs locally, so nothing leaves the machine | Someone reading llama-server logs on the same machine could see them |
| 4 | **Runaway query** (huge join, giant list) | Hard 15 s kill (child process), 2 GB memory limit, 1000-row cap, 10 000-character cell cap | Several heavy queries in a row can still make the laptop slow for up to 15 s each |
| 5 | **Large uploads.** Every upload rebuilds the database from all CSVs | 50 MB per file, 12 tables | A few files near the cap make uploads slow; not tuned for big data |
| 6 | **Website attacks on a local server** (DNS rebinding, cross-site requests) | Bind 127.0.0.1, Host check, Origin check on writes, no CORS | Other programs on the same computer can still call the API: there is no login. Acceptable for a personal local tool, not for a shared server |
| 7 | **Temp files left behind** if the process is killed (power loss, Task Manager) | Folder removed on normal shutdown | CSV copies stay in the temp folder until the OS cleans it |
| 8 | **Model download integrity.** First run downloads 3.3 GB from Hugging Face | Size check against the expected byte count | No cryptographic hash check |
| 9 | **Spreadsheet formula injection** in downloaded CSV | Cells starting with `= + - @` are prefixed with `'` | None known |
| 10 | **Model server missing.** llama-server must be installed separately | `run.py` finds it or prints how to get it; the UI shows a red "model offline" badge | Manual step for a new user |
| 11 | **No browser-level UI tests.** The JavaScript is checked for syntax and exercised through the API tests and by hand | — | A UI regression could pass CI |
| 12 | **Follow-up questions build on the previous answer.** Only the last question and its SQL are replayed, and only for short follow-up-looking questions | Short, narrow detector; the page says when context is used; the SQL is shown | If the previous answer was wrong, the follow-up inherits the mistake. Chains of follow-ups get weaker |
| 13 | **Off-topic questions.** The model always writes SQL, even for "tell me a joke" | Small talk is blocked before the model; SQL that reads no loaded table is stopped | A nonsense question can still produce a valid query on a real table |
| 14 | **Performance on weak hardware.** Answers take 6–40 s on an i7 CPU | SQL streams so the user sees progress | Machines with 8 GB RAM or old CPUs may be much slower |

## Bugs that testing found (and fixed)

| Bug | How it was found | Fix |
|-----|------------------|-----|
| `DELETE FROM districts` succeeded on the "locked" database | write-bypass test | reopen read-only (decision 6) |
| Timeout ignored by some queries (`list(range(1e8))` ran > 5 min) | stress probe | child process + kill (decision 7) |
| Old `extract_sql` skipped past a leading destructive keyword inside a sub-select | unit test on the guard | keep only the first parsed statement |
| Column `price.usd` was cut to `price` (file-extension stripping applied to column names) | schema-builder test | separate `clean_identifier` and `table_name_from_filename` |
| "Example values" in the schema changed between runs (ties in value counts) | schema test failed intermittently | deterministic tie-break `ORDER BY COUNT(*) DESC, value ASC` |
| Two cleaned names could collide and overwrite a column | schema-builder test | `unique_names` |
