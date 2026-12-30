# Test report

Run with `pytest -q` (Python 3.12, Windows 11, DuckDB 2.0.1). CI runs `pytest -q -m "not live"` on every push.

## Result of the last full run

**242 passed, 1 skipped, 0 failed, about 90 s.** The skipped test is the live test (needs a running model server; run it with `pytest -m live`, last run: passed).

| File | Tests | What it checks |
|------|------:|----------------|
| `test_sql_guard.py` | 38 | allowed: `SELECT`, CTEs, comments, trailing `;`. Rejected: multiple statements, INSERT/UPDATE/DELETE/DROP/CREATE/ALTER, COPY, ATTACH, INSTALL/LOAD, PRAGMA, SET, `WITH … DELETE`, empty input. Also `extract_sql` (strips `<think>`, code fences, keeps the first statement); `referenced_tables` |
| `test_schema_builder.py` | 22 | name cleaning, collisions, type mapping, keys, category hints (deterministic), text-date repair |
| `test_executor.py` | 33 | demo loads with the frozen schema; add/remove/rollback of bad CSVs; row cap; file/network access blocked; settings cannot be unlocked; 8 write attempts that bypass the guard all fail; memory limit; hard timeout kills a query DuckDB cannot interrupt; cell-size cap; temp files removed |
| `test_orchestrator.py` | 67 | fake model: bad SQL then good SQL, give-up after 3 attempts, duplicate SQL skipped, guard rejection feeds back, event order, empty/too-long question, no data, model offline; small talk never reaches the model; SQL that reads no loaded table is stopped; follow-up detection and replay of the previous turn |
| `test_api.py` | 34 | every route with a fake model: demo, upload (valid, non-CSV, oversized, NUL bytes, many files, duplicate names), preview, delete, reset, SSE ask, foreign `Origin` and `Host` rejected, shutdown cleans up; recent questions and the last turn are kept per data set and cleared on restart or any data change |
| `test_run.py` | 4 | `run.py` reuses a model already on disk, ignores a wrong-size file, creates the log folder |
| `test_gold.py` | 44 | all 38 hand-written gold queries pass the guard, run on the demo data and return rows; language split 20 Roman Urdu / 18 English; the answer-comparison used for scoring |
| `test_live.py` | 1 (skipped) | one real question against llama-server |

## Manual / measured checks (real model, laptop CPU, Q6_K)

| Check | Result |
|-------|--------|
| First streamed token | ~2.1 s (old Gradio UI: nothing for ~26 s) |
| "JazzCash se total kitni wasooli hui?" | 6.1 s, correct |
| Complex recovery-ratio query | 38.5 s at 4.3 tok/s (CPU was shared with other work) |
| "delete all retailers" | model wrote `DELETE`; guard blocked it (stage `guard`); retry produced a harmless `COUNT`; retailers still 50 rows |
| `pytest -m live` | passed |
| `list(range(1e9))` with a 3 s limit | stopped after ~3 s, workspace still answers afterwards |
| "ok", "acha" | blocked at once (0 s, no model call) |
| "tell me a joke" | SQL read no table, stopped after one model call |
| "what is the capital of France?" | first try invented a table; the retry wrote an unrelated working query and returned a meaningless answer (known limit, SQL stays visible) |
| 8 follow-up questions ("aur Lahore?", "only the Cancelled ones"...) with known-correct previous SQL | execution accuracy 0/8 without the previous turn, 7/8 with it; two standalone questions containing follow-up words were not harmed |
| Follow-up chain on a wrong first answer | "sbse zada order kitne hen" was read as a plain count; the follow-up "kisne kye hen" then built on that wrong answer. Context only helps when the previous answer was right |

## Model accuracy (not changed by this project; from `results/`)

Execution accuracy on 38 hand-written questions, laptop re-run, Q6_K:

| | Base Qwen3-4B | DuckTalk | 
|---|---|---|
| Overall | 60.5 % (23/38) | 73.7 % (28/38) |
| Roman Urdu | 45 % | 65 % |
| Valid SQL | 89.5 % | 94.7 % |

DuckTalk fixed 8 questions the base model got wrong and broke 3. On an unseen database: 43.3 % → 80.6 %. On unseen question types: 25 % → 30 %. With only 38 questions, one question is 2.6 points, so small differences are not meaningful.

## Not tested / limits of this report

- The JavaScript UI has no automated browser test; it is covered by the API tests, a syntax check (`node --check`) and manual use.
- Code coverage was not measured.
- CI has been written but its first run on GitHub has not been checked yet.
- Performance numbers come from one laptop (i7-10810U, 32 GB, no GPU).
- The suite takes about 90 s on Windows because each query that goes through `Workspace.run` starts a worker process (~0.65 s, mostly importing DuckDB).
