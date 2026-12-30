# Requirements

DuckTalk lets a non-technical person ask questions about their own CSV files in English or Roman Urdu and get a table back, without the data leaving the laptop.

Single user, single machine. Target: Windows 10/11, 16 GB RAM, no GPU needed.

## Functional requirements

| ID | Requirement | Where it is met | Verified by |
|----|-------------|-----------------|-------------|
| F1 | Load the bundled demo data (5 tables) with one click | `Workspace.load_demo`, `POST /api/demo` | `test_executor`, `test_api` |
| F2 | Upload one or more CSV files; only `.csv` is accepted | `POST /api/upload` | `test_api` (valid, non-CSV, oversized, binary) |
| F3 | See loaded tables, their columns and a row preview; remove a table | `/api/tables`, `/preview`, `DELETE` | `test_api` |
| F4 | Ask a question in English or Roman Urdu | `POST /api/ask` | `test_orchestrator`, live test |
| F5 | See the SQL as it is written (streamed) | SSE events `token`, `sql` | `test_api`, manual |
| F6 | See the result as a table and download it as CSV | `app.js`, formula-injection guard | manual, `test_api` |
| F7 | If the SQL fails, the system retries with the database error (max 3 attempts) and shows that it did | `orchestrator.ask` | `test_orchestrator` |
| F8 | Optional business glossary the model can use | "Advanced" box in the UI | `test_orchestrator` |
| F9 | One command to start everything, including the first-run model download | `run.bat` / `run.py` | manual |

## Non-functional requirements

| ID | Requirement | Target | Status |
|----|-------------|--------|--------|
| N1 | **Privacy**: no data leaves the machine. Only the schema (table/column names, types, a few example category values) is sent to the local model, never rows | offline after first model download | Met by design; the only network use is the one-time model download |
| N2 | **Safety**: the model can never change or read anything it should not | read-only, one statement, no file/network access | Two independent layers (see `architecture.md`); tested with 8 write/attach/config attacks that bypass the guard |
| N3 | **Responsiveness**: first visible output | < 3 s | ~2.1 s measured (first streamed token, laptop CPU) |
| N4 | **Total answer time** | < 40 s on a CPU laptop | 6 s (simple) to 38 s (complex), measured on i7-10810U |
| N5 | **Bounded resource use** | a bad query must not freeze the laptop | hard 15 s limit (child process is killed), 2 GB DuckDB memory limit, 1000-row result cap |
| N6 | **Local-only exposure** | nothing reachable from the network | binds to 127.0.0.1; Host and Origin checks |
| N7 | **Portability** | Windows 10/11, Python 3.12 | CI runs the tests on Linux; the app itself is only tried on Windows |
| N8 | **Maintainability** | separated modules, automated tests, CI | 10 modules, 243 tests, GitHub Actions |
| N9 | **Honest accuracy** | state the real number | 73.7 % execution accuracy on 38 hand-written questions (base model 60.5 %, same laptop) |

## Out of scope

Retraining the model, SQLite/Excel upload, several users at once, login, GPU builds, installing llama.cpp automatically.
