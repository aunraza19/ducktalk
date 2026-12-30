# Architecture

## Components

```mermaid
flowchart LR
    B[Browser<br/>plain HTML/JS] -- HTTP + SSE --> A[FastAPI app<br/>app.py]
    A --> O[orchestrator.ask]
    O --> P[prompts + schema_builder]
    O --> L[LlamaClient<br/>llm_client.py]
    L -- HTTP --> S[(llama-server<br/>Qwen3-4B + LoRA, GGUF Q6_K)]
    O --> G[sql_guard.validate]
    O --> E[Workspace.run<br/>executor.py]
    E -- spawns, can kill --> W[query_worker process<br/>DuckDB read-only]
    A --> E
    E --- F[(temp dir:<br/>CSV copies + scratch .duckdb)]
```

| Module | One job |
|--------|---------|
| `config.py` | all settings and limits, overridable with `DUCKTALK_*` env vars |
| `prompts.py` | system prompt, the frozen demo schema/glossary, example questions |
| `schema_builder.py` | reads a DuckDB database and writes the schema text the model was trained on |
| `llm_client.py` | talks to llama-server; the only place that knows the model's HTTP API |
| `sql_guard.py` | decides if a piece of SQL may run (exactly one `SELECT`) |
| `executor.py` | owns the CSV files and the read-only database; runs queries with a hard time limit |
| `query_worker.py` | the child process that actually runs one query |
| `orchestrator.py` | the loop: prompt → model → guard → run → retry with the error |
| `app.py` | HTTP routes, upload checks, local-only protections |
| `static/` | the interface (no framework, no CDN) |
| `run.py` | finds/downloads the model, starts llama-server and the web app |

Dependencies point one way: `app → orchestrator → {llm_client, sql_guard, executor, prompts}`. The orchestrator receives the model client as an argument, so tests use a fake model.

## One question, step by step

```mermaid
sequenceDiagram
    participant U as Browser
    participant A as app.py
    participant O as orchestrator
    participant M as llama-server
    participant D as query_worker (DuckDB)
    U->>A: POST /api/ask {question}
    A->>O: ask(...)
    loop up to 3 attempts
        O->>M: system prompt + schema + glossary + question (+ last error)
        M-->>U: tokens (streamed as SSE)
        O->>O: extract_sql, sql_guard.validate
        alt guard says no
            O-->>U: error (stage "guard"), retry
        else allowed
            O->>D: run(sql), 15 s hard limit
            alt DuckDB error / timeout
                D-->>O: error text, retry with it in the prompt
            else rows
                D-->>U: result event, done
            end
        end
    end
```

Attempt 1 uses greedy decoding (the setting the model was evaluated with). Retries are sampled so they differ from the failed answer; an identical SQL is skipped.

## Trust boundaries

| Boundary | Untrusted side | Defence |
|----------|----------------|---------|
| Model output → database | whatever the model writes (may be wrong, or steered by text inside a CSV) | **Layer 1:** `sql_guard` parses with DuckDB: exactly one statement, type `SELECT`. **Layer 2:** the database is opened read-only, `enable_external_access=false`, configuration locked, memory limit. Either layer alone stops writes |
| Uploaded file → system | the CSV | `.csv` only, 50 MB cap, NUL-byte check, table/column names cleaned, loaded by DuckDB with a bound parameter (no path in SQL) |
| Web page → local app | any website the user visits while the app runs | bound to 127.0.0.1; `TrustedHostMiddleware` (blocks DNS rebinding); Origin check on all writes (blocks cross-site requests); no CORS |
| Data → screen | values in the CSV (could contain HTML) | every value inserted with `textContent`, never `innerHTML` |
| Result → spreadsheet | a cell starting with `=`, `+`, `-`, `@` | downloaded CSV prefixes such cells with `'` |
| Query → machine | a runaway query | killed after 15 s; 2 GB memory limit |

## State

One global `Workspace` per running app (single-user, local). Uploaded CSVs are copied to a private temp folder. DuckDB cannot load more files once it is locked, so every add/remove rebuilds a scratch `.duckdb` file and reopens it read-only. The temp folder is deleted on shutdown.
