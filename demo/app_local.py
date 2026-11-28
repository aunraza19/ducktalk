# =====================================================================
# DuckTalk — LOCAL APP (Windows / Mac / Linux, CPU only, works with Wi-Fi OFF)
# 1) start llama.cpp's server with the GGUF (see README "Run on your laptop"):
#      llama-server.exe -m ducktalk-qwen3-4b-Q6_K.gguf --jinja -c 4096 --temp 0 --port 8080
# 2) pip install gradio duckdb pandas
# 3) python app_local.py      → opens http://127.0.0.1:7860 in your browser
# The model only ever sees the table SCHEMA. Rows stay in an in-memory DuckDB on this machine.
# =====================================================================
import os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"      # no network calls from the UI
import re, glob, json, time, threading, urllib.request
import duckdb, gradio as gr

LLAMA_URL = os.environ.get("LLAMA_URL", "http://127.0.0.1:8080")
HERE = os.path.dirname(os.path.abspath(__file__))
DEMO_CSV_DIR = os.path.join(HERE, "..", "demo_data")

SYSTEM = "You are DuckTalk, an offline assistant that turns business questions written in English or Roman Urdu into one DuckDB SQL query. Use only the tables and columns in the schema. Reply with the SQL query only, no explanation."
DEMO_SCHEMA = "CREATE TABLE districts (\n  district_id INTEGER PRIMARY KEY,\n  district_name VARCHAR,  -- e.g. Karachi, Lahore, Islamabad, Rawalpindi, Faisalabad, Multan, Peshawar, Quetta, Hyderabad, Sialkot, Gujranwala, Sukkur\n  province VARCHAR  -- one of: Balochistan, Islamabad Capital Territory, Khyber Pakhtunkhwa, Punjab, Sindh\n);\nCREATE TABLE retailers (\n  retailer_id INTEGER PRIMARY KEY,\n  retailer_name VARCHAR,\n  district_id INTEGER REFERENCES districts(district_id),\n  segment VARCHAR,  -- one of: bridal, casual, kids\n  credit_cap DOUBLE,\n  start_date DATE\n);\nCREATE TABLE fabrics (\n  fabric_id INTEGER PRIMARY KEY,\n  fabric_name VARCHAR,\n  fabric_type VARCHAR,  -- one of: Lawn, Cotton, Khaddar, Linen, Wool Blend, Chiffon, Silk, Velvet, Net, Blended\n  rate_per_meter DOUBLE\n);\nCREATE TABLE bookings (\n  booking_id INTEGER PRIMARY KEY,\n  retailer_id INTEGER REFERENCES retailers(retailer_id),\n  fabric_id INTEGER REFERENCES fabrics(fabric_id),\n  meters INTEGER,\n  booking_amount DOUBLE,\n  booking_date DATE\n);\nCREATE TABLE receipts (\n  receipt_id INTEGER PRIMARY KEY,\n  retailer_id INTEGER REFERENCES retailers(retailer_id),\n  receipt_amount DOUBLE,\n  receipt_date DATE,\n  mode VARCHAR  -- one of: cash, bank_transfer, jazzcash, easypaisa, cheque\n);"
DEMO_GLOSSARY = "- sales amount = bookings.booking_amount; payments received = receipts.receipt_amount\n- outstanding balance (udhaar, baqi) = total sales amount minus total payments received, per retailer\n- recovery ratio (wasooli %) = 100 * total payments received / total sales amount\n- 'bikri' / 'sale' refers to bookings; 'wasooli' / 'payment' refers to receipts"

# ----------------------------- model (llama.cpp server) ---------------
def generate(messages, max_new_tokens=256, sample=False):
    body = {"messages": messages, "max_tokens": max_new_tokens, "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0.7 if sample else 0.0, "top_p": 0.95 if sample else 1.0}
    req = urllib.request.Request(LLAMA_URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        res = json.loads(r.read())
    secs = time.time() - t0
    n_tok = res.get("usage", {}).get("completion_tokens", 0)
    tim = res.get("timings", {})
    tps = tim.get("predicted_per_second") or (n_tok / max(secs, 1e-6))
    return res["choices"][0]["message"]["content"], n_tok, secs, tps

def server_ok():
    try:
        urllib.request.urlopen(LLAMA_URL + "/health", timeout=3); return True
    except Exception:
        return False

def extract_sql(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)
    if m: text = m.group(1)
    m = re.search(r"\b(WITH|SELECT)\b", text, flags=re.I)
    if m: text = text[m.start():]
    return " ".join(text.split(";")[0].split())

STATE = {"con": None, "schema": "", "tables": []}

def clean_name(s):
    s = re.sub(r"[^0-9a-zA-Z_]+", "_", os.path.splitext(os.path.basename(str(s)))[0].strip()).strip("_").lower()
    return ("t_" + s) if (not s or s[0].isdigit()) else s

TYPE_MAP = {"BIGINT": "INTEGER", "INTEGER": "INTEGER", "HUGEINT": "INTEGER", "SMALLINT": "INTEGER", "TINYINT": "INTEGER",
            "UBIGINT": "INTEGER", "UINTEGER": "INTEGER", "DOUBLE": "DOUBLE", "FLOAT": "DOUBLE", "REAL": "DOUBLE",
            "DATE": "DATE", "TIMESTAMP": "TIMESTAMP", "BOOLEAN": "BOOLEAN", "VARCHAR": "VARCHAR"}
def norm_type(t):
    t = t.upper()
    if t.startswith("DECIMAL"): return "DOUBLE"
    return TYPE_MAP.get(t, t)

def build_schema(con):
    """CREATE TABLE text in the same style the model was trained on (PK/FK guessed from *_id columns)."""
    tables = [r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' ORDER BY table_name").fetchall()]
    cols = {t: [(c[0], norm_type(c[1])) for c in con.execute(f'DESCRIBE "{t}"').fetchall()] for t in tables}
    pk = {}
    for t in tables:
        c0 = cols[t][0][0]
        if c0.endswith("_id"):
            n, d = con.execute(f'SELECT COUNT(*), COUNT(DISTINCT "{c0}") FROM "{t}"').fetchone()
            if n == d: pk[t] = c0
    pk_owner = {c: t for t, c in pk.items()}
    refs = {t: {c: pk_owner[c] for c, _ in cols[t] if c in pk_owner and pk_owner[c] != t} for t in tables}
    # referenced tables first (dimension → fact), like the training schemas
    order, seen = [], set()
    def visit(t):
        if t in seen: return
        seen.add(t)
        for r in refs[t].values(): visit(r)
        order.append(t)
    for t in sorted(tables, key=lambda x: len(refs[x])): visit(t)
    out = []
    for t in order:
        body = []
        for i, (c, typ) in enumerate(cols[t]):
            if pk.get(t) == c: typ = "INTEGER PRIMARY KEY"
            elif c in refs[t]: typ = f"INTEGER REFERENCES {refs[t][c]}({c})"
            comment = ""
            if typ == "VARCHAR":
                n_dist = con.execute(f'SELECT COUNT(DISTINCT "{c}") FROM "{t}"').fetchone()[0]
                top = lambda k: [str(v[0]) for v in con.execute(
                    f'SELECT "{c}" FROM "{t}" WHERE "{c}" IS NOT NULL GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT {k}').fetchall()]
                if re.search(r"(city|district|town|location|region|area)_?name|^(city|district|town|location|region|area)$", c):
                    comment = "-- e.g. " + ", ".join(top(12))
                elif n_dist <= 12:
                    comment = "-- one of: " + ", ".join(sorted(top(12)))
            sep = "," if i < len(cols[t]) - 1 else ""
            body.append(f"  {c} {typ}{sep}" + (f"  {comment}" if comment else ""))
        out.append(f"CREATE TABLE {t} (\n" + "\n".join(body) + "\n);")
    return "\n".join(out), order

DATE_FORMATS = ["%m/%d/%Y %H:%M", "%d/%m/%Y %H:%M", "%m/%d/%Y %H:%M:%S", "%d/%m/%Y %H:%M:%S",
                "%m/%d/%Y", "%d/%m/%Y", "%d-%m-%Y", "%d-%m-%Y %H:%M", "%Y/%m/%d", "%d.%m.%Y", "%d-%b-%Y", "%b %d, %Y"]
def fix_text_dates(con, t):
    """Turn text columns like '10/3/2019 15:03' into real TIMESTAMP/DATE columns so month/year questions work."""
    for c, typ, *_ in con.execute(f'DESCRIBE "{t}"').fetchall():
        if typ != "VARCHAR": continue
        n = con.execute(f'SELECT COUNT("{c}") FROM "{t}"').fetchone()[0]
        if not n: continue
        best, best_ok = None, 0
        for f in DATE_FORMATS:
            ok = con.execute(f"SELECT COUNT(TRY_STRPTIME(\"{c}\", '{f}')) FROM \"{t}\"").fetchone()[0]
            if ok > best_ok: best, best_ok = f, ok
        if best and best_ok >= 0.95 * n:
            new_t = "TIMESTAMP" if "%H" in best else "DATE"
            con.execute(f'ALTER TABLE "{t}" ALTER "{c}" TYPE {new_t} USING CAST(TRY_STRPTIME("{c}", \'{best}\') AS {new_t})')
            print(f"  {t}.{c}: text → {new_t} (format {best})")

def load_csvs(paths):
    con = duckdb.connect()                      # in-memory: nothing leaves this machine
    for p in paths:
        t = clean_name(p)
        p = str(p).replace("'", "''")
        desc = con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{p}')").fetchall()
        sel = ", ".join(f'"{c[0]}" AS {clean_name(c[0])}' for c in desc)
        con.execute(f'CREATE TABLE "{t}" AS SELECT {sel} FROM read_csv_auto(\'{p}\')')
        fix_text_dates(con, t)
    con.execute("SET enable_external_access = false")   # SQL can no longer read/write files or URLs
    con.execute("SET lock_configuration = true")
    schema, order = build_schema(con)
    if sorted(order) == demo_tables():          # demo data → exact schema text the model was tested on
        schema = DEMO_SCHEMA
    STATE.update(con=con, schema=schema, tables=order)
    rows = {t: con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in order}
    return schema, rows

def demo_tables():
    return sorted(os.path.splitext(f)[0] for f in os.listdir(DEMO_CSV_DIR)) if os.path.isdir(DEMO_CSV_DIR) else []

def default_glossary():
    return DEMO_GLOSSARY if sorted(STATE["tables"]) == demo_tables() else ""

def run_sql(sql, timeout=15):
    con = STATE["con"]
    if not re.match(r"^\s*(SELECT|WITH)\b", sql, re.I):
        return None, "Only SELECT / WITH queries are allowed."
    t = threading.Timer(timeout, con.interrupt); t.start()
    try: return con.execute(sql).df(), None
    except Exception as e: return None, str(e).split("\n")[0][:300]
    finally: t.cancel()

def build_user(question, glossary):
    return (f"### Schema\n{STATE['schema']}\n\n" + (f"### Glossary\n{glossary.strip()}\n\n" if glossary.strip() else "")
            + f"### Question\n{question.strip()}")

def ask(question, glossary, max_fix=2):
    if not server_ok():
        return "", None, f"⚠️ llama-server is not running at {LLAMA_URL}. Start it first (see README)."
    if STATE["con"] is None:
        return "", None, "⚠️ Upload CSV files (or click **Load demo data**) first."
    if not question.strip():
        return "", None, "⚠️ Type a question."
    base_msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_user(question, glossary)}]
    msgs, tried, errors = base_msgs, set(), []
    df, err, sql, fixed_on, tok_total, t_all, tps = None, "no attempt", "", None, 0, time.time(), 0.0
    for i in range(max_fix + 1):                 # attempt 1 greedy, then sampled retries with the DuckDB error
        raw, n_tok, secs, tps = generate(msgs, sample=i > 0)
        tok_total += n_tok
        cand = extract_sql(raw)
        if cand in tried: continue
        tried.add(cand); sql = cand
        df, err = run_sql(sql)
        if err is None:
            fixed_on = i + 1 if i > 0 else None
            break
        errors.append(err)
        msgs = base_msgs + [{"role": "assistant", "content": sql},
                            {"role": "user", "content": f"That query failed in DuckDB:\n{err}\nFix it. Use only columns "
                                                        "that exist in each table of the schema above. Reply with the corrected DuckDB SQL query only."}]
    status = [f"✅ Executed locally in DuckDB · {len(df)} row(s)" if err is None
              else f"❌ No valid query after {max_fix + 1} attempts. Last error: `{err}`"]
    if fixed_on: status.append(f"🔁 **Self-corrected** on attempt {fixed_on} after: `{errors[0]}`")
    status.append(f"⏱️ {time.time() - t_all:.1f}s · {tok_total} tokens · **{tps:.1f} tok/s** (CPU, llama.cpp)")
    return sql, (df.head(200) if df is not None else None), "\n\n".join(status)

def warm_up():
    """Process the long schema prompt once so the first real question is fast (llama-server caches the prefix)."""
    if server_ok() and STATE["con"] is not None:
        try: generate([{"role": "system", "content": SYSTEM},
                       {"role": "user", "content": build_user("How many rows are there?", default_glossary())}], max_new_tokens=8)
        except Exception: pass

# ----------------------------- UI ------------------------------------
EXAMPLES = [
    "Karachi ke kis retailer ka recovery ratio 80% se kam hai?",
    "2026 mein sab se zyada bikne wala fabric kaun sa hai?",
    "JazzCash se total kitni wasooli hui?",
    "Which segment has the highest total booking amount?",
    "har mahine 2026 mein kitni bookings hui?",
]

def _loaded(rows, prefix):
    warm_up()
    return prefix + ", ".join(f"`{t}` ({n:,} rows)" for t, n in rows.items()) + " · schema cached ✅"

def ui_upload(files):
    if not files: return gr.update(), "", "No files."
    paths = [f if isinstance(f, str) else f.name for f in files]
    schema, rows = load_csvs(paths)
    return schema, default_glossary(), _loaded(rows, "Loaded: ")

def ui_demo():
    schema, rows = load_csvs(sorted(glob.glob(os.path.join(DEMO_CSV_DIR, "*.csv"))))
    return schema, default_glossary(), _loaded(rows, "Loaded demo data: ")

theme = gr.themes.Default(font=["Segoe UI", "Arial", "sans-serif"], font_mono=["Consolas", "monospace"])  # no web fonts
GR6 = int(gr.__version__.split(".")[0]) >= 6          # Gradio 6 moved `theme` from Blocks() to launch()
with gr.Blocks(title="DuckTalk (local)", **({} if GR6 else {"theme": theme})) as demo:
    gr.Markdown("# 🦆 DuckTalk — running 100% on this laptop\nEnglish / Roman-Urdu → DuckDB SQL. "
                "Your CSVs never leave this machine; the model only sees the table schema.")
    with gr.Row():
        with gr.Column(scale=2):
            files = gr.File(label="Drop CSV files", file_count="multiple", file_types=[".csv"])
            demo_btn = gr.Button("Load demo data (textile wholesale)")
            load_msg = gr.Markdown()
            schema_box = gr.Code(label="Schema sent to the model", language="sql", interactive=False)
            gloss = gr.Textbox(label="Business glossary (optional)", lines=4)
        with gr.Column(scale=3):
            q = gr.Textbox(label="Ask a question", placeholder="Karachi ke kis retailer ka recovery ratio 80% se kam hai?")
            ask_btn = gr.Button("Ask", variant="primary")
            gr.Examples(EXAMPLES, inputs=q)
            status = gr.Markdown()
            sql_box = gr.Code(label="Generated SQL", language="sql", interactive=False)
            table = gr.Dataframe(label="Result (first 200 rows)", wrap=True)
    files.upload(ui_upload, files, [schema_box, gloss, load_msg])
    demo_btn.click(ui_demo, None, [schema_box, gloss, load_msg])
    ask_btn.click(ask, [q, gloss], [sql_box, table, status])
    q.submit(ask, [q, gloss], [sql_box, table, status])

if __name__ == "__main__":
    print("llama-server reachable:", server_ok(), "at", LLAMA_URL)
    demo.queue().launch(server_name="127.0.0.1", inbrowser=True, **({"theme": theme} if GR6 else {}))
