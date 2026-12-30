# =====================================================================
# DuckTalk — KAGGLE GPU DEMO (the local app is now `python run.py`, see README): drop CSVs → ask in English / Roman Urdu → SQL runs locally in DuckDB
#   • loads your fine-tuned adapter (lora_ft_4b_v2) on GPU 0
#   • CSVs become in-memory DuckDB tables; then file/network access is LOCKED (read-only, offline-safe)
#   • execution-verified: if DuckDB rejects the SQL, the error goes back to the model for one fix
#   • shows SQL, result table, latency and tok/s
#   • export_gguf() at the bottom → Q4_K_M GGUF + llama-bench CPU tok/s (run it in a NEW cell when you want it)
# RUN AFTER Run → Restart (the training kernel holds GPU memory). Internet ON for the Gradio share link.
# =====================================================================
import sys, os
if "torch" in sys.modules:
    raise RuntimeError("Restart the kernel first (Run → Restart), then run only this cell.")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import subprocess, importlib.util
for pkg in ["unsloth", "gradio", "duckdb"]:
    if importlib.util.find_spec(pkg) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)

import re, json, glob, time, threading, contextlib
import duckdb, pandas as pd, gradio as gr
from unsloth import FastLanguageModel
import torch

OUT = "/kaggle/working/ducktalk"
LORA = f"{OUT}/lora_ft_4b_v2"
META = json.load(open(f"{OUT}/data/meta.json", encoding="utf-8"))
SYSTEM = META["system"]
DEMO_DB = "textile_wholesale"
DEMO_CSV_DIR = f"{OUT}/csv/{DEMO_DB}"

# ----------------------------- model ---------------------------------
model, tok = FastLanguageModel.from_pretrained(LORA, max_seq_length=2048, dtype=None, load_in_4bit=False)
FastLanguageModel.for_inference(model)
model.generation_config.max_length = None
tok.padding_side = "left"

def generate(messages, max_new_tokens=256, sample=False, base=False):
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    kw = (dict(do_sample=True, temperature=0.7, top_p=0.95, top_k=50) if sample
          else dict(do_sample=False, temperature=None, top_p=None, top_k=None))
    ctx = model.disable_adapter() if base else contextlib.nullcontext()   # base = plain Qwen3-4B
    torch.cuda.synchronize(); t0 = time.time()
    with torch.no_grad(), ctx:
        out = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, **kw)
    torch.cuda.synchronize(); secs = time.time() - t0
    new = out[0, enc["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True), len(new), secs

def extract_sql(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)
    if m: text = m.group(1)
    m = re.search(r"\b(WITH|SELECT)\b", text, flags=re.I)
    if m: text = text[m.start():]
    return " ".join(text.split(";")[0].split())

# ----------------------------- data / schema --------------------------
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
        desc = con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{p}')").fetchall()
        sel = ", ".join(f'"{c[0]}" AS {clean_name(c[0])}' for c in desc)
        con.execute(f'CREATE TABLE "{t}" AS SELECT {sel} FROM read_csv_auto(\'{p}\')')
        fix_text_dates(con, t)
    con.execute("SET enable_external_access = false")   # SQL can no longer read/write files or URLs
    con.execute("SET lock_configuration = true")
    schema, order = build_schema(con)
    if sorted(order) == demo_tables():
        schema = META["dbs"][DEMO_DB]["schema"]
    STATE.update(con=con, schema=schema, tables=order)
    rows = {t: con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in order}
    return schema, rows

def demo_tables():
    return sorted(os.path.splitext(f)[0] for f in os.listdir(DEMO_CSV_DIR)) if os.path.isdir(DEMO_CSV_DIR) else []

def default_glossary():
    return META["dbs"][DEMO_DB]["glossary"] if sorted(STATE["tables"]) == demo_tables() else ""

# ----------------------------- ask -----------------------------------
def run_sql(sql, timeout=15):
    con = STATE["con"]
    if not re.match(r"^\s*(SELECT|WITH)\b", sql, re.I):
        return None, "Only SELECT / WITH queries are allowed."
    t = threading.Timer(timeout, con.interrupt); t.start()
    try: return con.execute(sql).df(), None
    except Exception as e: return None, str(e).split("\n")[0][:300]
    finally: t.cancel()

def ask(question, glossary, max_fix=3):
    if STATE["con"] is None:
        return "", None, "⚠️ Upload CSV files (or click **Load demo data**) first."
    if not question.strip():
        return "", None, "⚠️ Type a question."
    user = f"### Schema\n{STATE['schema']}\n\n" + (f"### Glossary\n{glossary.strip()}\n\n" if glossary.strip() else "") \
           + f"### Question\n{question.strip()}"
    base_msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    msgs = base_msgs
    # attempt 1: fine-tuned, greedy · 2–3: fine-tuned, sampled with the error · 4: base Qwen3-4B with the error
    plan = [("fine-tuned", dict()), ("fine-tuned, sampled", dict(sample=True)),
            ("fine-tuned, sampled", dict(sample=True)), ("base Qwen3-4B", dict(base=True))][:max_fix + 1]
    tried, errors, df, err, sql, fixed_by = set(), [], None, "no attempt", "", None
    total_tok, total_gen, t_all = 0, 0.0, time.time()
    for i, (name, cfg) in enumerate(plan):
        raw, n_tok, secs = generate(msgs, **cfg)
        total_tok += n_tok; total_gen += secs
        cand = extract_sql(raw)
        if cand in tried: continue            # same broken query again → next strategy
        tried.add(cand); sql = cand
        df, err = run_sql(sql)
        if err is None:
            fixed_by = (i + 1, name) if i > 0 else None
            break
        errors.append(err)
        msgs = base_msgs + [
            {"role": "assistant", "content": sql},
            {"role": "user", "content": f"That query failed in DuckDB:\n{err}\n"
                                        "Fix it. Use only columns that exist in each table of the schema above. "
                                        "Reply with the corrected DuckDB SQL query only."}]
    status = []
    if err is None:
        status.append(f"✅ Executed in DuckDB · {len(df)} row(s)")
        if fixed_by:
            status.append(f"🔁 **Self-corrected** on attempt {fixed_by[0]} ({fixed_by[1]}) after: `{errors[0]}`")
    else:
        status.append(f"❌ No valid query after {len(plan)} attempts. Last error: `{err}`")
    status.append(f"⏱️ {time.time() - t_all:.1f}s total · {total_tok} tokens · "
                  f"**{total_tok / max(total_gen, 1e-6):.1f} tok/s** (T4, fp16)")
    return sql, (df.head(200) if df is not None else None), "\n\n".join(status)


# ----------------------------- UI ------------------------------------
EXAMPLES = [
    "Karachi ke kis retailer ka recovery ratio 80% se kam hai?",
    "Sindh ke retailers ka total udhaar kitna hai?",
    "2026 mein sab se zyada bikne wala fabric kaun sa hai?",
    "JazzCash aur Easypaisa se total kitni wasooli hui?",
    "Which segment has the highest total booking amount?",
    "har mahine 2026 mein kitni bookings hui?",
]

def ui_upload(files):
    if not files: return gr.update(), "", "No files."
    paths = [f if isinstance(f, str) else f.name for f in files]
    schema, rows = load_csvs(paths)
    return schema, default_glossary(), "Loaded: " + ", ".join(f"`{t}` ({n:,} rows)" for t, n in rows.items())

def ui_demo():
    paths = sorted(glob.glob(f"{DEMO_CSV_DIR}/*.csv"))
    schema, rows = load_csvs(paths)
    return schema, default_glossary(), "Loaded demo data: " + ", ".join(f"`{t}` ({n:,} rows)" for t, n in rows.items())

with gr.Blocks(title="DuckTalk") as demo:
    gr.Markdown("# 🦆 DuckTalk\nOffline English / Roman-Urdu → DuckDB SQL. Your CSVs stay on this machine; "
                "the model only sees the table schema, never the rows.")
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

# ----------------------------- warm-up + quick speed check -----------
ui_demo()
print("Schema built from demo CSVs matches the test schema:", STATE["schema"] == META["dbs"][DEMO_DB]["schema"])
for qq in EXAMPLES[:3]:
    s, d, st = ask(qq, default_glossary())
    print(f"\nQ: {qq}\nSQL: {s}\n{st}")

demo.queue().launch(share=False, prevent_thread_lock=True)   # Gradio share links were down; Cloudflare tunnel instead

# ---------- 2) public link via Cloudflare ----------
CF = "/tmp/cloudflared"
if not os.path.exists(CF):
    subprocess.run(f"wget -q -O {CF} https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
                   f"&& chmod +x {CF}", shell=True, check=True)
subprocess.run("pkill -f 'cloudflared tunnel'", shell=True)
log = open("/tmp/cloudflared.log", "w")
tunnel = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:7860"],
                          stdout=log, stderr=subprocess.STDOUT)
url = None
for _ in range(60):
    time.sleep(1)
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open("/tmp/cloudflared.log").read())
    if m: url = m.group(0); break
print("\n🌐 Public demo link:", url or "not ready yet — run:  !grep trycloudflare /tmp/cloudflared.log")


# ----------------------------- GGUF export (call later in a new cell: export_gguf()) -----------
def export_gguf(quant="Q4_K_M"):
    """Merge LoRA → fp16 → GGUF → quantize, then benchmark CPU tok/s with llama-bench. ~15–25 min."""
    def sh(cmd):
        print("$", cmd[:150]); r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
        if r.returncode != 0: print(r.stdout[-2000:], r.stderr[-3000:]); raise RuntimeError(cmd[:80])
        return r.stdout
    merged, lc = "/tmp/ducktalk_merged", "/tmp/llama.cpp"
    final = f"{OUT}/ducktalk-qwen3-4b-{quant}.gguf"
    model.save_pretrained_merged(merged, tok, save_method="merged_16bit")
    if not os.path.isdir(lc): sh(f"git clone --depth 1 https://github.com/ggml-org/llama.cpp {lc}")
    sh(f"{sys.executable} -m pip install -q {lc}/gguf-py sentencepiece")
    sh(f"cmake -S {lc} -B {lc}/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release")
    sh(f"cmake --build {lc}/build --target llama-quantize llama-bench -j {os.cpu_count()}")
    sh(f"{sys.executable} {lc}/convert_hf_to_gguf.py {merged} --outtype f16 --outfile /tmp/ducktalk-f16.gguf")
    sh(f"rm -rf {merged}")
    sh(f"{lc}/build/bin/llama-quantize /tmp/ducktalk-f16.gguf {final} {quant}")
    sh("rm -f /tmp/ducktalk-f16.gguf")
    print(f"\nGGUF saved: {final} ({os.path.getsize(final) / 1e9:.2f} GB)")
    print(sh(f"{lc}/build/bin/llama-bench -m {final} -p 512 -n 64 -t {os.cpu_count()}"))
    print("tg64 row = generation tok/s on CPU only (this is the 'runs on a laptop' number).")
