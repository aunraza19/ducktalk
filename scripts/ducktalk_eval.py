import json, re, time, threading, datetime, decimal, argparse, os
from collections import Counter, defaultdict
import duckdb

_CONS = {}
def get_con(rec):
    key = rec["db_path"]
    if key not in _CONS:
        if rec["engine"] == "duckdb":
            _CONS[key] = duckdb.connect(key, read_only=True)
        else:
            con = duckdb.connect(); con.execute("INSTALL sqlite; LOAD sqlite;")
            con.execute(f"ATTACH '{key}' AS sp (TYPE sqlite, READ_ONLY)"); con.execute("USE sp")
            _CONS[key] = con
    return _CONS[key]

def run(con, sql, timeout=10):
    t = threading.Timer(timeout, con.interrupt); t.start()
    try: return con.execute(sql).fetchall(), None
    except Exception as e: return None, str(e)[:200]
    finally: t.cancel()

def extract_sql(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)
    if m: text = m.group(1)
    m = re.search(r"\b(WITH|SELECT)\b", text, flags=re.I)
    if m: text = text[m.start():]
    return " ".join(text.split(";")[0].split())

def nv(v):
    if v is None or isinstance(v, bool): return v
    if isinstance(v, (int, float, decimal.Decimal)): return round(float(v), 2)
    if isinstance(v, (datetime.date, datetime.datetime)): return v.isoformat()[:10]
    return str(v).strip()
sk = lambda x: (x is None, str(x))

def same_rows(g, p):
    return Counter(tuple(nv(v) for v in r) for r in g) == Counter(tuple(nv(v) for v in r) for r in p)

def lenient(g, p):
    # every gold column appears (as a value multiset) among predicted columns; extra columns allowed
    if not g or not p or len(g) != len(p): return False
    gc = [sorted((nv(r[i]) for r in g), key=sk) for i in range(len(g[0]))]
    pc = [sorted((nv(r[i]) for r in p), key=sk) for i in range(len(p[0]))]
    used = set()
    for col in gc:
        hit = next((j for j, c in enumerate(pc) if j not in used and c == col), None)
        if hit is None: return False
        used.add(hit)
    return True

def hf_generate_fn(model, tok, max_new_tokens=256):
    import torch
    tok.padding_side = "left"
    def gen(msg_list):
        prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) for m in msg_list]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return gen

def openai_generate_fn(base_url, model="local", max_tokens=256):
    # for llama-server / Ollama (GGUF evaluation later)
    import urllib.request
    def gen(msg_list):
        outs = []
        for m in msg_list:
            body = json.dumps({"model": model, "messages": m, "temperature": 0, "max_tokens": max_tokens,
                               "chat_template_kwargs": {"enable_thinking": False}}).encode()
            req = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                outs.append(json.loads(r.read())["choices"][0]["message"]["content"])
        return outs
    return gen

def evaluate(generate_fn, files, out_dir, label, batch_size=16):
    os.makedirs(out_dir, exist_ok=True)
    summary = {}
    for f in files:
        name = os.path.basename(f).replace(".jsonl", "")
        recs = [json.loads(l) for l in open(f, encoding="utf-8")]
        if not recs: continue
        t0, raws = time.time(), []
        for i in range(0, len(recs), batch_size):
            raws += generate_fn([r["messages"][:2] for r in recs[i:i + batch_size]])
        secs = time.time() - t0
        agg, by_lang, rows = Counter(), defaultdict(Counter), []
        for r, raw in zip(recs, raws):
            sql = extract_sql(raw); con = get_con(r)
            gold, _ = run(con, r["gold_sql"])
            if re.match(r"^\s*(SELECT|WITH)\b", sql, re.I): pred, err = run(con, sql)
            else: pred, err = None, "not a SELECT/WITH query"
            valid = err is None
            ex = bool(valid and gold is not None and same_rows(gold, pred))
            exl = bool(valid and gold is not None and (ex or lenient(gold, pred)))
            for c in (agg, by_lang[r["lang"]]):
                c["n"] += 1; c["valid"] += valid; c["ex"] += ex; c["ex_lenient"] += exl
            rows.append(dict(question=r["question"], lang=r["lang"], template=r["template"], db_id=r["db_id"],
                             gold_sql=r["gold_sql"], pred_sql=sql, raw=raw, valid=valid, error=err,
                             ex=ex, ex_lenient=exl))
        pct = lambda c, k: round(100 * c[k] / max(c["n"], 1), 1)
        summary[name] = dict(n=agg["n"], valid_pct=pct(agg, "valid"), ex_pct=pct(agg, "ex"),
                             ex_lenient_pct=pct(agg, "ex_lenient"), secs=round(secs, 1),
                             by_lang={k: dict(n=v["n"], ex_pct=pct(v, "ex")) for k, v in by_lang.items()})
        with open(f"{out_dir}/{label}__{name}.jsonl", "w", encoding="utf-8") as fo:
            for x in rows: fo.write(json.dumps(x, ensure_ascii=False, default=str) + "\n")
        print(f"[{label}] {name:<24} n={agg['n']:<4} valid={summary[name]['valid_pct']:>5}%  "
              f"EX={summary[name]['ex_pct']:>5}%  EX-lenient={summary[name]['ex_lenient_pct']:>5}%  ({secs:.0f}s)", flush=True)
    json.dump(summary, open(f"{out_dir}/{label}__summary.json", "w"), indent=2)
    return summary

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--adapter", default=None)
    ap.add_argument("--label", required=True); ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--out_dir", required=True); ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16, device_map="cuda:0")
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    evaluate(hf_generate_fn(model, tok), a.files, a.out_dir, a.label, a.batch)
