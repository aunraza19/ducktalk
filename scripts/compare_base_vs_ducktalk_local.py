"""
Local before/after check on a laptop (CPU, llama.cpp), no Kaggle needed.

Runs the 38 hand-written textile-wholesale questions (gold SQL lives in scripts/01_data_train_eval_kaggle.py)
against the demo CSVs in demo_data/, once per model server, and scores Execution Accuracy exactly like
scripts/ducktalk_eval.py (same rows, order-insensitive, numbers rounded to 2 decimals). One greedy attempt per
question: no self-correction retries, so the numbers are comparable with the fp16 results in the README.

  1) llama-server -m <model>.gguf --jinja -c 4096 --temp 0 --port 8080
  2) python scripts/compare_base_vs_ducktalk_local.py run    --label ducktalk --url http://127.0.0.1:8080
  3) (stop it, start the base model)  ... run --label base --url http://127.0.0.1:8080
  4) python scripts/compare_base_vs_ducktalk_local.py report --base base --tuned ducktalk
Outputs go to results/local_<label>__handwritten.jsonl and results/local_before_after.json.
"""
import os, sys, ast, json, argparse, datetime, decimal
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "demo"))


def load_handwritten():
    """Read HANDWRITTEN = [...] and HANDWRITTEN += [...] from script 01 without running it."""
    src = open(os.path.join(HERE, "01_data_train_eval_kaggle.py"), encoding="utf-8").read()
    items = []
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "HANDWRITTEN" for t in node.targets):
            items += ast.literal_eval(node.value)
        elif isinstance(node, ast.AugAssign) and getattr(node.target, "id", "") == "HANDWRITTEN":
            items += ast.literal_eval(node.value)
    return items


def nv(v):
    if v is None or isinstance(v, bool): return v
    if isinstance(v, (int, float, decimal.Decimal)): return round(float(v), 2)
    if isinstance(v, (datetime.date, datetime.datetime)): return v.isoformat()[:10]
    return str(v).strip()

def same_rows(g, p):
    return Counter(tuple(nv(v) for v in r) for r in g) == Counter(tuple(nv(v) for v in r) for r in p)

def lang_of(q):
    import re
    return "ur" if re.search(r"\b(ka|ki|ke|mein|kitn|kis|kin|hai|se)\b", q.lower()) else "en"


def cmd_run(a):
    import app_local as app
    app.LLAMA_URL = a.url
    if not app.server_ok():
        sys.exit(f"llama-server is not reachable at {a.url}")
    import glob
    app.load_csvs(sorted(glob.glob(os.path.join(app.DEMO_CSV_DIR, "*.csv"))))
    gloss = app.default_glossary()
    out_path = os.path.join(ROOT, "results", f"local_{a.label}__handwritten.jsonl")
    done = {}
    if os.path.exists(out_path) and not a.restart:        # resume after an interruption
        for line in open(out_path, encoding="utf-8"):
            r = json.loads(line); done[r["question"]] = r
    qs = load_handwritten()
    print(f"{len(qs)} hand-written questions, {len(done)} already done, model label = {a.label}")
    app.warm_up()
    rows = []
    with open(out_path, "w", encoding="utf-8") as fo:
        for i, (q, gold_sql) in enumerate(qs, 1):
            if q in done:
                r = done[q]
            else:
                gold, gerr = app.run_sql(gold_sql)
                if gerr or gold is None or gold.empty:        # gold must run and be non-empty on the demo CSVs
                    print(f"[{i}] SKIP (gold problem on demo CSVs): {q} :: {gerr}")
                    continue
                msgs = [{"role": "system", "content": app.SYSTEM},
                        {"role": "user", "content": app.build_user(q, gloss)}]
                raw, n_tok, secs, tps = app.generate(msgs, max_new_tokens=300)
                sql = app.extract_sql(raw)
                pred, err = app.run_sql(sql)
                ex = bool(err is None and same_rows(gold.values.tolist(), pred.values.tolist()))
                r = dict(question=q, lang=lang_of(q), gold_sql=gold_sql, pred_sql=sql, valid=err is None,
                         error=err, ex=ex, tokens=n_tok, secs=round(secs, 1), gen_tok_s=round(tps, 2))
            rows.append(r)
            fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush()
            print(f"[{i}/{len(qs)}] {'OK ' if r['ex'] else 'BAD'} {r['gen_tok_s']:>5} tok/s  {q[:70]}")
    print_summary(a.label, rows)


def summarize(rows):
    def pct(sub, key): return round(100 * sum(r[key] for r in sub) / len(sub), 1) if sub else None
    by = lambda l: [r for r in rows if r["lang"] == l]
    return dict(n=len(rows), ex_pct=pct(rows, "ex"), valid_pct=pct(rows, "valid"),
                ex_ur_pct=pct(by("ur"), "ex"), n_ur=len(by("ur")), ex_en_pct=pct(by("en"), "ex"), n_en=len(by("en")),
                median_gen_tok_s=sorted(r["gen_tok_s"] for r in rows)[len(rows) // 2] if rows else None)

def print_summary(label, rows):
    print(f"\n== {label}: {json.dumps(summarize(rows))}")


def read_rows(label):
    return [json.loads(l) for l in open(os.path.join(ROOT, "results", f"local_{label}__handwritten.jsonl"), encoding="utf-8")]

def cmd_report(a):
    base, tuned = read_rows(a.base), read_rows(a.tuned)
    tb = {r["question"]: r for r in tuned}
    pairs = [(b, tb[b["question"]]) for b in base if b["question"] in tb]
    wins = [(b, t) for b, t in pairs if t["ex"] and not b["ex"]]
    losses = [(b, t) for b, t in pairs if b["ex"] and not t["ex"]]
    report = dict(base=summarize([b for b, _ in pairs]), tuned=summarize([t for _, t in pairs]),
                  tuned_right_base_wrong=len(wins), base_right_tuned_wrong=len(losses),
                  examples_tuned_right_base_wrong=[dict(question=b["question"], lang=b["lang"], base_sql=b["pred_sql"],
                                                        base_error=b["error"], tuned_sql=t["pred_sql"], gold_sql=b["gold_sql"])
                                                   for b, t in wins],
                  examples_base_right_tuned_wrong=[dict(question=b["question"], lang=b["lang"], base_sql=b["pred_sql"],
                                                        tuned_sql=t["pred_sql"], gold_sql=b["gold_sql"]) for b, t in losses])
    path = os.path.join(ROOT, "results", "local_before_after.json")
    json.dump(report, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps({k: report[k] for k in ("base", "tuned", "tuned_right_base_wrong", "base_right_tuned_wrong")}, indent=2))
    print("saved", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--label", required=True); r.add_argument("--url", default="http://127.0.0.1:8080")
    r.add_argument("--restart", action="store_true", help="ignore a previous partial run")
    r.set_defaults(fn=cmd_run)
    p = sub.add_parser("report"); p.add_argument("--base", default="base"); p.add_argument("--tuned", default="ducktalk")
    p.set_defaults(fn=cmd_report)
    a = ap.parse_args(); a.fn(a)
