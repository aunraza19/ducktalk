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
import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from ducktalk import config, prompts                      # noqa: E402
from ducktalk.executor import QueryError, Workspace       # noqa: E402
from ducktalk.gold import language_of, load_handwritten, same_rows   # noqa: E402
from ducktalk.llm_client import LlamaClient                # noqa: E402
from ducktalk.sql_guard import GuardError, extract_sql, validate     # noqa: E402


def cmd_run(a):
    llm = LlamaClient(a.url)
    if not llm.healthy():
        sys.exit(f"llama-server is not reachable at {a.url}")
    ws = Workspace()
    ws.load_demo()
    out_path = os.path.join(ROOT, "results", f"local_{a.label}__handwritten.jsonl")
    done = {}
    if os.path.exists(out_path) and not a.restart:        # resume after an interruption
        for line in open(out_path, encoding="utf-8"):
            r = json.loads(line)
            done[r["question"]] = r
    qs = load_handwritten()
    print(f"{len(qs)} hand-written questions, {len(done)} already done, model label = {a.label}")
    # warm-up: let the server read the schema once so timings are not skewed by the first prompt
    llm.chat(prompts.build_messages(ws.schema, "How many rows are there?", ws.default_glossary), max_tokens=8)
    rows = []
    with open(out_path, "w", encoding="utf-8") as fo:
        for i, (q, gold_sql) in enumerate(qs, 1):
            if q in done:
                r = done[q]
            else:
                try:
                    gold = ws.run(gold_sql)
                except QueryError as e:
                    print(f"[{i}] SKIP (gold problem on demo CSVs): {q} :: {e}")
                    continue
                if gold.n_rows == 0:
                    print(f"[{i}] SKIP (empty gold answer): {q}")
                    continue
                comp = llm.chat(prompts.build_messages(ws.schema, q, ws.default_glossary), max_tokens=300)
                sql = extract_sql(comp.text)
                err, pred_rows = None, []
                try:
                    validate(sql)
                    pred_rows = ws.run(sql).rows
                except (GuardError, QueryError) as e:
                    err = str(e)
                ex = err is None and same_rows(gold.rows, pred_rows)
                r = dict(question=q, lang=language_of(q), gold_sql=gold_sql, pred_sql=sql, valid=err is None,
                         error=err, ex=bool(ex), tokens=comp.tokens, secs=round(comp.secs, 1),
                         gen_tok_s=round(comp.tok_s, 2))
            rows.append(r)
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            fo.flush()
            print(f"[{i}/{len(qs)}] {'OK ' if r['ex'] else 'BAD'} {r['gen_tok_s']:>5} tok/s  {q[:70]}")
    ws.close()
    print_summary(a.label, rows)


def summarize(rows):
    def pct(sub, key):
        return round(100 * sum(r[key] for r in sub) / len(sub), 1) if sub else None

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
    r = sub.add_parser("run")
    r.add_argument("--label", required=True)
    r.add_argument("--url", default=config.LLAMA_URL)
    r.add_argument("--restart", action="store_true", help="ignore a previous partial run")
    r.set_defaults(fn=cmd_run)
    p = sub.add_parser("report")
    p.add_argument("--base", default="base")
    p.add_argument("--tuned", default="ducktalk")
    p.set_defaults(fn=cmd_report)
    a = ap.parse_args()
    a.fn(a)
