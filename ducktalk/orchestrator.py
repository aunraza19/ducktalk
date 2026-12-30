"""One question, end to end: prompt -> model -> extract SQL -> guard -> execute -> (retry with the error).

`ask()` is a generator of plain-dict events, so the web layer can stream them and tests can read them:
  context  {previous_question}             the previous question is being used because this one is a follow-up
  attempt  {n, retry}                      a model call is starting (retry=True after a failed attempt)
  token    {text}                          a chunk of the model's reply, as it is generated
  sql      {sql, attempt}                  the cleaned SQL of this attempt
  error    {stage, message, attempt, will_retry}   stage: model | guard | execute | input
  result   {columns, rows, n_rows, truncated, attempt}
  done     {ok, attempts, self_corrected, secs, tokens, tok_s}
"""
import re
import time
from typing import Iterator

from . import config, prompts
from .executor import QueryError, Workspace
from .llm_client import LLM
from .sql_guard import GuardError, extract_sql, referenced_tables, validate

RETRY_AFTER_EXEC_ERROR = ("That query failed in DuckDB:\n{err}\nFix it. Use only columns that exist in each table of the "
                          "schema above. Reply with the corrected DuckDB SQL query only.")
RETRY_AFTER_GUARD = ("That query was rejected: {err}\nReply with ONE read-only DuckDB SELECT query only, "
                     "using only the tables and columns in the schema above.")

# Messages that are not questions at all. Matched as a whole (every word must be small talk), so a real short
# question such as "Total sales?" is never blocked. The model was trained to always write SQL, so without this
# a bare "ok" would get made-up SQL.
_SMALL_WORDS = set("""ok okay k acha accha achha theek thik hai haan han ji jee nahi nai no yes yep nope hi hello hey salam
    salaam assalam assalamualaikum aoa alaikum o thanks thank you thx shukriya shukria bye khuda hafiz hmm hm hmmm cool nice
    good great fine sure alright all right lol haha wow help kya haal kaise ho how are who what is your name""".split())


def is_small_talk(question: str) -> bool:
    if not any(c.isalpha() for c in question):                       # "???", "123", "..."
        return True
    words = re.findall(r"\w+", question.lower())
    return len(words) <= 5 and all(w in _SMALL_WORDS for w in words)


# Follow-up detection: a SHORT question that leans on the previous one ("aur Lahore?", "kisne kye hen", "only the
# Cancelled ones"). Deliberately narrow; a complete question never needs the previous turn.
_FOLLOWUP_ANYWHERE = set("""kisne unme unmein unmen inme inmein isme isme usme usmein unka unki unke uska uski uske inka inki
    inke iska iski iske us un wahi same those them their these""".split())
_FOLLOWUP_FIRST = set("aur phir ab and also only sirf then".split())
_FOLLOWUP_PHRASES = ("what about", "how about", "kis ne", "kya hoga")
_FOLLOWUP_MAX_WORDS = 8


def looks_like_followup(question: str) -> bool:
    words = re.findall(r"\w+", question.lower())
    if not words or len(words) > _FOLLOWUP_MAX_WORDS:
        return False
    text = " ".join(words)
    return (words[0] in _FOLLOWUP_FIRST or any(w in _FOLLOWUP_ANYWHERE for w in words)
            or any(text.startswith(p) for p in _FOLLOWUP_PHRASES) or " kis ne " in f" {text} ")


def _not_about_data(workspace: Workspace) -> str:
    first = (workspace.tables() or [{"name": "your_table"}])[0]["name"]
    return f"Ask about the data you loaded, for example: \"How many rows are in {first}?\""


def _stops_here(sql: str, workspace: Workspace, attempt: int, repeated: bool) -> bool:
    """True when `sql` reads none of the loaded tables and a retry will not help. A query with no table at all can never
    answer a data question. An invented table name gets one retry (the DuckDB error may fix a typo), unless the model
    just repeats itself."""
    try:
        validate(sql)                                     # statements the guard rejects take the normal guard/retry path
    except GuardError:
        return False
    refs = referenced_tables(sql)
    if refs & {t["name"].lower() for t in workspace.tables()}:
        return False
    return not refs or attempt > 1 or repeated


def ask(question: str, workspace: Workspace, llm: LLM, glossary: str | None = None,
        max_attempts: int = config.MAX_ATTEMPTS) -> Iterator[dict]:
    t_all = time.time()
    tokens, tok_s = 0, 0.0

    def done(ok, attempts, corrected):
        return {"type": "done", "ok": ok, "attempts": attempts, "self_corrected": corrected,
                "secs": round(time.time() - t_all, 2), "tokens": tokens, "tok_s": round(tok_s, 2)}

    question = (question or "").strip()
    if not question:
        yield {"type": "error", "stage": "input", "message": "Type a question first.", "attempt": 0, "will_retry": False}
        yield done(False, 0, False)
        return
    if len(question) > 1000:
        yield {"type": "error", "stage": "input", "message": "The question is too long (max 1000 characters).",
               "attempt": 0, "will_retry": False}
        yield done(False, 0, False)
        return
    if not workspace.has_data():
        yield {"type": "error", "stage": "input", "message": "Load the demo data or upload a CSV file first.",
               "attempt": 0, "will_retry": False}
        yield done(False, 0, False)
        return
    if is_small_talk(question):                           # no point spending 10 s of model time on "ok" or "acha"
        yield {"type": "error", "stage": "input", "attempt": 0, "will_retry": False,
               "message": "That does not look like a question about your data. " + _not_about_data(workspace)}
        yield done(False, 0, False)
        return
    if not llm.healthy():
        yield {"type": "error", "stage": "model", "attempt": 0, "will_retry": False,
               "message": "The model server is not running. Start it with run.bat (or python run.py)."}
        yield done(False, 0, False)
        return

    if glossary is None:
        glossary = workspace.default_glossary
    previous = workspace.last_turn if looks_like_followup(question) else None
    if previous:
        yield {"type": "context", "previous_question": previous[0]}
    base = prompts.build_messages(workspace.schema, question, glossary, previous)
    messages, tried = base, set()
    attempts = 0
    for i in range(max_attempts):
        attempts = i + 1
        yield {"type": "attempt", "n": attempts, "retry": i > 0}
        raw = ""
        try:                                              # first try is greedy, retries are sampled to escape a loop
            for kind, value in llm.stream(messages, max_tokens=config.MAX_NEW_TOKENS, sample=i > 0):
                if kind == "token":
                    yield {"type": "token", "text": value}
                else:
                    raw, tokens, tok_s = value.text, tokens + value.tokens, value.tok_s
        except Exception as e:                            # connection dropped, timeout, server crashed
            yield {"type": "error", "stage": "model", "attempt": attempts, "will_retry": False,
                   "message": f"The model server failed: {str(e)[:200]}"}
            yield done(False, attempts, False)
            return

        sql = extract_sql(raw)
        yield {"type": "sql", "sql": sql, "attempt": attempts}
        if sql and _stops_here(sql, workspace, attempts, repeated=sql in tried):
            # The SQL reads none of the loaded tables ("SELECT 1", or an invented table that the model keeps using), so
            # the question is not about this data. Stop instead of retrying.
            yield {"type": "error", "stage": "input", "attempt": attempts, "will_retry": False,
                   "message": "I could not connect this question to your tables. " + _not_about_data(workspace)}
            yield done(False, attempts, False)
            return
        if sql in tried:                                  # same SQL again would fail the same way
            will_retry = attempts < max_attempts
            yield {"type": "error", "stage": "execute", "attempt": attempts, "will_retry": will_retry,
                   "message": "The model repeated a query that already failed."}
            continue
        tried.add(sql)

        try:
            validate(sql)
            result = workspace.run(sql)
        except GuardError as e:
            err, template, stage = str(e), RETRY_AFTER_GUARD, "guard"
        except QueryError as e:
            err, template, stage = str(e), RETRY_AFTER_EXEC_ERROR, "execute"
        else:
            yield {"type": "result", "columns": result.columns, "rows": result.rows, "n_rows": result.n_rows,
                   "truncated": result.truncated, "attempt": attempts}
            yield done(True, attempts, attempts > 1)
            return

        will_retry = attempts < max_attempts
        yield {"type": "error", "stage": stage, "message": err, "attempt": attempts, "will_retry": will_retry}
        messages = base + [{"role": "assistant", "content": sql or "(no SQL)"},
                           {"role": "user", "content": template.format(err=err)}]
    yield done(False, attempts, False)
