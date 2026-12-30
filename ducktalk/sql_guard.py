"""Safety layer between the model and the database.

Rule: the model may only run ONE read-only SELECT. We ask DuckDB's own parser what each statement is, instead of
matching text with a regex, so tricks such as `WITH x AS (...) INSERT ...`, comments, or `SELECT 1; DROP ...`
are classified correctly. This is the first of two layers: the executor also locks DuckDB's file/network access.
"""
import re

import duckdb


def referenced_tables(sql: str) -> set[str]:
    """Lower-cased names of the tables a query reads (CTE names excluded; table functions like range() are not tables)."""
    try:
        return {t.lower() for t in duckdb.connect().get_table_names(sql)}
    except duckdb.Error:
        return set()


class GuardError(ValueError):
    """The generated SQL is not allowed to run."""


_parser = duckdb.connect(":memory:")                       # used only for parsing; never holds any data
_DANGEROUS_START = re.compile(
    r"^\s*(INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|COPY|ATTACH|DETACH|PRAGMA|SET|INSTALL|LOAD|CALL|EXPORT|IMPORT|"
    r"TRUNCATE|VACUUM|CHECKPOINT|EXPLAIN|DESCRIBE|SHOW|USE)\b", re.I)


def extract_sql(text: str) -> str:
    """Pull the SQL out of a model reply: drop <think> blocks and ``` fences, skip leading prose, keep the first
    statement. Statements that start with a non-SELECT keyword are returned untouched so the guard can reject them."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)
    if m:
        text = m.group(1)
    if not _DANGEROUS_START.match(text):
        m = re.search(r"\b(WITH|SELECT|FROM)\b", text, flags=re.I)
        if m:
            text = text[m.start():]
    try:                                                   # keep only the first statement; ';' inside strings is safe
        stmts = _parser.cursor().extract_statements(text)
        if stmts:
            text = stmts[0].query
    except duckdb.Error:
        text = text.split(";")[0]
    return " ".join(text.split()).rstrip(";").strip()


def validate(sql: str) -> str:
    """Return the SQL if it is a single SELECT, otherwise raise GuardError. Syntax errors are NOT guard errors:
    unparseable SQL cannot run, and DuckDB's own error message is the best feedback for the model's retry."""
    if not sql or not sql.strip():
        raise GuardError("The model did not return any SQL.")
    try:
        stmts = _parser.cursor().extract_statements(sql)
    except duckdb.Error:
        return sql
    if len(stmts) != 1:
        raise GuardError(f"Exactly one SQL statement is allowed, got {len(stmts)}.")
    kind = stmts[0].type.name
    if kind != "SELECT":
        raise GuardError(f"Only read-only SELECT queries are allowed; this is a {kind} statement.")
    return sql
