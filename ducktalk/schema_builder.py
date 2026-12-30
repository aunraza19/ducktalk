"""Turn loaded tables into the CREATE TABLE text the model was trained on, and tidy raw CSV data."""
import os
import re

TYPE_MAP = {"BIGINT": "INTEGER", "INTEGER": "INTEGER", "HUGEINT": "INTEGER", "SMALLINT": "INTEGER", "TINYINT": "INTEGER",
            "UBIGINT": "INTEGER", "UINTEGER": "INTEGER", "DOUBLE": "DOUBLE", "FLOAT": "DOUBLE", "REAL": "DOUBLE",
            "DATE": "DATE", "TIMESTAMP": "TIMESTAMP", "BOOLEAN": "BOOLEAN", "VARCHAR": "VARCHAR"}

DATE_FORMATS = ["%m/%d/%Y %H:%M", "%d/%m/%Y %H:%M", "%m/%d/%Y %H:%M:%S", "%d/%m/%Y %H:%M:%S",
                "%m/%d/%Y", "%d/%m/%Y", "%d-%m-%Y", "%d-%m-%Y %H:%M", "%Y/%m/%d", "%d.%m.%Y", "%d-%b-%Y", "%b %d, %Y"]


def clean_identifier(s: str) -> str:
    """Make a safe lower-case SQL identifier: letters, digits, underscores; never starts with a digit."""
    s = re.sub(r"[^0-9a-zA-Z_]+", "_", str(s).strip()).strip("_").lower()
    return ("t_" + s) if (not s or s[0].isdigit()) else s


def table_name_from_filename(filename: str) -> str:
    return clean_identifier(os.path.splitext(os.path.basename(str(filename)))[0])


def unique_names(names: list[str]) -> list[str]:
    """Cleaned names can collide ('A b' and 'A_b'): add _2, _3 ... so no column is lost."""
    seen: dict[str, int] = {}
    out = []
    for n in names:
        c = clean_identifier(n)
        if c in seen:
            seen[c] += 1
            c = f"{c}_{seen[c]}"
        else:
            seen[c] = 1
        out.append(c)
    return out


def norm_type(t: str) -> str:
    t = t.upper()
    if t.startswith("DECIMAL"):
        return "DOUBLE"
    return TYPE_MAP.get(t, t)


def fix_text_dates(con, table: str) -> list[str]:
    """Convert text columns such as '10/3/2019 15:03' into real DATE / TIMESTAMP columns. Returns what changed."""
    changed = []
    for c, typ, *_ in con.execute(f'DESCRIBE "{table}"').fetchall():
        if typ != "VARCHAR":
            continue
        n = con.execute(f'SELECT COUNT("{c}") FROM "{table}"').fetchone()[0]
        if not n:
            continue
        best, best_ok = None, 0
        for f in DATE_FORMATS:
            ok = con.execute(f"SELECT COUNT(TRY_STRPTIME(\"{c}\", '{f}')) FROM \"{table}\"").fetchone()[0]
            if ok > best_ok:
                best, best_ok = f, ok
        if best and best_ok >= 0.95 * n:
            new_t = "TIMESTAMP" if "%H" in best else "DATE"
            con.execute(f'ALTER TABLE "{table}" ALTER "{c}" TYPE {new_t} '
                        f'USING CAST(TRY_STRPTIME("{c}", \'{best}\') AS {new_t})')
            changed.append(f"{table}.{c}: text -> {new_t} ({best})")
    return changed


def build_schema(con) -> tuple[str, list[str]]:
    """CREATE TABLE text in the style the model was trained on (PK/FK guessed from *_id columns).
    Only column names, types and a few category values are exposed, never data rows. Returns (schema, table order)."""
    tables = [r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' ORDER BY table_name").fetchall()]
    cols = {t: [(c[0], norm_type(c[1])) for c in con.execute(f'DESCRIBE "{t}"').fetchall()] for t in tables}
    pk = {}
    for t in tables:
        c0 = cols[t][0][0]
        if c0.endswith("_id"):
            n, d = con.execute(f'SELECT COUNT(*), COUNT(DISTINCT "{c0}") FROM "{t}"').fetchone()
            if n == d:
                pk[t] = c0
    pk_owner = {c: t for t, c in pk.items()}
    refs = {t: {c: pk_owner[c] for c, _ in cols[t] if c in pk_owner and pk_owner[c] != t} for t in tables}
    order, seen = [], set()                              # referenced tables first (dimension -> fact)

    def visit(t):
        if t in seen:
            return
        seen.add(t)
        for r in refs[t].values():
            visit(r)
        order.append(t)

    for t in sorted(tables, key=lambda x: len(refs[x])):
        visit(t)
    out = []
    for t in order:
        body = []
        for i, (c, typ) in enumerate(cols[t]):
            if pk.get(t) == c:
                typ = "INTEGER PRIMARY KEY"
            elif c in refs[t]:
                typ = f"INTEGER REFERENCES {refs[t][c]}({c})"
            comment = ""
            if typ == "VARCHAR":
                n_dist = con.execute(f'SELECT COUNT(DISTINCT "{c}") FROM "{t}"').fetchone()[0]

                def top(k, c=c, t=t):
                    return [str(v[0]) for v in con.execute(
                        f'SELECT "{c}" FROM "{t}" WHERE "{c}" IS NOT NULL GROUP BY 1 ORDER BY COUNT(*) DESC, 1 ASC LIMIT {k}').fetchall()]

                if re.search(r"(city|district|town|location|region|area)_?name|^(city|district|town|location|region|area)$", c):
                    comment = "-- e.g. " + ", ".join(top(12))
                elif n_dist <= 12:
                    comment = "-- one of: " + ", ".join(sorted(top(12)))
            sep = "," if i < len(cols[t]) - 1 else ""
            body.append(f"  {c} {typ}{sep}" + (f"  {comment}" if comment else ""))
        out.append(f"CREATE TABLE {t} (\n" + "\n".join(body) + "\n);")
    return "\n".join(out), order
