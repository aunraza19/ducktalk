"""Runs ONE query in its own process: `python -m ducktalk.query_worker <db_path> <memory_limit> <max_rows>`, SQL on stdin.

Why a separate process: DuckDB's interrupt is only best-effort (some single-operator queries, e.g. building a
100-million-element list, ignore it for minutes). A child process can be killed, so the time limit is a guarantee.
The database is opened read-only with file/network access off and the configuration locked (same as the API process).
Prints one JSON object on stdout: {"ok": true, "columns", "rows", "truncated"} or {"ok": false, "error"}.
"""
import json
import sys

import duckdb

from .jsonsafe import jsonable


def main(argv: list[str]) -> int:
    db_path, memory_limit, max_rows = argv[1], argv[2], int(argv[3])
    sql = sys.stdin.read()
    try:
        con = duckdb.connect(db_path, read_only=True,
                             config={"enable_external_access": False, "memory_limit": memory_limit,
                                     "lock_configuration": True})
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchmany(max_rows + 1)
        out = {"ok": True, "columns": cols, "truncated": len(rows) > max_rows,
               "rows": [[jsonable(v) for v in r] for r in rows[:max_rows]]}
    except duckdb.Error as e:
        out = {"ok": False, "error": str(e).splitlines()[0][:300]}
    sys.stdout.write(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
