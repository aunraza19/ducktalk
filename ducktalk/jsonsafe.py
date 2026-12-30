"""Turn DuckDB values into JSON-safe ones (shared by the API process and the query worker process)."""
import datetime
import decimal
import math

MAX_CELL_CHARS = 10_000                                                  # a single cell can't blow up the response


def jsonable(v):
    if v is None or isinstance(v, (bool, int)):
        return v
    if isinstance(v, str):
        return v if len(v) <= MAX_CELL_CHARS else v[:MAX_CELL_CHARS] + "…"
    if isinstance(v, float):
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, (datetime.datetime, datetime.date, datetime.time)):
        return v.isoformat(sep=" ") if isinstance(v, datetime.datetime) else v.isoformat()
    s = str(v)
    return s if len(s) <= MAX_CELL_CHARS else s[:MAX_CELL_CHARS] + "…"
