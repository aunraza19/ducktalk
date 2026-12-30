"""The data side: a Workspace owns the user's CSV files and an in-memory, locked-down DuckDB built from them.

Why rebuild on every change: the database the model's SQL runs on is opened read-only, with file/network access
off and the configuration locked, so it can never modify data, read other files or reach the network. Such a
database cannot load another file. So the workspace keeps the CSVs and rebuilds a fresh locked database whenever a
table is added or removed.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import duckdb

from . import config, prompts
from .jsonsafe import jsonable as _jsonable
from .schema_builder import build_schema, fix_text_dates, table_name_from_filename, unique_names


class WorkspaceError(Exception):
    """A user-facing problem with the data (bad CSV, too many tables, unknown table...)."""


class QueryError(Exception):
    """DuckDB rejected or could not finish a query. The message is safe to show and to feed back to the model."""


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list]
    n_rows: int
    truncated: bool
    secs: float


@dataclass
class _Built:
    con: object
    schema: str
    info: list[dict] = field(default_factory=list)
    path: Path | None = None                                              # the scratch database file


_PACKAGE_PARENT = Path(__file__).resolve().parent.parent          # so `-m ducktalk.query_worker` resolves


def _qi(name: str) -> str:
    """Quote an identifier for SQL."""
    return '"' + name.replace('"', '""') + '"'


class Workspace:
    def __init__(self, max_rows: int = config.MAX_RESULT_ROWS, timeout: float = config.QUERY_TIMEOUT_S,
                 max_tables: int = config.MAX_TABLES, demo_dir: Path = config.DEMO_DIR):
        self.max_rows, self.timeout, self.max_tables = max_rows, timeout, max_tables
        self.demo_dir = Path(demo_dir)
        self._workdir = Path(tempfile.mkdtemp(prefix="ducktalk_"))        # private copies of uploaded CSVs
        self._files: dict[str, Path] = {}                                 # table name -> csv path
        self._built: _Built | None = None
        self._db_counter = 0
        self._lock = threading.RLock()
        self._history: list[str] = []                                     # recent successful questions for THIS data
        self._last_turn: tuple[str, str] | None = None                    # (question, SQL) of the last success, for follow-ups
        self.generation = 0                                               # bumped whenever the data changes

    # ------------------------------------------------------------------ state
    @property
    def schema(self) -> str:
        return self._built.schema if self._built else ""

    @property
    def is_demo(self) -> bool:
        return bool(self._files) and all(p.parent == self.demo_dir for p in self._files.values()) \
            and sorted(self._files) == self.demo_table_names()

    @property
    def default_glossary(self) -> str:
        return prompts.DEMO_GLOSSARY if self.is_demo else ""

    def demo_table_names(self) -> list[str]:
        return sorted(p.stem for p in self.demo_dir.glob("*.csv")) if self.demo_dir.is_dir() else []

    def tables(self) -> list[dict]:
        return list(self._built.info) if self._built else []

    def has_data(self) -> bool:
        return self._built is not None and bool(self._files)

    # ------------------------------------------------------------------ building
    def _build(self, files: dict[str, Path]) -> _Built:
        """Load the CSVs into a scratch database file, then reopen it READ-ONLY with file/network access off and the
        configuration locked. Layer 2 of the safety design: even if the SQL guard were bypassed, SQL could neither
        modify the data nor read other files."""
        self._db_counter += 1
        db_path = self._workdir / f"db_{self._db_counter}.duckdb"
        con = duckdb.connect(str(db_path))
        info = []
        try:
            for name, path in files.items():
                p = str(path)
                try:
                    cols = [d[0] for d in con.execute("SELECT * FROM read_csv_auto(?) LIMIT 0", [p]).description]
                    new = unique_names(cols)
                    sel = ", ".join(f"{_qi(o)} AS {_qi(n)}" for o, n in zip(cols, new))
                    con.execute(f"CREATE TABLE {_qi(name)} AS SELECT {sel} FROM read_csv_auto(?)", [p])
                except duckdb.Error as e:
                    raise WorkspaceError(f"Could not read '{name}.csv': {str(e).splitlines()[0][:200]}") from e
                n_rows = con.execute(f"SELECT COUNT(*) FROM {_qi(name)}").fetchone()[0]
                if n_rows == 0:
                    raise WorkspaceError(f"'{name}.csv' has no data rows.")
                fix_text_dates(con, name)
            for name in files:
                n_rows = con.execute(f"SELECT COUNT(*) FROM {_qi(name)}").fetchone()[0]
                cols = [{"name": c[0], "type": c[1]} for c in con.execute(f"DESCRIBE {_qi(name)}").fetchall()]
                info.append({"name": name, "rows": n_rows, "columns": cols})
            schema, _ = build_schema(con) if files else ("", [])
            demo = sorted(files) == self.demo_table_names() and all(p.parent == self.demo_dir for p in files.values())
            if demo:                                                      # exact text the model was evaluated on
                schema = prompts.DEMO_SCHEMA
            con.close()
            ro = duckdb.connect(str(db_path), read_only=True,
                                config={"enable_external_access": False, "memory_limit": config.DUCKDB_MEMORY_LIMIT,
                                        "lock_configuration": True})
            return _Built(ro, schema, info, db_path)
        except Exception:
            try:
                con.close()
            except Exception:
                pass
            db_path.unlink(missing_ok=True)
            raise

    def _swap(self, files: dict[str, Path]):
        built = self._build(files) if files else None
        with self._lock:
            old, self._built, self._files = self._built, built, files
            self._history, self._last_turn = [], None
            self.generation += 1                                          # a new data set starts a fresh conversation
        if old is not None:
            try:
                old.con.close()
            except Exception:
                pass
            old.path.unlink(missing_ok=True) if old.path else None

    # ------------------------------------------------------------------ recent questions
    @property
    def history(self) -> list[str]:
        with self._lock:
            return list(self._history)

    @property
    def last_turn(self) -> tuple[str, str] | None:
        with self._lock:
            return self._last_turn

    def remember(self, question: str, generation: int, sql: str = "", keep: int = 8) -> None:
        """Remember a question that worked (and its SQL, for follow-ups), unless the data changed while it was answered."""
        with self._lock:
            if generation == self.generation:
                self._history = [question] + [q for q in self._history if q != question][: keep - 1]
                if sql:
                    self._last_turn = (question, sql)

    def forget(self) -> None:
        with self._lock:
            self._history, self._last_turn = [], None

    # ------------------------------------------------------------------ mutations
    def load_demo(self) -> list[dict]:
        names = self.demo_table_names()
        if not names:
            raise WorkspaceError("Demo data folder not found.")
        self._swap({n: self.demo_dir / f"{n}.csv" for n in names})
        return self.tables()

    def add_csv(self, filename: str, data: bytes) -> str:
        """Store an uploaded CSV, rebuild the database, return the table name. Rolls back if the CSV is unusable."""
        name = table_name_from_filename(filename)
        with self._lock:
            if name not in self._files and len(self._files) >= self.max_tables:
                raise WorkspaceError(f"At most {self.max_tables} tables can be loaded. Remove one first.")
            files = dict(self._files)
        path = self._workdir / f"{name}.csv"
        previous = path.read_bytes() if path.exists() else None
        path.write_bytes(data)
        files[name] = path
        try:
            self._swap(files)
        except Exception:
            if previous is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(previous)
            raise
        return name

    def remove(self, name: str):
        with self._lock:
            if name not in self._files:
                raise WorkspaceError(f"Unknown table '{name}'.")
            files = {k: v for k, v in self._files.items() if k != name}
        self._swap(files)
        (self._workdir / f"{name}.csv").unlink(missing_ok=True)

    def reset(self):
        self._swap({})
        for f in self._workdir.glob("*.csv"):
            f.unlink(missing_ok=True)

    def close(self):
        try:
            self._swap({})
        finally:
            shutil.rmtree(self._workdir, ignore_errors=True)

    # ------------------------------------------------------------------ reads
    def preview(self, name: str, n: int = 20) -> dict:
        with self._lock:
            built = self._built
            known = name in self._files
        if not known or built is None:
            raise WorkspaceError(f"Unknown table '{name}'.")
        cur = built.con.cursor()
        cur.execute(f"SELECT * FROM {_qi(name)} LIMIT {int(max(1, min(n, 100)))}")
        return {"columns": [d[0] for d in cur.description], "rows": [[_jsonable(v) for v in r] for r in cur.fetchall()]}

    def run(self, sql: str) -> QueryResult:
        """Run one (already guarded) query in a child process with a hard time limit and a row cap.

        A child process is used because DuckDB's interrupt cannot stop every query; killing the process always can.
        Costs ~0.7 s of start-up per query, small next to the 6-40 s the model needs to write the SQL."""
        with self._lock:
            built = self._built
        if built is None:
            raise QueryError("No data is loaded. Load the demo data or upload a CSV first.")
        cmd = [sys.executable, "-m", "ducktalk.query_worker", str(built.path), config.DUCKDB_MEMORY_LIMIT,
               str(self.max_rows)]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        t0 = time.time()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                cwd=str(_PACKAGE_PARENT), creationflags=flags)
        try:
            out, _err = proc.communicate(sql.encode("utf-8"), timeout=self.timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise QueryError(f"The query took longer than {self.timeout:g} seconds and was stopped.") from None
        try:
            msg = json.loads(out.decode("utf-8"))
        except ValueError:                                                # worker died: out of memory, killed...
            raise QueryError("The query was stopped (it most likely ran out of memory).") from None
        if not msg["ok"]:
            raise QueryError(msg["error"])
        return QueryResult(msg["columns"], msg["rows"], len(msg["rows"]), msg["truncated"], time.time() - t0)
