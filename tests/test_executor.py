import time

import duckdb
import pytest

from ducktalk import prompts
from ducktalk.executor import QueryError, Workspace, WorkspaceError

CSV_A = b"item_id,name,price\n1,pen,2.5\n2,book,10\n3,bag,30.25\n"


def test_demo_loads_five_tables_and_uses_the_frozen_schema(demo_ws):
    names = [t["name"] for t in demo_ws.tables()]
    assert sorted(names) == ["bookings", "districts", "fabrics", "receipts", "retailers"]
    assert demo_ws.schema == prompts.DEMO_SCHEMA
    assert demo_ws.is_demo and demo_ws.default_glossary == prompts.DEMO_GLOSSARY
    assert {t["name"]: t["rows"] for t in demo_ws.tables()}["bookings"] == 2200


def test_run_returns_columns_and_json_safe_rows(demo_ws):
    r = demo_ws.run("SELECT district_name, province FROM districts ORDER BY district_id LIMIT 2")
    assert r.columns == ["district_name", "province"]
    assert r.rows == [["Karachi", "Sindh"], ["Lahore", "Punjab"]]
    assert not r.truncated


def test_dates_are_serialised_as_text(demo_ws):
    r = demo_ws.run("SELECT start_date FROM retailers ORDER BY retailer_id LIMIT 1")
    assert r.rows == [["2026-01-04"]]


def test_row_cap_marks_truncation():
    w = Workspace(max_rows=5)
    try:
        w.add_csv("n.csv", ("n_id\n" + "\n".join(str(i) for i in range(50)) + "\n").encode())
        r = w.run("SELECT * FROM n")
        assert r.n_rows == 5 and r.truncated
    finally:
        w.close()


def test_upload_creates_table_and_cleans_names(ws):
    name = ws.add_csv("My Shop Items.csv", b"Item ID,Unit Price\n1,2.5\n2,3.5\n")
    assert name == "my_shop_items"
    t = ws.tables()[0]
    assert [c["name"] for c in t["columns"]] == ["item_id", "unit_price"]
    assert ws.run("SELECT SUM(unit_price) AS s FROM my_shop_items").rows == [[6.0]]
    assert not ws.is_demo and ws.default_glossary == ""


def test_colliding_column_names_are_kept(ws):
    ws.add_csv("c.csv", b"A b,A_b\n1,2\n")
    assert [c["name"] for c in ws.tables()[0]["columns"]] == ["a_b", "a_b_2"]


def test_adding_a_second_table_keeps_the_first(ws):
    ws.add_csv("a.csv", CSV_A)
    ws.add_csv("b.csv", b"x_id,y\n1,2\n")
    assert sorted(t["name"] for t in ws.tables()) == ["a", "b"]
    assert ws.run("SELECT COUNT(*) FROM a").rows == [[3]]


def test_remove_and_reset(ws):
    ws.add_csv("a.csv", CSV_A)
    ws.add_csv("b.csv", b"x_id,y\n1,2\n")
    ws.remove("a")
    assert [t["name"] for t in ws.tables()] == ["b"]
    with pytest.raises(WorkspaceError):
        ws.remove("a")
    ws.reset()
    assert ws.tables() == [] and not ws.has_data()


def test_bad_csv_is_rejected_and_previous_data_survives(ws):
    ws.add_csv("good.csv", CSV_A)
    with pytest.raises(WorkspaceError):
        ws.add_csv("empty.csv", b"a,b\n")                  # header only: no data rows
    assert [t["name"] for t in ws.tables()] == ["good"]
    assert ws.run("SELECT COUNT(*) FROM good").rows == [[3]]


def test_reuploading_the_same_name_replaces_the_table(ws):
    ws.add_csv("a.csv", CSV_A)
    ws.add_csv("a.csv", b"item_id,name\n9,only\n")
    assert ws.run("SELECT COUNT(*) FROM a").rows == [[1]]


def test_failed_replacement_restores_the_old_file(ws):
    ws.add_csv("a.csv", CSV_A)
    with pytest.raises(WorkspaceError):
        ws.add_csv("a.csv", b"x\n")
    assert ws.run("SELECT COUNT(*) FROM a").rows == [[3]]


def test_table_limit(ws):
    small = Workspace(max_tables=2)
    try:
        small.add_csv("a.csv", CSV_A)
        small.add_csv("b.csv", CSV_A)
        with pytest.raises(WorkspaceError):
            small.add_csv("c.csv", CSV_A)
        small.add_csv("a.csv", CSV_A)                      # replacing an existing table is still fine
    finally:
        small.close()


def test_preview(ws):
    ws.add_csv("a.csv", CSV_A)
    p = ws.preview("a", 2)
    assert p["columns"] == ["item_id", "name", "price"] and len(p["rows"]) == 2
    with pytest.raises(WorkspaceError):
        ws.preview("nope")


def test_sql_error_becomes_a_short_message(demo_ws):
    with pytest.raises(QueryError) as e:
        demo_ws.run("SELECT no_such_column FROM districts")
    assert "no_such_column" in str(e.value) and "\n" not in str(e.value)


def test_query_without_data():
    w = Workspace()
    try:
        with pytest.raises(QueryError):
            w.run("SELECT 1")
    finally:
        w.close()


# ---- the second safety layer: DuckDB itself is locked down, whatever the guard lets through ----
@pytest.mark.parametrize("sql", [
    "SELECT * FROM read_csv_auto('{path}')",
    "SELECT * FROM read_text('{path}')",
    "SELECT * FROM glob('*')",
    "SELECT * FROM read_csv_auto('http://example.com/a.csv')",
])
def test_file_and_network_access_is_blocked(demo_ws, sql):
    path = str(next(demo_ws.demo_dir.glob("*.csv"))).replace("\\", "/")
    with pytest.raises(QueryError):
        demo_ws.run(sql.format(path=path))


def test_configuration_cannot_be_unlocked_from_sql(demo_ws):
    with pytest.raises(QueryError):
        demo_ws.run("SELECT * FROM duckdb_settings() WHERE name = 'x'; SET enable_external_access = true")


def test_memory_limit_makes_a_runaway_query_fail_not_freeze(monkeypatch):
    from ducktalk import config
    monkeypatch.setattr(config, "DUCKDB_MEMORY_LIMIT", "100MB")
    w = Workspace()
    try:
        w.add_csv("n.csv", b"n_id\n1\n2\n")
        with pytest.raises(QueryError):
            w.run("SELECT string_agg(CAST(range AS VARCHAR), ',') FROM range(200000000)")
        assert w.run("SELECT COUNT(*) FROM n").rows == [[2]]
    finally:
        w.close()


def test_close_removes_temporary_files():
    w = Workspace()
    w.add_csv("a.csv", CSV_A)
    workdir = w._workdir
    assert any(workdir.iterdir())
    w.close()
    assert not workdir.exists()


def test_slow_query_is_stopped_by_the_timeout():
    w = Workspace(timeout=1)
    try:
        w.add_csv("n.csv", b"n_id\n1\n2\n")
        with pytest.raises(QueryError) as e:
            w.run("SELECT COUNT(*) FROM range(3000000000) a, range(3000000000) b")
        assert "longer than" in str(e.value)
        assert w.run("SELECT COUNT(*) FROM n").rows == [[2]]    # the workspace still works afterwards
    finally:
        w.close()


def test_timeout_is_a_hard_limit_even_for_queries_duckdb_cannot_interrupt():
    """Found by testing: `list(range(100000000))` ran for minutes past DuckDB's own interrupt. The child process is killed."""
    w = Workspace(timeout=3)
    try:
        w.add_csv("n.csv", b"n_id\n1\n2\n")
        t0 = time.time()
        with pytest.raises(QueryError) as e:
            w.run("SELECT list(range(1000000000))")
        assert "longer than" in str(e.value)
        assert time.time() - t0 < 6
        assert w.run("SELECT COUNT(*) FROM n").rows == [[2]]
    finally:
        w.close()


def test_huge_cells_are_cut_short(demo_ws):
    r = demo_ws.run("SELECT repeat('x', 5000000) AS big")
    assert len(r.rows[0][0]) < 20_000


@pytest.mark.parametrize("sql", [
    "DELETE FROM districts",
    "UPDATE districts SET province = 'x'",
    "INSERT INTO districts VALUES (99, 'x', 'y')",
    "DROP TABLE districts",
    "CREATE TABLE evil (a INT)",
    "ALTER TABLE districts ADD COLUMN z INT",
    "ATTACH 'other.db' AS o",
    "SET enable_external_access = true",
])
def test_database_is_read_only_even_if_the_guard_is_bypassed(demo_ws, sql):
    """Layer 2: these go straight to DuckDB (no guard) and must still fail without touching the data."""
    with pytest.raises(QueryError):
        demo_ws.run(sql)
    assert demo_ws.run("SELECT COUNT(*) FROM districts").rows == [[12]]
