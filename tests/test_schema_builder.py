import duckdb
import pytest

from ducktalk import prompts
from ducktalk.schema_builder import (build_schema, clean_identifier, fix_text_dates, norm_type,
                                     table_name_from_filename, unique_names)


@pytest.mark.parametrize("raw,expected", [
    ("Total Amount", "total_amount"), ("price.usd", "price_usd"), ("  Name  ", "name"),
    ("2026 sales", "t_2026_sales"), ("", "t_"), ("a--b", "a_b"), ("Ünïcode!", "n_code"),
])
def test_clean_identifier(raw, expected):
    assert clean_identifier(raw) == expected


def test_dots_in_column_names_are_not_treated_as_extensions():
    # the first version used splitext on column names, so 'price.usd' silently became 'price'
    assert clean_identifier("price.usd") == "price_usd"


def test_table_name_from_filename():
    assert table_name_from_filename("C:/data/Sales 2026.csv") == "sales_2026"
    assert table_name_from_filename("2026.csv") == "t_2026"


def test_unique_names_keeps_colliding_columns():
    assert unique_names(["A b", "A_b", "a b"]) == ["a_b", "a_b_2", "a_b_3"]


@pytest.mark.parametrize("raw,expected", [("BIGINT", "INTEGER"), ("DECIMAL(18,3)", "DOUBLE"), ("FLOAT", "DOUBLE"),
                                          ("VARCHAR", "VARCHAR"), ("DATE", "DATE"), ("INTERVAL", "INTERVAL")])
def test_norm_type(raw, expected):
    assert norm_type(raw) == expected


def test_text_dates_become_real_dates():
    con = duckdb.connect()
    con.execute("CREATE TABLE t AS SELECT * FROM (VALUES ('10/3/2019 15:03'), ('11/4/2019 16:04'), ('12/5/2019 17:05')) v(d)")
    assert fix_text_dates(con, "t")
    assert con.execute("DESCRIBE t").fetchall()[0][1] == "TIMESTAMP"


def test_plain_text_columns_are_left_alone():
    con = duckdb.connect()
    con.execute("CREATE TABLE t AS SELECT * FROM (VALUES ('apple'), ('pear')) v(name)")
    assert fix_text_dates(con, "t") == []
    assert con.execute("DESCRIBE t").fetchall()[0][1] == "VARCHAR"


def test_schema_guesses_keys_and_orders_dimensions_first():
    con = duckdb.connect()
    con.execute("CREATE TABLE city AS SELECT * FROM (VALUES (1, 'Karachi'), (2, 'Lahore')) v(city_id, city_name)")
    con.execute("CREATE TABLE sales AS SELECT * FROM (VALUES (1, 1, 10.5), (2, 1, 20.0), (3, 2, 5.0)) v(sale_id, city_id, amount)")
    schema, order = build_schema(con)
    assert order == ["city", "sales"]
    assert "city_id INTEGER PRIMARY KEY" in schema
    assert "city_id INTEGER REFERENCES city(city_id)" in schema
    assert "city_name VARCHAR  -- e.g. Karachi, Lahore" in schema     # ties are broken alphabetically: deterministic prompt
    assert "amount DOUBLE" in schema


def test_schema_text_is_deterministic():
    con = duckdb.connect()
    con.execute("CREATE TABLE c AS SELECT * FROM (VALUES (1,'b'),(2,'a'),(3,'c'),(4,'d')) v(city_id, city_name)")
    assert len({build_schema(con)[0] for _ in range(5)}) == 1


def test_low_cardinality_text_gets_a_value_hint_but_rows_are_not_exposed():
    con = duckdb.connect()
    con.execute("CREATE TABLE p AS SELECT * FROM (VALUES (1,'cash'),(2,'cheque'),(3,'cash')) v(pay_id, mode)")
    schema, _ = build_schema(con)
    assert "-- one of: cash, cheque" in schema
    assert "3" not in schema.replace("pay_id", "")      # no row values leak, only category labels


def test_demo_schema_text_matches_what_the_model_was_tested_on(demo_ws):
    # the auto-built schema should be structurally the same as the frozen DEMO_SCHEMA (the frozen one is what is sent)
    con = duckdb.connect()
    for p in sorted((demo_ws.demo_dir).glob("*.csv")):
        con.execute(f'CREATE TABLE "{p.stem}" AS SELECT * FROM read_csv_auto(?)', [str(p)])
    built, _ = build_schema(con)

    def structure(schema):          # same tables, columns, types and keys; ignore table order and the value-hint comments
        return sorted("\n".join(l.split("--")[0].rstrip() for l in block.splitlines())
                      for block in schema.split("CREATE TABLE ") if block.strip())

    assert structure(built) == structure(prompts.DEMO_SCHEMA)
