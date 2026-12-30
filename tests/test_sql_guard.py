import pytest

from ducktalk.sql_guard import GuardError, extract_sql, validate


@pytest.mark.parametrize("sql", [
    "SELECT 1",
    "select * from t where a = 1;",
    "WITH x AS (SELECT 1 AS a) SELECT * FROM x",
    "WITH a AS (SELECT 1), b AS (SELECT 2) SELECT * FROM a, b",
    "/* leading comment */ SELECT 1 -- trailing comment",
    "FROM t SELECT a",
    "SELECT 'a;b' AS s",                                     # a semicolon inside a string is not a second statement
])
def test_allows_single_select(sql):
    assert validate(sql) == sql


@pytest.mark.parametrize("sql", [
    "INSERT INTO t VALUES (1)",
    "UPDATE t SET a = 1",
    "DELETE FROM t",
    "DROP TABLE t",
    "CREATE TABLE x (a INT)",
    "ALTER TABLE t ADD COLUMN b INT",
    "COPY t TO 'out.csv'",
    "ATTACH 'other.db'",
    "INSTALL httpfs",
    "LOAD httpfs",
    "PRAGMA database_list",
    "SET enable_external_access = true",
    "EXPLAIN SELECT 1",
    "WITH x AS (SELECT 1) INSERT INTO t SELECT * FROM x",    # a CTE in front does not make it read-only
    "SELECT 1; DROP TABLE t",                                 # stacked statements
    "SELECT 1; SELECT 2",
])
def test_rejects_everything_else(sql):
    with pytest.raises(GuardError):
        validate(sql)


@pytest.mark.parametrize("sql", ["", "   ", None])
def test_rejects_empty(sql):
    with pytest.raises(GuardError):
        validate(sql)


def test_syntax_errors_pass_through_for_duckdb_to_explain():
    assert validate("SELEC 1") == "SELEC 1"                   # the retry loop shows DuckDB's own message to the model


class TestExtractSql:
    def test_plain(self):
        assert extract_sql("SELECT a FROM t") == "SELECT a FROM t"

    def test_markdown_fence(self):
        assert extract_sql("Here you go:\n```sql\nSELECT a\nFROM t;\n```\nHope it helps") == "SELECT a FROM t"

    def test_think_block_removed(self):
        assert extract_sql("<think>let me think about SELECT *</think>SELECT 1") == "SELECT 1"

    def test_leading_prose_skipped(self):
        assert extract_sql("The query is: SELECT COUNT(*) FROM t") == "SELECT COUNT(*) FROM t"

    def test_only_first_statement_kept(self):
        assert extract_sql("SELECT 1; SELECT 2;") == "SELECT 1"

    def test_semicolon_inside_string_kept(self):
        assert extract_sql("SELECT 'a;b' AS s") == "SELECT 'a;b' AS s"

    def test_whitespace_collapsed(self):
        assert extract_sql("SELECT   a,\n\n  b\tFROM   t") == "SELECT a, b FROM t"

    def test_destructive_statement_is_not_disguised_by_a_subselect(self):
        # The old regex would have skipped to the inner SELECT and silently run only that.
        sql = extract_sql("DELETE FROM t WHERE a IN (SELECT a FROM u)")
        assert sql.startswith("DELETE")
        with pytest.raises(GuardError):
            validate(sql)

    def test_empty_reply(self):
        assert extract_sql("") == ""
        assert extract_sql(None) == ""


class TestReferencedTables:
    def test_plain_join_cte_and_subquery(self):
        from ducktalk.sql_guard import referenced_tables
        assert referenced_tables("SELECT * FROM Shop_Orders") == {"shop_orders"}
        assert referenced_tables("SELECT a.x FROM t1 a JOIN t2 b ON a.id = b.id") == {"t1", "t2"}
        assert referenced_tables("WITH c AS (SELECT * FROM t1) SELECT * FROM c") == {"t1"}
        assert referenced_tables("SELECT (SELECT COUNT(*) FROM t1)") == {"t1"}

    def test_no_table(self):
        from ducktalk.sql_guard import referenced_tables
        assert referenced_tables("SELECT 1") == set()
        assert referenced_tables("SELECT * FROM range(5)") == set()
        assert referenced_tables("this is not sql") == set()
