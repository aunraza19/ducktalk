"""Regression guard for the data and the scoring code: every hand-checked gold query must pass the SQL guard, run on the
bundled demo data and return rows. Also tests the execution-accuracy comparison used to score the model."""
import pytest

from ducktalk.gold import language_of, load_handwritten, same_rows
from ducktalk.sql_guard import validate

GOLD = load_handwritten()


def test_there_are_38_gold_questions_in_two_languages():
    assert len(GOLD) == 38
    langs = [language_of(q) for q, _ in GOLD]
    assert langs.count("ur") == 20 and langs.count("en") == 18          # matches the published 20 / 18 split


@pytest.mark.parametrize("question,sql", GOLD, ids=[f"q{i + 1:02d}" for i in range(len(GOLD))])
def test_gold_query_runs_on_demo_data(demo_ws, question, sql):
    assert validate(sql) == sql                                         # the guard must never block a legitimate answer
    result = demo_ws.run(sql)
    assert result.n_rows > 0, f"empty gold answer for: {question}"


class TestSameRows:
    def test_order_insensitive(self):
        assert same_rows([[1, "a"], [2, "b"]], [[2, "b"], [1, "a"]])

    def test_numbers_rounded_to_two_decimals(self):
        assert same_rows([[1.0049]], [[1.0]])
        assert not same_rows([[1.0]], [[1.02]])

    def test_int_and_float_equal(self):
        assert same_rows([[3]], [[3.0]])

    def test_different_row_count_or_values(self):
        assert not same_rows([[1]], [[1], [1]])
        assert not same_rows([["a"]], [["b"]])

    def test_extra_column_is_wrong(self):
        assert not same_rows([[1]], [[1, 2]])
