from ducktalk import orchestrator, prompts


def run(question, ws, llm, **kw):
    return list(orchestrator.ask(question, ws, llm, **kw))


def types(events):
    return [e["type"] for e in events]


def last(events):
    return events[-1]


def test_happy_path_streams_tokens_then_result(demo_ws, fake_llm):
    llm = fake_llm(["SELECT COUNT(*) AS n FROM districts"])
    ev = run("how many districts?", demo_ws, llm)
    assert types(ev)[0] == "attempt" and ev[0]["retry"] is False
    assert "token" in types(ev)
    assert "".join(e["text"] for e in ev if e["type"] == "token") == "SELECT COUNT(*) AS n FROM districts"
    result = next(e for e in ev if e["type"] == "result")
    assert result["rows"] == [[12]] and result["columns"] == ["n"]
    assert last(ev)["type"] == "done" and last(ev)["ok"] and last(ev)["attempts"] == 1
    assert not last(ev)["self_corrected"] and last(ev)["tokens"] > 0 and last(ev)["tok_s"] == 10.0


def test_first_try_is_greedy_and_prompt_uses_schema_and_demo_glossary(demo_ws, fake_llm):
    llm = fake_llm(["SELECT 1"])
    run("q?", demo_ws, llm)
    call = llm.calls[0]
    assert call["sample"] is False
    user = call["messages"][1]["content"]
    assert user.startswith("### Schema\nCREATE TABLE districts") and "### Glossary" in user and user.endswith("### Question\nq?")
    assert call["messages"][0]["content"] == prompts.SYSTEM


def test_self_correction_feeds_the_duckdb_error_back(demo_ws, fake_llm):
    llm = fake_llm(["SELECT nope FROM districts", "SELECT COUNT(*) FROM districts"])
    ev = run("q", demo_ws, llm)
    err = next(e for e in ev if e["type"] == "error")
    assert err["stage"] == "execute" and err["will_retry"] and "nope" in err["message"]
    assert [e["retry"] for e in ev if e["type"] == "attempt"] == [False, True]
    assert llm.calls[1]["sample"] is True                              # retries are sampled
    retry_msgs = llm.calls[1]["messages"]
    assert retry_msgs[-2] == {"role": "assistant", "content": "SELECT nope FROM districts"}
    assert "nope" in retry_msgs[-1]["content"] and retry_msgs[-1]["role"] == "user"
    assert last(ev)["ok"] and last(ev)["attempts"] == 2 and last(ev)["self_corrected"]


def test_gives_up_after_max_attempts(demo_ws, fake_llm):
    llm = fake_llm(["SELECT a FROM districts", "SELECT b FROM districts", "SELECT c FROM districts"])
    ev = run("q", demo_ws, llm)
    errors = [e for e in ev if e["type"] == "error"]
    assert len(errors) == 3 and [e["will_retry"] for e in errors] == [True, True, False]
    assert last(ev)["ok"] is False and last(ev)["attempts"] == 3 and "result" not in types(ev)
    assert len(llm.calls) == 3


def test_max_attempts_is_configurable(demo_ws, fake_llm):
    llm = fake_llm(["SELECT a FROM districts", "SELECT b FROM districts"])
    ev = run("q", demo_ws, llm, max_attempts=1)
    assert len(llm.calls) == 1 and last(ev)["attempts"] == 1 and not last(ev)["ok"]


def test_repeated_identical_sql_is_not_executed_twice(demo_ws, fake_llm):
    llm = fake_llm(["SELECT a FROM districts", "SELECT a FROM districts", "SELECT COUNT(*) FROM districts"])
    ev = run("q", demo_ws, llm)
    msgs = [e["message"] for e in ev if e["type"] == "error"]
    assert any("repeated" in m for m in msgs)
    assert last(ev)["ok"] and last(ev)["attempts"] == 3


def test_destructive_sql_is_refused_before_it_reaches_the_database(demo_ws, fake_llm):
    llm = fake_llm(["DELETE FROM retailers", "SELECT COUNT(*) FROM retailers"])
    ev = run("delete all retailers", demo_ws, llm)
    err = next(e for e in ev if e["type"] == "error")
    assert err["stage"] == "guard" and "read-only" in err["message"]
    assert "rejected" in llm.calls[1]["messages"][-1]["content"]
    assert next(e for e in ev if e["type"] == "result")["rows"] == [[50]]    # data is intact, retry succeeded
    assert last(ev)["ok"]


def test_stacked_statements_are_cut_to_the_first_one(demo_ws, fake_llm):
    ev = run("q", demo_ws, fake_llm(["SELECT COUNT(*) FROM districts; DROP TABLE districts"]))
    assert next(e for e in ev if e["type"] == "sql")["sql"] == "SELECT COUNT(*) FROM districts"
    assert last(ev)["ok"] and demo_ws.run("SELECT COUNT(*) FROM districts").rows == [[12]]


def test_fenced_reply_is_cleaned(demo_ws, fake_llm):
    ev = run("q", demo_ws, fake_llm(["```sql\nSELECT COUNT(*) FROM fabrics;\n```"]))
    assert next(e for e in ev if e["type"] == "result")["rows"] == [[18]]


def test_empty_model_reply_is_an_error_then_retry(demo_ws, fake_llm):
    ev = run("q", demo_ws, fake_llm(["", "SELECT COUNT(*) FROM districts"]))
    assert next(e for e in ev if e["type"] == "error")["stage"] == "guard"
    assert last(ev)["ok"]


def test_model_down(demo_ws, fake_llm):
    ev = run("q", demo_ws, fake_llm([], healthy=False))
    assert types(ev) == ["error", "done"] and ev[0]["stage"] == "model" and "not running" in ev[0]["message"]


def test_model_failure_mid_request(demo_ws, fake_llm):
    ev = run("q", demo_ws, fake_llm([], fail_with=ConnectionResetError("boom")))
    err = next(e for e in ev if e["type"] == "error")
    assert err["stage"] == "model" and not err["will_retry"] and "boom" in err["message"]
    assert last(ev)["ok"] is False


def test_empty_and_overlong_questions(demo_ws, fake_llm):
    llm = fake_llm(["SELECT 1"])
    assert run("   ", demo_ws, llm)[0]["stage"] == "input"
    assert run("x" * 1001, demo_ws, llm)[0]["stage"] == "input"
    assert llm.calls == []                                             # the model is never called for bad input


def test_no_data_loaded(ws, fake_llm):
    llm = fake_llm(["SELECT 1"])
    ev = run("q", ws, llm)
    assert ev[0]["stage"] == "input" and "demo data" in ev[0]["message"] and llm.calls == []


def test_uploaded_data_gets_no_demo_glossary(ws, fake_llm):
    ws.add_csv("items.csv", b"item_id,price\n1,2.5\n")
    llm = fake_llm(["SELECT 1"])
    run("q", ws, llm)
    assert "### Glossary" not in llm.calls[0]["messages"][1]["content"]
    run("q", ws, fake_llm(["SELECT 1"]), glossary="- price is in rupees")


# ---------------------------------------------------------------- questions that are not about the data
import pytest


@pytest.mark.parametrize("msg", ["ok", "Okay.", "acha", "theek hai", "hi", "Hello!", "salam", "assalam o alaikum", "thanks",
                                 "shukriya", "haan", "ji", "hmm", "all right", "how are you", "???", "123", "..."])
def test_small_talk_never_reaches_the_model(demo_ws, fake_llm, msg):
    llm = fake_llm([])
    ev = run(msg, demo_ws, llm)
    assert llm.calls == []
    err = next(e for e in ev if e["type"] == "error")
    assert err["stage"] == "input" and "How many rows are in" in err["message"]
    assert last(ev)["type"] == "done" and not last(ev)["ok"]


@pytest.mark.parametrize("q", ["Total sales?", "how many districts?", "Top 5 retailers", "q", "kitne orders hain",
                               "Karachi ke kis retailer ka recovery ratio 80% se kam hai?"])
def test_real_short_questions_are_not_blocked(demo_ws, fake_llm, q):
    llm = fake_llm(["SELECT COUNT(*) FROM districts"])
    ev = run(q, demo_ws, llm)
    assert len(llm.calls) == 1 and last(ev)["ok"]


def test_sql_that_reads_no_table_is_stopped_without_retry(demo_ws, fake_llm):
    llm = fake_llm(["SELECT 'Why did the chicken cross the road?' AS joke"])
    ev = run("tell me a joke", demo_ws, llm)
    assert len(llm.calls) == 1                                     # no retry
    assert not any(e["type"] == "result" for e in ev)
    err = next(e for e in ev if e["type"] == "error")
    assert err["stage"] == "input" and "could not connect" in err["message"] and not err["will_retry"]
    assert not last(ev)["ok"]


def test_a_wrong_table_name_still_gets_one_retry_then_stops(demo_ws, fake_llm):
    llm = fake_llm(["SELECT * FROM jokes", "SELECT * FROM funny_things"])
    ev = run("tell me a joke", demo_ws, llm)
    assert len(llm.calls) == 2                                     # attempt 2 is stopped, attempt 3 never happens
    assert [e["stage"] for e in ev if e["type"] == "error"] == ["execute", "input"]


def test_a_typo_in_a_table_name_can_still_be_fixed_by_the_retry(demo_ws, fake_llm):
    llm = fake_llm(["SELECT COUNT(*) FROM district", "SELECT COUNT(*) FROM districts"])
    ev = run("how many districts?", demo_ws, llm)
    assert last(ev)["ok"] and last(ev)["self_corrected"]


def test_queries_with_ctes_and_joins_count_as_reading_tables(demo_ws, fake_llm):
    sql = "WITH d AS (SELECT * FROM districts) SELECT COUNT(*) FROM d"
    ev = run("how many districts?", demo_ws, fake_llm([sql]))
    assert last(ev)["ok"]


def test_a_repeated_invented_table_is_stopped_at_once(demo_ws, fake_llm):
    llm = fake_llm(["SELECT capital FROM countries", "SELECT capital FROM countries"])
    ev = run("what is the capital of France?", demo_ws, llm)
    assert len(llm.calls) == 2
    assert [e["stage"] for e in ev if e["type"] == "error"] == ["execute", "input"]


# ---------------------------------------------------------------- follow-up questions
@pytest.mark.parametrize("q", ["aur Lahore?", "kisne kye hen", "kis ne kye hen", "only the Cancelled ones", "sirf Delivered orders ke liye",
                               "what about by quantity?", "uski total kamai kitni hai?", "unme se Karachi ke kitne?",
                               "aur us city mein kitne orders hain?", "and by month?"])
def test_short_leaning_questions_are_follow_ups(q):
    assert orchestrator.looks_like_followup(q)


@pytest.mark.parametrize("q", ["Total sales per city", "Top 5 customers by total amount", "sbse zada order kitne hen",
                               "Which city has the highest total sales?", "How many orders per payment method?",
                               "Karachi ke kis retailer ka recovery ratio 80% se kam hai?", "Sales and orders per city",
                               "Kitne orders Cancelled hain?", ""])
def test_complete_questions_are_not_follow_ups(q):
    assert not orchestrator.looks_like_followup(q)


def test_follow_up_replays_the_previous_turn_to_the_model(demo_ws, fake_llm, monkeypatch):
    monkeypatch.setattr(type(demo_ws), "last_turn", property(lambda self: ("how many districts", "SELECT COUNT(*) FROM districts")))
    llm = fake_llm(["SELECT COUNT(*) FROM districts WHERE province = 'Sindh'"])
    ev = run("aur Sindh mein?", demo_ws, llm)
    msgs = llm.calls[0]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[1]["content"].startswith("### Schema") and msgs[1]["content"].endswith("### Question\nhow many districts")
    assert msgs[2]["content"] == "SELECT COUNT(*) FROM districts"
    assert msgs[3]["content"] == "### Question\naur Sindh mein?"
    ctx = next(e for e in ev if e["type"] == "context")
    assert ctx["previous_question"] == "how many districts"


def test_complete_questions_never_get_the_previous_turn(demo_ws, fake_llm, monkeypatch):
    monkeypatch.setattr(type(demo_ws), "last_turn", property(lambda self: ("how many districts", "SELECT COUNT(*) FROM districts")))
    llm = fake_llm(["SELECT COUNT(*) FROM fabrics"])
    ev = run("how many fabrics are there", demo_ws, llm)
    assert [m["role"] for m in llm.calls[0]["messages"]] == ["system", "user"]
    assert not any(e["type"] == "context" for e in ev)


def test_a_follow_up_with_nothing_before_it_is_answered_as_it_stands(ws, fake_llm):
    ws.load_demo()
    llm = fake_llm(["SELECT COUNT(*) FROM districts"])
    ev = run("aur Lahore?", ws, llm)
    assert [m["role"] for m in llm.calls[0]["messages"]] == ["system", "user"]
    assert not any(e["type"] == "context" for e in ev)


def test_retry_after_a_follow_up_keeps_the_context(ws, fake_llm):
    ws.load_demo()
    ws.remember("how many districts", ws.generation, "SELECT COUNT(*) FROM districts")
    llm = fake_llm(["SELECT nope FROM districts", "SELECT COUNT(*) FROM districts WHERE province = 'Sindh'"])
    ev = run("aur Sindh mein?", ws, llm)
    assert last(ev)["ok"] and last(ev)["self_corrected"]
    assert [m["role"] for m in llm.calls[1]["messages"]] == ["system", "user", "assistant", "user", "assistant", "user"]
