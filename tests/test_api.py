import json

import pytest
from fastapi.testclient import TestClient

from ducktalk.app import create_app
from ducktalk.executor import Workspace

HOSTS = ["127.0.0.1", "localhost", "testserver"]


@pytest.fixture
def make_client():
    made = []

    def make(llm=None, healthy=True):
        from conftest import FakeLLM
        w = Workspace()
        client = TestClient(create_app(workspace=w, llm=llm or FakeLLM([], healthy=healthy), allowed_hosts=HOSTS))
        made.append(w)
        return client

    yield make
    for w in made:
        w.close()


def sse(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_health_reports_model_state(make_client):
    c = make_client(healthy=False)
    j = c.get("/api/health").json()
    assert j["app"] == "ok" and j["model_ok"] is False and j["has_data"] is False
    assert make_client(healthy=True).get("/api/health").json()["model_ok"] is True


def test_app_shutdown_cleans_up_temp_files():
    from conftest import FakeLLM
    w = Workspace()
    with TestClient(create_app(workspace=w, llm=FakeLLM([]), allowed_hosts=HOSTS)) as c:     # runs startup + shutdown
        c.post("/api/upload", files=[("files", ("a.csv", b"x_id,y\n1,2\n", "text/csv"))])
        assert w._workdir.exists()
    assert not w._workdir.exists()


def test_frontend_is_served(make_client):
    r = make_client().get("/")
    assert r.status_code == 200 and "DuckTalk" in r.text
    assert make_client().get("/app.js").status_code == 200
    assert make_client().get("/style.css").status_code == 200


def test_examples(make_client):
    ex = make_client().get("/api/examples").json()["examples"]
    assert len(ex) >= 3 and any("recovery ratio" in e for e in ex)


def test_demo_data_lifecycle(make_client):
    c = make_client()
    assert c.get("/api/tables").json()["tables"] == []
    j = c.post("/api/demo").json()
    assert j["is_demo"] and len(j["tables"]) == 5 and "recovery ratio" in j["glossary"]
    p = c.get("/api/tables/retailers/preview").json()
    assert p["columns"][0] == "retailer_id" and len(p["rows"]) == 20
    assert c.delete("/api/tables/receipts").json()["tables"].__len__() == 4
    assert c.post("/api/reset").json()["tables"] == []


def test_upload_csv(make_client):
    c = make_client()
    r = c.post("/api/upload", files=[("files", ("Shop Sales.csv", b"item_id,price\n1,2.5\n2,3\n", "text/csv"))])
    assert r.status_code == 200
    j = r.json()
    assert j["added"] == ["shop_sales"] and j["errors"] == []
    assert j["tables"][0]["rows"] == 2 and j["is_demo"] is False


def test_upload_multiple_files_with_one_bad(make_client):
    c = make_client()
    r = c.post("/api/upload", files=[("files", ("a.csv", b"x_id,y\n1,2\n", "text/csv")),
                                     ("files", ("notes.txt", b"hello", "text/plain"))])
    j = r.json()
    assert r.status_code == 200 and j["added"] == ["a"] and j["errors"][0]["file"] == "notes.txt"


@pytest.mark.parametrize("name,data,fragment", [
    ("data.txt", b"a,b\n1,2\n", "Only .csv"),
    ("data.xlsx", b"a,b\n1,2\n", "Only .csv"),
    ("empty.csv", b"   ", "does not look like"),
    ("bin.csv", b"a,b\n\x00\x01\x02\n", "does not look like"),
    ("header_only.csv", b"a,b\n", "no data rows"),
])
def test_upload_rejections(make_client, name, data, fragment):
    c = make_client()
    r = c.post("/api/upload", files=[("files", (name, data, "text/csv"))])
    assert r.status_code == 400 and fragment in r.json()["detail"]
    assert c.get("/api/tables").json()["tables"] == []


def test_upload_size_limit(make_client, monkeypatch):
    from ducktalk import config
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 0)
    r = make_client().post("/api/upload", files=[("files", ("big.csv", b"a_id,b\n1,2\n", "text/csv"))])
    assert r.status_code == 400 and "larger than" in r.json()["detail"]


def test_preview_and_delete_unknown_table(make_client):
    c = make_client()
    assert c.get("/api/tables/nope/preview").status_code == 400
    assert c.delete("/api/tables/nope").status_code == 400


def test_ask_streams_events(make_client):
    from conftest import FakeLLM
    c = make_client(llm=FakeLLM(["SELECT COUNT(*) AS n FROM districts"]))
    c.post("/api/demo")
    r = c.post("/api/ask", json={"question": "how many districts"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    ev = sse(r)
    assert ev[0]["type"] == "attempt" and ev[-1]["type"] == "done" and ev[-1]["ok"]
    assert next(e for e in ev if e["type"] == "result")["rows"] == [[12]]


def test_warmup_primes_the_model_only_when_there_is_data(make_client):
    from conftest import FakeLLM
    llm = FakeLLM(["x"])
    c = make_client(llm=llm)
    assert c.post("/api/warmup").json() == {"warmed": False} and llm.calls == []     # nothing loaded yet
    c.post("/api/demo")
    assert c.post("/api/warmup").json() == {"warmed": True}
    assert "### Schema" in llm.calls[0]["messages"][1]["content"]


def test_warmup_survives_a_model_failure(make_client):
    from conftest import FakeLLM
    c = make_client(llm=FakeLLM([], fail_with=ConnectionError("down")))
    c.post("/api/demo")
    assert c.post("/api/warmup").json() == {"warmed": False}


def test_ask_without_data_is_a_friendly_event(make_client):
    from conftest import FakeLLM
    ev = sse(make_client(llm=FakeLLM(["SELECT 1"])).post("/api/ask", json={"question": "hi"}))
    assert ev[0]["type"] == "error" and "demo data" in ev[0]["message"]


def test_ask_validation(make_client):
    c = make_client()
    assert c.post("/api/ask", json={"question": "x" * 1001}).status_code == 422
    assert c.post("/api/ask", json={}).status_code == 422


def test_destructive_question_cannot_change_data_through_the_api(make_client):
    from conftest import FakeLLM
    c = make_client(llm=FakeLLM(["DELETE FROM retailers", "DROP TABLE retailers", "UPDATE retailers SET segment = 'x'"]))
    c.post("/api/demo")
    ev = sse(c.post("/api/ask", json={"question": "delete all retailers"}))
    assert ev[-1]["ok"] is False and "result" not in [e["type"] for e in ev]
    assert [e["stage"] for e in ev if e["type"] == "error"] == ["guard", "guard", "guard"]
    names = {t["name"]: t["rows"] for t in c.get("/api/tables").json()["tables"]}
    assert names["retailers"] == 50


# ---- local-app protections ----
def test_foreign_host_header_is_refused(make_client):
    r = make_client().get("/api/health", headers={"host": "evil.example.com"})
    assert r.status_code == 400


def test_cross_site_post_is_refused(make_client):
    c = make_client()
    r = c.post("/api/demo", headers={"origin": "https://evil.example.com"})
    assert r.status_code == 403
    assert c.get("/api/tables").json()["tables"] == []
    assert c.post("/api/demo", headers={"origin": "http://127.0.0.1:8000"}).status_code == 200


def test_no_stack_trace_in_unexpected_errors(make_client):
    c = make_client()
    r = c.get("/api/tables/%00/preview")
    assert "Traceback" not in r.text


# ---------------------------------------------------------------- recent questions belong to the loaded data
def _ask(c, question):
    return sse(c.post("/api/ask", json={"question": question}))


def test_successful_questions_are_remembered_newest_first_without_duplicates(make_client):
    from conftest import FakeLLM
    c = make_client(llm=FakeLLM(["SELECT COUNT(*) FROM districts"] * 3))
    c.post("/api/demo")
    for q in ["how many districts", "districts count", "how many districts"]:
        _ask(c, q)
    assert c.get("/api/history").json()["history"] == ["how many districts", "districts count"]


def test_failed_and_blocked_questions_are_not_remembered(make_client):
    from conftest import FakeLLM
    c = make_client(llm=FakeLLM(["SELECT nope FROM districts"] * 3))
    c.post("/api/demo")
    _ask(c, "broken query")            # fails on every attempt
    _ask(c, "ok")                      # small talk, never reaches the model
    assert c.get("/api/history").json()["history"] == []


def test_history_is_cleared_when_the_data_changes(make_client):
    from conftest import FakeLLM
    c = make_client(llm=FakeLLM(["SELECT COUNT(*) FROM districts"]))
    c.post("/api/demo")
    _ask(c, "how many districts")
    assert c.get("/api/tables").json()["history"] == ["how many districts"]
    r = c.post("/api/upload", files=[("files", ("sales.csv", b"sale_id,amount\n1,5\n2,7\n", "text/csv"))])
    assert r.json()["history"] == []
    assert c.get("/api/history").json()["history"] == []


@pytest.mark.parametrize("change", ["demo", "reset", "delete"])
def test_every_kind_of_data_change_starts_fresh(make_client, change):
    from conftest import FakeLLM
    c = make_client(llm=FakeLLM(["SELECT COUNT(*) FROM districts"]))
    c.post("/api/demo")
    _ask(c, "how many districts")
    if change == "demo":
        c.post("/api/demo")
    elif change == "reset":
        c.post("/api/reset")
    else:
        c.delete("/api/tables/districts")
    assert c.get("/api/history").json()["history"] == []


def test_a_restarted_app_has_no_history(make_client):
    from conftest import FakeLLM
    first = make_client(llm=FakeLLM(["SELECT COUNT(*) FROM districts"]))
    first.post("/api/demo")
    _ask(first, "how many districts")
    assert make_client().get("/api/history").json()["history"] == []          # a new process starts with an empty workspace


def test_clear_history_endpoint(make_client):
    from conftest import FakeLLM
    c = make_client(llm=FakeLLM(["SELECT COUNT(*) FROM districts"]))
    c.post("/api/demo")
    _ask(c, "how many districts")
    assert c.delete("/api/history").json() == {"history": []}
    assert c.get("/api/history").json()["history"] == []


def test_a_question_answered_after_the_data_changed_is_not_remembered():
    w = Workspace()
    try:
        w.load_demo()
        old_generation = w.generation
        w.reset()                                       # the data changed while the question was being answered
        w.remember("stale question", old_generation)
        assert w.history == []
        w.remember("fresh question", w.generation)
        assert w.history == ["fresh question"]
    finally:
        w.close()


def test_history_keeps_only_the_latest_eight():
    w = Workspace()
    try:
        for i in range(12):
            w.remember(f"q{i}", w.generation)
        assert w.history == [f"q{i}" for i in range(11, 3, -1)]
    finally:
        w.close()


def test_the_last_answer_is_replayed_for_a_follow_up_and_forgotten_when_data_changes(make_client):
    from conftest import FakeLLM
    llm = FakeLLM(["SELECT COUNT(*) FROM districts", "SELECT COUNT(*) FROM districts WHERE province = 'Sindh'"])
    c = make_client(llm=llm)
    c.post("/api/demo")
    _ask(c, "how many districts")
    ev = _ask(c, "aur Sindh mein?")
    assert any(e["type"] == "context" for e in ev) and ev[-1]["ok"]
    assert [m["role"] for m in llm.calls[1]["messages"]] == ["system", "user", "assistant", "user"]
    c.post("/api/demo")                                                     # data change: start fresh
    llm.replies.append("SELECT COUNT(*) FROM districts")
    ev = _ask(c, "aur Sindh mein?")
    assert not any(e["type"] == "context" for e in ev)
