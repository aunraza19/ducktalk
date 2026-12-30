"""Opt-in end-to-end check against a real llama-server:  pytest -m live   (start the model first: python run.py)."""
import pytest

from ducktalk import orchestrator
from ducktalk.llm_client import LlamaClient

pytestmark = pytest.mark.live


def test_real_model_answers_a_demo_question(demo_ws):
    llm = LlamaClient()
    assert llm.healthy(), "start llama-server first"
    events = list(orchestrator.ask("JazzCash se total kitni wasooli hui?", demo_ws, llm))
    done = events[-1]
    assert done["type"] == "done" and done["ok"]
    result = next(e for e in events if e["type"] == "result")
    assert result["n_rows"] == 1 and result["rows"][0][0] > 0
    assert any(e["type"] == "token" for e in events)                 # it really streamed
