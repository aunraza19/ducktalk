import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ducktalk.executor import Workspace          # noqa: E402
from ducktalk.llm_client import Completion       # noqa: E402


class FakeLLM:
    """Stands in for llama-server: replies with the given texts one by one, streamed in small chunks."""

    def __init__(self, replies, healthy=True, fail_with=None):
        self.replies, self._healthy, self.fail_with, self.calls = list(replies), healthy, fail_with, []

    def healthy(self):
        return self._healthy

    def stream(self, messages, max_tokens=300, sample=False):
        self.calls.append({"messages": messages, "sample": sample})
        if self.fail_with:
            raise self.fail_with
        text = self.replies.pop(0)
        for i in range(0, len(text), 8):
            yield ("token", text[i:i + 8])
        yield ("done", Completion(text, tokens=max(1, len(text) // 4), secs=0.1, tok_s=10.0))


@pytest.fixture
def fake_llm():
    return FakeLLM


@pytest.fixture(scope="module")
def demo_ws():
    ws = Workspace()
    ws.load_demo()
    yield ws
    ws.close()


@pytest.fixture
def ws():
    w = Workspace()
    yield w
    w.close()


def pytest_configure(config):
    config.addinivalue_line("markers", "live: needs a running llama-server (run with: pytest -m live)")


def pytest_collection_modifyitems(config, items):
    if "live" not in (config.getoption("-m") or ""):
        skip = pytest.mark.skip(reason="needs llama-server; run with -m live")
        for item in items:
            if "live" in item.keywords:
                item.add_marker(skip)
