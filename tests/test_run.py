"""run.py: it must reuse a model that is already on disk instead of downloading it again."""
import run
from ducktalk import config


def test_finds_a_complete_model_in_an_extra_folder(tmp_path, monkeypatch):
    own, other = tmp_path / "own", tmp_path / "other"
    own.mkdir(), other.mkdir()
    (other / config.MODEL_FILE).write_bytes(b"x" * 10)
    monkeypatch.setattr(config, "MODEL_DIR", own)
    monkeypatch.setattr(config, "MODEL_SIZE_BYTES", 10)
    monkeypatch.setattr(run, "EXTRA_MODEL_DIRS", [str(other)])
    assert run.find_model() == other / config.MODEL_FILE


def test_ignores_a_file_of_the_wrong_size(tmp_path, monkeypatch):
    (tmp_path / config.MODEL_FILE).write_bytes(b"x" * 5)                # unfinished or damaged copy
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(config, "MODEL_SIZE_BYTES", 10)
    monkeypatch.setattr(run, "EXTRA_MODEL_DIRS", [])
    assert run.find_model() is None


def test_own_folder_wins_over_extra_folders(tmp_path, monkeypatch):
    own, other = tmp_path / "own", tmp_path / "other"
    own.mkdir(), other.mkdir()
    for d in (own, other):
        (d / config.MODEL_FILE).write_bytes(b"x" * 10)
    monkeypatch.setattr(config, "MODEL_DIR", own)
    monkeypatch.setattr(config, "MODEL_SIZE_BYTES", 10)
    monkeypatch.setattr(run, "EXTRA_MODEL_DIRS", [str(other)])
    assert run.find_model() == own / config.MODEL_FILE


def test_model_server_log_folder_is_created_when_the_model_lives_elsewhere(tmp_path, monkeypatch):
    """Regression: the model was found in C:/llama/models but ~/.ducktalk/models did not exist, so opening the log crashed."""
    class FakeProc:
        def poll(self):
            return 0
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "missing" / "models")
    monkeypatch.setattr(run.subprocess, "Popen", lambda *a, **k: FakeProc())
    run.start_model_server("llama-server", tmp_path / "m.gguf")
    assert (config.MODEL_DIR / "llama-server.log").exists()
