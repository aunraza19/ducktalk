"""One command to start DuckTalk:  python run.py   (or double-click run.bat on Windows).

1. finds llama.cpp's `llama-server`
2. downloads the DuckTalk model (3.3 GB) from Hugging Face on the first run only; after that it works offline
3. starts the model server, waits until it is ready, starts the web app and opens your browser
Press Ctrl+C to stop everything.
"""
import atexit
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from ducktalk import config
from ducktalk.llm_client import LlamaClient

SEARCH_DIRS = [r"C:\llama\bin", r"C:\llama", str(Path.home() / "llama.cpp"), "/usr/local/bin", "/opt/homebrew/bin"]
EXTRA_MODEL_DIRS = [r"C:\llama\models", str(Path.home() / "llama.cpp" / "models")]
DEFAULT_MODEL_FILE = "ducktalk-qwen3-4b-Q6_K.gguf"
RELEASES = "https://github.com/ggml-org/llama.cpp/releases"


def find_llama_server() -> str | None:
    if config.LLAMA_SERVER_EXE and Path(config.LLAMA_SERVER_EXE).is_file():
        return config.LLAMA_SERVER_EXE
    found = shutil.which("llama-server")
    if found:
        return found
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    for d in SEARCH_DIRS:
        p = Path(d) / exe
        if p.is_file():
            return str(p)
    return None


def model_path() -> Path:
    """Where the model is downloaded to (and where start-up looks first)."""
    return config.MODEL_DIR / config.MODEL_FILE


def find_model() -> Path | None:
    """An already-downloaded copy: our own folder first, then the usual llama.cpp models folder (C:/llama/models).
    A file of the wrong size (unfinished or damaged copy) is ignored so it can never be loaded by mistake."""
    for d in (config.MODEL_DIR, *EXTRA_MODEL_DIRS):
        p = Path(d) / config.MODEL_FILE
        if p.is_file() and (config.MODEL_FILE != DEFAULT_MODEL_FILE or p.stat().st_size == config.MODEL_SIZE_BYTES):
            return p
    return None


def download_model() -> None:
    """Resumable download with a progress line. Only the default model has a known size to verify."""
    url = f"https://huggingface.co/{config.MODEL_REPO}/resolve/main/{config.MODEL_FILE}"
    dest = model_path()
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    done = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    print(f"Downloading the model (one time only) from {url}")
    with urllib.request.urlopen(req, timeout=60) as r:
        if done and r.status != 206:                       # server ignored the Range header: start over
            done = 0
        total = done + int(r.headers.get("Content-Length", 0))
        t0, got = time.time(), 0
        with open(part, "ab" if done else "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                got += len(chunk)
                pct = (done + got) / total * 100 if total else 0
                mbps = got / max(time.time() - t0, 1e-6) / 1e6
                print(f"\r  {(done + got) / 1e9:.2f} / {total / 1e9:.2f} GB  ({pct:.0f}%)  {mbps:.1f} MB/s   ", end="", flush=True)
    print()
    expected = config.MODEL_SIZE_BYTES if config.MODEL_FILE == "ducktalk-qwen3-4b-Q6_K.gguf" else 0
    if expected and part.stat().st_size != expected:
        sys.exit(f"Download is incomplete ({part.stat().st_size} of {expected} bytes). Run again to resume.")
    part.replace(dest)


def start_model_server(exe: str, model: Path) -> subprocess.Popen:
    cmd = [exe, "-m", str(model), "--jinja", "-c", str(config.CONTEXT_TOKENS), "--temp", "0",
           "--host", config.LLAMA_HOST, "--port", str(config.LLAMA_PORT)]
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)               # the log lives here even if the model is elsewhere
    log = open(config.MODEL_DIR / "llama-server.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    atexit.register(lambda: proc.poll() is None and proc.terminate())
    return proc


def main() -> None:
    llm = LlamaClient()
    proc = None
    if llm.healthy():
        print(f"Model server already running at {config.LLAMA_URL}")
    else:
        exe = find_llama_server()
        if not exe:
            sys.exit("Could not find llama-server. Download the Windows CPU build (llama-*-bin-win-cpu-x64.zip) from\n"
                     f"  {RELEASES}\nunzip it (for example to C:\\llama), then run again. "
                     "Or set DUCKTALK_LLAMA_SERVER to the full path of llama-server.exe.")
        model = find_model()
        if model is None:
            download_model()
            model = model_path()
        print(f"Starting the model server ({Path(exe).name}, model {model}) ...")
        proc = start_model_server(exe, model)
        for i in range(180):
            if llm.healthy():
                break
            if proc.poll() is not None:
                sys.exit(f"The model server stopped. See {config.MODEL_DIR / 'llama-server.log'}")
            time.sleep(1)
        else:
            sys.exit("The model server did not become ready in 3 minutes.")
    url = f"http://{config.APP_HOST}:{config.APP_PORT}"
    print(f"DuckTalk is ready at {url}  (Ctrl+C to stop)")
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    import uvicorn
    try:
        uvicorn.run("ducktalk.app:app", host=config.APP_HOST, port=config.APP_PORT, log_level="warning")
    finally:
        if proc and proc.poll() is None:
            proc.terminate()


if __name__ == "__main__":
    main()
