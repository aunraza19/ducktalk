"""FastAPI app: a small JSON/SSE API plus the static frontend. Local-only by design (binds to 127.0.0.1)."""
import json
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import __version__, config, orchestrator, prompts
from .executor import Workspace, WorkspaceError
from .llm_client import LLM, LlamaClient

STATIC_DIR = Path(__file__).parent / "static"
LOCAL_HOSTS = ["127.0.0.1", "localhost"]


class AskRequest(BaseModel):
    question: str = Field(max_length=1000)
    glossary: str | None = Field(default=None, max_length=2000)


def create_app(workspace: Workspace | None = None, llm: LLM | None = None,
               allowed_hosts: list[str] | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        app.state.workspace.close()                      # delete the temporary CSV copies when the app stops

    app = FastAPI(title="DuckTalk", version=__version__, docs_url=None, redoc_url=None, lifespan=lifespan)
    app.state.workspace = workspace or Workspace()
    app.state.llm = llm or LlamaClient()
    hosts = allowed_hosts or LOCAL_HOSTS

    # Protection for a local app that a web page in your browser could try to reach:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)         # blocks DNS-rebinding

    @app.middleware("http")
    async def same_origin_writes_only(request: Request, call_next):        # blocks cross-site form posts
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin and urlparse(origin).hostname not in hosts:
                return JSONResponse({"detail": "Cross-origin request refused."}, status_code=403)
        return await call_next(request)

    @app.exception_handler(WorkspaceError)
    async def workspace_error(_: Request, exc: WorkspaceError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    def ws() -> Workspace:
        return app.state.workspace

    def state() -> dict:
        return {"tables": ws().tables(), "is_demo": ws().is_demo, "glossary": ws().default_glossary,
                "history": ws().history}

    # ------------------------------------------------------------------ API
    @app.get("/api/health")
    def health():
        return {"app": "ok", "version": __version__, "model_ok": app.state.llm.healthy(),
                "has_data": ws().has_data(), "max_upload_mb": config.MAX_UPLOAD_MB}

    @app.get("/api/examples")
    def examples():
        return {"examples": prompts.EXAMPLES}

    @app.get("/api/tables")
    def tables():
        return state()

    @app.post("/api/demo")
    async def load_demo():
        await run_in_threadpool(ws().load_demo)
        return state()

    @app.post("/api/upload")
    async def upload(files: list[UploadFile] = File(...)):
        limit = config.MAX_UPLOAD_MB * 1024 * 1024
        added, errors = [], []
        for f in files:
            fname = f.filename or "upload.csv"
            if not fname.lower().endswith(".csv"):
                errors.append({"file": fname, "message": "Only .csv files are accepted."})
                continue
            data = await f.read(limit + 1)
            if len(data) > limit:
                errors.append({"file": fname, "message": f"File is larger than {config.MAX_UPLOAD_MB} MB."})
                continue
            if not data.strip() or b"\x00" in data[:8192]:
                errors.append({"file": fname, "message": "This does not look like a text CSV file."})
                continue
            try:
                added.append(await run_in_threadpool(ws().add_csv, fname, data))
            except WorkspaceError as e:
                errors.append({"file": fname, "message": str(e)})
        if errors and not added:
            return JSONResponse({"detail": errors[0]["message"], "errors": errors}, status_code=400)
        return {**state(), "added": added, "errors": errors}

    @app.get("/api/tables/{name}/preview")
    def preview(name: str):
        return ws().preview(name)

    @app.delete("/api/tables/{name}")
    async def delete_table(name: str):
        await run_in_threadpool(ws().remove, name)
        return state()

    @app.post("/api/reset")
    async def reset():
        await run_in_threadpool(ws().reset)
        return state()

    @app.get("/api/history")
    def history():
        return {"history": ws().history}

    @app.delete("/api/history")
    def clear_history():
        ws().forget()
        return {"history": []}

    @app.post("/api/warmup")
    def warmup():
        """Let the model read the schema once so the first real question is fast (llama-server caches the prefix)."""
        if not ws().has_data() or not app.state.llm.healthy():
            return {"warmed": False}
        msgs = prompts.build_messages(ws().schema, "How many rows are there?", ws().default_glossary)
        try:
            for _ in app.state.llm.stream(msgs, max_tokens=8):
                pass
        except Exception:
            return {"warmed": False}
        return {"warmed": True}

    @app.post("/api/ask")
    def ask(req: AskRequest):
        generation = ws().generation                    # so a question answered after the data changed is not remembered
        def events():                                   # Server-Sent Events: one JSON event per message
            sql = ""
            for ev in orchestrator.ask(req.question, ws(), app.state.llm, req.glossary):
                if ev["type"] == "sql":
                    sql = ev["sql"]
                elif ev["type"] == "done" and ev["ok"]:
                    ws().remember(req.question.strip(), generation, sql)
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")   # must be last
    return app


app = create_app()
