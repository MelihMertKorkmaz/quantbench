"""Demo API: async FastAPI over harness/service.py. Local only (127.0.0.1), one loaded model, one generation at a time.

  .venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

Blocking work (model load, generation, Docker scoring) runs in worker threads, so the event loop keeps answering
/health and /status while a model loads. Error mapping: unknown artifact or task 404, invalid input 422,
state conflicts (GPU busy, no model loaded, worker stopped) 409.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse

from api import schemas
from harness import service


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.session = service.ModelSession()
    yield
    await asyncio.to_thread(app.state.session.unload)          # frees the GPU and its lock on shutdown


app = FastAPI(title="quantbench demo API", version="1.0", lifespan=lifespan,
              description="Quantized Qwen2.5-Coder models: live generation, guarded sandbox evaluation, results.")


@app.exception_handler(KeyError)
async def not_found(request: Request, e: KeyError):
    return JSONResponse(status_code=404, content={"detail": str(e.args[0]) if e.args else "not found"})


@app.exception_handler(ValueError)
async def invalid(request: Request, e: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(e)})


@app.exception_handler(service.ServiceError)
async def conflict(request: Request, e: service.ServiceError):
    return JSONResponse(status_code=409, content={"detail": str(e)})


def session(request: Request) -> service.ModelSession:
    return request.app.state.session


# -------------------------------------------------------------------------------------------- models

@app.get("/health")
async def health() -> dict:
    return {"ok": True}


@app.get("/models", response_model=list[schemas.ModelInfo])
async def models():
    return await asyncio.to_thread(service.catalog)


@app.get("/status", response_model=schemas.Status)
async def status(request: Request):
    return await asyncio.to_thread(session(request).status)


@app.post("/models/load", response_model=schemas.Status)
async def load(req: schemas.LoadRequest, request: Request):
    return await asyncio.to_thread(session(request).load, req.artifact)


@app.post("/models/unload", response_model=schemas.Status)
async def unload(request: Request):
    return await asyncio.to_thread(session(request).unload)


# --------------------------------------------------------------------------------------- generation

@app.post("/generate", response_model=schemas.GenerateResponse)
async def generate(req: schemas.GenerateRequest, request: Request):
    s = session(request)
    if req.mode == "task":
        return await asyncio.to_thread(service.live_task, s, req.dataset, req.task_id)
    return await asyncio.to_thread(service.live_free, s, req.prompt, req.max_new_tokens)


@app.post("/evaluate", response_model=schemas.EvaluateResponse)
async def evaluate(req: schemas.EvaluateRequest):
    return await asyncio.to_thread(service.evaluate, req.dataset, req.task_id, req.completion, req.finish_reason)


# -------------------------------------------------------------------------------------------- tasks

@app.get("/tasks", response_model=list[schemas.TaskInfo])
async def tasks(dataset: schemas.BenchDataset = Query(...)):
    return await asyncio.to_thread(service.task_list, dataset)


@app.get("/tasks/{dataset}/{task_id:path}", response_model=schemas.TaskDetail)
async def task(dataset: schemas.BenchDataset, task_id: str):
    return await asyncio.to_thread(service.task_detail, dataset, task_id)


# ------------------------------------------------------------------------------------------ results

@app.get("/results/summary")
async def results_summary(version: str = "primary", scoring: str = "sanitized") -> list[dict]:
    return await asyncio.to_thread(service.summary, version, scoring)


@app.get("/results/comparisons")
async def results_comparisons(version: str = "primary", scoring: str = "sanitized") -> list[dict]:
    return await asyncio.to_thread(service.comparisons, version, scoring)


@app.get("/results/speed")
async def results_speed() -> list[dict]:
    return await asyncio.to_thread(service.speed_results)


@app.get("/results/failures/{artifact}/{dataset}", response_model=list[schemas.dto.TaskResult])
async def results_failures(artifact: str, dataset: schemas.BenchDataset, error_type: str | None = None):
    return await asyncio.to_thread(service.failures, artifact, dataset, error_type)


@app.get("/results/{artifact}/{dataset}/{task_id:path}", response_model=schemas.StoredAnswer)
async def results_task(artifact: str, dataset: schemas.BenchDataset, task_id: str):
    return await asyncio.to_thread(service.stored, artifact, dataset, task_id)
