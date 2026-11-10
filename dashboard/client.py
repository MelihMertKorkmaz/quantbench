"""The dashboard's only way into the system: HTTP calls to the demo API (api/main.py). No harness imports here."""
from __future__ import annotations

import os

import httpx
import streamlit as st

API = os.environ.get("QB_API", "http://127.0.0.1:8000")
LONG = httpx.Timeout(960.0, connect=5.0)      # model load (vLLM compiles ~3 min), generation, sandbox runs
SHORT = httpx.Timeout(30.0, connect=5.0)

FORMAT_NAMES = {"gguf": "GGUF (llama.cpp)", "exl2": "EXL2 (ExLlamaV2)", "awq": "AWQ (vLLM)"}
DATASET_NAMES = {"humaneval": "HumanEval+", "mbpp": "MBPP+", "bcb_hard": "BigCodeBench-Hard",
                 "bcb_full": "BigCodeBench Full"}


class ApiError(RuntimeError):
    pass


def _call(method: str, path: str, timeout: httpx.Timeout, **kw):
    try:
        r = httpx.request(method, API + path, timeout=timeout, **kw)
    except httpx.TransportError as e:
        raise ApiError(f"The API at {API} is not reachable ({type(e).__name__}). Start it with scripts/demo.py.") from e
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = r.text
        raise ApiError(f"{r.status_code}: {detail}")
    return r.json()


def get(path: str, **params):
    return _call("GET", path, SHORT, params=params or None)


def post(path: str, body: dict | None = None):
    return _call("POST", path, LONG, json=body or {})


@st.cache_data(ttl=60, show_spinner=False)
def models() -> list[dict]:
    return get("/models")


@st.cache_data(ttl=3600, show_spinner=False)
def task_list(dataset: str) -> list[dict]:
    return get("/tasks", dataset=dataset)


@st.cache_data(ttl=3600, show_spinner=False)
def task(dataset: str, task_id: str) -> dict:
    return get(f"/tasks/{dataset}/{task_id}")


@st.cache_data(ttl=60, show_spinner=False)
def summary() -> list[dict]:
    return get("/results/summary")


@st.cache_data(ttl=60, show_spinner=False)
def comparisons() -> list[dict]:
    return get("/results/comparisons")


@st.cache_data(ttl=60, show_spinner=False)
def speed() -> list[dict]:
    return get("/results/speed")


@st.cache_data(ttl=60, show_spinner=False)
def stored(artifact: str, dataset: str, task_id: str) -> dict:
    return get(f"/results/{artifact}/{dataset}/{task_id}")


@st.cache_data(ttl=60, show_spinner=False)
def failures(artifact: str, dataset: str) -> list[dict]:
    return get(f"/results/failures/{artifact}/{dataset}")


def label(m: dict) -> str:
    """One readable line per model: '7B · GGUF Q4_K_M · 4.9 bpw'."""
    bpw = f" · {m['measured_bpw']:.2f} bpw" if m.get("measured_bpw") else ""
    name = m["artifact"]
    calib = name.rsplit("-", 1)[-1]
    if name.startswith("official-"):
        tag = " · official"
    elif calib == "nocal":
        tag = ""
    elif "-im-" in name:
        tag = f" · imatrix {calib}"
    else:
        tag = f" · calib {calib}"
    offload = " · CPU offload" if m.get("accuracy_only") else ""
    return f"{m['size'].upper()} · {m['format'].upper()} {m['level']}{tag}{bpw}{offload}"
