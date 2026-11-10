"""Pieces shared by the dashboard pages: status panel, pickers, result views."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from dashboard import client

ERROR_HELP = {
    "passed": "passed every test", "blocked": "blocked by the guard, never executed",
    "empty": "no code or no entry-point function", "syntax": "the code does not parse",
    "repetition": "a repetition loop", "truncation": "hit the token limit", "timeout": "the tests timed out",
    "runtime": "an exception on a test input", "wrong_output": "runs, but returns wrong values",
    "plus_only": "passes the base tests, fails the extra (plus) tests",
}


def status_panel() -> dict | None:
    """Sidebar: API, loaded model, GPU now, GPU lock. Returns the status (None if the API is down)."""
    try:
        s = client.get("/status")
    except client.ApiError as e:
        st.sidebar.error(str(e))
        return None
    with st.sidebar:
        st.subheader("System")
        _live_status()
    return s


@st.fragment(run_every="2s")
def _live_status() -> None:
    """Redrawn every 2 s on its own while the page is idle. During a request the page is busy and this pauses:
    the request's own GPU window (gpu_panel) covers that time."""
    try:
        s = client.get("/status")
    except client.ApiError as e:
        st.error(str(e))
        return
    if s["artifact"]:
        st.success(f"Loaded: **{s['artifact']}**")
        st.caption(f"{s.get('backend', '?')} · load {s.get('load_wall_s') or 0:.0f} s · "
                   f"model VRAM {s.get('vram_model_mib') or 0:,} MiB")
        if st.button("Unload model", width="stretch"):
            with st.spinner("Unloading"):
                client.post("/models/unload")
            st.rerun()
    else:
        st.info("No model loaded")
        holder = s.get("gpu_lock")
        if holder:
            st.warning(f"GPU busy: {holder.get('purpose')} (pid {holder.get('pid')})")
    used, total = s["vram_used_mib"], s["vram_total_mib"]
    st.progress(min(used / total, 1.0), text=f"GPU memory {used / 1024:.1f} / {total / 1024:.1f} GiB")
    st.caption(f"Now: {s.get('power_w')} W · {s.get('temp_c')} °C · power profile {s.get('power_profile') or '?'}")


def _last(key: str):
    """The last choice made with a picker. Streamlit drops a page's widget state when you leave the page, so the
    pickers keep their own copy under a non-widget key and start from it when the page is shown again."""
    return st.session_state.get(f"last-{key}")


def _keep(key: str, value) -> None:
    st.session_state[f"last-{key}"] = value


def _index(options: list, value, default: int = 0) -> int:
    return options.index(value) if value in options else default


def model_picker(key: str, models: list[dict], only_results: bool = False, prefer: str | None = None) -> dict | None:
    """Size, format, level. Starts from `prefer` (the loaded model), else the last choice, else 7B Q4_K_M."""
    pool = [m for m in models if m["available"] and (m["has_results"] or not only_results)]
    if not pool:
        st.warning("No model available" + (" with stored results yet." if only_results else "."))
        return None
    want = next((m for name in (prefer, _last(f"{key}-model")) for m in pool if m["artifact"] == name), None)
    c1, c2, c3 = st.columns([1, 2, 4])
    sizes = sorted({m["size"] for m in pool}, key=lambda s: float(s[:-1]))
    size = c1.selectbox("Size", sizes, index=_index(sizes, want and want["size"], min(1, len(sizes) - 1)),
                        key=f"{key}-size", format_func=str.upper)
    fmts = [f for f in client.FORMAT_NAMES if any(m["format"] == f and m["size"] == size for m in pool)]
    fmt = c2.selectbox("Format", fmts, index=_index(fmts, want and want["format"]), key=f"{key}-fmt",
                       format_func=lambda f: client.FORMAT_NAMES.get(f, f))
    cands = [m for m in pool if m["size"] == size and m["format"] == fmt]
    default = next((i for i, m in enumerate(cands) if m["level"] in ("Q4_K_M", "4.0bpw", "w4g128")), 0)
    m = c3.selectbox("Level", cands, index=_index(cands, want, default), key=f"{key}-level",
                     format_func=client.label)
    _keep(f"{key}-model", m["artifact"])
    return m


def task_picker(key: str) -> tuple[str, str]:
    """Benchmark and task; starts from the last choice of this page."""
    c1, c2 = st.columns([1, 2])
    names = list(client.DATASET_NAMES)
    ds = c1.selectbox("Benchmark", names, index=_index(names, _last(f"{key}-ds")), key=f"{key}-ds",
                      format_func=client.DATASET_NAMES.get)
    ids = [t["task_id"] for t in client.task_list(ds)]
    tid = c2.selectbox("Task", ids, index=_index(ids, _last(f"{key}-task")), key=f"{key}-task")
    _keep(f"{key}-ds", ds)
    _keep(f"{key}-task", tid)
    return ds, tid


def show_prompt(ds: str, tid: str) -> None:
    d = client.task(ds, tid)
    with st.expander(f"Task prompt · entry point `{d['entry_point']}`", expanded=False):
        if ds.startswith("bcb"):
            st.markdown(d["prompt"])
            st.caption("Libraries: " + ", ".join(d["libs"]))
        else:
            st.code(d["prompt"], language="python")


def generation_metrics(g: dict, vram_peak: float | None) -> None:
    c = st.columns(3)
    c[0].metric("TTFT", f"{g['ttft_ms']:.0f} ms" if g.get("ttft_ms") else "n/a")
    c[1].metric("Decode", f"{g['decode_tps']:.0f} tok/s" if g.get("decode_tps") else "n/a")
    c[2].metric("Peak VRAM", f"{vram_peak / 1024:.1f} GiB" if vram_peak else "n/a")
    st.caption(f"{g['n_prompt_tokens']} prompt tokens · {g['n_tokens']} generated · finish: {g['finish_reason']} · "
               f"wall {g['wall_ms'] / 1000:.1f} s")


def _trace_chart(df: pd.DataFrame, seconds: float, y: str, title: str) -> alt.LayerChart:
    """One measure over the request's time; the shaded band is the request itself (single series: no legend)."""
    band = alt.Chart(pd.DataFrame({"t0": [0.0], "t1": [seconds]})).mark_rect(color="#8a8a86", opacity=0.12).encode(
        x="t0:Q", x2="t1:Q")
    base = alt.Chart(df).encode(x=alt.X("t_s:Q", title="Time from request start (s)"),
                                y=alt.Y(f"{y}:Q", title=title, scale=alt.Scale(zero=True)))
    line = base.mark_line(color="#2a78d6", strokeWidth=2)
    hover = base.mark_point(size=120, opacity=0).encode(
        tooltip=[alt.Tooltip("t_s:Q", title="t (s)"), alt.Tooltip(f"{y}:Q", title=title)])
    return (band + line + hover).properties(height=180)


def gpu_panel(gpu: dict | None) -> None:
    """What the GPU did during this one request (sampled every 0.1 s by the service, not by this page)."""
    if not gpu or not gpu.get("n_samples"):
        return
    with st.expander("GPU during this request", expanded=True):
        c = st.columns(4)
        c[0].metric("Peak power", f"{gpu['power_w_max']:.0f} W")
        c[1].metric("Mean power", f"{gpu['power_w_mean']:.0f} W")
        c[2].metric("Energy", f"{gpu['energy_j']:.0f} J" if gpu.get("energy_j") is not None else "n/a")
        c[3].metric("Per token", f"{gpu['j_per_token']:.2f} J" if gpu.get("j_per_token") else "n/a")
        df = pd.DataFrame(gpu["trace"])
        if not df.empty:
            df["vram_gib"] = df["vram_mib"] / 1024
            left, right = st.columns(2)
            left.altair_chart(_trace_chart(df, gpu["seconds"], "power_w", "Power (W)"), width="stretch")
            right.altair_chart(_trace_chart(df, gpu["seconds"], "vram_gib", "VRAM above idle (GiB)"),
                               width="stretch")
        st.caption(f"{gpu['n_samples']} samples in {gpu['seconds']:.1f} s (every 0.1 s, instantaneous power); "
                   f"energy from the GPU's own counter, so it is exact even between samples.")


def verdict(r: dict) -> None:
    """Guard decision, then the sandbox outcome."""
    if not r["allow"]:
        st.error("**Blocked by the guard.** The code never ran.")
        for reason in r["reasons"]:
            st.markdown(f"- `{reason}`")
        return
    reused = " · same answer judged before, result reused" if r.get("cached") else ""
    st.caption(f"Guard: allowed · sandbox run {r['seconds']:.1f} s{reused}")
    label = r["error_type"]
    text = f"**{label.replace('_', ' ')}**: {ERROR_HELP.get(label, '')}"
    if r["detail"]:
        text += f" (`{r['detail']}`)"
    if label == "passed":
        st.success(text)
    else:
        st.error(text)
    if r["base_passed"] != r["plus_passed"]:
        st.caption(f"Base tests {'pass' if r['base_passed'] else 'fail'}, "
                   f"plus tests {'pass' if r['plus_passed'] else 'fail'}.")


def result_badge(row: dict | None) -> None:
    if row is None:
        st.caption("Not scored yet")
    elif row["error_type"] == "passed":
        st.success("passed")
    else:
        st.error(f"{row['error_type'].replace('_', ' ')}" + (f" · `{row['detail'][:80]}`" if row["detail"] else ""))
