"""Live: load a model, generate for a benchmark task or a free prompt, judge it in the sandbox."""
from __future__ import annotations

import streamlit as st

from dashboard import client, widgets

st.title("Live generation")
st.caption("One model on the GPU at a time. Benchmark tasks use the benchmark's own prompt, so the answer is "
           "judged exactly like a benchmark run. Free prompts are checked statically and never executed.")

status = st.session_state.get("status")
if status is None:
    st.stop()

models = client.models()
m = widgets.model_picker("live", models, prefer=status["artifact"])      # the loaded model, when there is one
if m is None:
    st.stop()
loaded = status["artifact"]
if loaded != m["artifact"]:
    hint = " vLLM compiles on first load, about 3 minutes." if m["backend"] == "vllm" else ""
    if st.button(f"Load {client.label(m)}", type="primary"):
        with st.spinner(f"Loading {m['artifact']}.{hint}"):
            try:
                client.post("/models/load", {"artifact": m["artifact"]})
            except client.ApiError as e:
                st.error(str(e))
                st.stop()
        st.session_state.pop("live", None)
        st.rerun()
    st.info(f"Loaded now: {loaded or 'nothing'}. Load the selected model to generate.")
    st.stop()

task_tab, free_tab = st.tabs(["Benchmark task", "Free prompt"])

with task_tab:
    ds, tid = widgets.task_picker("live")
    widgets.show_prompt(ds, tid)
    if st.button("Generate", type="primary", key="gen-task"):
        with st.spinner("Generating"):
            try:
                st.session_state["live"] = {"ds": ds, "tid": tid, "artifact": m["artifact"],
                                            "out": client.post("/generate", {"mode": "task", "dataset": ds,
                                                                             "task_id": tid}), "eval": None}
            except client.ApiError as e:
                st.error(str(e))
    live = st.session_state.get("live")
    if live and (live["ds"], live["tid"], live["artifact"]) == (ds, tid, m["artifact"]):
        out = live["out"]
        widgets.generation_metrics(out["generation"], out["vram_peak_mib"])
        widgets.gpu_panel(out.get("gpu"))
        if out["matches_stored"] is True:
            st.caption("Identical to this model's answer in the benchmark run (greedy decoding).")
        elif out["matches_stored"] is False:
            st.caption("Differs from the stored benchmark answer.")
        st.code(out["code"] or "(no code)", language="python")
        if st.button("Run the tests in the sandbox", key="eval"):
            with st.spinner("Guard, then Docker sandbox (no network, read-only)"):
                try:
                    live["eval"] = client.post("/evaluate", {"dataset": ds, "task_id": tid,
                                                             "completion": out["generation"]["completion"],
                                                             "finish_reason": out["generation"]["finish_reason"]})
                except client.ApiError as e:
                    st.error(str(e))
        if live.get("eval"):
            widgets.verdict(live["eval"])

with free_tab:
    prompt = st.text_area("Prompt", height=140, max_chars=8000,
                          placeholder="Write a Python function that returns the n-th Fibonacci number.")
    max_new = st.slider("Max new tokens", 64, 1024, 512, step=64)
    if st.button("Generate", type="primary", key="gen-free", disabled=not prompt.strip()):
        with st.spinner("Generating"):
            try:
                st.session_state["free"] = client.post("/generate", {"mode": "free", "prompt": prompt,
                                                                     "max_new_tokens": max_new})
            except client.ApiError as e:
                st.error(str(e))
    out = st.session_state.get("free")
    if out:
        widgets.generation_metrics(out["generation"], out["vram_peak_mib"])
        widgets.gpu_panel(out.get("gpu"))
        st.markdown(out["generation"]["completion"])
        st.divider()
        st.caption("Static check of the extracted code (AST filter). Free prompts are never executed.")
        if not out["code"].strip():
            st.info("The answer contains no code.")
        else:
            if out["findings"]:
                st.dataframe(out["findings"], hide_index=True, width="stretch")
            (st.warning if out["would_block"] else st.success)(
                "The guard would block this code." if out["would_block"] else "No risky construct found.")
