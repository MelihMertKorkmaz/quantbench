"""Failures: why answers fail, per model and benchmark (the failure taxonomy, report section 3.2)."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from dashboard import client, widgets

st.title("Failures")
st.caption("Every failing answer of a benchmark run, with its label from the failure taxonomy.")
if st.session_state.get("status") is None:
    st.stop()

m = widgets.model_picker("fail", client.models(), only_results=True,
                         prefer=(st.session_state.get("status") or {}).get("artifact"))
if m is None:
    st.stop()
datasets = [d for d in client.DATASET_NAMES if d in {"humaneval", "mbpp"} or m["suite"] == "core"]
ds = st.selectbox("Benchmark", datasets, format_func=client.DATASET_NAMES.get, key="fail-ds")
try:
    rows = client.failures(m["artifact"], ds)
except client.ApiError as e:
    st.error(str(e))
    st.stop()
if not rows:
    st.success("No failures stored for this model and benchmark (or it was not run on it).")
    st.stop()

df = pd.DataFrame(rows)
counts = df["error_type"].value_counts().rename_axis("label").reset_index(name="tasks")
counts["meaning"] = counts["label"].map(widgets.ERROR_HELP)
bars = alt.Chart(counts).mark_bar(color="#2a78d6", cornerRadiusEnd=4, height=18).encode(
    x=alt.X("tasks:Q", title="Failing tasks"),
    y=alt.Y("label:N", title=None, sort="-x", axis=alt.Axis(labelOverlap=False, labelLimit=200)),
    tooltip=[alt.Tooltip("label:N", title="Label"), alt.Tooltip("tasks:Q", title="Tasks"),
             alt.Tooltip("meaning:N", title="Meaning")])
text = bars.mark_text(align="left", dx=4, color="#52514e").encode(text="tasks:Q")
st.altair_chart((bars + text).properties(height=34 * len(counts) + 20), width="stretch")

label = st.selectbox("Label", ["all"] + counts["label"].tolist(), key="fail-label")
shown = df if label == "all" else df[df["error_type"] == label]
tid = st.selectbox(f"Task ({len(shown)})", shown["task_id"].tolist(), key="fail-task")
widgets.show_prompt(ds, tid)
ans = client.stored(m["artifact"], ds, tid)
widgets.result_badge(ans["result"])
if ans["generation"]:
    g = ans["generation"]
    st.caption(f"{g['n_tokens']} tokens · finish {g['finish_reason']}")
    st.code(ans["code"] or "(no code)", language="python")
