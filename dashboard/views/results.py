"""Results: accuracy vs measured bpw, memory and speed, paired tests. Everything from the stored benchmark runs."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from dashboard import client

# Reference palette, categorical slots 1 to 3 (validated all-pairs, light and dark); shape repeats the format.
FORMAT_COLORS = {"gguf": "#2a78d6", "exl2": "#eb6834", "awq": "#1baf7a"}
FORMAT_SHAPES = {"gguf": "circle", "exl2": "square", "awq": "triangle-up"}

st.title("Results")
if st.session_state.get("status") is None:
    st.stop()

rows = client.summary()
if not rows:
    st.info("No benchmark results yet. Run `harness.bench run` first.")
    st.stop()
df = pd.DataFrame(rows)
df["format_name"] = df["format"].map(client.FORMAT_NAMES)
df["model"] = df["artifact"]

c1, c2 = st.columns([1, 3])
datasets = [d for d in client.DATASET_NAMES if d in set(df["dataset"])]
ds = c1.selectbox("Benchmark", datasets, format_func=client.DATASET_NAMES.get)
sizes = sorted(set(df["size"]), key=lambda s: float(s[:-1]))
pick = c2.multiselect("Model sizes", sizes, default=sizes, format_func=str.upper)
sub = df[(df["dataset"] == ds) & df["size"].isin(pick)].copy()
if sub.empty:
    st.stop()
metric = "pass1_plus" if not ds.startswith("bcb") else "pass1_base"
metric_name = f"{client.DATASET_NAMES[ds]} Pass@1 (%)"
present = [f for f in FORMAT_COLORS if f in set(sub["format"])]
legend = alt.Legend(orient="bottom", title=None)
color = alt.Color("format_name:N", title="Format", legend=legend,
                  scale=alt.Scale(domain=[client.FORMAT_NAMES[f] for f in present],
                                  range=[FORMAT_COLORS[f] for f in present]))
shape = alt.Shape("format_name:N", title="Format", legend=legend,
                  scale=alt.Scale(domain=[client.FORMAT_NAMES[f] for f in present],
                                  range=[FORMAT_SHAPES[f] for f in present]))
tooltip = [alt.Tooltip("model:N", title="Artifact"), alt.Tooltip("level:N", title="Level"),
           alt.Tooltip("measured_bpw:Q", title="Measured bpw", format=".2f"),
           alt.Tooltip(f"{metric}:Q", title="Pass@1 (%)", format=".1f"),
           alt.Tooltip("n_blocked:Q", title="Blocked"), alt.Tooltip("n_tasks:Q", title="Tasks")]


def scatter(data: pd.DataFrame, y: str, title: str) -> alt.Chart:
    """One size: y against measured bpw; color and shape both name the format."""
    return alt.Chart(data, title=alt.Title(data["size"].iloc[0].upper(), anchor="start")).mark_point(
        size=90, filled=True, opacity=0.9, stroke="white", strokeWidth=1.5).encode(
        x=alt.X("measured_bpw:Q", title="Measured bits per weight", scale=alt.Scale(zero=False, nice=True),
                axis=alt.Axis(format=".1~f", tickMinStep=0.5)),
        y=alt.Y(f"{y}:Q", title=title, scale=alt.Scale(zero=False, nice=True), axis=alt.Axis(format="~s")),
        color=color, shape=shape, tooltip=tooltip).properties(height=260)


def per_size(y: str, title: str) -> None:
    data = sub.dropna(subset=[y])
    if data.empty:
        st.caption("No values yet.")
        return
    cols = st.columns(len(pick))
    for col, size in zip(cols, [s for s in sizes if s in pick]):
        d = data[data["size"] == size]
        if d.empty:
            col.caption(f"{size.upper()}: no results yet")
        else:
            col.altair_chart(scatter(d, y, title), width="stretch")


st.subheader(metric_name)
st.caption("Each point is one model file; x is the measured size (file bytes × 8 / parameters), not the format name.")
per_size(metric, "Pass@1 (%)")

with st.expander("Table", expanded=False):
    cols = ["artifact", "size", "format", "level", "measured_bpw", "n_tasks", "pass1_base", "pass1_plus",
            "n_blocked", "decode_tps_mean", "vram_peak_mib"]
    st.dataframe(sub[cols].sort_values(["size", "measured_bpw"], ascending=[True, False]), hide_index=True,
                 width="stretch")

st.subheader("Memory and speed")
speed = client.speed()
if speed:
    sp = pd.DataFrame(speed)
    st.caption("Fixed workload (512-token prompt, 128 new tokens, 5 repetitions), performance power profile.")
    st.dataframe(sp, hide_index=True, width="stretch")
else:
    st.caption("Speed runs (performance profile) are not done yet. The numbers below come from the accuracy runs "
               "in the balanced profile (80 W): use them for orientation only.")
st.markdown("**Peak VRAM above idle (MiB)**")
per_size("vram_peak_mib", "Peak VRAM (MiB)")
st.markdown("**Decode speed (tokens/s)**")
per_size("decode_tps_mean", "Decode (tok/s)")

st.subheader("Paired tests")
st.caption("McNemar test per task against each size's reference (BF16, else Q8_0, else Q4_K_M), Holm-corrected "
           "per family. `rq4` compares each 14B config with the 7B reference.")
comp = pd.DataFrame(client.comparisons())
if comp.empty:
    st.caption("Needs at least two configs of one size with results.")
else:
    comp = comp[comp["dataset"] == ds]
    st.dataframe(comp, hide_index=True, width="stretch")
