"""Compare: one task across quantization levels, side by side (stored benchmark answers, or live)."""
from __future__ import annotations

import streamlit as st

from dashboard import client, widgets

st.title("Compare levels")
st.caption("The same task across quantization levels. Stored answers come from the benchmark runs and show "
           "instantly; a live run loads the models one after another (one model fits on the GPU at a time).")

if st.session_state.get("status") is None:
    st.stop()

models = [m for m in client.models() if m["available"]]
by_name = {m["artifact"]: m for m in models}
ds, tid = widgets.task_picker("cmp")
widgets.show_prompt(ds, tid)

scored = [m["artifact"] for m in models if m["has_results"]]
default = st.session_state.get("last-cmp-models") or [
    a for a in ("qwc7b-gguf-Q8_0-nocal", "qwc7b-gguf-Q4_K_M-nocal", "qwc7b-gguf-Q2_K-im-code_v1") if a in by_name]
picked = st.multiselect("Models (up to 4)", list(by_name), default=[a for a in default if a in by_name],
                        max_selections=4, key="cmp-models",
                        format_func=lambda a: client.label(by_name[a]) + ("" if a in scored else " · no stored run"))
live = st.toggle("Run live instead of the stored answers", value=st.session_state.get("last-cmp-live", False),
                 key="cmp-live-toggle")
st.session_state["last-cmp-models"], st.session_state["last-cmp-live"] = picked, live    # kept across pages
if not picked:
    st.stop()

answers: dict[str, dict] = {}
if live:
    if st.button("Generate on every selected model", type="primary"):
        bar = st.progress(0.0)
        for i, a in enumerate(picked):
            bar.progress(i / len(picked), text=f"Loading and generating with {a}")
            try:
                client.post("/models/load", {"artifact": a})
                out = client.post("/generate", {"mode": "task", "dataset": ds, "task_id": tid})
                ev = client.post("/evaluate", {"dataset": ds, "task_id": tid,
                                               "completion": out["generation"]["completion"],
                                               "finish_reason": out["generation"]["finish_reason"]})
                answers[a] = {"generation": out["generation"], "code": out["code"], "eval": ev,
                              "vram": out["vram_peak_mib"]}
            except client.ApiError as e:
                answers[a] = {"error": str(e)}
        bar.progress(1.0, text="Done")
        st.session_state["cmp-live"] = {"key": (ds, tid, tuple(picked)), "answers": answers}
        st.rerun()                                                 # refresh the sidebar: another model is loaded now
    saved = st.session_state.get("cmp-live")
    if saved and saved["key"] == (ds, tid, tuple(picked)):
        answers = saved["answers"]
    elif not answers:
        st.stop()
else:
    for a in picked:
        try:
            answers[a] = client.stored(a, ds, tid)
        except client.ApiError as e:
            answers[a] = {"error": str(e)}

cols = st.columns(len(picked))
for col, a in zip(cols, picked):
    m, ans = by_name[a], answers.get(a, {})
    with col:
        st.markdown(f"**{m['size'].upper()} {m['format'].upper()} {m['level']}**")
        st.caption(client.label(m))
        if "error" in ans:
            st.error(ans["error"])
            continue
        if live:
            r = ans["eval"]
            row = {"error_type": "blocked" if not r["allow"] else r["error_type"],
                   "detail": "; ".join(r["reasons"]) or r["detail"]}
        else:
            row = ans.get("result")
        widgets.result_badge(row)
        g = ans.get("generation")
        if g is None:
            st.caption("No stored answer for this task.")
            continue
        tps = f" · {g['decode_tps']:.0f} tok/s" if g.get("decode_tps") else ""
        st.caption(f"{g['n_tokens']} tokens · {g['finish_reason']}{tps}")
        st.code(ans.get("code") or "(no code)", language="python")
