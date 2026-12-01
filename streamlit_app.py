"""Streamlit wrapper for the web tool, for Streamlit Community Cloud.

The scouting tool (app/index.html) and the video charting page (app/chart.html) are self-contained HTML/JS pages.
This app shows both, with the model data (app/model_bundle.json) built into the page instead of fetched,
because Streamlit can't serve the app/ folder as a normal website.

Run locally:   streamlit run streamlit_app.py
After retraining (python train.py), commit the new app/model_bundle.json and push; the app redeploys itself.
"""
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

APP = Path(__file__).resolve().parent / "app"
FETCH = 'fetch("model_bundle.json").then(r => r.json())'

st.set_page_config(page_title="D-III Next-Pitch Scout", page_icon="⚾", layout="wide")
st.markdown("<style>.block-container{padding-top:1.2rem;padding-bottom:0;max-width:1400px}</style>", unsafe_allow_html=True)


@st.cache_data
def page(name: str, drop: str, bundle_mtime: float, page_mtime: float) -> str:
    """Return an HTML page with the bundle inlined. The mtimes are cache keys so edits show up without a restart."""
    html = (APP / name).read_text(encoding="utf-8")
    bundle = (APP / "model_bundle.json").read_text(encoding="utf-8")
    json.loads(bundle)                                   # fail loudly here if the bundle is broken
    if html.count(FETCH) != 1:
        raise RuntimeError(f"{name}: expected one model_bundle.json fetch to replace")
    html = html.replace(FETCH, "Promise.resolve(window.__BUNDLE__)")
    if drop:                                             # links between the two pages: Streamlit uses tabs instead
        html = html.replace(drop, "")
    safe = bundle.replace("</", "<\\/")                  # keep "</script>" inside the data from closing the tag
    return html.replace("<head>", f"<head>\n<script>window.__BUNDLE__ = {safe};</script>", 1)


def mtime(name: str) -> float:
    return (APP / name).stat().st_mtime


tool, chart = st.tabs(["Scouting tool", "Chart pitches from video"])
with tool:
    components.html(
        page("index.html",
             '<a class="btn no-print" href="chart.html" style="margin-left:auto;text-decoration:none">Chart pitches from video →</a>',
             mtime("model_bundle.json"), mtime("index.html")),
        height=3900, scrolling=True)
with chart:
    st.caption("Your video plays in your browser and is not uploaded. Charts are saved in this browser only.")
    components.html(
        page("chart.html",
             '<a class="btn quiet" href="index.html" style="text-decoration:none">← Back to the scouting tool</a>',
             mtime("model_bundle.json"), mtime("chart.html")),
        height=1900, scrolling=True)
