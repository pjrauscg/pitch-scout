"""Streamlit wrapper for the web tool, for Streamlit Community Cloud.

The scouting tool (app/index.html) and the video charting page (app/chart.html) and the regression page
(app/model.html) are self-contained HTML/JS pages.
This app shows all three, with the model data (app/model_bundle.json) built into the page instead of fetched,
because Streamlit can't serve the app/ folder as a normal website.

Run locally:   streamlit run streamlit_app.py
After retraining (python train.py), commit the new app/model_bundle.json and push; the app redeploys itself.
"""
import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
FETCH = 'fetch("model_bundle.json").then(r => r.json())'
NEEDED = ("index.html", "chart.html", "model.html", "model_bundle.json")

st.set_page_config(page_title="D-III Next-Pitch Scout", page_icon="⚾", layout="wide")
st.markdown("<style>.block-container{padding-top:1.2rem;padding-bottom:0;max-width:1400px}</style>", unsafe_allow_html=True)


def find(name: str):
    """The page files live in app/; also accept them at the repository root (e.g. after a flattened web upload)."""
    for base in (ROOT / "app", ROOT):
        if (base / name).is_file():
            return base / name
    return None


missing = [n for n in NEEDED if find(n) is None]
if missing:
    st.error("These files aren't in the deployed repository: " + ", ".join(f"app/{n}" for n in missing) +
             ". Push the whole project, including the app/ folder, to GitHub; the app redeploys on its own.")
    st.stop()


@st.cache_data
def page(name: str, drop: tuple, bundle_mtime: float, page_mtime: float) -> str:
    """Return an HTML page with the bundle inlined. The mtimes are cache keys so edits show up without a restart."""
    html = find(name).read_text(encoding="utf-8")
    bundle = find("model_bundle.json").read_text(encoding="utf-8")
    json.loads(bundle)                                   # fail loudly here if the bundle is broken
    if html.count(FETCH) != 1:
        raise RuntimeError(f"{name}: expected one model_bundle.json fetch to replace")
    html = html.replace(FETCH, "Promise.resolve(window.__BUNDLE__)")
    for link in drop:                                    # links between the pages: Streamlit uses tabs instead
        html = html.replace(link, "")
    safe = bundle.replace("</", "<\\/")                  # keep "</script>" inside the data from closing the tag
    return html.replace("<head>", f"<head>\n<script>window.__BUNDLE__ = {safe};</script>", 1)


def mtime(name: str) -> float:
    return find(name).stat().st_mtime


BACK = '<a class="btn quiet" href="index.html" style="text-decoration:none">← Back to the scouting tool</a>'
TOOL_LINKS = (
    '<a class="btn no-print" href="chart.html" style="margin-left:auto;text-decoration:none">Chart pitches from video →</a>',
    '<a class="btn no-print" href="model.html" style="text-decoration:none">Regression model →</a>')


def show(name: str, drop: tuple) -> None:
    st.iframe(page(name, drop, mtime("model_bundle.json"), mtime(name)), height="content")


tool, chart, model = st.tabs(["Scouting tool", "Chart pitches from video", "Regression model"])
with tool:
    show("index.html", TOOL_LINKS)
with chart:
    st.caption("Your video plays in your browser and is not uploaded. Charts are saved in this browser only.")
    show("chart.html", (BACK,))
with model:
    show("model.html", (BACK,))
