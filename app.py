"""Streamlit demo: upload an extracted profile, see the ranked NACA matches and the overlay.

    streamlit run app.py      # this computer
    ./serve.sh                # share with other devices on the network
"""
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st
from matplotlib.figure import Figure

from airfoil_detector import naca
from airfoil_detector.geometry import load_profile, to_contour
from airfoil_detector.matcher import Identifier

st.set_page_config(page_title="Airfoil Detector", layout="wide")
st.title("ML-Based Airfoil Detector")
st.caption("Upload an extracted wing-section profile (.dat in Selig/Lednicer format, or "
           "x,y CSV). The tool returns the closest NACA 4- or 5-digit sections.")

# Visitors choose from the models in runs/; they must not be able to type a path to load.
RUNS = Path(__file__).resolve().parent / "runs"
models = sorted((p.parent.name for p in RUNS.glob("*/identifier.json")), key=lambda n: (n != "final", n))
if not models:
    st.error("No trained model in runs/. Run: python -m airfoil_detector.cli train")
    st.stop()
model_name = st.sidebar.selectbox("Model", models)
method = st.sidebar.selectbox("Method", ["regressor", "knn", "classifier"])
rerank = st.sidebar.selectbox("Rank candidates by", ["hybrid", "rms", "model"],
                              help="hybrid: residual + predicted parameters (regressor); rms: residual only; model: the method's own score")


@st.cache_resource
def get_identifier(name):
    return Identifier.load(RUNS / name)


def read_upload(up):
    """Parse an uploaded profile through a temporary file that is always removed."""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "profile"
        path.write_bytes(up.getvalue())
        pts = load_profile(path)
    if not np.isfinite(pts).all():
        raise ValueError("coordinates must be finite numbers")
    return pts


ident = get_identifier(model_name)
if method == "classifier" and ident.classifier is None:
    st.sidebar.warning("This model folder has no classifier; using the regressor.")
    method = "regressor"

up = st.file_uploader("Profile file", type=["dat", "txt", "csv"])
demo = st.selectbox("...or try a generated NACA section with noise", ["", "2412", "4415", "23012", "0012"])
noise = st.slider("Demo noise (% chord jitter)", 0.0, 1.0, 0.3, 0.05) if demo else 0.0

pts = None
if up is not None:
    try:
        pts = read_upload(up)
    except ValueError:
        st.error("Could not read this file. It needs at least 10 rows of x, y coordinates.")
        st.stop()
elif demo:
    from airfoil_detector.augment import NoiseConfig, corrupt
    pts = corrupt(naca.parse(demo).contour(160), NoiseConfig.fixed(noise / 100, 0.3),
                  np.random.default_rng(0))

if pts is not None:
    try:
        r = ident.identify(pts, method, rerank)
    except (ValueError, np.linalg.LinAlgError):
        st.error("These points do not form a usable profile. They must run in order from the "
                 "trailing edge, round the leading edge, and back to the trailing edge.")
        st.stop()
    left, right = st.columns([1, 2])
    with left:
        if r.is_match:
            st.success(f"Best match: NACA {r.best.name}")
        else:
            st.warning(f"No close match (best residual {r.best.rms * 100:.2f}% chord > "
                       f"threshold {ident.threshold * 100:.2f}%). Nearest NACA shown.")
        if r.predicted_params is not None:
            m, p, t = r.predicted_params
            st.write(f"Predicted: camber **{m * 100:.2f}%** at **{p * 100:.0f}%** chord, "
                     f"thickness **{t * 100:.2f}%**")
        st.table({"NACA": [x.name for x in r.matches],
                  "RMS (% chord)": [f"{x.rms * 100:.3f}" for x in r.matches],
                  "confidence": [f"{x.confidence:.2f}" for x in r.matches]})
    with right:
        q = to_contour(r.query)
        fig = Figure(figsize=(9, 3.5))   # not pyplot: its global state is unsafe with several users
        ax = fig.subplots()
        ax.plot(q[:, 0], q[:, 1], ".", ms=3, color="tab:red", label="query (canonicalised)")
        for k, x in enumerate(r.matches[:3]):
            c = to_contour(ident.cat.vectors[ident.cat.index(x.name)])
            ax.plot(c[:, 0], c[:, 1], lw=1.6 if k == 0 else 0.8, alpha=1 if k == 0 else 0.5,
                    label=f"NACA {x.name}")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        st.pyplot(fig)
