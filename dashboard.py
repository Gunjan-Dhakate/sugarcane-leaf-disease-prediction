"""Interactive Streamlit dashboard for Sugarcane Leaf Disease Detection."""

from pathlib import Path
import sys
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from disease_service import BENCHMARKS, predict_leaf_image

st.set_page_config(page_title="Sugarcane Disease Detection", layout="wide")
st.title("AI-Based Sugarcane Leaf Disease Detection")

st.subheader("6-Model Transfer Learning Benchmark")
st.dataframe(pd.DataFrame(BENCHMARKS), use_container_width=True)

chart = ROOT / "reports" / "model_benchmark.png"
if chart.exists():
    st.image(str(chart), use_container_width=True)

st.subheader("Test Leaf Image Classification")
uploaded = st.file_uploader("Upload a sugarcane leaf image (PNG/JPG)", type=["png", "jpg", "jpeg"])
if uploaded is not None:
    raw = uploaded.read()
    c1, c2 = st.columns(2)
    c1.image(raw, caption=uploaded.name, use_container_width=True)
    res = predict_leaf_image(raw)
    c2.metric("Predicted Class", res["predicted_class"], delta=f"{res['confidence']*100:.1f}% confidence")
    c2.info(res["advisory"])
    c2.bar_chart(pd.Series(res["probabilities"]))
