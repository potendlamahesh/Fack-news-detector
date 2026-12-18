import json
import os

import streamlit as st

from detector import load_model, predict

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")
st.title("📰 Fake News Detector")
st.caption("TF-IDF + Logistic Regression. Paste a headline or article and see how the model scores it.")

if not os.path.exists("model.joblib"):
    st.error("No trained model found. Run `python train_model.py` first.")
    st.stop()


@st.cache_resource
def get_model():
    return load_model()


model = get_model()
metrics = json.load(open("metrics.json")) if os.path.exists("metrics.json") else {}

if metrics.get("dataset") == "demo":
    st.warning("This model was trained on a tiny demo dataset, so scores are only illustrative. "
               "Train on the Kaggle dataset for realistic results (see README).")

text = st.text_area("News text", height=180, placeholder="Paste a headline or article here...")
if st.button("Analyze", type="primary") and text.strip():
    out = predict(model, text)
    fake_p = out["fake_probability"]
    if out["label"] == "FAKE":
        st.error(f"Likely FAKE ({fake_p:.0%} confidence)")
    else:
        st.success(f"Likely REAL ({1 - fake_p:.0%} confidence)")
    st.progress(fake_p, text=f"Fake probability: {fake_p:.0%}")
    if out["words"]:
        st.subheader("Words that influenced the result")
        for word, c in out["words"]:
            st.write(f"{'🔴' if c > 0 else '🟢'} **{word}** ({'toward fake' if c > 0 else 'toward real'})")
    st.caption("This is a style-based classifier. It cannot verify facts, so always check trusted sources.")

if metrics:
    with st.expander("Model performance"):
        st.json(metrics)
