# Fake News Detector

[![CI](https://github.com/potendlamahesh/Fack-news-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/potendlamahesh/Fack-news-detector/actions) ![Python](https://img.shields.io/badge/python-3.11-blue) ![License](https://img.shields.io/badge/license-MIT-green)

A Streamlit app that classifies a headline or article as **FAKE** or **REAL** and shows which words pushed the decision. Built with TF-IDF features and Logistic Regression in scikit-learn.

## Features
- Fake probability score with a confidence bar
- Explainability: the top words that influenced the prediction, toward fake or toward real
- Reproducible training script that reports accuracy, precision, recall and F1 on a held-out test split
- Unit test for the prediction pipeline

## Quick start
```bash
pip install -r requirements.txt
python train_model.py          # trains on the small demo data, writes model.joblib + metrics.json
streamlit run app.py
python -m pytest -q            # run tests
```

## Train on real data (recommended)
The bundled `data/sample_news.csv` is a **tiny hand-written demo set (60 rows)**, so the 100% score it produces only shows that the pipeline works. It says nothing about real-world accuracy.

For realistic results, download the Kaggle **"Fake and Real News Dataset"** (`True.csv`, `Fake.csv`) and run:
```bash
python train_model.py --real data/True.csv --fake data/Fake.csv
```
Then update this README with the accuracy printed in `metrics.json`.

## Project structure
```
app.py            Streamlit UI
detector.py       prediction + word-level explanation
train_model.py    data loading, training, evaluation
data/             demo dataset
tests/            pytest tests
```

## Limitations
The model learns writing style (sensational wording, clickbait phrasing), not facts. It cannot verify claims, so treat the output as a signal and check trusted sources.

## Author
Mahesh Potendla · [GitHub](https://github.com/potendlamahesh) · dev@maheshp.in
