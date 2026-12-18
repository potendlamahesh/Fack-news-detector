"""Prediction helpers shared by the app and the tests."""
import joblib
import numpy as np


def load_model(path="model.joblib"):
    return joblib.load(path)


def predict(model, text, top_n=6):
    """Return label, probability of FAKE, and the words that pushed the decision."""
    proba = model.predict_proba([text])[0]
    classes = list(model.classes_)
    fake_p = float(proba[classes.index("FAKE")])
    label = "FAKE" if fake_p >= 0.5 else "REAL"

    tfidf, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    vec = tfidf.transform([text])
    names = np.array(tfidf.get_feature_names_out())
    coef = clf.coef_[0]  # positive weight -> class classes_[1]
    sign = 1.0 if classes[1] == "FAKE" else -1.0
    contrib = vec.toarray()[0] * coef * sign
    idx = np.argsort(-np.abs(contrib))[:top_n]
    words = [(names[i], float(contrib[i])) for i in idx if contrib[i] != 0]
    return {"label": label, "fake_probability": fake_p, "words": words}
