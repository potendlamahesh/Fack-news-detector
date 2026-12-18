from train_model import build_pipeline, load_data
from detector import predict


def test_model_separates_demo_classes():
    data, _ = load_data(None, None, "data/sample_news.csv")
    model = build_pipeline().fit(data["text"], data["label"])
    fake = predict(model, "SHOCKING secret cure doctors hate, share before they delete this!!!")
    real = predict(model, "The central bank held interest rates steady, citing stable inflation.")
    assert fake["label"] == "FAKE"
    assert real["label"] == "REAL"
    assert 0.0 <= fake["fake_probability"] <= 1.0
