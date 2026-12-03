import pandas as pd
import pytest

from app import create_app
from src.predict import load_model, predict
from src.train import load_data, train_and_evaluate


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("models")
    df = load_data("data/sample_reviews.csv")
    results, errors = train_and_evaluate(df, out)
    return out, results, errors


def test_all_models_compared_and_best_saved(trained):
    out, results, _ = trained
    assert len(results) == 3
    assert (out / "best_model.joblib").exists()
    assert results.loc[0, "test_f1_macro"] >= 0.8


def test_predictions(trained):
    out, _, _ = trained
    model = load_model(out / "best_model.joblib")
    assert predict(model, "Excellent quality, works perfectly and I would buy again")["label"] == "positive"
    assert predict(model, "Terrible quality, a waste of money, I want a refund")["label"] == "negative"
    assert 0 <= predict(model, "Works perfectly")["confidence"] <= 1


def test_load_data_checks_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1], "b": [2]}).to_csv(bad, index=False)
    with pytest.raises(ValueError):
        load_data(bad)


def test_web_api(trained):
    out, _, _ = trained
    client = create_app(str(out / "best_model.joblib")).test_client()
    ok = client.post("/api/predict", json={"text": "Highly recommend this, fantastic"})
    assert ok.status_code == 200 and ok.get_json()["label"] == "positive"
    assert client.post("/api/predict", json={"text": "   "}).status_code == 400
    assert client.get("/").status_code == 200


def test_missing_model_gives_clear_error(tmp_path):
    client = create_app(str(tmp_path / "nope.joblib")).test_client()
    res = client.post("/api/predict", json={"text": "hello"})
    assert res.status_code == 503
