import random

from app.cli import build_filters, parse_args
from app.ml import predictor


def test_filters_omit_unset_options():
    assert build_filters(parse_args(["--search"])) == {"sort": ["POPULARITY_DESC"]}
    assert build_filters(parse_args(["--search", "--min-score", "75"]))["averageScore_greater"] == 74


def test_training_ignores_unscored_and_predicts_in_range(tmp_path, monkeypatch):
    monkeypatch.setattr(predictor, "MODEL_PATH", str(tmp_path / "model.joblib"))
    rng = random.Random(0)
    data = [{"ID": i, "TITLE": "x", "GENRES": [rng.choice("AB")], "TAGS": [], "AVG_SCORE": 70,
             "MY_GIVEN_SCORE": 0 if i < 5 else rng.randint(4, 10)} for i in range(40)]
    bundle = predictor.train_model(data)
    assert bundle["n"] == 35
    assert all(0 <= score <= 10 for score in predictor.predict_many(data, bundle))
